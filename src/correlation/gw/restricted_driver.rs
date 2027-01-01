//! Running GW from a converged Behemoth reference.
//!
//! Everything else in this module works on abstractions -- a [`GwReference`],
//! an [`OrbitalWindow`], a [`GwIntegrals`] backend -- precisely so that the
//! algorithm never has to know what kind of SCF produced its orbitals. This
//! file is where that knowledge lives, and it is deliberately the only one.
//!
//! # Why the exchange fraction is carried
//!
//! A hybrid functional's orbital energies already contain a fraction of the
//! exact exchange self-energy, so the `Sig_x - v_xc` correction is not the same
//! for PBE and PBE0. Recording the fraction on the reference at construction
//! keeps that decision next to the reference it belongs to, rather than in the
//! correction code where it would have to be rediscovered.

use std::time::Instant;

use anyhow::{bail, Result};

use super::g0w0::{restricted_g0w0, restricted_g0w0_split, ExchangeCorrelationShift, G0W0Options, G0W0Result};
use super::integrals_four_centre::FourCentreGwIntegrals;
use super::integrals_ri::FittedGwIntegrals;
use crate::numeric::memory::default_max_memory_mb;
use super::orbital_window::OrbitalWindow;
use super::orbital_window_selection::frozen_virtuals_above;
use super::orbital_windows::GwOrbitalWindows;
use super::reference::GwReference;
use super::vxc_correction::kohn_sham_static_shift;
use crate::correlation::dft::RksResult;
use crate::integrals::ri_jk::InCoreRiJk;
use crate::hamiltonian::hartree_fock::RhfResult;

/// Everything a GW calculation is told, including its active space.
#[derive(Clone, Copy, Debug, Default)]
pub struct GwOptions {
    /// Occupied orbitals frozen from the bottom, QuAcK's `nC`.
    ///
    /// Applies to the Green's function, and to the screening too unless
    /// [`Self::screening_frozen_core`] overrides it. MolGW calls this
    /// `ncoreg`.
    pub frozen_core: usize,
    /// Virtual orbitals frozen from the top, QuAcK's `nR`, MolGW's
    /// `nvirtualg`.
    pub frozen_virtual: usize,
    /// The screening's own frozen core, MolGW's `ncorew`.
    ///
    /// `None` gives `W` the same window as `G`, which is what every
    /// calculation did before the split existed and what every validated
    /// number in the test suite was produced with.
    pub screening_frozen_core: Option<usize>,
    /// The screening's own frozen virtuals, MolGW's `nvirtualw`.
    ///
    /// This is the cheap knob: `nS` falls linearly in `rho` and quadratically
    /// in `A`, `B` and `X+Y`, while every orbital still receives a
    /// quasiparticle energy because `G` is untouched.
    pub screening_frozen_virtual: Option<usize>,
    /// Freeze `G`'s virtuals above this orbital energy, in hartree.
    ///
    /// A basis-independent spelling of [`Self::frozen_virtual`]; when both are
    /// given the stricter one wins, so a cutoff can only ever freeze more.
    pub virtual_cutoff: Option<f64>,
    /// Freeze `W`'s virtuals above this orbital energy, in hartree.
    pub screening_virtual_cutoff: Option<f64>,
    pub g0w0: G0W0Options,
}

/// Builds a GW reference from a converged restricted Hartree-Fock result.
///
/// The exchange fraction is one and `is_kohn_sham` is false: a Hartree-Fock
/// determinant's orbital energies already carry the exact exchange
/// self-energy, so no `Sig_x - v_xc` correction applies.
pub fn reference_from_restricted_hartree_fock(result: &RhfResult) -> Result<GwReference> {
    if !result.converged {
        bail!(
            "GW needs a converged reference; this Hartree-Fock calculation stopped after {} \
             iterations without meeting its tolerances, and quasiparticle energies built on it \
             would be meaningless rather than merely inaccurate",
            result.iterations
        );
    }
    GwReference::try_restricted(
        result.molecular_orbitals.clone(),
        result.orbital_energies.clone(),
        result.occupied_orbitals,
        false,
        1.0,
    )
}

/// The active window implied by the requested frozen counts.
pub fn window_for(result: &RhfResult, options: &GwOptions) -> Result<OrbitalWindow> {
    Ok(*windows_for(result, options)?.green())
}

/// The `G` and `W` windows this calculation asks for.
///
/// Both start from `frozen_core`/`frozen_virtual`; `W` then takes whichever
/// of its own overrides are set. An energy cutoff is resolved against the
/// reference's orbital energies and may only *raise* the frozen count, so
/// giving both a count and a cutoff keeps the stricter of the two rather than
/// silently letting one overrule the other.
pub fn windows_for(result: &RhfResult, options: &GwOptions) -> Result<GwOrbitalWindows> {
    split_windows(
        &result.orbital_energies,
        result.occupied_orbitals,
        result.molecular_orbitals.ncols(),
        options,
    )
}

/// The `G` and `W` windows, from orbital energies alone.
///
/// Shared by the Hartree-Fock and Kohn-Sham entry points, which differ only
/// in where the orbital energies come from -- and by BSE on qsGW orbitals,
/// whose energies are the converged quasiparticle ones.
pub(crate) fn split_windows(
    energies: &[f64],
    occupied: usize,
    orbitals: usize,
    options: &GwOptions,
) -> Result<GwOrbitalWindows> {
    let resolve = |count: usize, cutoff: Option<f64>| -> Result<usize> {
        match cutoff {
            None => Ok(count),
            Some(cutoff) => Ok(count.max(frozen_virtuals_above(energies, occupied, cutoff)?)),
        }
    };

    let green = OrbitalWindow::new(
        options.frozen_core,
        resolve(options.frozen_virtual, options.virtual_cutoff)?,
        occupied,
        orbitals,
    )?;
    let screening = OrbitalWindow::new(
        options.screening_frozen_core.unwrap_or(options.frozen_core),
        resolve(
            options
                .screening_frozen_virtual
                .unwrap_or(options.frozen_virtual),
            options.screening_virtual_cutoff.or(options.virtual_cutoff),
        )?,
        occupied,
        orbitals,
    )?;
    GwOrbitalWindows::new(green, screening)
}

/// One-shot GW on a restricted Hartree-Fock reference, exact four-centre
/// integrals.
///
/// The validation path: exact integrals and a Hartree-Fock starting point are
/// the only combination QuAcK can be compared against digit for digit.
pub fn closed_shell_g0w0(result: &RhfResult, options: &GwOptions) -> Result<G0W0Result> {
    let _clock = crate::correlation::gw::clock::GwClock::start();
    let Some(ao_eris) = result.packed_ao_electron_repulsion_integrals.as_ref() else {
        bail!(
            "the four-centre GW backend needs the packed AO integrals the SCF retains; this \
             reference did not keep them, so either re-run the SCF with a conventional ERI \
             algorithm or use the RI backend"
        );
    };
    let reference = reference_from_restricted_hartree_fock(result)?;
    let windows = windows_for(result, options)?;
    let integrals = FourCentreGwIntegrals::with_split_windows(
        ao_eris,
        &reference,
        [windows.clone(), windows.clone()],
    )?;
    restricted_g0w0_split(
        &integrals,
        &reference,
        &windows,
        &ExchangeCorrelationShift::NotNeeded,
        &options.g0w0,
    )
}

impl RhfResult {
    /// One-shot GW on this reference.
    pub fn closed_shell_g0w0(&self, options: &GwOptions) -> Result<G0W0Result> {
        closed_shell_g0w0(self, options)
    }
}

/// Builds a GW reference from a converged restricted Kohn-Sham result.
///
/// Marked as Kohn-Sham and carrying the functional's exact-exchange fraction,
/// both of which the `Sig_x - v_xc` correction needs and neither of which can
/// be recovered later from the orbitals alone.
pub fn reference_from_restricted_kohn_sham(result: &RksResult) -> Result<GwReference> {
    if result.range_separation.is_some() {
        bail!("GW from a range-separated reference requires a separated exchange subtraction, which is not yet supported");
    }
    if !result.converged {
        bail!(
            "GW needs a converged reference; this Kohn-Sham calculation stopped after {} \
             iterations without meeting its tolerances",
            result.iterations
        );
    }
    GwReference::try_restricted(
        result.molecular_orbitals.clone(),
        result.orbital_energies.clone(),
        result.occupied_orbitals,
        true,
        result.exact_exchange_fraction,
    )
}

/// The active window implied by the requested frozen counts, for a Kohn-Sham
/// reference.
pub fn kohn_sham_window_for(result: &RksResult, options: &GwOptions) -> Result<OrbitalWindow> {
    Ok(*kohn_sham_windows_for(result, options)?.green())
}

/// [`windows_for`] for a Kohn-Sham reference.
pub fn kohn_sham_windows_for(
    result: &RksResult,
    options: &GwOptions,
) -> Result<GwOrbitalWindows> {
    split_windows(
        &result.orbital_energies,
        result.occupied_orbitals,
        result.molecular_orbitals.ncols(),
        options,
    )
}

/// One-shot GW on a restricted Kohn-Sham reference, exact four-centre
/// integrals.
///
/// The `Sig_x - v_xc` correction is built here rather than asked for: it is
/// determined entirely by the reference, and making the caller supply it would
/// be an invitation to supply zeros.
pub fn closed_shell_kohn_sham_g0w0(
    result: &RksResult,
    options: &GwOptions,
) -> Result<G0W0Result> {
    let _clock = crate::correlation::gw::clock::GwClock::start();
    let Some(ao_eris) = result.packed_ao_electron_repulsion_integrals.as_ref() else {
        bail!(
            "the four-centre GW backend needs the packed AO integrals the SCF retains; this \
             Kohn-Sham reference did not keep them, so re-run it with exact two-electron \
             integrals or use the RI backend"
        );
    };
    let reference = reference_from_restricted_kohn_sham(result)?;
    let windows = kohn_sham_windows_for(result, options)?;
    let correction = Instant::now();
    let shift = kohn_sham_static_shift(result, windows.green())?;
    let correction = correction.elapsed().as_secs_f64();
    let integrals = FourCentreGwIntegrals::with_split_windows(
        ao_eris,
        &reference,
        [windows.clone(), windows.clone()],
    )?;
    let mut gw = restricted_g0w0_split(
        &integrals,
        &reference,
        &windows,
        &ExchangeCorrelationShift::PerOrbital(shift),
        &options.g0w0,
    )?;
    gw.timings.exchange_correlation_correction = correction;
    gw.timings.total += correction;
    Ok(gw)
}

impl RksResult {
    /// One-shot GW on this Kohn-Sham reference.
    pub fn closed_shell_g0w0(&self, options: &GwOptions) -> Result<G0W0Result> {
        closed_shell_kohn_sham_g0w0(self, options)
    }
}

/// One-shot GW on a restricted Hartree-Fock reference, density-fitted.
///
/// The production path. `provider` should be built on a **correlation**-fitting
/// auxiliary basis: the blocks GW consumes are occupied-virtual products, not
/// the Coulomb and exchange matrices a JK basis is optimised for.
pub fn closed_shell_g0w0_fitted(
    result: &RhfResult,
    provider: &InCoreRiJk,
    options: &GwOptions,
) -> Result<G0W0Result> {
    let _clock = crate::correlation::gw::clock::GwClock::start();
    let reference = reference_from_restricted_hartree_fock(result)?;
    let windows = windows_for(result, options)?;
    let integrals = FittedGwIntegrals::with_split_windows(
        provider,
        &reference,
        [windows.clone(), windows.clone()],
        default_max_memory_mb(),
    )?;
    restricted_g0w0_split(
        &integrals,
        &reference,
        &windows,
        &ExchangeCorrelationShift::NotNeeded,
        &options.g0w0,
    )
}

/// One-shot GW on a restricted Kohn-Sham reference, density-fitted.
///
/// The `Sig_x - v_xc` correction is still built from **exact** integrals: it is
/// a single `O(N^4)` exchange build rather than the `O(N^4)` storage the
/// screening would need, and fitting it would introduce an error directly into
/// a term worth tens of electronvolts. So this path still requires the packed
/// AO integrals; what it avoids is the four-index MO transform.
pub fn closed_shell_kohn_sham_g0w0_fitted(
    result: &RksResult,
    provider: &InCoreRiJk,
    options: &GwOptions,
) -> Result<G0W0Result> {
    let _clock = crate::correlation::gw::clock::GwClock::start();
    let reference = reference_from_restricted_kohn_sham(result)?;
    let windows = kohn_sham_windows_for(result, options)?;
    let correction = Instant::now();
    let shift = kohn_sham_static_shift(result, windows.green())?;
    let correction = correction.elapsed().as_secs_f64();
    let integrals = FittedGwIntegrals::with_split_windows(
        provider,
        &reference,
        [windows.clone(), windows.clone()],
        default_max_memory_mb(),
    )?;
    let mut gw = restricted_g0w0_split(
        &integrals,
        &reference,
        &windows,
        &ExchangeCorrelationShift::PerOrbital(shift),
        &options.g0w0,
    )?;
    gw.timings.exchange_correlation_correction = correction;
    gw.timings.total += correction;
    Ok(gw)
}
