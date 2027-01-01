//! Running open-shell GW from a converged Behemoth reference.
//!
//! The open-shell counterpart of [`super::restricted_driver`], and the only
//! other place in this module that knows what an SCF result looks like.
//!
//! # Why the Hartree-Fock entry point takes its integrals explicitly
//!
//! `UksResult` retains the packed AO integrals; `UhfResult` does not. Rather
//! than rebuild them behind the caller's back -- an `O(N^4)` surprise -- the
//! Hartree-Fock path asks for them. That asymmetry is a gap in `UhfResult`,
//! not a design choice here, and it should be closed by having unrestricted
//! Hartree-Fock retain them the way every other conventional path does.

use std::time::Instant;

use anyhow::{bail, Result};

use super::g0w0::{ExchangeCorrelationShift, G0W0Result};
use super::g0w0_unrestricted::{unrestricted_g0w0, unrestricted_g0w0_split, UnrestrictedG0W0Result};
use super::integrals_four_centre::FourCentreGwIntegrals;
use super::integrals_ri::FittedGwIntegrals;
use crate::numeric::memory::default_max_memory_mb;
use super::orbital_window::OrbitalWindow;
use super::orbital_window_selection::frozen_virtuals_above;
use super::orbital_windows::GwOrbitalWindows;
use super::reference::GwReference;
use super::restricted_driver::GwOptions;
use super::vxc_correction_unrestricted::unrestricted_kohn_sham_static_shift;
use crate::correlation::dft::UksResult;
use crate::hamiltonian::hartree_fock::UhfResult;
use crate::integrals::ri_jk::InCoreRiJk;
use crate::molecule_integrals::PackedAoEri;

/// Builds a GW reference from a converged unrestricted Hartree-Fock result.
pub fn reference_from_unrestricted_hartree_fock(result: &UhfResult) -> Result<GwReference> {
    if !result.converged {
        bail!(
            "GW needs a converged reference; this unrestricted Hartree-Fock calculation stopped \
             after {} iterations without meeting its tolerances",
            result.iterations
        );
    }
    GwReference::try_unrestricted(
        [
            result.alpha_molecular_orbitals.clone(),
            result.beta_molecular_orbitals.clone(),
        ],
        [
            result.alpha_orbital_energies.clone(),
            result.beta_orbital_energies.clone(),
        ],
        [result.alpha_electrons, result.beta_electrons],
        false,
        1.0,
    )
}

/// Builds a GW reference from a converged unrestricted Kohn-Sham result.
pub fn reference_from_unrestricted_kohn_sham(result: &UksResult) -> Result<GwReference> {
    if result.range_separation.is_some() {
        bail!("GW from a range-separated reference requires a separated exchange subtraction, which is not yet supported");
    }
    if !result.converged {
        bail!(
            "GW needs a converged reference; this unrestricted Kohn-Sham calculation stopped \
             after {} iterations without meeting its tolerances",
            result.iterations
        );
    }
    GwReference::try_unrestricted(
        [
            result.alpha_molecular_orbitals.clone(),
            result.beta_molecular_orbitals.clone(),
        ],
        [
            result.alpha_orbital_energies.clone(),
            result.beta_orbital_energies.clone(),
        ],
        [result.alpha_electrons, result.beta_electrons],
        true,
        result.exact_exchange_fraction,
    )
}

/// The two active windows implied by the requested frozen counts.
///
/// The frozen counts apply to both channels. A doublet has one more alpha
/// electron than beta, so the two windows differ in their occupied count even
/// when nothing is frozen.
/// The `G` and `W` windows of each spin channel.
///
/// The cutoff, when given, is resolved against each channel's own orbital
/// energies: alpha and beta virtuals sit at different energies in an open-shell
/// reference, so one energy threshold generally freezes a different *count* in
/// each, which is the entire reason for preferring a cutoff over a count here.
pub fn unrestricted_split_windows_for(
    orbitals: usize,
    occupied: [usize; 2],
    orbital_energies: &[Vec<f64>; 2],
    options: &GwOptions,
) -> Result<[GwOrbitalWindows; 2]> {
    let mut built = Vec::with_capacity(2);
    for spin in 0..2 {
        let energies = &orbital_energies[spin];
        let resolve = |count: usize, cutoff: Option<f64>| -> Result<usize> {
            match cutoff {
                None => Ok(count),
                Some(cutoff) => Ok(count.max(frozen_virtuals_above(
                    energies,
                    occupied[spin],
                    cutoff,
                )?)),
            }
        };
        let green = OrbitalWindow::new(
            options.frozen_core,
            resolve(options.frozen_virtual, options.virtual_cutoff)?,
            occupied[spin],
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
            occupied[spin],
            orbitals,
        )?;
        built.push(GwOrbitalWindows::new(green, screening)?);
    }
    let beta = built.pop().expect("two channels were pushed");
    let alpha = built.pop().expect("two channels were pushed");
    Ok([alpha, beta])
}

pub fn unrestricted_windows_for(
    orbitals: usize,
    occupied: [usize; 2],
    options: &GwOptions,
) -> Result<[OrbitalWindow; 2]> {
    Ok([
        OrbitalWindow::new(
            options.frozen_core,
            options.frozen_virtual,
            occupied[0],
            orbitals,
        )?,
        OrbitalWindow::new(
            options.frozen_core,
            options.frozen_virtual,
            occupied[1],
            orbitals,
        )?,
    ])
}

/// One-shot GW on an unrestricted Hartree-Fock reference.
pub fn open_shell_g0w0(
    result: &UhfResult,
    ao_eris: &PackedAoEri,
    options: &GwOptions,
) -> Result<UnrestrictedG0W0Result> {
    let _clock = crate::correlation::gw::clock::GwClock::start();
    let reference = reference_from_unrestricted_hartree_fock(result)?;
    let split = unrestricted_split_windows_for(
        result.alpha_molecular_orbitals.ncols(),
        [result.alpha_electrons, result.beta_electrons],
        &[
            result.alpha_orbital_energies.clone(),
            result.beta_orbital_energies.clone(),
        ],
        options,
    )?;
    let windows = [*split[0].green(), *split[1].green()];
    let integrals = FourCentreGwIntegrals::with_split_windows(ao_eris, &reference, split.clone())?;
    unrestricted_g0w0_split(
        &integrals,
        &reference,
        &split,
        &ExchangeCorrelationShift::NotNeeded,
        &options.g0w0,
    )
}

/// One-shot GW on an unrestricted Kohn-Sham reference.
pub fn open_shell_kohn_sham_g0w0(
    result: &UksResult,
    options: &GwOptions,
) -> Result<UnrestrictedG0W0Result> {
    let _clock = crate::correlation::gw::clock::GwClock::start();
    let Some(ao_eris) = result.packed_ao_electron_repulsion_integrals.as_ref() else {
        bail!(
            "the four-centre GW backend needs the packed AO integrals the SCF retains; this \
             unrestricted Kohn-Sham reference did not keep them, so re-run it with exact \
             two-electron integrals or use the RI backend"
        );
    };
    let reference = reference_from_unrestricted_kohn_sham(result)?;
    let split = unrestricted_split_windows_for(
        result.alpha_molecular_orbitals.ncols(),
        [result.alpha_electrons, result.beta_electrons],
        &[
            result.alpha_orbital_energies.clone(),
            result.beta_orbital_energies.clone(),
        ],
        options,
    )?;
    let windows = [*split[0].green(), *split[1].green()];
    let correction = Instant::now();
    let shift = unrestricted_kohn_sham_static_shift(result, &windows)?;
    let correction = correction.elapsed().as_secs_f64();
    let integrals = FourCentreGwIntegrals::with_split_windows(ao_eris, &reference, split.clone())?;
    let mut gw = unrestricted_g0w0_split(
        &integrals,
        &reference,
        &split,
        &ExchangeCorrelationShift::PerSpinOrbital(shift),
        &options.g0w0,
    )?;
    gw.timings.exchange_correlation_correction = correction;
    gw.timings.total += correction;
    Ok(gw)
}

/// One-shot GW on an unrestricted Hartree-Fock reference, density-fitted.
pub fn open_shell_g0w0_fitted(
    result: &UhfResult,
    provider: &InCoreRiJk,
    options: &GwOptions,
) -> Result<UnrestrictedG0W0Result> {
    let _clock = crate::correlation::gw::clock::GwClock::start();
    let reference = reference_from_unrestricted_hartree_fock(result)?;
    let split = unrestricted_split_windows_for(
        result.alpha_molecular_orbitals.ncols(),
        [result.alpha_electrons, result.beta_electrons],
        &[
            result.alpha_orbital_energies.clone(),
            result.beta_orbital_energies.clone(),
        ],
        options,
    )?;
    let windows = [*split[0].green(), *split[1].green()];
    let integrals = FittedGwIntegrals::with_split_windows(
        provider,
        &reference,
        split.clone(),
        default_max_memory_mb(),
    )?;
    unrestricted_g0w0_split(
        &integrals,
        &reference,
        &split,
        &ExchangeCorrelationShift::NotNeeded,
        &options.g0w0,
    )
}

/// One-shot GW on an unrestricted Kohn-Sham reference, density-fitted.
///
/// As in the restricted case, `Sig_x - v_xc` is still built exactly.
pub fn open_shell_kohn_sham_g0w0_fitted(
    result: &UksResult,
    provider: &InCoreRiJk,
    options: &GwOptions,
) -> Result<UnrestrictedG0W0Result> {
    let _clock = crate::correlation::gw::clock::GwClock::start();
    let reference = reference_from_unrestricted_kohn_sham(result)?;
    let split = unrestricted_split_windows_for(
        result.alpha_molecular_orbitals.ncols(),
        [result.alpha_electrons, result.beta_electrons],
        &[
            result.alpha_orbital_energies.clone(),
            result.beta_orbital_energies.clone(),
        ],
        options,
    )?;
    let windows = [*split[0].green(), *split[1].green()];
    let correction = Instant::now();
    let shift = unrestricted_kohn_sham_static_shift(result, &windows)?;
    let correction = correction.elapsed().as_secs_f64();
    let integrals = FittedGwIntegrals::with_split_windows(
        provider,
        &reference,
        split.clone(),
        default_max_memory_mb(),
    )?;
    let mut gw = unrestricted_g0w0_split(
        &integrals,
        &reference,
        &split,
        &ExchangeCorrelationShift::PerSpinOrbital(shift),
        &options.g0w0,
    )?;
    gw.timings.exchange_correlation_correction = correction;
    gw.timings.total += correction;
    Ok(gw)
}

/// Silences an unused-import warning while keeping the restricted result type
/// visible to callers of this module.
#[allow(dead_code)]
fn _restricted_result_is_re_exported(_: Option<G0W0Result>) {}
