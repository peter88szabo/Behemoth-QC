//! Reference-specific entry points for open-shell eigenvalue-self-consistent
//! GW.
//!
//! Mirrors [`super::unrestricted_driver`]'s one-shot entry points exactly:
//! same reference construction, same split windows, same per-spin
//! `Sig_x - v_xc` correction. Only the final call differs.

use std::time::Instant;

use anyhow::{bail, Result};

use crate::correlation::dft::UksResult;
use crate::hamiltonian::hartree_fock::UhfResult;
use crate::integrals::ri_jk::InCoreRiJk;
use crate::molecule_integrals::PackedAoEri;
use crate::numeric::memory::default_max_memory_mb;

use super::evgw::EvGwOptions;
use super::evgw_unrestricted::{unrestricted_evgw, UnrestrictedEvGwResult};
use super::g0w0::ExchangeCorrelationShift;
use super::integrals_four_centre::FourCentreGwIntegrals;
use super::integrals_ri::FittedGwIntegrals;
use super::restricted_driver::GwOptions;
use super::unrestricted_driver::{
    reference_from_unrestricted_hartree_fock, reference_from_unrestricted_kohn_sham,
    unrestricted_split_windows_for,
};
use super::vxc_correction_unrestricted::unrestricted_kohn_sham_static_shift;

/// `evGW` on a converged unrestricted Hartree-Fock reference, four-centre.
pub fn open_shell_evgw(
    result: &UhfResult,
    ao_eris: &PackedAoEri,
    options: &GwOptions,
    evgw: &EvGwOptions,
) -> Result<UnrestrictedEvGwResult> {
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
    let integrals = FourCentreGwIntegrals::with_split_windows(ao_eris, &reference, split.clone())?;
    unrestricted_evgw(
        &integrals,
        &reference,
        &split,
        &ExchangeCorrelationShift::NotNeeded,
        &options.g0w0,
        evgw,
    )
}

/// `evGW` on a converged unrestricted Kohn-Sham reference, four-centre.
pub fn open_shell_kohn_sham_evgw(
    result: &UksResult,
    options: &GwOptions,
    evgw: &EvGwOptions,
) -> Result<UnrestrictedEvGwResult> {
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
    // Built once: `evGW` never moves the orbitals, so `Sig_x - v_xc` is the
    // same matrix on every cycle.
    let shift = unrestricted_kohn_sham_static_shift(result, &windows)?;
    let correction = correction.elapsed().as_secs_f64();
    let integrals = FourCentreGwIntegrals::with_split_windows(ao_eris, &reference, split.clone())?;
    let mut evgw = unrestricted_evgw(
        &integrals,
        &reference,
        &split,
        &ExchangeCorrelationShift::PerSpinOrbital(shift),
        &options.g0w0,
        evgw,
    )?;
    evgw.g0w0.timings.exchange_correlation_correction = correction;
    evgw.timings.total += correction;
    Ok(evgw)
}

/// `evGW` on an unrestricted Hartree-Fock reference, density-fitted.
pub fn open_shell_evgw_fitted(
    result: &UhfResult,
    provider: &InCoreRiJk,
    options: &GwOptions,
    evgw: &EvGwOptions,
) -> Result<UnrestrictedEvGwResult> {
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
    let integrals = FittedGwIntegrals::with_split_windows(
        provider,
        &reference,
        split.clone(),
        default_max_memory_mb(),
    )?;
    unrestricted_evgw(
        &integrals,
        &reference,
        &split,
        &ExchangeCorrelationShift::NotNeeded,
        &options.g0w0,
        evgw,
    )
}

/// `evGW` on an unrestricted Kohn-Sham reference, density-fitted.
pub fn open_shell_kohn_sham_evgw_fitted(
    result: &UksResult,
    provider: &InCoreRiJk,
    options: &GwOptions,
    evgw: &EvGwOptions,
) -> Result<UnrestrictedEvGwResult> {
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
    let mut evgw = unrestricted_evgw(
        &integrals,
        &reference,
        &split,
        &ExchangeCorrelationShift::PerSpinOrbital(shift),
        &options.g0w0,
        evgw,
    )?;
    evgw.g0w0.timings.exchange_correlation_correction = correction;
    evgw.timings.total += correction;
    Ok(evgw)
}
