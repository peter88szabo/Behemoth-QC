//! Reference-specific entry points for eigenvalue-self-consistent GW.
//!
//! One per converged reference and integral backend, mirroring the one-shot
//! drivers in [`super::restricted_driver`] exactly: same reference
//! construction, same windows, same `Sig_x - v_xc` correction. Only the final
//! call differs, which is the point -- `evGW` changes what is iterated, not
//! what is built.

use std::time::Instant;

use anyhow::{bail, Result};

use crate::correlation::dft::RksResult;
use crate::hamiltonian::hartree_fock::RhfResult;
use crate::integrals::ri_jk::InCoreRiJk;

use super::evgw::{restricted_evgw, EvGwOptions, EvGwResult};
use super::g0w0::ExchangeCorrelationShift;
use super::integrals_four_centre::FourCentreGwIntegrals;
use super::integrals_ri::FittedGwIntegrals;
use super::restricted_driver::{
    kohn_sham_windows_for, reference_from_restricted_hartree_fock,
    reference_from_restricted_kohn_sham, windows_for, GwOptions,
};
use super::vxc_correction::kohn_sham_static_shift;
use crate::numeric::memory::default_max_memory_mb;

/// `evGW` on a converged restricted Hartree-Fock reference, four-centre.
pub fn closed_shell_evgw(
    result: &RhfResult,
    options: &GwOptions,
    evgw: &EvGwOptions,
) -> Result<EvGwResult> {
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
    restricted_evgw(
        &integrals,
        &reference,
        &windows,
        &ExchangeCorrelationShift::NotNeeded,
        &options.g0w0,
        evgw,
    )
}

/// `evGW` on a converged restricted Kohn-Sham reference, four-centre.
pub fn closed_shell_kohn_sham_evgw(
    result: &RksResult,
    options: &GwOptions,
    evgw: &EvGwOptions,
) -> Result<EvGwResult> {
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
    // Built once: the orbitals never move in `evGW`, so neither does
    // `Sig_x - v_xc`. Rebuilding it per cycle would be the same number at the
    // cost of a Fock-like build each time.
    let shift = kohn_sham_static_shift(result, windows.green())?;
    let correction = correction.elapsed().as_secs_f64();
    let integrals = FourCentreGwIntegrals::with_split_windows(
        ao_eris,
        &reference,
        [windows.clone(), windows.clone()],
    )?;
    let mut evgw = restricted_evgw(
        &integrals,
        &reference,
        &windows,
        &ExchangeCorrelationShift::PerOrbital(shift),
        &options.g0w0,
        evgw,
    )?;
    evgw.g0w0.timings.exchange_correlation_correction = correction;
    evgw.timings.total += correction;
    Ok(evgw)
}

/// `evGW` on a restricted Hartree-Fock reference, density-fitted.
pub fn closed_shell_evgw_fitted(
    result: &RhfResult,
    provider: &InCoreRiJk,
    options: &GwOptions,
    evgw: &EvGwOptions,
) -> Result<EvGwResult> {
    let _clock = crate::correlation::gw::clock::GwClock::start();
    let reference = reference_from_restricted_hartree_fock(result)?;
    let windows = windows_for(result, options)?;
    let integrals = FittedGwIntegrals::with_split_windows(
        provider,
        &reference,
        [windows.clone(), windows.clone()],
        default_max_memory_mb(),
    )?;
    restricted_evgw(
        &integrals,
        &reference,
        &windows,
        &ExchangeCorrelationShift::NotNeeded,
        &options.g0w0,
        evgw,
    )
}

/// `evGW` on a restricted Kohn-Sham reference, density-fitted.
pub fn closed_shell_kohn_sham_evgw_fitted(
    result: &RksResult,
    provider: &InCoreRiJk,
    options: &GwOptions,
    evgw: &EvGwOptions,
) -> Result<EvGwResult> {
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
    let mut evgw = restricted_evgw(
        &integrals,
        &reference,
        &windows,
        &ExchangeCorrelationShift::PerOrbital(shift),
        &options.g0w0,
        evgw,
    )?;
    evgw.g0w0.timings.exchange_correlation_correction = correction;
    evgw.timings.total += correction;
    Ok(evgw)
}
