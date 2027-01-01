//! Running GW from a reference whose two spins share their spatial orbitals.
//!
//! ROHF, and in due course ROKS. Such a determinant reaches GW through the
//! *unrestricted* path: once
//! [`super::semicanonical::semicanonicalize`] has been applied the two spin
//! channels have genuinely different orbitals, because the rotation that makes
//! `F_alpha` block-diagonal is not the one that does it for `F_beta`.
//!
//! That is why there is no separate ROHF screening, self-energy or driver.
//! Everything below the reference is the open-shell code already validated
//! against QuAcK's `UG0W0`; this file only prepares the reference.
//!
//! # Why ROKS is not here
//!
//! Behemoth's ROKS is *low-spin* ROKS: the state is a spin-adapted combination
//! of microstates, and `RoksEvaluation` carries **shell**-specific generalized
//! Fock matrices, one per occupied shell class, rather than `F_alpha` and
//! `F_beta`. That is not an interface gap to be worked around -- a low-spin
//! ROKS state is not a single Slater determinant, and the GW self-energy
//! assumes one. There is no pair of spin Fock matrices to semicanonicalize
//! because there is no single determinant they would belong to.
//!
//! A high-spin ROKS determinant would go through this file unchanged, since it
//! *is* a single determinant with shared spatial orbitals. Wiring it needs a
//! high-spin ROKS entry point, which this module does not have today.
//!
//! # The check that matters
//!
//! Semicanonicalization must not change the determinant. The tests verify
//! that by running a closed shell through this path and requiring the
//! restricted answer back: for a closed shell ROHF *is* RHF, so any rotation
//! that altered the determinant would show up immediately.

use anyhow::{bail, Result};

use super::g0w0::ExchangeCorrelationShift;
use super::g0w0_unrestricted::{unrestricted_g0w0, UnrestrictedG0W0Result};
use super::integrals_four_centre::FourCentreGwIntegrals;
use super::integrals_ri::FittedGwIntegrals;
use super::orbital_window::OrbitalWindow;
use super::reference::GwReference;
use super::restricted_driver::GwOptions;
use super::semicanonical::semicanonicalize;
use super::unrestricted_driver::unrestricted_windows_for;
use crate::hamiltonian::hartree_fock::RohfResult;
use crate::integrals::ri_jk::InCoreRiJk;
use crate::molecule_integrals::PackedAoEri;

/// Builds a GW reference from a converged restricted open-shell Hartree-Fock
/// result.
///
/// The orbitals are semicanonicalized first: ROHF orbitals diagonalise the
/// effective Fock, not the spin Fock matrices, and a diagonal self-energy
/// needs the latter.
pub fn reference_from_restricted_open_shell_hartree_fock(
    result: &RohfResult,
) -> Result<GwReference> {
    if !result.converged {
        bail!(
            "GW needs a converged reference; this restricted open-shell Hartree-Fock \
             calculation stopped after {} iterations without meeting its tolerances",
            result.iterations
        );
    }
    let semicanonical = semicanonicalize(
        &result.molecular_orbitals,
        [&result.alpha_fock, &result.beta_fock],
        [result.alpha_electrons, result.beta_electrons],
    )?;
    GwReference::try_unrestricted(
        semicanonical.coefficients,
        semicanonical.orbital_energies,
        [result.alpha_electrons, result.beta_electrons],
        false,
        1.0,
    )
}

fn windows_for(result: &RohfResult, options: &GwOptions) -> Result<[OrbitalWindow; 2]> {
    unrestricted_windows_for(
        result.molecular_orbitals.ncols(),
        [result.alpha_electrons, result.beta_electrons],
        options,
    )
}

/// One-shot GW on a restricted open-shell Hartree-Fock reference, exact
/// four-centre integrals.
pub fn common_orbital_g0w0(
    result: &RohfResult,
    ao_eris: &PackedAoEri,
    options: &GwOptions,
) -> Result<UnrestrictedG0W0Result> {
    let _clock = crate::correlation::gw::clock::GwClock::start();
    let reference = reference_from_restricted_open_shell_hartree_fock(result)?;
    let windows = windows_for(result, options)?;
    let integrals = FourCentreGwIntegrals::new(ao_eris, &reference, windows.clone())?;
    unrestricted_g0w0(
        &integrals,
        &reference,
        &windows,
        &ExchangeCorrelationShift::NotNeeded,
        &options.g0w0,
    )
}

/// The same, density-fitted.
pub fn common_orbital_g0w0_fitted(
    result: &RohfResult,
    provider: &InCoreRiJk,
    options: &GwOptions,
) -> Result<UnrestrictedG0W0Result> {
    let _clock = crate::correlation::gw::clock::GwClock::start();
    let reference = reference_from_restricted_open_shell_hartree_fock(result)?;
    let windows = windows_for(result, options)?;
    let integrals = FittedGwIntegrals::new(provider, &reference, windows.clone())?;
    unrestricted_g0w0(
        &integrals,
        &reference,
        &windows,
        &ExchangeCorrelationShift::NotNeeded,
        &options.g0w0,
    )
}
