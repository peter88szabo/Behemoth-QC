//! Reference-specific entry points for the RPA and RPAx spectra.
//!
//! One driver per converged reference, each doing the same three things: build
//! a [`GwReference`] and its orbital window, build the occupied-virtual dipole
//! block the oscillator strengths need, then hand both to
//! [`super::rpa_spectrum::solve_manifold`] once per requested manifold.
//!
//! The dipoles are built here rather than inside the solve because they are
//! the one piece that depends on the *molecule* rather than on the reference:
//! the atomic-orbital dipole matrices come from the basis, and the basis
//! representation has to match the one the SCF converged in or the transform
//! is a shape mismatch.

use anyhow::{ensure, Result};
use ndarray::{s, Array2};
use std::time::Instant;

use crate::correlation::bse::configuration_dipoles;
use crate::correlation::bse::unrestricted_configuration_dipoles;
use crate::correlation::dft::{RksResult, UksResult};
use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfResult, UhfResult};
use crate::molecule::Molecule;
use crate::properties::dipolemoment::ao_dipole_matrices;

use super::drpa::DirectRpaIntegrals;
use super::integrals::GwIntegrals;
use super::integrals_four_centre::FourCentreGwIntegrals;
use super::integrals_ri::FittedGwIntegrals;
use super::orbital_window::OrbitalWindow;
use super::reference::{GwReference, GwSpin};
use super::restricted_driver::{
    kohn_sham_window_for, reference_from_restricted_hartree_fock,
    reference_from_restricted_kohn_sham, window_for, GwOptions,
};
use super::rpa_spectrum::{solve_manifold, RpaSpectrum, RpaSpectrumOptions};
use super::screening::ResponseKernel;
use super::unrestricted_driver::{
    reference_from_unrestricted_hartree_fock, reference_from_unrestricted_kohn_sham,
    unrestricted_windows_for,
};

/// Where an RPA spectrum spent its time.
///
/// Reported by default like every other method's, because "RPAx was slow" is
/// not actionable and "the two `nS x nS` diagonalisations were 90% of it" is.
#[derive(Clone, Copy, Debug, Default)]
pub struct RpaSpectrumTimings {
    /// Transforming integrals and filling `A` and `B`, per manifold.
    pub matrix_build: f64,
    /// The `nS x nS` eigenproblems.
    pub diagonalisation: f64,
    /// Atomic-orbital dipoles and their transform to the particle-hole basis.
    pub dipoles: f64,
    pub total: f64,
}

impl RpaSpectrumTimings {
    fn percentage(&self, part: f64) -> f64 {
        if self.total > 0.0 {
            100.0 * part / self.total
        } else {
            0.0
        }
    }

    pub fn report(&self, label: &str) {
        println!();
        println!("  {label} timing breakdown");
        for (name, value) in [
            ("Matrix build", self.matrix_build),
            ("Diagonalisation", self.diagonalisation),
            ("Transition dipoles", self.dipoles),
        ] {
            if value > 0.0 {
                println!(
                    "    {name:<38}{value:>7.3} s  ({:>5.1}%)",
                    self.percentage(value)
                );
            }
        }
        println!("    {:<38}{:>7.3} s", "Total", self.total);
    }
}

/// An RPA spectrum together with its timings.
#[derive(Clone, Debug)]
pub struct RpaSpectrumResult {
    pub spectrum: RpaSpectrum,
    pub timings: RpaSpectrumTimings,
}

/// The whole calculation once the reference and window are in hand.
fn spectrum_for_reference(
    molecule: &mut Molecule,
    reference: &GwReference,
    windows: &[OrbitalWindow; 2],
    basis_representation: RhfBasisRepresentation,
    integrals: DirectRpaIntegrals<'_>,
    options: &RpaSpectrumOptions,
) -> Result<RpaSpectrumResult> {
    ensure!(options.singlet || options.triplet, "Select at least one RPA spin channel");
    ensure!(
        reference.spin != GwSpin::Unrestricted || options.singlet,
        "An unrestricted RPA spectrum has one spin-conserving sector. \
         Remove the triplet-only selection or use a closed-shell reference."
    );
    let overall = Instant::now();
    let mut timings = RpaSpectrumTimings::default();

    let started = Instant::now();
    let dipoles = particle_hole_dipoles(molecule, reference, windows, basis_representation)?;
    timings.dipoles = started.elapsed().as_secs_f64();

    let built: Box<dyn GwIntegrals + '_> = match integrals {
        DirectRpaIntegrals::Exact(eris) => {
            Box::new(FourCentreGwIntegrals::new(eris, reference, windows.clone())?)
        }
        DirectRpaIntegrals::Fitted(provider) => {
            Box::new(FittedGwIntegrals::new(provider, reference, windows.clone())?)
        }
    };

    let unrestricted = reference.spin == GwSpin::Unrestricted;
    let mut manifolds = Vec::new();
    for kernel in options.kernels() {
        // An unrestricted reference has no spin-adapted split, so a second
        // manifold would be the same problem solved twice under another name.
        if unrestricted
            && matches!(
                kernel,
                ResponseKernel::ExchangeTriplet | ResponseKernel::DirectTriplet
            )
        {
            continue;
        }

        let build = Instant::now();
        let (a, b) = if unrestricted {
            super::screening_unrestricted::unrestricted_response_matrices(
                built.as_ref(),
                &reference.orbital_energies,
                windows,
                kernel,
            )?
        } else {
            super::screening::response_matrices(
                built.as_ref(),
                &reference.orbital_energies[0],
                &windows[0],
                0,
                kernel,
            )?
        };
        timings.matrix_build += build.elapsed().as_secs_f64();

        let solve = Instant::now();
        manifolds.push(solve_manifold(
            &a,
            &b,
            kernel,
            unrestricted,
            options.tamm_dancoff,
            Some(&dipoles),
            windows[0].particle_hole_dimension(),
        )?);
        timings.diagonalisation += solve.elapsed().as_secs_f64();
    }

    timings.total = overall.elapsed().as_secs_f64();
    Ok(RpaSpectrumResult {
        spectrum: RpaSpectrum {
            manifolds,
            exchange: options.exchange,
            tamm_dancoff: options.tamm_dancoff,
        },
        timings,
    })
}

/// Occupied-virtual dipole blocks in particle-hole pair order.
fn particle_hole_dipoles(
    molecule: &mut Molecule,
    reference: &GwReference,
    windows: &[OrbitalWindow; 2],
    basis_representation: RhfBasisRepresentation,
) -> Result<Array2<f64>> {
    let ao = ao_dipole_matrices(molecule, basis_representation)?;
    let block = |spin: usize| -> [Array2<f64>; 3] {
        let coefficients = &reference.coefficients[spin];
        let orbitals = coefficients.ncols();
        let occupied = reference.occupied[spin];
        let occ = coefficients.slice(s![.., 0..occupied]);
        let virt = coefficients.slice(s![.., occupied..orbitals]);
        std::array::from_fn(|axis| occ.t().dot(&ao[axis].dot(&virt)))
    };

    match reference.spin {
        GwSpin::Restricted => configuration_dipoles(&block(0), &windows[0]),
        GwSpin::Unrestricted => {
            let alpha = block(0);
            let beta = block(1);
            unrestricted_configuration_dipoles([&alpha, &beta], [&windows[0], &windows[1]])
        }
    }
}

/// RPA or RPAx spectrum on a converged restricted Hartree-Fock reference.
pub fn restricted_hartree_fock_rpa_spectrum(
    molecule: &mut Molecule,
    result: &RhfResult,
    integrals: DirectRpaIntegrals<'_>,
    gw: &GwOptions,
    options: &RpaSpectrumOptions,
) -> Result<RpaSpectrumResult> {
    let reference = reference_from_restricted_hartree_fock(result)?;
    let window = window_for(result, gw)?;
    spectrum_for_reference(
        molecule,
        &reference,
        &[window.clone(), window],
        result.basis_representation,
        integrals,
        options,
    )
}

/// RPA or RPAx spectrum on a converged restricted Kohn-Sham reference.
pub fn restricted_kohn_sham_rpa_spectrum(
    molecule: &mut Molecule,
    result: &RksResult,
    integrals: DirectRpaIntegrals<'_>,
    gw: &GwOptions,
    options: &RpaSpectrumOptions,
) -> Result<RpaSpectrumResult> {
    let reference = reference_from_restricted_kohn_sham(result)?;
    let window = kohn_sham_window_for(result, gw)?;
    spectrum_for_reference(
        molecule,
        &reference,
        &[window.clone(), window],
        result.basis_representation,
        integrals,
        options,
    )
}

/// RPA or RPAx spectrum on a converged unrestricted Hartree-Fock reference.
pub fn unrestricted_hartree_fock_rpa_spectrum(
    molecule: &mut Molecule,
    result: &UhfResult,
    integrals: DirectRpaIntegrals<'_>,
    gw: &GwOptions,
    options: &RpaSpectrumOptions,
) -> Result<RpaSpectrumResult> {
    let reference = reference_from_unrestricted_hartree_fock(result)?;
    let windows = unrestricted_windows_for(
        result.alpha_molecular_orbitals.ncols(),
        reference.occupied,
        gw,
    )?;
    spectrum_for_reference(
        molecule,
        &reference,
        &windows,
        result.basis_representation,
        integrals,
        options,
    )
}

/// RPA or RPAx spectrum on a converged unrestricted Kohn-Sham reference.
pub fn unrestricted_kohn_sham_rpa_spectrum(
    molecule: &mut Molecule,
    result: &UksResult,
    integrals: DirectRpaIntegrals<'_>,
    gw: &GwOptions,
    options: &RpaSpectrumOptions,
) -> Result<RpaSpectrumResult> {
    let reference = reference_from_unrestricted_kohn_sham(result)?;
    let windows = unrestricted_windows_for(
        result.alpha_molecular_orbitals.ncols(),
        reference.occupied,
        gw,
    )?;
    spectrum_for_reference(
        molecule,
        &reference,
        &windows,
        result.basis_representation,
        integrals,
        options,
    )
}
