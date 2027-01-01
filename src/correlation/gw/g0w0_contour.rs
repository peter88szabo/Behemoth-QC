//! One-shot GW by contour deformation.
//!
//! The Stage 2 driver. It shares the reference adapters, the orbital window
//! and the quasiparticle solvers with Stage 1, and replaces everything between
//! them: no particle-hole diagonalisation, no excitation densities, no
//! `nS x nS` object anywhere.
//!
//! # What it does not report
//!
//! No Galitskii-Migdal correlation energy. It has an imaginary-axis form, but
//! not one this path computes, and a field holding a number that was never
//! calculated is worse than an absent field. The RPA correlation energy *is*
//! reported, from the adiabatic-connection formula, which the imaginary axis
//! supplies at the cost of one eigendecomposition per quadrature point.
//!
//! # Density fitting is required
//!
//! Contour deformation is built on the three-index tensor. There is no
//! four-centre variant of it, and there would be no point in one: assembling
//! the exact tensor is the cost Stage 2 exists to avoid.

use std::time::Instant;

use anyhow::{bail, ensure, Result};

use super::gw_timings::GwTimings;
use super::imaginary_quadrature::{ImaginaryQuadrature, ImaginaryQuadratureOptions};
use super::orbital_window::OrbitalWindow;
use super::quasiparticle::{
    no_static_shift, solve_quasiparticle_equation, QuasiparticleEnergies,
};
use super::reference::{GwReference, GwSpin};
use super::restricted_driver::{
    kohn_sham_window_for, reference_from_restricted_hartree_fock,
    reference_from_restricted_kohn_sham, window_for, GwOptions,
};
use super::screening_imaginary::{active_pair_factors, ImaginaryAxisScreening};
use super::self_energy_contour::ContourDeformationSelfEnergy;
use super::vxc_correction::kohn_sham_static_shift;
use crate::correlation::dft::RksResult;
use crate::hamiltonian::hartree_fock::RhfResult;
use crate::integrals::ri_jk::InCoreRiJk;
use crate::numeric::memory::default_max_memory_mb;

/// What a contour-deformation GW calculation produces.
#[derive(Clone, Debug)]
pub struct ContourG0W0Result {
    pub quasiparticle: QuasiparticleEnergies,
    /// `Sig_c` on the mean-field energies.
    pub correlation_self_energy: Vec<f64>,
    /// The direct-RPA correlation energy, from the adiabatic-connection
    /// formula on the imaginary axis.
    pub rpa_correlation_energy: f64,
    pub window: OrbitalWindow,
    /// How many imaginary frequencies were used, for the output header.
    pub quadrature_points: usize,
    /// Where the time went, reported by default.
    pub timings: GwTimings,
}

impl ContourG0W0Result {
    fn homo_index(&self) -> usize {
        self.window.active_occupied_count() - 1
    }

    pub fn homo(&self) -> f64 {
        self.quasiparticle.energies[self.homo_index()]
    }

    pub fn lumo(&self) -> f64 {
        self.quasiparticle.energies[self.homo_index() + 1]
    }

    pub fn gap(&self) -> f64 {
        self.lumo() - self.homo()
    }

    pub fn ionisation_potential(&self) -> f64 {
        -self.homo()
    }

    pub fn electron_affinity(&self) -> f64 {
        -self.lumo()
    }
}

/// The shared body: everything after the reference has been adapted.
fn run(
    provider: &InCoreRiJk,
    reference: &GwReference,
    window: &OrbitalWindow,
    static_shift: Vec<f64>,
    options: &GwOptions,
    quadrature_options: &ImaginaryQuadratureOptions,
) -> Result<ContourG0W0Result> {
    ensure!(
        reference.spin == GwSpin::Restricted,
        "the contour-deformation driver is restricted for now; the open-shell screening exists \
         but its imaginary-axis counterpart does not"
    );
    ensure!(
        static_shift.len() == window.active_orbital_count(),
        "the Sig_x - v_xc correction covers {} orbitals but the active window has {}",
        static_shift.len(),
        window.active_orbital_count()
    );

    let overall = Instant::now();
    let mut timings = GwTimings::default();

    let stage = Instant::now();
    let screening =
        ImaginaryAxisScreening::new(provider, reference, &[window.clone(), window.clone()])?;
    let quadrature = ImaginaryQuadrature::new(quadrature_options)?;
    let pair_factors = active_pair_factors(
        provider,
        &reference.coefficients[0],
        window,
        default_max_memory_mb(),
    )?;
    timings.integral_transform = stage.elapsed().as_secs_f64();

    let stage = Instant::now();
    let self_energy = ContourDeformationSelfEnergy::new(
        &screening,
        &quadrature,
        &reference.orbital_energies[0],
        window,
        pair_factors,
        options.g0w0.broadening,
    )?;
    timings.quadrature = stage.elapsed().as_secs_f64();

    let stage = Instant::now();
    let (correlation_self_energy, _) = self_energy.diagonal()?;
    timings.self_energy = stage.elapsed().as_secs_f64();

    let stage = Instant::now();
    let quasiparticle =
        solve_quasiparticle_equation(&self_energy, &static_shift, &options.g0w0.quasiparticle)?;
    timings.quasiparticle = stage.elapsed().as_secs_f64();

    // Free: the self-energy cached everything this needs while building `W`.
    let rpa_correlation_energy = self_energy.rpa_correlation_energy()?;
    timings.total = overall.elapsed().as_secs_f64();

    Ok(ContourG0W0Result {
        quasiparticle,
        correlation_self_energy,
        rpa_correlation_energy,
        window: window.clone(),
        quadrature_points: quadrature.len(),
        timings,
    })
}

/// Contour-deformation GW on a restricted Hartree-Fock reference.
pub fn closed_shell_g0w0_contour(
    result: &RhfResult,
    provider: &InCoreRiJk,
    options: &GwOptions,
    quadrature: &ImaginaryQuadratureOptions,
) -> Result<ContourG0W0Result> {
    let _clock = crate::correlation::gw::clock::GwClock::start();
    let reference = reference_from_restricted_hartree_fock(result)?;
    let window = window_for(result, options)?;
    let shift = no_static_shift(window.active_orbital_count());
    run(provider, &reference, &window, shift, options, quadrature)
}

/// Contour-deformation GW on a restricted Kohn-Sham reference.
pub fn closed_shell_kohn_sham_g0w0_contour(
    result: &RksResult,
    provider: &InCoreRiJk,
    options: &GwOptions,
    quadrature: &ImaginaryQuadratureOptions,
) -> Result<ContourG0W0Result> {
    let _clock = crate::correlation::gw::clock::GwClock::start();
    if result.packed_ao_electron_repulsion_integrals.is_none() {
        bail!(
            "the Sig_x - v_xc correction is still built from exact integrals, so a Kohn-Sham \
             reference must retain its packed AO integrals even on the contour path"
        );
    }
    let reference = reference_from_restricted_kohn_sham(result)?;
    let window = kohn_sham_window_for(result, options)?;
    let shift = kohn_sham_static_shift(result, &window)?;
    run(provider, &reference, &window, shift, options, quadrature)
}
