//! Running a complete absorption-and-emission study from two closures.
//!
//! [`super::emission_spectrum::vibronic_spectra`] assembles the four energies
//! and both vibronic bands from quantities already computed, and computing
//! those quantities is a six-stage job that is easy to get subtly wrong:
//!
//! ```text
//! 1. optimise the ground state                     -> R_gnd, E_gnd(R_gnd)
//! 2. ground-state frequencies at R_gnd             -> modes, ZPE_gnd
//! 3. excited-state gradient at R_gnd               -> vertical absorption
//! 4. optimise the excited state                    -> R_exc, E_exc(R_exc)
//! 5. excited-state frequencies at R_exc            -> modes, ZPE_exc
//! 6. ground-state gradient at R_exc                -> vertical emission
//! ```
//!
//! The crossed pairing in stages 3 and 6 is the part worth stating plainly:
//! absorption needs the **excited** gradient at the **ground** geometry, and
//! emission the **ground** gradient at the **excited** geometry. Both are
//! "the final state's slope at the initial state's geometry", and doing it
//! the other way round produces a spectrum that looks reasonable and has the
//! wrong vibrational structure.
//!
//! # What this costs
//!
//! Both optimized structures need normal modes for the crossed gradients.
//! Supply any available analytical Hessians to [`emission_study_with_hessians`].
//! A gradient-only evaluator uses a finite-difference stencil on its surface.
//! Suppressing the zero-point contribution still requires both mode sets.
//!
//! # State following
//!
//! Stages 4, 5 and 6 follow one root by energy order across many geometries.
//! Nothing here tracks state character, so a surface crossing can move the
//! optimisation onto a different state; the excitation energies reported at
//! each stage are printed so that a discontinuity is visible rather than
//! silent. A caller can share a state tracker across the optimization,
//! Hessian and gradient callbacks.

use anyhow::{ensure, Context, Result};

use super::emission_spectrum::{vibronic_spectra, BandOptions, SpectrumInput, VibronicSpectra};
use crate::normalmode::excited_state_frequencies::{
    excited_state_frequencies_with, from_cartesian_hessian, ThermochemistryConditions,
};
use crate::normalmode::fd_hessian_coloured::HessianAssembly;

/// What the driver needs to evaluate at an arbitrary geometry.
///
/// Both closures take a flattened Cartesian geometry in bohr. `ground` returns
/// the ground state's energy and gradient; `excited` returns the **excited
/// state's own** total energy and gradient -- `E_gnd + omega` and its
/// derivative -- together with the excitation energy at that geometry.
///
/// Keeping them as closures is what makes this independent of method: the
/// same driver runs a Kohn-Sham excited state, a spin-flip state, or a model
/// surface in a test.
pub struct SurfaceEvaluators<'a> {
    #[allow(clippy::type_complexity)]
    pub ground: Box<dyn FnMut(&[f64]) -> Result<(f64, Vec<f64>)> + 'a>,
    #[allow(clippy::type_complexity)]
    pub excited: Box<dyn FnMut(&[f64]) -> Result<ExcitedPoint> + 'a>,
}

/// One evaluation of the excited surface.
#[derive(Clone, Debug)]
pub struct ExcitedPoint {
    /// The excited state's own total energy, `E_gnd + omega`.
    pub total_energy: f64,
    /// Its Cartesian gradient, flattened.
    pub gradient: Vec<f64>,
    /// The excitation energy at this geometry.
    pub excitation_energy: f64,
}

/// How much of the study to run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmissionStudyOptions {
    /// Step for both numerical Hessians, in bohr.
    pub hessian_step_bohr: f64,
    /// Withhold the 0-0 energy rather than reporting it.
    ///
    /// This does **not** skip the Hessians, and cannot: the crossed
    /// Franck-Condon pairing needs a mode set on each surface, so both
    /// frequency calculations are structural rather than optional. Once a
    /// Hessian exists its zero-point energy is free, so the only reason to set
    /// this is to suppress a 0-0 energy built on a geometry you do not trust
    /// -- a saddle point, say, where the zero-point sum includes an imaginary
    /// mode and means nothing.
    ///
    /// If the cost of the excited-state Hessian is the problem, the answer is
    /// the vertical-gradient model, which uses one mode set for both bands;
    /// that is a different approximation, and
    /// `VibronicSpectra::harmonic_discrepancy` is what measures its error.
    pub skip_zero_point: bool,
    pub conditions: ThermochemistryConditions,
    pub bands: BandOptions,
    pub verbosity: u8,
    /// How both numerical Hessians are assembled: dense, or graph-coloured
    /// (`hessian_method = coloured`), which needs one gradient pair per
    /// colour instead of per coordinate on extended molecules.
    pub hessian_assembly: HessianAssembly,
}

impl Default for EmissionStudyOptions {
    fn default() -> Self {
        Self {
            hessian_step_bohr: 5.0e-3,
            skip_zero_point: false,
            conditions: ThermochemistryConditions::default(),
            bands: BandOptions::default(),
            verbosity: 1,
            hessian_assembly: HessianAssembly::Dense,
        }
    }
}

/// The finished study.
pub struct EmissionStudy {
    pub spectra: VibronicSpectra,
    /// The optimised ground-state geometry, flattened Cartesian bohr.
    pub ground_geometry: Vec<f64>,
    /// The optimised excited-state geometry.
    pub excited_geometry: Vec<f64>,
    pub ground_energy: f64,
    pub excited_energy: f64,
    /// Excitation energy at each of the two geometries, in that order. A large
    /// unexplained difference beyond the expected relaxation is the signature
    /// of the optimisation having changed state partway.
    pub excitation_energies: [f64; 2],
    /// Imaginary frequencies found on each surface, when frequencies were
    /// computed. A non-empty list means that geometry is a saddle point, not a
    /// minimum, and the spectrum built on it describes nothing.
    pub ground_imaginary: Vec<f64>,
    pub excited_imaginary: Vec<f64>,
}

impl EmissionStudy {
    /// True when both optimised geometries are genuine minima.
    ///
    /// `None` when frequencies were skipped, since the question cannot be
    /// answered without them.
    pub fn both_are_minima(&self, computed_frequencies: bool) -> Option<bool> {
        computed_frequencies
            .then(|| self.ground_imaginary.is_empty() && self.excited_imaginary.is_empty())
    }
}

/// Optional, unweighted total Cartesian Hessians in hartree/bohr², each
/// at the corresponding optimized geometry. An absent matrix requests
/// differentiation of the gradient for that surface only.
#[derive(Default)]
pub struct EmissionHessians {
    pub ground: Option<ndarray::Array2<f64>>,
    pub excited: Option<ndarray::Array2<f64>>,
}

/// Runs the whole study from two optimised geometries using only gradients.
/// For analytical force constants see [`emission_study_with_hessians`].
///
/// The geometries are taken as given rather than optimised here: geometry
/// optimisation belongs to the optimiser module and every caller already has
/// a preferred driver for it, so requiring converged inputs keeps this
/// function about the spectroscopy. Passing unconverged geometries is not an
/// error the code can detect, but the imaginary frequencies it reports will
/// say so when frequencies are computed.
///
/// `masses_amu` is one mass per atom.
pub fn emission_study(
    ground_geometry: Vec<f64>,
    excited_geometry: Vec<f64>,
    masses_amu: &[f64],
    evaluators: SurfaceEvaluators<'_>,
    options: EmissionStudyOptions,
) -> Result<EmissionStudy> {
    emission_study_with_hessians(
        ground_geometry,
        excited_geometry,
        masses_amu,
        evaluators,
        options,
        EmissionHessians::default(),
    )
}

/// Calculate both bands with force constants supplied independently for
/// each surface. Gradient callbacks still evaluate the vertical points
/// and the crossed forces. Do not displace a geometry with a known Hessian.
pub fn emission_study_with_hessians(
    ground_geometry: Vec<f64>,
    excited_geometry: Vec<f64>,
    masses_amu: &[f64],
    mut evaluators: SurfaceEvaluators<'_>,
    options: EmissionStudyOptions,
    hessians: EmissionHessians,
) -> Result<EmissionStudy> {
    ensure!(
        ground_geometry.len() == excited_geometry.len(),
        "the two geometries have different numbers of coordinates"
    );
    ensure!(
        ground_geometry.len() == 3 * masses_amu.len(),
        "{} coordinates for {} atoms",
        ground_geometry.len(),
        masses_amu.len()
    );

    let say = |stage: &str| {
        if options.verbosity > 0 {
            println!("Emission study: {stage}");
        }
    };

    // Use one AMG reference across the two surfaces and both Hessians.
    let _grid = crate::correlation::dft::TrajectoryGridFreeze::if_unscoped();
    // Stage 1 and 3: the ground geometry, and the excited state's slope there.
    say("excited-state gradient at the ground-state geometry");
    let (ground_energy, _) = (evaluators.ground)(&ground_geometry)
        .context("the ground state failed at its own geometry")?;
    let absorption_point = (evaluators.excited)(&ground_geometry)
        .context("the excited state failed at the ground-state geometry")?;

    // Stage 4 and 6: the excited geometry, and the ground state's slope there.
    say("ground-state gradient at the excited-state geometry");
    let (_, ground_gradient_at_excited) = (evaluators.ground)(&excited_geometry)
        .context("the ground state failed at the excited-state geometry")?;
    let emission_point = (evaluators.excited)(&excited_geometry)
        .context("the excited state failed at its own geometry")?;

    let adiabatic = emission_point.total_energy - ground_energy;

    // Stages 2 and 5. The supplied force constants are d²E_0 and
    // d²(E_0 + omega), each evaluated at its own minimum.
    let modes = |coordinates: &[f64],
                 matrix: Option<ndarray::Array2<f64>>,
                 gradient: &mut dyn FnMut(&[f64]) -> Result<Vec<f64>>| {
        if let Some(h) = matrix {
            from_cartesian_hessian(coordinates, masses_amu, options.conditions, h)
        } else {
            excited_state_frequencies_with(
                coordinates,
                masses_amu,
                options.hessian_step_bohr,
                options.conditions,
                options.verbosity.saturating_sub(1),
                options.hessian_assembly,
                gradient,
            )
        }
    };
    say("ground-state frequencies");
    let g = modes(&ground_geometry, hessians.ground, &mut |coordinates| {
        Ok((evaluators.ground)(coordinates)?.1)
    })
    .context("the ground-state frequency calculation failed")?;
    say("excited-state frequencies");
    let e = modes(&excited_geometry, hessians.excited, &mut |coordinates| {
        Ok((evaluators.excited)(coordinates)?.gradient)
    })
    .context("the excited-state frequency calculation failed")?;
    let ground_frequencies = all_frequencies_cm1(&g);
    let excited_frequencies = all_frequencies_cm1(&e);
    let ground_zero_point = (!options.skip_zero_point).then_some(g.zero_point_energy);
    let excited_zero_point = (!options.skip_zero_point).then_some(e.zero_point_energy);
    let ground_imaginary = g.imaginary_cm1;
    let excited_imaginary = e.imaginary_cm1;

    let input = SpectrumInput {
        ground_modes: &g.normal_modes.modes,
        ground_frequencies_cm1: &ground_frequencies,
        ground_vibrations: &g.vibrations,
        excited_modes: &e.normal_modes.modes,
        excited_frequencies_cm1: &excited_frequencies,
        excited_vibrations: &e.vibrations,
        excited_gradient_at_ground: &absorption_point.gradient,
        ground_gradient_at_excited: &ground_gradient_at_excited,
        masses_amu,
        vertical_absorption: absorption_point.excitation_energy,
        vertical_emission: emission_point.excitation_energy,
        adiabatic_energy: adiabatic,
        ground_zero_point,
        excited_zero_point,
    };
    let spectra = vibronic_spectra(&input, options.bands)?;

    Ok(EmissionStudy {
        spectra,
        ground_geometry,
        excited_geometry,
        ground_energy,
        excited_energy: emission_point.total_energy,
        excitation_energies: [
            absorption_point.excitation_energy,
            emission_point.excitation_energy,
        ],
        ground_imaginary,
        excited_imaginary,
    })
}

/// Frequencies of every mode in cm^-1, indexed to match the mode columns.
///
/// [`crate::normalmode::excited_state_frequencies::ExcitedStateFrequencies`]
/// reports only the vibrational ones, but the Franck-Condon projection indexes
/// into the full mode list, so the full list is what it needs.
fn all_frequencies_cm1(
    result: &crate::normalmode::excited_state_frequencies::ExcitedStateFrequencies,
) -> Vec<f64> {
    crate::normalmode::thermofuncs::freqs_au_to_cm1(&result.normal_modes.frequencies_au)
}
