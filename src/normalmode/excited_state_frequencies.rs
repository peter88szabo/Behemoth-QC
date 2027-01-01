//! Vibrational frequencies from a Cartesian Hessian or a gradient callback.
//!
//! Once a state has an analytic gradient, its Hessian follows by finite
//! difference of that gradient, and everything a ground-state frequency
//! calculation produces follows from the Hessian: frequencies, normal modes,
//! zero-point energy, and thermochemistry on the excited surface.
//!
//! # What this is for
//!
//! Three things that are otherwise out of reach.
//!
//! * **Confirming a minimum.** An excited-state geometry optimisation stops
//!   where the gradient vanishes, which is equally true of a saddle point. Only
//!   the frequencies distinguish them, and excited-state surfaces have far more
//!   saddle points than ground-state ones -- avoided crossings put them there.
//!
//! * **The 0-0 energy.** The quantity experiment reports is the adiabatic
//!   excitation energy with zero-point energy on both surfaces,
//!   `E_00 = dE_adiabatic + ZPE_excited - ZPE_ground`. The correction is a few
//!   tenths of an electron-volt and does not cancel, because excitation usually
//!   weakens bonds and lowers frequencies.
//!
//! * **Duschinsky rotation.** [`crate::normalmode::vibronic::duschinsky`] needs
//!   a full mode set on each surface. This produces the excited one.
//!
//! # Cost, and why the step matters
//!
//! `6N` excited-state gradients for `N` atoms, each a full response solve
//! followed by a Z-vector equation. That is the expensive part, and it is why
//! the step size deserves thought rather than a default: too large and
//! anharmonicity contaminates the second derivative, too small and the
//! response solver's own convergence threshold dominates. The gradients here
//! are converged far less tightly than an SCF energy, so the usual
//! ground-state step of a few thousandths of a bohr is on the small side;
//! `5e-3` is a reasonable starting point, and the residual translation and
//! rotation frequencies, reported as
//! [`ExcitedStateFrequencies::residual_translation_rotation_cm1`], are the
//! diagnostic that says whether it was small enough.

use anyhow::{ensure, Result};
use ndarray::Array2;

use crate::normalmode::fd_hessian_coloured::{assemble_numerical_hessian, HessianAssembly};
use crate::normalmode::thermofuncs::{brot_from_coords, eval_thermo, freqs_au_to_cm1, ThermoResults};
use crate::normalmode::{normal_modes, NormalModeResult};

/// Conditions for the thermochemistry that accompanies the frequencies.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermochemistryConditions {
    pub temperature_kelvin: f64,
    pub pressure_pascal: f64,
    /// Frequencies below this are raised to it before entering the vibrational
    /// partition function, which keeps a near-zero mode from contributing an
    /// unbounded entropy.
    pub frequency_cutoff_cm1: f64,
}

impl Default for ThermochemistryConditions {
    fn default() -> Self {
        Self {
            temperature_kelvin: 298.15,
            pressure_pascal: 101_325.0,
            frequency_cutoff_cm1: 100.0,
        }
    }
}

/// A frequency calculation on an excited state.
#[derive(Debug, Clone)]
pub struct ExcitedStateFrequencies {
    /// The full normal-mode analysis, including the translations and rotations
    /// the Eckart projection separates out.
    pub normal_modes: NormalModeResult,
    /// The Cartesian Hessian in hartree per bohr squared, symmetrised.
    pub hessian: Array2<f64>,
    /// Indices of the genuine vibrations, from the Eckart classification.
    pub vibrations: Vec<usize>,
    /// The vibrational frequencies in cm^-1, in the order of `vibrations`.
    pub frequencies_cm1: Vec<f64>,
    /// Frequencies the analysis found to be imaginary, in cm^-1 and reported
    /// as negative numbers. Empty at a genuine minimum; one entry at a
    /// transition state on the excited surface.
    pub imaginary_cm1: Vec<f64>,
    /// Zero-point vibrational energy in hartree.
    pub zero_point_energy: f64,
    /// Thermochemistry on the excited surface at the requested conditions.
    pub thermochemistry: ThermoResults,
    /// The frequencies the Eckart projection classified as translation and
    /// rotation, in cm^-1.
    ///
    /// These would be exactly zero for an exact Hessian at a stationary point,
    /// so what they actually come out as measures everything that went wrong:
    /// noise in the individual gradients, anharmonicity picked up by too large
    /// a step, and any residual gradient at a geometry that was not fully
    /// optimised. A few cm^-1 is normal; tens of cm^-1 means the lowest real
    /// vibrations are not converged either, since the same error contaminates
    /// them.
    pub residual_translation_rotation_cm1: Vec<f64>,
}

impl ExcitedStateFrequencies {
    /// Whether every vibration came out real, which is what a minimum looks
    /// like.
    pub fn is_minimum(&self) -> bool {
        self.imaginary_cm1.is_empty()
    }

    /// The zero-point correction to an adiabatic excitation energy,
    /// `ZPE_excited - ZPE_ground`, in hartree. Both arguments come from this
    /// same routine run on the two surfaces.
    pub fn zero_point_correction_to(&self, ground_state: &Self) -> f64 {
        self.zero_point_energy - ground_state.zero_point_energy
    }
}

/// Frequencies, zero-point energy and thermochemistry on an excited surface.
///
/// `gradient_fn` must return the excited state's total Cartesian gradient --
/// ground state plus excitation, which is
/// [`crate::hamiltonian::tddft::UnrestrictedExcitedStateGradientResult::total`]
/// -- flattened as `x0,y0,z0,x1,...`, for the displaced geometry it is given.
/// It is the caller's job to keep the same root throughout: a naive root
/// index can swap states at a displaced geometry, and the resulting Hessian is
/// meaningless. A root swap shows up as a badly non-zero residual translation
/// or rotation frequency, since a gradient discontinuity is not a second
/// derivative of anything.
///
/// `masses_amu` is one mass per atom; `coords_bohr` is the flattened geometry,
/// which must be a stationary point of the same state, or the frequencies
/// describe nothing.
pub fn excited_state_frequencies<F>(
    coords_bohr: &[f64],
    masses_amu: &[f64],
    step_bohr: f64,
    conditions: ThermochemistryConditions,
    verbosity: u8,
    gradient_fn: F,
) -> Result<ExcitedStateFrequencies>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>>,
{
    excited_state_frequencies_with(
        coords_bohr,
        masses_amu,
        step_bohr,
        conditions,
        verbosity,
        HessianAssembly::Dense,
        gradient_fn,
    )
}

/// [`excited_state_frequencies`] with a chosen finite-difference assembly:
/// dense, or graph-coloured (`hessian_method = coloured`), which needs one
/// gradient pair per colour instead of per coordinate on extended molecules.
pub fn excited_state_frequencies_with<F>(
    coords_bohr: &[f64],
    masses_amu: &[f64],
    step_bohr: f64,
    conditions: ThermochemistryConditions,
    verbosity: u8,
    assembly: HessianAssembly,
    gradient_fn: F,
) -> Result<ExcitedStateFrequencies>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>>,
{
    check_inputs(coords_bohr, masses_amu, conditions)?;
    let hessian =
        assemble_numerical_hessian(coords_bohr, step_bohr, verbosity, assembly, gradient_fn)?;

    from_cartesian_hessian(coords_bohr, masses_amu, conditions, hessian)
}

fn check_inputs(
    coords_bohr: &[f64],
    masses_amu: &[f64],
    conditions: ThermochemistryConditions,
) -> Result<()> {
    ensure!(
        coords_bohr.len() == 3 * masses_amu.len(),
        "{} coordinates for {} atoms",
        coords_bohr.len(),
        masses_amu.len()
    );
    ensure!(
        !masses_amu.is_empty(),
        "a frequency calculation needs atoms"
    );
    ensure!(
        conditions.temperature_kelvin > 0.0,
        "the temperature must be positive"
    );
    Ok(())
}

/// Use the same Eckart projection, vibrational classification and zero-point
/// convention for analytical and finite-difference force constants. The
/// matrix is the total surface curvature in hartree/bohr², ordered by atom
/// and Cartesian component. Mass weighting is applied exactly once.
pub(crate) fn from_cartesian_hessian(
    coords_bohr: &[f64],
    masses_amu: &[f64],
    conditions: ThermochemistryConditions,
    hessian: Array2<f64>,
) -> Result<ExcitedStateFrequencies> {
    check_inputs(coords_bohr, masses_amu, conditions)?;
    ensure!(
        hessian.iter().all(|v| v.is_finite()),
        "a surface Hessian contains nonfinite force constants"
    );
    let linear = crate::molecule::detect_linear(coords_bohr, 1.0e-6);
    let normal_modes = normal_modes(masses_amu, &hessian, linear, coords_bohr)?;

    let all_cm1 = freqs_au_to_cm1(&normal_modes.frequencies_au);
    let vibrations = normal_modes.positive_indices.clone();
    let frequencies_cm1: Vec<f64> = vibrations.iter().map(|&i| all_cm1[i]).collect();
    let imaginary_cm1: Vec<f64> = normal_modes
        .negative_indices
        .iter()
        .map(|&i| all_cm1[i])
        .collect();
    let residual_translation_rotation_cm1 = freqs_au_to_cm1(&normal_modes.low_frequencies_au);

    let coords: Vec<[f64; 3]> = coords_bohr
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .collect();
    let rotational_constants = brot_from_coords(&coords, masses_amu);
    let symmetry_number = crate::normalmode::thermofuncs::symmetry_number_from_coords(&coords, masses_amu);
    let total_mass: f64 = masses_amu.iter().sum();
    // Multiplicity one: the excited state's own spin multiplicity only shifts
    // the electronic partition function by a constant, which cancels out of
    // every difference this is used for.
    let thermochemistry = eval_thermo(
        &frequencies_cm1,
        &rotational_constants,
        symmetry_number,
        total_mass,
        1.0,
        conditions.temperature_kelvin,
        conditions.pressure_pascal,
        conditions.frequency_cutoff_cm1,
    );

    Ok(ExcitedStateFrequencies {
        zero_point_energy: thermochemistry.zpe,
        thermochemistry,
        hessian,
        vibrations,
        frequencies_cm1,
        imaginary_cm1,
        normal_modes,
        residual_translation_rotation_cm1,
    })
}
