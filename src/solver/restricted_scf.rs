//! Method-independent restricted self-consistent-field iteration.
//!
//! Hartree-Fock and restricted Kohn-Sham methods differ in how they construct
//! the density-dependent effective matrix and electronic energy.  Everything
//! else in a closed-shell restricted iteration belongs here: commutator
//! residuals, DIIS or Broyden acceleration, generalized diagonalization,
//! density construction, convergence tests, and iteration accounting.

use anyhow::{bail, Context, Result};
use ndarray::Array2;

use crate::lowdin_gendiag::diag_in_orthonormal_basis_divide_conquer_with_linalg;
use crate::numeric::linalg::{
    flatten_array2_row_major, orthonormal_commutator_error_array2, symmetrize_in_place_array2,
    unflatten_square_array2, LinAlg,
};
use crate::solver::broyden::Broyden;
use crate::solver::diis::Diis;
use crate::solver::kalman_diis::{KalmanDiis, KalmanDiisMode, KalmanDiisOptions, pack_fock, unpack_fock};

#[path = "restricted_fixed_point.rs"]
mod fixed_point;
pub(crate) use fixed_point::physical_orbitals;

#[path = "restricted_scf_rescue.rs"]
mod rescue;
pub(crate) use rescue::rescue_restricted_scf;

#[cfg(test)]
#[path = "restricted_fixed_point_tests.rs"]
mod fixed_point_tests;

/// Iterative accelerator applied to a restricted SCF fixed-point problem.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScfAcceleratorKind {
    /// Ordinary Roothaan iteration with optional density damping.
    None,
    /// Conventional Pulay effective-matrix DIIS.
    Diis,
    /// Pulay DIIS with residual monitoring and automatic history restart.
    #[default]
    AdaptiveDiis,
    /// Modified Broyden mixing of the symmetric AO density.
    Broyden,
}

impl ScfAcceleratorKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Diis => "Pulay DIIS",
            Self::AdaptiveDiis => "adaptive Pulay DIIS",
            Self::Broyden => "modified Broyden density mixing",
        }
    }
}

/// Method-independent settings controlling restricted SCF convergence.
#[derive(Clone, Debug)]
pub struct RestrictedScfOptions {
    /// Settings for detecting a DIIS SCF that has failed.
    ///
    /// Every field is reachable from the input file as `scf_stall_<field>`, so
    /// a difficult system can be tuned without rebuilding. The rescue itself is
    /// governed separately by [`Self::scf_direct_minimisation_fallback`]:
    /// this only decides *when* it engages. See
    /// [`crate::solver::scf_stall_detector`].
    pub scf_stall: crate::solver::scf_stall_detector::StallDetectorOptions,

    pub method_name: &'static str,
    pub max_iterations: usize,
    pub energy_tolerance: f64,
    pub density_tolerance: f64,
    pub use_acceleration: bool,
    pub accelerator: ScfAcceleratorKind,
    pub diis_start_iteration: usize,
    pub diis_subspace: usize,
    pub diis_damping: f64,
    pub density_damping: f64,
    pub broyden_beta: f64,
    pub diis_watchdog_cycles: usize,
    /// Virtual-orbital level shift in Hartree, zero to disable.
    pub level_shift: f64,
    /// Orbital-gradient RMS below which the level shift is removed.
    pub level_shift_removal_threshold: f64,
    /// Required root mean square orbital gradient in the orthonormal basis.
    pub orbital_gradient_tolerance: f64,
}

impl RestrictedScfOptions {
    /// Rejects convergence settings that cannot define a stable SCF update.
    ///
    /// Keeping these checks beside the common iteration code ensures every
    /// present and future restricted method applies the same interpretation
    /// to tolerances, damping factors, and accelerator history controls.
    pub fn validate(&self) -> Result<()> {
        if self.max_iterations == 0 {
            bail!(
                "{} max_iterations must be greater than zero",
                self.method_name
            );
        }
        if !self.energy_tolerance.is_finite() || self.energy_tolerance <= 0.0 {
            bail!(
                "{} energy_tolerance must be finite and positive",
                self.method_name
            );
        }
        if !self.density_tolerance.is_finite() || self.density_tolerance <= 0.0 {
            bail!(
                "{} density_tolerance must be finite and positive",
                self.method_name
            );
        }
        if self.use_acceleration
            && matches!(
                self.accelerator,
                ScfAcceleratorKind::Diis | ScfAcceleratorKind::AdaptiveDiis
            )
            && self.diis_subspace < 2
        {
            bail!(
                "{} diis_subspace must be at least two when DIIS is enabled",
                self.method_name
            );
        }
        if self.diis_start_iteration == 0 {
            bail!(
                "{} diis_start_iteration must be greater than zero",
                self.method_name
            );
        }
        if !self.diis_damping.is_finite() || !(0.0..1.0).contains(&self.diis_damping) {
            bail!(
                "{} diis_damping must be finite and in [0,1)",
                self.method_name
            );
        }
        if !self.density_damping.is_finite() || !(0.0..1.0).contains(&self.density_damping) {
            bail!(
                "{} density_damping must be finite and in [0,1)",
                self.method_name
            );
        }
        if !self.broyden_beta.is_finite() || self.broyden_beta <= 0.0 || self.broyden_beta > 1.0 {
            bail!(
                "{} broyden_beta must be finite and in (0,1]",
                self.method_name
            );
        }
        if !self.level_shift.is_finite() || self.level_shift < 0.0 {
            bail!(
                "{} level_shift must be finite and nonnegative",
                self.method_name
            );
        }
        if !self.level_shift_removal_threshold.is_finite() || self.level_shift_removal_threshold < 0.0 {
            bail!(
                "{} level_shift_removal_threshold must be finite and nonnegative",
                self.method_name
            );
        }
        if !self.orbital_gradient_tolerance.is_finite() || self.orbital_gradient_tolerance <= 0.0 {
            bail!(
                "{} orbital_gradient_tolerance must be finite and positive",
                self.method_name
            );
        }
        if self.diis_watchdog_cycles == 0 {
            bail!(
                "{} diis_watchdog_cycles must be greater than zero",
                self.method_name
            );
        }
        Ok(())
    }
}

/// Method-specific values returned by an effective-matrix build.
pub struct RestrictedScfBuild<T> {
    pub effective_matrix: Array2<f64>,
    pub electronic_energy: f64,
    pub method_data: T,
}

/// Density and optional orbital factorization supplied to a method build.
///
/// The orbital coefficients are present only when the density is exactly the
/// closed-shell projector formed from those orbitals. Methods that evaluate a
/// real-space density can then use the lower-rank occupied-orbital expression.
/// Density damping and Broyden mixing deliberately suppress this shortcut.
pub struct RestrictedScfBuildInput<'a> {
    pub density: &'a Array2<f64>,
    pub molecular_orbitals: Option<&'a Array2<f64>>,
    pub occupied_orbitals: usize,
}

/// Common diagnostics for one completed restricted density update.
#[derive(Clone, Debug)]
pub struct RestrictedScfIteration {
    pub iteration: usize,
    pub total_energy: f64,
    pub electronic_energy: f64,
    pub energy_change: f64,
    pub density_rms: f64,
    pub commutator_rms: f64,
}

/// Converged common state plus the final method-specific build data.
pub struct RestrictedScfResult<T> {
    /// `None` when the fixed point was reached.
    ///
    /// A non-convergent SCF used to be an error, which discarded the orbitals
    /// it had reached. Returning them instead is what lets a caller fall back
    /// to direct energy minimisation from the point DIIS gave up at, rather
    /// than restarting from the guess. Callers that have no fallback bail on
    /// this exact message, so the observable behaviour is unchanged for them.
    pub failure: Option<String>,
    pub total_energy: f64,
    pub electronic_energy: f64,
    pub orbital_energies: Vec<f64>,
    pub molecular_orbitals: Array2<f64>,
    pub density: Array2<f64>,
    pub final_build: RestrictedScfBuild<T>,
    pub iterations: Vec<RestrictedScfIteration>,
    pub diagonalization_seconds: f64,
    pub residual_seconds: f64,
    pub acceleration_seconds: f64,
    pub density_seconds: f64,
}

/// Runs one closed-shell restricted SCF fixed-point problem.
#[allow(clippy::too_many_arguments)]
pub fn run_restricted_scf<T, Build, Observe>(
    linalg: &LinAlg,
    overlap: &Array2<f64>,
    orthogonalizer: &Array2<f64>,
    occupied_orbitals: usize,
    initial_density: Array2<f64>,
    energy_offset: f64,
    options: &RestrictedScfOptions,
    build: Build,
    observe: Observe,
) -> Result<RestrictedScfResult<T>>
where
    Build: for<'a> FnMut(RestrictedScfBuildInput<'a>) -> Result<RestrictedScfBuild<T>>,
    Observe: FnMut(&RestrictedScfIteration, &T),
{
    run_restricted_scf_with_kalman(linalg, overlap, orthogonalizer, occupied_orbitals,
        initial_density, energy_offset, options, None, build, observe)
}

/// Runs the zero-temperature, closed-shell Aufbau iteration, optionally
/// accelerating trial matrices with a Kalman controller. Energies and the
/// orthonormal commutator are in Hartree. The AO density carries two electrons
/// per occupied spatial orbital. A successful result satisfies the energy,
/// density and physical residual tolerances together and passes a separate
/// occupied-space check on the rebuilt matrix. This tests a fixed point, not
/// global minimality or stability against spin symmetry breaking.
#[allow(clippy::too_many_arguments)]
pub fn run_restricted_scf_with_kalman<T, Build, Observe>(
    linalg: &LinAlg,
    overlap: &Array2<f64>,
    orthogonalizer: &Array2<f64>,
    occupied_orbitals: usize,
    initial_density: Array2<f64>,
    energy_offset: f64,
    options: &RestrictedScfOptions,
    kalman_options: Option<&KalmanDiisOptions>,
    mut build: Build,
    mut observe: Observe,
) -> Result<RestrictedScfResult<T>>
where
    Build: for<'a> FnMut(RestrictedScfBuildInput<'a>) -> Result<RestrictedScfBuild<T>>,
    Observe: FnMut(&RestrictedScfIteration, &T),
{
    options.validate()?;
    validate_dimensions(overlap, orthogonalizer, &initial_density, occupied_orbitals)?;
    if kalman_options.is_some() && (!options.use_acceleration
        || !matches!(options.accelerator, ScfAcceleratorKind::Diis | ScfAcceleratorKind::AdaptiveDiis)
        || options.density_damping != 0.0 || options.level_shift != 0.0) {
        bail!("Kalman SCF requires DIIS, zero density damping and zero level shift in this initial implementation");
    }
    let mut kalman = kalman_options.map(|settings| KalmanDiis::new(settings.clone())).transpose()?;
    let mut last_trial_matrix: Option<Array2<f64>> = None;
    let lift = kalman_options.filter(|o| matches!(o.mode,
        KalmanDiisMode::Response | KalmanDiisMode::Inverse | KalmanDiisMode::DirectionBank))
        .map(|_| linalg.matmul(overlap, orthogonalizer));
    let mut accelerator = ScfConvergenceAccelerator::new(overlap.nrows(), options)?;
    let mut density = initial_density;
    let mut current_build = build(RestrictedScfBuildInput {
        density: &density,
        molecular_orbitals: None,
        occupied_orbitals,
    })?;
    let mut previous_energy: Option<f64> = None;
    let mut iterations = Vec::with_capacity(options.max_iterations);
    let mut diagonalization_seconds = 0.0;
    let residual_start = std::time::Instant::now();
    let mut input_error = orthonormal_commutator_error_array2(
            linalg,
            &current_build.effective_matrix,
            &density,
            overlap,
            orthogonalizer,
        )?;
    let mut residual_seconds = residual_start.elapsed().as_secs_f64();
    let mut acceleration_seconds = 0.0;
    let mut density_seconds = 0.0;
    // The last diagonalisation's orbitals, kept for the non-convergent exit.
    // Moved in at the end of the loop body, after every use, so a converging
    // run never pays for a copy.
    let mut last_orbitals: Option<(Vec<f64>, Array2<f64>)> = None;

    // Handover state for the rescue: the lowest determinant seen, and the
    // verdict of the stall tests if they conclude DIIS has failed. See
    // [`crate::solver::scf_stall_detector`].
    let mut best_determinant: Option<(f64, Vec<f64>, Array2<f64>, Array2<f64>)> = None;
    let mut stall: Option<crate::solver::scf_stall_detector::StallVerdict> = None;
    let stall_options = crate::solver::scf_stall_detector::StallDetectorOptions {
        // The plateau test scales with whatever convergence the caller asked
        // for, so the SCF's own threshold wins over any carried value.
        density_tolerance: options.density_tolerance,
        ..options.scf_stall.clone()
    };
    for iteration in 1..=options.max_iterations {
        let acceleration_start = std::time::Instant::now();
        let input_residual = vector_rms(&input_error);
        let mut diagonalization_matrix = accelerator.matrix_for_diagonalization(
            iteration,
            &current_build.effective_matrix,
            input_error,
            options,
        )?;
        if let Some(controller) = kalman.as_mut() {
            if controller.mode() == KalmanDiisMode::Coefficients
                && iteration >= options.diis_start_iteration {
                let settings=kalman_options.expect("coefficient mode has settings");
                if let Some(diis)=accelerator.diis.as_mut() {
                    if let Some(values)=diis.extrapolate_gaussian(options.diis_damping,
                        settings.ridge,settings.carry_coefficients) {
                        diagonalization_matrix=unflatten_square_array2(&values,overlap.nrows())?;
                        symmetrize_in_place_array2(&mut diagonalization_matrix);
                    }
                }
            }
            let regularized = controller.mode() == KalmanDiisMode::RiskDiis && controller.is_ready();
            if (controller.scales_diis() || regularized) && iteration >= options.diis_start_iteration {
                if let Some(diis) = accelerator.diis.as_ref() {
                    let ridge = if regularized { controller.relative_ridge() } else { 0.0 };
                    if let Some(values) = diis.extrapolate_conditioned(options.diis_damping,
                        ridge, controller.scales_diis()) {
                        diagonalization_matrix = unflatten_square_array2(&values, overlap.nrows())?;
                        symmetrize_in_place_array2(&mut diagonalization_matrix);
                    }
                }
            }
            if let Some(previous_trial) = last_trial_matrix.as_ref() {
                let candidate = packed_orthonormal_fock(linalg, &diagonalization_matrix, orthogonalizer);
                if let Some(proposal) = controller.propose(&candidate) {
                    if let Some(alpha) = proposal.diis_fraction {
                        if alpha != 1.0 {
                            diagonalization_matrix = previous_trial*(1.0-alpha) + diagonalization_matrix*alpha;
                        }
                    } else {
                        let delta = unpack_fock(&proposal.displacement, orthogonalizer.ncols());
                        let sx = lift.as_ref().expect("response mode prepares the AO lift");
                        let first = linalg.matmul(sx, &delta);
                        let delta_ao = linalg.matmul_views(first.view(), sx.t());
                        diagonalization_matrix = previous_trial + &delta_ao;
                        symmetrize_in_place_array2(&mut diagonalization_matrix);
                    }
                }
            }
        }
        if options.level_shift > 0.0 && input_residual > options.level_shift_removal_threshold {
            apply_closed_shell_level_shift(
                linalg,
                &mut diagonalization_matrix,
                &density,
                overlap,
                options.level_shift,
            );
        }

        acceleration_seconds += acceleration_start.elapsed().as_secs_f64();
        let diagonalization_start = std::time::Instant::now();
        let (orbital_energies, molecular_orbitals) = diag_in_orthonormal_basis_divide_conquer_with_linalg(
            linalg,
            &diagonalization_matrix,
            orthogonalizer,
            1,
        )
        .with_context(|| {
            format!(
                "failed to diagonalize the {} effective matrix at iteration {iteration}",
                options.method_name
            )
        })?;
        diagonalization_seconds += diagonalization_start.elapsed().as_secs_f64();
        let density_start = std::time::Instant::now();
        let roothaan_density = closed_shell_density(&molecular_orbitals, occupied_orbitals)?;
        // Damping and Broyden can leave a commuting but fractional density.
        // Once the input residual is small, try a whole determinant again.
        // Even a large change here must pass all convergence tests below.
        let mixed = options.density_damping != 0.0
            || (options.use_acceleration && options.accelerator == ScfAcceleratorKind::Broyden);
        let orbitals_reproduce_density = !mixed
            || (iteration > 1 && input_residual < options.orbital_gradient_tolerance);
        let new_density = if orbitals_reproduce_density {
            roothaan_density
        } else {
            accelerator.updated_density(&density, &roothaan_density, options)?
        };
        density_seconds += density_start.elapsed().as_secs_f64();
        let new_build = build(RestrictedScfBuildInput {
            density: &new_density,
            molecular_orbitals: orbitals_reproduce_density.then_some(&molecular_orbitals),
            occupied_orbitals,
        })?;
        let total_energy = new_build.electronic_energy + energy_offset;
        let energy_change = previous_energy
            .map(|old| (total_energy - old).abs())
            .unwrap_or(f64::INFINITY);
        let density_rms = density_rms_change(&density, &new_density)?;
        let residual_start = std::time::Instant::now();
        let output_error = orthonormal_commutator_error_array2(
            linalg,
            &new_build.effective_matrix,
            &new_density,
            overlap,
            orthogonalizer,
        )?;
        let commutator_rms = vector_rms(&output_error);
        residual_seconds += residual_start.elapsed().as_secs_f64();
        if let Some(controller) = kalman.as_mut().filter(|controller| controller.uses_model()) {
            // Only matching COMPLETED trial/rebuilt pairs are observations.
            // The Coulomb-only initial bootstrap is not a standalone datum.
            controller.observe_actual(iteration, 0,
                packed_orthonormal_fock(linalg, &diagonalization_matrix, orthogonalizer),
                packed_orthonormal_fock(linalg, &new_build.effective_matrix, orthogonalizer),
                commutator_rms)?;
            last_trial_matrix = Some(diagonalization_matrix);
        }
        let record = RestrictedScfIteration {
            iteration,
            total_energy,
            electronic_energy: new_build.electronic_energy,
            energy_change,
            density_rms,
            commutator_rms,
        };
        observe(&record, &new_build.method_data);
        iterations.push(record);

        // Delta E and [F,P] can both vanish for a two-cycle of commuting
        // projectors. Small mixed steps alone also say nothing about [F,P].
        // Test the actual determinant against an unshifted Aufbau update
        // before publishing any orbital energies to post-SCF consumers.
        if orbitals_reproduce_density
            && energy_change < options.energy_tolerance
            && density_rms < options.density_tolerance
            && commutator_rms < options.orbital_gradient_tolerance
        {
            let start = std::time::Instant::now();
            let verified = physical_orbitals(
                linalg,
                &new_build.effective_matrix,
                &molecular_orbitals,
                occupied_orbitals,
                options.density_tolerance,
            )?;
            diagonalization_seconds += start.elapsed().as_secs_f64();
            if let Some((orbital_energies, molecular_orbitals)) = verified {
                return Ok(RestrictedScfResult {
                    failure: None,
                    total_energy,
                    electronic_energy: new_build.electronic_energy,
                    orbital_energies,
                    molecular_orbitals,
                    density: new_density,
                    final_build: new_build,
                    iterations,
                    diagonalization_seconds,
                    residual_seconds,
                    acceleration_seconds,
                    density_seconds,
                });
            }
        }

        if best_determinant
            .as_ref()
            .is_none_or(|(energy, _, _, _)| total_energy < *energy)
        {
            best_determinant = Some((
                total_energy,
                orbital_energies.to_vec(),
                // Standard layout: these become restart orbitals, and the
                // energy accumulators index their densities as flat slices.
                molecular_orbitals.as_standard_layout().into_owned(),
                new_density.as_standard_layout().into_owned(),
            ));
        }
        if options.scf_stall.enabled {
            let progress: Vec<crate::solver::scf_stall_detector::ScfProgress> = iterations
                .iter()
                .map(|step| crate::solver::scf_stall_detector::ScfProgress {
                    total_energy: step.total_energy,
                    density_rms: step.density_rms,
                    commutator_rms: step.commutator_rms,
                })
                .collect();
            if let Some(verdict) =
                crate::solver::scf_stall_detector::detect(&progress, &stall_options)
            {
                stall = Some(verdict);
                last_orbitals = Some((orbital_energies.to_vec(), molecular_orbitals));
                density = new_density;
                current_build = new_build;
                break;
            }
        }
        last_orbitals = Some((orbital_energies.to_vec(), molecular_orbitals));
        density = new_density;
        current_build = new_build;
        // This exact raw F/D pair is the next iteration's input. Reuse its
        // already evaluated commutator instead of repeating six GEMMs.
        input_error = output_error;
        previous_energy = Some(total_energy);
    }

    let last = iterations
        .last()
        .expect("restricted SCF performs at least one iteration");
    let failure = match &stall {
        Some(verdict) => format!(
            "{} stalled at iteration {} ({}): {}",
            options.method_name, verdict.iteration, verdict.trigger, verdict.evidence
        ),
        None => format!(
            "{} did not converge in {} iterations: delta E={:.6e}, RMS delta P={:.6e}, RMS commutator={:.6e}",
            options.method_name,
            options.max_iterations,
            last.energy_change,
            last.density_rms,
            last.commutator_rms
        ),
    };
    let (orbital_energies, molecular_orbitals) = last_orbitals
        .ok_or_else(|| anyhow::anyhow!("restricted SCF performed no diagonalization"))?;
    // Hand the rescue the lowest determinant seen rather than the last one.
    let (orbital_energies, molecular_orbitals, density) = match best_determinant {
        Some((energy, best_energies, best_orbitals, best_density))
            if energy < current_build.electronic_energy + energy_offset =>
        {
            (best_energies, best_orbitals, best_density)
        }
        _ => (orbital_energies, molecular_orbitals, density),
    };
    Ok(RestrictedScfResult {
        failure: Some(failure),
        total_energy: current_build.electronic_energy + energy_offset,
        electronic_energy: current_build.electronic_energy,
        orbital_energies,
        molecular_orbitals,
        density,
        final_build: current_build,
        iterations,
        diagonalization_seconds,
        residual_seconds,
        acceleration_seconds,
        density_seconds,
    })
}

fn packed_orthonormal_fock(linalg: &LinAlg, matrix: &Array2<f64>, x: &Array2<f64>) -> Vec<f64> {
    let first = linalg.matmul_views(x.t(), matrix.view());
    pack_fock(&linalg.matmul(&first, x))
}

/// Reusable DIIS/Broyden controller for SCF variants with custom orbital logic.
pub struct ScfConvergenceAccelerator {
    method: ScfAcceleratorKind,
    diis: Option<Diis>,
    broyden: Option<Broyden>,
    best_commutator_rms: f64,
    non_improving_cycles: usize,
}

impl ScfConvergenceAccelerator {
    pub fn new(number_of_aos: usize, options: &RestrictedScfOptions) -> Result<Self> {
        let method = if options.use_acceleration {
            options.accelerator
        } else {
            ScfAcceleratorKind::None
        };
        let diis = matches!(
            method,
            ScfAcceleratorKind::Diis | ScfAcceleratorKind::AdaptiveDiis
        )
        .then(|| Diis::new(options.diis_subspace));
        let broyden = if method == ScfAcceleratorKind::Broyden {
            Some(Broyden::new(
                number_of_aos * (number_of_aos + 1) / 2,
                options.broyden_beta,
            )?)
        } else {
            None
        };
        Ok(Self {
            method,
            diis,
            broyden,
            best_commutator_rms: f64::INFINITY,
            non_improving_cycles: 0,
        })
    }

    pub fn matrix_for_diagonalization(
        &mut self,
        iteration: usize,
        raw: &Array2<f64>,
        error: Vec<f64>,
        options: &RestrictedScfOptions,
    ) -> Result<Array2<f64>> {
        let Some(diis) = self.diis.as_mut() else {
            return Ok(raw.clone());
        };
        let residual = vector_rms(&error);
        if self.method == ScfAcceleratorKind::AdaptiveDiis {
            if residual < self.best_commutator_rms * (1.0 - 1.0e-3) {
                self.best_commutator_rms = residual;
                self.non_improving_cycles = 0;
            } else if residual > options.density_tolerance {
                self.non_improving_cycles += 1;
            }
            if self.non_improving_cycles >= options.diis_watchdog_cycles && diis.len() >= 2 {
                diis.clear();
                self.best_commutator_rms = residual;
                self.non_improving_cycles = 0;
            }
        }
        diis.push(flatten_array2_row_major(raw), error);
        if iteration < options.diis_start_iteration {
            return Ok(raw.clone());
        }
        let Some(values) = diis.extrapolate_with_damping(options.diis_damping) else {
            return Ok(raw.clone());
        };
        let mut matrix = unflatten_square_array2(&values, raw.nrows())?;
        symmetrize_in_place_array2(&mut matrix);
        Ok(matrix)
    }

    pub fn updated_density(
        &mut self,
        input: &Array2<f64>,
        roothaan: &Array2<f64>,
        options: &RestrictedScfOptions,
    ) -> Result<Array2<f64>> {
        let Some(broyden) = self.broyden.as_mut() else {
            return damp_density(input, roothaan, options.density_damping);
        };
        let packed_input = pack_symmetric_lower(input);
        let packed_output = pack_symmetric_lower(roothaan);
        let residual = packed_output
            .iter()
            .zip(&packed_input)
            .map(|(&out, &old)| out - old)
            .collect::<Vec<_>>();
        Ok(unpack_symmetric_lower(
            &broyden.mix(&packed_input, &residual),
            input.nrows(),
        ))
    }
}

/// Adds a Saunders-Hillier virtual level shift to an effective matrix.
///
/// For a closed-shell density normalized to two electrons per orbital,
/// `S - S P S / 2` is the virtual-space projector in the overlap metric, so
/// adding `shift` times it raises every virtual orbital by `shift` and leaves
/// the occupied block untouched. The shift biases only the iteration path: at
/// a stationary point the occupied space no longer moves, so the converged
/// solution is unchanged.
pub fn apply_spin_level_shift(
    linalg: &LinAlg,
    effective_matrix: &mut Array2<f64>,
    spin_density: &Array2<f64>,
    overlap: &Array2<f64>,
    shift: f64,
) {
    let overlap_density = linalg.matmul(overlap, spin_density);
    let projected = linalg.matmul(&overlap_density, overlap);
    let virtual_projector = overlap - &projected;
    *effective_matrix = &*effective_matrix + &(virtual_projector * shift);
}

fn apply_closed_shell_level_shift(
    linalg: &LinAlg,
    effective_matrix: &mut Array2<f64>,
    density: &Array2<f64>,
    overlap: &Array2<f64>,
    shift: f64,
) {
    let overlap_density = linalg.matmul(overlap, density);
    let projected = linalg.matmul(&overlap_density, overlap);
    let virtual_projector = overlap - &(projected * 0.5);
    *effective_matrix = &*effective_matrix + &(virtual_projector * shift);
}

fn closed_shell_density(coefficients: &Array2<f64>, occupied: usize) -> Result<Array2<f64>> {
    if occupied > coefficients.ncols() {
        bail!("restricted SCF occupation exceeds the molecular-orbital count");
    }
    let n = coefficients.nrows();
    let mut density = Array2::zeros((n, n));
    if occupied == 0 || n == 0 { return Ok(density); }
    // Pack only occupied columns in row-major order, including when the
    // eigensolver returns column-major or strided coefficients.
    let occupied_coefficients = Array2::from_shape_fn((n, occupied), |index| coefficients[index]);
    crate::numeric::tensor_contractions::symmetric_rank_k_update(
        &occupied_coefficients, 2.0, &mut density)?;
    Ok(density)
}

fn damp_density(old: &Array2<f64>, new: &Array2<f64>, damping: f64) -> Result<Array2<f64>> {
    if old.dim() != new.dim() {
        bail!("restricted SCF density matrices have inconsistent dimensions");
    }
    Ok(old * damping + new * (1.0 - damping))
}

fn density_rms_change(old: &Array2<f64>, new: &Array2<f64>) -> Result<f64> {
    if old.dim() != new.dim() {
        bail!("restricted SCF density matrices have inconsistent dimensions");
    }
    Ok((old
        .iter()
        .zip(new.iter())
        .map(|(&a, &b)| (a - b).powi(2))
        .sum::<f64>()
        / old.len() as f64)
        .sqrt())
}

fn validate_dimensions(
    overlap: &Array2<f64>,
    orthogonalizer: &Array2<f64>,
    density: &Array2<f64>,
    occupied: usize,
) -> Result<()> {
    let n = overlap.nrows();
    if overlap.dim() != (n, n) || orthogonalizer.dim() != (n, n) || density.dim() != (n, n) {
        bail!("restricted SCF matrices have inconsistent dimensions");
    }
    if occupied > n {
        bail!("restricted SCF occupation exceeds the AO dimension");
    }
    Ok(())
}

fn pack_symmetric_lower(matrix: &Array2<f64>) -> Vec<f64> {
    let mut packed = Vec::with_capacity(matrix.nrows() * (matrix.nrows() + 1) / 2);
    for row in 0..matrix.nrows() {
        for column in 0..=row {
            packed.push(matrix[(row, column)]);
        }
    }
    packed
}

fn unpack_symmetric_lower(packed: &[f64], dimension: usize) -> Array2<f64> {
    let mut matrix = Array2::zeros((dimension, dimension));
    let mut index = 0;
    for row in 0..dimension {
        for column in 0..=row {
            matrix[(row, column)] = packed[index];
            matrix[(column, row)] = packed[index];
            index += 1;
        }
    }
    matrix
}

/// Root-mean-square norm used for flattened SCF residual diagnostics.
pub(crate) fn vector_rms(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    (values.iter().map(|value| value * value).sum::<f64>() / values.len() as f64).sqrt()
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    #[test]
    fn rijk_scf_density_gram_matches_scalar_across_layouts() {
        use ndarray::ShapeBuilder;
        for n in [1, 7, 33] {
            let values = |(r,c)| (0.19 * (3*r + c + 1) as f64).sin();
            let row_major = Array2::from_shape_fn((n, n+3), values);
            let column_major = Array2::from_shape_fn((n, n+3).f(), values);
            let strided = Array2::from_shape_fn((2*n, 2*(n+3)), |(r,c)| values((r/2,c/2)))
                .slice_move(ndarray::s![..;2, ..;2]);
            for occupied in [0, 1, n] { for coefficients in [&row_major, &column_major, &strided] {
                let density = closed_shell_density(coefficients, occupied).unwrap();
                for r in 0..n { for c in 0..n {
                    let expected = 2.0 * (0..occupied).map(|i|
                        coefficients[(r,i)] * coefficients[(c,i)]).sum::<f64>();
                    assert!((density[(r,c)]-expected).abs() < 1e-12);
                    assert_eq!(density[(r,c)], density[(c,r)]);
                }}
            }}
            assert!(closed_shell_density(&row_major, n+4).is_err());
        }
    }

    #[test]
    fn kalman_small_density_change_cannot_replace_raw_stationarity() {
        use crate::numeric::linalg::Backend;
        let linalg = LinAlg::new(Backend::Auto).unwrap();
        let mut options = crate::hamiltonian::hartree_fock::RhfOptions::default().restricted_scf_options();
        // Intentionally permissive energy/density settings expose a false
        // early stop. Active modes must still pass the raw physical residual.
        options.energy_tolerance = 1.0;
        options.density_tolerance = 1.0;
        options.orbital_gradient_tolerance = 1e-10;
        let run = |mode: Option<KalmanDiisMode>| {
            let settings = mode.map(|mode| KalmanDiisOptions { mode, ..Default::default() });
            let mut builds = 0;
            let core = array![[-1.0, 0.12], [0.12, 0.2]];
            let result = run_restricted_scf_with_kalman(&linalg, &Array2::eye(2), &Array2::eye(2),
                1, array![[2.0, 0.0], [0.0, 0.0]], 0.0, &options, settings.as_ref(),
                |input| {
                    builds += 1;
                    let d = input.density;
                    let f = &core + &array![[0.3*d[(1,1)], -0.1*d[(0,1)]],
                        [-0.1*d[(1,0)], 0.3*d[(0,0)]]];
                    Ok(RestrictedScfBuild { electronic_energy: 0.5*(d*(&core+&f)).sum(),
                        effective_matrix: f, method_data: () })
                }, |_,_| {}).unwrap();
            assert_eq!(builds, result.iterations.len()+1);
            result
        };
        let baseline = run(None);
        assert!(baseline.failure.is_none());
        assert!(baseline.iterations.len() > 2);
        assert!(baseline.iterations.last().unwrap().commutator_rms < options.orbital_gradient_tolerance);
        for mode in [KalmanDiisMode::Shadow, KalmanDiisMode::ScaledDiis,
            KalmanDiisMode::Diis, KalmanDiisMode::Response, KalmanDiisMode::RiskDiis,
            KalmanDiisMode::Inverse, KalmanDiisMode::Coefficients, KalmanDiisMode::DirectionBank] {
            let controlled = run(Some(mode));
            assert!(controlled.failure.is_none(), "{mode:?} {:?}", controlled.failure);
            assert!(controlled.iterations.len() > 2);
            assert!(controlled.iterations.last().unwrap().commutator_rms < options.orbital_gradient_tolerance);
        }
    }

    #[test]
    fn packed_density_round_trip_preserves_symmetry() {
        let density = array![[1.0, 0.2, -0.1], [0.2, 0.8, 0.3], [-0.1, 0.3, 0.4]];
        assert_eq!(
            unpack_symmetric_lower(&pack_symmetric_lower(&density), 3),
            density
        );
    }
}
