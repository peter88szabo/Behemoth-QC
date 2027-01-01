//! Shared zero-temperature rescue for restricted KS and Hartree-Fock.

use super::{
    closed_shell_density, run_restricted_scf_with_kalman, RestrictedScfBuild,
    RestrictedScfBuildInput, RestrictedScfIteration, RestrictedScfOptions, RestrictedScfResult,
    ScfAcceleratorKind,
};
use crate::numeric::linalg::LinAlg;
use crate::solver::direct_minimisation::{
    closed_shell_occupations, minimise_over_orbital_rotations, print_fallback_banner,
    print_fallback_outcome, DirectMinimisationOptions,
};
use crate::solver::kalman_diis::{KalmanDiisMode, KalmanDiisOptions};
use anyhow::{bail, Context, Result};
use ndarray::Array2;

/// Rescue an exhausted restricted iteration and verify the resulting reference.
///
/// The minimiser varies occupied-virtual rotations at fixed electron count.
/// A vanishing rotation gradient can also describe an inverted occupation.
/// Its own stopping test, including the line-search resolution limit, therefore
/// only supplies a seed. A fresh SCF history must pass the original physical
/// tolerances and occupied-space check before any wavefunction is published.
///
/// `build` evaluates the unshifted electronic energy and AO matrix in Hartree.
/// `energy_offset` contains the constant nuclear and embedding contribution.
/// `observe` receives the additional SCF updates with continuing indices.
/// The line search has its own printed evaluation count. Its trial orbitals
/// are excluded from the SCF history. No recursive rescue.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rescue_restricted_scf<T, Build, Observe>(
    linalg: &LinAlg,
    overlap: &Array2<f64>,
    orthogonalizer: &Array2<f64>,
    occupied: usize,
    energy_offset: f64,
    options: &RestrictedScfOptions,
    verbosity: u8,
    failed: RestrictedScfResult<T>,
    mut build: Build,
    mut observe: Observe,
) -> Result<RestrictedScfResult<T>>
where
    Build: for<'a> FnMut(RestrictedScfBuildInput<'a>) -> Result<RestrictedScfBuild<T>>,
    Observe: FnMut(&RestrictedScfIteration, &T),
{
    let Some(failure) = failed.failure else {
        return Ok(failed);
    };
    if verbosity > 0 {
        print_fallback_banner(&failure, 1);
    }
    let settings = DirectMinimisationOptions {
        verbosity,
        ..Default::default()
    };
    let occupations = closed_shell_occupations(failed.molecular_orbitals.ncols(), occupied);
    // Retain only the restart determinant and diagnostics through the search.
    drop(failed.final_build);
    drop(failed.density);
    let solution = minimise_over_orbital_rotations(
        vec![failed.molecular_orbitals],
        &occupations,
        &settings,
        |coefficients| {
            let density = closed_shell_density(&coefficients[0], occupied)?;
            let point = build(RestrictedScfBuildInput {
                density: &density,
                molecular_orbitals: Some(&coefficients[0]),
                occupied_orbitals: occupied,
            })?;
            Ok((
                energy_offset + point.electronic_energy,
                vec![point.effective_matrix],
            ))
        },
    )?;
    if !solution.converged {
        bail!(
            "{failure}. Direct minimisation also failed with a largest orbital gradient of {:.3e} after {} iterations and {} energy evaluations",
            solution.gradient_norm, solution.iterations, solution.energy_evaluations
        );
    }

    // Reuse only the remaining rescue iteration budget. Twenty steps allow
    // two default DIIS histories to refine a near-stationary seed. A large
    // additional search indicates that the rescue did not settle the SCF.
    let mut verify = options.clone();
    verify.max_iterations = settings
        .max_iterations
        .saturating_sub(solution.iterations)
        .min(20);
    if verify.max_iterations < 2 {
        bail!("{failure}. Insufficient rescue iterations left to verify the restricted solution");
    }
    // A pure projector is available from the outset. Avoid extra damping and
    // level shifts in the confirmation even if the primary iteration used one.
    verify.density_damping = 0.0;
    verify.level_shift = 0.0;
    if verbosity > 0 {
        println!("  Verifying the direct minimisation result with an unshifted restricted SCF");
    }
    let seed = &solution.orbitals[0];
    let density = closed_shell_density(seed, occupied)?;
    let mut initial_orbitals = Some(seed);
    let offset = failed.iterations.len();
    // A restart from a minimiser has small residuals *throughout* its DIIS
    // history. A Gram matrix of order 1e-18 Eh² can fall below the linear
    // solver's absolute pivot threshold, leaving only bare Roothaan steps.
    // The existing ScaledDiis control divides the Gram block by one common
    // norm. This preserves Pulay's constrained minimiser and uses no Kalman
    // response model, regularisation or alteration of physical tolerances.
    let scaled = (verify.use_acceleration
        && matches!(
            verify.accelerator,
            ScfAcceleratorKind::Diis | ScfAcceleratorKind::AdaptiveDiis
        ))
    .then(|| KalmanDiisOptions {
        mode: KalmanDiisMode::ScaledDiis,
        ..Default::default()
    });
    let mut result = run_restricted_scf_with_kalman(
        linalg,
        overlap,
        orthogonalizer,
        occupied,
        density,
        energy_offset,
        &verify,
        scaled.as_ref(),
        |input| {
            // The very first build has an exact occupied factorisation here.
            // Supplying it avoids a Coulomb-only RI-JK bootstrap. Later
            // mixed updates must never reuse the initial factorisation.
            let initial = initial_orbitals.take();
            build(RestrictedScfBuildInput {
                molecular_orbitals: input.molecular_orbitals.or(initial),
                ..input
            })
        },
        |step, data| {
            let mut step = step.clone();
            step.iteration += offset;
            observe(&step, data);
        },
    )
    .context("verifying the restricted reference after direct minimisation")?;
    if let Some(reason) = result.failure {
        bail!("{failure}. Direct minimisation failed the unshifted fixed-point check. {reason}");
    }
    for step in &mut result.iterations {
        step.iteration += offset;
    }
    let mut history = failed.iterations;
    history.append(&mut result.iterations);
    result.iterations = history;
    result.diagonalization_seconds += failed.diagonalization_seconds;
    result.residual_seconds += failed.residual_seconds;
    result.acceleration_seconds += failed.acceleration_seconds;
    result.density_seconds += failed.density_seconds;
    if verbosity > 0 {
        print_fallback_outcome(
            result.total_energy,
            solution.gradient_norm,
            solution.iterations,
            solution.energy_evaluations,
            false,
        );
    }
    Ok(result)
}
