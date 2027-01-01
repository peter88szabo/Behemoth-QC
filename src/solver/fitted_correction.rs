//! Exact restricted SCF driven by an inexpensive approximate matrix.
//!
//! An integral-direct Fock or Kohn-Sham build F_ex[P] is expensive; an RI-JK
//! build F_RI[P] is cheap and close to it. Instead of iterating on F_ex, this
//! solver evaluates it once at a density P_k, keeps the matrix difference
//!
//!   D_k = F_ex[P_k] - F_RI[P_k] ,
//!
//! and converges the inexpensive problem with that constant added,
//!
//!   F_k[P] = F_RI[P] + D_k ,   E_k[P] = E_RI[P] + Tr(P D_k) ,
//!
//! which gives P_(k+1). E_k is the functional whose density derivative is F_k,
//! so the inner SCF is an ordinary variational one (E_k itself is not a
//! physical energy). At a fixed point P_(k+1) = P_k the matrix *is* F_ex[P_k]:
//! the result is the exact solution and contains no fitting error. The error of
//! P_k is multiplied in every step by the density response of F_ex - F_RI,
//! a small number, so two or three exact builds usually suffice. The builds
//! after the first can use the small density change P_k - P_(k-1).
//!
//! Convergence is judged on exact quantities only: the orthonormal commutator
//! of F_ex[P_k] (Hartree) and the occupied space it defines.

use anyhow::Result;
use ndarray::Array2;

use crate::numeric::linalg::{orthonormal_commutator_error_array2, LinAlg};
use crate::solver::restricted_scf::{
    physical_orbitals, run_restricted_scf, vector_rms, RestrictedScfBuild,
    RestrictedScfBuildInput, RestrictedScfIteration, RestrictedScfOptions, RestrictedScfResult,
};

/// Exact builds allowed before the caller must use the ordinary exact SCF.
pub(crate) const MAX_EXACT_STEPS: usize = 8;

/// Outcome of [`run_with_fitted_correction`].
pub(crate) struct FittedCorrection<T> {
    /// The exact solution, or `None` if the steps stopped improving.
    pub(crate) solution: Option<RestrictedScfResult<T>>,
    /// Best density available for an ordinary exact SCF.
    pub(crate) density: Array2<f64>,
    /// Inexpensive iterations made in all inner SCFs.
    pub(crate) fitted_iterations: usize,
    /// Exact matrices built.
    pub(crate) exact_builds: usize,
}

/// Solves the closed-shell problem of `build(input, false)` with inner SCFs on
/// `build(input, true)`.
///
/// `build` returns the effective matrix and electronic energy (Hartree) at a
/// spin-summed AO density, exactly (`false`) or with fitted J/K (`true`). Both
/// must describe the same method. `start_thresholds` are the energy (Eh),
/// density-RMS and commutator (Eh) tolerances of the first inner SCF, whose
/// accuracy is limited by the fit; the later ones use `options`. `observe`
/// receives one record per exact build, with energies, density changes and
/// commutators of the exact model. Requires undamped occupied projectors.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_with_fitted_correction<T, Build, Observe>(
    linalg: &LinAlg,
    overlap: &Array2<f64>,
    orthogonalizer: &Array2<f64>,
    occupied: usize,
    initial_density: Array2<f64>,
    energy_offset: f64,
    options: &RestrictedScfOptions,
    start_thresholds: (f64, f64, f64),
    mut build: Build,
    mut observe: Observe,
) -> Result<FittedCorrection<T>>
where
    Build: for<'a> FnMut(RestrictedScfBuildInput<'a>, bool) -> Result<RestrictedScfBuild<T>>,
    Observe: FnMut(&RestrictedScfIteration, &T),
{
    let mut density = initial_density;
    let mut correction = Array2::<f64>::zeros(density.dim());
    // Orbitals of `density`; none exist for the initial guess.
    let mut seed: Option<Array2<f64>> = None;
    let mut records: Vec<RestrictedScfIteration> = Vec::new();
    let mut fitted_iterations = 0;
    let mut seconds = [0.0; 4];
    for step in 1..=MAX_EXACT_STEPS {
        let mut settings = options.clone();
        if step == 1 {
            (settings.energy_tolerance, settings.density_tolerance, settings.orbital_gradient_tolerance) =
                start_thresholds;
        } else {
            let last = records.last().map_or(0.0, |last| last.commutator_rms);
            (settings.density_tolerance, settings.orbital_gradient_tolerance) =
                inner_tolerances(options.density_tolerance, options.orbital_gradient_tolerance, last);
        }
        let mut first_orbitals = seed.take();
        let mut inner = run_restricted_scf(
            linalg,
            overlap,
            orthogonalizer,
            occupied,
            density.clone(),
            energy_offset,
            &settings,
            |input| {
                // The solver has no orbitals for a density it is given, but
                // RI exchange needs them: supply those of the previous step.
                let known = first_orbitals.take();
                let trial = input.density;
                let mut fitted = build(
                    RestrictedScfBuildInput {
                        density: trial,
                        molecular_orbitals: input.molecular_orbitals.or(known.as_ref()),
                        occupied_orbitals: input.occupied_orbitals,
                    },
                    true,
                )?;
                fitted.electronic_energy += (trial * &correction).sum();
                fitted.effective_matrix += &correction;
                Ok(fitted)
            },
            |_, _| {},
        )?;
        fitted_iterations += inner.iterations.len();
        for (total, part) in seconds.iter_mut().zip([
            inner.diagonalization_seconds,
            inner.residual_seconds,
            inner.acceleration_seconds,
            inner.density_seconds,
        ]) {
            *total += part;
        }
        if inner.failure.is_some() {
            break;
        }
        let exact = build(
            RestrictedScfBuildInput {
                density: &inner.density,
                molecular_orbitals: Some(&inner.molecular_orbitals),
                occupied_orbitals: occupied,
            },
            false,
        )?;
        let residual = vector_rms(&orthonormal_commutator_error_array2(
            linalg,
            &exact.effective_matrix,
            &inner.density,
            overlap,
            orthogonalizer,
        )?);
        let total_energy = exact.electronic_energy + energy_offset;
        let change = &inner.density - &density;
        let record = RestrictedScfIteration {
            iteration: step,
            total_energy,
            electronic_energy: exact.electronic_energy,
            energy_change: records
                .last()
                .map_or(f64::INFINITY, |last| (total_energy - last.total_energy).abs()),
            density_rms: (change.iter().map(|x| x * x).sum::<f64>() / change.len() as f64).sqrt(),
            commutator_rms: residual,
        };
        observe(&record, &exact.method_data);
        let previous_residual = records.last().map(|last| last.commutator_rms);
        records.push(record);
        density = inner.density.clone();
        // `physical_orbitals` bounds the density change of a further, undamped
        // exact step by the density tolerance. The energy is quadratic in that
        // change, so no extra exact build is made just to compare energies.
        let verified = if residual < options.orbital_gradient_tolerance {
            physical_orbitals(
                linalg,
                &exact.effective_matrix,
                &inner.molecular_orbitals,
                occupied,
                options.density_tolerance,
            )?
        } else {
            None
        };
        if let Some((energies, orbitals)) = verified {
            inner.total_energy = total_energy;
            inner.electronic_energy = exact.electronic_energy;
            inner.final_build = exact;
            inner.orbital_energies = energies;
            inner.molecular_orbitals = orbitals;
            inner.iterations = records;
            [
                inner.diagonalization_seconds,
                inner.residual_seconds,
                inner.acceleration_seconds,
                inner.density_seconds,
            ] = seconds;
            return Ok(FittedCorrection {
                solution: Some(inner),
                density,
                fitted_iterations,
                exact_builds: step,
            });
        }
        if previous_residual.is_some_and(|previous| residual > 0.5 * previous) {
            break;
        }
        // F_inner already contains the old correction: D_new = D_old + F_ex - F_inner.
        correction += &(&exact.effective_matrix - &inner.final_build.effective_matrix);
        seed = Some(inner.molecular_orbitals);
    }
    Ok(FittedCorrection { solution: None, density, fitted_iterations, exact_builds: records.len() })
}

/// Density-RMS and commutator (Eh) tolerances of an inner SCF that follows an
/// exact step with commutator `residual`. The exact residual falls by about
/// two to three orders per step, so converging much further than 1e-3 of it is
/// wasted. The lower limits leave room for the error of the constant correction.
pub(crate) fn inner_tolerances(density: f64, gradient: f64, residual: f64) -> (f64, f64) {
    let gradient_target = (1.0e-3 * residual).max(0.5 * gradient);
    (0.5 * density * (gradient_target / (0.5 * gradient)), gradient_target)
}

/// Reports the work of a fitted-correction SCF started at `started`.
pub(crate) fn print_summary(fitted: usize, exact: usize, converged: bool, started: std::time::Instant) {
    println!(
        "RI-JK driven direct SCF:    {exact} exact builds, {fitted} RI-JK iterations, {:.1} s; {}",
        started.elapsed().as_secs_f64(),
        if converged {
            "converged on the exact four-centre matrix"
        } else {
            "continuing with exact iterations only"
        }
    );
}
