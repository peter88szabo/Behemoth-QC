//! Run the same closed-shell convergence and rescue checks for LDA, GGA
//! and meta-GGA. Each driver supplies its original energy and Fock builder.

use std::time::Instant;

use anyhow::{bail, Result};
use ndarray::Array2;

use super::super::direct_fock::{start_thresholds, DirectDftFock};
use super::options::RksOptions;
use super::scf::KohnShamBuild;
use crate::correlation::rijk::RiJkProvider;
use crate::numeric::linalg::{orthonormal_commutator_error_array2, LinAlg};
use crate::solver::fitted_correction::{print_summary, run_with_fitted_correction};
use crate::solver::restricted_scf::{
    physical_orbitals, rescue_restricted_scf, run_restricted_scf, vector_rms, RestrictedScfBuild, RestrictedScfBuildInput,
    RestrictedScfIteration, RestrictedScfResult,
};

/// Solve a zero-temperature restricted Kohn-Sham reference in atomic units.
/// The AO overlap and its Löwdin orthogonalizer are shared across both stages.
/// The same closure evaluates the energy, XC grid and effective matrix at
/// every determinant, so an optional rescue cannot silently change the functional.
/// All completed SCF iterations, including final verification, reach `observe`.
///
/// `direct` is the integral-direct J/K provider used inside `build`, if any.
/// Its incremental matrices are then replaced at convergence by one complete
/// build, which must satisfy the same energy (Eh), commutator (Eh) and
/// occupation tests; otherwise the SCF continues with complete builds only.
/// `start` is an RI-JK provider for a direct run, handed to `build` as its
/// second argument. RI-JK iterations with an exact correction matrix then
/// replace nearly all direct builds (see [`run_with_fitted_correction`]); only
/// the exact steps are observed. They make at most a few increments, so no
/// separate complete rebuild follows. If they stop improving, the ordinary
/// direct iterations take over from their density.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_rks_scf<Build, Observe>(
    linalg: &LinAlg,
    overlap: &Array2<f64>,
    orthogonalizer: &Array2<f64>,
    occupied: usize,
    mut density: Array2<f64>,
    nuclear_repulsion: f64,
    options: &RksOptions,
    direct: Option<&DirectDftFock>,
    start: Option<RiJkProvider>,
    mut build: Build,
    mut observe: Observe,
) -> Result<RestrictedScfResult<KohnShamBuild>>
where
    Build: for<'a, 'b> FnMut(
        RestrictedScfBuildInput<'a>,
        Option<&'b RiJkProvider>,
    ) -> Result<RestrictedScfBuild<KohnShamBuild>>,
    Observe: FnMut(&RestrictedScfIteration, &KohnShamBuild),
{
    let shared = options.restricted_scf_options();
    let mut completed = 0;
    if let Some(provider) = start {
        let started = Instant::now();
        let outcome = run_with_fitted_correction(
            linalg,
            overlap,
            orthogonalizer,
            occupied,
            density,
            nuclear_repulsion,
            &shared,
            start_thresholds(options),
            |input, fitted| build(input, fitted.then_some(&provider)),
            &mut observe,
        )?;
        if options.verbosity > 0 {
            print_summary(
                outcome.fitted_iterations,
                outcome.exact_builds,
                outcome.solution.is_some(),
                started,
            );
        }
        if let Some(solution) = outcome.solution {
            if let (Some(provider), true) = (direct, options.verbosity > 0) {
                provider.print_counts();
            }
            return Ok(solution);
        }
        completed = outcome.exact_builds;
        density = outcome.density;
    }
    let scf = loop {
        let mut scf = run_restricted_scf(
            linalg,
            overlap,
            orthogonalizer,
            occupied,
            density,
            nuclear_repulsion,
            &shared,
            |input| build(input, None),
            |step: &RestrictedScfIteration, data: &KohnShamBuild| {
                let mut step = step.clone();
                step.iteration += completed;
                observe(&step, data);
            },
        )?;
        let Some(provider) =
            direct.filter(|d| scf.failure.is_none() && d.last_was_incremental())
        else {
            break scf;
        };
        provider.force_complete_build();
        // No orbitals are passed, so the density alone defines this check.
        let rebuilt = build(
            RestrictedScfBuildInput {
                density: &scf.density,
                molecular_orbitals: None,
                occupied_orbitals: occupied,
            },
            None,
        )?;
        let shift = rebuilt.electronic_energy - scf.electronic_energy;
        let residual = vector_rms(&orthonormal_commutator_error_array2(
            linalg,
            &rebuilt.effective_matrix,
            &scf.density,
            overlap,
            orthogonalizer,
        )?);
        let verified = if shift.abs() <= options.energy_tolerance
            && residual < options.orbital_gradient_tolerance
        {
            physical_orbitals(
                linalg,
                &rebuilt.effective_matrix,
                &scf.molecular_orbitals,
                occupied,
                options.density_tolerance,
            )?
        } else {
            None
        };
        if options.verbosity > 0 {
            provider.print_check(shift, verified.is_some());
        }
        if let Some((energies, orbitals)) = verified {
            scf.electronic_energy = rebuilt.electronic_energy;
            scf.total_energy = rebuilt.electronic_energy + nuclear_repulsion;
            scf.final_build = rebuilt;
            scf.orbital_energies = energies;
            scf.molecular_orbitals = orbitals;
            break scf;
        }
        provider.reject_check();
        completed += scf.iterations.len();
        density = scf.density;
    };
    if let (Some(provider), true) = (direct, options.verbosity > 0) {
        provider.print_counts();
    }
    if let Some(message) = &scf.failure {
        if !options.scf_direct_minimisation_fallback {
            bail!("{message}");
        }
        if let Some(provider) = direct {
            provider.require_complete_builds();
        }
        return rescue_restricted_scf(
            linalg,
            overlap,
            orthogonalizer,
            occupied,
            nuclear_repulsion,
            &shared,
            options.verbosity,
            scf,
            |input| build(input, None),
            observe,
        );
    }
    Ok(scf)
}
