//! Optional same-AO-space XC defect correction for closed-shell ground states.
//!
//! The physical quadrature is always the one in RksOptions::grid. The pilot
//! and compact product grids only accelerate the route to that solution.
//! The parent commutator, energy change, density change and unshifted Aufbau
//! check must all pass before this driver can return the accelerated result.
//! Compare Böhmer, Hemker and Stetter, Computing Suppl. 5, 1–32 (1984),
//! and the molecular tests in the reference calculation

use super::super::super::molecular_grid::{GridPruning, MolecularGridOptions};
use super::super::options::CorrectedGrid;
use super::super::result::CorrectedGridStats;
use super::*;
use crate::numeric::linalg::orthonormal_commutator_error_array2;
use crate::solver::kalman_diis::{KalmanDiisMode, KalmanDiisOptions};
use crate::solver::restricted_scf::{
    physical_orbitals, run_restricted_scf, run_restricted_scf_with_kalman, vector_rms,
    RestrictedScfBuildInput, RestrictedScfIteration, RestrictedScfResult, ScfAcceleratorKind,
};
use anyhow::ensure;

type Mat = Array2<f64>;
type Solution = RestrictedScfResult<KohnShamBuild>;
const PILOT_STEPS: usize = 8;
const MAX_CHECKS: usize = 12;

#[cfg(test)]
mod tests;

/// The pilot and compact AO caches never coexist with each other, but each
/// coexists with the parent cache. Share the existing grid allowance (MiB)
/// after the integral and nonlocal reservations, leaving the old plan
/// completely unchanged if the user did not request the small-grid solver.
pub(super) fn split_budget(available: usize, options: &RksOptions) -> Result<(usize, usize)> {
    if options.corrected_grid.is_none() {
        return Ok((available, 0));
    }
    ensure!(
        available >= 2,
        "corrected XC integration needs space for two grids"
    );
    let auxiliary = (available / 4).max(1);
    Ok((available - auxiliary, auxiliary))
}

/// The same physical functional and AO representation are used at every
/// resolution. The extra integration evaluates only semilocal XC in Hartree.
/// Dispersion, J/K, VV10 and external potentials have their own operators.
pub(super) trait Quadrature: Sized {
    fn on_grid(
        &self,
        m: &Molecule,
        rep: RhfBasisRepresentation,
        grid: MolecularGrid,
        mb: usize,
        n: usize,
    ) -> Result<Self>;
    fn sample(&self, d: &Mat, c: Option<&Mat>, occ: usize) -> Result<XcIntegrationResult>;
    fn prep_seconds(&self) -> f64;
    fn points(&self) -> usize;
}

// Keep the three adapters identical to their corresponding SCF builds.
// In particular only the GGA driver reorders the molecular point tuples.
macro_rules! quadrature {
    ($prepared:ident, $functional:ident, $sort:literal) => {
        impl<F: $functional> Quadrature for $prepared<F> {
            fn on_grid(
                &self,
                m: &Molecule,
                rep: RhfBasisRepresentation,
                grid: MolecularGrid,
                mb: usize,
                n: usize,
            ) -> Result<Self> {
                let grid = if $sort {
                    grid.spatially_ordered(
                        super::super::super::gga_xc_integrator::preferred_gga_batch_points(n),
                    )
                } else {
                    grid
                };
                Self::new(m, rep, grid, self.functional.clone(), mb)
            }

            fn sample(&self, d: &Mat, c: Option<&Mat>, occ: usize) -> Result<XcIntegrationResult> {
                match c {
                    Some(c) => self.integrate_with_orbitals(d, c, occ),
                    None => self.integrate(d),
                }
            }

            fn prep_seconds(&self) -> f64 {
                self.ao_preparation_seconds()
            }
            fn points(&self) -> usize {
                self.grid_point_count()
            }
        }
    };
}

quadrature!(PreparedXcIntegrator, LdaFunctional, false);
quadrature!(PreparedGgaXcIntegrator, GgaFunctional, true);
quadrature!(PreparedMggaXcIntegrator, MggaFunctional, false);

/// Account for extra XC-only passes in the same counters as a Fock build.
fn sample<Q: Quadrature>(
    grid: &Q,
    density: &Mat,
    orbitals: Option<&Mat>,
    occ: usize,
    timings: &mut RksTimings,
) -> Result<XcIntegrationResult> {
    let xc = grid.sample(density, orbitals, occ)?;
    timings.ao_evaluation_seconds += xc.timings.ao_evaluation_seconds;
    timings.density_integration_seconds += xc.timings.density_seconds;
    timings.functional_seconds += xc.timings.functional_seconds;
    timings.xc_matrix_seconds += xc.timings.xc_matrix_seconds;
    timings.fused_xc_seconds += xc.timings.fused_xc_seconds;
    timings.tau_matrix_seconds += xc.timings.tau_matrix_seconds;
    Ok(xc)
}

/// Affine correction b + Tr(D dv), calibrated at one spin-summed AO density.
/// Its energy and potential match the parent there. No potential from an
/// earlier cycle is counted twice. Shared with the historical validation code.
pub(super) struct ReferenceDifference {
    dv: Mat,
    offset: f64,
}

impl ReferenceDifference {
    pub(super) fn new(p0: &Mat, fine: &XcIntegrationResult, coarse: &XcIntegrationResult) -> Self {
        let dv = &fine.xc_matrix - &coarse.xc_matrix;
        let offset = fine.xc_energy - coarse.xc_energy - inner(p0, &dv);
        Self { dv, offset }
    }

    /// The AO density already includes the factor of two for closed shells.
    pub(super) fn apply(&self, d: &Mat, b: &mut KohnShamBuild) {
        let e = self.offset + inner(d, &self.dv);
        b.xc_matrix += &self.dv;
        b.kohn_sham_matrix += &self.dv;
        b.electronic_energy += e;
        b.xc_energy += e;
    }

    /// Recover the bare compact XC contribution by subtracting the previous
    /// affine term algebraically. At this determinant, dv_new = dv_old +
    /// V_parent - V_inner, and b_new = b_old + E_parent - E_inner -
    /// Tr[D (V_parent - V_inner)]. This saves a separate compact pass.
    /// Both potentials must include the same nonlocal terms, if present.
    fn replace(
        &mut self,
        density: &Mat,
        b: &mut KohnShamBuild,
        potential: Mat,
        energy: f64,
        electrons: f64,
    ) {
        let change = &potential - &b.xc_matrix;
        let de = energy - b.xc_energy;
        self.dv += &change;
        self.offset += de - inner(density, &change);
        b.kohn_sham_matrix += &change;
        b.electronic_energy += de;
        b.xc_matrix = potential;
        b.xc_energy = energy;
        b.integrated_electron_count = electrons;
    }
}

/// Frobenius inner product of two real, symmetric AO matrices.
pub(super) fn inner(a: &Mat, b: &Mat) -> f64 {
    debug_assert_eq!(a.dim(), b.dim());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Package the physical or corrected operator consistently for the common
/// SCF solver. Extrapolation only affects its diagonalization trial.
fn scf_build(b: KohnShamBuild) -> RestrictedScfBuild<KohnShamBuild> {
    RestrictedScfBuild {
        effective_matrix: b.kohn_sham_matrix.clone(),
        electronic_energy: b.electronic_energy,
        method_data: b,
    }
}

/// Keep the cost of the pilot and every compact solve in the total SCF
/// phase even when the ordinary parent loop is ultimately needed.
fn accumulate(times: &mut [f64; 4], s: &Solution) {
    times[0] += s.diagonalization_seconds;
    times[1] += s.residual_seconds;
    times[2] += s.acceleration_seconds;
    times[3] += s.density_seconds;
}

/// Dispatch the unchanged single-grid path unless corrected_grid was set.
/// The closure builds J/K and all other contributions exactly as in the
/// corresponding LDA, GGA or meta-GGA driver. Only the integrator changes.
#[allow(clippy::too_many_arguments)]
pub(super) fn run<Q, Build>(
    linalg: &LinAlg,
    overlap: &Mat,
    orthogonalizer: &Mat,
    occupied: usize,
    mut density: Mat,
    offset: f64,
    options: &RksOptions,
    direct: Option<&DirectDftFock>,
    mut start: Option<RiJkProvider>,
    molecule: &Molecule,
    parent: &Q,
    aux_mb: usize,
    timings: &mut RksTimings,
    history: &mut Vec<RksIteration>,
    mut build: Build,
) -> Result<Solution>
where
    Q: Quadrature,
    Build: FnMut(
        RestrictedScfBuildInput<'_>,
        Option<&RiJkProvider>,
        &Q,
        &mut RksTimings,
    ) -> Result<KohnShamBuild>,
{
    let mut observe = |iteration: &RestrictedScfIteration, b: &KohnShamBuild| {
        let record = RksIteration {
            iteration: iteration.iteration,
            total_energy: iteration.total_energy,
            electronic_energy: iteration.electronic_energy,
            xc_energy: b.xc_energy,
            energy_change: iteration.energy_change,
            density_rms: iteration.density_rms,
            commutator_rms: iteration.commutator_rms,
            integrated_electron_count: b.integrated_electron_count,
        };
        if options.verbosity > 0 {
            print_iteration(&record);
        }
        history.push(record);
    };

    let mut times = [0.0; 4];
    let mut checked = Vec::<RestrictedScfIteration>::new();
    if let Some(policy) = options.corrected_grid {
        let mut stats = CorrectedGridStats::default();
        let solution = solve(
            linalg,
            overlap,
            orthogonalizer,
            occupied,
            &mut density,
            offset,
            options,
            direct,
            start.take(),
            molecule,
            parent,
            aux_mb,
            policy,
            timings,
            &mut stats,
            &mut times,
            &mut checked,
            &mut build,
            &mut observe,
        )?;
        stats.parent_fallback = solution.is_none();
        timings.corrected_grid = Some(stats);
        if options.verbosity > 0 {
            println!("Corrected XC grid: {} pilot iterations, {} compact iterations, {} parent checks. {}",
                     stats.pilot_iterations, stats.compact_iterations, stats.parent_checks,
                     if stats.parent_fallback { "Continuing on the parent grid." }
                     else { "Parent convergence verified." });
        }
        if let Some(mut solution) = solution {
            solution.iterations = checked;
            [
                solution.diagonalization_seconds,
                solution.residual_seconds,
                solution.acceleration_seconds,
                solution.density_seconds,
            ] = times;
            if let Some(provider) = direct {
                if options.verbosity > 0 {
                    provider.print_counts();
                }
            }
            return Ok(solution);
        }
        if let Some(provider) = direct {
            provider.force_complete_build();
        }
    }

    // The usual solver also owns the configured nonconvergence rescue.
    // On a restart only the density carries over. Never keep compact XC
    // contributions or a small-grid Pulay history in the parent solver.
    let mut result = run_rks_scf(
        linalg,
        overlap,
        orthogonalizer,
        occupied,
        density,
        offset,
        options,
        direct,
        start,
        |input, fit| Ok(scf_build(build(input, fit, parent, timings)?)),
        |step, b| {
            if checked.is_empty() {
                observe(step, b);
            } else {
                let mut next = step.clone();
                next.iteration += checked.len();
                if step.iteration == 1 {
                    next.energy_change =
                        (step.total_energy - checked.last().unwrap().total_energy).abs();
                }
                observe(&next, b);
            }
        },
    )?;
    if options.corrected_grid.is_some() {
        result.diagonalization_seconds += times[0];
        result.residual_seconds += times[1];
        result.acceleration_seconds += times[2];
        result.density_seconds += times[3];
    }
    Ok(result)
}

/// Compute a small-grid fixed point. On a stall, return None with the
/// most recent usable density so the caller can converge on the parent.
/// Integral, dimension and numerical errors still propagate to the caller.
#[allow(clippy::too_many_arguments)]
fn solve<Q, Build, Observe>(
    linalg: &LinAlg,
    overlap: &Mat,
    x: &Mat,
    occ: usize,
    density: &mut Mat,
    offset: f64,
    options: &RksOptions,
    direct: Option<&DirectDftFock>,
    start: Option<RiJkProvider>,
    molecule: &Molecule,
    parent: &Q,
    aux_mb: usize,
    policy: CorrectedGrid,
    timings: &mut RksTimings,
    stats: &mut CorrectedGridStats,
    times: &mut [f64; 4],
    checked: &mut Vec<RestrictedScfIteration>,
    build: &mut Build,
    observe: &mut Observe,
) -> Result<Option<Solution>>
where
    Q: Quadrature,
    Build: FnMut(
        RestrictedScfBuildInput<'_>,
        Option<&RiJkProvider>,
        &Q,
        &mut RksTimings,
    ) -> Result<KohnShamBuild>,
    Observe: FnMut(&RestrictedScfIteration, &KohnShamBuild),
{
    let prepare = |rule: &MolecularGridOptions, ts: &mut RksTimings| -> Result<Q> {
        let clock = Instant::now();
        let grid = MolecularGrid::build(molecule, rule)?;
        ts.molecular_grid_seconds += clock.elapsed().as_secs_f64();
        let q = parent.on_grid(
            molecule,
            options.basis_representation,
            grid,
            aux_mb,
            overlap.nrows(),
        )?;
        ts.ao_grid_preparation_seconds += q.prep_seconds();
        Ok(q)
    };
    let rule = policy.compact_rule(&options.grid, molecule.atom.len())?;
    let pilot = prepare(
        &MolecularGridOptions {
            radial_points: options.grid.radial_points.min(35),
            angular_points: options.grid.angular_points.min(86),
            pruning: GridPruning::None,
            ..options.grid.clone()
        },
        timings,
    )?;
    stats.pilot_points = pilot.points();
    let mut limited = options.restricted_scf_options();
    limited.max_iterations = limited.max_iterations.min(PILOT_STEPS);
    let initial = run_restricted_scf(
        linalg,
        overlap,
        x,
        occ,
        density.clone(),
        offset,
        &limited,
        |input| Ok(scf_build(build(input, start.as_ref(), &pilot, timings)?)),
        |_, _| {},
    )?;
    drop(pilot);
    drop(start);
    stats.pilot_iterations = initial.iterations.len();
    accumulate(times, &initial);
    *density = initial.density;
    // At a pilot iteration limit the electronic solver can return its best
    // density, whose build can differ from its last trial. Reintegrate at
    // the actual returned density instead of using the trial's potential.
    let compact = prepare(&rule, timings)?;
    stats.compact_points = compact.points();
    if options.verbosity > 0 {
        println!(
            "Corrected XC grid: {} pilot points, {} compact points ({} x {}), {} parent points.",
            stats.pilot_points,
            stats.compact_points,
            rule.radial_points,
            rule.angular_points,
            parent.points()
        );
        println!("Iteration rows are physical parent-grid checks.");
    }
    let settings = options.restricted_scf_options();
    let mixing = settings.density_damping != 0.0
        || (settings.use_acceleration && settings.accelerator == ScfAcceleratorKind::Broyden);
    // A mixed pilot density need not be the projector onto its last MOs.
    let mut orbitals = (!mixing || initial.failure.is_none()).then_some(initial.molecular_orbitals);
    let mut correction = ReferenceDifference::new(
        density,
        &sample(parent, density, orbitals.as_ref(), occ, timings)?,
        &sample(&compact, density, orbitals.as_ref(), occ, timings)?,
    );

    // Every compact restart begins with a fresh history. Normalize the Pulay
    // Gram block when possible so that very small residuals near the solution
    // do not hit the solver's absolute pivot threshold (report section 32).
    let scaled = (settings.use_acceleration
        && !mixing
        && settings.level_shift == 0.
        && matches!(
            settings.accelerator,
            ScfAcceleratorKind::Diis | ScfAcceleratorKind::AdaptiveDiis
        ))
    .then(|| KalmanDiisOptions {
        mode: KalmanDiisMode::ScaledDiis,
        ..Default::default()
    });

    for cycle in 1..=MAX_CHECKS.min(options.max_iterations) {
        let mut initial_orbitals = orbitals.take();
        let mut state = run_restricted_scf_with_kalman(
            linalg,
            overlap,
            x,
            occ,
            density.clone(),
            offset,
            &settings,
            scaled.as_ref(),
            |input| {
                // In particular RI exchange must see the previous occupied
                // orbitals on the very first build of each compact solve.
                let first = initial_orbitals.take();
                let mut b = build(
                    RestrictedScfBuildInput {
                        density: input.density,
                        molecular_orbitals: input.molecular_orbitals.or(first.as_ref()),
                        occupied_orbitals: occ,
                    },
                    None,
                    &compact,
                    timings,
                )?;
                correction.apply(input.density, &mut b);
                Ok(scf_build(b))
            },
            |_, _| {},
        )?;
        stats.compact_iterations += state.iterations.len();
        accumulate(times, &state);
        if let Some(reason) = state.failure {
            if options.verbosity > 0 {
                println!("Compact SCF stopped before parent check {cycle}. {reason}");
            }
            return Ok(None);
        }

        // Fast path: reuse the last J/K exactly. Direct incremental Fock
        // matrices require an independent complete rebuild. VV10 is also
        // rebuilt here because the compact potential includes its contribution.
        let mut b = state.final_build.method_data;
        if direct.is_some() || options.nonlocal_correlation.is_some() {
            if let Some(provider) = direct {
                provider.force_complete_build();
            }
            let full = build(
                RestrictedScfBuildInput {
                    density: &state.density,
                    molecular_orbitals: Some(&state.molecular_orbitals),
                    occupied_orbitals: occ,
                },
                None,
                parent,
                timings,
            )?;
            correction.replace(
                &state.density,
                &mut b,
                full.xc_matrix.clone(),
                full.xc_energy,
                full.integrated_electron_count,
            );
            b = full;
        } else {
            let fine = sample(
                parent,
                &state.density,
                Some(&state.molecular_orbitals),
                occ,
                timings,
            )?;
            correction.replace(
                &state.density,
                &mut b,
                fine.xc_matrix,
                fine.xc_energy,
                fine.integrated_electron_count,
            );
        }
        stats.parent_checks = cycle;
        let clock = Instant::now();
        let rms = vector_rms(&orthonormal_commutator_error_array2(
            linalg,
            &b.kohn_sham_matrix,
            &state.density,
            overlap,
            x,
        )?);
        let total = b.electronic_energy + offset;
        let drms = super::super::matrices::density_rms_change(density, &state.density)?;
        let de = checked
            .last()
            .map_or(f64::INFINITY, |s| (total - s.total_energy).abs());
        times[1] += clock.elapsed().as_secs_f64();
        ensure!(
            total.is_finite() && rms.is_finite() && drms.is_finite(),
            "non-finite corrected-grid parent check"
        );
        let record = RestrictedScfIteration {
            iteration: cycle,
            total_energy: total,
            electronic_energy: b.electronic_energy,
            energy_change: de,
            density_rms: drms,
            commutator_rms: rms,
        };
        observe(&record, &b);
        checked.push(record);
        if de < options.energy_tolerance
            && drms < options.density_tolerance
            && rms < options.orbital_gradient_tolerance
        {
            let clock = Instant::now();
            let verified = physical_orbitals(
                linalg,
                &b.kohn_sham_matrix,
                &state.molecular_orbitals,
                occ,
                options.density_tolerance,
            )?;
            times[0] += clock.elapsed().as_secs_f64();
            if let Some((energies, c)) = verified {
                state.orbital_energies = energies;
                state.molecular_orbitals = c;
                state.total_energy = total;
                state.electronic_energy = b.electronic_energy;
                state.final_build = scf_build(b);
                return Ok(Some(state));
            }
            *density = state.density;
            return Ok(None);
        }
        *density = state.density;
        orbitals = Some(state.molecular_orbitals);
    }
    Ok(None)
}
