//! Quasiparticle root solvers for the diagonal Dyson equation.
//!
//! Two maps are implemented. The one-shot map evaluates the self-energy once at
//! the Hartree-Fock spectrum and defines MP2-MP2. The nonlinear map solves
//! `w = eps_p + Sigma_pp(w)` for each orbital and defines DY2. Both keep the
//! internal self-energy poles at their Hartree-Fock positions, so neither is a
//! self-consistent Green's-function method.

use std::sync::OnceLock;

use anyhow::{bail, Result};

use crate::solver::diis::Diis;

use super::options::{Dy2Options, DysonRootSolver};
use super::self_energy::{DiagonalSecondOrderSelfEnergy, SelfEnergyValues};
use super::spectrum::{QuasiparticleSpectrum, RootStatus};

/// Evaluates the one-shot Dyson map that defines MP2-MP2.
///
/// One self-energy pass produces the dressed energies. A second pass at the
/// dressed energies supplies the Dyson residual, which measures how far the
/// one-shot answer sits from a true nonlinear root. That diagnostic pass does
/// not enter the energy and could be dropped without changing any result.
pub(super) fn solve_one_shot_roots(
    backend: &dyn DiagonalSecondOrderSelfEnergy,
    orbital_energies: &[f64],
    occupied_orbitals: usize,
    options: &Dy2Options,
) -> Result<QuasiparticleSpectrum> {
    let first_solved = backend.first_solved_orbital();
    let solved = backend.solved_orbitals();
    if first_solved + solved > orbital_energies.len() {
        bail!("the self-energy backend spans more orbitals than the reference provides");
    }
    let reference_frequencies = orbital_energies[first_solved..first_solved + solved].to_vec();

    let mut at_reference = SelfEnergyValues::new(solved);
    backend.evaluate(&reference_frequencies, 0.0, &mut at_reference)?;
    reject_nonfinite_self_energy(&at_reference, first_solved)?;

    let dressed_frequencies: Vec<f64> = reference_frequencies
        .iter()
        .zip(&at_reference.sigma)
        .map(|(reference, sigma)| reference + sigma)
        .collect();

    let mut at_dressed = SelfEnergyValues::new(solved);
    backend.evaluate(&dressed_frequencies, 0.0, &mut at_dressed)?;

    let mut spectrum = empty_spectrum(
        orbital_energies,
        occupied_orbitals,
        first_solved,
        solved,
        options.frozen_occupied_orbitals,
        RootStatus::OneShot,
    );
    for local in 0..solved {
        let orbital = first_solved + local;
        spectrum.quasiparticle_energies[orbital] = dressed_frequencies[local];
        spectrum.shifts[orbital] = at_reference.sigma[local];
        // The residual is measured at the dressed energy with the undamped
        // self-energy, which is the same test applied to a converged DY2 root.
        spectrum.residuals[orbital] =
            dressed_frequencies[local] - orbital_energies[orbital] - at_dressed.sigma[local];
        spectrum.z_factors[orbital] = 1.0 / (1.0 - at_reference.derivative[local]);
        spectrum.nearest_pole_distance_at_reference(local, &at_reference);
    }
    spectrum.self_energy_passes = 2;
    validate_pole_distances(&spectrum, options)?;
    Ok(spectrum)
}

/// Solves the nonlinear diagonal Dyson equation that defines DY2.
///
/// The undamped damped-fixed-point iteration is attempted first. If it fails,
/// the solver restarts from the Hartree-Fock spectrum and follows the requested
/// damping homotopy down to zero damping. The reported roots always come from a
/// final undamped stage, so no regularization survives into the energy.
pub(super) fn solve_dyson_roots(
    backend: &dyn DiagonalSecondOrderSelfEnergy,
    orbital_energies: &[f64],
    occupied_orbitals: usize,
    options: &Dy2Options,
) -> Result<QuasiparticleSpectrum> {
    let first_solved = backend.first_solved_orbital();
    let solved = backend.solved_orbitals();
    if first_solved + solved > orbital_energies.len() {
        bail!("the self-energy backend spans more orbitals than the reference provides");
    }
    let reference_frequencies = orbital_energies[first_solved..first_solved + solved].to_vec();

    let mut frequencies = reference_frequencies.clone();
    let mut values = SelfEnergyValues::new(solved);
    let mut total_passes = 0usize;
    let mut continuation_stages = 0usize;
    let mut used_continuation = false;

    let attempt_undamped = matches!(
        options.root_solver,
        DysonRootSolver::Automatic | DysonRootSolver::FixedPoint
    );
    let mut converged = false;
    let mut last_failure = String::new();

    if attempt_undamped {
        let outcome = run_stage(
            backend,
            &reference_frequencies,
            &mut frequencies,
            &mut values,
            0.0,
            options,
            true,
        )?;
        total_passes += outcome.passes;
        converged = outcome.converged;
        if !converged {
            last_failure = outcome.describe_failure(0.0);
            if options.root_solver == DysonRootSolver::FixedPoint {
                bail!(
                    "the DY2 undamped fixed-point iteration did not converge and \
                     dyson_root_solver=fixed-point forbids damping continuation: {last_failure}"
                );
            }
        }
    }

    if !converged {
        // Restart from the reference spectrum so the homotopy begins on the
        // branch that is adiabatically connected to the Hartree-Fock orbital.
        frequencies.copy_from_slice(&reference_frequencies);
        used_continuation = true;
        for stage in 0..options.eta_schedule.len() {
            let damping = options.eta_schedule[stage];
            let outcome = run_stage(
                backend,
                &reference_frequencies,
                &mut frequencies,
                &mut values,
                damping,
                options,
                damping == 0.0,
            )?;
            total_passes += outcome.passes;
            continuation_stages += 1;
            if !outcome.converged {
                bail!(
                    "the DY2 damping continuation failed at eta = {damping:.3e} after {} stages: {}",
                    continuation_stages,
                    outcome.describe_failure(damping)
                );
            }
        }
        converged = true;
    }

    if !converged {
        bail!("the DY2 quasiparticle roots did not converge: {last_failure}");
    }

    // Independent final verification with the physical, undamped self-energy.
    backend.evaluate(&frequencies, 0.0, &mut values)?;
    total_passes += 1;
    reject_nonfinite_self_energy(&values, first_solved)?;

    let status = if used_continuation {
        RootStatus::ConvergedAfterContinuation
    } else {
        RootStatus::Converged
    };
    let mut spectrum = empty_spectrum(
        orbital_energies,
        occupied_orbitals,
        first_solved,
        solved,
        options.frozen_occupied_orbitals,
        status,
    );
    let mut largest_residual = 0.0f64;
    for local in 0..solved {
        let orbital = first_solved + local;
        let residual = frequencies[local] - orbital_energies[orbital] - values.sigma[local];
        largest_residual = largest_residual.max(residual.abs());
        spectrum.quasiparticle_energies[orbital] = frequencies[local];
        spectrum.shifts[orbital] = frequencies[local] - orbital_energies[orbital];
        spectrum.residuals[orbital] = residual;
        spectrum.z_factors[orbital] = 1.0 / (1.0 - values.derivative[local]);
        spectrum.nearest_pole_distance_at_reference(local, &values);
    }
    spectrum.self_energy_passes = total_passes;
    spectrum.continuation_stages = continuation_stages;

    if largest_residual > options.residual_tolerance {
        bail!(
            "the DY2 roots satisfied the damped iteration but the undamped Dyson residual is \
             {largest_residual:.3e} Hartree, which exceeds residual_tolerance {:.3e}",
            options.residual_tolerance
        );
    }
    validate_pole_distances(&spectrum, options)?;
    Ok(spectrum)
}

/// Result of one damping stage of the fixed-point iteration.
struct StageOutcome {
    converged: bool,
    passes: usize,
    largest_step: f64,
    largest_residual: f64,
    crossed_pole: bool,
    worst_orbital: usize,
}

impl StageOutcome {
    /// Renders a diagnostic sentence for a stage that did not converge.
    fn describe_failure(&self, damping: f64) -> String {
        let cause = if self.crossed_pole {
            "the iteration crossed a self-energy pole and left its starting branch"
        } else {
            "the iteration did not reach both tolerances"
        };
        format!(
            "{cause} after {} passes at eta = {damping:.3e}; largest step {:.3e} Hartree, \
             largest residual {:.3e} Hartree, worst orbital {}",
            self.passes,
            self.largest_step,
            self.largest_residual,
            self.worst_orbital + 1
        )
    }
}

/// Runs the damped fixed-point iteration at one fixed damping value,
/// accelerated by Pulay/Anderson DIIS extrapolation when enabled.
///
/// The undamped update is `w <- w - alpha * g(w)` with
/// `g(w) = w - eps - Sigma(w)`, which is the mixed iteration of the original
/// method and converges only linearly. Each damped candidate and the residual
/// it was derived from are also pushed into a DIIS accelerator, exactly as
/// Behemoth's SCF drivers combine Fock matrices weighted by their commutator
/// error; the extrapolated combination of past candidates is used as the next
/// iterate whenever it stays inside a bounded multiple of the plain damped
/// step and, once evaluated, has a true residual strictly smaller than the
/// one it replaces. An extrapolation that leaves that trust region, is not
/// finite, or does not actually improve on verification is discarded for that
/// pass and the DIIS history is cleared, so a momentarily ill-conditioned
/// subspace cannot propagate; the plain damped step is always available as a
/// fallback and DIIS can never change which root is reported, only how
/// quickly the residual reaches it. Mixing itself is still reduced when the
/// residual grows, because a growing residual under damping indicates that
/// the step is overshooting rather than that the root is absent.
fn run_stage(
    backend: &dyn DiagonalSecondOrderSelfEnergy,
    reference_frequencies: &[f64],
    frequencies: &mut [f64],
    values: &mut SelfEnergyValues,
    damping: f64,
    options: &Dy2Options,
    reject_pole_crossing: bool,
) -> Result<StageOutcome> {
    let solved = frequencies.len();
    let mut mixing = options.initial_mixing;
    let mut previous_residual = f64::INFINITY;
    let mut previous_poles_below: Option<Vec<usize>> = None;
    let mut diis = Diis::new(options.diis_subspace);
    let mut candidate_values = SelfEnergyValues::new(solved);
    let mut outcome = StageOutcome {
        converged: false,
        passes: 0,
        largest_step: f64::INFINITY,
        largest_residual: f64::INFINITY,
        crossed_pole: false,
        worst_orbital: 0,
    };

    let trace = dyson_trace_enabled();
    for iteration in 0..options.max_iterations {
        backend.evaluate(frequencies, damping, values)?;
        outcome.passes += 1;
        reject_nonfinite_self_energy(values, backend.first_solved_orbital())?;

        if reject_pole_crossing {
            if let Some(previous) = &previous_poles_below {
                if let Some(orbital) = previous
                    .iter()
                    .zip(&values.poles_below)
                    .position(|(before, after)| before != after)
                {
                    outcome.crossed_pole = true;
                    outcome.worst_orbital = backend.first_solved_orbital() + orbital;
                    return Ok(outcome);
                }
            }
            previous_poles_below = Some(values.poles_below.clone());
        }

        let mut residual = vec![0.0f64; solved];
        let mut largest_residual = 0.0f64;
        let mut worst_orbital = 0usize;
        for local in 0..solved {
            let value = frequencies[local] - reference_frequencies[local] - values.sigma[local];
            residual[local] = value;
            if value.abs() > largest_residual {
                largest_residual = value.abs();
                worst_orbital = backend.first_solved_orbital() + local;
            }
        }
        outcome.largest_residual = largest_residual;
        outcome.worst_orbital = worst_orbital;

        if trace && (iteration < 5 || iteration % 200 == 0) {
            eprintln!(
                "  [dy2-trace] eta={damping:.3e} iter={iteration:>6} largest_residual={largest_residual:.6e} \
                 worst_orbital={} mixing={mixing:.4}",
                worst_orbital + 1,
            );
        }

        let damped_next: Vec<f64> = (0..solved)
            .map(|local| frequencies[local] - mixing * residual[local])
            .collect();

        let next = if options.use_diis {
            diis.push(damped_next.clone(), residual);
            match diis.extrapolate() {
                Some(candidate) if accept_diis_candidate(frequencies, &damped_next, &candidate) => {
                    // Anderson/DIIS assumes the residual is locally linear in
                    // the iterate, which is not true far from the root next to
                    // a self-energy pole, so the candidate is verified against
                    // its own true residual before it is ever committed to.
                    // This extra evaluation is the price of a safety net that
                    // guarantees DIIS can only speed convergence up, never
                    // make an iteration worse than the plain damped fallback.
                    match backend.evaluate(&candidate, damping, &mut candidate_values) {
                        Ok(()) => {
                            outcome.passes += 1;
                            let candidate_residual = (0..solved)
                                .map(|local| {
                                    (candidate[local]
                                        - reference_frequencies[local]
                                        - candidate_values.sigma[local])
                                        .abs()
                                })
                                .fold(0.0, f64::max);
                            if candidate_values.sigma.iter().all(|value| value.is_finite())
                                && candidate_residual < largest_residual
                            {
                                candidate
                            } else {
                                diis.clear();
                                damped_next
                            }
                        }
                        Err(_) => {
                            diis.clear();
                            damped_next
                        }
                    }
                }
                Some(_) => {
                    // The extrapolated point left the plain step's trust
                    // region: an ill-conditioned subspace, not a genuine
                    // improvement. Discard the whole history rather than
                    // letting one bad combination poison the next attempt.
                    diis.clear();
                    damped_next
                }
                None => damped_next,
            }
        } else {
            damped_next
        };

        let mut largest_step = 0.0f64;
        for local in 0..solved {
            largest_step = largest_step.max((next[local] - frequencies[local]).abs());
        }
        outcome.largest_step = largest_step;
        frequencies.copy_from_slice(&next);

        if largest_step < options.step_tolerance && largest_residual < options.residual_tolerance {
            outcome.converged = true;
            return Ok(outcome);
        }

        if largest_residual > previous_residual {
            mixing = (mixing * 0.5).max(MINIMUM_MIXING);
        }
        previous_residual = largest_residual;
    }

    Ok(outcome)
}

/// Reports whether `BEHEMOTH_DY2_TRACE=1` requests per-iteration residual
/// tracing on stderr, a diagnostic tool for investigating slow convergence
/// that is not part of any production output path.
fn dyson_trace_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("BEHEMOTH_DY2_TRACE").as_deref() == Ok("1"))
}

/// Largest multiple of the plain damped step that a DIIS candidate may reach.
///
/// This is a trust-region guard, not a physical parameter: it only decides
/// whether an extrapolation is trusted enough to try, never which root is
/// eventually reported.
const DIIS_TRUST_REGION_FACTOR: f64 = 25.0;

/// Accepts a DIIS candidate only if it is finite and stays within a bounded
/// multiple of the plain damped step's displacement from the current point.
fn accept_diis_candidate(current: &[f64], damped_next: &[f64], candidate: &[f64]) -> bool {
    if candidate.iter().any(|value| !value.is_finite()) {
        return false;
    }
    let mut damped_step = 0.0f64;
    let mut candidate_step = 0.0f64;
    for local in 0..current.len() {
        damped_step = damped_step.max((damped_next[local] - current[local]).abs());
        candidate_step = candidate_step.max((candidate[local] - current[local]).abs());
    }
    candidate_step <= DIIS_TRUST_REGION_FACTOR * damped_step.max(f64::EPSILON)
}

const MINIMUM_MIXING: f64 = 1.0e-3;

/// Builds a spectrum whose frozen orbitals already carry their final values.
fn empty_spectrum(
    orbital_energies: &[f64],
    occupied_orbitals: usize,
    first_solved: usize,
    solved_orbitals: usize,
    frozen_occupied_orbitals: usize,
    solved_status: RootStatus,
) -> QuasiparticleSpectrum {
    let number_of_mos = orbital_energies.len();
    // Orbitals outside the dressed range keep their Hartree-Fock energy: the
    // ones below it because they are frozen, the ones above it because the
    // selected variant deliberately leaves them undressed.
    let mut status = vec![RootStatus::Undressed; number_of_mos];
    status[first_solved..first_solved + solved_orbitals].fill(solved_status);
    status[..frozen_occupied_orbitals].fill(RootStatus::Frozen);
    QuasiparticleSpectrum {
        hartree_fock_energies: orbital_energies.to_vec(),
        // Frozen orbitals keep their Hartree-Fock energy and a zero shift
        // because their dressed values are never used by the energy.
        quasiparticle_energies: orbital_energies.to_vec(),
        shifts: vec![0.0; number_of_mos],
        residuals: vec![0.0; number_of_mos],
        z_factors: vec![1.0; number_of_mos],
        nearest_pole_distances: vec![f64::INFINITY; number_of_mos],
        converged_at_iteration: vec![0; number_of_mos],
        status,
        frozen_occupied_orbitals,
        first_dressed_orbital: first_solved,
        dressed_orbitals: solved_orbitals,
        occupied_orbitals,
        self_energy_passes: 0,
        continuation_stages: 0,
    }
}

impl QuasiparticleSpectrum {
    /// Copies one orbital's pole distance out of a self-energy evaluation.
    fn nearest_pole_distance_at_reference(&mut self, local: usize, values: &SelfEnergyValues) {
        let orbital = self.first_dressed_orbital + local;
        self.nearest_pole_distances[orbital] = values.nearest_pole_distance[local];
    }
}

/// Rejects a self-energy that landed exactly on a pole.
///
/// Such a frequency makes the method genuinely undefined rather than merely
/// hard to converge, so it is reported instead of being shifted away.
fn reject_nonfinite_self_energy(values: &SelfEnergyValues, first_solved: usize) -> Result<()> {
    if let Some(local) = values
        .sigma
        .iter()
        .zip(&values.derivative)
        .position(|(sigma, derivative)| !sigma.is_finite() || !derivative.is_finite())
    {
        bail!(
            "the diagonal self-energy of orbital {} is not finite because the frequency \
             coincides with a self-energy pole; this reference is ill-conditioned for a \
             denominator-dressed second-order method",
            first_solved + local + 1
        );
    }
    Ok(())
}

/// Reports roots that converged suspiciously close to a self-energy pole.
///
/// These are flagged rather than rejected: a small pole distance is physically
/// meaningful information about the charged excitation, and the dressed
/// denominator check in the energy assembly still rejects a genuine breakdown.
fn validate_pole_distances(spectrum: &QuasiparticleSpectrum, options: &Dy2Options) -> Result<()> {
    for orbital in spectrum.pole_adjacent_orbitals(options.minimum_pole_distance) {
        eprintln!(
            "  WARNING: quasiparticle root {} lies {:.3e} Hartree from a self-energy pole, \
             closer than minimum_pole_distance {:.3e}; the dressed energy of this orbital is \
             not a reliable single-particle level",
            orbital + 1,
            spectrum.nearest_pole_distances[orbital],
            options.minimum_pole_distance
        );
    }
    Ok(())
}
