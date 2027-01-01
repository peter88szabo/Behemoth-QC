//! The one entry point the CASSCF uses to solve its CI: basis, start and
//! missed-root check together.
//!
//! ```text
//! cold start (no previous vectors):
//!   1. start vectors: lowest eigenvectors of H in a P space   (ci_guess, ~400 functions)
//!   2. Davidson in CSFs or determinants (with or without the S^2 shift);
//!      CSFs: preconditioned with the P-space block (every solve)
//!   3. probe: Rayleigh-Ritz orthogonal to the roots in a 4x larger P space,
//!      no sigma builds (ci_root_probe)
//!      -> energy below the highest root: add its vector to the guess,
//!         re-solve, compare every energy rank in the target sector and
//!         retain a converged improvement before probing again
//! warm start (previous vectors): step 2 only
//! ```
//!
//! Warm starts skip 1 and 3: they continue from roots that a cold solve
//! already checked, and the optimisation as a whole is checked once more at
//! the final orbitals ([`super::root_check`]). The low-memory Davidson keeps
//! no expansion space for a guess and is solved as before.
//!
//! The three bases share the steps; the P spaces differ:
//!
//! | basis | P space (start and probe) |
//! |---|---|
//! | CSF | CSFs of the requested spin |
//! | determinants + `S^2` shift | CSFs of the target spin; start vectors mapped to determinants by `T`, roots probed through `T^T` |
//! | determinants | whole configurations, every spin |

use anyhow::{ensure, Result};
use ndarray::{concatenate, Array1, Array2, Axis};

use super::ci::{solve_direct_from, DirectCasHamiltonian, DirectCasSolution};
use super::ci_csf::{solve_csf_operator, twice_spin_of, CsfHamiltonian};
use super::ci_guess::{csf_pspace, determinant_pspace, start_vector_count, PSpaceHamiltonian, PSpaceInfo, PROBE_PSPACE_FACTOR};
use super::ci_pspace_precondition::PSpacePreconditioner;
use super::ci_root_probe::{probe_for_missed_root, MISSED_MARGIN};
use super::csf_basis::CsfBasis;
use super::options::{CiBasis, CiMethod};
use super::spin_penalty::{solve_direct_with_spin_penalty, SpinPenalty};
use crate::correlation::xtb_correlation_methods::casci::ActiveSpaceIntegrals;
use crate::numeric::davidson::{DavidsonOperator, DavidsonOptions};

/// At most this many probe-and-re-solve rounds per cold solve.
const MAX_PROBE_ROUNDS: usize = 4;

/// What the start and the check did, for tests and timings.
#[derive(Debug, Clone, Default)]
pub struct CiStartReport {
    pub pspace: Option<PSpaceInfo>,
    /// The probe's P space.
    pub probe_pspace: Option<PSpaceInfo>,
    /// Lowest energy found outside the roots by each probe.
    pub probes: Vec<f64>,
    /// Accepted probe re-solves. A single missing state can move several
    /// energy ranks, so count recoveries once per successful re-solve.
    pub recovered: usize,
    /// Probe P-space build plus the probes themselves.
    pub probe_seconds: f64,
    /// Davidson converged the returned roots (a WARNING is printed if not).
    pub converged: bool,
    /// Davidson iterations of the returned solve.
    pub iterations: usize,
    /// The P space of the preconditioner, when used.
    pub preconditioner: Option<PSpaceInfo>,
}

/// The probe's P space: the start's when that is already the whole space,
/// otherwise `PROBE_PSPACE_FACTOR` times larger.
fn probe_space(start: Option<&PSpaceHamiltonian>, pspace: usize, build: impl Fn(usize) -> Result<PSpaceHamiltonian>) -> Result<PSpaceHamiltonian> {
    match start {
        Some(p) if p.info.complete => Ok(p.clone()),
        _ => build(PROBE_PSPACE_FACTOR * pspace.max(super::ci_guess::DEFAULT_PSPACE / PROBE_PSPACE_FACTOR)),
    }
}

/// Lowest `n_roots` of the active-space problem, in determinants.
///
/// `spin` is the requested `S` (the CSF space, and the P space of the
/// penalised determinant CI); `penalty` applies to determinants only.
#[allow(clippy::too_many_arguments)]
pub fn solve_ci(
    integrals: &ActiveSpaceIntegrals,
    n_roots: usize,
    low_memory: bool,
    davidson: DavidsonOptions,
    method: CiMethod,
    penalty: Option<SpinPenalty>,
    spin: f64,
    guess: Option<&Array2<f64>>,
) -> Result<(DirectCasSolution, CiStartReport)> {
    let cold = guess.is_none() && !low_memory;
    let start = cold && method.pspace > 0;
    let check = cold && method.root_check;
    let count = start_vector_count(n_roots);
    let mut report = CiStartReport::default();
    match method.basis {
        CiBasis::Csf => {
            let mut hamiltonian = CsfHamiltonian::new(integrals, twice_spin_of(spin)?)?;
            let basis = hamiltonian.basis_arc();
            let diagonal = hamiltonian.determinant_diagonal()?;
            let build = |size: usize| csf_pspace(integrals, &basis, &diagonal, size);
            let mut guess_csf = guess.map(|g| basis.columns_to_csfs(g));
            // The P space serves the start (cold solves) and the
            // preconditioner (every solve: the integrals change between
            // macro-iterations, so it is rebuilt, ~0.01 s at 400 CSFs).
            let precondition = method.pspace_preconditioner && method.pspace > 0 && !low_memory;
            let mut start_space = None;
            if start || precondition {
                let p = build(method.pspace)?;
                let (values, vectors) = p.eigensystem()?;
                if start {
                    report.pspace = Some(p.info);
                    guess_csf = Some(p.embed(&vectors, count));
                }
                if precondition {
                    report.preconditioner = Some(p.info);
                    hamiltonian.set_preconditioner(PSpacePreconditioner::new(&p, values, vectors, davidson.min_denominator));
                }
                start_space = Some(p);
            }
            let mut solved = solve_csf_operator(&hamiltonian, integrals, n_roots, low_memory, davidson.clone(), guess_csf.as_ref())?;
            if check && solved.0.converged {
                let probe_p = probe_space(start_space.as_ref().filter(|_| start), method.pspace, build)?;
                report.probe_seconds += probe_p.info.seconds;
                report.probe_pspace = Some(probe_p.info);
                for _ in 0..MAX_PROBE_ROUNDS {
                    let probe = probe_for_missed_root(&probe_p, &solved.1, &solved.0.energies)?;
                    report.probes.push(probe.lowest_outside);
                    report.probe_seconds += probe.seconds;
                    if !probe.missed {
                        break;
                    }
                    let widened = widen(&solved.1, &probe.vector);
                    let resolved = solve_csf_operator(&hamiltonian, integrals, n_roots, low_memory, davidson.clone(), Some(&widened))?;
                    if !accept_recovery(&mut report, &solved.0.energies, &resolved.0, None, probe.lowest_outside)? {
                        break;
                    }
                    solved = resolved;
                }
            }
            report.iterations = solved.0.iterations;
            report.converged = warn_unless_converged(&solved.0, &davidson);
            Ok((solved.0, report))
        }
        CiBasis::Determinants => {
            let hamiltonian = DirectCasHamiltonian::new(integrals)?;
            let diagonal = DavidsonOperator::diagonal(&hamiltonian)?;
            // With the S^2 shift the start and the probe live in the CSFs of
            // the target spin (right-spin vectors, mapped to determinants by
            // T); without it, in whole determinant configurations of every spin.
            let csf_space = match penalty {
                Some(_) => Some(CsfBasis::cached(integrals.n_orbitals, integrals.n_alpha, integrals.n_beta, twice_spin_of(spin)?)?),
                None => None,
            };
            let configurations = CsfBasis::cached(
                integrals.n_orbitals,
                integrals.n_alpha,
                integrals.n_beta,
                integrals.n_alpha.abs_diff(integrals.n_beta),
            )?;
            let build = |size: usize| match &csf_space {
                Some(basis) => csf_pspace(integrals, basis, &diagonal, size),
                None => determinant_pspace(integrals, &configurations, &diagonal, size),
            };
            // P-space vectors (CSF or determinant) as determinant columns
            let to_determinants = |columns: Array2<f64>| match &csf_space {
                Some(basis) => basis.columns_to_determinants(&columns),
                None => columns,
            };
            let mut guess_det = guess.cloned();
            let mut start_space = None;
            if start {
                let p = build(method.pspace)?;
                report.pspace = Some(p.info);
                guess_det = Some(to_determinants(p.start_vectors(count)?));
                start_space = Some(p);
            }
            let solve = |guess: Option<&Array2<f64>>| -> Result<DirectCasSolution> {
                match penalty {
                    Some(p) => solve_direct_with_spin_penalty(integrals, n_roots, low_memory, davidson.clone(), p, guess),
                    None => solve_direct_from(integrals, n_roots, low_memory, davidson.clone(), guess),
                }
            };
            let mut solved = solve(guess_det.as_ref())?;
            if check && solved.converged {
                let probe_p = probe_space(start_space.as_ref(), method.pspace, &build)?;
                report.probe_seconds += probe_p.info.seconds;
                report.probe_pspace = Some(probe_p.info);
                for _ in 0..MAX_PROBE_ROUNDS {
                    // the roots in the probe's basis; with the shift only the
                    // right-spin ones (a wrong-spin root projects to ~0)
                    let (roots, energies) = match &csf_space {
                        Some(basis) => right_spin_roots(basis, &solved),
                        None => (solved.vectors.clone(), solved.energies.clone()),
                    };
                    if roots.ncols() == 0 {
                        break;
                    }
                    let probe = probe_for_missed_root(&probe_p, &roots, &energies)?;
                    report.probes.push(probe.lowest_outside);
                    report.probe_seconds += probe.seconds;
                    if !probe.missed {
                        break;
                    }
                    let extra = to_determinants(probe.vector.clone().insert_axis(Axis(1)));
                    let widened = widen(&solved.vectors, &extra.column(0).to_owned());
                    let resolved = solve(Some(&widened))?;
                    if !accept_recovery(&mut report, &energies, &resolved, csf_space.as_deref(), probe.lowest_outside)? {
                        break;
                    }
                    solved = resolved;
                }
            }
            report.iterations = solved.iterations;
            report.converged = warn_unless_converged(&solved, &davidson);
            Ok((solved, report))
        }
    }
}

/// The solver's `converged` flag used to be dropped: an unconverged CI went
/// on into the densities and the gradient without a word.
fn warn_unless_converged(solved: &DirectCasSolution, davidson: &DavidsonOptions) -> bool {
    if !solved.converged {
        println!(
            "  WARNING: the CI did not converge ({} Davidson iterations, limit {}, residual tolerance {:.1e}); the energies and \
             densities of this solve are not converged",
            solved.iterations, davidson.max_iter, davidson.tolerance
        );
    }
    solved.converged
}

/// The right-spin roots of a shifted determinant solve in CSF coordinates.
fn right_spin_roots(basis: &CsfBasis, solved: &DirectCasSolution) -> (Array2<f64>, Vec<f64>) {
    let projected = basis.columns_to_csfs(&solved.vectors);
    let kept: Vec<usize> = (0..projected.ncols())
        .filter(|&k| projected.column(k).dot(&projected.column(k)) > 0.5)
        .collect();
    let mut roots = Array2::<f64>::zeros((projected.nrows(), kept.len()));
    for (j, &k) in kept.iter().enumerate() {
        let norm = projected.column(k).dot(&projected.column(k)).sqrt();
        roots.column_mut(j).assign(&projected.column(k).mapv(|v| v / norm));
    }
    (roots, kept.iter().map(|&k| solved.energies[k]).collect())
}

/// Check a widened solve against the *ordered* energies of the probed
/// sector, in Hartree. The highest energy is a useful cutoff for the probe,
/// but it can stay fixed when a missing interior state displaces just one
/// member of a degenerate multiplet. By the variational principle a larger
/// search space containing the original vectors should not raise any rank
/// beyond numerical tolerance. A changed basis within a degenerate space
/// alone is not evidence of recovery.
///
/// The probe assumes converged input roots. Davidson's convergence flag
/// tests the residual of every requested eigenpair. For a spin penalty the
/// energies are physical expectation values, ordered by the shifted solver.
/// Compare the same target-spin projection used in the probe, sorting only
/// temporary energies so the solution's vector columns remain paired.
pub(super) fn accept_recovery(
    report: &mut CiStartReport,
    before: &[f64],
    resolved: &DirectCasSolution,
    target: Option<&CsfBasis>,
    found: f64,
) -> Result<bool> {
    ensure!(
        resolved.converged,
        "CI probe found a state at {found:.10} Eh, but the widened Davidson solve did not converge"
    );
    let mut after = match target {
        Some(basis) => right_spin_roots(basis, resolved).1,
        None => resolved.energies.clone(),
    };
    ensure!(
        !before.is_empty() && after.len() >= before.len(),
        "CI recovery lost requested states ({} before, {} after)", before.len(), after.len()
    );
    ensure!(
        found.is_finite() && before.iter().chain(&after).all(|e| e.is_finite()),
        "non-finite energy in the CI root recovery check"
    );
    let mut old = before.to_vec();
    old.sort_by(f64::total_cmp);
    after.sort_by(f64::total_cmp);
    let mut improvement = None;
    for (rank, (&previous, &new)) in old.iter().zip(&after).enumerate() {
        ensure!(
            new <= previous + MISSED_MARGIN,
            "CI recovery raised energy rank {} from {previous:.10} to {new:.10} Eh after a probe at {found:.10} Eh",
            rank + 1
        );
        if new < previous - MISSED_MARGIN && improvement.is_none() {
            improvement = Some((rank + 1, previous, new));
        }
    }
    if let Some((rank, previous, new)) = improvement {
        report.recovered += 1;
        println!(
            "  CI root check: recovered a missed state (probe {found:.10} Eh), energy rank {rank} changed from {previous:.10} to {new:.10} Eh"
        );
        Ok(true)
    } else {
        Ok(false)
    }
}

/// The roots plus the probe's vector, as the next guess.
fn widen(roots: &Array2<f64>, extra: &Array1<f64>) -> Array2<f64> {
    concatenate(Axis(1), &[roots.view(), extra.view().insert_axis(Axis(1))]).expect("same row count")
}
