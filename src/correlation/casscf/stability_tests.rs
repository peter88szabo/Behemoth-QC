//! The screened stability check against the plain one.
//!
//! Baseline (plain Davidson on CI-relaxed products, 2026-10-01): the water
//! CAS(4,4) saddle took 3 relaxed products. The formaldehyde SA(3) plain
//! search took 25 (the subspace cap). Check its actual residual separately
//! from the independently screened estimate of the minimum.

use anyhow::Result;

use super::driver::restricted_casscf;
use super::options::{CasscfOptions, CiBackend, OrbitalSolver};
use super::spin_penalty::SpinPenalty;
use super::stability::{relaxed_mode, StabilityAction, StabilityAlgorithm, StabilityOutcome, StabilityStop};
use crate::correlation::casci::AbInitioCasciActiveSpace;
use crate::correlation::xtb_correlation_methods::casci::CasciOptions;
use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfOptions, RhfResult};
use crate::molecule::Molecule;

const WATER: &str = "3
H2O
O 0.000000 0.000000 0.000000
H 0.000000 0.757000 0.587000
H 0.000000 -0.757000 0.587000
";
const FORMALDEHYDE: &str = "4
formaldehyde
C 0.000000 0.000000 0.000000
O 0.000000 0.000000 1.208000
H 0.000000 0.943000 -0.587000
H 0.000000 -0.943000 -0.587000
";

fn rhf(xyz: &str, basis: &str) -> Result<RhfResult> {
    let mut molecule = Molecule::new(xyz).charge(0).multi(1).basis(basis);
    restricted_hartree_fock(&mut molecule, &RhfOptions { verbosity: 0, ..RhfOptions::default() })
}

fn settings(active: Vec<usize>, n_states: usize, action: StabilityAction, algorithm: StabilityAlgorithm) -> CasscfOptions {
    CasscfOptions {
        active_space: AbInitioCasciActiveSpace::new(active),
        ci: CasciOptions { build_dense_hamiltonian: false, ..CasciOptions::default() },
        backend: CiBackend::Davidson,
        state_weights: vec![1.0 / n_states as f64; n_states],
        spin_penalty: (n_states > 1).then(SpinPenalty::default),
        stability: action,
        stability_algorithm: algorithm,
        verbosity: 0,
        ..CasscfOptions::default()
    }
}

/// For the symmetric tridiagonal matrix with diagonal 1.99 and neighbouring
/// couplings -1, the lowest eigenvalue in the first k coordinates is
/// 1.99 - 2 cos(pi/(k+1)). Starting on the first three rotations expands
/// this space by one coordinate per product. At k=25 the estimate is
/// positive while the full 40-dimensional Hessian has a negative mode.
#[test]
fn subspace_limit_does_not_certify_an_unresolved_positive_ritz_value() -> Result<()> {
    let n = 40;
    let diagonal = vec![1.99; n];
    let mut apply = |v: &[f64]| {
        let mut hv: Vec<_> = v.iter().map(|x| 1.99 * x).collect();
        for i in 1..n {
            hv[i - 1] -= v[i];
            hv[i] -= v[i - 1];
        }
        Ok(hv)
    };
    let starts = || (0..3).map(|k| {
        let mut v = vec![0.0; n];
        v[k] = 1.0;
        v
    }).collect();
    let exact = |k: usize| 1.99 - 2.0 * (std::f64::consts::PI / (k + 1) as f64).cos();
    assert!(exact(n) < -0.004);
    for relative in [false, true] {
        let capped = relaxed_mode(&diagonal, starts(), relative, 25, &mut apply)?;
        assert!((capped.lowest - exact(25)).abs() < 1.0e-12);
        assert!(capped.lowest > 0.0 && capped.residual_norm > 0.01);
        assert_eq!(capped.stop, StabilityStop::SubspaceLimit);
        let outcome = capped.stop.outcome(capped.lowest);
        assert_eq!(outcome, StabilityOutcome::Inconclusive);
        assert!(!outcome.should_restart(StabilityAction::Restart));

        let extended = relaxed_mode(&diagonal, starts(), relative, n, &mut apply)?;
        assert_eq!(extended.stop, StabilityStop::NegativeCurvature);
        assert_eq!(extended.stop.outcome(extended.lowest), StabilityOutcome::Saddle);
        assert!(extended.lowest >= exact(n) - 1.0e-12 && extended.lowest < 0.0);
        println!("cap {:+.10}, residual {:.8}, extended {:+.10}, exact {:+.10}",
            capped.lowest, capped.residual_norm, extended.lowest, exact(n));
    }
    Ok(())
}

/// A preconditioner can squash the correction below the independence
/// cutoff even though the residual in the omitted coordinate is large.
#[test]
fn a_stalled_search_is_inconclusive_and_the_last_product_can_still_converge() -> Result<()> {
    let mut apply = |v: &[f64]| Ok(vec![v[0] + 0.2 * v[1], 0.2 * v[0] + v[1]]);
    let stalled = relaxed_mode(&[1.0, 1.0e10], vec![vec![1.0, 0.0]], true, 2, &mut apply)?;
    assert_eq!(stalled.stop, StabilityStop::DependentCorrection);
    assert_eq!(stalled.stop.outcome(stalled.lowest), StabilityOutcome::Inconclusive);
    assert!((stalled.residual_norm - 0.2).abs() < 1.0e-14);
    let complete = relaxed_mode(&[1.0; 2], vec![vec![1.0, 0.0]], true, 2, &mut apply)?;
    assert_eq!(complete.stop, StabilityStop::ResidualConverged);
    assert_eq!(complete.stop.outcome(complete.lowest), StabilityOutcome::Minimum);
    assert!((complete.lowest - 0.8).abs() < 1.0e-14);
    assert!(complete.residual_norm < 1.0e-14);
    Ok(())
}

/// At the water CAS(4,4) point trust-region Newton stops on (-74.9761711881,
/// relaxed lowest eigenvalue -6.0e-2) the fixed-CI Hessian is already negative.
/// For one state the CI-relaxed Hessian lies below it, so that alone proves the
/// saddle: no CI-relaxed product is needed.
#[test]
fn a_negative_fixed_ci_eigenvalue_proves_the_water_saddle() -> Result<()> {
    let reference = rhf(WATER, "sto-3g")?;
    let eris = reference.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    for algorithm in [StabilityAlgorithm::Plain, StabilityAlgorithm::Screened] {
        let mut options = settings(vec![3, 4, 5, 6], 1, StabilityAction::Report, algorithm);
        options.orbital_solver = OrbitalSolver::TrustRegionNewton;
        let result = restricted_casscf(&reference, eris, &options)?;
        let report = result.stability.as_ref().unwrap();
        println!(
            "  {algorithm:?}: E {:.10}  lowest {:+.4e}{}  relaxed products {}  fixed-CI products {}",
            result.energy,
            report.lowest_eigenvalue,
            if report.bound { " (fixed-CI bound)" } else { "" },
            report.hessian_products,
            report.fixed_ci_products
        );
        assert!(!report.stable, "{algorithm:?}: the -74.9762 saddle was not flagged");
        assert_eq!(report.outcome(), StabilityOutcome::Saddle);
        assert!(report.residual_norm.is_finite());
        assert!(!report.outcome().should_restart(StabilityAction::Report));
        assert!(report.outcome().should_restart(StabilityAction::Restart));
        if algorithm == StabilityAlgorithm::Screened {
            assert!(report.bound, "the saddle should be proven by the fixed-CI bound");
            assert_eq!(report.stop, StabilityStop::FixedCiBound);
            assert_eq!(report.hessian_products, 0, "no CI-relaxed product is needed to prove this saddle");
        }
    }
    Ok(())
}

/// Formaldehyde SA(3) CAS(4,3)/6-31G reaches the same energy and approximately
/// the same curvature in all three modes. At the 25-product cap the plain
/// residual was 2.04e-4, exceeding its 3.17e-5 target. Demand an explicit
/// inconclusive result in that case, and positive convergence in both modes
/// that use the relative criterion. Keep the energy and cost checks.
#[test]
fn the_screened_check_confirms_the_formaldehyde_minimum_with_fewer_relaxed_products() -> Result<()> {
    let reference = rhf(FORMALDEHYDE, "6-31g")?;
    let eris = reference.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let mut lowest = Vec::new();
    let mut products = Vec::new();
    for algorithm in [StabilityAlgorithm::Plain, StabilityAlgorithm::Screened, StabilityAlgorithm::Relative] {
        let result = restricted_casscf(&reference, eris, &settings(vec![6, 7, 8], 3, StabilityAction::Restart, algorithm))?;
        let report = result.stability.as_ref().unwrap();
        println!(
            "  {algorithm:?}: E_avg {:.10}  lowest {:+.4e}  relaxed products {}  fixed-CI products {}  check {:.3} s",
            result.energy, report.lowest_eigenvalue, report.hessian_products, report.fixed_ci_products, report.seconds
        );
        println!("  {}", report.summary());
        assert!(result.converged);
        assert!((report.lowest_eigenvalue - 0.0317).abs() < 0.003);
        let strict_target = (1.0e-3 * report.lowest_eigenvalue.abs()).max(2.5e-5);
        if algorithm == StabilityAlgorithm::Plain && report.residual_norm >= strict_target {
            assert_eq!(report.hessian_products, 25);
            assert_eq!(report.stop, StabilityStop::SubspaceLimit);
            assert_eq!(report.outcome(), StabilityOutcome::Inconclusive);
            assert!(!report.stable);
            assert!(report.summary().contains("INCONCLUSIVE"));
            assert!(!report.summary().contains("SADDLE"));
        } else {
            assert_eq!(report.stop, StabilityStop::ResidualConverged);
            assert_eq!(report.outcome(), StabilityOutcome::Minimum);
            assert!(report.stable, "{algorithm:?}: {}", report.summary());
            assert!(report.residual_norm < 0.1 * report.lowest_eigenvalue);
        }
        assert!((result.energy - (-113.651_681_757_5)).abs() < 1.0e-7, "{algorithm:?}: ended at {:.10}", result.energy);
        lowest.push(report.lowest_eigenvalue);
        products.push(report.hessian_products);
    }
    assert!(products[1] < products[0], "screened {} relaxed products, plain {}", products[1], products[0]);
    let relative = (lowest[1] - lowest[0]).abs() / lowest[0].abs();
    assert!(relative < 0.1, "lowest eigenvalue {:+.4e} vs plain {:+.4e}", lowest[1], lowest[0]);
    Ok(())
}

/// A restart that converges ABOVE the saddle point it left used to be
/// returned (`optimise_to_a_minimum` took any restart result). Simulated here
/// (the restart's energy raised by 1 Eh, deterministic): the lower
/// saddle-point result must come back, flagged as a saddle.
#[test]
fn an_uphill_restart_keeps_the_lower_saddle_point() -> Result<()> {
    use super::driver::optimise;
    use super::stability::optimise_to_a_minimum;
    use std::cell::Cell;

    let reference = rhf(WATER, "sto-3g")?;
    let eris = reference.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let mut options = settings(vec![3, 4, 5, 6], 1, StabilityAction::Restart, StabilityAlgorithm::Plain);
    options.orbital_solver = OrbitalSolver::TrustRegionNewton;
    let calls = Cell::new(0);
    let first = Cell::new(f64::NAN);
    let result = optimise_to_a_minimum(&reference, eris, &options, |start, inner| {
        calls.set(calls.get() + 1);
        let mut result = optimise(start, eris, inner)?;
        if calls.get() == 1 {
            first.set(result.energy);
        } else {
            result.energy += 1.0;
        }
        Ok(result)
    })?;
    println!("  saddle {:.10}, returned {:.10} after {} optimisations", first.get(), result.energy, calls.get());
    assert_eq!(calls.get(), 2, "the saddle was not restarted");
    assert!((result.energy - first.get()).abs() < 1.0e-12, "the uphill restart result was returned");
    assert_eq!(result.stability.as_ref().unwrap().outcome(), StabilityOutcome::Saddle);
    Ok(())
}
