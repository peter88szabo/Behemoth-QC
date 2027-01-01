//! Regression cases for geometry history, exact pruning parameters and
//! overlapping jobs. Use complete grids at the same geometry for equality.
//! At different geometries compare angular profiles before weight filtering.

use super::*;
use crate::correlation::dft::{BeckeRadiusAdjustment, MolecularGrid};
use crate::molecule::Molecule;
use std::sync::Barrier;

/// Only one O–H bond varies (ångström). The two default AMG profiles have
/// different point counts, so accidentally sharing either plan is detectable.
fn water(r: f64) -> Molecule {
    Molecule::new(&format!(
        "3
AMG isolation
O 0.0 0.0 0.0
H {r} 0.0 0.0
H -0.24 0.93 0.0
"
    ))
}

fn build(r: f64, options: &MolecularGridOptions) -> MolecularGrid {
    MolecularGrid::build(&water(r), options).unwrap()
}

/// Compare geometry, partitioned and unpartitioned weights and diagnostics.
/// Exact equality is expected for the deterministic assembly at fixed inputs.
/// The planning time is a measurement and therefore excluded.
fn identical(a: &MolecularGrid, b: &MolecularGrid) {
    let count = |g: &MolecularGrid| {
        let s = g.statistics();
        (
            s.candidate_points,
            s.retained_points,
            s.ceiling_capped_shells,
            s.shells,
        )
    };
    assert_eq!(count(a), count(b));
    assert!(a.owners() == b.owners());
    assert!(a.weights() == b.weights());
    assert!(a.base_weights() == b.base_weights());
    assert!((0..a.len()).all(|i| a.point(i) == b.point(i)));
}

fn amg(threshold: f64, freeze: bool) -> MolecularGridOptions {
    let mut options = MolecularGridOptions::default();
    let GridPruning::Amg {
        threshold: t,
        freeze: enabled,
        ..
    } = &mut options.pruning
    else {
        panic!("this regression exercises the default AMG grid")
    };
    *t = threshold;
    *enabled = freeze;
    options
}

#[test]
fn independent_grid_builds_do_not_depend_on_order() {
    let settings = MolecularGridOptions::default();
    let control = amg(1e-10, false);
    let a = build(0.96, &control);
    let b = build(1.05, &control);
    assert_ne!(
        a.statistics().candidate_points,
        b.statistics().candidate_points
    );
    for (r, expected) in [(0.96, &a), (1.05, &b), (0.96, &a)] {
        identical(&build(r, &settings), expected);
    }
}

#[test]
fn settings_that_display_the_same_and_different_radii_get_distinct_plans() {
    let a = amg(1.051e-10, true);
    let b = amg(1.149e-10, true);
    let c = MolecularGridOptions {
        radius_adjustment: BeckeRadiusAdjustment::None,
        ..b.clone()
    };
    let expected = [&a, &b, &c].map(|options| build(0.96, options));
    assert_ne!(
        expected[0].statistics().candidate_points,
        expected[1].statistics().candidate_points
    );
    assert_ne!(
        expected[1].statistics().candidate_points,
        expected[2].statistics().candidate_points
    );

    let scope = TrajectoryGridFreeze::for_calculation();
    for i in [0, 1, 2, 1, 0] {
        identical(&build(0.96, [&a, &b, &c][i]), &expected[i]);
    }
    assert_eq!(scope.plans.entries.borrow().len(), 3);
    assert!(scope.plans.find(&a, &[1, 1, 8]).is_none());
    let mut other = a.clone();
    other.radial_points += 1;
    assert!(scope.plans.find(&other, &[8, 1, 1]).is_none());
    other = a.clone();
    other.angular_points = 590;
    assert!(scope.plans.find(&other, &[8, 1, 1]).is_none());
}

#[test]
fn displacement_keeps_orders_but_moves_points_and_preserves_cap_count() {
    let opts = MolecularGridOptions::default();
    let a = build(0.96, &opts);
    let b = build(1.05, &opts);
    {
        let _scope = TrajectoryGridFreeze::for_calculation();
        identical(&a, &build(0.96, &opts));
        let moved = build(1.05, &opts);
        assert!(a.statistics().ceiling_capped_shells > 0);
        assert_eq!(
            moved.statistics().ceiling_capped_shells,
            a.statistics().ceiling_capped_shells
        );
        assert_eq!(
            a.statistics().candidate_points,
            moved.statistics().candidate_points
        );
        assert_ne!(
            b.statistics().candidate_points,
            moved.statistics().candidate_points
        );
        assert!(a.weights() != moved.weights());
        // Returning along a trajectory recovers every original point.
        identical(&a, &build(0.96, &opts));
    }
    identical(&b, &build(1.05, &opts));
}

#[test]
fn nested_guards_restore_only_live_scopes_even_after_errors() {
    let opts = MolecularGridOptions::default();
    let a = TrajectoryGridFreeze::engage();
    let first = build(0.96, &opts);
    let b = {
        let _inner = TrajectoryGridFreeze::engage();
        build(1.05, &opts)
    };
    assert_ne!(
        first.statistics().candidate_points,
        b.statistics().candidate_points
    );
    assert_eq!(
        build(1.05, &opts).statistics().candidate_points,
        first.statistics().candidate_points
    );
    let inner = TrajectoryGridFreeze::engage();
    let weak = Rc::downgrade(&a.plans);
    drop(a);
    assert!(weak.upgrade().is_none());
    identical(&build(1.05, &opts), &b);
    drop(inner);
    assert!(GridPlans::active(opts.pruning).is_none());
    let failure = || -> anyhow::Result<()> {
        let _scope = TrajectoryGridFreeze::engage();
        MolecularGrid::build(&water(0.0), &opts)?;
        Ok(())
    };
    assert!(failure().is_err());
    assert!(GridPlans::active(opts.pruning).is_none());
}

#[test]
fn parallel_trajectories_choose_independent_profiles() {
    let barrier = Barrier::new(2);
    let opts = MolecularGridOptions::default();
    std::thread::scope(|scope| {
        let jobs = [0.96, 1.05].map(|r| {
            let opts = &opts;
            let barrier = &barrier;
            scope.spawn(move || {
                let _scope = TrajectoryGridFreeze::engage();
                barrier.wait();
                let first = build(r, opts);
                barrier.wait();
                // Both trajectories are still live. The second grid must
                // retain its own original orders even at common coordinates.
                let second = build(1.0, opts);
                (
                    first.statistics().candidate_points,
                    second.statistics().candidate_points,
                )
            })
        });
        let counts = jobs.map(|j| j.join().unwrap());
        assert_ne!(counts[0].0, counts[1].0);
        for (reference, displaced) in counts {
            assert_eq!(reference, displaced);
        }
    });
}

#[test]
fn explicit_and_automatic_freeze_have_separate_lifetimes() {
    let opts = amg(1e-10, false);
    let adaptive = GridPruning::adaptive_default();
    let _job = TrajectoryGridFreeze::for_calculation();
    assert!(GridPlans::active(opts.pruning).is_none());
    assert!(GridPlans::active(adaptive).is_none());
    {
        let guard = TrajectoryGridFreeze::engage();
        assert!(GridPlans::active(adaptive).is_some());
        assert!(GridPlans::active(GridPruning::None).is_none());
        let a = build(0.96, &opts);
        let b = build(1.05, &opts);
        assert_eq!(
            a.statistics().candidate_points,
            b.statistics().candidate_points
        );
        let settings = MolecularGridOptions {
            pruning: adaptive,
            ..opts.clone()
        };
        let a = build(0.96, &settings);
        let b = build(1.05, &settings);
        assert_eq!(
            a.statistics().candidate_points,
            b.statistics().candidate_points
        );
        assert_eq!(guard.plans.entries.borrow().len(), 2);
    }
    assert!(GridPlans::active(opts.pruning).is_none());
}

#[test]
fn hessian_uses_the_central_plans_and_releases_standalone_scopes() {
    use crate::normalmode::fd_hessian::numerical_hessian_from_gradients;
    let opts = MolecularGridOptions::default();
    for central in [true, false] {
        let scope = central.then(TrajectoryGridFreeze::for_calculation);
        let mut counts = Vec::new();
        if central {
            counts.push(build(0.96, &opts).statistics().candidate_points);
        }
        // Dummy quadratic gradient in atomic units. A deliberately large
        // change of grid geometry between signs probes callback lifetime,
        // independent of a particular electronic-structure model.
        numerical_hessian_from_gradients(&[0.0], 0.01, 0, |x| {
            let r = if x[0] > 0.0 { 1.05 } else { 0.96 };
            counts.push(build(r, &opts).statistics().candidate_points);
            Ok(x.to_vec())
        })
        .unwrap();
        assert!(counts.iter().all(|n| *n == counts[0]));
        drop(scope);
        assert!(GridPlans::active(opts.pruning).is_none());
    }
}

/// End-to-end PBE/STO-3G check of independent single points. A fresh grid
/// at B with automatic freezing disabled is the control. Inside a deliberate
/// A-anchored displacement, B uses A's orders. The difference in that case
/// is physically a quadrature choice, not a change of state or geometry.
#[test]
fn water_pbe_energy_and_forces_are_independent_of_previous_jobs() {
    use crate::correlation::dft::functionals::Pbe;
    use crate::correlation::dft::{restricted_kohn_sham_gga_gradient, RksOptions};
    use crate::hamiltonian::hartree_fock::RhfInitialGuess;

    let evaluate_b = |freeze| {
        let options = RksOptions {
            grid: amg(1e-10, freeze),
            grid_response: true,
            initial_guess: RhfInitialGuess::CoreHamiltonian,
            max_memory_mb: 256,
            verbosity: 0,
            ..RksOptions::default()
        };
        let mut b = water(1.05).basis("sto-3g");
        let result = restricted_kohn_sham_gga_gradient(&mut b, &options, Pbe, "PBE").unwrap();
        assert!(result.rks.converged);
        (result.rks.total_energy, result.gradient)
    };

    let (fresh, gradient) = evaluate_b(false);
    let anchor = MolecularGridOptions::default();
    let _a = build(0.96, &anchor);
    let (energy, actual) = evaluate_b(true);
    let max_diff = |g: &[[f64; 3]]| {
        assert_eq!(g.len(), gradient.len());
        g.iter()
            .flatten()
            .zip(gradient.iter().flatten())
            .map(|(x, y)| {
                assert!(x.is_finite() && y.is_finite());
                (x - y).abs()
            })
            .fold(0.0, f64::max)
    };
    eprintln!(
        "PBE B fresh {fresh:.14} Eh, independent B after A ΔE={:.3e} Eh max Δg={:.3e} Eh/bohr",
        energy - fresh,
        max_diff(&actual)
    );
    assert!((energy - fresh).abs() < 1e-11);
    assert!(max_diff(&actual) < 1e-10);

    let _scope = TrajectoryGridFreeze::engage();
    let _reference = build(0.96, &anchor);
    let (frozen, displaced) = evaluate_b(true);
    eprintln!(
        "PBE B on A's angular plan ΔE={:.6e} Eh max Δg={:.6e} Eh/bohr",
        frozen - fresh,
        max_diff(&displaced)
    );
    assert!(frozen.is_finite());
    assert!(max_diff(&displaced) > 1e-10);
}
