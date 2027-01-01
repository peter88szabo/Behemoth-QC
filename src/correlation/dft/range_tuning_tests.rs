//! Parameter consistency and spin-limit checks for the tunable LC family.
use super::functionals::{GgaFunctional, LibxcHybridGga};
use super::{range_tuning, GridPruning, RksOptions};
use crate::molecule::Molecule;

#[test]
fn range_tuning_clone_keeps_semilocal_parameter_and_exchange_kernel() {
    let f = LibxcHybridGga::lc_wpbe_with_omega(0.23).unwrap();
    let clone = f.clone();
    let density = [0.31, 0.18, 0.07, 0.01, 0.05];
    let evaluate =
        |f: &LibxcHybridGga| f.evaluate(density[0], density[1], density[2], density[3], density[4]);
    let a = evaluate(&f);
    let b = evaluate(&clone);
    assert_eq!(a.energy_density, b.energy_density);
    assert_eq!(
        format!("{:?}", f.range_separation()),
        format!("{:?}", clone.range_separation())
    );
    let default = evaluate(&LibxcHybridGga::new_for_scf("hyb_gga_xc_lc_wpbe").unwrap());
    assert!((a.energy_density - default.energy_density).abs() > 1e-4);
    for omega in [0.0, -0.1, f64::NAN, f64::INFINITY] {
        assert!(LibxcHybridGga::lc_wpbe_with_omega(omega).is_err());
    }
}

#[test]
fn range_tuning_default_parameter_matches_published_recipe_and_spin_limit() {
    let m = Molecule::new(
        "2
H2
H 0 0 0
H 0 0 .74
",
    )
    .basis("sto-3g")
    .multi(1);
    let mut o = RksOptions {
        max_memory_mb: 512,
        verbosity: 0,
        energy_tolerance: 1e-11,
        density_tolerance: 1e-10,
        orbital_gradient_tolerance: 1e-9,
        ..Default::default()
    };
    o.grid.radial_points = 45;
    o.grid.angular_points = 194;
    o.grid.pruning = GridPruning::None;
    let r = range_tuning::state(&m, &o, 0.4, false).unwrap();
    let u = range_tuning::state(&m, &o, 0.4, true).unwrap();
    let original = m
        .clone()
        .density_functional_closed_shell_libxc(&o, "hyb_gga_xc_lc_wpbe")
        .unwrap();
    assert!((r.energy - original.total_energy).abs() < 1e-10);
    assert!((r.energy - u.energy).abs() < 1e-10);
    let settings = range_tuning::TuningOptions {
        omega_min: 0.1,
        omega_max: 0.8,
        omega_tolerance: 0.02,
        scan_points: 3,
        max_evaluations: 16,
        ..Default::default()
    };
    let result = range_tuning::tune(&m, &o, &settings).unwrap();
    println!(
        "IPSEARCH status={:?} best={:.12} bracket={:?} boundary={}",
        result.status, result.best.omega, result.bracket, result.boundary_minimum
    );
    for t in &result.trials {
        println!(
            "IPTRIAL omega={:.12} residual={:.12e} objective={:.12e}",
            t.omega, t.residual, t.objective
        );
    }
    // On H₂/STO-3G the IP residual stays positive and decreases through
    // the upper boundary. A narrow final interval near 0.8 bohr⁻¹ cannot
    // supply an interior optimum. Preserve this distinction in the trace.
    assert_eq!(result.status, range_tuning::TuningStatus::BoundaryMinimum);
    assert_eq!(result.best.omega, settings.omega_max);
    assert_eq!(result.bracket[1], settings.omega_max);
    assert!(result.bracket[1] - result.bracket[0] <= settings.omega_tolerance);
    assert!(result.boundary_minimum && !result.converged);
    assert!(result.ensure_converged().is_err());
    let trace = serde_json::to_value(&result).unwrap();
    assert_eq!(trace["status"], "boundary_minimum");
    assert_eq!(trace["converged"], false);
    assert_eq!(trace["trials"].as_array().unwrap().len(), result.trials.len());
    let mut ordered: Vec<_> = result.trials.iter().collect();
    ordered.sort_by(|a, b| a.omega.total_cmp(&b.omega));
    assert!(result.best.residual > 0.0);
    assert!(ordered.windows(2).all(|p| p[0].residual > p[1].residual));
    for t in result.trials {
        assert!((t.residual - (t.neutral.homo + t.cation.energy - t.neutral.energy)).abs() < 1e-14);
        assert_eq!(t.objective, t.residual * t.residual);
        assert!(result.best.objective <= t.objective);
    }
}

/// An IP residual ω−ω* isolates bracket arithmetic from the KS solve.
fn parabola(opts: &range_tuning::TuningOptions, target: f64) -> range_tuning::TuningResult {
    scalar_search(opts, |omega| omega - target)
}

/// Minimize a controlled residual squared, in Eh². State records are inert.
/// Reject any duplicate electronic evaluation or excursion beyond the range.
fn scalar_search(
    opts: &range_tuning::TuningOptions,
    ip_residual: impl Fn(f64) -> f64,
) -> range_tuning::TuningResult {
    let mut seen = std::collections::HashSet::new();
    let result = range_tuning::minimize(opts, |omega| {
        assert!(seen.insert(omega.to_bits()));
        assert!((opts.omega_min..=opts.omega_max).contains(&omega));
        let state = range_tuning::State {
            charge: 0,
            multiplicity: 1,
            energy: 0.,
            homo: 0.,
            spin_squared: 0.,
            iterations: 0,
        };
        let residual = ip_residual(omega);
        Ok(range_tuning::Trial {
            omega,
            neutral: state.clone(),
            cation: state,
            ionization_energy: 0.,
            residual,
            objective: residual * residual,
        })
    })
    .unwrap();
    assert_eq!(seen.len(), result.trials.len());
    assert!(seen.len() <= opts.max_evaluations);
    result
}

/// A narrow zero sampled by the initial scan competes with a broad local
/// minimum near 0.63 bohr⁻¹. A state switch could produce this behavior.
/// The search must keep the actual best point, but cannot certify it on
/// the strength of a small interval around a different stationary point.
#[test]
fn ip_search_keeps_a_better_sample_outside_the_final_bracket() {
    let opts = range_tuning::TuningOptions {
        omega_min: 0.125,
        omega_max: 0.875,
        scan_points: 3,
        ..Default::default()
    };
    let r = scalar_search(&opts, |omega| {
        if omega == 0.5 {
            0.0
        } else {
            (omega - 0.63).hypot(0.1)
        }
    });
    assert_eq!(r.status, range_tuning::TuningStatus::MinimumOutsideBracket);
    assert_eq!(r.best.omega, 0.5);
    assert_eq!(r.best.objective, 0.);
    assert!(r.best.omega < r.bracket[0]);
    assert!(r.bracket[1] - r.bracket[0] <= opts.omega_tolerance);
    assert!(!r.boundary_minimum && !r.converged && r.ensure_converged().is_err());
}

/// All seven initial points collapse onto two adjacent binary64 numbers.
/// Both orientations must stop without spending more SCFs or reporting
/// an unconstrained optimum.
#[test]
fn adjacent_omega_endpoints_terminate_at_machine_resolution() {
    let opts = range_tuning::TuningOptions {
        omega_min: 1.,
        omega_max: 1. + f64::EPSILON,
        omega_tolerance: 1e-18,
        ..Default::default()
    };
    for target in [0., 2.] {
        let r = parabola(&opts, target);
        assert_eq!(r.trials.len(), 2);
        assert_eq!(r.bracket, [opts.omega_min, opts.omega_max]);
        assert_eq!(r.status, range_tuning::TuningStatus::ResolutionLimit);
        assert!(!r.converged && r.ensure_converged().is_err());
    }
}

/// A numerical bracket can meet the requested width while the physical
/// optimum remains outside the search. Report that case separately
/// from an interior minimum and an exhausted evaluation budget.
#[test]
fn ip_search_distinguishes_boundaries_budgets_and_interior_minima() {
    use range_tuning::TuningStatus;
    let mut opts = range_tuning::TuningOptions::default();
    for target in [0., 2.] {
        let r = parabola(&opts, target);
        assert!(r.bracket[1] - r.bracket[0] <= opts.omega_tolerance);
        assert_eq!(r.status, TuningStatus::BoundaryMinimum);
        assert!(r.boundary_minimum && !r.converged);
        assert!(r
            .ensure_converged()
            .unwrap_err()
            .to_string()
            .contains("boundary"));
    }
    let interior = parabola(&opts, 0.417);
    assert_eq!(interior.status, TuningStatus::Converged);
    assert!((interior.best.omega - 0.417).abs() <= opts.omega_tolerance);
    interior.ensure_converged().unwrap();
    opts.max_evaluations = opts.scan_points + 2;
    let limited = parabola(&opts, 0.417);
    assert_eq!(limited.status, TuningStatus::EvaluationLimit);
    assert_eq!(limited.trials.len(), opts.max_evaluations);
    assert!(!limited.converged && limited.ensure_converged().is_err());
    assert!(range_tuning::minimize(&opts, |w| {
        let mut bad = limited.best.clone();
        bad.omega = w;
        bad.objective = f64::NAN;
        Ok(bad)
    })
    .is_err());
}
