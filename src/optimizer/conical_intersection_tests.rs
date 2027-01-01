//! The penalty-function conical-intersection search, on model surfaces.
//!
//! Every surface here has an intersection seam that can be written down, so
//! the tests compare against an exact answer rather than a stored one. That
//! matters more than usual for this algorithm: the penalty minimum only
//! approaches the true intersection as `sigma` grows, so "close to the seam"
//! is a statement about the method rather than about the implementation, and
//! only a known seam separates the two.

use super::conical_intersection::{
    converge_to_intersection, optimize_conical_intersection, IntersectionPair,
    PenaltyFunctionObjective, PenaltyOptions,
};
use super::minimum_cartesian::CartesianMinimumOptions;
use super::traits::Objective;
use anyhow::Result;

/// A quadratic surface `E = offset + (1/2) sum_i k_i (x_i - c_i)^2`.
///
/// Two of these with different minima give a pair of paraboloids whose
/// crossing seam is known analytically.
struct Paraboloid {
    offset: f64,
    force_constants: Vec<f64>,
    centre: Vec<f64>,
    calls: usize,
}

impl Paraboloid {
    fn new(offset: f64, force_constants: Vec<f64>, centre: Vec<f64>) -> Self {
        Self {
            offset,
            force_constants,
            centre,
            calls: 0,
        }
    }
}

impl Objective for Paraboloid {
    fn energy(&mut self, x: &[f64]) -> Result<f64> {
        self.calls += 1;
        Ok(self.offset
            + 0.5
                * (0..x.len())
                    .map(|i| self.force_constants[i] * (x[i] - self.centre[i]).powi(2))
                    .sum::<f64>())
    }

    fn gradient(&mut self, x: &[f64], gradient: &mut [f64]) -> Result<()> {
        for i in 0..x.len() {
            gradient[i] = self.force_constants[i] * (x[i] - self.centre[i]);
        }
        Ok(())
    }
}

fn six_dimensional(constant: f64) -> Vec<f64> {
    vec![constant; 6]
}

/// The penalty and its derivative match the closed form.
///
/// This is the one piece of pure arithmetic in the algorithm, and a slip in it
/// would move every intersection by an amount no model surface could reveal as
/// wrong, so it is checked directly rather than through a search.
#[test]
fn the_penalty_matches_its_closed_form() {
    const ALPHA: f64 = 0.02;
    const SIGMA: f64 = 3.5;
    let options = PenaltyOptions {
        alpha: ALPHA,
        sigma: SIGMA,
        ..PenaltyOptions::default()
    };
    // Two *flat* surfaces separated by a constant offset: the gap is exactly
    // that offset everywhere, and the mean is half of it, so the objective's
    // energy is a closed form that can be written down independently.
    for gap in [0.0, 1.0e-4, 0.01, 0.1, 1.0] {
        let mut lower = Paraboloid::new(0.0, six_dimensional(0.0), vec![0.0; 6]);
        let mut upper = Paraboloid::new(gap, six_dimensional(0.0), vec![0.0; 6]);
        let mut objective = PenaltyFunctionObjective::new(&mut lower, &mut upper, options).unwrap();

        let energy = objective.energy(&vec![0.0; 6]).unwrap();
        let expected = 0.5 * gap + SIGMA * gap * gap / (gap + ALPHA);
        assert!(
            (energy - expected).abs() < 1e-14,
            "gap {gap}: objective gave {energy}, closed form {expected}"
        );
        assert!(
            (objective.last_gap() - gap).abs() < 1e-14,
            "gap {gap}: reported {}",
            objective.last_gap()
        );
    }
}

/// The penalty gradient agrees with a finite difference of the penalty energy.
///
/// The gradient carries a chain-rule factor through `|E_J - E_I|` that is easy
/// to get wrong, and wrong by a factor that a converged search would partly
/// hide. Differentiating numerically catches it immediately.
#[test]
fn the_penalty_gradient_matches_a_finite_difference() {
    let options = PenaltyOptions::default();
    let mut lower = Paraboloid::new(0.0, six_dimensional(1.0), vec![0.0; 6]);
    let mut upper = Paraboloid::new(0.05, six_dimensional(0.7), vec![0.4; 6]);
    let mut objective = PenaltyFunctionObjective::new(&mut lower, &mut upper, options).unwrap();

    let x: Vec<f64> = vec![0.13, -0.22, 0.31, 0.05, -0.17, 0.24];
    let mut analytic = vec![0.0; 6];
    objective.energy_gradient(&x, &mut analytic).unwrap();

    const STEP: f64 = 1.0e-6;
    for index in 0..6 {
        let mut plus = x.clone();
        let mut minus = x.clone();
        plus[index] += STEP;
        minus[index] -= STEP;
        let numeric =
            (objective.energy(&plus).unwrap() - objective.energy(&minus).unwrap()) / (2.0 * STEP);
        assert!(
            (analytic[index] - numeric).abs() < 1.0e-6,
            "component {index}: analytic {} vs numeric {numeric}",
            analytic[index]
        );
    }
}

/// Two paraboloids offset along one coordinate intersect on a known plane, and
/// the search must land on it.
///
/// With equal force constants `k` and centres at `0` and `c` along coordinate
/// zero, and a vertical offset `dE`, the surfaces cross where
///
/// ```text
/// (1/2) k x^2 + dE = (1/2) k (x - c)^2   =>   x = c/2 + dE/(k c)
/// ```
///
/// and every other coordinate is driven to zero by the mean term. The seam is
/// a hyperplane, so the lowest point on it is exactly that geometry.
#[test]
fn the_search_finds_a_known_intersection_plane() {
    const K: f64 = 1.0;
    const C: f64 = 1.0;
    const OFFSET: f64 = 0.05;
    let expected_x0 = C / 2.0 + OFFSET / (K * C);

    let mut lower = Paraboloid::new(0.0, six_dimensional(K), vec![0.0; 6]);
    let mut upper = Paraboloid::new(OFFSET, six_dimensional(K), vec![C, 0.0, 0.0, 0.0, 0.0, 0.0]);

    let result = optimize_conical_intersection(
        vec![0.9, 0.3, -0.2, 0.1, 0.0, 0.05],
        &mut lower,
        &mut upper,
        IntersectionPair::ExcitedExcited,
        PenaltyOptions {
            gap_tolerance: 1.0e-6,
            maximum_macro_iterations: 20,
            ..PenaltyOptions::default()
        },
        CartesianMinimumOptions {
            verbosity: 0,
            max_cycles: 200,
            ..CartesianMinimumOptions::default()
        },
    )
    .unwrap();

    println!(
        "gap {:.3e} Eh after {} macro-iterations, x0 = {:.6} (exact {expected_x0:.6})",
        result.gap,
        result.macro_iterations.len(),
        result.coordinates[0]
    );
    assert!(
        result.converged,
        "the search should reach the seam; final gap {:.3e}",
        result.gap
    );
    assert!(
        (result.coordinates[0] - expected_x0).abs() < 1.0e-3,
        "the intersection sits at x0 = {}, expected {expected_x0}",
        result.coordinates[0]
    );
    // The seam is flat in the other five coordinates and the mean energy pulls
    // them to the common centre at zero.
    for index in 1..6 {
        assert!(
            result.coordinates[index].abs() < 1.0e-2,
            "coordinate {index} should relax to zero, got {}",
            result.coordinates[index]
        );
    }
}

/// Escalating `sigma` must actually tighten the gap.
///
/// This is the property that makes the macro-iteration loop worth having
/// rather than a single minimisation: at fixed `sigma` the penalty minimum
/// sits at a finite gap, and only raising `sigma` closes it.
#[test]
fn raising_sigma_tightens_the_gap() {
    let mut lower = Paraboloid::new(0.0, six_dimensional(1.0), vec![0.0; 6]);
    let mut upper = Paraboloid::new(
        0.08,
        six_dimensional(1.0),
        vec![1.2, 0.0, 0.0, 0.0, 0.0, 0.0],
    );

    let result = optimize_conical_intersection(
        vec![0.5; 6],
        &mut lower,
        &mut upper,
        IntersectionPair::ExcitedExcited,
        PenaltyOptions {
            sigma: 1.0,
            sigma_growth: 3.0,
            gap_tolerance: 1.0e-8,
            maximum_macro_iterations: 8,
            ..PenaltyOptions::default()
        },
        CartesianMinimumOptions {
            verbosity: 0,
            max_cycles: 150,
            ..CartesianMinimumOptions::default()
        },
    )
    .unwrap();

    let gaps: Vec<f64> = result.macro_iterations.iter().map(|m| m.gap).collect();
    println!("gaps by macro-iteration: {gaps:?}");
    assert!(gaps.len() >= 3, "expected several macro-iterations");
    // Not monotone step by step in general, but the end must beat the start by
    // a wide margin.
    assert!(
        gaps.last().unwrap() < &(gaps[0] * 0.1),
        "raising sigma should shrink the gap by at least tenfold: {gaps:?}"
    );
    for window in result.macro_iterations.windows(2) {
        assert!(
            window[1].sigma > window[0].sigma,
            "sigma must increase between macro-iterations"
        );
    }
}

/// A state swap along the way must not send the search away from the seam.
///
/// The penalty is built on `|E_J - E_I|`, so whichever objective happens to be
/// lower at a given geometry is irrelevant. Starting on the side where the
/// nominally "upper" surface is actually below the "lower" one exercises that:
/// a penalty built on the signed gap would push uphill here.
#[test]
fn the_search_survives_a_state_swap() {
    const K: f64 = 1.0;
    const C: f64 = 1.0;
    let mut lower = Paraboloid::new(0.0, six_dimensional(K), vec![0.0; 6]);
    let mut upper = Paraboloid::new(0.0, six_dimensional(K), vec![C, 0.0, 0.0, 0.0, 0.0, 0.0]);

    // Beyond x0 = C/2 the second surface is the lower of the two.
    let result = optimize_conical_intersection(
        vec![1.4, 0.2, 0.0, 0.0, 0.0, 0.0],
        &mut lower,
        &mut upper,
        IntersectionPair::ExcitedExcited,
        PenaltyOptions {
            gap_tolerance: 1.0e-6,
            maximum_macro_iterations: 20,
            ..PenaltyOptions::default()
        },
        CartesianMinimumOptions {
            verbosity: 0,
            max_cycles: 200,
            ..CartesianMinimumOptions::default()
        },
    )
    .unwrap();

    println!(
        "from the swapped side: gap {:.3e}, x0 = {:.6} (exact {:.6})",
        result.gap,
        result.coordinates[0],
        C / 2.0
    );
    assert!(result.converged, "gap {:.3e}", result.gap);
    assert!(
        (result.coordinates[0] - C / 2.0).abs() < 1.0e-3,
        "the seam sits at x0 = {}, expected {}",
        result.coordinates[0],
        C / 2.0
    );
}

/// Surfaces that never meet cannot converge, and must say so rather than
/// reporting a spurious intersection.
#[test]
fn surfaces_that_never_cross_do_not_converge() {
    // Concentric paraboloids separated by a constant: the gap is 0.1 Eh
    // everywhere, so there is no seam at all.
    let mut lower = Paraboloid::new(0.0, six_dimensional(1.0), vec![0.0; 6]);
    let mut upper = Paraboloid::new(0.1, six_dimensional(1.0), vec![0.0; 6]);

    let result = optimize_conical_intersection(
        vec![0.3; 6],
        &mut lower,
        &mut upper,
        IntersectionPair::ExcitedExcited,
        PenaltyOptions {
            maximum_macro_iterations: 5,
            ..PenaltyOptions::default()
        },
        CartesianMinimumOptions {
            verbosity: 0,
            max_cycles: 80,
            ..CartesianMinimumOptions::default()
        },
    )
    .unwrap();

    assert!(
        !result.converged,
        "surfaces separated everywhere by 0.1 Eh have no intersection to find"
    );
    assert!(
        (result.gap - 0.1).abs() < 1.0e-6,
        "the gap should stay at the constant separation, got {}",
        result.gap
    );
}

/// The ground-state caveat is carried into the result rather than left to the
/// reader.
#[test]
fn a_ground_state_intersection_is_flagged() {
    let mut lower = Paraboloid::new(0.0, six_dimensional(1.0), vec![0.0; 6]);
    let mut upper = Paraboloid::new(
        0.0,
        six_dimensional(1.0),
        vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    );
    let result = optimize_conical_intersection(
        vec![0.4; 6],
        &mut lower,
        &mut upper,
        IntersectionPair::GroundExcited,
        PenaltyOptions {
            maximum_macro_iterations: 3,
            ..PenaltyOptions::default()
        },
        CartesianMinimumOptions {
            verbosity: 0,
            max_cycles: 60,
            ..CartesianMinimumOptions::default()
        },
    )
    .unwrap();
    assert!(
        result.ground_state_warning,
        "an intersection with the ground state must be flagged"
    );

    let mut lower = Paraboloid::new(0.0, six_dimensional(1.0), vec![0.0; 6]);
    let mut upper = Paraboloid::new(
        0.0,
        six_dimensional(1.0),
        vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    );
    let excited = optimize_conical_intersection(
        vec![0.4; 6],
        &mut lower,
        &mut upper,
        IntersectionPair::ExcitedExcited,
        PenaltyOptions {
            maximum_macro_iterations: 3,
            ..PenaltyOptions::default()
        },
        CartesianMinimumOptions {
            verbosity: 0,
            max_cycles: 60,
            ..CartesianMinimumOptions::default()
        },
    )
    .unwrap();
    assert!(!excited.ground_state_warning);
}

/// Equal energies along the seam x = 1/2 leave an unconstrained y
/// direction. At y = 2 the mean gradient is 2 Eh/bohr on that axis.
/// A stopped inner solve cannot turn that geometry into a seam minimum.
#[test]
fn an_exact_gap_alone_cannot_certify_an_unrelaxed_seam() -> Result<()> {
    for retry in [false, true] {
        let mut a = Paraboloid::new(0.0, vec![1.0; 3], vec![0.0; 3]);
        let mut b = Paraboloid::new(0.0, vec![1.0; 3], vec![1.0, 0.0, 0.0]);
        let mut calls = 0;
        let result = converge_to_intersection(
            vec![0.5, 2.0, 0.0],
            &mut a,
            &mut b,
            IntersectionPair::ExcitedExcited,
            PenaltyOptions {
                maximum_macro_iterations: 2,
                ..PenaltyOptions::default()
            },
            |_, mut x| {
                calls += 1;
                let done = retry && calls == 2;
                if done {
                    x[1] = 0.0;
                }
                Ok((x, done))
            },
        )?;
        assert_eq!(result.gap, 0.0);
        assert_eq!(result.converged, retry);
        assert_eq!(result.macro_iterations.len(), 2);
        assert_eq!(
            result.macro_iterations[0].sigma,
            result.macro_iterations[1].sigma
        );
        assert_eq!(result.coordinates[1], if retry { 0.0 } else { 2.0 });
    }
    Ok(())
}

/// Nonsense options are refused before any gradient is spent on them.
#[test]
fn invalid_options_are_refused() {
    let mut lower = Paraboloid::new(0.0, six_dimensional(1.0), vec![0.0; 6]);
    let mut upper = Paraboloid::new(0.0, six_dimensional(1.0), vec![1.0; 6]);
    let bad = [
        PenaltyOptions {
            alpha: 0.0,
            ..PenaltyOptions::default()
        },
        PenaltyOptions {
            sigma: -1.0,
            ..PenaltyOptions::default()
        },
        PenaltyOptions {
            sigma_growth: 1.0,
            ..PenaltyOptions::default()
        },
        PenaltyOptions {
            gap_tolerance: f64::INFINITY,
            ..PenaltyOptions::default()
        },
        PenaltyOptions {
            gap_tolerance: 0.0,
            ..PenaltyOptions::default()
        },
        PenaltyOptions {
            maximum_macro_iterations: 0,
            ..PenaltyOptions::default()
        },
    ];
    for options in bad {
        assert!(
            converge_to_intersection(
                vec![0.0; 6],
                &mut lower,
                &mut upper,
                IntersectionPair::ExcitedExcited,
                options,
                |_, x| Ok((x, true)),
            )
            .is_err(),
            "invalid options must be refused: {options:?}"
        );
    }
    // A coordinate vector that is not 3N.
    assert!(converge_to_intersection(
        vec![0.0; 5],
        &mut lower,
        &mut upper,
        IntersectionPair::ExcitedExcited,
        PenaltyOptions::default(),
        |_, x| Ok((x, true)),
    )
    .is_err());
}
