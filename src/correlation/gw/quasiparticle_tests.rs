//! A self-energy with a known closed-form root.
//!
//! The quasiparticle equation is implicit, so testing it against a real GW
//! self-energy would mean comparing one numerical solve against another. A
//! *linear* self-energy `Sig_c(p,w) = a_p + b_p w` makes the equation solvable
//! by hand,
//!
//! ```text
//! w = eps_p + shift_p + a_p + b_p w   =>   w = (eps_p + shift_p + a_p) / (1 - b_p)
//! ```
//!
//! which gives every test below an oracle that owes nothing to the solver. It
//! also exercises the two solvers differently: Newton must land on the exact
//! root in a single step, while the linearised estimate is exact only when
//! `shift + a` vanishes, so the two disagreeing is itself informative.

use super::quasiparticle::{
    no_static_shift, solve_quasiparticle_equation, QuasiparticleOptions, QuasiparticleSolver,
};
use super::self_energy::FrequencyDependentSelfEnergy;

/// `Sig_c(p,w) = intercept[p] + slope[p] * w`.
struct LinearSelfEnergy {
    energies: Vec<f64>,
    intercept: Vec<f64>,
    slope: Vec<f64>,
}

impl FrequencyDependentSelfEnergy for LinearSelfEnergy {
    fn correlation(&self, orbital: usize, frequency: f64) -> f64 {
        self.intercept[orbital] + self.slope[orbital] * frequency
    }

    fn correlation_derivative(&self, orbital: usize, _frequency: f64) -> f64 {
        self.slope[orbital]
    }

    fn mean_field_energy(&self, orbital: usize) -> f64 {
        self.energies[orbital]
    }

    fn orbitals(&self) -> usize {
        self.energies.len()
    }
}

fn linear_model() -> LinearSelfEnergy {
    LinearSelfEnergy {
        energies: vec![-0.85, -0.40, 0.15, 0.62],
        intercept: vec![-0.12, 0.07, -0.03, 0.21],
        slope: vec![-0.25, -0.10, -0.40, -0.05],
    }
}

/// A self-energy that never moves, to isolate the solver's bookkeeping.
struct NoCorrelation {
    energies: Vec<f64>,
}

impl FrequencyDependentSelfEnergy for NoCorrelation {
    fn correlation(&self, _orbital: usize, _frequency: f64) -> f64 {
        0.0
    }

    fn correlation_derivative(&self, _orbital: usize, _frequency: f64) -> f64 {
        0.0
    }

    fn mean_field_energy(&self, orbital: usize) -> f64 {
        self.energies[orbital]
    }

    fn orbitals(&self) -> usize {
        self.energies.len()
    }
}

#[test]
fn newton_lands_on_the_closed_form_root_of_a_linear_self_energy() {
    let model = linear_model();
    let shift = no_static_shift(model.orbitals());
    let solved = solve_quasiparticle_equation(
        &model,
        &shift,
        &QuasiparticleOptions {
            solver: QuasiparticleSolver::Newton,
            ..QuasiparticleOptions::default()
        },
    )
    .unwrap();

    for orbital in 0..model.orbitals() {
        let expected = (model.energies[orbital] + model.intercept[orbital])
            / (1.0 - model.slope[orbital]);
        assert!(
            (solved.energies[orbital] - expected).abs() < 1.0e-10,
            "orbital {orbital}: Newton gave {} but the closed form is {expected}",
            solved.energies[orbital]
        );
        assert!(
            solved.converged[orbital],
            "orbital {orbital} should converge on a linear self-energy"
        );
    }
}

/// The solved energy must satisfy the equation it claims to solve.
///
/// Independent of any closed form: it re-evaluates the self-energy at the
/// answer and checks the residual, which is what "solved" means.
#[test]
fn the_newton_solution_has_a_vanishing_quasiparticle_residual() {
    let model = linear_model();
    let shift = vec![0.05, -0.02, 0.11, 0.0];
    let options = QuasiparticleOptions {
        solver: QuasiparticleSolver::Newton,
        ..QuasiparticleOptions::default()
    };
    let solved = solve_quasiparticle_equation(&model, &shift, &options).unwrap();

    for orbital in 0..model.orbitals() {
        let w = solved.energies[orbital];
        let residual = w
            - model.mean_field_energy(orbital)
            - shift[orbital]
            - model.correlation(orbital, w);
        assert!(
            residual.abs() < options.tolerance,
            "orbital {orbital}: residual {residual} exceeds the tolerance"
        );
    }
}

/// `e^QP,lin = eps + Z (shift + Sig_c(eps))`, with `Z = 1/(1 - dSig_c/dw)`.
#[test]
fn the_linearised_solver_is_one_renormalised_step_from_the_orbital_energy() {
    let model = linear_model();
    let shift = vec![0.05, -0.02, 0.11, 0.0];
    let solved = solve_quasiparticle_equation(
        &model,
        &shift,
        &QuasiparticleOptions {
            solver: QuasiparticleSolver::Linearised,
            ..QuasiparticleOptions::default()
        },
    )
    .unwrap();

    for orbital in 0..model.orbitals() {
        let eps = model.energies[orbital];
        let weight = 1.0 / (1.0 - model.slope[orbital]);
        let expected = eps + weight * (shift[orbital] + model.correlation(orbital, eps));
        assert!(
            (solved.energies[orbital] - expected).abs() < 1.0e-12,
            "orbital {orbital}: linearised gave {} but the expansion gives {expected}",
            solved.energies[orbital]
        );
        assert!(
            (solved.renormalisation[orbital] - weight).abs() < 1.0e-12,
            "orbital {orbital}: Z is {} but should be {weight}",
            solved.renormalisation[orbital]
        );
        assert_eq!(solved.iterations[orbital], 0);
    }
}

/// For a *linear* self-energy the two solvers coincide exactly.
///
/// The linearisation is exact when `Sig_c` really is linear, so any difference
/// between the two answers would mean one of them is solving a different
/// equation -- a wrong `Z`, a dropped shift, or a sign.
#[test]
fn the_two_solvers_agree_exactly_when_the_self_energy_is_linear() {
    let model = linear_model();
    let shift = vec![0.05, -0.02, 0.11, 0.0];
    let newton = solve_quasiparticle_equation(
        &model,
        &shift,
        &QuasiparticleOptions {
            solver: QuasiparticleSolver::Newton,
            ..QuasiparticleOptions::default()
        },
    )
    .unwrap();
    let linear = solve_quasiparticle_equation(
        &model,
        &shift,
        &QuasiparticleOptions {
            solver: QuasiparticleSolver::Linearised,
            ..QuasiparticleOptions::default()
        },
    )
    .unwrap();

    for orbital in 0..model.orbitals() {
        assert!(
            (newton.energies[orbital] - linear.energies[orbital]).abs() < 1.0e-9,
            "orbital {orbital}: Newton gave {} and the linearisation {}",
            newton.energies[orbital],
            linear.energies[orbital]
        );
    }
}

/// With no correlation the quasiparticle energy is the orbital energy plus the
/// static shift, exactly -- which is what pins the shift's sign.
#[test]
fn the_static_shift_moves_every_quasiparticle_energy_by_exactly_itself() {
    let model = NoCorrelation {
        energies: vec![-0.85, -0.40, 0.15, 0.62],
    };
    let shift = vec![0.3, -0.2, 0.1, -0.05];
    for solver in [QuasiparticleSolver::Newton, QuasiparticleSolver::Linearised] {
        let solved = solve_quasiparticle_equation(
            &model,
            &shift,
            &QuasiparticleOptions {
                solver,
                ..QuasiparticleOptions::default()
            },
        )
        .unwrap();
        for orbital in 0..model.orbitals() {
            let expected = model.energies[orbital] + shift[orbital];
            assert!(
                (solved.energies[orbital] - expected).abs() < 1.0e-12,
                "orbital {orbital} with {solver:?}: got {} expected {expected}",
                solved.energies[orbital]
            );
            assert!((solved.renormalisation[orbital] - 1.0).abs() < 1.0e-12);
        }
    }
}

/// A self-energy whose quasiparticle equation has **no real solution**.
///
/// `Sig_c(w) = a / (w - pole)` turns the equation into the quadratic
/// `(w - eps)(w - pole) = a`, whose discriminant is `(eps - pole)^2 + 4a`.
/// Choosing `a < -(eps - pole)^2 / 4` makes it negative, so Newton cannot
/// converge however many steps it is given -- there is nothing to converge to.
///
/// That is a much sharper test than a merely slow self-energy: it guarantees
/// the fallback path is taken, rather than hoping the iteration count runs out
/// first. The pole is kept away from `eps` so the *linearised* value stays
/// finite and is a meaningful thing to fall back to.
#[test]
fn an_equation_with_no_real_root_falls_back_to_the_linearised_value() {
    struct NoRealRoot;
    const ENERGY: f64 = -0.4;
    const POLE: f64 = 2.0;
    const RESIDUE: f64 = -2.0;

    impl FrequencyDependentSelfEnergy for NoRealRoot {
        fn correlation(&self, _orbital: usize, frequency: f64) -> f64 {
            RESIDUE / (frequency - POLE)
        }
        fn correlation_derivative(&self, _orbital: usize, frequency: f64) -> f64 {
            let gap = frequency - POLE;
            -RESIDUE / (gap * gap)
        }
        fn mean_field_energy(&self, _orbital: usize) -> f64 {
            ENERGY
        }
        fn orbitals(&self) -> usize {
            1
        }
    }

    // The premise of the test, checked rather than asserted in prose.
    let discriminant = (ENERGY - POLE).powi(2) + 4.0 * RESIDUE;
    assert!(
        discriminant < 0.0,
        "this fixture is supposed to have no real root; discriminant is {discriminant}"
    );

    let options = QuasiparticleOptions {
        solver: QuasiparticleSolver::Newton,
        tolerance: 1.0e-10,
        max_iterations: 16,
        ..QuasiparticleOptions::default()
    };
    let solved = solve_quasiparticle_equation(&NoRealRoot, &no_static_shift(1), &options).unwrap();

    assert!(
        !solved.converged[0],
        "an equation with no real root cannot converge"
    );
    assert_eq!(solved.unconverged(), vec![0]);
    assert!(
        (solved.energies[0] - solved.linearised[0]).abs() < 1.0e-12,
        "an unconverged orbital must fall back to the linearised value, got {} against {}",
        solved.energies[0],
        solved.linearised[0]
    );
    assert!(
        solved.energies[0].is_finite(),
        "the fallback must be a usable number, got {}",
        solved.energies[0]
    );
}

#[test]
fn a_static_shift_of_the_wrong_length_is_refused() {
    let model = linear_model();
    let message = solve_quasiparticle_equation(
        &model,
        &[0.0, 0.0],
        &QuasiparticleOptions::default(),
    )
    .err()
    .expect("a shift that does not cover every orbital must be refused")
    .to_string();
    assert!(
        message.contains("static shift"),
        "the refusal should name the shift, got: {message}"
    );
}

/// The linearised value is reported even when Newton was used.
#[test]
fn the_linearised_estimate_is_reported_alongside_the_newton_answer() {
    let model = linear_model();
    let shift = vec![0.05, -0.02, 0.11, 0.0];
    let solved = solve_quasiparticle_equation(
        &model,
        &shift,
        &QuasiparticleOptions {
            solver: QuasiparticleSolver::Newton,
            ..QuasiparticleOptions::default()
        },
    )
    .unwrap();
    for orbital in 0..model.orbitals() {
        let eps = model.energies[orbital];
        let weight = 1.0 / (1.0 - model.slope[orbital]);
        let expected = eps + weight * (shift[orbital] + model.correlation(orbital, eps));
        assert!(
            (solved.linearised[orbital] - expected).abs() < 1.0e-12,
            "orbital {orbital}: the reported linearised value is {} but should be {expected}",
            solved.linearised[orbital]
        );
    }
}
