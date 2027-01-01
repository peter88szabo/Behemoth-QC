//! Analytic electrostatic and grand-canonical fixed-point checks.

use super::algebra::norm;
use super::electrostatics::*;
use super::scf::*;
use super::*;

/// Small anisotropic mesh with all faces explicitly defined.
fn grid() -> PoissonGrid {
    PoissonGrid {
        shape: [9, 10, 11],
        spacing: [0.3, 0.2, 0.4],
        origin: [-1.0, -0.5, 0.0],
    }
}

#[test]
fn empty_capacitor_has_linear_electron_potential_and_exact_boundaries() {
    let g = grid();
    let n = g.len().unwrap();
    let expected: Vec<_> = (0..n)
        .map(|i| -0.1 + 0.2 * g.coordinate(i)[2] / 4.0)
        .collect();
    let p = solve_dirichlet(&g, &vec![0.0; n], &expected, PoissonOptions::default()).unwrap();
    assert!(p.residual_rms < 1e-10);
    let error = p
        .potential
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(error < 1e-9, "linear capacitor error {error}");
}

#[test]
fn poisson_source_sign_and_coulomb_harmonic_decomposition_agree() {
    let g = grid();
    let n = g.len().unwrap();
    let free: Vec<_> = (0..n)
        .map(|i| -g.coordinate(i).iter().map(|x| x * x).sum::<f64>())
        .collect();
    let density = vec![6.0 / (4.0 * std::f64::consts::PI); n];
    let boundary = vec![0.0; n];
    let full = solve_dirichlet(&g, &density, &boundary, PoissonOptions::default()).unwrap();
    assert!(
        full.potential[g.index(4, 5, 5)] > 0.0,
        "positive electron source must repel electrons"
    );
    let harmonic =
        harmonic_boundary_correction(&g, &free, &boundary, PoissonOptions::default()).unwrap();
    let error = full
        .potential
        .iter()
        .zip(&free)
        .zip(&harmonic.potential)
        .map(|((u, f), h)| (u - f - h).abs())
        .fold(0.0, f64::max);
    assert!(error < 1e-8, "decomposition error {error}");
}

#[test]
fn open_hartree_fixed_point_converges_without_fixed_device_charge() {
    let overlap = Matrix::eye(1);
    let lead = WideBandLead::on_aos(&overlap, &[0], 0.1, 0.0).unwrap();
    let leads: [&dyn Lead; 2] = [&lead, &lead];
    let reservoirs = [Reservoir {
        chemical_potential: 0.0,
        temperature_kelvin: 0.05 / super::observables::KB_HARTREE,
    }; 2];
    for mixing in [
        Mixing::Linear { fraction: 0.3 },
        Mixing::Pulay {
            fraction: 0.5,
            history: 5,
        },
    ] {
        let result = solve_open_scf(
            &overlap,
            [
                Matrix::from_elem((1, 1), 0.1.into()),
                Matrix::from_elem((1, 1), 0.1.into()),
            ],
            [&leads, &leads],
            &reservoirs,
            &[-2.0, 0.0, 2.0],
            [&[], &[]],
            ScfOptions {
                mixing,
                pole_order: 24,
                solver: SolveOptions {
                    eta: 0.0,
                    ..SolveOptions::default()
                },
                ..ScfOptions::default()
            },
            |p| {
                // Spin-summed charging energy U(n-1), with a unique symmetric
                // equilibrium solution n=1. The initial density has n=.2.
                let shift = 0.2 * (p[0][(0, 0)].re + p[1][(0, 0)].re - 1.0);
                Ok([
                    Matrix::from_elem((1, 1), shift.into()),
                    Matrix::from_elem((1, 1), shift.into()),
                ])
            },
        )
        .unwrap();
        assert!(result.history.len() > 2);
        assert!((result.densities[0][(0, 0)].re - 0.5).abs() < 2e-8);
        assert!((result.history.last().unwrap().electron_count - 1.0).abs() < 4e-8);
        assert!(norm(&result.hamiltonians[0]) < 2e-8);
    }
}

#[test]
fn pulay_damped_history_converges_stiff_open_charging_response() {
    // A strongly charging spin-degenerate level has the exact symmetric fixed
    // point N=1 at mu=0. Small damping stabilizes its large negative charge
    // response, while consistently paired Pulay histories remove the slow
    // relaxation that results from damping an extrapolate against the newest
    // input alone. No electron-count normalization is used to reach N=1.
    let overlap = Matrix::eye(1);
    let contact = WideBandLead::on_aos(&overlap, &[0], 0.02, 0.0).unwrap();
    let leads: [&dyn Lead; 2] = [&contact, &contact];
    let reservoirs = [Reservoir {
        chemical_potential: 0.0,
        temperature_kelvin: 0.02 / super::observables::KB_HARTREE,
    }; 2];
    let result = solve_open_scf(
        &overlap,
        [
            Matrix::from_elem((1, 1), 0.4.into()),
            Matrix::from_elem((1, 1), 0.4.into()),
        ],
        [&leads, &leads],
        &reservoirs,
        &[-4.0, 0.0, 4.0],
        [&[], &[]],
        ScfOptions {
            max_iterations: 40,
            mixing: Mixing::Pulay {
                fraction: 0.02,
                history: 5,
            },
            pole_order: 64,
            solver: SolveOptions {
                eta: 0.0,
                ..SolveOptions::default()
            },
            ..ScfOptions::default()
        },
        |p| {
            let shift = 2.0 * (p[0][(0, 0)].re + p[1][(0, 0)].re - 1.0);
            Ok([
                Matrix::from_elem((1, 1), shift.into()),
                Matrix::from_elem((1, 1), shift.into()),
            ])
        },
    )
    .unwrap();
    assert!((result.history.last().unwrap().electron_count - 1.0).abs() < 4e-8);
    assert!(norm(&result.hamiltonians[0]) < 2e-8);
}

#[test]
fn regularized_pulay_escapes_slow_linear_fallback() {
    // A weakly charging level has the exact grand-canonical fixed point N=1.
    // Very small damping puts successive residuals close together: rejecting
    // large unconstrained DIIS coefficients forever leaves linear mixing far
    // from this known solution after 40 steps. Regularized bounded history
    // must accelerate it without normalizing the physical electron count.
    let overlap = Matrix::eye(1);
    let contact = WideBandLead::on_aos(&overlap, &[0], 0.02, 0.0).unwrap();
    let leads: [&dyn Lead; 2] = [&contact, &contact];
    let reservoirs = [Reservoir {
        chemical_potential: 0.0,
        temperature_kelvin: 0.02 / super::observables::KB_HARTREE,
    }; 2];
    let result = solve_open_scf(
        &overlap,
        [
            Matrix::from_elem((1, 1), 0.4.into()),
            Matrix::from_elem((1, 1), 0.4.into()),
        ],
        [&leads, &leads],
        &reservoirs,
        &[-4.0, 0.0, 4.0],
        [&[], &[]],
        ScfOptions {
            max_iterations: 40,
            mixing: Mixing::Pulay {
                fraction: 0.005,
                history: 5,
            },
            pole_order: 64,
            solver: SolveOptions {
                eta: 0.0,
                ..SolveOptions::default()
            },
            ..ScfOptions::default()
        },
        |p| {
            let shift = 0.001 * (p[0][(0, 0)].re + p[1][(0, 0)].re - 1.0);
            Ok([
                Matrix::from_elem((1, 1), shift.into()),
                Matrix::from_elem((1, 1), shift.into()),
            ])
        },
    )
    .unwrap();
    assert!((result.history.last().unwrap().electron_count - 1.0).abs() < 4e-8);
    assert!(norm(&result.hamiltonians[0]) < 2e-8);
}

#[test]
fn poisson_and_open_scf_do_not_accept_exhausted_iteration_budgets() {
    let g = grid();
    let n = g.len().unwrap();
    assert!(solve_dirichlet(
        &g,
        &vec![0.1; n],
        &vec![0.0; n],
        PoissonOptions {
            max_iterations: 1,
            ..PoissonOptions::default()
        }
    )
    .is_err());
    let overlap = Matrix::eye(1);
    let lead = WideBandLead::on_aos(&overlap, &[0], 0.1, 0.0).unwrap();
    let leads: [&dyn Lead; 2] = [&lead, &lead];
    let r = [Reservoir {
        chemical_potential: 0.0,
        temperature_kelvin: 300.0,
    }; 2];
    assert!(solve_open_scf(
        &overlap,
        [Matrix::zeros((1, 1)), Matrix::zeros((1, 1))],
        [&leads, &leads],
        &r,
        &[-1.0, 0.0, 1.0],
        [&[], &[]],
        ScfOptions {
            max_iterations: 1,
            pole_order: 12,
            ..ScfOptions::default()
        },
        |_| Ok([Matrix::zeros((1, 1)), Matrix::zeros((1, 1))])
    )
    .is_err());
}
