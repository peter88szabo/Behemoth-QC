//! Causality, KMS detailed balance, spin factors and Coulomb conventions.

use super::super::algebra::{adjoint, norm, Complex, Matrix};
use super::super::{Device, Lead, Reservoir, WideBandLead};
use super::*;

/// Compare accelerated scalar kernels with literal finite-window integrals.
/// Unequal spin populations detect accidental spin averaging; a non-power-of-
/// two mesh exercises FFT padding and the signed transfer-frequency indexing.
#[test]
fn fft_gw_convolutions_match_direct_spin_resolved_sums() {
    let mesh = EnergyMesh {
        first: -1.28,
        step: 0.02,
        points: 129,
    };
    let greens = [level(mesh, 0.13, 0.2), level(mesh, -0.07, 0.17)];
    let interaction = Interaction::new(vec![Matrix::from_elem((1, 1), 0.2.into())]).unwrap();
    let pi = polarization(mesh, &interaction, &greens).unwrap();
    let factor = Complex::new(0.0, -mesh.step * 0.04 / (2.0 * std::f64::consts::PI));
    let mut expected = Keldysh::zeros(2 * mesh.points - 1, 1);
    for g in &greens {
        for i in 0..mesh.points {
            for j in 0..mesh.points {
                let k = i + mesh.points - 1 - j;
                expected.lesser[k][(0, 0)] += factor * g.lesser[i][(0, 0)] * g.greater[j][(0, 0)];
                expected.greater[k][(0, 0)] += factor * g.greater[i][(0, 0)] * g.lesser[j][(0, 0)];
            }
        }
    }
    for (a, b) in pi
        .lesser
        .iter()
        .chain(&pi.greater)
        .zip(expected.lesser.iter().chain(&expected.greater))
    {
        assert!(norm(&(a - b)) < 2e-12);
    }
    let (_, w) = screened_interaction(mesh.transfers(), &pi).unwrap();
    let sigma = correlation_self_energy(mesh, &interaction, &greens[0], &w).unwrap();
    for i in 0..mesh.points {
        for (g, w, actual) in [
            (&greens[0].lesser, &w.lesser, &sigma.lesser),
            (&greens[0].greater, &w.greater, &sigma.greater),
        ] {
            let mut reference = Complex::new(0.0, 0.0);
            for j in 0..mesh.points {
                reference -= factor * g[j][(0, 0)] * w[i + mesh.points - 1 - j][(0, 0)];
            }
            assert!((actual[i][(0, 0)] - reference).norm() < 2e-12);
        }
    }
}

/// Endpoint impulses must remain at their physical signed transfer energy;
/// circular FFT wraparound would generate a spurious opposite-edge response.
#[test]
fn fft_bubble_has_no_energy_wraparound() {
    let mesh = EnergyMesh {
        first: -1.0,
        step: 0.02,
        points: 130,
    };
    let mut g = Keldysh::zeros(mesh.points, 1);
    g.lesser[0][(0, 0)] = Complex::new(0.0, 1.0);
    g.greater[mesh.points - 1][(0, 0)] = Complex::new(0.0, -1.0);
    let interaction = Interaction::new(vec![Matrix::from_elem((1, 1), 1.0.into())]).unwrap();
    let pi = polarization(mesh, &interaction, &[g, Keldysh::zeros(mesh.points, 1)]).unwrap();
    let weight = Complex::new(0.0, -mesh.step / (2.0 * std::f64::consts::PI));
    for i in 0..2 * mesh.points - 1 {
        let l = if i == 0 {
            weight
        } else {
            Complex::new(0.0, 0.0)
        };
        let r = if i == 2 * mesh.points - 2 {
            weight
        } else {
            Complex::new(0.0, 0.0)
        };
        assert!((pi.lesser[i][(0, 0)] - l).norm() < 1e-14);
        assert!((pi.greater[i][(0, 0)] - r).norm() < 1e-14);
    }
}

/// Complex off-diagonal matrix elements test the Hilbert transform's phase,
/// normalization and analytic self-cell handling, as well as retarded causality.
#[test]
fn fft_matrix_hilbert_matches_cell_integrals_and_causality() {
    let mesh = EnergyMesh {
        first: -1.0,
        step: 0.015,
        points: 137,
    };
    let scalar = level(mesh, 0.1, 0.15);
    let shape = Matrix::from_shape_vec(
        (2, 2),
        vec![
            1.0.into(),
            Complex::new(0.2, 0.3),
            Complex::new(0.2, -0.3),
            0.7.into(),
        ],
    )
    .unwrap();
    let g = Keldysh {
        lesser: scalar
            .lesser
            .iter()
            .map(|a| shape.mapv(|v| v * a[(0, 0)]))
            .collect(),
        greater: scalar
            .greater
            .iter()
            .map(|a| shape.mapv(|v| v * a[(0, 0)]))
            .collect(),
    };
    let actual = causal_retarded(mesh, &g).unwrap();
    for i in 0..mesh.points {
        let mut reference = (&g.greater[i] - &g.lesser[i]).mapv(|v| v * 0.5);
        for j in 0..mesh.points {
            let d = i as f64 - j as f64;
            let weight = ((d + 0.5) / (d - 0.5)).abs().ln() / (2.0 * std::f64::consts::PI);
            reference += &(&g.greater[j] - &g.lesser[j]).mapv(|v| Complex::new(0.0, weight) * v);
        }
        assert!(norm(&(&actual[i] - reference)) < 2e-12);
        assert!(norm(&(&actual[i] - adjoint(&actual[i]) - &g.greater[i] + &g.lesser[i])) < 2e-12);
    }
}

/// A thermally occupied Lorentzian with exact pointwise fermionic FDT.
fn level(mesh: EnergyMesh, mu: f64, kt: f64) -> Keldysh {
    let mut g = Keldysh::zeros(mesh.points, 1);
    for i in 0..mesh.points {
        let e = mesh.energy(i);
        let a = 0.3 / ((e - 0.1).powi(2) + 0.15_f64.powi(2));
        let f = 1.0 / (1.0 + ((e - mu) / kt).exp());
        g.lesser[i][(0, 0)] = Complex::new(0.0, a * f);
        g.greater[i][(0, 0)] = Complex::new(0.0, -a * (1.0 - f));
    }
    g
}

#[test]
fn gw_bubble_screening_and_sigma_obey_equilibrium_detailed_balance() {
    let mesh = EnergyMesh {
        first: -1.0,
        step: 0.1,
        points: 21,
    };
    let kt = 0.2;
    let mu = 0.1;
    let g = level(mesh, mu, kt);
    let interaction = Interaction::new(vec![Matrix::from_elem((1, 1), 0.2.into())]).unwrap();
    let pi = polarization(mesh, &interaction, &[g.clone(), g.clone()]).unwrap();
    let pr = causal_retarded(mesh.transfers(), &pi).unwrap();
    assert!(
        pr[mesh.points - 1][(0, 0)].re < 0.0,
        "static density response must be negative"
    );
    let (wr, w) = screened_interaction(mesh.transfers(), &pi).unwrap();
    for i in 0..w.lesser.len() {
        let boltzmann = (mesh.transfers().energy(i) / kt).exp();
        assert!(norm(&(&pi.greater[i] - pi.lesser[i].mapv(|v| v * boltzmann))) < 1e-10);
        assert!(norm(&(&w.greater[i] - w.lesser[i].mapv(|v| v * boltzmann))) < 1e-10);
        assert!(norm(&(&wr[i] - adjoint(&wr[i]) - &w.greater[i] + &w.lesser[i])) < 1e-12);
    }
    let sigma = correlation_self_energy(mesh, &interaction, &g, &w).unwrap();
    let sr = causal_retarded(mesh, &sigma).unwrap();
    for i in 0..mesh.points {
        let boltzmann = ((mesh.energy(i) - mu) / kt).exp();
        assert!(norm(&(&sigma.greater[i] + sigma.lesser[i].mapv(|v| v * boltzmann))) < 1e-10);
        assert!(
            sr[i][(0, 0)].im <= 1e-14,
            "retarded electron self-energy must be passive"
        );
        assert!(norm(&(&sr[i] - adjoint(&sr[i]) - &sigma.greater[i] + &sigma.lesser[i])) < 1e-12);
    }
}

#[test]
fn bubble_counts_two_spins_once_and_second_order_scales_as_u_squared() {
    let mesh = EnergyMesh {
        first: -0.8,
        step: 0.1,
        points: 17,
    };
    let g = level(mesh, 0.0, 0.2);
    let zeros = Keldysh::zeros(mesh.points, 1);
    let a = Interaction::new(vec![Matrix::from_elem((1, 1), 0.4.into())]).unwrap();
    let b = Interaction::new(vec![Matrix::from_elem((1, 1), 0.2.into())]).unwrap();
    let p = polarization(mesh, &a, &[g.clone(), g.clone()]).unwrap();
    let single = polarization(mesh, &a, &[g.clone(), zeros]).unwrap();
    let small = polarization(mesh, &b, &[g.clone(), g.clone()]).unwrap();
    let s = correlation_self_energy(mesh, &a, &g, &p).unwrap();
    let t = correlation_self_energy(mesh, &b, &g, &small).unwrap();
    for i in 0..p.lesser.len() {
        assert!(norm(&(&p.lesser[i] - single.lesser[i].mapv(|v| v * 2.0))) < 1e-12);
    }
    for i in 0..mesh.points {
        assert!(norm(&(&s.lesser[i] - t.lesser[i].mapv(|v| v * 16.0))) < 1e-12);
    }
}

#[test]
fn whitened_coulomb_metric_and_hubbard_exchange_remove_self_interaction() {
    let raw = vec![
        Matrix::from_elem((1, 1), 2.0.into()),
        Matrix::from_elem((1, 1), 3.0.into()),
    ];
    let metric = Matrix::from_diag(&ndarray::arr1(&[4.0.into(), 9.0.into()]));
    let interaction = Interaction::from_metric(&raw, &metric, 1e-12).unwrap();
    let p = Matrix::from_elem((1, 1), 0.3.into());
    let other = Matrix::from_elem((1, 1), 0.6.into());
    let h = hartree_change(&interaction, &(&p + &other)).unwrap();
    let x = exchange(&interaction, &p).unwrap();
    // Whitened vertices both equal one, so U=2. The alpha orbital feels
    // U*n_beta=1.2; its own U*n_alpha is exactly removed by Fock exchange.
    assert!((h[(0, 0)] + x[(0, 0)] - Complex::new(1.2, 0.0)).norm() < 1e-12);
}

#[test]
fn multi_orbital_gw_is_covariant_under_real_active_orbital_rotation() {
    let mesh = EnergyMesh {
        first: -0.3,
        step: 0.1,
        points: 7,
    };
    let level = level(mesh, 0.0, 0.2);
    let r = Matrix::from_shape_vec(
        (2, 2),
        vec![0.8.into(), (-0.6).into(), 0.6.into(), 0.8.into()],
    )
    .unwrap();
    let rt = adjoint(&r);
    let rotate = |a: &Matrix| r.dot(a).dot(&rt);
    let vertices = vec![
        Matrix::from_shape_vec(
            (2, 2),
            vec![0.2.into(), 0.07.into(), 0.07.into(), 0.1.into()],
        )
        .unwrap(),
        Matrix::from_shape_vec(
            (2, 2),
            vec![0.1.into(), (-0.03).into(), (-0.03).into(), 0.3.into()],
        )
        .unwrap(),
    ];
    let interaction = Interaction::new(vertices.clone()).unwrap();
    let rotated = Interaction::new(vertices.iter().map(rotate).collect()).unwrap();
    let expand = |a: &Matrix| {
        Matrix::from_shape_vec(
            (2, 2),
            vec![
                a[(0, 0)],
                a[(0, 0)] * Complex::new(0.0, 0.2),
                a[(0, 0)] * Complex::new(0.0, -0.2),
                a[(0, 0)] * 0.7,
            ],
        )
        .unwrap()
    };
    let g = Keldysh {
        lesser: level.lesser.iter().map(expand).collect(),
        greater: level.greater.iter().map(expand).collect(),
    };
    let rotated_g = Keldysh {
        lesser: g.lesser.iter().map(rotate).collect(),
        greater: g.greater.iter().map(rotate).collect(),
    };
    let pi = polarization(mesh, &interaction, &[g.clone(), g.clone()]).unwrap();
    let pi_rotated = polarization(mesh, &rotated, &[rotated_g.clone(), rotated_g.clone()]).unwrap();
    for i in 0..pi.lesser.len() {
        assert!(norm(&(&pi.lesser[i] - &pi_rotated.lesser[i])) < 1e-12);
    }
    let (_, w) = screened_interaction(mesh.transfers(), &pi).unwrap();
    let s = correlation_self_energy(mesh, &interaction, &g, &w).unwrap();
    let sr = correlation_self_energy(mesh, &rotated, &rotated_g, &w).unwrap();
    for i in 0..mesh.points {
        assert!(norm(&(&sr.lesser[i] - rotate(&s.lesser[i]))) < 1e-12);
    }
}

/// Single-site Anderson model in hartree. H0=-U/2 is the bare site; the
/// callback adds U*(n_up+n_down), and explicit exchange removes U*n_same.
fn anderson(interaction_strength: f64) -> GwProblem {
    let d = Device::new(
        Matrix::from_elem((1, 1), (-interaction_strength / 2.0).into()),
        Matrix::eye(1),
        1e-12,
    )
    .unwrap();
    GwProblem {
        devices: [d.clone(), d],
        active: Matrix::eye(1),
        interaction: Interaction::new(vec![Matrix::from_elem(
            (1, 1),
            interaction_strength.sqrt().into(),
        )])
        .unwrap(),
        reference_xc: [Matrix::zeros((1, 1)), Matrix::zeros((1, 1))],
        initial_density: [
            Matrix::from_elem((1, 1), 0.5.into()),
            Matrix::from_elem((1, 1), 0.5.into()),
        ],
    }
}

#[test]
fn self_consistent_gw_zero_interaction_reduces_to_landauer() {
    let problem = anderson(0.0);
    let lead = WideBandLead::on_aos(&Matrix::eye(1), &[0], 0.1, 0.0).unwrap();
    let leads: [&dyn Lead; 2] = [&lead, &lead];
    let reservoirs = [0.05, -0.05].map(|mu| Reservoir {
        chemical_potential: mu,
        temperature_kelvin: 0.03 / super::super::observables::KB_HARTREE,
    });
    let mesh = EnergyMesh {
        first: -2.0,
        step: 0.025,
        points: 161,
    };
    let result = solve_self_consistent(
        &problem,
        [&leads, &leads],
        &reservoirs,
        mesh,
        GwOptions {
            eta: 0.0,
            spectral_sum_tolerance: 0.04,
            ..Default::default()
        },
        |_| Ok(Matrix::zeros((1, 1))),
    )
    .unwrap();
    let expected = (0..mesh.points)
        .map(|i| {
            let e = mesh.energy(i);
            let t = 0.01 / (e * e + 0.01);
            2.0 * t
                * (reservoirs[0].occupation(e).unwrap() - reservoirs[1].occupation(e).unwrap())
                * mesh.step
                * super::super::observables::HARTREE_TO_EV
                * super::super::observables::CONDUCTANCE_MICROSIEMENS
        })
        .sum::<f64>();
    let last = result.history.last().unwrap();
    assert!((last.lead_currents_microampere[0] - expected).abs() < 1e-10);
    assert!(last.lead_currents_microampere.iter().sum::<f64>().abs() < 1e-10);
    assert!(result.correlation_self_energy[0]
        .lesser
        .iter()
        .all(|s| norm(s) == 0.0));
}

#[test]
fn biased_anderson_gw_converges_with_independent_conserved_currents() {
    let strength = 0.04;
    let problem = anderson(strength);
    let lead = WideBandLead::on_aos(&Matrix::eye(1), &[0], 0.1, 0.0).unwrap();
    let leads: [&dyn Lead; 2] = [&lead, &lead];
    let reservoirs = [0.05, -0.05].map(|mu| Reservoir {
        chemical_potential: mu,
        temperature_kelvin: 0.03 / super::super::observables::KB_HARTREE,
    });
    let mesh = EnergyMesh {
        first: -2.0,
        step: 0.05,
        points: 81,
    };
    let result = solve_self_consistent(
        &problem,
        [&leads, &leads],
        &reservoirs,
        mesh,
        GwOptions {
            mixing: 0.5,
            eta: 0.0,
            spectral_sum_tolerance: 0.04,
            print_iterations: true,
            ..Default::default()
        },
        |p| {
            Ok(Matrix::from_elem(
                (1, 1),
                (strength * (p[0][(0, 0)].re + p[1][(0, 0)].re)).into(),
            ))
        },
    )
    .unwrap();
    let last = result.history.last().unwrap();
    assert!(result.history.len() > 3);
    assert!(last.lead_currents_microampere[0] > 0.0);
    assert!(last.lead_currents_microampere.iter().sum::<f64>().abs() < 1e-6);
    assert!(
        result.correlation_self_energy[0]
            .lesser
            .iter()
            .map(norm)
            .fold(0.0, f64::max)
            > 1e-5
    );
    assert!(last.keldysh_identity_error < 1e-12);
}
