//! SPC/Fw kernel checks: zero at the model's own equilibrium, analytic
//! gradients against central differences, exact pair accounting on a dimer,
//! and the symmetries an isolated cluster must have.

use std::f64::consts::PI;

use super::*;

const ANGSTROM_TO_BOHR: f64 = 1.0 / 0.529_177_210_903;

/// One water with O at `origin`, bond length `r` bohr, angle `theta` rad, in
/// the xy plane, then rotated about z by `phi`.
fn water(origin: [f64; 3], r: f64, theta: f64, phi: f64) -> Vec<f64> {
    let (c, s) = (phi.cos(), phi.sin());
    let rot = |p: [f64; 3]| [c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]];
    let h1 = rot([r, 0.0, 0.0]);
    let h2 = rot([r * theta.cos(), r * theta.sin(), 0.0]);
    let mut out = Vec::new();
    for p in [[0.0, 0.0, 0.0], h1, h2] {
        for k in 0..3 {
            out.push(origin[k] + p[k]);
        }
    }
    out
}

fn elements(count: usize) -> Vec<String> {
    (0..count).flat_map(|_| ["O", "H", "H"]).map(String::from).collect()
}

fn numerical_gradient(x: &[f64], topology: &WaterTopology, p: &SpcFwParameters) -> Vec<f64> {
    let h = 1.0e-5;
    let mut fd = vec![0.0; x.len()];
    for k in 0..x.len() {
        let mut plus = x.to_vec();
        plus[k] += h;
        let mut minus = x.to_vec();
        minus[k] -= h;
        let ep = spcfw_energy_and_gradient(&plus, topology, p, &mut vec![0.0; x.len()]).unwrap().total();
        let em = spcfw_energy_and_gradient(&minus, topology, p, &mut vec![0.0; x.len()]).unwrap().total();
        fd[k] = (ep - em) / (2.0 * h);
    }
    fd
}

#[test]
fn published_parameters_convert_to_atomic_units_consistently() {
    let p = SpcFwParameters::published();
    assert!((p.r0 - 1.012 * ANGSTROM_TO_BOHR).abs() < 1e-12);
    assert!((p.theta0 - 113.24_f64.to_radians()).abs() < 1e-12);
    assert!((p.q_o + 2.0 * p.q_h).abs() < 1e-15, "water must be neutral");
    // 1059.162 kcal/mol/A^2 -> Hartree/bohr^2
    let expected_kb = 1059.162 / 627.509_474_063_1 * 0.529_177_210_903_f64.powi(2);
    assert!((p.k_bond - expected_kb).abs() < 1e-12);
}

#[test]
fn isolated_water_at_equilibrium_has_zero_energy_and_gradient() {
    let p = SpcFwParameters::published();
    let x = water([0.3, -0.2, 0.9], p.r0, p.theta0, 0.7);
    let topology = WaterTopology::consecutive(0, 1, &elements(1)).unwrap();
    let mut grad = vec![0.0; 9];
    let e = spcfw_energy_and_gradient(&x, &topology, &p, &mut grad).unwrap();
    assert!(e.total().abs() < 1e-14, "{e:?}");
    assert!(grad.iter().all(|g| g.abs() < 1e-12), "{grad:?}");
}

#[test]
fn distorted_monomer_gradient_matches_finite_differences() {
    let p = SpcFwParameters::published();
    let x = water([0.0; 3], p.r0 * 1.07, p.theta0 - 0.15, 1.1);
    let topology = WaterTopology::consecutive(0, 1, &elements(1)).unwrap();
    let mut grad = vec![0.0; 9];
    let e = spcfw_energy_and_gradient(&x, &topology, &p, &mut grad).unwrap();
    assert!(e.stretch > 0.0 && e.bend > 0.0 && e.coulomb == 0.0 && e.lennard_jones == 0.0);
    let fd = numerical_gradient(&x, &topology, &p);
    for (k, (a, n)) in grad.iter().zip(&fd).enumerate() {
        assert!((a - n).abs() < 1e-8, "component {k}: analytic {a} fd {n}");
    }
}

#[test]
fn dimer_intermolecular_terms_count_every_cross_pair_once() {
    let p = SpcFwParameters::published();
    let mut x = water([0.0; 3], p.r0, p.theta0, 0.0);
    x.extend(water([5.6, 0.4, -0.3], p.r0 * 1.02, p.theta0, 2.0));
    let topology = WaterTopology::consecutive(0, 2, &elements(2)).unwrap();
    let mut grad = vec![0.0; 18];
    let e = spcfw_energy_and_gradient(&x, &topology, &p, &mut grad).unwrap();

    // Independent accounting: nine site pairs of Coulomb, one O--O LJ.
    let q = [p.q_o, p.q_h, p.q_h];
    let mut coulomb = 0.0;
    for i in 0..3 {
        for j in 3..6 {
            let d: Vec<f64> = (0..3).map(|k| x[3 * i + k] - x[3 * j + k]).collect();
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            coulomb += q[i] * q[j % 3] / r;
        }
    }
    let d: Vec<f64> = (0..3).map(|k| x[k] - x[9 + k]).collect();
    let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    let s6 = (p.sigma_oo / r).powi(6);
    let lj = 4.0 * p.epsilon_oo * (s6 * s6 - s6);
    assert!((e.coulomb - coulomb).abs() < 1e-14, "{} vs {coulomb}", e.coulomb);
    assert!((e.lennard_jones - lj).abs() < 1e-14, "{} vs {lj}", e.lennard_jones);

    let fd = numerical_gradient(&x, &topology, &p);
    for (k, (a, n)) in grad.iter().zip(&fd).enumerate() {
        assert!((a - n).abs() < 1e-8, "component {k}: analytic {a} fd {n}");
    }
}

#[test]
fn isolated_trimer_has_no_net_force_or_torque_and_is_invariant_to_rigid_motion() {
    let p = SpcFwParameters::published();
    let mut x = water([0.0; 3], p.r0 * 0.98, p.theta0 + 0.1, 0.3);
    x.extend(water([5.2, 1.0, 0.5], p.r0, p.theta0 - 0.05, 1.9));
    x.extend(water([-1.5, 5.4, -2.0], p.r0 * 1.03, p.theta0, 4.1));
    let topology = WaterTopology::consecutive(0, 3, &elements(3)).unwrap();
    let mut grad = vec![0.0; 27];
    let e0 = spcfw_energy_and_gradient(&x, &topology, &p, &mut grad).unwrap().total();

    let mut force_sum = [0.0; 3];
    let mut torque = [0.0; 3];
    for i in 0..9 {
        let r = [x[3 * i], x[3 * i + 1], x[3 * i + 2]];
        let f = [-grad[3 * i], -grad[3 * i + 1], -grad[3 * i + 2]];
        for k in 0..3 {
            force_sum[k] += f[k];
        }
        torque[0] += r[1] * f[2] - r[2] * f[1];
        torque[1] += r[2] * f[0] - r[0] * f[2];
        torque[2] += r[0] * f[1] - r[1] * f[0];
    }
    assert!(force_sum.iter().all(|v| v.abs() < 1e-12), "net force {force_sum:?}");
    assert!(torque.iter().all(|v| v.abs() < 1e-11), "net torque {torque:?}");

    // Rigid rotation about z plus translation leaves the energy unchanged.
    let (c, s) = ((PI / 3.0).cos(), (PI / 3.0).sin());
    let moved: Vec<f64> = x
        .chunks(3)
        .flat_map(|r| [c * r[0] - s * r[1] + 2.0, s * r[0] + c * r[1] - 1.0, r[2] + 0.5])
        .collect();
    let e1 = spcfw_energy_and_gradient(&moved, &topology, &p, &mut vec![0.0; 27]).unwrap().total();
    assert!((e0 - e1).abs() < 1e-12, "{e0} vs {e1}");
}

#[test]
fn topology_rejects_wrong_elements_shared_atoms_and_out_of_range_indices() {
    let mut elems = elements(2);
    assert!(WaterTopology::consecutive(0, 2, &elems).is_ok());
    assert!(matches!(
        WaterTopology::new(vec![[0, 1, 2], [3, 1, 5]], &elems),
        Err(WaterTopologyError::SharedAtom { index: 1, .. })
    ));
    assert!(matches!(
        WaterTopology::new(vec![[0, 1, 1]], &elems),
        Err(WaterTopologyError::RepeatedIndex { water: 0 })
    ));
    assert!(matches!(
        WaterTopology::new(vec![[0, 1, 9]], &elems),
        Err(WaterTopologyError::IndexOutOfRange { index: 9, .. })
    ));
    elems[3] = "C".into();
    assert!(matches!(
        WaterTopology::consecutive(0, 2, &elems),
        Err(WaterTopologyError::WrongElement { index: 3, .. })
    ));
}
