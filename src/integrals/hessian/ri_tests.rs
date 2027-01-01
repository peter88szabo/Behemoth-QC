//! Check fitted operator indexing against the existing packed integral
//! driver and verify nuclear (rather than role) derivatives under motion.

use super::RiHessianEngine;
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation::{self, Cartesian, Spherical};
use crate::integrals::{
    ri_auxiliary_basis::RiAuxiliaryBasis, ri_three_center::build_ri_coulomb_integrals,
};
use crate::molecule::Molecule;
use ndarray::Array2;

/// Sweep every ordered block without triangular reductions. A fixed
/// sign-changing weight exercises the contraction and owner mapping.
fn evaluate(
    m: &Molecule,
    rep: RhfBasisRepresentation,
    check: bool,
) -> (f64, Vec<[f64; 3]>, Array2<f64>) {
    let aux = RiAuxiliaryBasis::load_coulomb(m, "def2-universal-jfit", rep).unwrap();
    let mut engine = RiHessianEngine::new(m, &aux, rep).unwrap();
    let mut value = 0.;
    let mut gradient = vec![[0.; 3]; m.atom.len()];
    let mut hessian = Array2::zeros((3 * m.atom.len(), 3 * m.atom.len()));
    let reference = check.then(|| build_ri_coulomb_integrals(m, &aux, rep).unwrap());
    assert_eq!(engine.orbital_shell_count(), 2);
    let mut count = 0;
    for a in 0..engine.orbital_shell_count() {
        for b in 0..engine.orbital_shell_count() {
            for p in 0..engine.auxiliary_shell_count() {
                let x = engine.three_center_block(a, b, p).unwrap();
                let [mu, nu, first] = x.first_function;
                assert_eq!(x.dimensions, [1, 1, x.values.len()]);
                let mut weights = Vec::new();
                for (i, y) in x.values.iter().enumerate() {
                    if let Some(r) = &reference {
                        assert!((y.value - r.three_center.get(mu, nu, first + i)).abs() < 2e-12);
                    }
                    weights.push(((1 + mu + 2 * nu + first + i) as f64).cos());
                    count += 1;
                }
                value += x
                    .contract_into(&weights, &mut gradient, &mut hessian)
                    .unwrap();
            }
        }
    }
    assert_eq!(count, 4 * aux.number_of_functions());
    for p in 0..engine.auxiliary_shell_count() {
        for q in 0..engine.auxiliary_shell_count() {
            let x = engine.metric_block(p, q).unwrap();
            let [u, v] = x.first_function;
            let [np, nq] = x.dimensions;
            let mut weights = Vec::new();
            for i in 0..np {
                for j in 0..nq {
                    if let Some(r) = &reference {
                        assert!(
                            (x.values[i * nq + j].value - r.metric[(u + i, v + j)]).abs() < 2e-12
                        );
                    }
                    weights.push(((u + i + 1) * (v + j + 1)) as f64 * 1e-4);
                }
            }
            value += x
                .contract_into(&weights, &mut gradient, &mut hessian)
                .unwrap();
        }
    }
    assert!(engine
        .metric_block(engine.auxiliary_shell_count(), 0)
        .is_err());
    assert!(engine.three_center_block(0, 2, 0).is_err());
    (value, gradient, hessian)
}

#[test]
fn ri_energy_order_and_owner_chain_rule() {
    let mut m = Molecule::new(
        "\
H 0 0 0
H 0.3 0.5 0.6
",
    )
    .basis("sto-3g");
    for rep in [Cartesian, Spherical] {
        let (_, g, h) = evaluate(&m, rep, true);
        let x = m.atom[1].coord[1];
        let step = 2e-5;
        m.atom[1].coord[1] = x + step;
        let (vp, gp, _) = evaluate(&m, rep, false);
        m.atom[1].coord[1] = x - step;
        let (vm, gm, _) = evaluate(&m, rep, false);
        m.atom[1].coord[1] = x;
        assert!(((vp - vm) / (2. * step) - g[1][1]).abs() < 2e-8);
        for i in 0..6 {
            let fd = (gp[i / 3][i % 3] - gm[i / 3][i % 3]) / (2. * step);
            assert!((h[(i, 4)] - fd).abs() < 2e-8);
        }
    }
}

#[test]
fn ri_rejects_stale_geometry_and_mismatched_representation() {
    let mut m = Molecule::new(
        "\
H 0 0 0
H 0 0 0.7
",
    )
    .basis("sto-3g");
    let aux = RiAuxiliaryBasis::load_coulomb(&m, "def2-universal-jfit", Spherical).unwrap();
    assert!(RiHessianEngine::new(&m, &aux, Cartesian).is_err());
    m.atom[1].coord[2] += 0.01;
    assert!(RiHessianEngine::new(&m, &aux, Spherical).is_err());
}
