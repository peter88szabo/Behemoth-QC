//! Molecular regression without any external quantum chemistry installation.

use super::{
    one_electron_derivatives, restricted_integral_derivatives, unrestricted_integral_derivatives,
    IntegralHessianOptions,
};
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation::{Cartesian, Spherical};
use crate::integrals::eri_mcmurchie::ContractedGaussian;
use crate::integrals::eri_obara_saika_and_grad::{
    eri_ao_quartet_obara_saika_value_and_grad, EriGradientEngine,
};
use crate::molecule::{Molecule, Primitive};
use ndarray::Array2;

/// Four moving centres, one a ghost, and two s shells on one centre.
/// Off-axis positions and unequal exponents expose index permutations.
fn cluster() -> Molecule {
    let mut m = Molecule::new(
        "4
asymmetric
H 0.1 0.3 -0.5
H 0.4 0.1 0.2
H 0.2 0.9 -0.3
Gh(H) 1.2 -0.7 0.5
",
    );
    for (a, atom) in m.atom.iter_mut().enumerate() {
        let shell = |x| Primitive {
            exponents: vec![x],
            coefficients: vec![1.],
            ..Primitive::default()
        };
        atom.basis.shells = vec![shell(0.35 + 0.12 * a as f64)];
        if a == 1 {
            atom.basis.shells.push(shell(1.3));
        }
    }
    m
}

/// A deliberately non-idempotent symmetric density. A low-rank or
/// diagonal matrix can hide incorrect exchange permutations.
fn density(n: usize, c: f64) -> Array2<f64> {
    Array2::from_shape_fn((n, n), |(i, j)| {
        ((i * j + i + j + 1) as f64 * c).cos() * 0.16
    })
}

/// Independent, completely ordered AO sum of the fixed-density electron
/// interaction gradient and Fock matrices using the original force engine.
/// There are no pair weights and no reuse of the Hessian traversal.
fn reference(m: &Molecule, p: &Array2<f64>, ax: f64) -> (Vec<f64>, Array2<f64>) {
    let mut ao = Vec::new();
    for (i, a) in m.atom.iter().enumerate() {
        for s in &a.basis.shells {
            for l in &s.lshells {
                ao.push((
                    i,
                    ContractedGaussian::new(&a.coord, l, &s.exponents, &s.coefficients),
                ));
            }
        }
    }
    let mut gradient = vec![0.; 3 * m.atom.len()];
    let mut fock = Array2::zeros(p.dim());
    let mut engine = EriGradientEngine::new();
    for (a, &(ia, u)) in ao.iter().enumerate() {
        for (b, &(ib, v)) in ao.iter().enumerate() {
            for (c, &(ic, w)) in ao.iter().enumerate() {
                for (d, &(id, x)) in ao.iter().enumerate() {
                    let z = eri_ao_quartet_obara_saika_value_and_grad(&mut engine, u, v, w, x);
                    let weight = 0.5 * p[(a, b)] * p[(c, d)] - 0.25 * ax * p[(a, c)] * p[(b, d)];
                    fock[(a, b)] += p[(c, d)] * z.value;
                    fock[(a, c)] -= 0.5 * ax * p[(b, d)] * z.value;
                    for (n, g) in [ia, ib, ic, id].into_iter().zip(z.center_derivatives) {
                        for i in 0..3 {
                            gradient[3 * n + i] += weight * g[i];
                        }
                    }
                }
            }
        }
    }
    (gradient, fock)
}

#[test]
fn direct_hessian_and_fock_match_all_ordered_ao_terms() {
    let mut mol = cluster();
    let p = density(5, 0.37);
    let w = density(5, 0.59);
    let ax = 0.32;
    let options = IntegralHessianOptions::new(Cartesian, ax);
    let result = restricted_integral_derivatives(&mol, &p, &w, options).unwrap();
    let h = 2.0e-5;
    let hessian = &result.coulomb + &result.exchange;
    for i in 0..12 {
        let start = mol.atom[i / 3].coord[i % 3];
        mol.atom[i / 3].coord[i % 3] = start + h;
        let (gp, fp) = reference(&mol, &p, ax);
        mol.atom[i / 3].coord[i % 3] = start - h;
        let (gm, fm) = reference(&mol, &p, ax);
        mol.atom[i / 3].coord[i % 3] = start;
        for j in 0..12 {
            let fd = (gp[j] - gm[j]) / (2. * h);
            assert!((hessian[(i, j)] - fd).abs() < 2e-9);
        }
        let fd = (fp - fm) / (2. * h);
        assert!((&result.two_electron_first[0][i] - fd)
            .iter()
            .all(|x| x.abs() < 2e-9));
    }
}

#[test]
fn pure_dft_restricted_and_spin_split_limits() {
    let mol = cluster();
    let p = density(5, 0.37);
    let half = &p * 0.5;
    let w = density(5, 0.59);
    for ax in [0., 1.] {
        let opts = IntegralHessianOptions::new(Spherical, ax);
        let r = restricted_integral_derivatives(&mol, &p, &w, opts).unwrap();
        let u = unrestricted_integral_derivatives(&mol, [&half, &half], &w, opts).unwrap();
        if ax == 0. {
            assert!(r.exchange.iter().all(|x| *x == 0.));
        }
        assert!((r.explicit_hessian() - u.explicit_hessian())
            .iter()
            .all(|x| x.abs() < 5e-14));
        for g in u.two_electron_first {
            for (a, b) in r.two_electron_first[0].iter().zip(g) {
                assert!((a - b).iter().all(|x| x.abs() < 5e-14));
            }
        }
        let one = one_electron_derivatives(&mol, &p, &w, opts).unwrap();
        assert_eq!(one.core, r.one.core);
        assert_eq!(one.overlap, r.one.overlap);
        // All AO and potential centres can translate together, including
        // the charge-free ghost. None of the explicit terms may respond.
        for term in [
            &r.one.nuclear,
            &r.one.core,
            &r.one.overlap,
            &r.coulomb,
            &r.exchange,
        ] {
            for row in term.rows() {
                for axis in 0..3 {
                    assert!(row.iter().skip(axis).step_by(3).sum::<f64>().abs() < 5e-13);
                }
            }
        }
        for i in 0..12 {
            assert_eq!(r.one.nuclear[(i, 9)], 0.);
        }
    }
}

#[test]
fn atom_translation_and_invalid_inputs() {
    let atom = Molecule::new(
        "1
He
He 0 0 0
",
    )
    .basis("cc-pvdz");
    let n = atom.atom[0]
        .basis
        .shells
        .iter()
        .map(|s| s.lshells.len())
        .sum();
    let p = density(n, 0.3);
    let w = density(n, 0.2);
    let options = IntegralHessianOptions::new(Cartesian, 1.);
    let result = restricted_integral_derivatives(&atom, &p, &w, options).unwrap();
    assert!(result.explicit_hessian().iter().all(|x| *x == 0.));
    assert!(result.two_electron_first[0]
        .iter()
        .flatten()
        .all(|x| *x == 0.));
    assert!(result.one.core_first.iter().flatten().all(|x| *x == 0.));
    let mut bad = p.clone();
    bad[(0, 1)] += 0.01;
    assert!(restricted_integral_derivatives(&atom, &bad, &w, options).is_err());
    bad[(0, 1)] = f64::NAN;
    assert!(restricted_integral_derivatives(&atom, &p, &bad, options).is_err());
    let wrong = Array2::zeros((n + 1, n + 1));
    assert!(restricted_integral_derivatives(&atom, &p, &wrong, options).is_err());
    let invalid = IntegralHessianOptions::new(Cartesian, -0.01);
    assert!(restricted_integral_derivatives(&atom, &p, &w, invalid).is_err());
    let mut tiny = options;
    tiny.max_memory_mb = 1;
    let water = Molecule::new(
        "3
water
O 0 0 0
H 0 0 1
H 1 0 0
",
    )
    .basis("cc-pvtz");
    let n = water
        .atom
        .iter()
        .flat_map(|a| &a.basis.shells)
        .map(|s| s.lshells.len())
        .sum();
    let weight = Array2::zeros((n, n));
    let error = restricted_integral_derivatives(&water, &weight, &weight, tiny).unwrap_err();
    assert!(error.to_string().contains("MiB"), "{error}");
}

/// Check the combined moving potential, AO and scalar projector terms.
/// Only one valence shell per atom is needed to exercise the ECP plumbing.
/// Keep the actual LANL2DZ projectors and effective charges.
#[test]
fn scalar_ecp_core_derivative_follows_the_moving_ions() {
    let mut m = Molecule::new(
        "\
Na 0.1 0.2 0.3
Cl 0.4 0.5 2.4
",
    )
    .basis("lanl2dz");
    m.method.ecp_backend = crate::integrals::ecp::EcpBackend::NativeRust;
    assert!(m.has_ecp());
    for a in &mut m.atom {
        a.basis.shells.truncate(1);
    }
    let n = m.atom.iter().map(|a| a.basis.shells[0].lshells.len()).sum();
    let p = density(n, 0.27);
    let w = Array2::zeros((n, n));
    let opts = IntegralHessianOptions::new(Cartesian, 0.);
    let one = one_electron_derivatives(&m, &p, &w, opts).unwrap();
    let step = 2e-5;
    m.atom[1].coord[2] += step;
    let plus = one_electron_derivatives(&m, &p, &w, opts).unwrap();
    m.atom[1].coord[2] -= 2. * step;
    let minus = one_electron_derivatives(&m, &p, &w, opts).unwrap();
    for i in 0..6 {
        let diff = &plus.core_first[i] - &minus.core_first[i];
        let fd = (&p * &diff).sum() / (2. * step);
        assert!(
            (fd - one.core[(i, 5)]).abs() < 2e-8,
            "{i} {fd} vs {}",
            one.core[(i, 5)]
        );
    }
}

/// The fourth transition channel carries a skew density. Its Coulomb
/// contribution is identically zero, while a transposed exchange partner
/// would reverse the sign. Reference all four signed contributions against
/// completely ordered AO sums and independent first derivatives. This also
/// exercises coincident AO roles, unequal densities and a moving ghost.
#[test]
#[cfg(feature = "libxc")]
fn analytical_singlet_ordered_eri_contractions() -> anyhow::Result<()> {
    use crate::numeric::memory::MemoryBudget;
    let mut mol = cluster();
    let d = density(5, 0.41);
    let p = density(5, 0.17);
    let q = density(5, 0.91);
    let skew = Array2::from_shape_fn((5, 5), |(i, j)| 0.16 * (0.27 * (i as f64 - j as f64)).sin());
    let dp = &d + &p;
    let ax = 0.37;
    let state = super::excited_integrals::contract(
        &mol,
        Cartesian,
        [[&d, &p, &q, &skew]],
        IntegralHessianOptions::new(Cartesian, ax).exchange,
        MemoryBudget::from_megabytes(128)?,
        0,
    )?;
    let h = 2.0e-5;
    for x in 0..12 {
        let start = mol.atom[x / 3].coord[x % 3];
        let mut sample = |delta: f64| {
            mol.atom[x / 3].coord[x % 3] = start + delta;
            let (mut g, fdp) = reference(&mol, &dp, ax);
            let (gp, fp) = reference(&mol, &p, ax);
            let (gq, fq) = reference(&mol, &q, ax);
            let (gr, fr) = reference(&mol, &skew, ax);
            for j in 0..g.len() {
                g[j] += -gp[j] + gq[j] + gr[j];
            }
            (g, [fdp - &fp, fp, fq, fr])
        };
        let (gp, fp) = sample(h);
        let (gm, fm) = sample(-h);
        mol.atom[x / 3].coord[x % 3] = start;
        for j in 0..12 {
            let fd = (gp[j] - gm[j]) / (2. * h);
            assert!((state.h[(x, j)] - fd).abs() < 3e-9, "entry {x},{j}");
        }
        for k in 0..4 {
            let fd = (&fp[k] - &fm[k]) / (2. * h);
            assert!(
                (&state.first[0][k][x] - fd).iter().all(|e| e.abs() < 3e-9),
                "channel {k}, displacement {x}"
            );
        }
    }
    Ok(())
}
