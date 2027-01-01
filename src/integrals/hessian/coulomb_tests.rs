//! Regression against angular shifts evaluated with a different recurrence.
//! Test all 144 Cartesian second derivatives including non-symmetric 3x3
//! cross blocks, shared atoms, coincident positions and signed contractions.

use super::shift_reference::shifted_eri;
use super::{EriHessianEngine, IntegralDerivatives, MetricHessianEngine, ThreeCenterHessianEngine};
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation::{Cartesian, Spherical};
use crate::integrals::eri_obara_saika::{
    dense, n_cart, n_cart_cum, os_shell_from_normalized_ao, ContractedGaussian, PreparedOsShellPair,
};
use crate::integrals::range_separated::CoulombKernel;

const R: [[f64; 3]; 4] = [
    [-0.2, 0.1, 0.5],
    [1.3, 0.7, -0.4],
    [0.2, -0.8, 1.3],
    [0.6, 0.1, 0.3],
];

/// One signed two-primitive contraction on each side and two uncontracted
/// shells test whether radial contraction precedes angular transfer.
fn orbitals<'a>(r: &'a [[f64; 3]; 4], l: &'a [[isize; 3]; 4]) -> [ContractedGaussian<'a>; 4] {
    [
        ContractedGaussian::new(&r[0], &l[0], &[1.9, 0.4], &[0.2, 0.94]),
        ContractedGaussian::new(&r[1], &l[1], &[0.76], &[1.]),
        ContractedGaussian::new(&r[2], &l[2], &[1.5, 0.53], &[-0.3, 0.82]),
        ContractedGaussian::new(&r[3], &l[3], &[1.14], &[1.]),
    ]
}

/// Cartesian component offset with the last shell cycling fastest.
fn offset(l: [[isize; 3]; 4]) -> usize {
    let mut k = 0;
    for xyz in l {
        let [x, y, z] = xyz.map(|i| i as usize);
        let n = n_cart(x + y + z);
        k = k * n + dense(x, y, z) + n - n_cart_cum(x + y + z);
    }
    k
}

#[test]
fn four_center_derivatives_match_independent_hermite_shifts() {
    let s = [0, 0, 0];
    let mut engine = EriHessianEngine::new();
    for l in [
        [s, s, s, s],
        [[1, 0, 0], [0, 1, 0], s, [0, 0, 1]],
        [[1, 1, 0], [0, 2, 0], [0, 0, 1], [1, 0, 1]],
        [[0, 0, 1], [0, 2, 1], [2, 0, 0], [0, 0, 1]],
        [[2, 1, 1], s, [0, 1, 1], s],
    ] {
        for r in [R, [[0.; 3]; 4]] {
            let ao = orbitals(&r, &l);
            let shells = ao.map(os_shell_from_normalized_ao);
            let (v, g, h) = shifted_eri(ao, CoulombKernel::Full);
            let x = engine.shell_block(shells.each_ref(), Cartesian).unwrap()[offset(l)];
            assert!((x.value - v).abs() < 3e-13, "{l:?}: {} vs {v}", x.value);
            for i in 0..12 {
                assert!(
                    (x.derivative(i / 3, i % 3) - g[i]).abs() < 3e-12,
                    "{l:?} component {i}"
                );
                for j in 0..12 {
                    let y = x.second_derivative(i / 3, i % 3, j / 3, j % 3);
                    assert!(
                        (y - h[i][j]).abs() < 2e-11,
                        "{l:?} ({i},{j}) {y} vs {}",
                        h[i][j]
                    );
                }
            }
        }
    }
}

#[test]
fn range_separated_components_recover_full_hessian() {
    let l = [[0, 1, 0], [1, 0, 1], [1, 0, 0], [0, 1, 0]];
    let ao = orbitals(&R, &l);
    let s = ao.map(os_shell_from_normalized_ao);
    let mut engine = EriHessianEngine::new();
    let sr = CoulombKernel::Separated {
        omega: 0.36,
        short_range: 1.,
        long_range: 0.,
    };
    let lr = CoulombKernel::Separated {
        omega: 0.36,
        short_range: 0.,
        long_range: 1.,
    };
    let short = engine
        .shell_block_with_kernel(s.each_ref(), Cartesian, sr)
        .unwrap()
        .to_vec();
    let long = engine
        .shell_block_with_kernel(s.each_ref(), Cartesian, lr)
        .unwrap()
        .to_vec();
    let full = engine.shell_block(s.each_ref(), Cartesian).unwrap();
    let (_, _, h) = shifted_eri(ao, lr);
    for i in 0..12 {
        for j in 0..12 {
            let x = long[offset(l)].second_derivative(i / 3, i % 3, j / 3, j % 3);
            assert!((x - h[i][j]).abs() < 3e-12);
        }
    }
    for k in 0..full.len() {
        for i in 0..45 {
            assert!(
                (full[k].curvature[i] - short[k].curvature[i] - long[k].curvature[i]).abs() < 2e-12
            );
        }
    }
}

/// Collapsing repeated owners before propagation must agree with the
/// complete chain rule applied afterward, including both AB and BA terms.
fn check_compressed<const N: usize, const H: usize>(slots: [usize; 4]) {
    let l = [[1, 0, 0], [0, 1, 0], [0, 0, 2], [0, 1, 0]];
    let r = slots.map(|a| R[a]);
    let shells = orbitals(&r, &l).map(os_shell_from_normalized_ao);
    let [a, b, c, d] = shells.each_ref();
    let bra = PreparedOsShellPair::from_shells(a, b);
    let ket = PreparedOsShellPair::from_shells(c, d);
    let mut full = EriHessianEngine::new();
    let individual = full.shell_block([a, b, c, d], Cartesian).unwrap();
    let mut compact = super::coulomb::CoulombDerivatives::<N, H>::new();
    let combined = compact.prepared_cartesian(
        [a, b, c, d],
        [&bra.primitive_pairs, &ket.primitive_pairs],
        slots,
        CoulombKernel::Full,
    );
    for (x, y) in individual.iter().zip(combined) {
        let mut h = ndarray::Array2::zeros((N + 3, N + 3));
        x.scatter(&slots, 1., &mut h);
        for i in 0..N + 3 {
            for j in 0..N + 3 {
                assert!(
                    (y.second_derivative(i / 3, i % 3, j / 3, j % 3) - h[(i, j)]).abs() < 3e-13,
                    "{slots:?} {i} {j}"
                );
            }
        }
    }
}

#[test]
fn repeated_owners_before_and_after_recurrence_agree() {
    for slots in [[0, 0, 1, 1], [0, 1, 0, 1], [0, 1, 1, 0], [0, 0, 0, 1]] {
        check_compressed::<3, 6>(slots);
    }
    for slots in [[0, 1, 0, 2], [0, 0, 1, 2], [0, 1, 2, 2]] {
        check_compressed::<6, 21>(slots);
    }
}

/// Verify every mixed derivative of a raw RI block by differentiating
/// its first derivative, including the moving auxiliary function.
fn shifted_block<const N: usize, const H: usize>(
    mut eval: impl FnMut(&[[f64; 3]; 4]) -> Vec<IntegralDerivatives<N, H>>,
) {
    let x = eval(&R);
    let h = 2.0e-5;
    for i in 0..N + 3 {
        let mut r = R;
        r[i / 3][i % 3] += h;
        let plus = eval(&r);
        r[i / 3][i % 3] -= 2. * h;
        let minus = eval(&r);
        for j in 0..N + 3 {
            for k in 0..x.len() {
                let d = (plus[k].derivative(j / 3, j % 3) - minus[k].derivative(j / 3, j % 3))
                    / (2. * h);
                let a = x[k].second_derivative(i / 3, i % 3, j / 3, j % 3);
                assert!(
                    (a - d).abs() < 4e-8 * (1. + d.abs()),
                    "{i} {j} {k} {a} vs {d}"
                );
            }
        }
    }
}

#[test]
fn ri_coulomb_metric_and_three_center_pure_shells() {
    let l = [[1, 1, 0], [0, 0, 1], [1, 0, 2], [0; 3]];
    let mut m = MetricHessianEngine::new();
    let mut b = ThreeCenterHessianEngine::new();
    shifted_block(|r| {
        let s = orbitals(r, &l).map(os_shell_from_normalized_ao);
        m.shell_block([&s[0], &s[1]], Spherical).unwrap().to_vec()
    });
    shifted_block(|r| {
        let s = orbitals(r, &l).map(os_shell_from_normalized_ao);
        b.shell_block([&s[0], &s[1], &s[2]], Spherical)
            .unwrap()
            .to_vec()
    });
}

/// Check the highest shell accepted by the basis reader without applying
/// angular shifts that would exceed the reference MD table itself. Put
/// both high angular momenta on the horizontal-transfer side of a pair.
#[test]
fn high_angular_transfer_matches_established_gradient() {
    use crate::integrals::eri_obara_saika_and_grad::{
        eri_ao_quartet_obara_saika_value_and_grad, EriGradientEngine,
    };
    let l = [[0; 3], [2, 1, 3], [0; 3], [2, 2, 1]];
    let shells = orbitals(&R, &l).map(os_shell_from_normalized_ao);
    let mut engine = EriHessianEngine::new();
    let x = engine.shell_block(shells.each_ref(), Cartesian).unwrap()[offset(l)];
    let mut first = EriGradientEngine::new();
    let mut grad = |r: &[[f64; 3]; 4]| {
        let [a, b, c, d] = orbitals(r, &l);
        eri_ao_quartet_obara_saika_value_and_grad(&mut first, a, b, c, d).center_derivatives
    };
    let step = 2e-5;
    for i in [0, 4, 8, 11] {
        let mut r = R;
        r[i / 3][i % 3] += step;
        let plus = grad(&r);
        r[i / 3][i % 3] -= 2. * step;
        let minus = grad(&r);
        for j in 0..12 {
            let fd = (plus[j / 3][j % 3] - minus[j / 3][j % 3]) / (2. * step);
            let y = x.second_derivative(i / 3, i % 3, j / 3, j % 3);
            assert!((y - fd).abs() < 2e-8, "{i} {j} {y} vs {fd}");
        }
    }
}

/// At the four-i upper limit the Hessian needs F_26, two orders more
/// than an energy call. Exercise just the radial table, without building
/// a large (ii|ii) block. The separation is exact at fixed omega.
#[test]
fn separated_boys_table_includes_both_extra_orders() {
    let mut full = [0.; 27];
    let mut long = [0.; 27];
    let mut short = [0.; 27];
    CoulombKernel::Full.boys_moments(0.315, 0.42, &mut full);
    let kernel = |short_range, long_range| CoulombKernel::Separated {
        omega: 0.6,
        short_range,
        long_range,
    };
    kernel(1., 0.).boys_moments(0.315, 0.42, &mut short);
    kernel(0., 1.).boys_moments(0.315, 0.42, &mut long);
    for i in 0..27 {
        assert!(short[i] > 0. && long[i] > 0.);
        assert!((full[i] - short[i] - long[i]).abs() < 5e-16);
    }
}
