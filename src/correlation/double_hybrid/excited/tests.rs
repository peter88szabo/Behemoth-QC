use super::pairs::IntegralData;
use super::*;
use crate::correlation::cc2::equations::pair;
use ndarray::array;
/// Direct spin sum for a tiny system. Virtual indices in spin integrals
/// start at 2*occ. This sum does not use spatial spin adaptation.
fn literal(e: &[f64], o: usize, g: &Mat, x: &Mat, spin: Spin, w: f64) -> [[f64; 2]; 3] {
    let occ = 0..2 * o;
    let vir = 2 * o..2 * e.len();
    let eri = |i: usize, j: usize, a: usize, b: usize| {
        if i % 2 == a % 2 && j % 2 == b % 2 {
            g[(pair(i / 2, a / 2), pair(j / 2, b / 2))]
        } else {
            0.
        }
    };
    let v = |i, j, a, b| eri(i, j, a, b) - eri(i, j, b, a);
    let b = |i: usize, a: usize| {
        if i % 2 == a % 2 {
            x[(i / 2, a / 2 - o)] * (if i % 2 == 0 { 1. } else { spin.sign() }) / 2f64.sqrt()
        } else {
            0.
        }
    };
    let d = |i: usize, j: usize, a: usize, r: usize| e[a / 2] + e[r / 2] - e[i / 2] - e[j / 2];
    let t = |i, j, a, r| -v(i, j, a, r) / d(i, j, a, r);
    let k = |i: usize, j: usize| usize::from(i % 2 == j % 2);
    let mut out = [[0.; 2]; 3];
    for i in occ.clone() {
        for j in occ.clone() {
            for a in vir.clone() {
                for h in vir.clone() {
                    out[0][k(i, j)] += 0.25 * v(i, j, a, h) * t(i, j, a, h);
                    let mut u = 0.;
                    for c in vir.clone() {
                        u += v(a, h, c, j) * b(i, c) - v(a, h, c, i) * b(j, c);
                    }
                    for l in occ.clone() {
                        u += v(l, a, i, j) * b(l, h) - v(l, h, i, j) * b(l, a);
                    }
                    out[1][k(i, j)] -= 0.25 * u * u / (d(i, j, a, h) - w);
                    for l in occ.clone() {
                        for c in vir.clone() {
                            let val = 0.5 * b(i, a) * v(j, l, h, c);
                            out[2][k(j, l)] += val * b(i, h) * t(j, l, c, a);
                            out[2][k(i, l)] +=
                                val * (b(j, a) * t(i, l, c, h) + 2. * b(j, h) * t(i, l, a, c));
                        }
                    }
                }
            }
        }
    }
    out
}

/// Nonseparable test integrals, signed X and nonuniform diagonal gaps.
fn small() -> (Vec<f64>, Mat, Mat) {
    let eps = vec![-1.42, -0.83, 0.12, 0.41, 0.8];
    let u = Mat::from_shape_fn((15, 8), |(i, j)| {
        ((1 + 3 * i + j * i + j * j) as f64).sin() * 0.13
    });
    (
        eps,
        u.dot(&u.t()),
        array![[0.4, -0.6, 0.13], [0.2, 0.24, -0.73]],
    )
}

/// Test OS and SS separately in both spin sectors and both conventions.
#[test]
fn six_coefficients_against_ordered_spin_orbitals() -> Result<()> {
    let (eps, g, x) = small();
    for spin in [Spin::Singlet, Spin::Triplet] {
        let mut graph = pairs::Graph::new(&eps, 2, 0, IntegralData::Conventional(&g), spin, 1e-10)?;
        for mode in [Amplitudes::Raw, Amplitudes::Unit] {
            let (computed, _) = graph.evaluate(&x, 0.73, mode)?;
            let (flipped, _) = graph.evaluate(&(-&x), 0.73, mode)?;
            assert!(computed
                .iter()
                .flatten()
                .zip(flipped.iter().flatten())
                .all(|(a, b)| (a - b).abs() < 1e-13));
            let norm = if mode == Amplitudes::Unit {
                x.iter().map(|a| a * a).sum::<f64>().sqrt()
            } else {
                1.
            };
            let reference = literal(&eps, 2, &g, &(&x / norm), spin, 0.73);
            for (a, b) in computed.iter().flatten().zip(reference.iter().flatten()) {
                assert!(
                    (a - b).abs() < 2e-13,
                    "{spin:?} {mode:?} {computed:?} vs {reference:?}"
                );
            }
        }
        assert!(graph
            .evaluate(&x, 2. * (eps[2] - eps[1]), Amplitudes::Raw)
            .is_err());
    }
    Ok(())
}

/// negative-curvature coupled parent must fail before any pair shift.
#[test]
fn unsafe_pencils_are_refused() -> Result<()> {
    use crate::numeric::linalg::{Backend, LinAlg};
    let l = LinAlg::new(Backend::Auto)?;
    let space = parent::Space {
        o: 1,
        v: 2,
        spin: Spin::Singlet,
        tda: true,
        exchange: 0.53,
    };
    let coupled = parent::Space {
        tda: false,
        ..space
    };
    assert!(parent::Roots::new(&l, coupled, Mat::eye(2), Mat::eye(2) * 2., 0).is_err());
    assert!(parent::Roots::new(&l, coupled, Mat::eye(2), -Mat::eye(2) * 2., 0).is_err());
    Ok(())
}
