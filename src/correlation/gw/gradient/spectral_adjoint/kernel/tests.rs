use super::*;
use ndarray::Array;

/// Compare all three derivatives against an explicit n² by n² contraction
/// with an asymmetric density, a nonzero Green offset and finite broadening.
/// The arbitrary orthogonal permutation also checks the eigenvector ordering.
#[test]
fn both_sectors_reproduce_dense_adjoint_with_split_windows() {
    let (o, v, off) = (2, 3, 1);
    let n = o + v;
    let g = n + 2;
    let m = o * v;
    let rho = Array::from_shape_fn((g, g, m), |(p, q, i)| ((7 * p + 3 * q + i) as f64).sin());
    let u = Array::from_shape_fn((g, g, o, v), |(p, q, j, b)| {
        ((p + 2 * q + 3 * j + b) as f64).cos()
    });
    let q = Array::from_shape_fn((m, m), |(i, j)| if (i + 1) % m == j { 1. } else { 0. });
    let gaps: Vec<_> = (0..m).map(|i| 0.6 + i as f64 * 0.1).collect();
    let w: Vec<_> = (0..m).map(|i| 0.9 + i as f64 * 0.2).collect();
    let a = Array::from_shape_fn((o * o, v * v), |(i, j)| ((i * 3 + j) as f64).cos());
    let b = Array::from_shape_fn((m, m), |(i, j)| ((i * 5 + j) as f64).sin());
    for full in [false, true] {
        let seed = StaticKernelSeed {
            resonant: a.view(),
            coupling: full.then(|| b.clone()),
            broadening: 0.1,
        };
        let mut kbar = Array2::zeros((m, m));
        let mut ubar = Array4::zeros(u.dim());
        let mut lbar = vec![0.; m];
        seed.accumulate(
            off, &rho, &w, &u, &gaps, &q, &mut kbar, &mut ubar, &mut lbar,
        )
        .unwrap();
        let mut c = Array2::<f64>::zeros((n * n, n * n));
        for i in 0..o {
            for j in 0..o {
                for r in 0..v {
                    for s in 0..v {
                        c[(i * n + j, (o + r) * n + o + s)] = a[(i * o + j, r * v + s)];
                        if full {
                            c[(i * n + o + s, (o + r) * n + j)] = b[(i * v + s, r * o + j)];
                        }
                    }
                }
            }
        }
        let yh = Array::from_shape_fn((n * n, m), |(p, i)| {
            rho[(off + p / n, off + p % n, i)] * w[i].sqrt() / (w[i] * w[i] + 0.01)
        });
        let ybar = (&c + &c.t()).dot(&yh) * 4.;
        kbar.scaled_add(0.5, &yh.t().dot(&ybar));
        let proj = ybar.dot(&q.t());
        for p in 0..n * n {
            for r in 0..m {
                let idx = (off + p / n, off + p % n, r / v, r % v);
                ubar[idx] -= gaps[r] * proj[(p, r)];
                lbar[r] -= u[idx] * proj[(p, r)];
            }
        }
        assert!(kbar
            .iter()
            .chain(&ubar)
            .chain(&lbar)
            .all(|x| x.abs() < 2e-12));
    }
}
