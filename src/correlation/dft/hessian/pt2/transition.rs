//! Spatial semilocal transition kernel for the vertical hybrid parent.
//! A transition density is the sum of occupied-virtual orbital products
//! with their corresponding spin-adapted expansion coefficients.
//! At D_alpha=D_beta=D/2
//! the scalar and magnetic directions project the same spin functional.
use super::*;
use std::f64::consts::{FRAC_1_SQRT_2, SQRT_2};

type Block4 = [[f64; 4]; 4];

/// Density and transition lifts into the Cartesian GGA descriptors. An
/// unpolarized kernel acts on a spin-summed density. The triplet requires
/// a polarized evaluation even though the determinant is restricted.
#[derive(Clone, Copy)]
struct Lift {
    d: [f64; 2],
    t: [f64; 2],
    spins: usize,
}
impl Lift {
    fn new(triplet: bool) -> Self {
        if triplet {
            Self {
                d: [0.5, 0.5],
                t: [FRAC_1_SQRT_2, -FRAC_1_SQRT_2],
                spins: 2,
            }
        } else {
            Self {
                d: [1., 0.],
                t: [SQRT_2, 0.],
                spins: 1,
            }
        }
    }
    /// Project each index onto a density or transition direction before
    /// caching the Cartesian kernel. In particular no 8^4 array is retained.
    fn project<const N: usize>(self, h: &[[f64; N]; N], a: [f64; 2], b: [f64; 2]) -> Block4 {
        let mut out = [[0.; 4]; 4];
        for u in 0..self.spins {
            for v in 0..self.spins {
                for i in 0..4 {
                    for j in 0..4 {
                        out[i][j] += a[u] * b[v] * h[4 * u + i][4 * v + j];
                    }
                }
            }
        }
        out
    }
    /// Lift a batch with the same spin coefficients on rho and grad rho.
    fn map(self, z: &[Descriptor], s: [f64; 2]) -> Vec<Descriptor> {
        z.iter()
            .map(|p| std::array::from_fn(|i| if i < 8 { s[i / 4] * p[i % 4] } else { 0. }))
            .collect()
    }
    /// Restricted singlets can use the cached charge kernel directly.
    fn fields<'a>(self, f: &ResponseXc, b: &'a Batch) -> Result<std::borrow::Cow<'a, [Local]>> {
        if self.spins == 1 {
            Ok(std::borrow::Cow::Borrowed(&b.local))
        } else {
            Ok(std::borrow::Cow::Owned(
                f.local(&self.map(&b.z, self.d), 2)?,
            ))
        }
    }
}

impl Pt2Grid {
    /// Spatial semilocal contribution K to *each* of A and B in Eh.
    /// The SCF kernel uses virtual-major indices and a different factor.
    pub(crate) fn hybrid_transition(&self, r: &Reference, triplet: bool) -> Result<Mat> {
        ensure!(
            self.spins == 1 && self.functional.stride() == 4 && r.spins.len() == 1,
            "a restricted GGA is required for double-hybrid response"
        );
        let lift = Lift::new(triplet);
        let m = r.nrot;
        let _guard = SingleThreadedBlas::acquire();
        let parts: Vec<Mat> = (0..self.workers)
            .into_par_iter()
            .map(|w| {
                let mut out = Mat::zeros((m, m));
                let mut z = vec![0.; BLOCK * 4 * m];
                let mut kz = vec![0.; z.len()];
                for b in &self.batches[self.range(w)] {
                    let mo = Block::new(r, 4, &b.planes);
                    let local = lift.fields(&self.functional, b)?;
                    for (p, l) in local.iter().enumerate() {
                        let span = p * 4 * m..(p + 1) * 4 * m;
                        mo.transitions(r, 4, p, &mut z[span.clone()]);
                        let mut op = Local::default();
                        for (dst, src) in op.f.iter_mut().zip(lift.project(&l.f, lift.t, lift.t)) {
                            dst[..4].copy_from_slice(&src);
                        }
                        apply_local(
                            &op,
                            4,
                            m,
                            &z[span.clone()],
                            &mut kz[span],
                            self.grid.weights()[b.start + p],
                        );
                    }
                    row_major_gemm(
                        true,
                        false,
                        m,
                        m,
                        4 * b.z.len(),
                        1.,
                        &z,
                        m,
                        &kz,
                        m,
                        1.,
                        out.as_slice_mut().unwrap(),
                        m,
                    );
                }
                Ok(out)
            })
            .collect::<Result<_>>()?;
        let a = parts.into_iter().reduce(|a, b| a + b).unwrap();
        let v = r.nao() - r.spins[0].occ;
        let index = |i: usize| r.spins[0].map[(i % v, i / v)];
        Ok(Mat::from_shape_fn((m, m), |(i, j)| a[(index(i), index(j))]))
    }

    /// Upper bound in bytes for the per-worker vertical kernel arrays,
    /// two 4-component point-by-transition panels and the AO scratch.
    pub(crate) fn transition_storage(&self, n: u128, m: u128) -> u128 {
        let w = self.workers as u128;
        8 * ((w + 4) * 3 * n * n + w * (m * m + BLOCK as u128 * (36 * n + 8 * m + 2048)))
    }
}
