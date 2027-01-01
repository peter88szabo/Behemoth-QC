//! Fixed-occupation RI contractions. With real occupied columns C_s,
//! Q_s[mu i,P] = sum_nu A[mu nu,P] C_s[nu i]. The direct row of T is
//! Tr(D A_P), and the exchange rows are (C_s^T A_P C_s)_ij. Therefore
//! E_JK = (1/2) sum_c w_c T_c V^+ T_c^T, where w_J=1 and w_ij=-w*a_x.
//! Here w is 2 for a doubly occupied channel and 1 for an individual
//! spin. Both orders of i,j are included. No virtual pair is needed in
//! the explicit second derivative or in the fitted exchange response.

use super::{pair, Reference};
use crate::integrals::ri_metric::{CoulombMetricFactor, SpatialInverse, SpectralRows};
use anyhow::Result;
use ndarray::{s, Array2, ArrayView2};

/// A zero-copy grouping of contiguous trailing dimensions. Only called
/// on matrices created in standard layout in this module.
fn rows(x: &Array2<f64>, n: usize) -> ArrayView2<'_, f64> {
    ArrayView2::from_shape((n, x.len() / n), x.as_slice().expect("contiguous RI panel"))
        .expect("consistent RI panel dimensions")
}

/// One direct projection and, when there is exchange, one Q_s per
/// nonempty spin. The same transformation acts on A and each A_X.
pub(super) struct Projection {
    pub t: Array2<f64>,
    pub q: Vec<Array2<f64>>,
}

pub(super) struct Channels {
    pub weights: Vec<f64>,
    pub density: Vec<f64>,
    pub fraction: f64,
}

impl Channels {
    /// Pack the spin-summed AO density with the off-diagonal multiplicity.
    /// This multiplicity is not applied to either exchange AO index.
    /// Only the full interaction supplies a direct channel. For the
    /// second, exchange-only fit its row, residuals and J derivatives
    /// are exactly zero in all spin sectors.
    pub fn new(r: &Reference, fraction: f64, include_j: bool) -> Self {
        let mut density = Vec::with_capacity(pair(r.nao(), 0));
        for i in 0..r.nao() {
            for j in 0..=i {
                let v = if include_j {
                    r.spins.iter().map(|s| s.density[(i, j)]).sum::<f64>()
                } else {
                    0.
                };
                density.push(if i == j { v } else { 2. * v });
            }
        }
        let mut weights = vec![1.];
        if fraction != 0. {
            for s in &r.spins {
                weights.resize(weights.len() + s.occ * s.occ, -r.weight() * fraction);
            }
        }
        Self {
            weights,
            density,
            fraction,
        }
    }

    /// The pair-major A tensor and all of its first derivatives have the
    /// same map to occupied channels. BLAS only needs one unpacked AO row.
    pub fn project(&self, r: &Reference, a: ArrayView2<'_, f64>) -> Projection {
        let n = r.nao();
        let m = a.ncols();
        let mut t = Array2::zeros((self.weights.len(), m));
        let mut q = Vec::new();
        for (row, &d) in a.rows().into_iter().zip(&self.density) {
            t.row_mut(0).scaled_add(d, &row);
        }
        let mut offset = 1;
        if self.fraction != 0. {
            let mut plane = Array2::zeros((n, m));
            for spin in r.spins.iter().filter(|s| s.occ > 0) {
                let o = spin.occ;
                let c = spin.occupied();
                let mut z = Array2::zeros((n * o, m));
                for mu in 0..n {
                    for nu in 0..n {
                        plane.row_mut(nu).assign(&a.row(pair(mu, nu)));
                    }
                    z.slice_mut(s![mu * o..(mu + 1) * o, ..])
                        .assign(&r.l.matmul_views(c.t(), plane.view()));
                }
                let oo = r.l.matmul_views(c.t(), rows(&z, n));
                t.slice_mut(s![offset..offset + o * o, ..])
                    .assign(&rows(&oo, o * o));
                q.push(z);
                offset += o * o;
            }
        }
        Projection { t, q }
    }

    /// Scale rows by their signed energy weights. No square root of the
    /// negative exchange weight appears in any Coulomb-metric solve.
    pub fn weight(&self, t: &Array2<f64>) -> Array2<f64> {
        let mut a = t.clone();
        for (mut row, &w) in a.rows_mut().into_iter().zip(&self.weights) {
            row *= w
        }
        a
    }

    /// Reverse the occupied transformation at U=T V^+. The result is the
    /// energy adjoint for each unique (mu nu|P), including its multiplicity.
    pub fn adjoint(&self, r: &Reference, u: &Array2<f64>) -> Array2<f64> {
        let n = r.nao();
        let mut bar = Array2::from_shape_fn((self.density.len(), u.ncols()), |(p, k)| {
            self.density[p] * u[(0, k)]
        });
        if self.fraction == 0. {
            return bar;
        }
        let mut offset = 1;
        for spin in r.spins.iter().filter(|s| s.occ > 0) {
            let o = spin.occ;
            let c = spin.occupied();
            for k in 0..u.ncols() {
                let oo = Array2::from_shape_fn((o, o), |(i, j)| u[(offset + i * o + j, k)]);
                let ao =
                    r.l.matmul_views(r.l.matmul_views(c, oo.view()).view(), c.t());
                for i in 0..n {
                    for j in 0..=i {
                        let value = if i == j {
                            ao[(i, j)]
                        } else {
                            ao[(i, j)] + ao[(j, i)]
                        };
                        bar[(pair(i, j), k)] += self.weights[offset] * value;
                    }
                }
            }
            offset += o * o;
        }
        bar
    }
}

/// Cache either Q V^-1 or the two projections required by the moving
/// subspace. Each spin uses the same representation as the energy.
enum ExchangeRows {
    Full(Array2<f64>),
    Truncated(SpectralRows),
}

/// Nuclear derivative of the AO Fock matrix at fixed AO density. The
/// coupled response later adds the Pulay and orbital-density changes.
/// All terms have units Eh/bohr, including motion of the fitting centres.
pub(super) struct Fock<'a> {
    pub raw: ArrayView2<'a, f64>,
    exchange: Vec<ExchangeRows>,
    pub fraction: f64,
    pub u: &'a Array2<f64>,
}

impl<'a> Fock<'a> {
    /// Cache Z_s = Q_s V^+ for every non-empty spin, using the same metric
    /// factorization as the energy. The restricted exchange coefficient in
    /// this occupied representation is -a_x because D=2 C C^T.
    pub fn new(
        raw: ArrayView2<'a, f64>,
        base: &Projection,
        fraction: f64,
        u: &'a Array2<f64>,
        factor: &CoulombMetricFactor,
        spectral: Option<&SpatialInverse<'_>>,
    ) -> Result<Self> {
        let exchange = base
            .q
            .iter()
            .map(|q| {
                if let Some(sp) = spectral {
                    Ok(ExchangeRows::Truncated(sp.project(q)))
                } else {
                    let z = factor.apply_inverse_right(q)?;
                    Ok(ExchangeRows::Full(z.as_standard_layout().into_owned()))
                }
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            raw,
            exchange,
            fraction,
            u,
        })
    }

    /// J_X=A_X U_J + A (U_J)_X. For full rank K_X is the symmetrized
    /// product (Q_X - Z V_X/2) Z^T, with occupied and auxiliary indices
    /// contracted. At reduced rank do the same contraction in the
    /// moving basis, with the projector derivative in the shifted Q_X.
    pub fn add(
        &self,
        r: &Reference,
        x: usize,
        ax: &Array2<f64>,
        px: &Projection,
        ux: &Array2<f64>,
        vx: &Array2<f64>,
        mx: Option<&crate::integrals::ri_metric::MetricMotion<'_>>,
        out: &mut [Vec<Array2<f64>>],
    ) {
        let n = r.nao();
        for i in 0..n {
            for j in 0..=i {
                let p = pair(i, j);
                let d = ax.row(p).dot(&self.u.row(0)) + self.raw.row(p).dot(&ux.row(0));
                for spin in out.iter_mut() {
                    spin[x][(i, j)] += d;
                    if i != j {
                        spin[x][(j, i)] += d
                    }
                }
            }
        }
        if self.fraction == 0. {
            return;
        }
        let mut channel = 0;
        for (s, matrix) in r.spins.iter().zip(out.iter_mut()) {
            if s.occ == 0 {
                continue;
            }
            let qx = &px.q[channel];
            let (shifted, z) = match (&self.exchange[channel], mx) {
                (ExchangeRows::Full(z), None) => {
                    let mut shifted = r.l.matmul(z, vx);
                    shifted *= -0.5;
                    shifted += qx;
                    (shifted, z)
                }
                (ExchangeRows::Truncated(b), Some(dm)) => (dm.exchange_shift(b, qx), &b.z),
                _ => unreachable!("the reference and its derivative share one RI metric"),
            };
            let half = r.l.matmul_views(rows(&shifted, n), rows(z, n).t());
            matrix[x].scaled_add(-self.fraction, &half);
            matrix[x].scaled_add(-self.fraction, &half.t());
            channel += 1;
        }
    }
}
