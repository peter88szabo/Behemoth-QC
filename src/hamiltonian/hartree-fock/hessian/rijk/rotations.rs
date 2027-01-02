//! Exact matrix-free fitted response for the perturbative orbital solve.
//!
//! The same reference factors enter many Krylov vectors. Transform each
//! retained metric direction once. With X_ai the trial rotation and
//! B = C^T B_AO C, write U = B_vo. The two-electron contribution is
//!
//! ```text
//!   2 w U_s sum_t Tr(U_t^T X_t)
//!       − a_x [ U_s (X_s^T U_s) + B_vv,s X_s B_oo,s ].
//! ```
//!
//! The spin weight w is 2 in RHF/RKS and 1 in UHF. Only the full-range
//! factor contributes to J. A second radial kernel has its own metric and
//! signed exchange multiplier. This is precisely the AO action on
//! w(C_v X C_o^T + C_o X^T C_v^T) projected on the vo block. Freezing
//! core orbitals in MP2 does not freeze their SCF rotations.

use super::{response::unpack, Fitted, Reference};
use crate::numeric::blas_threads::SingleThreadedBlas;
use ndarray::{linalg::general_mat_mul, s, Array2};
use rayon::prelude::*;

type Mat = Array2<f64>;

/// All MO blocks for a single whitened auxiliary direction, in atomic units.
struct Direction {
    mo: Vec<Mat>,
    exchange: f64,
    coulomb: bool,
}

/// Temporary storage owned only during one fitted Krylov solve.
pub(crate) struct RotationFactors {
    factors: Vec<Direction>,
    workers: usize,
}

impl RotationFactors {
    /// Retain the MO image only if its peak fits together with the AO
    /// factors, worker buffers and Krylov vectors. Use the original AO
    /// product when memory is tight, for tiny spaces, and for common
    /// open-shell rotations. No further rank cutoff enters the response.
    pub(crate) fn new(r: &Reference, fit: &Fitted, available: usize) -> Option<Self> {
        if r.common || r.nrot < 64 || (fit.fraction == 0. && fit.screened.is_none()) {
            return None;
        }
        let count = fit.factors.ncols() + fit.screened.as_ref().map_or(0, |(_, b)| b.ncols());
        if count == 0 {
            return None;
        }
        let ns = r.spins.len();
        let n2 = (r.nao() as u128).pow(2);
        // Include allocation headers, products during projection, one
        // vo accumulator per spin and a conservative Krylov allowance.
        let fixed = count as u128 * (ns as u128 * (8 * n2 + 192) + 128)
            + 8 * (112 * r.nrot as u128 + 6 * ns as u128 * n2);
        let work = 8 * (7 + ns as u128) * n2 + 4096;
        let team = ((available as u128).saturating_sub(fixed) / work)
            .min(count as u128)
            .min(rayon::current_num_threads() as u128) as usize;
        if team == 0 {
            return None;
        }
        let _guard = (team > 1).then(SingleThreadedBlas::acquire);
        // Allocate exactly 'team' independent construction ranges. This
        // also limits scratch use if the worker pool has more threads.
        let project = |q: usize| {
            let (columns, k, j, local) = if q < fit.factors.ncols() {
                (&fit.factors, fit.fraction, true, q)
            } else {
                let (k, b) = fit.screened.as_ref().expect("second radial operator");
                (b, *k, false, q - fit.factors.ncols())
            };
            let b = unpack(r.nao(), columns.column(local));
            let mo = r
                .spins
                .iter()
                .map(|spin| {
                    let right = b.dot(spin.c);
                    spin.c.t().dot(&right)
                })
                .collect();
            Direction {
                mo,
                exchange: k,
                coulomb: j,
            }
        };
        let parts = (0..team)
            .into_par_iter()
            .map(|w| {
                (w * count / team..(w + 1) * count / team)
                    .map(project)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut factors = Vec::with_capacity(count);
        for part in parts {
            factors.extend(part);
        }
        Some(Self {
            factors,
            workers: team,
        })
    }

    /// Accumulate the two-electron vo products in hartree. Contract the
    /// occupied dimension first. Each worker writes only its private
    /// block and the ordered final merge is independent of task timing.
    pub(crate) fn add(&self, r: &Reference, x: &[f64], out: &mut [f64]) {
        let trial = r.spins.iter().map(|s| s.amplitudes(x)).collect::<Vec<_>>();
        let _guard = (self.workers > 1).then(SingleThreadedBlas::acquire);
        let parts = (0..self.workers)
            .into_par_iter()
            .map(|w| {
                let mut dest = trial
                    .iter()
                    .map(|t| Mat::zeros(t.dim()))
                    .collect::<Vec<_>>();
                let count = self.factors.len();
                for f in &self.factors[w * count / self.workers..(w + 1) * count / self.workers] {
                    let mut charge = 0.;
                    if f.coulomb {
                        for (b, t) in f.mo.iter().zip(&trial) {
                            let o = t.ncols();
                            let u = b.slice(s![o.., ..o]);
                            charge += u.iter().zip(t).map(|(a, b)| a * b).sum::<f64>();
                        }
                    }
                    for ((b, t), y) in f.mo.iter().zip(&trial).zip(&mut dest) {
                        if t.is_empty() {
                            continue;
                        }
                        let o = t.ncols();
                        let u = b.slice(s![o.., ..o]);
                        if f.coulomb {
                            y.scaled_add(2. * r.weight() * charge, &u);
                        }
                        if f.exchange != 0. {
                            let xtu = t.t().dot(&u);
                            general_mat_mul(-f.exchange, &u, &xtu, 1., y);
                            let xoo = t.dot(&b.slice(s![..o, ..o]));
                            general_mat_mul(-f.exchange, &b.slice(s![o.., o..]), &xoo, 1., y);
                        }
                    }
                }
                dest
            })
            .collect::<Vec<_>>();
        for part in parts {
            for (s, y) in r.spins.iter().zip(part) {
                s.accumulate(y.view(), out);
            }
        }
    }
}

/// Independently form the signed AO response, and compare its rotation
/// projection with the cached action for restricted and unrestricted
/// rotations. Exercise unequal occupations, rectangular MO spaces, a
/// negative exchange channel, and the zero-workspace fallback.
#[test]
fn projected_exchange_matches_original_ao_response() -> anyhow::Result<()> {
    use crate::hamiltonian::hartree_fock::hessian::{
        operator::{action, action_with_projection, Kernel},
        Space,
    };
    use crate::numeric::{
        linalg::{Backend, LinAlg},
        memory::MemoryBudget,
    };
    let n = 21usize;
    let orbitals = |phase: f64| {
        Mat::from_shape_fn((n, 19), |(i, j)| {
            ((i * 11 + j + 3 * i * j) as f64 + phase).sin() / 3.
        })
    };
    let alpha = orbitals(0.);
    let beta = orbitals(0.7);
    let density = Mat::zeros((n, n));
    for ns in [1, 2] {
        let mut spins = Vec::new();
        let mut nrot = 0;
        for (c, o) in [(&alpha, 6usize), (&beta, 5)].into_iter().take(ns) {
            let map = ndarray::Array2::from_shape_fn((19 - o, o), |(a, i)| nrot + a * o + i);
            nrot += map.len();
            spins.push(Space {
                c,
                occ: o,
                map,
                fock: Mat::zeros((19, 19)),
                density: &density,
            });
        }
        let r = Reference {
            spins,
            common: false,
            nrot,
            energy: 0.,
            stationarity: 0.,
            retained_bytes: 0,
            l: LinAlg::new(Backend::Auto)?,
            packed: None,
        };
        let b = |k| {
            Mat::from_shape_fn((n * (n + 1) / 2, k), |(p, q)| {
                ((3 * p + q * p + 7 * q) as f64).cos() / 9.
            })
        };
        let fit = Fitted {
            factors: b(23),
            fraction: 0.73,
            screened: Some((-0.41, b(11))),
        };
        assert!(RotationFactors::new(&r, &fit, 1).is_none());
        let mut kernel = Kernel::fitted(&r, fit, 0, MemoryBudget::from_megabytes(32)?)?;
        let cache = kernel.projected_pt2(&r).unwrap();
        let x = (0..nrot)
            .map(|p| ((3 * p + 1) as f64).cos())
            .collect::<Vec<_>>();
        let want = action(&r, &mut kernel, &x)?;
        let got = action_with_projection(&r, &mut kernel, &x, Some(&cache))?;
        let error = want
            .iter()
            .zip(got)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f64::max);
        assert!(
            error < 1e-10,
            "{ns} spin channels, max difference {error:.3e}"
        );
    }
    Ok(())
}
