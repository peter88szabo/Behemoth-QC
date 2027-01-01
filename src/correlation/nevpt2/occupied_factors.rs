//! Three-index factors in the MO basis with one occupied (inactive or active)
//! index.
//!
//! Every integral SC-NEVPT2 needs has an inactive or active orbital in each of
//! its two pairs: `(ri|sj)`, `(ri|sa)`, `(rj|ai)`, `(rb|sa)`, `(bi|aj)`,
//! `(ri|ab)`, `(rb|ai)`, `(rb|ac)`, `(bi|ac)`, `(ab|cd)`. So only
//! `L^Q_{o p} = C_o^T B^Q C_p` with `o` occupied and `p` any orbital is ever
//! formed -- `Q x n_occ x n_mo`, not `Q x n_mo^2` -- and
//! `(o p | o' p') = sum_Q L^Q_{op} L^Q_{o'p'}`.

use anyhow::{ensure, Result};
use ndarray::Array2;
use rayon::prelude::*;

use crate::integrals::cholesky_eri::CholeskyFactors;

pub struct OccupiedFactors {
    rank: usize,
    n_mo: usize,
    /// MO index -> local occupied index.
    local: Vec<Option<usize>>,
    /// `[(o * n_mo + p) * rank + Q]`, Q contiguous.
    values: Vec<f64>,
}

impl OccupiedFactors {
    pub fn from_cholesky(factors: &CholeskyFactors, orbitals: &Array2<f64>, occupied: &[usize]) -> Result<Self> {
        let (n_ao, n_mo) = orbitals.dim();
        ensure!(factors.number_of_aos == n_ao, "Cholesky factors and orbitals disagree on the AO count");
        let rank = factors.rank();
        let n_occ = occupied.len();
        let c_occ = Array2::from_shape_fn((n_ao, n_occ), |(mu, o)| orbitals[(mu, occupied[o])]);
        // Per vector: B^Q (AO, both triangles) -> C_occ^T B^Q C.
        let _blas = crate::numeric::blas_threads::SingleThreadedBlas::acquire();
        let per_vector: Vec<Array2<f64>> = (0..rank)
            .into_par_iter()
            .map(|q| {
                let mut b = Array2::<f64>::zeros((n_ao, n_ao));
                for mu in 0..n_ao {
                    for nu in 0..=mu {
                        let value = factors.vectors[(mu * (mu + 1) / 2 + nu, q)];
                        b[(mu, nu)] = value;
                        b[(nu, mu)] = value;
                    }
                }
                c_occ.t().dot(&b).dot(orbitals)
            })
            .collect();
        let mut values = vec![0.0; n_occ * n_mo * rank];
        for (q, block) in per_vector.iter().enumerate() {
            for o in 0..n_occ {
                for p in 0..n_mo {
                    values[(o * n_mo + p) * rank + q] = block[(o, p)];
                }
            }
        }
        let mut local = vec![None; n_mo];
        for (o, &orbital) in occupied.iter().enumerate() {
            local[orbital] = Some(o);
        }
        Ok(Self { rank, n_mo, local, values })
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    fn vector(&self, occupied: usize, other: usize) -> &[f64] {
        let o = self.local[occupied].expect("first index of a factor must be inactive or active");
        let start = (o * self.n_mo + other) * self.rank;
        &self.values[start..start + self.rank]
    }

    /// Chemist `(o p | o' p')` with `o`, `o'` inactive or active.
    #[inline]
    pub fn eri(&self, o: usize, p: usize, o2: usize, p2: usize) -> f64 {
        self.vector(o, p).iter().zip(self.vector(o2, p2)).map(|(a, b)| a * b).sum()
    }
}
