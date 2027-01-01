//! Integrals in the UNO basis (theory note, Sec. 7).
//!
//! MO indices: `0..n_g` are the geminal orbitals, `n_g..n_mo` the virtual
//! ones. Three-index factors `B[Q, p, q]` over all MOs give the Fock matrices;
//! dense blocks cover every two-electron integral the method uses:
//!
//! ```text
//! gggg  (pq|rs)   all four in G
//! vggg  (a p|q r) a in V
//! vgvg  (a p|b q) a, b in V
//! vvvv  (ab|cd)   all in V, only for the V2 partitioning
//! ```
//!
//! `(VV|GG)` is never needed (theory note, Sec. 7). Chemists' notation
//! `(pq|rs)` throughout; `dirac(p, q, r, s) = <pq|rs> = (pr|qs)`.

use anyhow::{bail, ensure, Result};
use ndarray::{s, Array2, Array3, Array4};

use crate::integrals::cholesky_eri::CholeskyFactors;
use crate::numeric::linalg::LinAlg;

pub(crate) struct MoIntegrals {
    pub n_mo: usize,
    pub n_g: usize,
    /// One-electron Hamiltonian in the MO basis (with any field/embedding).
    pub h: Array2<f64>,
    /// `B[Q, p, q]`.
    factors: Array3<f64>,
    gggg: Array4<f64>,
    vggg: Array4<f64>,
    vgvg: Array4<f64>,
    vvvv: Option<Array4<f64>>,
}

impl MoIntegrals {
    /// Transforms AO factors and the AO one-electron Hamiltonian with the
    /// MO coefficients (geminal orbitals first, then virtual).
    pub fn new(
        factors_ao: &CholeskyFactors,
        h_ao: &Array2<f64>,
        coefficients: &Array2<f64>,
        n_g: usize,
        with_vvvv: bool,
        linalg: &LinAlg,
    ) -> Result<Self> {
        let n_ao = coefficients.nrows();
        let n_mo = coefficients.ncols();
        ensure!(
            factors_ao.number_of_aos == n_ao,
            "integral factors have {} AOs, the orbitals {}",
            factors_ao.number_of_aos,
            n_ao
        );
        let rank = factors_ao.rank();
        let ao = factors_ao.to_ao_tensor();
        let ct = coefficients.t().to_owned();
        let mut factors = Array3::<f64>::zeros((rank, n_mo, n_mo));
        for q in 0..rank {
            let slice = ao.slice(s![q, .., ..]).to_owned();
            let half = linalg.matmul(&slice, coefficients);
            factors.slice_mut(s![q, .., ..]).assign(&linalg.matmul(&ct, &half));
        }
        drop(ao);
        let h = linalg.matmul(&linalg.matmul(&ct, h_ao), coefficients);

        let n_v = n_mo - n_g;
        let block = |p0: usize, p1: usize, q0: usize, q1: usize| -> Array2<f64> {
            let np = p1 - p0;
            let nq = q1 - q0;
            let mut out = Array2::<f64>::zeros((rank, np * nq));
            for q in 0..rank {
                for (a, p) in (p0..p1).enumerate() {
                    for (b, r) in (q0..q1).enumerate() {
                        out[(q, a * nq + b)] = factors[(q, p, r)];
                    }
                }
            }
            out
        };
        let b_gg = block(0, n_g, 0, n_g);
        let b_vg = block(n_g, n_mo, 0, n_g);
        let gggg = linalg
            .matmul(&b_gg.t().to_owned(), &b_gg)
            .into_shape((n_g, n_g, n_g, n_g))?;
        let vggg = linalg
            .matmul(&b_vg.t().to_owned(), &b_gg)
            .into_shape((n_v, n_g, n_g, n_g))?;
        let vgvg = linalg
            .matmul(&b_vg.t().to_owned(), &b_vg)
            .into_shape((n_v, n_g, n_v, n_g))?;
        let vvvv = if with_vvvv {
            let b_vv = block(n_g, n_mo, n_g, n_mo);
            Some(
                linalg
                    .matmul(&b_vv.t().to_owned(), &b_vv)
                    .into_shape((n_v, n_v, n_v, n_v))?,
            )
        } else {
            None
        };
        Ok(Self {
            n_mo,
            n_g,
            h,
            factors,
            gggg,
            vggg,
            vgvg,
            vvvv,
        })
    }

    pub fn n_v(&self) -> usize {
        self.n_mo - self.n_g
    }

    #[inline]
    fn is_v(&self, p: usize) -> bool {
        p >= self.n_g
    }

    /// `(pq|rs)`. Panics for the classes the method never needs.
    pub fn chem(&self, p: usize, q: usize, r: usize, s: usize) -> f64 {
        let g = self.n_g;
        let nv = [self.is_v(p), self.is_v(q), self.is_v(r), self.is_v(s)];
        match nv.iter().filter(|&&x| x).count() {
            0 => self.gggg[(p, q, r, s)],
            1 => {
                // Move the virtual index to the first position.
                let (a, x, y, z) = if nv[0] {
                    (p, q, r, s)
                } else if nv[1] {
                    (q, p, r, s)
                } else if nv[2] {
                    (r, s, p, q)
                } else {
                    (s, r, p, q)
                };
                self.vggg[(a - g, x, y, z)]
            }
            2 => {
                let first = if nv[0] { (p, q) } else if nv[1] { (q, p) } else { (usize::MAX, 0) };
                let second = if nv[2] { (r, s) } else if nv[3] { (s, r) } else { (usize::MAX, 0) };
                assert!(
                    first.0 != usize::MAX && second.0 != usize::MAX,
                    "(VV|GG) integrals are not stored"
                );
                self.vgvg[(first.0 - g, first.1, second.0 - g, second.1)]
            }
            4 => self
                .vvvv
                .as_ref()
                .expect("(VV|VV) integrals were not built")[(p - g, q - g, r - g, s - g)],
            _ => panic!("(VV|VG) integrals are not stored"),
        }
    }

    /// `<pq|rs> = (pr|qs)`.
    #[inline]
    pub fn dirac(&self, p: usize, q: usize, r: usize, s: usize) -> f64 {
        self.chem(p, r, q, s)
    }

    /// `<pq||rs> = <pq|rs> - <pq|sr>`.
    #[inline]
    pub fn adirac(&self, p: usize, q: usize, r: usize, s: usize) -> f64 {
        self.dirac(p, q, r, s) - self.dirac(p, q, s, r)
    }

    /// Every `(pq|rs)` over all MOs (tests of small systems only).
    #[cfg(test)]
    pub fn full_chem(&self) -> Array4<f64> {
        let n = self.n_mo;
        let rank = self.factors.dim().0;
        let b = self
            .factors
            .clone()
            .into_shape((rank, n * n))
            .expect("factor reshape");
        b.t()
            .dot(&b)
            .into_shape((n, n, n, n))
            .expect("tensor reshape")
    }

    /// Fock matrices `F^sigma = h + J[D] - K[P^sigma]` over all MOs for
    /// densities that live in the geminal block (`n_g x n_g`).
    pub fn focks(
        &self,
        p_alpha: &Array2<f64>,
        p_beta: &Array2<f64>,
        linalg: &LinAlg,
    ) -> Result<(Array2<f64>, Array2<f64>)> {
        let g = self.n_g;
        if p_alpha.dim() != (g, g) || p_beta.dim() != (g, g) {
            bail!("geminal densities must be {g} x {g}");
        }
        let d = p_alpha + p_beta;
        let rank = self.factors.dim().0;
        let mut j = Array2::<f64>::zeros((self.n_mo, self.n_mo));
        let mut ka = Array2::<f64>::zeros((self.n_mo, self.n_mo));
        let mut kb = Array2::<f64>::zeros((self.n_mo, self.n_mo));
        for q in 0..rank {
            let bq = self.factors.slice(s![q, .., ..]);
            let bgg = bq.slice(s![..g, ..g]);
            let coulomb: f64 = (&bgg * &d).sum();
            j.scaled_add(coulomb, &bq);
            let left = bq.slice(s![.., ..g]).to_owned();
            let right = bq.slice(s![..g, ..]).to_owned();
            ka += &linalg.matmul(&linalg.matmul(&left, p_alpha), &right);
            kb += &linalg.matmul(&linalg.matmul(&left, p_beta), &right);
        }
        Ok((&self.h + &j - &ka, &self.h + &j - &kb))
    }
}
