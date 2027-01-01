//! pCCD response density matrices, stored block-sparse.
//!
//! # Two matrices, not an `N^4` tensor
//!
//! QuAcK allocates `rdm2(N,N,N,N)` and writes twelve index patterns into it --
//! `O(N^2)` nonzeros in an `N^4` array, 267 MB at 76 orbitals for 5776 useful
//! numbers. Every one of those patterns is `pqpq` or `ppqq`, so the whole
//! two-particle density is two `N x N` matrices. That is how PyBEST stores it,
//! and it is what makes the orbital gradient a handful of GEMMs instead of a
//! five-deep loop.
//!
//! ```text
//! gamma(p)          one-particle, diagonal
//! Gamma_pqpq(p,q)   the "exchange-like" pattern
//! Gamma_ppqq(p,q)   the "pair-hopping" pattern
//! ```
//!
//! The one-particle density being *diagonal* is a property of pCCD, not an
//! approximation: the pair ansatz cannot mix orbitals within a spin channel.
//!
//! # The write-order trap QuAcK relies on
//!
//! In `pCCD_rdm.f90` the element `rdm2(i,i,i,i)` is written three times -- by
//! the `iijj` block at `i=j`, by the `ijij` block at `i=j`, and finally by an
//! explicit `iiii` block. Fortran's last write wins, so the surviving value is
//! the third one. A block-sparse representation has no write order to lean on,
//! so the diagonals are set explicitly here: `Gamma_ppqq(i,i) = 0` and
//! `Gamma_pqpq(i,i) = gamma(i)`, which is the convention the gradient wants.

use ndarray::{Array2, Axis};

/// Response density matrices in the per-spin (alpha) convention PyBEST uses.
#[derive(Clone, Debug)]
pub(super) struct PccdDensityMatrices {
    /// Diagonal one-particle density, length `N`.
    pub one_particle: Vec<f64>,
    /// `Gamma_pqpq`, shape `(N, N)`.
    pub pqpq: Array2<f64>,
    /// `Gamma_ppqq`, shape `(N, N)`.
    pub ppqq: Array2<f64>,
}

/// Builds the response density matrices from converged `t` and `z`.
pub(super) fn response_density_matrices(
    amplitudes: &Array2<f64>,
    multipliers: &Array2<f64>,
    occupied: usize,
) -> PccdDensityMatrices {
    let virtuals = amplitudes.ncols();
    let orbitals = occupied + virtuals;

    // x_oo(i,j) = sum_a t(i,a) z(j,a); x_vv(a,b) = sum_i z(i,a) t(i,b);
    // x_ov = t x_vv.
    let x_oo = amplitudes.dot(&multipliers.t());
    let x_vv = multipliers.t().dot(amplitudes);
    let x_ov = amplitudes.dot(&x_vv);
    let pair = multipliers * amplitudes; // z o t

    // gamma(i) = 1 - x_oo(i,i), gamma(a) = x_vv(a,a)
    let mut one_particle = vec![0.0; orbitals];
    for i in 0..occupied {
        one_particle[i] = 1.0 - x_oo[(i, i)];
    }
    for a in 0..virtuals {
        one_particle[occupied + a] = x_vv[(a, a)];
    }

    let mut pqpq = Array2::<f64>::zeros((orbitals, orbitals));
    for i in 0..occupied {
        for j in 0..occupied {
            pqpq[(i, j)] = if i == j {
                1.0 - x_oo[(i, i)]
            } else {
                1.0 - x_oo[(i, i)] - x_oo[(j, j)]
            };
        }
        for a in 0..virtuals {
            let value = x_vv[(a, a)] - pair[(i, a)];
            pqpq[(i, occupied + a)] = value;
            pqpq[(occupied + a, i)] = value;
        }
    }
    // The virtual-virtual block of Gamma_pqpq vanishes in pCCD: two different
    // virtual pairs are never both occupied.

    let mut ppqq = Array2::<f64>::zeros((orbitals, orbitals));
    for i in 0..occupied {
        for j in 0..occupied {
            ppqq[(i, j)] = if i == j { 0.0 } else { x_oo[(i, j)] };
        }
    }
    for a in 0..virtuals {
        for b in 0..virtuals {
            ppqq[(occupied + a, occupied + b)] = x_vv[(a, b)];
        }
        for i in 0..occupied {
            ppqq[(occupied + a, i)] = multipliers[(i, a)];
            ppqq[(i, occupied + a)] = amplitudes[(i, a)] + x_ov[(i, a)]
                - 2.0 * amplitudes[(i, a)] * (x_oo[(i, i)] + x_vv[(a, a)])
                + 2.0 * amplitudes[(i, a)] * pair[(i, a)];
        }
    }

    PccdDensityMatrices {
        one_particle,
        pqpq,
        ppqq,
    }
}

impl PccdDensityMatrices {
    /// `(Gamma_ppqq + Gamma_ppqq^T) / 2 - Gamma_pqpq`.
    ///
    /// The combination the gradient and the Hessian both contract; forming it
    /// once removes a pass over `N^3` integrals.
    pub(super) fn averaged(&self) -> Array2<f64> {
        let symmetric = (&self.ppqq + &self.ppqq.t()) * 0.5;
        symmetric - &self.pqpq
    }

    /// Trace of the one-particle density, which must be the electron pair count.
    pub(super) fn pair_trace(&self) -> f64 {
        self.one_particle.iter().sum()
    }

    /// Sum of `Gamma_pqpq` over both indices, a cheap structural check.
    pub(super) fn pqpq_trace(&self) -> f64 {
        self.pqpq.sum_axis(Axis(0)).sum()
    }
}
