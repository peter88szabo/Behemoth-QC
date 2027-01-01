//! Every integral a pCCD calculation needs, over the active orbital window.
//!
//! # Two matrices carry the whole amplitude problem
//!
//! The pair ansatz reaches only integrals that are diagonal in both pair
//! indices, and all of those live in two `N x N` matrices:
//!
//! ```text
//! gppqq(p,q) = <pp|qq> = (pq|pq)   pair hopping / exchange-like
//! gpqpq(p,q) = <pq|pq> = (pp|qq)   Coulomb-like
//! ```
//!
//! The five slices the residual consumes are sub-blocks of those two, so they
//! are derived rather than transformed separately -- `<ia|ai>` in particular is
//! `(ia|ai) = (ia|ia) = <ii|aa>`, i.e. the same array as `OOVV`.
//!
//! # The Fock matrix must be rebuilt, not carried
//!
//! QuAcK projects the *frozen* Hartree-Fock Fock matrix into whatever orbitals
//! are current, `eO(i) = (c^T F_HF c)_ii`. That is exact only while the
//! orbitals are the Hartree-Fock ones. Once orbital optimisation rotates them
//! the inactive Fock of the rotated determinant is a different matrix, and the
//! amplitude equations want that one -- `D(i,a)` appears explicitly in the
//! residual, not merely as a preconditioner. PyBEST rebuilds it
//! (`get_diag_fock_matrix`), and so does this:
//!
//! ```text
//! f_p = h_pp + sum_i [ 2 <pi|pi> - <pi|ip> ] = h_pp + sum_i lpqpq(p,i)
//! lpqpq(p,q) = 2 gpqpq(p,q) - gppqq(p,q)
//! ```
//!
//! On unrotated canonical orbitals this reproduces the Hartree-Fock orbital
//! energies exactly, so Stage 1 numbers are unchanged by the switch.

use anyhow::{ensure, Result};
use ndarray::Array2;

use super::integrals::PccdSlices;

/// One- and two-electron integrals over the active window, physicist notation.
#[derive(Clone, Debug)]
pub struct PccdIntegralSet {
    /// One-electron (core Hamiltonian) matrix `h(p,q)`, shape `(N, N)`.
    pub one_electron: Array2<f64>,
    /// `<pp|qq>`, shape `(N, N)`.
    pub gppqq: Array2<f64>,
    /// `<pq|pq>`, shape `(N, N)`.
    pub gpqpq: Array2<f64>,
    /// Active occupied orbital count; virtuals follow them.
    pub occupied: usize,
}

impl PccdIntegralSet {
    /// Total active orbital count.
    pub fn orbitals(&self) -> usize {
        self.gppqq.nrows()
    }

    /// Active virtual orbital count.
    pub fn virtual_orbitals(&self) -> usize {
        self.orbitals() - self.occupied
    }

    /// `L(p,q) = 2 <pq|pq> - <pp|qq>`, the closed-shell combination.
    pub fn lpqpq(&self) -> Array2<f64> {
        &self.gpqpq * 2.0 - &self.gppqq
    }

    /// Diagonal inactive Fock elements in the current orbitals.
    pub fn diagonal_fock(&self) -> Vec<f64> {
        let l = self.lpqpq();
        (0..self.orbitals())
            .map(|p| {
                self.one_electron[(p, p)]
                    + (0..self.occupied).map(|i| l[(p, i)]).sum::<f64>()
            })
            .collect()
    }

    /// Electronic energy of the closed-shell determinant built from these
    /// orbitals, excluding nuclear repulsion.
    ///
    /// ```text
    /// E = 2 sum_i h_ii + sum_ij [ 2 <ij|ij> - <ij|ji> ]
    ///   = 2 sum_i h_ii + sum_ij lpqpq(i,j)
    /// ```
    ///
    /// On converged Hartree-Fock orbitals this is the Hartree-Fock electronic
    /// energy; on rotated orbitals it is the energy of the rotated
    /// determinant, which is what an orbital-optimised total energy is built
    /// on.
    pub fn determinant_energy(&self) -> f64 {
        let l = self.lpqpq();
        let one_electron: f64 = (0..self.occupied)
            .map(|i| self.one_electron[(i, i)])
            .sum();
        let two_electron: f64 = (0..self.occupied)
            .flat_map(|i| (0..self.occupied).map(move |j| (i, j)))
            .map(|(i, j)| l[(i, j)])
            .sum();
        2.0 * one_electron + two_electron
    }

    /// Pair energy denominators `D(i,a) = f_a - f_i`.
    pub fn pair_denominators(&self) -> Array2<f64> {
        let fock = self.diagonal_fock();
        let occupied = self.occupied;
        Array2::from_shape_fn((occupied, self.virtual_orbitals()), |(i, a)| {
            fock[occupied + a] - fock[i]
        })
    }

    /// The five diagonal-pair slices the amplitude residual consumes.
    ///
    /// All are sub-blocks of [`Self::gppqq`] and [`Self::gpqpq`]. `<ia|ai>`
    /// equals `<ii|aa>` for real orbitals -- `(ia|ai)` and `(ia|ia)` are the
    /// same integral -- so it is the same array rather than a second transform.
    pub fn slices(&self) -> PccdSlices {
        let occupied = self.occupied;
        let virtuals = self.virtual_orbitals();

        let oooo = self.gppqq.slice(ndarray::s![..occupied, ..occupied]).to_owned();
        let oovv = self.gppqq.slice(ndarray::s![..occupied, occupied..]).to_owned();
        let ovov = self.gpqpq.slice(ndarray::s![..occupied, occupied..]).to_owned();
        let vvvv = self.gppqq.slice(ndarray::s![occupied.., occupied..]).to_owned();

        debug_assert_eq!(oovv.dim(), (occupied, virtuals));
        PccdSlices {
            ovvo: oovv.clone(),
            oooo,
            oovv,
            ovov,
            vvvv,
        }
    }

    /// Checks the internal consistency the physics requires.
    pub fn validate(&self) -> Result<()> {
        let orbitals = self.orbitals();
        ensure!(
            self.one_electron.dim() == (orbitals, orbitals)
                && self.gpqpq.dim() == (orbitals, orbitals),
            "the pCCD integral set has inconsistent shapes: h {:?}, gppqq {:?}, gpqpq {:?}",
            self.one_electron.dim(),
            self.gppqq.dim(),
            self.gpqpq.dim()
        );
        ensure!(
            self.occupied > 0 && self.occupied < orbitals,
            "the pCCD active window is {} occupied of {orbitals} orbitals",
            self.occupied
        );
        Ok(())
    }
}
