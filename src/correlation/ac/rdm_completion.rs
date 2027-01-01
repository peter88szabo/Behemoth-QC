//! Full-space reduced density matrices of a CAS product reference, by formula.
//!
//! A CASSCF/CASCI wavefunction is an antisymmetrised product of a closed-shell
//! inactive determinant and a correlated active function, with the virtual
//! orbitals empty. Its densities over **all** orbitals therefore follow exactly
//! from the active ones (guide eq. 2.4, written here in Behemoth's spin-summed
//! convention, natural orbitals):
//!
//! ```text
//! gamma_pq       = delta_pq g_p                    (g_p = 2 n_p: 2 inactive, 0 virtual)
//! Gamma_pqrs     = Gamma^active_pqrs               if p, q, r, s are all active
//!                = gamma_pq gamma_rs - 1/2 gamma_ps gamma_rq     otherwise
//! ```
//!
//! The second line is not an approximation: an inactive index can only be
//! "paired" with itself (direct or exchange) because the inactive determinant
//! is closed shell, and any virtual index gives zero. Two checks of this in
//! the tests: the brute-force densities of the embedded determinant expansion,
//! and the reference energy rebuilt from them.
//!
//! The accessor never allocates the four-index full-space array; the dense
//! [`CompletedRdms::dense_two_particle`] exists for the small-system oracle
//! path only.

use ndarray::{Array2, Array4};

use super::reference::AcReference;

/// Read-only view of the full-space 1- and 2-RDM of an [`AcReference`].
pub struct CompletedRdms<'a> {
    reference: &'a AcReference,
    /// `Some(k)` when MO `p` is the `k`-th active orbital.
    active_position: Vec<Option<usize>>,
}

impl<'a> CompletedRdms<'a> {
    pub fn new(reference: &'a AcReference) -> Self {
        let mut active_position = vec![None; reference.number_of_orbitals()];
        for (k, &t) in reference.active.iter().enumerate() {
            active_position[t] = Some(k);
        }
        Self { reference, active_position }
    }

    /// Spin-summed `gamma_pq` (diagonal in the natural-orbital basis).
    #[inline]
    pub fn gamma(&self, p: usize, q: usize) -> f64 {
        if p == q {
            self.reference.density_occupation(p)
        } else {
            0.0
        }
    }

    /// Spin-summed `Gamma_pqrs = <E_pq E_rs> - delta_qr gamma_ps`.
    #[inline]
    pub fn gamma2(&self, p: usize, q: usize, r: usize, s: usize) -> f64 {
        if let (Some(a), Some(b), Some(c), Some(d)) = (
            self.active_position[p],
            self.active_position[q],
            self.active_position[r],
            self.active_position[s],
        ) {
            return self.reference.active_two_rdm[(a, b, c, d)];
        }
        // mean field outside the active block: exchange 1/2 spin-summed, 1 per spin orbital
        let exchange = self.reference.convention.exchange_factor();
        self.gamma(p, q) * self.gamma(r, s) - exchange * self.gamma(p, s) * self.gamma(r, q)
    }

    /// The full `n x n` one-particle density (small systems / tests).
    pub fn dense_one_particle(&self) -> Array2<f64> {
        let n = self.reference.number_of_orbitals();
        Array2::from_shape_fn((n, n), |(p, q)| self.gamma(p, q))
    }

    /// The full `n^4` two-particle density (small systems / tests only).
    pub fn dense_two_particle(&self) -> Array4<f64> {
        let n = self.reference.number_of_orbitals();
        Array4::from_shape_fn((n, n, n, n), |(p, q, r, s)| self.gamma2(p, q, r, s))
    }
}
