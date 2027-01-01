//! Cholesky vectors of the AO electron-repulsion integrals.
//!
//! ```text
//! (mu nu | lambda sigma)  ~=  sum_Q  B[mu nu, Q] B[lambda sigma, Q]
//! ```
//!
//! over canonical AO pairs `mu >= nu` (the same pair index as
//! [`crate::molecule_integrals::PackedAoEri`]). The vectors come from an
//! incomplete pivoted Cholesky decomposition of the pair-pair ERI supermatrix
//! stopped when the largest remaining diagonal falls below `threshold`; by
//! Cauchy-Schwarz every reconstructed integral is then within `threshold` of
//! the exact one (Beebe and Linderberg 1977; Koch, Sanchez de Meras and
//! Pedersen 2003; the CFOUR review, Gauss et al., arXiv:2609.00306, Eqs. 1-3).
//!
//! The layout is the same "pair x rank" one the RI three-index factors use
//! after whitening, so a consumer of three-index factors does not need to know
//! which of the two produced them.

use ndarray::Array2;

/// Canonical AO-pair index, larger AO first.
#[inline]
pub fn ao_pair_index(mu: usize, nu: usize) -> usize {
    let (larger, smaller) = if mu >= nu { (mu, nu) } else { (nu, mu) };
    larger * (larger + 1) / 2 + smaller
}

#[derive(Debug, Clone)]
pub struct CholeskyFactors {
    pub number_of_aos: usize,
    /// `B[pair, Q]`, one row per canonical AO pair.
    pub vectors: Array2<f64>,
    /// The decomposition threshold on the remaining diagonal, Eh.
    pub threshold: f64,
    /// Pivot pairs in the order they were chosen (the "Cholesky basis").
    pub pivots: Vec<usize>,
    /// `Some(name)` when the vectors are whitened RI factors
    /// `(mn|P) V^-1/2` in that auxiliary basis rather than Cholesky vectors
    /// ([`super::from_ri`]); `threshold` and `pivots` are then unused.
    pub auxiliary_basis: Option<String>,
}

impl CholeskyFactors {
    pub fn rank(&self) -> usize {
        self.vectors.ncols()
    }

    pub fn number_of_pairs(&self) -> usize {
        self.number_of_aos * (self.number_of_aos + 1) / 2
    }

    /// `(mu nu | lambda sigma)` from the vectors.
    pub fn integral(&self, mu: usize, nu: usize, lambda: usize, sigma: usize) -> f64 {
        let left = self.vectors.row(ao_pair_index(mu, nu));
        let right = self.vectors.row(ao_pair_index(lambda, sigma));
        left.dot(&right)
    }

    /// `B` as a full `(Q, mu, nu)` tensor in the AO basis, both triangles.
    pub fn to_ao_tensor(&self) -> ndarray::Array3<f64> {
        let n = self.number_of_aos;
        let mut out = ndarray::Array3::<f64>::zeros((self.rank(), n, n));
        for mu in 0..n {
            for nu in 0..=mu {
                let row = self.vectors.row(ao_pair_index(mu, nu));
                for (q, &value) in row.iter().enumerate() {
                    out[(q, mu, nu)] = value;
                    out[(q, nu, mu)] = value;
                }
            }
        }
        out
    }
}
