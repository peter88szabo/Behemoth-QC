//! Where CASSCF gets its two-electron integrals.
//!
//! Every two-electron quantity CASSCF uses comes from two operations on AO
//! densities:
//!
//! ```text
//! fock(h, D)          = h + J[D] - K[D]/2       inactive and active Fock, core energy
//! coulomb_batch({D})  = { J[D^d] }              (n v|w x), hence the active-space integrals
//! ```
//!
//! (`J[D]_mn = sum (mn|ls) D_ls`, `K[D]_mn = sum (ml|ns) D_ls`, `D` symmetric
//! and spin-summed.) So the integrals are a trait with those two methods: the
//! exact packed four-index integrals implement it with the code CASSCF always
//! used, and three-index factors (pivoted Cholesky now, RI with the same
//! layout) implement it in [`super::integral_source_factors`]. The unfused
//! CASCI transform still needs the four-index array itself, hence
//! [`CasscfIntegralSource::packed`].

use anyhow::Result;
use ndarray::Array2;

use crate::hamiltonian::hartree_fock::build_fock_matrix_with_exact_exchange_fraction;
use crate::molecule_integrals::PackedAoEri;

pub trait CasscfIntegralSource: Sync {
    fn number_of_aos(&self) -> usize;
    /// `h + J[D] - K[D]/2` for a symmetric spin-summed AO density.
    fn fock(&self, core_hamiltonian: &Array2<f64>, density: &Array2<f64>) -> Result<Array2<f64>>;
    /// `J[D^d]` for several symmetric AO densities.
    fn coulomb_batch(&self, densities: &[Array2<f64>]) -> Result<Vec<Array2<f64>>>;
    /// The packed four-index integrals, if this source holds them.
    fn packed(&self) -> Option<&PackedAoEri> {
        None
    }
    /// For the output: what the integrals are.
    fn describe(&self) -> String;
}

impl CasscfIntegralSource for PackedAoEri {
    fn number_of_aos(&self) -> usize {
        PackedAoEri::number_of_aos(self)
    }
    fn fock(&self, core_hamiltonian: &Array2<f64>, density: &Array2<f64>) -> Result<Array2<f64>> {
        build_fock_matrix_with_exact_exchange_fraction(core_hamiltonian, density, self, 1.0)
    }
    fn coulomb_batch(&self, densities: &[Array2<f64>]) -> Result<Vec<Array2<f64>>> {
        super::packed_contraction::coulomb_batch(densities, self)
    }
    fn packed(&self) -> Option<&PackedAoEri> {
        Some(self)
    }
    fn describe(&self) -> String {
        "exact four-index AO integrals".to_string()
    }
}
