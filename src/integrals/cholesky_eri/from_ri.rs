//! Three-index factors from density fitting instead of a Cholesky
//! decomposition: `B[mn, P] = sum_Q (mn|Q) [V^-1/2]_QP` (Hattig, Hellweg and
//! Kohn, Mol. Phys. 104, 627 (2006), Eqs. 2-4), whitened with the RI code's
//! Coulomb-metric factor.
//!
//! Same layout as the Cholesky vectors (canonical AO pair x rank), so every
//! consumer of [`CholeskyFactors`] -- the CASSCF integral source and the
//! NEVPT2 occupied factors -- takes them unchanged. Built from three-centre
//! integrals only: no four-index array exists at any point.

use anyhow::{ensure, Result};
use ndarray::Array2;

use super::factors::CholeskyFactors;
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::integrals::ri_auxiliary_basis::RiAuxiliaryBasis;
use crate::integrals::ri_metric::CoulombMetricFactor;
use crate::integrals::ri_three_center::build_ri_coulomb_integrals;
use crate::molecule::Molecule;

/// Whitened RI factors in the Coulomb/exchange-fitting basis `auxiliary_basis`
/// (a JKFIT set: CASSCF needs exchange as well as Coulomb).
pub fn ri_factors(
    molecule: &Molecule,
    auxiliary_basis: &str,
    representation: RhfBasisRepresentation,
) -> Result<CholeskyFactors> {
    let auxiliary = RiAuxiliaryBasis::load_coulomb_exchange(molecule, auxiliary_basis, representation)?;
    whitened_factors(molecule, auxiliary, representation)
}

/// Whitened RI factors in a correlation-fitting basis (an RIFIT set), for
/// methods whose integrals are all MO-pair Coulomb products: MP2, CCSD.
pub fn ri_correlation_factors(
    molecule: &Molecule,
    auxiliary_basis: &str,
    representation: RhfBasisRepresentation,
) -> Result<CholeskyFactors> {
    let auxiliary = RiAuxiliaryBasis::load_correlation(molecule, auxiliary_basis, representation)?;
    whitened_factors(molecule, auxiliary, representation)
}

fn whitened_factors(
    molecule: &Molecule,
    auxiliary: RiAuxiliaryBasis,
    representation: RhfBasisRepresentation,
) -> Result<CholeskyFactors> {
    let integrals = build_ri_coulomb_integrals(molecule, &auxiliary, representation)?;
    let metric = CoulombMetricFactor::factor(&integrals.metric)?;
    let rows = integrals.three_center.pair_matrix();
    let number_of_aos = integrals.three_center.number_of_aos();
    ensure!(rows.nrows() == number_of_aos * (number_of_aos + 1) / 2, "RI pair axis does not match the AO count");
    let mut vectors = Array2::<f64>::zeros((rows.nrows(), metric.rank()));
    metric.whiten_rows_into(rows, vectors.view_mut())?;
    Ok(CholeskyFactors {
        number_of_aos,
        vectors,
        threshold: 0.0,
        pivots: Vec::new(),
        auxiliary_basis: Some(auxiliary.name().to_string()),
    })
}
