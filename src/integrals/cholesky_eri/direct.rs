//! Pivoted Cholesky vectors straight from the integral engine: the two-step
//! decomposition with columns computed on the fly from shell quartets
//! ([`crate::molecule_integrals::SphericalEriColumns`]), so the packed
//! four-index array is never built. Same factors and error bound as
//! decomposing the stored integrals.

use anyhow::{ensure, Result};

use super::factors::CholeskyFactors;
use super::two_step::cholesky_two_step;
use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfOptions};
use crate::molecule::Molecule;
use crate::molecule_integrals::SphericalEriColumns;

/// Cholesky vectors of the AO integrals of `molecule` in the basis and with
/// the screening `options` describe, to `threshold`.
pub fn cholesky_direct(molecule: &mut Molecule, options: &RhfOptions, threshold: f64) -> Result<CholeskyFactors> {
    ensure!(
        options.basis_representation == RhfBasisRepresentation::Spherical,
        "integral-direct Cholesky vectors are implemented for spherical bases; this calculation is Cartesian"
    );
    let prepared = molecule.prepare_hybrid_obara_saika_integrals(options.eri_screening_tolerance, options.eri_shell_screening);
    let columns = SphericalEriColumns::new(&prepared);
    cholesky_two_step(&columns, threshold)
}
