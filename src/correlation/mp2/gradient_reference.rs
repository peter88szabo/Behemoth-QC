//! Common reference requirements of all conventional RHF-based MP2 gradients.

use crate::hamiltonian::hartree_fock::{HartreeFockTwoElectronMode, RhfResult};
use crate::integrals::ri_jk::GaussianBasisIdentity;
use crate::molecule::Molecule;
use anyhow::{ensure, Result};

/// Validate the determinant before transforming any integrals. The MP2
/// response and relaxed density come from the stored RHF orbitals, but
/// dS/dR, dh/dR and d(μν|λσ)/dR use the caller's molecule. A dimension
/// match alone would allow derivatives at a different geometry or in a
/// different Hamiltonian. This applies equally to frozen-core and RI-MP2,
/// where fitting the correlation leaves the RHF response conventional.
///
/// These contractions do not differentiate external charge potentials,
/// continuum reaction fields or uniform-field dipole integrals. Derivatives
/// for such references would omit terms from the relaxed one-body density.
pub(crate) fn validate_gradient_reference(
    molecule: &Molecule,
    reference: &RhfResult,
) -> Result<()> {
    ensure!(
        reference.converged,
        "MP2 gradients require a converged RHF reference"
    );
    ensure!(
        reference.reference_identity
            == GaussianBasisIdentity::for_scf(molecule, reference.basis_representation),
        "MP2 gradient geometry, basis, charge, multiplicity, AO representation or external field differs from the RHF reference"
    );
    ensure!(
        reference.embedding.is_none()
            && molecule.method.coulomb_embedding.is_none()
            && molecule.method.polarizable_continuum.is_none()
            && molecule.method.elec_field == [0.0; 3],
        "MP2 gradients do not support embedded or uniform electric field references"
    );
    ensure!(
        matches!(
            reference.two_electron_mode,
            HartreeFockTwoElectronMode::Exact
        ) && reference.has_packed_ao_eris(),
        "MP2 gradients require a conventional RHF reference with retained packed AO ERIs"
    );
    let (nao, nmo) = reference.molecular_orbitals.dim();
    let occupied = reference.occupied_orbitals;
    ensure!(
        molecule.multi == 1
            && occupied > 0
            && occupied < nmo
            && occupied.checked_mul(2) == Some(molecule.electron_count()?),
        "MP2 gradients require a closed-shell RHF reference with occupied and virtual orbitals"
    );
    ensure!(
        nmo <= nao
            && reference.orbital_energies.len() == nmo
            && reference.density.dim() == (nao, nao)
            && reference.overlap.dim() == (nao, nao)
            && reference.fock.dim() == (nao, nao)
            && reference
                .packed_ao_electron_repulsion_integrals
                .as_ref()
                .is_some_and(|eri| eri.number_of_aos() == nao),
        "MP2 gradient RHF orbital, matrix and retained ERI dimensions do not match"
    );
    Ok(())
}
