//! An open-shell (ROHF) reference in the record CASSCF and NEVPT2 read.
//!
//! CASSCF needs one set of spatial orbitals for both spins, so its starting
//! point is a restricted open-shell determinant: the doubly occupied orbitals
//! become inactive (or active), the singly occupied ones must be active, and
//! the ROHF determinant lies in the CAS space. Everything after that --
//! integrals, CI in the `M_s = S` sector, the spin-free densities, the
//! generalised Fock, canonicalisation, the stability check, NEVPT2 -- is the
//! same as for a closed shell; only the active-space resolution changes
//! ([`AbInitioCasciActiveSpace::with_open_shell_occupations`]).
//!
//! The ROHF solver aligns each block with the previous iteration's orbitals
//! (maximum overlap), so within the closed, open and virtual blocks its
//! orbitals are not canonical. The CASSCF active window cuts through those
//! blocks -- inactive closed orbitals next to active ones, active virtuals next
//! to discarded ones -- so they are canonicalised here with the Roothaan
//! diagonal blocks `(F_alpha + F_beta)/2`, as PySCF's ROHF orbitals are
//! (at convergence the off-diagonal blocks vanish). The ROHF determinant and
//! energy do not change. Without it NH2 quartet CASCI(5,4) at the ROHF orbitals
//! was 1.9 Eh above PySCF's (a poor active virtual), and CASSCF started on a
//! saddle point.
//!
//! The record is [`RhfResult`] because that is what the CASSCF machinery
//! reads; the fields a closed-shell SCF alone defines are filled with their
//! ROHF counterparts (`fock` = the Roothaan effective Fock, `orbital_energies`
//! the diagonal of `(F_alpha + F_beta)/2`, `occupied_orbitals` = the doubly occupied count).

use anyhow::Result;
use ndarray::Array4;

use super::canonicalise::diagonalise_block;

use crate::hamiltonian::hartree_fock::{RhfResult, RohfResult};
use crate::integrals::ri_jk::GaussianBasisIdentity;
use crate::molecule::Molecule;
use crate::molecule_integrals::PackedAoEri;

/// `molecule` is the one the ROHF ran on (it fixes the basis identity).
pub fn reference_from_rohf(molecule: &Molecule, rohf: &RohfResult, eris: Option<PackedAoEri>) -> Result<RhfResult> {
    let mut orbitals = rohf.molecular_orbitals.clone();
    let n_mo = orbitals.ncols();
    let average = |c: &ndarray::Array2<f64>| (c.t().dot(&rohf.alpha_fock).dot(c) + c.t().dot(&rohf.beta_fock).dot(c)) * 0.5;
    let fock = average(&orbitals);
    let (closed, open) = (rohf.closed_orbitals, rohf.open_orbitals);
    for block in [(0..closed).collect::<Vec<_>>(), (closed..closed + open).collect(), (closed + open..n_mo).collect()] {
        diagonalise_block(&mut orbitals, &fock, &block)?;
    }
    let fock = average(&orbitals);
    Ok(RhfResult {
        embedding: rohf.embedding.clone(),
        basis_representation: rohf.basis_representation,
        two_electron_mode: rohf.two_electron_mode.clone(),
        reference_identity: GaussianBasisIdentity::for_scf(molecule, rohf.basis_representation),
        converged: rohf.converged,
        total_energy: rohf.total_energy,
        electronic_energy: rohf.electronic_energy,
        nuclear_repulsion_energy: rohf.nuclear_repulsion_energy,
        occupied_orbitals: rohf.closed_orbitals,
        orbital_energies: (0..fock.nrows()).map(|p| fock[(p, p)]).collect(),
        molecular_orbitals: orbitals,
        density: rohf.density.clone(),
        fock: rohf.effective_fock.clone(),
        core_hamiltonian: rohf.core_hamiltonian.clone(),
        overlap: rohf.overlap.clone(),
        packed_ao_electron_repulsion_integrals: eris,
        ao_electron_repulsion_integrals: Array4::zeros((0, 0, 0, 0)),
        iterations: rohf.iterations,
        one_electron_integral_seconds: rohf.one_electron_integral_seconds,
        ao_eri_build_seconds: rohf.ao_eri_build_seconds,
        initial_guess_seconds: 0.0,
        scf_seconds: rohf.scf_seconds,
        fock_build_seconds: rohf.fock_build_seconds,
        fock_diagonalization_seconds: 0.0,
        scf_solver_seconds: 0.0,
        wall_time_seconds: rohf.wall_time_seconds,
        history: Vec::new(),
    })
}
