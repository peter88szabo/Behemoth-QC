//! The open-shell determinant a UCCSD starts from: UHF or ROHF.

use ndarray::Array2;

use crate::hamiltonian::hartree_fock::{RohfResult, UhfResult};

/// Report the determinant diagnostic before its spin information is discarded
/// in the conversion to common open-shell orbitals and Fock matrices.
pub fn uhf_triples_warning(uhf: &UhfResult) -> String {
    format!(
        "UCCSD(T) with a UHF reference can be affected by spin contamination. \
         Reference <S^2> = {:.6}, target = {:.6}, difference = {:+.6}. \
         Check the occupations and consider a matched high-spin ROHF calculation.",
        uhf.spin_squared,
        uhf.target_spin_squared,
        uhf.spin_squared - uhf.target_spin_squared,
    )
}

/// Orbitals, AO Fock matrices and occupations of both spins. An ROHF
/// reference has one orbital set and non-canonical Fock blocks (`f_ov != 0`
/// for the open shells), which the equations handle through the full Fock
/// matrix.
#[derive(Clone, Debug)]
pub struct OpenShellReference {
    /// "UHF" or "ROHF".
    pub label: &'static str,
    /// `[alpha, beta]` MO coefficients, AO x MO.
    pub coefficients: [Array2<f64>; 2],
    /// `[alpha, beta]` AO Fock matrices of the reference determinant.
    pub fock_ao: [Array2<f64>; 2],
    /// `[alpha, beta]` electrons.
    pub electrons: [usize; 2],
    pub total_energy: f64,
    pub converged: bool,
}

impl OpenShellReference {
    pub fn from_uhf(uhf: &UhfResult) -> Self {
        Self {
            label: "UHF",
            coefficients: [uhf.alpha_molecular_orbitals.clone(), uhf.beta_molecular_orbitals.clone()],
            fock_ao: [uhf.alpha_fock.clone(), uhf.beta_fock.clone()],
            electrons: [uhf.alpha_electrons, uhf.beta_electrons],
            total_energy: uhf.total_energy,
            converged: uhf.converged,
        }
    }

    pub fn from_rohf(rohf: &RohfResult) -> Self {
        Self {
            label: "ROHF",
            coefficients: [rohf.molecular_orbitals.clone(), rohf.molecular_orbitals.clone()],
            fock_ao: [rohf.alpha_fock.clone(), rohf.beta_fock.clone()],
            electrons: [rohf.alpha_electrons, rohf.beta_electrons],
            total_energy: rohf.total_energy,
            converged: rohf.converged,
        }
    }
}
