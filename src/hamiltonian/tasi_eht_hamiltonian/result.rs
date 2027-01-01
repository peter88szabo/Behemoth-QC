//! The result record a TASI single point produces.

use ndarray::Array2;

#[derive(Debug, Clone)]
pub struct TasiEhtResult {
    pub overlap: Array2<f64>,
    pub hamiltonian: Array2<f64>,
    pub mo_energies: Vec<f64>,
    pub mo_coeffs: Array2<f64>, // rows = AOs, cols = MOs
    pub density: Array2<f64>,
    pub e_elec: f64,
    pub e_rep: f64,
    /// Classical full-Z/MM interaction (electronic coupling is already in e_elec).
    pub embedding_core_energy: f64,
    /// Full MM derivatives, including post-diagonalization dispersion response.
    /// Populated by energy_gradient when an embedding environment is present.
    pub point_charge_gradient: Option<Vec<[f64; 3]>>,
    pub e0: f64,
    pub e_disp: f64,
    pub e_tot: f64,
    pub nelec: usize,
    pub nocc: usize,
}
