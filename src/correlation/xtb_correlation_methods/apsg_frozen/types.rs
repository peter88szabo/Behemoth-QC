use ndarray::Array2;

use crate::properties::boys_approx::BoysApproxOptions;
use crate::properties::localization::PipekMezeyOptions;

#[derive(Debug, Clone, Copy)]
pub enum FrozenApsgLocalization {
    PipekMezey(PipekMezeyOptions),
    BoysApprox(BoysApproxOptions),
}

impl Default for FrozenApsgLocalization {
    fn default() -> Self {
        Self::PipekMezey(PipekMezeyOptions::default())
    }
}

#[derive(Debug, Clone)]
pub struct FrozenApsgOptions {
    pub localization: FrozenApsgLocalization,
    pub occ_threshold: f64,
    pub virtual_threshold: f64,
    pub strong_angle_degrees: f64,
}

impl Default for FrozenApsgOptions {
    fn default() -> Self {
        Self {
            localization: FrozenApsgLocalization::default(),
            occ_threshold: 1.0e-8,
            virtual_threshold: 1.0e-8,
            strong_angle_degrees: 15.0,
        }
    }
}

pub struct FrozenApsgInput<'a> {
    pub overlap: &'a Array2<f64>,
    pub h0: &'a Array2<f64>,
    pub fock: &'a Array2<f64>,
    pub coefficients: &'a Array2<f64>,
    pub occupations: &'a [f64],
    pub mo_energies: &'a [f64],
    pub ao_to_atom: &'a [usize],
    pub atom_labels: &'a [String],
    pub gamma_atom: &'a Array2<f64>,
    pub atom_coords_bohr: Option<&'a [[f64; 3]]>,
    pub reference_energy: f64,
}

#[derive(Debug, Clone)]
pub struct FrozenApsgResult {
    pub reference_energy: f64,
    pub corrected_energy: f64,
    pub correlation_energy: f64,
    pub localization: FrozenApsgLocalizationResult,
    pub geminals: Vec<FrozenApsgGeminal>,
    pub n_paired_orbitals: usize,
    pub n_singly_occupied_orbitals: usize,
    pub n_virtual_orbitals: usize,
}

impl FrozenApsgResult {
    pub fn print_report(&self) {
        println!("{}", self.format_report());
    }

    pub fn format_report(&self) -> String {
        let mut out = String::new();
        out.push('\n');
        out.push_str(&format!(
            "Frozen-subspace APSG post-SCF correction ({} localized subspaces)\n",
            self.localization.method_name
        ));
        out.push_str(
            "No orbital migration is performed; each geminal is a fixed occupied/virtual pair.\n",
        );
        out.push_str(&format!(
            "E_ref        = {:>18.10} Ha\nE_corr(APSG) = {:>18.10} Ha\nE_total      = {:>18.10} Ha\n\n",
            self.reference_energy, self.correlation_energy, self.corrected_energy
        ));
        out.push_str(&format!(
            "{:<4} {:<12} {:<12} {:>10} {:>10} {:>12} {:>12} {:>10} {:>10} {:>10}\n",
            "I", "occ", "virt", "score", "theta", "n_occ", "n_virt", "Delta", "t", "E_corr"
        ));
        for g in &self.geminals {
            out.push_str(&format!(
                "{:<4} {:<12} {:<12} {:>10.4} {:>9.3}d {:>12.6} {:>12.6} {:>10.5} {:>10.5} {:>10.6}\n",
                g.index + 1,
                g.occupied_label,
                g.virtual_label,
                g.assignment_score,
                g.theta_degrees,
                g.natural_occupation_occupied,
                g.natural_occupation_virtual,
                g.delta,
                g.coupling,
                g.correlation_energy
            ));
        }
        out
    }
}

#[derive(Debug, Clone)]
pub struct FrozenApsgLocalizationResult {
    pub method_name: String,
    pub coefficients: Array2<f64>,
    pub rotation: Array2<f64>,
    pub objective_initial: f64,
    pub objective_final: f64,
    pub sweeps: usize,
    pub converged: bool,
}

#[derive(Debug, Clone)]
pub struct FrozenApsgGeminal {
    pub index: usize,
    pub occupied_orbital: usize,
    pub virtual_orbital: usize,
    pub occupied_label: String,
    pub virtual_label: String,
    pub assignment_score: f64,
    pub h11: f64,
    pub h22: f64,
    pub h12: f64,
    pub delta: f64,
    pub coupling: f64,
    pub theta_radians: f64,
    pub theta_degrees: f64,
    pub d1: f64,
    pub d2: f64,
    pub natural_occupation_occupied: f64,
    pub natural_occupation_virtual: f64,
    pub geminal_energy: f64,
    pub reference_geminal_energy: f64,
    pub correlation_energy: f64,
    pub strong_static_correlation: bool,
}
