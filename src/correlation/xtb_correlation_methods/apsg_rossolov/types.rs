use ndarray::Array2;

use crate::properties::boys_approx::BoysApproxOptions;
use crate::properties::localization::PipekMezeyOptions;

#[derive(Debug, Clone, Copy)]
pub enum RassolovSsgLocalization {
    PipekMezey(PipekMezeyOptions),
    BoysApprox(BoysApproxOptions),
}

impl Default for RassolovSsgLocalization {
    fn default() -> Self {
        Self::BoysApprox(BoysApproxOptions::default())
    }
}

#[derive(Debug, Clone)]
pub struct RassolovSsgOptions {
    pub localization: RassolovSsgLocalization,
    pub occ_threshold: f64,
    pub virtual_threshold: f64,
    pub max_migration_sweeps: usize,
    pub migration_threshold: f64,
    pub max_subspace_size: usize,
    pub strong_secondary_coefficient: f64,
    pub enable_self_consistency: bool,
    pub enable_orbital_optimization: bool,
}

impl Default for RassolovSsgOptions {
    fn default() -> Self {
        Self {
            localization: RassolovSsgLocalization::default(),
            occ_threshold: 1.0e-8,
            virtual_threshold: 1.0e-8,
            max_migration_sweeps: 20,
            migration_threshold: 1.0e-8,
            max_subspace_size: 4,
            strong_secondary_coefficient: 0.05,
            enable_self_consistency: false,
            enable_orbital_optimization: false,
        }
    }
}

pub struct RassolovSsgInput<'a> {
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
pub(crate) struct OrbitalPool {
    pub(crate) coefficients: Array2<f64>,
    pub(crate) original_indices: Vec<usize>,
    pub(crate) labels: Vec<String>,
    pub(crate) populations: Vec<Vec<f64>>,
    pub(crate) energies: Vec<f64>,
    pub(crate) is_parent: Vec<bool>,
}

#[derive(Debug, Clone)]
pub(crate) struct LocalizationSummary {
    pub(crate) method_name: String,
    pub(crate) objective_initial: f64,
    pub(crate) objective_final: f64,
    pub(crate) sweeps: usize,
    pub(crate) converged: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct WorkingSubspace {
    pub(crate) parent_pool_index: usize,
    pub(crate) orbitals: Vec<usize>,
}

#[derive(Debug, Clone)]
pub(crate) struct SolvedSubspace {
    pub(crate) hamiltonian: Array2<f64>,
    pub(crate) coefficients: Vec<f64>,
    pub(crate) energy: f64,
    pub(crate) reference_energy: f64,
    pub(crate) correction: f64,
    pub(crate) largest_transition_norm: f64,
}

#[derive(Debug, Clone)]
pub struct RassolovSsgResult {
    pub reference_energy: f64,
    pub corrected_energy: f64,
    pub correlation_energy: f64,
    pub localization_method: String,
    pub localization_objective_initial: f64,
    pub localization_objective_final: f64,
    pub localization_sweeps: usize,
    pub localization_converged: bool,
    pub migration_sweeps: usize,
    pub migrations: Vec<RassolovMigrationEvent>,
    pub geminals: Vec<RassolovSsgGeminal>,
    pub n_paired_orbitals: usize,
    pub n_singly_occupied_orbitals: usize,
    pub n_virtual_orbitals: usize,
    pub self_consistent_density: bool,
    pub orbital_optimized: bool,
}

impl RassolovSsgResult {
    pub fn print_report(&self) {
        println!("{}", self.format_report());
    }

    pub fn format_report(&self) -> String {
        let mut out = String::new();
        out.push('\n');
        out.push_str("Full APSG (Rassolov-type SSG-xTB correction)\n");
        out.push_str("Fixed localized orbitals; geminal coefficients and Arai subspace migration are optimized.\n");
        out.push_str("No SSG-density feedback or orbital-rotation optimization is active in this implementation stage.\n");
        out.push_str(&format!(
            "Localization = {} (initial {:.8}, final {:.8}, sweeps {}, converged {})\n",
            self.localization_method,
            self.localization_objective_initial,
            self.localization_objective_final,
            self.localization_sweeps,
            self.localization_converged
        ));
        out.push_str(&format!(
            "E_ref        = {:>18.10} Ha\nE_corr(APSG)  = {:>18.10} Ha\nE_total      = {:>18.10} Ha\n\n",
            self.reference_energy, self.correlation_energy, self.corrected_energy
        ));
        out.push_str(&format!(
            "Subspace migration sweeps: {}, accepted migrations: {}\n\n",
            self.migration_sweeps,
            self.migrations.len()
        ));
        if !self.migrations.is_empty() {
            out.push_str(&format!(
                "{:<6} {:<14} {:>8} {:>8} {:>14}\n",
                "event", "orbital", "from", "to", "dE"
            ));
            for (i, event) in self.migrations.iter().enumerate() {
                out.push_str(&format!(
                    "{:<6} {:<14} {:>8} {:>8} {:>14.8}\n",
                    i + 1,
                    event.orbital_label,
                    event.from_geminal + 1,
                    event.to_geminal + 1,
                    event.energy_change
                ));
            }
            out.push('\n');
        }
        out.push_str(&format!(
            "{:<4} {:<14} {:>6} {:>12} {:>12} {:>12} {:<28}\n",
            "I", "parent", "size", "E_pair", "E_ref_pair", "E_corr", "dominant D^2"
        ));
        for geminal in &self.geminals {
            let coeffs = geminal
                .subspace
                .orbital_labels
                .iter()
                .zip(geminal.coefficients.iter())
                .map(|(label, d)| format!("{label}:{:.3}", d * d))
                .take(4)
                .collect::<Vec<_>>()
                .join(" ");
            out.push_str(&format!(
                "{:<4} {:<14} {:>6} {:>12.6} {:>12.6} {:>12.6} {:<28}\n",
                geminal.index + 1,
                geminal.parent_label,
                geminal.subspace.orbital_indices.len(),
                geminal.pair_energy,
                geminal.reference_pair_energy,
                geminal.correction_energy,
                coeffs
            ));
        }
        out
    }
}

#[derive(Debug, Clone)]
pub struct RassolovMigrationEvent {
    pub sweep: usize,
    pub orbital_pool_index: usize,
    pub orbital_label: String,
    pub from_geminal: usize,
    pub to_geminal: usize,
    pub energy_before: f64,
    pub energy_after: f64,
    pub energy_change: f64,
}

#[derive(Debug, Clone)]
pub struct RassolovSsgGeminal {
    pub index: usize,
    pub parent_pool_index: usize,
    pub parent_label: String,
    pub subspace: RassolovSsgSubspace,
    pub hamiltonian: Array2<f64>,
    pub coefficients: Vec<f64>,
    pub pair_energy: f64,
    pub reference_pair_energy: f64,
    pub correction_energy: f64,
    pub largest_secondary_weight: f64,
    pub largest_transition_charge_norm: f64,
    pub strong_static_correlation: bool,
}

#[derive(Debug, Clone)]
pub struct RassolovSsgSubspace {
    pub orbital_indices: Vec<usize>,
    pub orbital_labels: Vec<String>,
}
