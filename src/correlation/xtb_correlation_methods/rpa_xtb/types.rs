use ndarray::Array2;

use crate::properties::localized_orbital_analysis::AoAngularKind;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RpaKernelModel {
    /// Existing sTDA-xTB-inspired model: Lowdin transition charges plus separate Gamma^J/Gamma^K kernels.
    LowdinJK,
    /// DFTB-like model: Mulliken transition charges plus one xTB atom gamma response kernel.
    MullikenGamma,
}

impl RpaKernelModel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::LowdinJK => "lowdin-jk",
            Self::MullikenGamma => "mulliken-gamma",
        }
    }

    pub fn default_response_kernel_scale(self) -> f64 {
        match self {
            Self::LowdinJK => 0.391,
            Self::MullikenGamma => 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RpaTransitionChargeDiagnostics {
    pub max_occ_virtual_sum_abs: f64,
    pub max_orbital_norm_deviation: f64,
    pub gamma_symmetry_error: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RpaAtomicHardnessSource {
    /// Use the atom-specific xTB gamma diagonal from the current Behemoth wavefunction.
    Specific,
    /// Use the global xtb4stda Ghosh-Islam atomic hardness table.
    Global,
}

impl RpaAtomicHardnessSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Specific => "specific",
            Self::Global => "global",
        }
    }
}

#[derive(Debug, Clone)]
pub struct RpaXtbOptions {
    pub occ_threshold: f64,
    pub virtual_threshold: f64,
    pub active_energy_window_ev: f64,
    pub exchange_fraction: f64,
    pub response_kernel_scale: f64,
    pub atomic_hardness_source: RpaAtomicHardnessSource,
    pub kernel_model: RpaKernelModel,
    pub use_multipole_kernel: bool,
    pub multipole_lmax: usize,
    pub multipole_lambda_dipole: f64,
    pub multipole_lambda_quadrupole: f64,
    pub multipole_distance_floor_bohr: f64,
    pub multipole_exchange_eta: f64,
    pub multipole_exchange_alpha_inv_angstrom: f64,
    pub delta_k_max_ev: f64,
    pub delta_k_sigma_ev: f64,
    pub apply_delta_k_correction: bool,
    pub rpa_stability_threshold: f64,
    pub energy_scale: f64,
}

impl Default for RpaXtbOptions {
    fn default() -> Self {
        Self {
            occ_threshold: 1.0e-8,
            virtual_threshold: 1.0e-8,
            active_energy_window_ev: 10.0,
            exchange_fraction: 0.5,
            response_kernel_scale: f64::NAN,
            atomic_hardness_source: RpaAtomicHardnessSource::Specific,
            kernel_model: RpaKernelModel::LowdinJK,
            use_multipole_kernel: false,
            multipole_lmax: 1,
            multipole_lambda_dipole: 1.0,
            multipole_lambda_quadrupole: 1.0,
            multipole_distance_floor_bohr: 1.0e-4,
            multipole_exchange_eta: 0.0,
            multipole_exchange_alpha_inv_angstrom: 2.0,
            delta_k_max_ev: 0.5,
            delta_k_sigma_ev: 0.1,
            apply_delta_k_correction: true,
            rpa_stability_threshold: 1.0e-10,
            energy_scale: 1.0,
        }
    }
}

impl RpaXtbOptions {
    pub fn resolve_kernel_defaults(mut self) -> Self {
        if self.response_kernel_scale.is_nan() {
            self.response_kernel_scale = self.kernel_model.default_response_kernel_scale();
        }
        self
    }
}

pub struct RpaXtbInput<'a> {
    pub overlap: &'a Array2<f64>,
    pub coefficients: &'a Array2<f64>,
    pub occupations: &'a [f64],
    pub mo_energies: &'a [f64],
    pub ao_to_atom: &'a [usize],
    pub atom_labels: &'a [String],
    pub gamma_j: &'a Array2<f64>,
    pub gamma_k: &'a Array2<f64>,
    pub atom_coords_bohr: Option<&'a [[f64; 3]]>,
    pub atom_multipoles: Option<&'a [Vec<Array2<f64>>]>,
    pub ao_kinds: Option<&'a [AoAngularKind]>,
    pub reference_energy: f64,
}

#[derive(Debug, Clone)]
pub struct RpaConfiguration {
    pub occupied: usize,
    pub virtual_orbital: usize,
    pub energy_gap: f64,
}

#[derive(Debug, Clone)]
pub struct RpaRootContribution {
    pub occupied: usize,
    pub virtual_orbital: usize,
    pub raw_weight: f64,
    pub normalized_weight: f64,
}

#[derive(Debug, Clone)]
pub struct RpaXtbStability {
    pub min_tda_eigenvalue: f64,
    pub min_a_minus_b_eigenvalue: f64,
    pub min_casida_eigenvalue: f64,
}

#[derive(Debug, Clone)]
pub struct TdaXtbResult {
    pub reference_energy: f64,
    pub n_occupied: usize,
    pub n_virtual: usize,
    pub n_singly_occupied: usize,
    pub n_configurations: usize,
    pub active_energy_window_ev: f64,
    pub exchange_fraction: f64,
    pub response_kernel_scale: f64,
    pub atomic_hardness_source: RpaAtomicHardnessSource,
    pub kernel_model: RpaKernelModel,
    pub use_multipole_kernel: bool,
    pub multipole_lmax: usize,
    pub multipole_exchange_eta: f64,
    pub charge_diagnostics: RpaTransitionChargeDiagnostics,
    pub tda_energies: Vec<f64>,
    pub tda_eigenvectors: Array2<f64>,
    pub tda_oscillator_strengths: Option<Vec<f64>>,
    pub orbital_labels: Vec<String>,
    pub configurations: Vec<RpaConfiguration>,
    pub min_tda_eigenvalue: f64,
}

impl TdaXtbResult {
    pub fn orbital_label(&self, orbital: usize) -> String {
        self.orbital_labels
            .get(orbital)
            .cloned()
            .unwrap_or_else(|| format!("orb{}", orbital + 1))
    }

    pub fn dominant_tda_contributions(
        &self,
        root: usize,
        max_terms: usize,
        min_normalized_weight: f64,
    ) -> Vec<RpaRootContribution> {
        if root >= self.tda_eigenvectors.ncols() {
            return Vec::new();
        }
        let mut total = 0.0;
        let mut items = Vec::with_capacity(self.configurations.len());
        for (cfg_index, cfg) in self.configurations.iter().enumerate() {
            let amp = self.tda_eigenvectors[(cfg_index, root)];
            let raw_weight = amp * amp;
            total += raw_weight;
            items.push(RpaRootContribution {
                occupied: cfg.occupied,
                virtual_orbital: cfg.virtual_orbital,
                raw_weight,
                normalized_weight: 0.0,
            });
        }
        if total > 0.0 {
            for item in &mut items {
                item.normalized_weight = item.raw_weight / total;
            }
        }
        items.sort_by(|a, b| {
            b.normalized_weight
                .partial_cmp(&a.normalized_weight)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        items
            .into_iter()
            .filter(|item| item.normalized_weight >= min_normalized_weight)
            .take(max_terms)
            .collect()
    }

    pub fn print_report(&self) {
        println!("{}", self.format_report());
    }

    pub fn format_report(&self) -> String {
        let mut out = String::new();
        out.push('\n');
        out.push_str("TDA-xTB spectrum; no RPA correlation energy is reported.\n");
        out.push_str(&format!(
            "Configurations: occupied {}, virtual {}, singly excluded {}, particle-hole {}\n",
            self.n_occupied, self.n_virtual, self.n_singly_occupied, self.n_configurations
        ));
        out.push_str(&format!(
            "Active window = {:.3} eV, exchange fraction = {:.3}, RPA gscal = {:.4}, atomic hardness = {}, kernel = {}\n",
            self.active_energy_window_ev,
            self.exchange_fraction,
            self.response_kernel_scale,
            self.atomic_hardness_source.as_str(),
            self.kernel_model.as_str()
        ));
        if self.use_multipole_kernel {
            out.push_str(&format!(
                "Multipole-enhanced kernel: lmax = {}, exchange eta = {:.3}\n",
                self.multipole_lmax, self.multipole_exchange_eta
            ));
        }
        out.push_str(&format!(
            "Transition-charge diagnostics: max|sum_A q_ia| = {:>10.3e}, max|sum_A q_pp - 1| = {:>10.3e}, gamma symmetry = {:>10.3e}\n",
            self.charge_diagnostics.max_occ_virtual_sum_abs,
            self.charge_diagnostics.max_orbital_norm_deviation,
            self.charge_diagnostics.gamma_symmetry_error
        ));
        out.push_str(&format!(
            "E_ref        = {:>18.10} Ha\nLowest TDA stability eigenvalue = {:>12.6e}\n\n",
            self.reference_energy, self.min_tda_eigenvalue
        ));
        out.push_str(&format!(
            "{:<6} {:>14} {:>14} {:>12}\n",
            "root", "TDA(eV)", "lambda(nm)", "f_TDA"
        ));
        let nprint = self.tda_energies.len().min(12);
        for n in 0..nprint {
            let energy_ev = self.tda_energies[n] * HARTREE_TO_EV;
            let wavelength_nm = if energy_ev > 0.0 {
                EV_NM_PRODUCT / energy_ev
            } else {
                f64::INFINITY
            };
            let f_tda = self
                .tda_oscillator_strengths
                .as_ref()
                .and_then(|values| values.get(n).copied());
            out.push_str(&format!(
                "{:<6} {:>14.6} {:>14.2} {:>12}\n",
                n + 1,
                energy_ev,
                wavelength_nm,
                format_optional_strength(f_tda)
            ));
        }
        out
    }
}

const EV_NM_PRODUCT: f64 = 1239.841_984_332_002_6;

#[derive(Debug, Clone)]
pub struct RpaXtbResult {
    pub reference_energy: f64,
    pub correlation_energy: f64,
    pub scaled_correlation_energy: f64,
    pub corrected_energy: f64,
    pub n_occupied: usize,
    pub n_virtual: usize,
    pub n_singly_occupied: usize,
    pub n_configurations: usize,
    pub active_energy_window_ev: f64,
    pub exchange_fraction: f64,
    pub response_kernel_scale: f64,
    pub atomic_hardness_source: RpaAtomicHardnessSource,
    pub kernel_model: RpaKernelModel,
    pub use_multipole_kernel: bool,
    pub multipole_lmax: usize,
    pub multipole_exchange_eta: f64,
    pub charge_diagnostics: RpaTransitionChargeDiagnostics,
    pub tda_energies: Vec<f64>,
    pub rpa_energies: Vec<f64>,
    pub tda_eigenvectors: Array2<f64>,
    pub rpa_transition_vectors: Array2<f64>,
    pub tda_oscillator_strengths: Option<Vec<f64>>,
    pub rpa_oscillator_strengths: Option<Vec<f64>>,
    pub orbital_labels: Vec<String>,
    pub configurations: Vec<RpaConfiguration>,
    pub stability: RpaXtbStability,
}

impl RpaXtbResult {
    pub fn orbital_label(&self, orbital: usize) -> String {
        self.orbital_labels
            .get(orbital)
            .cloned()
            .unwrap_or_else(|| format!("orb{}", orbital + 1))
    }

    pub fn dominant_rpa_contributions(
        &self,
        root: usize,
        max_terms: usize,
        min_normalized_weight: f64,
    ) -> Vec<RpaRootContribution> {
        if root >= self.rpa_transition_vectors.ncols() {
            return Vec::new();
        }
        let mut total = 0.0;
        let mut items = Vec::with_capacity(self.configurations.len());
        for (cfg_index, cfg) in self.configurations.iter().enumerate() {
            let amp = self.rpa_transition_vectors[(cfg_index, root)];
            let raw_weight = amp * amp;
            total += raw_weight;
            items.push(RpaRootContribution {
                occupied: cfg.occupied,
                virtual_orbital: cfg.virtual_orbital,
                raw_weight,
                normalized_weight: 0.0,
            });
        }
        if total > 0.0 {
            for item in &mut items {
                item.normalized_weight = item.raw_weight / total;
            }
        }
        items.sort_by(|a, b| {
            b.normalized_weight
                .partial_cmp(&a.normalized_weight)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        items
            .into_iter()
            .filter(|item| item.normalized_weight >= min_normalized_weight)
            .take(max_terms)
            .collect()
    }

    pub fn print_report(&self) {
        println!("{}", self.format_report());
    }

    pub fn format_report(&self) -> String {
        let mut out = String::new();
        out.push('\n');
        out.push_str("RPA-xTB dynamic-correlation post-SCF correction\n");
        out.push_str("The A and B matrices are built from atom-resolved transition charges and xTB gamma kernels.\n");
        out.push_str("Kernel models: LowdinJK uses sTDA-style Gamma^J/Gamma^K; MullikenGamma uses DFTB-like Mulliken charges with the xTB atom gamma matrix.\n");
        out.push_str(&format!(
            "Configurations: occupied {}, virtual {}, singly excluded {}, particle-hole {}\n",
            self.n_occupied, self.n_virtual, self.n_singly_occupied, self.n_configurations
        ));
        if self.n_singly_occupied > 0 {
            out.push_str("Warning: singly occupied ROHF orbitals are excluded from this closed-pair RPA spectrum.\n");
        }
        out.push_str(&format!(
            "Active window = {:.3} eV, exchange fraction = {:.3}, RPA gscal = {:.4}, atomic hardness = {}, kernel = {}\n",
            self.active_energy_window_ev,
            self.exchange_fraction,
            self.response_kernel_scale,
            self.atomic_hardness_source.as_str(),
            self.kernel_model.as_str()
        ));
        if self.use_multipole_kernel {
            out.push_str(&format!(
                "Multipole-enhanced kernel: lmax = {}, exchange eta = {:.3}\n",
                self.multipole_lmax, self.multipole_exchange_eta
            ));
        }
        out.push_str(&format!(
            "Transition-charge diagnostics: max|sum_A q_ia| = {:>10.3e}, max|sum_A q_pp - 1| = {:>10.3e}, gamma symmetry = {:>10.3e}\n",
            self.charge_diagnostics.max_occ_virtual_sum_abs,
            self.charge_diagnostics.max_orbital_norm_deviation,
            self.charge_diagnostics.gamma_symmetry_error
        ));
        out.push_str(&format!(
            "E_ref        = {:>18.10} Ha\nE_corr(RPA)  = {:>18.10} Ha\nE_corr(scale)= {:>18.10} Ha\nE_total      = {:>18.10} Ha\n",
            self.reference_energy,
            self.correlation_energy,
            self.scaled_correlation_energy,
            self.corrected_energy
        ));
        out.push_str(&format!(
            "Stability minima: TDA {:>12.6e}, A-B {:>12.6e}, Casida {:>12.6e}\n\n",
            self.stability.min_tda_eigenvalue,
            self.stability.min_a_minus_b_eigenvalue,
            self.stability.min_casida_eigenvalue
        ));
        out.push_str(&format!(
            "{:<6} {:>14} {:>14} {:>14} {:>12} {:>12}\n",
            "root", "TDA(eV)", "RPA(eV)", "RPA-TDA(eV)", "f_TDA", "f_RPA"
        ));
        let nprint = self.tda_energies.len().min(12);
        for n in 0..nprint {
            let tda = self.tda_energies[n] * HARTREE_TO_EV;
            let rpa = self.rpa_energies[n] * HARTREE_TO_EV;
            let f_tda = self
                .tda_oscillator_strengths
                .as_ref()
                .and_then(|values| values.get(n).copied());
            let f_rpa = self
                .rpa_oscillator_strengths
                .as_ref()
                .and_then(|values| values.get(n).copied());
            out.push_str(&format!(
                "{:<6} {:>14.6} {:>14.6} {:>14.6} {:>12} {:>12}\n",
                n + 1,
                tda,
                rpa,
                rpa - tda,
                format_optional_strength(f_tda),
                format_optional_strength(f_rpa)
            ));
        }
        out
    }
}

pub(crate) const HARTREE_TO_EV: f64 = 27.211386245988;
pub(crate) const EV_TO_HARTREE: f64 = 1.0 / HARTREE_TO_EV;

fn format_optional_strength(value: Option<f64>) -> String {
    match value {
        Some(x) => format!("{x:.5}"),
        None => "n/a".to_string(),
    }
}
