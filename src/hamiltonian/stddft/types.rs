use ndarray::Array2;

use crate::properties::localized_orbital_analysis::AoAngularKind;

pub const HARTREE_TO_EV: f64 = 27.211_386_245_988;
pub const EV_TO_HARTREE: f64 = 1.0 / HARTREE_TO_EV;
const EV_NM_PRODUCT: f64 = 1239.841_984_332_002_6;

/// Simplified linear-response equation solved in the selected CSF space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StddftResponseMode {
    /// Simplified Tamm-Dancoff approximation: solve A' X = omega X (B' = 0).
    Stda,
    /// Simplified TD-DFT: solve the coupled A'/B' response problem.
    Stddft,
}

impl StddftResponseMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stda => "sTDA",
            Self::Stddft => "sTD-DFT",
        }
    }
}

/// Origin of the damping exponents used by the monopole response kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StddftKernelParameterization {
    /// Published sTDA-xTB response values yJ=4 and yK=2.
    StdaXtb,
    /// Global-hybrid DFT fit from the original Grimme sTDA model.
    GlobalHybridDft,
    /// Explicit caller-supplied exponents.
    Custom,
}

impl StddftKernelParameterization {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::StdaXtb => "sTDA-xTB",
            Self::GlobalHybridDft => "global-hybrid DFT",
            Self::Custom => "custom",
        }
    }
}

/// Return the global-hybrid damping exponents in unambiguous physical naming.
///
/// Behemoth calls the exponent in Gamma^J `y_j` and the exponent in Gamma^K
/// `y_k`. This avoids a convention trap between implementations:
///
/// * the Grimme paper and ORCA manual call the Gamma^J exponent beta and the
///   Gamma^K exponent alpha;
/// * CP2K stores `alpha=[1.420, 0.480]` and `beta=[0.200, 1.830]`, but nearby
///   `C`/`X` output labels describe response contributions and are easy to
///   mistake for the paper's J/K kernel superscripts. Its contraction code
///   applies `alpha` to the Gamma^K transition-charge term and `beta` to the
///   exact-exchange-scaled Gamma^J term, consistent with the paper and ORCA;
/// * Behemoth therefore maps coefficients to the actual Gamma^J/Gamma^K
///   formulas, never from a bare alpha/beta or C/X label alone.
///
/// For a global hybrid with exact-exchange fraction `a_x`:
/// `y_j = 0.200 + 1.830*a_x` and `y_k = 1.420 + 0.480*a_x`.
pub fn global_hybrid_kernel_exponents(a_x: f64) -> (f64, f64) {
    (0.200 + 1.830 * a_x, 1.420 + 0.480 * a_x)
}

/// Spin channel of a closed-shell sTDA calculation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StddftSpinChannel {
    Singlet,
    Triplet,
}

impl StddftSpinChannel {
    pub(crate) fn direct_factor(self) -> f64 {
        match self {
            Self::Singlet => 2.0,
            Self::Triplet => 0.0,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Singlet => "singlet",
            Self::Triplet => "triplet",
        }
    }
}

/// Atomic hardness values used in the Mataga-Nishimoto-Ohno-Klopman kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StddftHardnessSource {
    /// Ghosh-Islam global values used by Grimme's sTDA implementations.
    GlobalGhoshIslam,
    /// Values supplied through [`StddftInput::atomic_hardnesses`].
    Input,
}

impl StddftHardnessSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::GlobalGhoshIslam => "global Ghosh-Islam",
            Self::Input => "input",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StddftSolver {
    /// Diagonalize the complete selected sTDA matrix.
    Dense,
    /// Compute requested low roots with the shared matrix-free Davidson solver.
    Davidson,
}

#[derive(Debug, Clone)]
pub struct StddftOptions {
    /// Whether B' is omitted (sTDA) or included (sTD-DFT).
    pub response_mode: StddftResponseMode,
    /// Desired spectral range Emax in eV.
    pub spectral_range_ev: f64,
    /// Perturbative CSF-selection threshold tp in Hartree.
    pub perturbative_threshold: f64,
    /// Optional upper diagonal-energy limit for secondary CSFs in eV.
    /// `None` considers every CSF in the automatically selected orbital space.
    pub secondary_energy_ceiling_ev: Option<f64>,
    /// Effective exact-exchange fraction. It enters Gamma^J as ax * eta.
    pub exact_exchange: f64,
    /// Exponent yJ of Gamma^J, used for the q(ij)-q(ab) exchange-like term.
    pub y_j: f64,
    /// Exponent yK of Gamma^K, used for transition-charge q(ia)-q(jb) terms.
    pub y_k: f64,
    pub kernel_parameterization: StddftKernelParameterization,
    pub hardness_source: StddftHardnessSource,
    pub spin_channel: StddftSpinChannel,
    pub apply_local_correction: bool,
    pub local_correction_max_ev: f64,
    pub local_correction_sigma_ev: f64,
    pub occ_threshold: f64,
    pub virtual_threshold: f64,
    pub solver: StddftSolver,
    /// Maximum number of lowest roots retained and reported by either solver.
    /// Dense mode still diagonalizes its complete selected response matrix.
    pub number_of_roots: Option<usize>,
    pub davidson_tolerance: f64,
    pub davidson_max_iterations: usize,
    pub stability_tolerance: f64,
    /// Pipek-Mezey chemical labels of the canonical orbitals in the root
    /// decompositions. Off by default: the localization is a reporting aid and
    /// took 6.6 of 6.6 s on propanal/def2-SVP (everything else 3 ms) and about
    /// 1000 s on dHPALD/cc-pVDZ.
    pub chemical_labels: bool,
}

impl Default for StddftOptions {
    fn default() -> Self {
        Self {
            response_mode: StddftResponseMode::Stda,
            spectral_range_ev: 10.0,
            perturbative_threshold: 1.0e-4,
            secondary_energy_ceiling_ev: None,
            exact_exchange: 0.5,
            y_j: 4.0,
            y_k: 2.0,
            kernel_parameterization: StddftKernelParameterization::StdaXtb,
            hardness_source: StddftHardnessSource::GlobalGhoshIslam,
            spin_channel: StddftSpinChannel::Singlet,
            apply_local_correction: true,
            local_correction_max_ev: 0.5,
            local_correction_sigma_ev: 0.1,
            occ_threshold: 1.0e-8,
            virtual_threshold: 1.0e-8,
            solver: StddftSolver::Dense,
            number_of_roots: Some(5),
            davidson_tolerance: 1.0e-8,
            davidson_max_iterations: 200,
            stability_tolerance: 1.0e-8,
            chemical_labels: false,
        }
    }
}

impl StddftOptions {
    /// Paper-consistent settings for a restricted global-hybrid DFT reference.
    pub fn for_global_hybrid(a_x: f64, response_mode: StddftResponseMode) -> Self {
        let (y_j, y_k) = global_hybrid_kernel_exponents(a_x);
        Self {
            response_mode,
            exact_exchange: a_x,
            y_j,
            y_k,
            kernel_parameterization: StddftKernelParameterization::GlobalHybridDft,
            // The Delta-K local diagonal correction is part of the later
            // sTDA-xTB response parameterization. It is not present in the
            // global-hybrid DFT A' equation of the 2013/2014 papers.
            apply_local_correction: false,
            ..Self::default()
        }
    }
}

/// Method-independent closed-shell orbital input for sTDA.
pub struct StddftInput<'a> {
    pub overlap: &'a Array2<f64>,
    pub coefficients: &'a Array2<f64>,
    pub occupations: &'a [f64],
    pub mo_energies: &'a [f64],
    pub ao_to_atom: &'a [usize],
    pub atom_labels: &'a [String],
    pub atom_coords_bohr: &'a [[f64; 3]],
    /// Optional AO angular characters used for sigma/pi interpretation.
    pub ao_kinds: Option<&'a [AoAngularKind]>,
    /// Optional eta_A values in Hartree, used with `StddftHardnessSource::Input`.
    pub atomic_hardnesses: Option<&'a [f64]>,
    /// Optional exact AO electric-dipole matrices in atomic units.
    pub dipole_matrices: Option<[&'a Array2<f64>; 3]>,
    /// Descriptive orbital-provider label recorded in the result.
    pub orbital_source: &'a str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StddftConfigurationOrigin {
    EnergyWindow,
    PerturbativeSelection,
}

#[derive(Debug, Clone)]
pub struct StddftConfiguration {
    pub occupied: usize,
    pub virtual_orbital: usize,
    pub energy_gap: f64,
    pub diagonal_energy: f64,
    pub origin: StddftConfigurationOrigin,
}

/// One orbital-to-orbital contribution to an sTDA eigenstate.
#[derive(Debug, Clone)]
pub struct StddftRootContribution {
    pub occupied: usize,
    pub virtual_orbital: usize,
    pub raw_weight: f64,
    pub normalized_weight: f64,
}

#[derive(Debug, Clone)]
pub struct StddftDiagnostics {
    pub max_transition_charge_sum_abs: f64,
    pub max_orbital_norm_deviation: f64,
    pub gamma_j_symmetry_error: f64,
    pub gamma_k_symmetry_error: f64,
    pub average_pt2_lowering: f64,
    pub maximum_pt2_lowering: f64,
    pub minimum_eigenvalue: f64,
    /// Lowest A'-B' eigenvalue for sTD-DFT; absent when B'=0 is requested.
    pub minimum_a_minus_b_eigenvalue: Option<f64>,
    /// Lowest squared-frequency Casida eigenvalue for sTD-DFT.
    pub minimum_casida_eigenvalue: Option<f64>,
    pub davidson_iterations: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct StddftResult {
    pub orbital_source: String,
    pub response_mode: StddftResponseMode,
    pub kernel_parameterization: StddftKernelParameterization,
    pub spin_channel: StddftSpinChannel,
    pub hardness_source: StddftHardnessSource,
    pub spectral_range_ev: f64,
    pub exact_exchange: f64,
    pub y_j: f64,
    pub y_k: f64,
    pub n_active_occupied: usize,
    pub n_active_virtual: usize,
    pub n_primary_configurations: usize,
    pub n_perturbative_configurations: usize,
    pub n_configurations: usize,
    /// Frontier-relative labels (`HOMO`, `HOMO-1`, `LUMO`, ...) for all MOs.
    pub orbital_labels: Vec<String>,
    /// RPA-style localized chemical character projected onto each canonical MO.
    pub orbital_interpretations: Vec<String>,
    /// Dominant squared canonical/localized rotation coefficient, when the
    /// Pipek-Mezey projection succeeded. `None` denotes direct-analysis fallback.
    pub orbital_interpretation_weights: Vec<Option<f64>>,
    pub configurations: Vec<StddftConfiguration>,
    pub excitation_energies: Vec<f64>,
    /// sTDA X amplitudes, or the normalized sTD-DFT (X+Y) transition vectors.
    pub eigenvectors: Array2<f64>,
    pub transition_dipoles: Option<Vec<[f64; 3]>>,
    pub oscillator_strengths: Option<Vec<f64>>,
    pub diagnostics: StddftDiagnostics,
    pub timings: StddftTimings,
}

/// Where a simplified-response calculation spent its time, in seconds.
#[derive(Debug, Clone, Copy, Default)]
pub struct StddftTimings {
    pub charges: f64,
    pub kernels: f64,
    pub selection: f64,
    pub solve: f64,
    pub properties: f64,
    /// The Pipek-Mezey chemical labels of the canonical orbitals.
    pub orbital_labels: f64,
    pub total: f64,
}

impl StddftResult {
    pub fn excitation_energies_ev(&self) -> Vec<f64> {
        self.excitation_energies
            .iter()
            .map(|energy| energy * HARTREE_TO_EV)
            .collect()
    }

    pub fn print_report(&self) {
        println!("{}", self.format_report());
    }

    pub fn orbital_label(&self, orbital: usize) -> String {
        self.orbital_labels
            .get(orbital)
            .cloned()
            .unwrap_or_else(|| format!("orb{}", orbital + 1))
    }

    pub fn orbital_interpretation(&self, orbital: usize) -> (String, Option<f64>) {
        let label = self
            .orbital_interpretations
            .get(orbital)
            .cloned()
            .unwrap_or_else(|| "unknown".to_string());
        let weight = self
            .orbital_interpretation_weights
            .get(orbital)
            .copied()
            .flatten();
        (label, weight)
    }

    /// Return the largest normalized squared response amplitudes for one root.
    ///
    /// This follows the existing RPA-xTB reporting convention: each weight is
    /// For sTDA these are X amplitudes; for sTD-DFT they are the (X+Y)
    /// transition vectors used by the length-gauge dipole. Entries are sorted,
    /// normalized within the selected space, filtered, and truncated.
    pub fn dominant_contributions(
        &self,
        root: usize,
        max_terms: usize,
        min_normalized_weight: f64,
    ) -> Vec<StddftRootContribution> {
        if root >= self.eigenvectors.ncols()
            || self.eigenvectors.nrows() != self.configurations.len()
        {
            return Vec::new();
        }
        let mut total = 0.0_f64;
        let mut items = Vec::with_capacity(self.configurations.len());
        for (configuration, cfg) in self.configurations.iter().enumerate() {
            let amplitude = self.eigenvectors[(configuration, root)];
            let raw_weight = amplitude * amplitude;
            total += raw_weight;
            items.push(StddftRootContribution {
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
        items.sort_by(|left, right| right.normalized_weight.total_cmp(&left.normalized_weight));
        items
            .into_iter()
            .filter(|item| item.normalized_weight >= min_normalized_weight)
            .take(max_terms)
            .collect()
    }

    pub fn format_assignments(&self, max_terms: usize, min_normalized_weight: f64) -> String {
        if self.excitation_energies.is_empty() {
            return String::new();
        }
        let mut out = String::new();
        out.push_str(
            "\n============================================================================\n",
        );
        out.push_str(&format!(
            "                  Dominant {} root decompositions\n",
            self.response_mode.as_str()
        ));
        out.push_str(
            "============================================================================\n\n",
        );
        out.push_str("Assignment guide\n");
        out.push_str("----------------\n");
        out.push_str("  Canonical orbital : MO number and HOMO/LUMO-relative name.\n");
        if self.orbital_interpretations.iter().any(|label| !label.is_empty()) {
            out.push_str("  Chemical label    : bracketed Pipek-Mezey character assigned to the\n");
            out.push_str("                      canonical orbital; it is not a localized-orbital\n");
            out.push_str("                      transition.\n");
        } else {
            out.push_str("  Chemical labels   : off (@stda chemical_labels = true adds them; the\n");
            out.push_str("                      localization costs far more than the sTDA itself)\n");
        }
        out.push_str("  Caution           : inspect the orbitals before making a definitive\n");
        out.push_str("                      excited-state assignment.\n");
        out.push_str(&format!(
            "  Contributions     : up to {max_terms} per root, each >= {:.2}% after normalization.\n",
            100.0 * min_normalized_weight
        ));
        out.push_str("\nRoot summaries and leading configurations\n");
        out.push_str(
            "----------------------------------------------------------------------------\n",
        );

        const MO_NUMBER_WIDTH: usize = 4;
        const FRONTIER_LABEL_WIDTH: usize = 10;
        let mut assignment_rows = Vec::with_capacity(self.excitation_energies.len());
        let mut occupied_character_width = 0usize;
        let mut virtual_character_width = 0usize;
        for root in 0..self.excitation_energies.len() {
            let rows = self
                .dominant_contributions(root, max_terms, min_normalized_weight)
                .into_iter()
                .map(|contribution| {
                    let occupied_label = self.orbital_label(contribution.occupied);
                    let bracket = |label: String| if label.is_empty() { String::new() } else { format!("[{label}]") };
                    let occupied_character = bracket(self.orbital_interpretation(contribution.occupied).0);
                    let virtual_label = self.orbital_label(contribution.virtual_orbital);
                    let virtual_character = bracket(self.orbital_interpretation(contribution.virtual_orbital).0);
                    occupied_character_width =
                        occupied_character_width.max(occupied_character.len());
                    virtual_character_width = virtual_character_width.max(virtual_character.len());
                    (
                        contribution.occupied + 1,
                        occupied_label,
                        occupied_character,
                        contribution.virtual_orbital + 1,
                        virtual_label,
                        virtual_character,
                        contribution.normalized_weight,
                    )
                })
                .collect::<Vec<_>>();
            assignment_rows.push(rows);
        }

        for (root, &energy) in self.excitation_energies.iter().enumerate() {
            let energy_ev = energy * HARTREE_TO_EV;
            let wavelength = if energy_ev > 0.0 {
                EV_NM_PRODUCT / energy_ev
            } else {
                f64::INFINITY
            };
            let strength = self
                .oscillator_strengths
                .as_ref()
                .and_then(|values| values.get(root))
                .map(|value| format!("{value:.5}"))
                .unwrap_or_else(|| "n/a".to_string());
            out.push_str(&format!(
                "Root {:<3} {:<7} = {:>10.4} eV  {:>10.2} nm  f = {}\n",
                root + 1,
                self.response_mode.as_str(),
                energy_ev,
                wavelength,
                strength
            ));
            let rows = &assignment_rows[root];
            if rows.is_empty() {
                out.push_str("           no assignment above threshold\n");
            } else {
                for (
                    occupied,
                    occupied_label,
                    occupied_character,
                    virtual_orbital,
                    virtual_label,
                    virtual_character,
                    normalized_weight,
                ) in rows
                {
                    out.push_str(&format!(
                        "    {:>MO_NUMBER_WIDTH$} {:<FRONTIER_LABEL_WIDTH$} {:<occupied_character_width$} ==> {:>MO_NUMBER_WIDTH$} {:<FRONTIER_LABEL_WIDTH$} {:<virtual_character_width$} {:>6.2}%\n",
                        occupied,
                        occupied_label,
                        occupied_character,
                        virtual_orbital,
                        virtual_label,
                        virtual_character,
                        100.0 * normalized_weight,
                        occupied_character_width = occupied_character_width,
                        virtual_character_width = virtual_character_width
                    ));
                }
            }
            out.push('\n');
        }
        out
    }

    pub fn format_report(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "\n{} electronic-excitation spectrum\n",
            self.response_mode.as_str()
        ));
        out.push_str(&format!(
            "Orbital source: {} (this response model does not replace the orbital Hamiltonian)\n",
            self.orbital_source
        ));
        out.push_str(&format!(
            "Spin = {}, Emax = {:.3} eV, ax = {:.3}, Gamma^J exponent (yJ) = {:.3}, Gamma^K exponent (yK) = {:.3}\n",
            self.spin_channel.as_str(),
            self.spectral_range_ev,
            self.exact_exchange,
            self.y_j,
            self.y_k
        ));
        out.push_str(&format!(
            "Damping parameterization = {}; hardness = {}\n",
            self.kernel_parameterization.as_str(),
            self.hardness_source.as_str()
        ));
        out.push_str(&format!(
            "Active orbitals: {} occupied, {} virtual; CSFs: {} energy + {} perturbative = {}\n",
            self.n_active_occupied,
            self.n_active_virtual,
            self.n_primary_configurations,
            self.n_perturbative_configurations,
            self.n_configurations
        ));
        out.push_str(&format!(
            "Charge checks: max|sum_A q_ia| = {:.3e}, max|sum_A q_pp - 1| = {:.3e}\n",
            self.diagnostics.max_transition_charge_sum_abs,
            self.diagnostics.max_orbital_norm_deviation
        ));
        out.push_str(&format!(
            "PT2 lowering: average {:.6} eV, maximum {:.6} eV; lowest A eigenvalue {:.6} eV\n\n",
            self.diagnostics.average_pt2_lowering * HARTREE_TO_EV,
            self.diagnostics.maximum_pt2_lowering * HARTREE_TO_EV,
            self.diagnostics.minimum_eigenvalue * HARTREE_TO_EV
        ));
        if let Some(minimum) = self.diagnostics.minimum_a_minus_b_eigenvalue {
            out.push_str(&format!(
                "sTD-DFT stability: lowest A-B eigenvalue {:.6} eV; lowest Casida omega^2 {:.6e} Hartree^2\n\n",
                minimum * HARTREE_TO_EV,
                self.diagnostics.minimum_casida_eigenvalue.unwrap_or(f64::NAN)
            ));
        }
        out.push_str(&format!(
            "{:<6} {:>14} {:>14} {:>12}\n",
            "root", "energy(eV)", "lambda(nm)", "f"
        ));
        for (root, &energy) in self.excitation_energies.iter().enumerate() {
            let energy_ev = energy * HARTREE_TO_EV;
            let wavelength = if energy_ev > 0.0 {
                EV_NM_PRODUCT / energy_ev
            } else {
                f64::INFINITY
            };
            let strength = self
                .oscillator_strengths
                .as_ref()
                .and_then(|values| values.get(root))
                .map(|value| format!("{value:.6}"))
                .unwrap_or_else(|| "n/a".to_string());
            out.push_str(&format!(
                "{:<6} {:>14.6} {:>14.2} {:>12}\n",
                root + 1,
                energy_ev,
                wavelength,
                strength
            ));
        }
        out.push_str(&self.format_assignments(3, 0.01));
        let t = &self.timings;
        out.push_str(&format!(
            "\n{} timing breakdown\n  transition charges {:.3} s, kernels {:.3} s, selection {:.3} s, \
             solve {:.3} s, transition properties {:.3} s, orbital labels {:.3} s, total {:.3} s\n",
            self.response_mode.as_str(),
            t.charges,
            t.kernels,
            t.selection,
            t.solve,
            t.properties,
            t.orbital_labels,
            t.total
        ));
        out
    }
}
