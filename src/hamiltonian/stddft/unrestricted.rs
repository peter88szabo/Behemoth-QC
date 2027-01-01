//! Spin-conserving unrestricted sTDA and sTD-DFT.
//!
//! This additive open-shell extension keeps alpha and beta occupied--virtual
//! spaces explicit. Its spin-orbital equations are chosen so that identical
//! alpha/beta orbitals recover the existing closed-shell singlet and triplet
//! equations exactly:
//!
//! ```text
//! A(ia_s,jb_t) = delta Delta_e + (ia_s|jb_t)^K
//!                - delta_st (ij_s|ab_s)^J
//! B(ia_s,jb_t) = (ia_s|jb_t)^K
//!                - delta_st a_x (ib_s|ja_s)^K.
//! ```
//!
//! The published damping parameters were fitted for restricted references.
//! They remain explicit runtime settings here so that an open-shell training
//! set can be generated and a dedicated fit can follow this implementation.

use anyhow::{bail, ensure, Context, Result};
use ndarray::{Array1, Array2};

use crate::correlation::dft::UksResult;
use crate::molecule::Molecule;
use crate::numeric::davidson::{davidson_lowest, DavidsonOperator, DavidsonOptions};
use crate::numeric::linalg::{Backend, LinAlg};
use crate::properties::canonical_orbital_labels::{
    canonical_orbital_interpretations, CanonicalOrbitalLabelInput,
};
use crate::properties::dipolemoment::ao_dipole_matrices;
use crate::properties::localized_orbital_analysis::AoAngularKind;
use crate::reference::ao_to_atom_mapping;

use super::charges::{build_active_lowdin_charges, ContractedCharges, LowdinChargeWorkspace};
use super::configurations::ActiveOrbitals;
use super::kernels::build_kernels;
use super::types::{
    StddftConfigurationOrigin, StddftDiagnostics, StddftHardnessSource, StddftInput,
    StddftKernelParameterization, StddftOptions, StddftResponseMode, StddftSolver, EV_TO_HARTREE,
    HARTREE_TO_EV,
};

const EV_NM_PRODUCT: f64 = 1239.841_984_332_002_6;

/// Spin channel of one unrestricted, spin-conserving orbital excitation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StddftOrbitalSpin {
    Alpha,
    Beta,
}

impl StddftOrbitalSpin {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Alpha => "alpha",
            Self::Beta => "beta",
        }
    }

    fn symbol(self) -> &'static str {
        match self {
            Self::Alpha => "a",
            Self::Beta => "b",
        }
    }
}

/// Method-independent unrestricted orbital input for simplified response.
pub struct UnrestrictedStddftInput<'a> {
    pub overlap: &'a Array2<f64>,
    pub alpha_coefficients: &'a Array2<f64>,
    pub beta_coefficients: &'a Array2<f64>,
    pub alpha_occupied_orbitals: usize,
    pub beta_occupied_orbitals: usize,
    pub alpha_mo_energies: &'a [f64],
    pub beta_mo_energies: &'a [f64],
    pub ao_to_atom: &'a [usize],
    pub atom_labels: &'a [String],
    pub atom_coords_bohr: &'a [[f64; 3]],
    pub ao_kinds: Option<&'a [AoAngularKind]>,
    pub atomic_hardnesses: Option<&'a [f64]>,
    pub dipole_matrices: Option<[&'a Array2<f64>; 3]>,
    pub orbital_source: &'a str,
}

#[derive(Debug, Clone)]
pub struct UnrestrictedStddftConfiguration {
    pub spin: StddftOrbitalSpin,
    pub occupied: usize,
    pub virtual_orbital: usize,
    pub energy_gap: f64,
    pub diagonal_energy: f64,
    pub origin: StddftConfigurationOrigin,
}

#[derive(Debug, Clone)]
pub struct UnrestrictedStddftRootContribution {
    pub spin: StddftOrbitalSpin,
    pub occupied: usize,
    pub virtual_orbital: usize,
    pub raw_weight: f64,
    pub normalized_weight: f64,
}

#[derive(Debug, Clone)]
pub struct UnrestrictedStddftResult {
    pub orbital_source: String,
    pub response_mode: StddftResponseMode,
    pub kernel_parameterization: StddftKernelParameterization,
    pub hardness_source: StddftHardnessSource,
    pub spectral_range_ev: f64,
    pub exact_exchange: f64,
    pub y_j: f64,
    pub y_k: f64,
    pub n_active_alpha_occupied: usize,
    pub n_active_alpha_virtual: usize,
    pub n_active_beta_occupied: usize,
    pub n_active_beta_virtual: usize,
    pub n_primary_configurations: usize,
    pub n_perturbative_configurations: usize,
    pub configurations: Vec<UnrestrictedStddftConfiguration>,
    pub alpha_orbital_labels: Vec<String>,
    pub beta_orbital_labels: Vec<String>,
    pub alpha_orbital_interpretations: Vec<String>,
    pub beta_orbital_interpretations: Vec<String>,
    pub excitation_energies: Vec<f64>,
    /// sTDA X amplitudes, or normalized sTD-DFT X+Y transition vectors.
    pub eigenvectors: Array2<f64>,
    pub transition_dipoles: Option<Vec<[f64; 3]>>,
    pub oscillator_strengths: Option<Vec<f64>>,
    pub diagnostics: StddftDiagnostics,
}

impl UnrestrictedStddftResult {
    pub fn excitation_energies_ev(&self) -> Vec<f64> {
        self.excitation_energies
            .iter()
            .map(|energy| energy * HARTREE_TO_EV)
            .collect()
    }

    pub fn dominant_contributions(
        &self,
        root: usize,
        max_terms: usize,
        minimum_weight: f64,
    ) -> Vec<UnrestrictedStddftRootContribution> {
        if root >= self.eigenvectors.ncols()
            || self.eigenvectors.nrows() != self.configurations.len()
        {
            return Vec::new();
        }
        let mut contributions = self
            .configurations
            .iter()
            .enumerate()
            .map(|(configuration, entry)| {
                let amplitude = self.eigenvectors[(configuration, root)];
                UnrestrictedStddftRootContribution {
                    spin: entry.spin,
                    occupied: entry.occupied,
                    virtual_orbital: entry.virtual_orbital,
                    raw_weight: amplitude * amplitude,
                    normalized_weight: 0.0,
                }
            })
            .collect::<Vec<_>>();
        let total = contributions
            .iter()
            .map(|item| item.raw_weight)
            .sum::<f64>();
        if total > 0.0 {
            for contribution in &mut contributions {
                contribution.normalized_weight = contribution.raw_weight / total;
            }
        }
        contributions
            .sort_by(|left, right| right.normalized_weight.total_cmp(&left.normalized_weight));
        contributions
            .into_iter()
            .filter(|item| item.normalized_weight >= minimum_weight)
            .take(max_terms)
            .collect()
    }

    fn orbital_label(&self, spin: StddftOrbitalSpin, orbital: usize) -> &str {
        let labels = match spin {
            StddftOrbitalSpin::Alpha => &self.alpha_orbital_labels,
            StddftOrbitalSpin::Beta => &self.beta_orbital_labels,
        };
        labels.get(orbital).map(String::as_str).unwrap_or("orbital")
    }

    fn orbital_interpretation(&self, spin: StddftOrbitalSpin, orbital: usize) -> &str {
        let labels = match spin {
            StddftOrbitalSpin::Alpha => &self.alpha_orbital_interpretations,
            StddftOrbitalSpin::Beta => &self.beta_orbital_interpretations,
        };
        labels.get(orbital).map(String::as_str).unwrap_or("unknown")
    }

    pub fn format_report(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "\nUnrestricted {} electronic-excitation spectrum\n",
            self.response_mode.as_str()
        ));
        out.push_str(&format!("Orbital source: {}\n", self.orbital_source));
        out.push_str(
            "WARNING: OPEN-SHELL sTDA/sTD-DFT PARAMETERS HAVE NOT BEEN FIT.\n\
             DO NOT TRUST THESE RESULTS QUANTITATIVELY. This implementation is intended\n\
             to enable validation and a dedicated open-shell parameter fit.\n",
        );
        out.push_str(&format!(
            "Emax = {:.3} eV, ax = {:.3}, Gamma^J exponent (yJ) = {:.3}, Gamma^K exponent (yK) = {:.3}\n",
            self.spectral_range_ev, self.exact_exchange, self.y_j, self.y_k
        ));
        out.push_str(&format!(
            "Damping parameterization = {}; hardness = {}\n",
            self.kernel_parameterization.as_str(),
            self.hardness_source.as_str()
        ));
        out.push_str(&format!(
            "Active orbitals: alpha {} occupied/{} virtual, beta {} occupied/{} virtual\n",
            self.n_active_alpha_occupied,
            self.n_active_alpha_virtual,
            self.n_active_beta_occupied,
            self.n_active_beta_virtual
        ));
        out.push_str(&format!(
            "Configurations: {} energy + {} perturbative = {}\n",
            self.n_primary_configurations,
            self.n_perturbative_configurations,
            self.configurations.len()
        ));
        out.push_str(&format!(
            "Charge checks: max|sum_A q_ia| = {:.3e}, max|sum_A q_pp - 1| = {:.3e}\n",
            self.diagnostics.max_transition_charge_sum_abs,
            self.diagnostics.max_orbital_norm_deviation
        ));
        out.push_str(&format!(
            "PT2 lowering: average {:.6} eV, maximum {:.6} eV; lowest A eigenvalue {:.6} eV\n",
            self.diagnostics.average_pt2_lowering * HARTREE_TO_EV,
            self.diagnostics.maximum_pt2_lowering * HARTREE_TO_EV,
            self.diagnostics.minimum_eigenvalue * HARTREE_TO_EV
        ));
        if let Some(minimum) = self.diagnostics.minimum_a_minus_b_eigenvalue {
            out.push_str(&format!(
                "sTD-DFT stability: lowest A-B eigenvalue {:.6} eV; lowest Casida omega^2 {:.6e} Hartree^2\n",
                minimum * HARTREE_TO_EV,
                self.diagnostics.minimum_casida_eigenvalue.unwrap_or(f64::NAN)
            ));
        }
        out.push_str(&format!(
            "\n{:<6} {:>14} {:>14} {:>12}\n",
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
        out
    }

    pub fn print_report(&self) {
        println!("{}", self.format_report());
    }

    pub fn format_assignments(&self, max_terms: usize, minimum_weight: f64) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "\nDominant unrestricted {} root decompositions\n",
            self.response_mode.as_str()
        ));
        out.push_str(
            "Spin labels identify alpha/beta canonical-orbital excitations. Bracketed\n\
             labels are localized chemical-character assignments only; inspect the\n\
             canonical orbitals before making a definitive state assignment.\n\n",
        );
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
                .copied()
                .unwrap_or(f64::NAN);
            out.push_str(&format!(
                "Root {:<3} {:<7} = {:>10.4} eV  {:>10.2} nm  f = {:.5}\n",
                root + 1,
                self.response_mode.as_str(),
                energy_ev,
                wavelength,
                strength
            ));
            let labelled = !self.alpha_orbital_interpretations.is_empty() || !self.beta_orbital_interpretations.is_empty();
            for contribution in self.dominant_contributions(root, max_terms, minimum_weight) {
                if !labelled {
                    out.push_str(&format!(
                        "    {} {:>4} {:<12} ==> {} {:>4} {:<12} {:>6.2}%\n",
                        contribution.spin.symbol(),
                        contribution.occupied + 1,
                        self.orbital_label(contribution.spin, contribution.occupied),
                        contribution.spin.symbol(),
                        contribution.virtual_orbital + 1,
                        self.orbital_label(contribution.spin, contribution.virtual_orbital),
                        100.0 * contribution.normalized_weight
                    ));
                    continue;
                }
                out.push_str(&format!(
                    "    {} {:>4} {:<12} [{:<24}] ==> {} {:>4} {:<12} [{:<24}] {:>6.2}%\n",
                    contribution.spin.symbol(),
                    contribution.occupied + 1,
                    self.orbital_label(contribution.spin, contribution.occupied),
                    self.orbital_interpretation(contribution.spin, contribution.occupied),
                    contribution.spin.symbol(),
                    contribution.virtual_orbital + 1,
                    self.orbital_label(contribution.spin, contribution.virtual_orbital),
                    self.orbital_interpretation(contribution.spin, contribution.virtual_orbital),
                    100.0 * contribution.normalized_weight
                ));
            }
            out.push('\n');
        }
        out
    }
}

#[derive(Debug, Clone)]
struct SelectedEntry {
    spin: StddftOrbitalSpin,
    occupied_local: usize,
    virtual_local: usize,
    configuration: UnrestrictedStddftConfiguration,
}

struct SpinWorkspace {
    charges: LowdinChargeWorkspace,
    contracted: ContractedCharges,
}

struct SelectedConfigurations {
    entries: Vec<SelectedEntry>,
    n_primary: usize,
    n_perturbative: usize,
    average_pt2_lowering: f64,
    maximum_pt2_lowering: f64,
}

struct SolvedMatrix {
    eigenvalues: Vec<f64>,
    eigenvectors: Array2<f64>,
    minimum_eigenvalue: f64,
    minimum_a_minus_b_eigenvalue: Option<f64>,
    minimum_casida_eigenvalue: Option<f64>,
    davidson_iterations: Option<usize>,
}

/// Compute spin-conserving unrestricted sTDA or coupled sTD-DFT.
pub fn unrestricted_stddft_spectrum(
    input: UnrestrictedStddftInput<'_>,
    options: StddftOptions,
) -> Result<UnrestrictedStddftResult> {
    validate_input(&input, &options)?;
    let alpha_active = select_active_orbitals(
        input.alpha_mo_energies,
        input.alpha_occupied_orbitals,
        &options,
        "alpha",
    )?;
    let beta_active = select_active_orbitals(
        input.beta_mo_energies,
        input.beta_occupied_orbitals,
        &options,
        "beta",
    )?;
    let alpha_charges = build_active_lowdin_charges(
        input.overlap,
        input.alpha_coefficients,
        input.ao_to_atom,
        input.atom_labels.len(),
        alpha_active.occupied,
        alpha_active.virtuals,
    )?;
    let beta_charges = build_active_lowdin_charges(
        input.overlap,
        input.beta_coefficients,
        input.ao_to_atom,
        input.atom_labels.len(),
        beta_active.occupied,
        beta_active.virtuals,
    )?;

    let alpha_occupations = reporting_occupations(
        input.alpha_coefficients.ncols(),
        input.alpha_occupied_orbitals,
    );
    let kernel_input = StddftInput {
        overlap: input.overlap,
        coefficients: input.alpha_coefficients,
        occupations: &alpha_occupations,
        mo_energies: input.alpha_mo_energies,
        ao_to_atom: input.ao_to_atom,
        atom_labels: input.atom_labels,
        atom_coords_bohr: input.atom_coords_bohr,
        ao_kinds: input.ao_kinds,
        atomic_hardnesses: input.atomic_hardnesses,
        dipole_matrices: input.dipole_matrices,
        orbital_source: input.orbital_source,
    };
    let kernels = build_kernels(&kernel_input, &options)?;
    let alpha = SpinWorkspace {
        contracted: alpha_charges.contract(&kernels.gamma_j, &kernels.gamma_k)?,
        charges: alpha_charges,
    };
    let beta = SpinWorkspace {
        contracted: beta_charges.contract(&kernels.gamma_j, &kernels.gamma_k)?,
        charges: beta_charges,
    };
    let selected = select_configurations(&input, &options, &alpha, &beta)?;
    let a = build_a_matrix(&alpha, &beta, &selected);
    let b = (options.response_mode == StddftResponseMode::Stddft)
        .then(|| build_b_matrix(&options, &alpha, &beta, &selected));
    let solved = solve_response(&options, a, b)?;

    let retained = solved
        .eigenvalues
        .iter()
        .enumerate()
        .filter_map(|(root, &energy)| {
            let nonnegative = energy.max(0.0);
            (nonnegative <= options.spectral_range_ev * EV_TO_HARTREE + 1.0e-12)
                .then_some((root, nonnegative))
        })
        .take(options.number_of_roots.unwrap_or(usize::MAX))
        .collect::<Vec<_>>();
    ensure!(
        !retained.is_empty(),
        "unrestricted {} produced no roots inside the requested spectral range",
        options.response_mode.as_str()
    );
    let excitation_energies = retained.iter().map(|item| item.1).collect::<Vec<_>>();
    let mut eigenvectors = Array2::<f64>::zeros((selected.entries.len(), retained.len()));
    for (new_root, &(old_root, _)) in retained.iter().enumerate() {
        eigenvectors
            .column_mut(new_root)
            .assign(&solved.eigenvectors.column(old_root));
    }
    let (transition_dipoles, oscillator_strengths) = transition_properties(
        &input,
        &alpha,
        &beta,
        &selected,
        &excitation_energies,
        &eigenvectors,
    )?;

    let beta_occupations = reporting_occupations(
        input.beta_coefficients.ncols(),
        input.beta_occupied_orbitals,
    );
    // Pipek-Mezey labels are opt-in (StddftOptions::chemical_labels): they cost
    // far more than the response itself.
    let alpha_interpretations = if !options.chemical_labels { Vec::new() } else { canonical_orbital_interpretations(CanonicalOrbitalLabelInput {
        overlap: input.overlap,
        coefficients: input.alpha_coefficients,
        occupations: &alpha_occupations,
        mo_energies: input.alpha_mo_energies,
        ao_to_atom: input.ao_to_atom,
        atom_labels: input.atom_labels,
        atom_coords_bohr: Some(input.atom_coords_bohr),
        ao_kinds: input.ao_kinds,
    })? };
    let beta_interpretations = if !options.chemical_labels { Vec::new() } else { canonical_orbital_interpretations(CanonicalOrbitalLabelInput {
        overlap: input.overlap,
        coefficients: input.beta_coefficients,
        occupations: &beta_occupations,
        mo_energies: input.beta_mo_energies,
        ao_to_atom: input.ao_to_atom,
        atom_labels: input.atom_labels,
        atom_coords_bohr: Some(input.atom_coords_bohr),
        ao_kinds: input.ao_kinds,
    })? };

    Ok(UnrestrictedStddftResult {
        orbital_source: input.orbital_source.to_string(),
        response_mode: options.response_mode,
        kernel_parameterization: options.kernel_parameterization,
        hardness_source: options.hardness_source,
        spectral_range_ev: options.spectral_range_ev,
        exact_exchange: options.exact_exchange,
        y_j: options.y_j,
        y_k: options.y_k,
        n_active_alpha_occupied: alpha.charges.nocc(),
        n_active_alpha_virtual: alpha.charges.nvirt(),
        n_active_beta_occupied: beta.charges.nocc(),
        n_active_beta_virtual: beta.charges.nvirt(),
        n_primary_configurations: selected.n_primary,
        n_perturbative_configurations: selected.n_perturbative,
        configurations: selected
            .entries
            .iter()
            .map(|entry| entry.configuration.clone())
            .collect(),
        alpha_orbital_labels: frontier_labels(
            input.alpha_mo_energies,
            input.alpha_occupied_orbitals,
            "a",
        ),
        beta_orbital_labels: frontier_labels(
            input.beta_mo_energies,
            input.beta_occupied_orbitals,
            "b",
        ),
        alpha_orbital_interpretations: alpha_interpretations
            .into_iter()
            .map(|item| item.label)
            .collect(),
        beta_orbital_interpretations: beta_interpretations
            .into_iter()
            .map(|item| item.label)
            .collect(),
        excitation_energies,
        eigenvectors,
        transition_dipoles,
        oscillator_strengths,
        diagnostics: StddftDiagnostics {
            max_transition_charge_sum_abs: alpha
                .charges
                .max_transition_charge_sum_abs
                .max(beta.charges.max_transition_charge_sum_abs),
            max_orbital_norm_deviation: alpha
                .charges
                .max_orbital_norm_deviation
                .max(beta.charges.max_orbital_norm_deviation),
            gamma_j_symmetry_error: kernels.gamma_j_symmetry_error,
            gamma_k_symmetry_error: kernels.gamma_k_symmetry_error,
            average_pt2_lowering: selected.average_pt2_lowering,
            maximum_pt2_lowering: selected.maximum_pt2_lowering,
            minimum_eigenvalue: solved.minimum_eigenvalue,
            minimum_a_minus_b_eigenvalue: solved.minimum_a_minus_b_eigenvalue,
            minimum_casida_eigenvalue: solved.minimum_casida_eigenvalue,
            davidson_iterations: solved.davidson_iterations,
        },
    })
}

/// Run unrestricted simplified response from a converged global-hybrid UKS state.
pub fn stddft_spectrum_from_uks(
    molecule: &mut Molecule,
    result: &UksResult,
    options: StddftOptions,
    functional_name: &str,
) -> Result<UnrestrictedStddftResult> {
    ensure!(result.range_separation.is_none(),
        "sTDA/sTD-DFT parameterization for range-separated references is not yet supported");
    ensure!(
        result.converged,
        "sTDA/sTD-DFT requires a converged UKS reference"
    );
    ensure!(
        result.exact_exchange_fraction > 0.0,
        "simplified response with normal UKS currently requires a global-hybrid functional"
    );
    ensure!(
        (options.exact_exchange - result.exact_exchange_fraction).abs() <= 1.0e-12,
        "sTD-DFT exact-exchange fraction ({}) differs from the UKS functional ({})",
        options.exact_exchange,
        result.exact_exchange_fraction
    );
    let ao_to_atom = ao_to_atom_mapping(molecule, result.basis_representation);
    let atom_labels = molecule
        .atom
        .iter()
        .map(|atom| atom.element.clone())
        .collect::<Vec<_>>();
    let atom_coords_bohr = molecule
        .atom
        .iter()
        .map(|atom| atom.coord)
        .collect::<Vec<_>>();
    let dipoles = ao_dipole_matrices(molecule, result.basis_representation)
        .context("failed to build unrestricted sTDA/sTD-DFT AO dipoles")?;
    let orbital_source = format!("Behemoth UKS {functional_name}");
    unrestricted_stddft_spectrum(
        UnrestrictedStddftInput {
            overlap: &result.overlap,
            alpha_coefficients: &result.alpha_molecular_orbitals,
            beta_coefficients: &result.beta_molecular_orbitals,
            alpha_occupied_orbitals: result.alpha_electrons,
            beta_occupied_orbitals: result.beta_electrons,
            alpha_mo_energies: &result.alpha_orbital_energies,
            beta_mo_energies: &result.beta_orbital_energies,
            ao_to_atom: &ao_to_atom,
            atom_labels: &atom_labels,
            atom_coords_bohr: &atom_coords_bohr,
            ao_kinds: None,
            atomic_hardnesses: None,
            dipole_matrices: Some([&dipoles[0], &dipoles[1], &dipoles[2]]),
            orbital_source: &orbital_source,
        },
        options,
    )
}

fn validate_input(input: &UnrestrictedStddftInput<'_>, options: &StddftOptions) -> Result<()> {
    let (alpha_aos, alpha_orbitals) = input.alpha_coefficients.dim();
    let (beta_aos, beta_orbitals) = input.beta_coefficients.dim();
    ensure!(
        alpha_aos == beta_aos && input.overlap.dim() == (alpha_aos, alpha_aos),
        "unrestricted sTDA/sTD-DFT alpha/beta orbitals and overlap do not match"
    );
    ensure!(
        input.alpha_mo_energies.len() == alpha_orbitals
            && input.beta_mo_energies.len() == beta_orbitals,
        "unrestricted sTDA/sTD-DFT orbital energies and coefficients do not match"
    );
    ensure!(
        input.alpha_occupied_orbitals > 0
            && input.alpha_occupied_orbitals < alpha_orbitals
            && input.beta_occupied_orbitals > 0
            && input.beta_occupied_orbitals < beta_orbitals,
        "unrestricted sTDA/sTD-DFT requires occupied and virtual orbitals in both spins"
    );
    ensure!(
        input.ao_to_atom.len() >= alpha_aos,
        "unrestricted sTDA/sTD-DFT AO-to-atom mapping is too short"
    );
    ensure!(
        input.atom_labels.len() == input.atom_coords_bohr.len() && !input.atom_labels.is_empty(),
        "unrestricted sTDA/sTD-DFT atom labels and coordinates do not match"
    );
    ensure!(
        options.occ_threshold >= 0.0 && options.virtual_threshold >= 0.0,
        "unrestricted sTDA/sTD-DFT orbital thresholds must be non-negative"
    );
    if let Some(dipoles) = input.dipole_matrices {
        for matrix in dipoles {
            ensure!(
                matrix.dim() == (alpha_aos, alpha_aos),
                "unrestricted sTDA/sTD-DFT AO dipole dimensions do not match the basis"
            );
        }
    }
    Ok(())
}

fn select_active_orbitals(
    energies: &[f64],
    occupied_count: usize,
    options: &StddftOptions,
    spin: &str,
) -> Result<ActiveOrbitals> {
    let mut occupied = (0..occupied_count).collect::<Vec<_>>();
    let mut virtuals = (occupied_count..energies.len()).collect::<Vec<_>>();
    occupied.sort_by(|&left, &right| energies[left].total_cmp(&energies[right]));
    virtuals.sort_by(|&left, &right| energies[left].total_cmp(&energies[right]));
    let homo = occupied
        .iter()
        .map(|&orbital| energies[orbital])
        .fold(f64::NEG_INFINITY, f64::max);
    let lumo = virtuals
        .iter()
        .map(|&orbital| energies[orbital])
        .fold(f64::INFINITY, f64::min);
    let window =
        2.0 * (1.0 + 0.8 * options.exact_exchange) * options.spectral_range_ev * EV_TO_HARTREE;
    occupied.retain(|&orbital| energies[orbital] > lumo - window);
    virtuals.retain(|&orbital| energies[orbital] < homo + window);
    ensure!(
        !occupied.is_empty() && !virtuals.is_empty(),
        "unrestricted sTDA automatic {spin} active space is empty"
    );
    Ok(ActiveOrbitals { occupied, virtuals })
}

fn workspace<'a>(
    spin: StddftOrbitalSpin,
    alpha: &'a SpinWorkspace,
    beta: &'a SpinWorkspace,
) -> &'a SpinWorkspace {
    match spin {
        StddftOrbitalSpin::Alpha => alpha,
        StddftOrbitalSpin::Beta => beta,
    }
}

fn transition_coupling(
    left: &SelectedEntry,
    right: &SelectedEntry,
    alpha: &SpinWorkspace,
    beta: &SpinWorkspace,
) -> f64 {
    let left_workspace = workspace(left.spin, alpha, beta);
    let right_workspace = workspace(right.spin, alpha, beta);
    let left_ia = left_workspace
        .charges
        .q_ia_index(left.occupied_local, left.virtual_local);
    let right_ia = right_workspace
        .charges
        .q_ia_index(right.occupied_local, right.virtual_local);
    let direct = left_workspace
        .contracted
        .transition_rows()
        .row(left_ia)
        .dot(&right_workspace.charges.q_ia.row(right_ia));
    let exchange = if left.spin == right.spin {
        left_workspace.contracted.exchange_term(
            &left_workspace.charges,
            left.occupied_local,
            left.virtual_local,
            right.occupied_local,
            right.virtual_local,
        )
    } else {
        0.0
    };
    direct - exchange
}

fn diagonal_entry(
    spin: StddftOrbitalSpin,
    occupied_local: usize,
    virtual_local: usize,
    input: &UnrestrictedStddftInput<'_>,
    options: &StddftOptions,
    alpha: &SpinWorkspace,
    beta: &SpinWorkspace,
) -> Option<SelectedEntry> {
    let spin_workspace = workspace(spin, alpha, beta);
    let occupied = spin_workspace.charges.occupied[occupied_local];
    let virtual_orbital = spin_workspace.charges.virtuals[virtual_local];
    let energies = match spin {
        StddftOrbitalSpin::Alpha => input.alpha_mo_energies,
        StddftOrbitalSpin::Beta => input.beta_mo_energies,
    };
    let energy_gap = energies[virtual_orbital] - energies[occupied];
    if energy_gap <= 0.0 {
        return None;
    }
    let direct = spin_workspace.contracted.transition_term(
        &spin_workspace.charges,
        occupied_local,
        virtual_local,
        occupied_local,
        virtual_local,
    );
    let exchange = spin_workspace.contracted.exchange_term(
        &spin_workspace.charges,
        occupied_local,
        virtual_local,
        occupied_local,
        virtual_local,
    );
    let mut diagonal_energy = energy_gap + direct - exchange;
    if options.apply_local_correction {
        let maximum = options.local_correction_max_ev * EV_TO_HARTREE;
        let sigma = options.local_correction_sigma_ev * EV_TO_HARTREE;
        diagonal_energy += maximum / (1.0 + (direct / sigma).powi(4));
    }
    Some(SelectedEntry {
        spin,
        occupied_local,
        virtual_local,
        configuration: UnrestrictedStddftConfiguration {
            spin,
            occupied,
            virtual_orbital,
            energy_gap,
            diagonal_energy,
            origin: StddftConfigurationOrigin::EnergyWindow,
        },
    })
}

fn select_configurations(
    input: &UnrestrictedStddftInput<'_>,
    options: &StddftOptions,
    alpha: &SpinWorkspace,
    beta: &SpinWorkspace,
) -> Result<SelectedConfigurations> {
    let emax = options.spectral_range_ev * EV_TO_HARTREE;
    let ceiling = options
        .secondary_energy_ceiling_ev
        .map(|energy| energy * EV_TO_HARTREE)
        .unwrap_or(f64::INFINITY);
    let mut primary = Vec::new();
    let mut secondary = Vec::new();
    for spin in [StddftOrbitalSpin::Alpha, StddftOrbitalSpin::Beta] {
        let spin_workspace = workspace(spin, alpha, beta);
        for occupied_local in 0..spin_workspace.charges.nocc() {
            for virtual_local in 0..spin_workspace.charges.nvirt() {
                let Some(entry) = diagonal_entry(
                    spin,
                    occupied_local,
                    virtual_local,
                    input,
                    options,
                    alpha,
                    beta,
                ) else {
                    continue;
                };
                if entry.configuration.diagonal_energy <= emax {
                    primary.push(entry);
                } else if entry.configuration.diagonal_energy < ceiling {
                    secondary.push(entry);
                }
            }
        }
    }
    ensure!(
        !primary.is_empty(),
        "unrestricted sTDA primary configuration space is empty; increase spectral_range_ev"
    );
    primary.sort_by(|left, right| {
        left.configuration
            .diagonal_energy
            .total_cmp(&right.configuration.diagonal_energy)
    });
    let n_primary = primary.len();
    let mut pt2_lowering = vec![0.0_f64; n_primary];
    let mut included_secondary = Vec::new();
    for mut candidate in secondary {
        let mut contributions = vec![0.0_f64; n_primary];
        for (index, reference) in primary.iter().enumerate() {
            let coupling = transition_coupling(&candidate, reference, alpha, beta);
            let denominator = candidate.configuration.diagonal_energy
                - reference.configuration.diagonal_energy
                + 1.0e-10;
            contributions[index] = coupling * coupling / denominator;
        }
        if contributions.iter().sum::<f64>() > options.perturbative_threshold {
            candidate.configuration.origin = StddftConfigurationOrigin::PerturbativeSelection;
            included_secondary.push(candidate);
        } else {
            for (target, contribution) in pt2_lowering.iter_mut().zip(contributions) {
                *target += contribution;
            }
        }
    }
    for (entry, lowering) in primary.iter_mut().zip(&pt2_lowering) {
        entry.configuration.diagonal_energy -= lowering;
    }
    let average_pt2_lowering = pt2_lowering.iter().sum::<f64>() / n_primary as f64;
    let maximum_pt2_lowering = pt2_lowering.iter().copied().fold(0.0_f64, f64::max);
    let n_perturbative = included_secondary.len();
    primary.extend(included_secondary);
    Ok(SelectedConfigurations {
        entries: primary,
        n_primary,
        n_perturbative,
        average_pt2_lowering,
        maximum_pt2_lowering,
    })
}

fn build_a_matrix(
    alpha: &SpinWorkspace,
    beta: &SpinWorkspace,
    selected: &SelectedConfigurations,
) -> Array2<f64> {
    let dimension = selected.entries.len();
    let mut matrix = Array2::<f64>::zeros((dimension, dimension));
    for row in 0..dimension {
        matrix[(row, row)] = selected.entries[row].configuration.diagonal_energy;
        for column in 0..row {
            let value = transition_coupling(
                &selected.entries[row],
                &selected.entries[column],
                alpha,
                beta,
            );
            matrix[(row, column)] = value;
            matrix[(column, row)] = value;
        }
    }
    matrix
}

fn build_b_matrix(
    options: &StddftOptions,
    alpha: &SpinWorkspace,
    beta: &SpinWorkspace,
    selected: &SelectedConfigurations,
) -> Array2<f64> {
    let dimension = selected.entries.len();
    let mut matrix = Array2::<f64>::zeros((dimension, dimension));
    for row in 0..dimension {
        let left = &selected.entries[row];
        let left_workspace = workspace(left.spin, alpha, beta);
        let left_ia = left_workspace
            .charges
            .q_ia_index(left.occupied_local, left.virtual_local);
        for column in 0..=row {
            let right = &selected.entries[column];
            let right_workspace = workspace(right.spin, alpha, beta);
            let right_ia = right_workspace
                .charges
                .q_ia_index(right.occupied_local, right.virtual_local);
            let direct = left_workspace
                .contracted
                .transition_rows()
                .row(left_ia)
                .dot(&right_workspace.charges.q_ia.row(right_ia));
            let crossed_exchange = if left.spin == right.spin {
                left_workspace.contracted.transition_term(
                    &left_workspace.charges,
                    left.occupied_local,
                    right.virtual_local,
                    right.occupied_local,
                    left.virtual_local,
                )
            } else {
                0.0
            };
            let value = direct - options.exact_exchange * crossed_exchange;
            matrix[(row, column)] = value;
            matrix[(column, row)] = value;
        }
    }
    matrix
}

struct DenseOperator {
    matrix: Array2<f64>,
}

impl DavidsonOperator for DenseOperator {
    fn dimension(&self) -> usize {
        self.matrix.nrows()
    }

    fn diagonal(&self) -> Result<Array1<f64>> {
        Ok(self.matrix.diag().to_owned())
    }

    fn apply(&self, x: &Array1<f64>) -> Result<Array1<f64>> {
        Ok(self.matrix.dot(x))
    }

    fn apply_block(&self, x: &Array2<f64>) -> Result<Array2<f64>> {
        Ok(self.matrix.dot(x))
    }
}

fn solve_response(
    options: &StddftOptions,
    a: Array2<f64>,
    b: Option<Array2<f64>>,
) -> Result<SolvedMatrix> {
    ensure!(
        a.nrows() > 0 && a.nrows() == a.ncols(),
        "empty unrestricted response matrix"
    );
    if let Some(b) = b {
        ensure!(
            options.solver == StddftSolver::Dense,
            "unrestricted sTD-DFT currently requires the dense Casida solver"
        );
        return solve_coupled(options, a, b);
    }
    match options.solver {
        StddftSolver::Dense => {
            let linalg = LinAlg::new(Backend::Auto)?;
            let (eigenvalues, eigenvectors) = linalg.eigh_divide_conquer(&a)?;
            let minimum = eigenvalues[0];
            if minimum < -options.stability_tolerance {
                bail!(
                    "unrestricted sTDA A matrix is unstable: lowest eigenvalue = {minimum} Hartree"
                );
            }
            Ok(SolvedMatrix {
                eigenvalues: eigenvalues.to_vec(),
                eigenvectors,
                minimum_eigenvalue: minimum,
                minimum_a_minus_b_eigenvalue: None,
                minimum_casida_eigenvalue: None,
                davidson_iterations: None,
            })
        }
        StddftSolver::Davidson => {
            let operator = DenseOperator { matrix: a };
            let roots = options
                .number_of_roots
                .unwrap_or_else(|| operator.dimension().min(20))
                .min(operator.dimension());
            ensure!(
                roots > 0,
                "unrestricted sTDA Davidson requires at least one root"
            );
            let result = davidson_lowest(
                &operator,
                roots,
                DavidsonOptions {
                    max_iter: options.davidson_max_iterations,
                    tolerance: options.davidson_tolerance,
                    ..DavidsonOptions::default()
                },
            )?;
            ensure!(
                result.converged,
                "unrestricted sTDA Davidson did not converge"
            );
            Ok(SolvedMatrix {
                minimum_eigenvalue: result.eigenvalues[0],
                eigenvalues: result.eigenvalues.to_vec(),
                eigenvectors: result.eigenvectors,
                minimum_a_minus_b_eigenvalue: None,
                minimum_casida_eigenvalue: None,
                davidson_iterations: Some(result.iterations),
            })
        }
    }
}

fn solve_coupled(options: &StddftOptions, a: Array2<f64>, b: Array2<f64>) -> Result<SolvedMatrix> {
    let linalg = LinAlg::new(Backend::Auto)?;
    let (a_eigenvalues, _) = linalg.eigh_divide_conquer(&a)?;
    let minimum_a = a_eigenvalues[0];
    if minimum_a < -options.stability_tolerance {
        bail!("unrestricted sTD-DFT A matrix is unstable: lowest eigenvalue = {minimum_a}");
    }
    let a_minus_b = &a - &b;
    let a_plus_b = &a + &b;
    let (amb_eigenvalues, amb_eigenvectors) = linalg.eigh_divide_conquer(&a_minus_b)?;
    let minimum_amb = amb_eigenvalues[0];
    if minimum_amb < -options.stability_tolerance {
        bail!("unrestricted sTD-DFT is unstable: lowest A-B eigenvalue = {minimum_amb}");
    }
    let dimension = a.nrows();
    let mut root_diagonal = Array2::<f64>::zeros((dimension, dimension));
    for index in 0..dimension {
        root_diagonal[(index, index)] = amb_eigenvalues[index].max(0.0).sqrt();
    }
    let root_amb = amb_eigenvectors
        .dot(&root_diagonal)
        .dot(&amb_eigenvectors.t());
    let mut casida = root_amb.dot(&a_plus_b.dot(&root_amb));
    for row in 0..dimension {
        for column in 0..row {
            let value = 0.5 * (casida[(row, column)] + casida[(column, row)]);
            casida[(row, column)] = value;
            casida[(column, row)] = value;
        }
    }
    let (casida_values, casida_vectors) = linalg.eigh_divide_conquer(&casida)?;
    let minimum_casida = casida_values[0];
    if minimum_casida < -options.stability_tolerance.powi(2) {
        bail!("unrestricted sTD-DFT Casida matrix is unstable: {minimum_casida}");
    }
    let eigenvalues = casida_values
        .iter()
        .map(|&value| value.max(0.0).sqrt())
        .collect::<Vec<_>>();
    let mut transition_vectors = root_amb.dot(&casida_vectors);
    for root in 0..transition_vectors.ncols() {
        if eigenvalues[root] > options.stability_tolerance {
            transition_vectors
                .column_mut(root)
                .mapv_inplace(|value| value / eigenvalues[root].sqrt());
        }
    }
    Ok(SolvedMatrix {
        eigenvalues,
        eigenvectors: transition_vectors,
        minimum_eigenvalue: minimum_a,
        minimum_a_minus_b_eigenvalue: Some(minimum_amb),
        minimum_casida_eigenvalue: Some(minimum_casida),
        davidson_iterations: None,
    })
}

fn transition_properties(
    input: &UnrestrictedStddftInput<'_>,
    alpha: &SpinWorkspace,
    beta: &SpinWorkspace,
    selected: &SelectedConfigurations,
    energies: &[f64],
    vectors: &Array2<f64>,
) -> Result<(Option<Vec<[f64; 3]>>, Option<Vec<f64>>)> {
    ensure!(
        vectors.dim() == (selected.entries.len(), energies.len()),
        "unrestricted simplified-response vectors have inconsistent dimensions"
    );
    let Some(ao_dipoles) = input.dipole_matrices else {
        return Ok((None, None));
    };
    let alpha_dipoles = transformed_dipoles(input.alpha_coefficients, &alpha.charges, ao_dipoles);
    let beta_dipoles = transformed_dipoles(input.beta_coefficients, &beta.charges, ao_dipoles);
    let mut dipoles = Vec::with_capacity(energies.len());
    let mut strengths = Vec::with_capacity(energies.len());
    for (root, &energy) in energies.iter().enumerate() {
        let mut dipole = [0.0; 3];
        for (configuration, entry) in selected.entries.iter().enumerate() {
            let source = match entry.spin {
                StddftOrbitalSpin::Alpha => &alpha_dipoles,
                StddftOrbitalSpin::Beta => &beta_dipoles,
            };
            for component in 0..3 {
                dipole[component] += vectors[(configuration, root)]
                    * source[component][(entry.occupied_local, entry.virtual_local)];
            }
        }
        let norm_squared = dipole.iter().map(|value| value * value).sum::<f64>();
        dipoles.push(dipole);
        strengths.push((2.0 / 3.0) * energy.max(0.0) * norm_squared);
    }
    Ok((Some(dipoles), Some(strengths)))
}

fn transformed_dipoles(
    coefficients: &Array2<f64>,
    charges: &LowdinChargeWorkspace,
    ao_dipoles: [&Array2<f64>; 3],
) -> [Array2<f64>; 3] {
    let mut occupied = Array2::<f64>::zeros((coefficients.nrows(), charges.nocc()));
    let mut virtuals = Array2::<f64>::zeros((coefficients.nrows(), charges.nvirt()));
    for (local, &global) in charges.occupied.iter().enumerate() {
        occupied
            .column_mut(local)
            .assign(&coefficients.column(global));
    }
    for (local, &global) in charges.virtuals.iter().enumerate() {
        virtuals
            .column_mut(local)
            .assign(&coefficients.column(global));
    }
    ao_dipoles.map(|operator| occupied.t().dot(&operator.dot(&virtuals)))
}

fn reporting_occupations(number_of_orbitals: usize, occupied: usize) -> Vec<f64> {
    let mut occupations = vec![0.0; number_of_orbitals];
    occupations[..occupied].fill(2.0);
    occupations
}

fn frontier_labels(energies: &[f64], occupied_count: usize, spin: &str) -> Vec<String> {
    let mut labels = (0..energies.len())
        .map(|orbital| format!("orb{}{}", orbital + 1, spin))
        .collect::<Vec<_>>();
    let mut occupied = (0..occupied_count).collect::<Vec<_>>();
    let mut virtuals = (occupied_count..energies.len()).collect::<Vec<_>>();
    occupied.sort_by(|&left, &right| energies[left].total_cmp(&energies[right]));
    virtuals.sort_by(|&left, &right| energies[left].total_cmp(&energies[right]));
    let nocc = occupied.len();
    for (position, orbital) in occupied.into_iter().enumerate() {
        let offset = nocc - position - 1;
        labels[orbital] = if offset == 0 {
            format!("HOMO{spin}")
        } else {
            format!("HOMO-{offset}{spin}")
        };
    }
    for (offset, orbital) in virtuals.into_iter().enumerate() {
        labels[orbital] = if offset == 0 {
            format!("LUMO{spin}")
        } else {
            format!("LUMO+{offset}{spin}")
        };
    }
    labels
}

#[cfg(test)]
mod tests {
    use anyhow::Result;
    use ndarray::{array, Array2};

    use super::*;
    use crate::hamiltonian::stddft::{stddft_spectrum, StddftSpinChannel};

    /// The unrestricted spin-orbital equations must not introduce a new
    /// closed-shell model.  With identical alpha/beta orbitals, symmetric and
    /// antisymmetric alpha/beta combinations are exactly the established
    /// restricted singlet and triplet blocks, respectively.  This checks the
    /// identity end-to-end for both A-only and coupled A/B response.
    #[test]
    fn unrestricted_closed_shell_limit_matches_restricted_singlet_and_triplet() -> Result<()> {
        let overlap = identity(2);
        let inv_sqrt_two = 1.0 / 2.0_f64.sqrt();
        let coefficients = array![[inv_sqrt_two, inv_sqrt_two], [inv_sqrt_two, -inv_sqrt_two]];
        let occupations = vec![2.0, 0.0];
        let energies = vec![-0.4, 0.1];
        let ao_to_atom = vec![0, 1];
        let labels = vec!["H".to_string(), "H".to_string()];
        let coordinates = vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        let hardnesses = vec![0.5, 0.5];

        for response_mode in [StddftResponseMode::Stda, StddftResponseMode::Stddft] {
            let options = StddftOptions {
                response_mode,
                spectral_range_ev: 30.0,
                exact_exchange: 0.5,
                y_j: 4.0,
                y_k: 2.0,
                hardness_source: StddftHardnessSource::Input,
                apply_local_correction: false,
                number_of_roots: None,
                ..StddftOptions::default()
            };
            let restricted = |spin_channel| {
                stddft_spectrum(
                    StddftInput {
                        overlap: &overlap,
                        coefficients: &coefficients,
                        occupations: &occupations,
                        mo_energies: &energies,
                        ao_to_atom: &ao_to_atom,
                        atom_labels: &labels,
                        atom_coords_bohr: &coordinates,
                        ao_kinds: None,
                        atomic_hardnesses: Some(&hardnesses),
                        dipole_matrices: None,
                        orbital_source: "closed-shell-limit test",
                    },
                    StddftOptions {
                        spin_channel,
                        ..options.clone()
                    },
                )
            };
            let singlet = restricted(StddftSpinChannel::Singlet)?;
            let triplet = restricted(StddftSpinChannel::Triplet)?;
            let unrestricted = unrestricted_stddft_spectrum(
                UnrestrictedStddftInput {
                    overlap: &overlap,
                    alpha_coefficients: &coefficients,
                    beta_coefficients: &coefficients,
                    alpha_occupied_orbitals: 1,
                    beta_occupied_orbitals: 1,
                    alpha_mo_energies: &energies,
                    beta_mo_energies: &energies,
                    ao_to_atom: &ao_to_atom,
                    atom_labels: &labels,
                    atom_coords_bohr: &coordinates,
                    ao_kinds: None,
                    atomic_hardnesses: Some(&hardnesses),
                    dipole_matrices: None,
                    orbital_source: "closed-shell-limit test",
                },
                options,
            )?;

            assert_eq!(unrestricted.configurations.len(), 2);
            let mut expected = vec![
                singlet.excitation_energies[0],
                triplet.excitation_energies[0],
            ];
            expected.sort_by(f64::total_cmp);
            assert_eq!(unrestricted.excitation_energies.len(), 2);
            for (actual, expected) in unrestricted.excitation_energies.iter().zip(expected) {
                assert!((actual - expected).abs() < 2.0e-11);
            }
            let report = unrestricted.format_report();
            assert!(
                report.contains("WARNING: OPEN-SHELL sTDA/sTD-DFT PARAMETERS HAVE NOT BEEN FIT")
            );
            assert!(report.contains("DO NOT TRUST THESE RESULTS QUANTITATIVELY"));
        }
        Ok(())
    }

    fn identity(dimension: usize) -> Array2<f64> {
        let mut matrix = Array2::<f64>::zeros((dimension, dimension));
        for index in 0..dimension {
            matrix[(index, index)] = 1.0;
        }
        matrix
    }
}
