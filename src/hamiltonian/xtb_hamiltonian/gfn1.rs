//! GFN1-xTB energy + analytic gradients (closed-shell + ROHF/UHF).
//!
//! All energies returned by xtb_energy_closed_shell are in Hartree.
//! The input geometry stored in `Molecule` is assumed to already be in bohr
//!
//! Total energy decomposition:
//! - `Erep`: pairwise zeroth-order repulsion energy.
//! - `Edisp`: D3-like dispersion term with coordination-number weighting.
//! - `Eelec = E0th + E2nd + E3rd` where
//!   - `E0th = Tr[P H0]`
//!   - `E2nd = 1/2 · q_sh^T G q_sh`
//!   - `E3rd = 1/3 · Σ_A (q_A^3 Γ_A)`
//! - `Etot = Eelec + Erep + Edisp`

use anyhow::{anyhow, bail, Result};
use ndarray::Array2;
use rayon::prelude::*;

use crate::molecule::{InitialGuess, MethodStruct, Molecule, ScfMixer};
use crate::properties::{
    localization::{pipek_mezey_localize, LocalizationResult, PipekMezeyOptions},
    localized_orbital_analysis::{
        analyze_localized_orbitals, AoAngularKind, LocalizedOrbitalAnalysis,
        LocalizedOrbitalAnalysisInput, LocalizedOrbitalAnalysisOptions,
    },
    population_analysis, PopulationAnalysisInput,
};
use crate::solver::fermi::fermi_entropy_term_hartree;

use super::core::{
    atom_core_charges_from_xtb_mol, build_xtb_mol_from_molecule,
    build_xtb_mol_from_molecule_unrestricted, damp_charges, density_matrix_from_c,
    dipole_matrices_array2, dist_idx, dot_mat, fock_matrix, gamma_matrix,
    grimme_shell_charge_guess, overlap_matrix, overlap_shell_sao_value_and_grad, rmsdq,
    shell_ao_count, update_dists, update_shell_atom_charges, Distances, Shell, XtbMol,
};
use super::params::{refc6_idx, refcn_idx, XtbParams};
use super::SpinPol;

pub use super::gfn1_rhf::{
    gfn1_energy_closed_shell, gfn1_energy_closed_shell_with_restart,
    gfn1_energy_gradient_closed_shell, gfn1_energy_gradient_closed_shell_with_restart,
};
pub use super::gfn1_rohf::{gfn1_energy_gradient_rohf, gfn1_energy_gradient_rohf_with_restart};
pub use super::gfn1_spin_separated_charge_uhf::{
    gfn1_energy_gradient_spin_separated_charge_uhf,
    gfn1_energy_gradient_spin_separated_charge_uhf_with_restart,
};
pub use super::gfn1_total_charge_uhf::{
    gfn1_energy_gradient_total_charge_uhf, gfn1_energy_gradient_total_charge_uhf_with_restart,
};

#[derive(Debug, Clone)]
pub struct XtbEnergy {
    pub e_total: f64,
    pub e_elec: f64,
    pub e1: f64,
    pub e2: f64,
    pub e3: f64,
    pub e_rep: f64,
    pub e_disp: f64,
    pub embedding_energy: f64,
    pub point_charge_gradient: Option<Vec<[f64; 3]>>,
    pub thermal: Option<XtbElectronicThermal>,
    pub charges_atom: Vec<f64>,
    pub charges_shell: Vec<f64>,
    pub spin_charges: Option<XtbSpinCharges>,
    pub mo_energies: Vec<f64>,
    pub scf_iterations: usize,
    pub scf_report: ScfReport,
    pub scf_data: Option<PopulationAnalysisInput>,
    pub wavefunction: Option<XtbWavefunction>,
}

#[derive(Debug, Clone)]
pub struct XtbElectronicThermal {
    pub temperature_k: f64,
    pub entropy_hartree_per_k: f64,
    pub entropy_term_hartree: f64,
    pub electronic_internal_energy: f64,
    pub total_internal_energy: f64,
    pub electronic_free_energy: f64,
    pub total_free_energy: f64,
    pub electronic_zero_temp_extrapolated: f64,
    pub total_zero_temp_extrapolated: f64,
}

pub(super) fn electronic_thermal_correction(
    temp_k: f64,
    occ_alpha: &[f64],
    occ_beta: &[f64],
    electronic_internal_energy: f64,
    total_internal_energy: f64,
) -> Option<XtbElectronicThermal> {
    if temp_k <= 0.0 {
        return None;
    }
    let entropy_term_hartree = fermi_entropy_term_hartree(&[occ_alpha, occ_beta], temp_k);
    let entropy_hartree_per_k = entropy_term_hartree / temp_k;
    Some(XtbElectronicThermal {
        temperature_k: temp_k,
        entropy_hartree_per_k,
        entropy_term_hartree,
        electronic_internal_energy,
        total_internal_energy,
        electronic_free_energy: electronic_internal_energy - entropy_term_hartree,
        total_free_energy: total_internal_energy - entropy_term_hartree,
        electronic_zero_temp_extrapolated: electronic_internal_energy - 0.5 * entropy_term_hartree,
        total_zero_temp_extrapolated: total_internal_energy - 0.5 * entropy_term_hartree,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScfInitialGuessKind {
    H0Diag,
    Grimme,
    RestartCharges,
}

#[derive(Debug, Clone)]
pub struct ScfReport {
    pub converged: bool,
    pub iterations: usize,
    pub final_energy_change: f64,
    pub final_charge_rms: f64,
    pub mixer: ScfMixer,
    pub initial_guess_kind: ScfInitialGuessKind,
    pub fallback_count: usize,
    pub warnings: Vec<String>,
}

pub(super) fn scf_report_from_method(
    method: &MethodStruct,
    restart: Option<&XtbScfRestart>,
    iterations: usize,
    final_energy_change: f64,
    final_charge_rms: f64,
) -> ScfReport {
    let initial_guess_kind = if restart.is_some() {
        ScfInitialGuessKind::RestartCharges
    } else {
        match method.initial_guess {
            InitialGuess::H0Diag => ScfInitialGuessKind::H0Diag,
            InitialGuess::Grimme => ScfInitialGuessKind::Grimme,
        }
    };

    ScfReport {
        converged: true,
        iterations,
        final_energy_change,
        final_charge_rms,
        mixer: method.scf_mixer,
        initial_guess_kind,
        fallback_count: 0,
        warnings: Vec::new(),
    }
}

#[derive(Debug, Clone)]
pub struct XtbSpinCharges {
    pub charges_atom_alpha: Vec<f64>,
    pub charges_shell_alpha: Vec<f64>,
    pub charges_atom_beta: Vec<f64>,
    pub charges_shell_beta: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct XtbScfRestart {
    pub charges_atom: Vec<f64>,
    pub charges_shell: Vec<f64>,
    pub spin_charges: Option<XtbSpinCharges>,
}

impl XtbScfRestart {
    pub fn from_energy(energy: &XtbEnergy) -> Self {
        Self {
            charges_atom: energy.charges_atom.clone(),
            charges_shell: energy.charges_shell.clone(),
            spin_charges: energy.spin_charges.clone(),
        }
    }

    pub(super) fn assign_total_charges(
        &self,
        mol: &XtbMol,
        qsh: &mut [f64],
        qat: &mut [f64],
    ) -> Result<()> {
        if self.charges_shell.len() != mol.nshell || self.charges_atom.len() != mol.nat {
            bail!(
                "xTB SCF restart dimensions do not match current molecule (shells {} != {}, atoms {} != {})",
                self.charges_shell.len(),
                mol.nshell,
                self.charges_atom.len(),
                mol.nat
            );
        }
        qsh.copy_from_slice(&self.charges_shell);
        qat.copy_from_slice(&self.charges_atom);
        Ok(())
    }

    pub(super) fn assign_spin_charges(
        &self,
        mol: &XtbMol,
        alpha_scale: f64,
        beta_scale: f64,
        qsh_alpha: &mut [f64],
        qat_alpha: &mut [f64],
        qsh_beta: &mut [f64],
        qat_beta: &mut [f64],
    ) -> Result<()> {
        if self.charges_shell.len() != mol.nshell || self.charges_atom.len() != mol.nat {
            bail!(
                "xTB SCF restart dimensions do not match current molecule (shells {} != {}, atoms {} != {})",
                self.charges_shell.len(),
                mol.nshell,
                self.charges_atom.len(),
                mol.nat
            );
        }
        if let Some(spin) = self.spin_charges.as_ref() {
            if spin.charges_shell_alpha.len() != mol.nshell
                || spin.charges_shell_beta.len() != mol.nshell
                || spin.charges_atom_alpha.len() != mol.nat
                || spin.charges_atom_beta.len() != mol.nat
            {
                bail!("xTB spin-resolved SCF restart dimensions do not match current molecule");
            }
            qsh_alpha.copy_from_slice(&spin.charges_shell_alpha);
            qsh_beta.copy_from_slice(&spin.charges_shell_beta);
            qat_alpha.copy_from_slice(&spin.charges_atom_alpha);
            qat_beta.copy_from_slice(&spin.charges_atom_beta);
            return Ok(());
        }
        for i in 0..mol.nshell {
            qsh_alpha[i] = alpha_scale * self.charges_shell[i];
            qsh_beta[i] = beta_scale * self.charges_shell[i];
        }
        for i in 0..mol.nat {
            qat_alpha[i] = alpha_scale * self.charges_atom[i];
            qat_beta[i] = beta_scale * self.charges_atom[i];
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct XtbWavefunction {
    pub overlap: Array2<f64>,
    pub ao_to_atom: Vec<usize>,
    pub atom_labels: Vec<String>,
    pub atom_coords_bohr: Vec<[f64; 3]>,
    pub ao_kinds: Vec<AoAngularKind>,
    /// Zeroth-order xTB Hamiltonian H0 in the AO basis, retained for post-SCF corrections.
    pub h0: Array2<f64>,
    /// Final converged alpha Fock-like xTB matrix in the AO basis.
    pub fock_alpha: Array2<f64>,
    /// Final converged beta Fock-like xTB matrix in the AO basis.
    pub fock_beta: Array2<f64>,
    /// Atom-atom Coulomb kernel used for monopole orbital-density interactions.
    pub gamma_atom: Array2<f64>,
    /// Exact atom-centered AO multipole matrices, indexed by atom and Cartesian component.
    pub atom_multipoles: Option<Vec<Vec<Array2<f64>>>>,
    pub c_alpha: Array2<f64>,
    pub c_beta: Array2<f64>,
    pub occ_alpha: Vec<f64>,
    pub occ_beta: Vec<f64>,
    pub mo_energies_alpha: Vec<f64>,
    pub mo_energies_beta: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct XtbLocalizedOccupiedOrbitals {
    pub alpha: XtbLocalizedSpinOrbitals,
    pub beta: Option<XtbLocalizedSpinOrbitals>,
}

#[derive(Debug, Clone)]
pub struct XtbLocalizedSpinOrbitals {
    pub occupations: Vec<f64>,
    pub canonical_energies: Vec<f64>,
    pub localization: LocalizationResult,
    pub analysis: Option<LocalizedOrbitalAnalysis>,
}

#[derive(Debug, Clone)]
pub struct XtbLocalizationOptions {
    pub pm_options: PipekMezeyOptions,
    pub occ_threshold: f64,
    pub analysis_options: LocalizedOrbitalAnalysisOptions,
    pub print_analysis: bool,
}

impl Default for XtbLocalizationOptions {
    fn default() -> Self {
        Self {
            pm_options: PipekMezeyOptions::default(),
            occ_threshold: 1.0e-8,
            analysis_options: LocalizedOrbitalAnalysisOptions::default(),
            print_analysis: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct XtbGfn1Calculator {
    pub params: XtbParams,
    pub spinpol: SpinPol,
    pub verbosity: u8,
}

impl XtbGfn1Calculator {
    pub fn new(params: XtbParams) -> Self {
        Self {
            params,
            spinpol: SpinPol::Rhf,
            verbosity: 0,
        }
    }

    pub fn spinpol(mut self, spinpol: SpinPol) -> Self {
        self.spinpol = spinpol;
        self
    }

    pub fn verbosity(mut self, verbosity: u8) -> Self {
        self.verbosity = verbosity;
        self
    }

    pub fn energy(&self, mol: &Molecule) -> Result<XtbEnergy> {
        if self.spinpol == SpinPol::Rhf && mol.multi == 1 {
            gfn1_energy_closed_shell(mol, &self.params, self.verbosity)
        } else {
            let (energy, _) = self.energy_gradient(mol)?;
            Ok(energy)
        }
    }

    pub fn energy_gradient(&self, mol: &Molecule) -> Result<(XtbEnergy, Vec<f64>)> {
        match self.spinpol {
            SpinPol::Rhf => gfn1_energy_gradient_closed_shell(mol, &self.params, self.verbosity),
            SpinPol::Rohf => gfn1_energy_gradient_rohf(mol, &self.params, self.verbosity),
            SpinPol::Uhf => {
                gfn1_energy_gradient_spin_separated_charge_uhf(mol, &self.params, self.verbosity)
            }
            SpinPol::TotalChargeUhf => {
                gfn1_energy_gradient_total_charge_uhf(mol, &self.params, self.verbosity)
            }
        }
    }
}

impl XtbEnergy {
    pub fn total_free_energy_or_internal(&self) -> f64 {
        self.thermal
            .as_ref()
            .map(|thermal| thermal.total_free_energy)
            .unwrap_or(self.e_total)
    }

    pub fn electronic_free_energy_or_internal(&self) -> f64 {
        self.thermal
            .as_ref()
            .map(|thermal| thermal.electronic_free_energy)
            .unwrap_or(self.e_elec)
    }

    pub fn scf_restart(&self) -> XtbScfRestart {
        XtbScfRestart::from_energy(self)
    }

    pub fn population_analysis(&self) -> Result<()> {
        let scf = self
            .scf_data
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("population analysis data not available"))?;
        let mut res = population_analysis(scf)?;
        if let Some(gap) = homo_lumo_gap_from_mo(&self.mo_energies, res.n_alpha, res.n_beta) {
            res.homo_lumo_gap = Some(gap);
        }
        res.print(&scf.atom_labels, &scf.atom_z);
        Ok(())
    }

    pub fn localize_occupied_pipek_mezey(
        &self,
        options: PipekMezeyOptions,
        occ_threshold: f64,
    ) -> Result<XtbLocalizedOccupiedOrbitals> {
        self.localize_occupied_pipek_mezey_with_options(XtbLocalizationOptions {
            pm_options: options,
            occ_threshold,
            ..XtbLocalizationOptions::default()
        })
    }

    pub fn localize_occupied_pipek_mezey_with_options(
        &self,
        options: XtbLocalizationOptions,
    ) -> Result<XtbLocalizedOccupiedOrbitals> {
        let wfn = self
            .wavefunction
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("xTB wavefunction data not available"))?;
        let natoms = wfn.atom_labels.len();
        if restricted_spin_blocks_equivalent(wfn) {
            let combined_occ = wfn
                .occ_alpha
                .iter()
                .zip(wfn.occ_beta.iter())
                .map(|(a, b)| a + b)
                .collect::<Vec<_>>();
            let alpha = localize_spin_block(
                wfn,
                &wfn.c_alpha,
                &combined_occ,
                &wfn.mo_energies_alpha,
                natoms,
                &options,
                "closed-shell",
            )?;
            return Ok(XtbLocalizedOccupiedOrbitals { alpha, beta: None });
        }

        let alpha = localize_spin_block(
            wfn,
            &wfn.c_alpha,
            &wfn.occ_alpha,
            &wfn.mo_energies_alpha,
            natoms,
            &options,
            "alpha",
        )?;
        let beta = if wfn.occ_beta.iter().any(|&occ| occ > options.occ_threshold) {
            Some(localize_spin_block(
                wfn,
                &wfn.c_beta,
                &wfn.occ_beta,
                &wfn.mo_energies_beta,
                natoms,
                &options,
                "beta",
            )?)
        } else {
            None
        };
        Ok(XtbLocalizedOccupiedOrbitals { alpha, beta })
    }
}

fn restricted_spin_blocks_equivalent(wfn: &XtbWavefunction) -> bool {
    if wfn.c_alpha.dim() != wfn.c_beta.dim() || wfn.occ_alpha.len() != wfn.occ_beta.len() {
        return false;
    }
    let occ_same = wfn
        .occ_alpha
        .iter()
        .zip(wfn.occ_beta.iter())
        .all(|(a, b)| (a - b).abs() < 1.0e-12);
    if !occ_same {
        return false;
    }
    for i in 0..wfn.c_alpha.nrows() {
        for j in 0..wfn.c_alpha.ncols() {
            if (wfn.c_alpha[(i, j)] - wfn.c_beta[(i, j)]).abs() > 1.0e-12 {
                return false;
            }
        }
    }
    true
}

fn localize_spin_block(
    wfn: &XtbWavefunction,
    coefficients: &Array2<f64>,
    occupations: &[f64],
    mo_energies: &[f64],
    natoms: usize,
    options: &XtbLocalizationOptions,
    spin_label: &str,
) -> Result<XtbLocalizedSpinOrbitals> {
    let (c_occ, occ, eps_occ) = occupied_coefficient_block(
        coefficients,
        occupations,
        mo_energies,
        options.occ_threshold,
    )?;
    let localization = pipek_mezey_localize(
        &wfn.overlap,
        &c_occ,
        &wfn.ao_to_atom,
        natoms,
        options.pm_options,
    )?;
    let analysis = analyze_localized_orbitals(
        LocalizedOrbitalAnalysisInput {
            coefficients: &localization.coefficients,
            orbital_populations: &localization.orbital_populations,
            occupations: &occ,
            atom_labels: &wfn.atom_labels,
            atom_coords_bohr: Some(&wfn.atom_coords_bohr),
            ao_to_atom: &wfn.ao_to_atom,
            ao_kinds: Some(&wfn.ao_kinds),
            localization_rotation: Some(&localization.rotation),
            canonical_energies: Some(&eps_occ),
        },
        options.analysis_options,
    )?;
    if options.print_analysis {
        println!(
            "{}",
            analysis.format_table(&format!(
                "Pipek-Mezey localized occupied orbitals ({spin_label}):"
            ))
        );
    }
    Ok(XtbLocalizedSpinOrbitals {
        occupations: occ,
        canonical_energies: eps_occ,
        localization,
        analysis: Some(analysis),
    })
}

fn occupied_coefficient_block(
    coefficients: &Array2<f64>,
    occupations: &[f64],
    mo_energies: &[f64],
    occ_threshold: f64,
) -> Result<(Array2<f64>, Vec<f64>, Vec<f64>)> {
    let (nbf, norb) = coefficients.dim();
    if occupations.len() != norb {
        bail!(
            "occupation length mismatch: got {}, expected {}",
            occupations.len(),
            norb
        );
    }
    if mo_energies.len() != norb {
        bail!(
            "MO energy length mismatch: got {}, expected {}",
            mo_energies.len(),
            norb
        );
    }
    let cols = occupations
        .iter()
        .enumerate()
        .filter_map(|(i, &occ)| if occ > occ_threshold { Some(i) } else { None })
        .collect::<Vec<_>>();
    if cols.is_empty() {
        bail!("no occupied orbitals selected for localization");
    }
    let mut c_occ = Array2::<f64>::zeros((nbf, cols.len()));
    let mut occ = Vec::with_capacity(cols.len());
    let mut eps = Vec::with_capacity(cols.len());
    for (new_col, &old_col) in cols.iter().enumerate() {
        occ.push(occupations[old_col]);
        eps.push(mo_energies[old_col]);
        for mu in 0..nbf {
            c_occ[(mu, new_col)] = coefficients[(mu, old_col)];
        }
    }
    Ok((c_occ, occ, eps))
}
pub(super) fn homo_lumo_gap_from_mo(
    mo_energies: &[f64],
    n_alpha: Option<f64>,
    n_beta: Option<f64>,
) -> Option<f64> {
    let n_e = match (n_alpha, n_beta) {
        (Some(na), Some(nb)) => na + nb,
        _ => return None,
    };
    if n_e <= 0.0 {
        return None;
    }
    let n_occ = (n_e / 2.0).round() as isize;
    if n_occ <= 0 {
        return None;
    }
    let homo = (n_occ - 1) as usize;
    let lumo = n_occ as usize;
    if lumo >= mo_energies.len() {
        return None;
    }
    Some(mo_energies[lumo] - mo_energies[homo])
}

pub(super) fn ao_to_atom_from_xtb_mol(mol: &XtbMol) -> Vec<usize> {
    let mut map = vec![0usize; mol.nbf];
    for sh in &mol.shells {
        let n = shell_ao_count(sh.shtyp);
        for mu in 0..n {
            map[sh.aosh + mu] = sh.atom;
        }
    }
    map
}

pub(super) fn ao_angular_kinds_from_xtb_mol(mol: &XtbMol) -> Vec<AoAngularKind> {
    let mut kinds = vec![AoAngularKind::Other; mol.nbf];
    for sh in &mol.shells {
        match sh.shtyp {
            3 => {
                kinds[sh.aosh] = AoAngularKind::Px;
                kinds[sh.aosh + 1] = AoAngularKind::Py;
                kinds[sh.aosh + 2] = AoAngularKind::Pz;
            }
            _ => kinds[sh.aosh] = AoAngularKind::S,
        }
    }
    kinds
}

pub(super) fn atom_gamma_from_xtb_mol(mol: &XtbMol, gamma_shell: &Array2<f64>) -> Array2<f64> {
    let mut first_shell = vec![None; mol.nat];
    for (idx, sh) in mol.shells.iter().enumerate() {
        if first_shell[sh.atom].is_none() {
            first_shell[sh.atom] = Some(idx);
        }
    }
    let mut gamma_atom = Array2::<f64>::zeros((mol.nat, mol.nat));
    for a in 0..mol.nat {
        for b in 0..mol.nat {
            if let (Some(sa), Some(sb)) = (first_shell[a], first_shell[b]) {
                gamma_atom[(a, b)] = gamma_shell[(sa, sb)];
            }
        }
    }
    gamma_atom
}

pub(super) fn apply_electric_field_with_dipoles(
    h0: &mut [Vec<f64>],
    mol: &XtbMol,
    field: [f64; 3],
    dipoles: &[Array2<f64>; 3],
) {
    for mu in 0..mol.nbf {
        for nu in 0..mol.nbf {
            h0[mu][nu] += field[0] * dipoles[0][(mu, nu)]
                + field[1] * dipoles[1][(mu, nu)]
                + field[2] * dipoles[2][(mu, nu)];
        }
    }
}

pub(super) fn apply_electric_field(h0: &mut [Vec<f64>], mol: &XtbMol, field: [f64; 3]) {
    let dipoles = dipole_matrices_array2(mol, &[0.0, 0.0, 0.0]);
    apply_electric_field_with_dipoles(h0, mol, field, &dipoles);
}

pub(super) fn apply_electric_field_array2_with_dipoles(
    h0: &mut Array2<f64>,
    mol: &XtbMol,
    field: [f64; 3],
    dipoles: &[Array2<f64>; 3],
) {
    for mu in 0..mol.nbf {
        for nu in 0..mol.nbf {
            h0[(mu, nu)] += field[0] * dipoles[0][(mu, nu)]
                + field[1] * dipoles[1][(mu, nu)]
                + field[2] * dipoles[2][(mu, nu)];
        }
    }
}

pub(super) fn apply_electric_field_array2(h0: &mut Array2<f64>, mol: &XtbMol, field: [f64; 3]) {
    let dipoles = dipole_matrices_array2(mol, &[0.0, 0.0, 0.0]);
    apply_electric_field_array2_with_dipoles(h0, mol, field, &dipoles);
}

pub(super) fn nuclear_field_energy(mol: &XtbMol, field: [f64; 3]) -> f64 {
    let atom_core_z = atom_core_charges_from_xtb_mol(mol);
    let mut e = 0.0;
    for (z, r) in atom_core_z.iter().zip(mol.x_bohr.iter()) {
        e -= z * (field[0] * r[0] + field[1] * r[1] + field[2] * r[2]);
    }
    e
}

pub(super) fn add_field_gradient_elec(
    mol: &XtbMol,
    smat: &[Vec<f64>],
    pmat: &[Vec<f64>],
    field: [f64; 3],
    grad: &mut [f64],
) -> Result<()> {
    if field == [0.0, 0.0, 0.0] {
        return Ok(());
    }

    let ao_to_atom = ao_to_atom_from_xtb_mol(mol);
    let mut pop = vec![0.0f64; mol.nat];
    for mu in 0..mol.nbf {
        let at = ao_to_atom[mu];
        let mut acc = 0.0;
        for nu in 0..mol.nbf {
            acc += pmat[mu][nu] * smat[mu][nu];
        }
        pop[at] += acc;
    }
    for at in 0..mol.nat {
        for k in 0..3 {
            grad[3 * at + k] += field[k] * pop[at];
        }
    }

    for i in 0..mol.nshell {
        let sh1 = &mol.shells[i];
        let at1 = sh1.atom;
        let c1 = mol.x_bohr[at1];
        let a1 = sh1.aosh;
        let n1 = shell_ao_count(sh1.shtyp);
        for j in (i + 1)..mol.nshell {
            let sh2 = &mol.shells[j];
            let at2 = sh2.atom;
            if at1 == at2 {
                continue;
            }
            let c2 = mol.x_bohr[at2];
            let a2 = sh2.aosh;
            let n2 = shell_ao_count(sh2.shtyp);
            let rsum = [c1[0] + c2[0], c1[1] + c2[1], c1[2] + c2[2]];
            let pref = 0.5 * (field[0] * rsum[0] + field[1] * rsum[1] + field[2] * rsum[2]);
            for mu in 0..n1 {
                let mu_idx = a1 + mu;
                for nu in 0..n2 {
                    let nu_idx = a2 + nu;
                    let (_sval, d_a, d_b) =
                        overlap_shell_sao_value_and_grad(sh1, mu, &c1, sh2, nu, &c2);
                    let p = pmat[mu_idx][nu_idx];
                    for k in 0..3 {
                        grad[3 * at1 + k] += 2.0 * p * pref * d_a[k];
                        grad[3 * at2 + k] += 2.0 * p * pref * d_b[k];
                    }
                }
            }
        }
    }

    Ok(())
}

pub(super) fn scale_mat(a: &[Vec<f64>], s: f64) -> Vec<Vec<f64>> {
    let mut out = a.to_vec();
    for i in 0..a.len() {
        for j in 0..a[i].len() {
            out[i][j] *= s;
        }
    }
    out
}

/// Zeroth-order repulsion energy Erep
///
/// Equation (see parameter file comments, eq. 9 in the exercise writeup):
/// - `Erep = Σ_{A<B} Zeff_A Zeff_B / R_AB · exp(-sqrt(alpha_A alpha_B) · R_AB^{kf})`
pub(super) fn repulsion_e(mol: &XtbMol, d: &Distances, p: &XtbParams) -> f64 {
    let mut e = 0.0;
    for i in 0..mol.nat {
        for j in (i + 1)..mol.nat {
            let rij = d.rab[dist_idx(mol.nat, i, j)];
            let ai = p.alpha[mol.attyp[i]];
            let aj = p.alpha[mol.attyp[j]];
            let alpha_term = (ai * aj).sqrt();
            let zi = p.zeff[mol.attyp[i]];
            let zj = p.zeff[mol.attyp[j]];
            e += zi * zj / rij * (-alpha_term * rij.powf(p.kf)).exp();
        }
    }
    e
}

/// Coordination numbers CN_A
///
/// Equation (logistic function):
/// - `CN_A += f_AB`, `CN_B += f_AB`
/// - `f_AB = 1 / (1 + exp(-kCN * (Rcov_AB / R_AB - 1)))`
/// - `Rcov_AB = RcovDisp_A + RcovDisp_B` (scaled radii in bohr)
pub(super) fn coordination_numbers(mol: &XtbMol, d: &Distances, p: &XtbParams) -> Vec<f64> {
    let mut cns = vec![0.0f64; mol.nat];
    for i in 0..mol.nat {
        for j in (i + 1)..mol.nat {
            let rco = p.rcov_disp[mol.attyp[i]] + p.rcov_disp[mol.attyp[j]];
            let rij = d.rab[dist_idx(mol.nat, i, j)];
            let fac = 1.0 / (1.0 + (-p.kcn * (rco / rij - 1.0)).exp());
            cns[i] += fac;
            cns[j] += fac;
        }
    }
    cns
}

/// Dispersion energy Edisp.
///
/// The algorithm:
/// 1) Build CN-dependent weights
///    - `l_iA = exp(-kL * (CN_A - CN_i^A,ref)^2)`
/// 2) Interpolate `C6_AB(CN_A,CN_B)` using the weighted reference table `C6_ref`.
/// 3) Apply damping and accumulate `E6` and `E8`.
///
/// Equations:
/// - `r0 = a1 * sqrt(3 * sqrt(QA_A) * sqrt(QA_B)) + a2`
/// - `f6 = r^6 / (r^6 + r0^6)`, `f8 = r^8 / (r^8 + r0^8)`
/// - `Edisp = -(s6 * Σ C6/r^6 * f6 + s8 * Σ C8/r^8 * f8)`
pub(super) fn dispersion_e(mol: &XtbMol, d: &Distances, p: &XtbParams, cns: &[f64]) -> f64 {
    let mut lis = vec![0.0f64; p.maxrefcn * mol.nat];
    for at in 0..mol.nat {
        let t = mol.attyp[at];
        for ii in 0..p.maxrefcn {
            let refcn = p.refcn[refcn_idx(p.maxrefcn, p.nattyp, ii, t)];
            lis[ii * mol.nat + at] = (-p.kl * (cns[at] - refcn).powi(2)).exp();
        }
    }

    let mut e6 = 0.0;
    let mut e8 = 0.0;
    for j in 0..(mol.nat - 1) {
        for i in (j + 1)..mol.nat {
            let r2 = d.r2[dist_idx(mol.nat, i, j)];
            let c8ovc6 = 3.0 * p.sqrt_qa[mol.attyp[i]] * p.sqrt_qa[mol.attyp[j]];
            let rab0 = c8ovc6.sqrt();
            let r0 = p.a1 * rab0 + p.a2;
            let r6 = r2.powi(3);
            let r8 = r6 * r2;
            let fac6 = r0.powi(6);
            let fac8 = fac6 * r0 * r0;
            let t6 = 1.0 / (r6 + fac6);
            let t8 = 1.0 / (r8 + fac8);
            let f6 = r6 * t6;
            let f8 = r8 * t8;

            let ti = mol.attyp[i];
            let tj = mol.attyp[j];
            let mut sumlij = 0.0;
            let mut sumc6lij = 0.0;
            for jj in 0..p.nrefcn[tj] {
                for ii in 0..p.nrefcn[ti] {
                    let lij = lis[ii * mol.nat + i] * lis[jj * mol.nat + j];
                    sumlij += lij;
                    let c6ref = p.refc6[refc6_idx(p.maxrefcn, p.nattyp, ii, jj, ti, tj)];
                    sumc6lij += lij * c6ref;
                }
            }
            let c6 = sumc6lij / sumlij;
            e6 += c6 / r6 * f6;
            let c8 = c8ovc6 * c6;
            e8 += c8 / r8 * f8;
        }
    }
    -(p.s6 * e6 + p.s8 * e8)
}

pub(super) fn cng_idx(nx: usize, at: usize, coord: usize) -> usize {
    at * nx + coord
}

pub(super) fn lis_idx(nat: usize, i: usize, at: usize) -> usize {
    i * nat + at
}

pub(super) fn lisg_idx(nat: usize, nx: usize, i: usize, at: usize, coord: usize) -> usize {
    (i * nat + at) * nx + coord
}

pub(super) fn qshg_idx(nx: usize, sh: usize, coord: usize) -> usize {
    sh * nx + coord
}

pub(super) fn coordination_numbers_grad(mol: &XtbMol, d: &Distances, p: &XtbParams) -> Vec<f64> {
    let nx = mol.nat * 3;
    let mut cng = vec![0.0f64; mol.nat * nx];
    for i in 0..mol.nat {
        for j in (i + 1)..mol.nat {
            let rco = p.rcov_disp[mol.attyp[i]] + p.rcov_disp[mol.attyp[j]];
            let rij = d.rab[dist_idx(mol.nat, i, j)];
            let theta = (-p.kcn * (rco / rij - 1.0)).exp();
            let cnab = 1.0 / (1.0 + theta);
            let fac = -cnab * cnab * theta * p.kcn * rco / (rij * rij * rij);
            for k in 0..3 {
                let inc = (mol.x_bohr[j][k] - mol.x_bohr[i][k]) * fac;
                let coord_i = 3 * i + k;
                let coord_j = 3 * j + k;
                cng[cng_idx(nx, i, coord_j)] += inc;
                cng[cng_idx(nx, j, coord_j)] += inc;
                cng[cng_idx(nx, i, coord_i)] -= inc;
                cng[cng_idx(nx, j, coord_i)] -= inc;
            }
        }
    }
    cng
}

pub(super) fn weighting_terms_grad(
    mol: &XtbMol,
    p: &XtbParams,
    cns: &[f64],
    cng: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let nx = mol.nat * 3;
    let mut lis = vec![0.0f64; p.maxrefcn * mol.nat];
    let mut lisg = vec![0.0f64; p.maxrefcn * mol.nat * nx];
    for at in 0..mol.nat {
        let t = mol.attyp[at];
        for ii in 0..p.maxrefcn {
            let refcn = p.refcn[refcn_idx(p.maxrefcn, p.nattyp, ii, t)];
            let diff = cns[at] - refcn;
            let val = (-p.kl * diff * diff).exp();
            lis[lis_idx(mol.nat, ii, at)] = val;
            let pref = -2.0 * p.kl * diff * val;
            for coord in 0..nx {
                lisg[lisg_idx(mol.nat, nx, ii, at, coord)] = pref * cng[cng_idx(nx, at, coord)];
            }
        }
    }
    (lis, lisg)
}

#[inline(always)]
fn accumulate_dispersion_gradient_pair(
    mol: &XtbMol,
    d: &Distances,
    p: &XtbParams,
    lis: &[f64],
    lisg: &[f64],
    nx: usize,
    a: usize,
    b: usize,
    gradient: &mut [f64],
) {
    let r2 = d.r2[dist_idx(mol.nat, a, b)];
    let c8ovc6 = 3.0 * p.sqrt_qa[mol.attyp[a]] * p.sqrt_qa[mol.attyp[b]];
    let rab0 = c8ovc6.sqrt();
    let r0 = p.a1 * rab0 + p.a2;
    let r6 = r2.powi(3);
    let r8 = r6 * r2;
    let fac6 = r0.powi(6);
    let fac8 = fac6 * r0 * r0;
    let t6 = 1.0 / (r6 + fac6);
    let t8 = 1.0 / (r8 + fac8);
    let f6 = r6 * t6;
    let f8 = r8 * t8;

    let ta = mol.attyp[a];
    let tb = mol.attyp[b];
    let mut sumlij = 0.0;
    let mut sumc6lij = 0.0;
    for jj in 0..p.nrefcn[tb] {
        for ii in 0..p.nrefcn[ta] {
            let lij = lis[lis_idx(mol.nat, ii, a)] * lis[lis_idx(mol.nat, jj, b)];
            sumlij += lij;
            let c6ref = p.refc6[refc6_idx(p.maxrefcn, p.nattyp, ii, jj, ta, tb)];
            sumc6lij += lij * c6ref;
        }
    }
    let c6 = sumc6lij / sumlij;
    let fac_weight = p.s6 / r6 * f6 + p.s8 / r8 * f8 * c8ovc6;

    for coord in 0..nx {
        let mut sumdlij = 0.0;
        let mut sumc6dlij = 0.0;
        for jj in 0..p.nrefcn[tb] {
            for ii in 0..p.nrefcn[ta] {
                let dlij = lis[lis_idx(mol.nat, ii, a)] * lisg[lisg_idx(mol.nat, nx, jj, b, coord)]
                    + lis[lis_idx(mol.nat, jj, b)] * lisg[lisg_idx(mol.nat, nx, ii, a, coord)];
                sumdlij += dlij;
                let c6ref = p.refc6[refc6_idx(p.maxrefcn, p.nattyp, ii, jj, ta, tb)];
                sumc6dlij += dlij * c6ref;
            }
        }
        gradient[coord] -= fac_weight * (sumc6dlij - c6 * sumdlij) / sumlij;
    }

    let fac = c6 * (6.0 * p.s6 / r8 * f6 + 8.0 * p.s8 / (r2 * r8) * f8 * c8ovc6);
    let r2_2 = r2 * r2;
    let r2_3 = r2_2 * r2;
    let fac2 = -c6 * p.s6 / r6 * 6.0 * (r2_2 * t6 - r6 * r2_2 * t6 * t6);
    let fac3 = -c8ovc6 * c6 * p.s8 / r8 * 8.0 * (r2_3 * t8 - r8 * r6 * t8 * t8);
    let fac4 = fac + fac2 + fac3;

    for k in 0..3 {
        let inc = (mol.x_bohr[b][k] - mol.x_bohr[a][k]) * fac4;
        gradient[3 * b + k] += inc;
        gradient[3 * a + k] -= inc;
    }
}

pub(super) fn dispersion_energy_grad(
    mol: &XtbMol,
    d: &Distances,
    p: &XtbParams,
    cns: &[f64],
    cng: &[f64],
    grad: &mut [f64],
) {
    let nx = mol.nat * 3;
    let (lis, lisg) = weighting_terms_grad(mol, p, cns, cng);

    if rayon::current_num_threads() == 1 {
        for a in 0..(mol.nat - 1) {
            for b in (a + 1)..mol.nat {
                accumulate_dispersion_gradient_pair(mol, d, p, &lis, &lisg, nx, a, b, grad);
            }
        }
        return;
    }

    let dispersion_gradient = (0..(mol.nat - 1))
        .into_par_iter()
        .fold(
            || vec![0.0f64; nx],
            |mut local_gradient, a| {
                for b in (a + 1)..mol.nat {
                    accumulate_dispersion_gradient_pair(
                        mol,
                        d,
                        p,
                        &lis,
                        &lisg,
                        nx,
                        a,
                        b,
                        &mut local_gradient,
                    );
                }
                local_gradient
            },
        )
        .reduce(
            || vec![0.0f64; nx],
            |mut left, right| {
                for (target, value) in left.iter_mut().zip(right) {
                    *target += value;
                }
                left
            },
        );
    for (target, value) in grad.iter_mut().zip(dispersion_gradient) {
        *target += value;
    }
}

pub(super) fn repulsion_grad(mol: &XtbMol, d: &Distances, p: &XtbParams, grad: &mut [f64]) {
    for i in 0..mol.nat {
        for j in (i + 1)..mol.nat {
            let rij = d.rab[dist_idx(mol.nat, i, j)];
            let ai = p.alpha[mol.attyp[i]];
            let aj = p.alpha[mol.attyp[j]];
            let alpha_term = (ai * aj).sqrt();
            let zi = p.zeff[mol.attyp[i]];
            let zj = p.zeff[mol.attyp[j]];
            let repterm = zi * zj / rij * (-alpha_term * rij.powf(p.kf)).exp();
            let fac = -repterm / (rij * rij) * (1.0 + p.kf * alpha_term * rij.powf(p.kf));
            for k in 0..3 {
                let inc = (mol.x_bohr[j][k] - mol.x_bohr[i][k]) * fac;
                grad[3 * j + k] += inc;
                grad[3 * i + k] -= inc;
            }
        }
    }
}

pub(super) fn epsmat_from_c(cmat: &[Vec<f64>], mo_energies: &[f64], nocc: usize) -> Vec<Vec<f64>> {
    let nbf = cmat.len();
    let mut epsmat = vec![vec![0.0f64; nbf]; nbf];
    for mu in 0..nbf {
        for nu in 0..nbf {
            let mut acc = 0.0;
            for i in 0..nocc {
                acc += cmat[mu][i] * mo_energies[i] * cmat[nu][i];
            }
            epsmat[mu][nu] = 2.0 * acc;
        }
    }
    epsmat
}

pub(super) fn epsmat_from_c_with_occ(
    cmat: &[Vec<f64>],
    mo_energies: &[f64],
    occ: &[f64],
) -> Vec<Vec<f64>> {
    let nbf = cmat.len();
    let mut epsmat = vec![vec![0.0f64; nbf]; nbf];
    for mu in 0..nbf {
        for nu in 0..nbf {
            let mut acc = 0.0;
            for m in 0..occ.len() {
                acc += cmat[mu][m] * mo_energies[m] * cmat[nu][m] * occ[m];
            }
            epsmat[mu][nu] = acc;
        }
    }
    epsmat
}

/// Energy-weighted AO density through a single C diag(e * occ) C^T GEMM.
///
/// This is the same contraction as `epsmat_from_c_with_occ`, but keeps the
/// contiguous SCF coefficient matrix and delegates the cubic work to BLAS.
pub(super) fn epsmat_from_c_array2_with_occ(
    cmat: &Array2<f64>,
    mo_energies: &[f64],
    occ: &[f64],
) -> Array2<f64> {
    let (nbf, nmo) = cmat.dim();
    assert_eq!(mo_energies.len(), nmo);
    assert_eq!(occ.len(), nmo);

    // LAPACK returns eigenvectors in column-major storage. Normalize the
    // layout once so the row-major CBLAS contraction receives correct strides.
    let cmat_standard = cmat.as_standard_layout();
    let mut weighted = cmat_standard.to_owned();
    for orbital in 0..nmo {
        let weight = mo_energies[orbital] * occ[orbital];
        for ao in 0..nbf {
            weighted[(ao, orbital)] *= weight;
        }
    }

    let mut epsmat = Array2::<f64>::zeros((nbf, nbf));
    crate::numeric::tensor_contractions::row_major_matrix_product_right_transposed(
        nbf,
        nmo,
        nbf,
        weighted
            .as_slice()
            .expect("owned energy-weighted coefficient matrix is contiguous"),
        cmat_standard
            .as_slice()
            .expect("standard-layout xTB coefficient matrix is contiguous"),
        epsmat
            .as_slice_mut()
            .expect("owned energy-weighted density is contiguous"),
    );
    epsmat
}

pub(super) fn epsmat_from_c_array2(
    cmat: &Array2<f64>,
    mo_energies: &[f64],
    nocc: usize,
) -> Array2<f64> {
    let mut occ = vec![0.0; cmat.ncols()];
    occ[..nocc].fill(2.0);
    epsmat_from_c_array2_with_occ(cmat, mo_energies, &occ)
}

pub(super) fn density_matrix_from_c_spin(c: &[Vec<f64>], nocc: usize) -> Vec<Vec<f64>> {
    let nbf = c.len();
    let mut p = vec![vec![0.0f64; nbf]; nbf];
    for mu in 0..nbf {
        for nu in 0..nbf {
            let mut acc = 0.0;
            for m in 0..nocc {
                acc += c[mu][m] * c[nu][m];
            }
            p[mu][nu] = acc;
        }
    }
    p
}

pub(super) fn density_matrix_from_c_with_occ(c: &[Vec<f64>], occ: &[f64]) -> Vec<Vec<f64>> {
    let nbf = c.len();
    let mut p = vec![vec![0.0f64; nbf]; nbf];
    for mu in 0..nbf {
        for nu in 0..nbf {
            let mut acc = 0.0;
            for m in 0..occ.len() {
                acc += c[mu][m] * c[nu][m] * occ[m];
            }
            p[mu][nu] = acc;
        }
    }
    p
}

pub(super) fn solve_nalpha_nbeta(nelec: i32, multi: usize) -> Result<(usize, usize)> {
    if multi == 0 {
        bail!("multiplicity must be >= 1");
    }
    let s2 = (multi - 1) as i32;
    let nalpha = (nelec + s2) / 2;
    let nbeta = nelec - nalpha;
    if nalpha < 0 || nbeta < 0 {
        bail!("invalid nalpha/nbeta for nelec={nelec} multi={multi}");
    }
    Ok((nalpha as usize, nbeta as usize))
}

pub(super) fn commutator_error(f: &[Vec<f64>], p: &[Vec<f64>], s: &[Vec<f64>]) -> Vec<f64> {
    crate::numeric::linalg::commutator_error_vec2(f, p, s).expect("commutator_error_vec2 failed")
}

pub(super) fn flatten(a: &[Vec<f64>]) -> Vec<f64> {
    crate::numeric::linalg::flatten_square(a)
}

pub(super) fn qsh_error(qsh: &[f64], oqsh: &[f64]) -> Vec<f64> {
    qsh.iter().zip(oqsh.iter()).map(|(a, b)| a - b).collect()
}

pub(super) fn update_qat_from_qsh(mol: &XtbMol, qsh: &[f64], qat: &mut [f64]) {
    qat.fill(0.0);
    for (sh_idx, sh) in mol.shells.iter().enumerate() {
        qat[sh.atom] += qsh[sh_idx];
    }
}

pub(super) fn update_shell_atom_charges_spin(
    mol: &XtbMol,
    pmat: &[Vec<f64>],
    smat: &[Vec<f64>],
    qsh: &mut [f64],
    qat: &mut [f64],
    oqsh: &mut [f64],
    oqat: &mut [f64],
) {
    let nbf = mol.nbf;
    let mut sxp = vec![0.0f64; nbf];
    for i in 0..nbf {
        let mut acc = 0.0;
        for j in 0..nbf {
            acc += pmat[j][i] * smat[j][i];
        }
        sxp[i] = acc;
    }

    oqsh.copy_from_slice(qsh);
    for (sh_idx, sh) in mol.shells.iter().enumerate() {
        let n0_half = 0.5 * (sh.n0 as f64);
        let mut pop = 0.0;
        for mu in 0..shell_ao_count(sh.shtyp) {
            pop += sxp[sh.aosh + mu];
        }
        qsh[sh_idx] = n0_half - pop;
    }

    oqat.copy_from_slice(qat);
    update_qat_from_qsh(mol, qsh, qat);
}

pub(super) fn update_shell_atom_charges_spin_array2(
    mol: &XtbMol,
    pmat: &ndarray::Array2<f64>,
    smat: &ndarray::Array2<f64>,
    qsh: &mut [f64],
    qat: &mut [f64],
    oqsh: &mut [f64],
    oqat: &mut [f64],
) {
    let nbf = mol.nbf;
    let mut sxp = vec![0.0f64; nbf];
    for i in 0..nbf {
        let mut acc = 0.0;
        for j in 0..nbf {
            acc += pmat[(j, i)] * smat[(j, i)];
        }
        sxp[i] = acc;
    }

    oqsh.copy_from_slice(qsh);
    for (sh_idx, sh) in mol.shells.iter().enumerate() {
        let n0_half = 0.5 * (sh.n0 as f64);
        let mut pop = 0.0;
        for mu in 0..shell_ao_count(sh.shtyp) {
            pop += sxp[sh.aosh + mu];
        }
        qsh[sh_idx] = n0_half - pop;
    }

    oqat.copy_from_slice(qat);
    update_qat_from_qsh(mol, qsh, qat);
}

pub(super) fn unflatten(a: &[f64], n: usize) -> Vec<Vec<f64>> {
    crate::numeric::linalg::unflatten_square(a, n)
}

pub(super) fn symmetrize(a: &mut [Vec<f64>]) {
    crate::numeric::linalg::symmetrize_in_place_vec2(a)
        .expect("xtb: symmetrize expected square matrix");
}

pub(super) fn orthog_charge_e1a_gradient(
    mol: &XtbMol,
    distances: &Distances,
    params: &XtbParams,
    h_al: &[f64],
    pmat: &[Vec<f64>],
    epsmat: &[Vec<f64>],
    grad: &mut [f64],
    qshg: &mut [f64],
) -> Result<()> {
    let nx = mol.nat * 3;
    let shell_pairs = (0..mol.nshell)
        .flat_map(|i| {
            ((i + 1)..mol.nshell)
                .filter(move |&j| mol.shells[i].atom != mol.shells[j].atom)
                .map(move |j| (i, j))
        })
        .collect::<Vec<_>>();
    if rayon::current_num_threads() > 1 && shell_pairs.len() >= 24 {
        struct GradientBlock {
            shell1: usize,
            shell2: usize,
            atom1: usize,
            atom2: usize,
            grad1: [f64; 3],
            grad2: [f64; 3],
            charge1: [f64; 3],
            charge2: [f64; 3],
        }

        let blocks = shell_pairs
            .par_iter()
            .map(|&(i, j)| {
                let sh1 = &mol.shells[i];
                let sh2 = &mol.shells[j];
                let a1 = sh1.aosh;
                let a2 = sh2.aosh;
                let n1 = shell_ao_count(sh1.shtyp);
                let n2 = shell_ao_count(sh2.shtyp);
                let at1 = sh1.atom;
                let at2 = sh2.atom;
                let c1 = mol.x_bohr[at1];
                let c2 = mol.x_bohr[at2];
                let mut block = GradientBlock {
                    shell1: i,
                    shell2: j,
                    atom1: at1,
                    atom2: at2,
                    grad1: [0.0; 3],
                    grad2: [0.0; 3],
                    charge1: [0.0; 3],
                    charge2: [0.0; 3],
                };
                for mu in 0..n1 {
                    let mu_idx = a1 + mu;
                    for nu in 0..n2 {
                        let nu_idx = a2 + nu;
                        let (_sval, d_a, d_b) =
                            overlap_shell_sao_value_and_grad(sh1, mu, &c1, sh2, nu, &c2);
                        // Differentiate H0 = prefactor * S even when S is zero
                        // by symmetry: its Cartesian derivative need not vanish.
                        let prefactor = h0_shell_pair_prefactor(mol, distances, params, h_al, i, j);
                        let gradient_factor = -2.0 * epsmat[mu_idx][nu_idx]
                            + 2.0 * pmat[mu_idx][nu_idx] * prefactor;
                        let population = pmat[mu_idx][nu_idx];
                        for k in 0..3 {
                            block.grad1[k] += gradient_factor * d_a[k];
                            block.grad2[k] += gradient_factor * d_b[k];
                            block.charge1[k] -= population * d_a[k];
                            block.charge2[k] -= population * d_b[k];
                        }
                    }
                }
                block
            })
            .collect::<Vec<_>>();

        // Rayon preserves the indexed pair order during collection. Scatter in
        // that canonical order so worker scheduling never affects accumulation.
        for block in blocks {
            for k in 0..3 {
                let coord1 = 3 * block.atom1 + k;
                let coord2 = 3 * block.atom2 + k;
                grad[coord1] += block.grad1[k];
                grad[coord2] += block.grad2[k];
                qshg[qshg_idx(nx, block.shell1, coord1)] += block.charge1[k];
                qshg[qshg_idx(nx, block.shell2, coord1)] += block.charge1[k];
                qshg[qshg_idx(nx, block.shell1, coord2)] += block.charge2[k];
                qshg[qshg_idx(nx, block.shell2, coord2)] += block.charge2[k];
            }
        }
        return Ok(());
    }

    for i in 0..mol.nshell {
        let sh1 = &mol.shells[i];
        let a1 = sh1.aosh;
        let n1 = shell_ao_count(sh1.shtyp);
        let at1 = sh1.atom;
        let c1 = mol.x_bohr[at1];
        for j in (i + 1)..mol.nshell {
            let sh2 = &mol.shells[j];
            let at2 = sh2.atom;
            if at1 == at2 {
                continue;
            }
            let a2 = sh2.aosh;
            let n2 = shell_ao_count(sh2.shtyp);
            let c2 = mol.x_bohr[at2];

            for mu in 0..n1 {
                let mu_idx = a1 + mu;
                for nu in 0..n2 {
                    let nu_idx = a2 + nu;
                    let (_sval, d_a, d_b) =
                        overlap_shell_sao_value_and_grad(sh1, mu, &c1, sh2, nu, &c2);

                    let eps = epsmat[mu_idx][nu_idx];
                    for k in 0..3 {
                        grad[3 * at1 + k] -= 2.0 * eps * d_a[k];
                        grad[3 * at2 + k] -= 2.0 * eps * d_b[k];
                    }

                    let prefactor = h0_shell_pair_prefactor(mol, distances, params, h_al, i, j);
                    let fac = 2.0 * pmat[mu_idx][nu_idx] * prefactor;
                    for k in 0..3 {
                        grad[3 * at1 + k] += fac * d_a[k];
                        grad[3 * at2 + k] += fac * d_b[k];
                    }

                    let p = pmat[mu_idx][nu_idx];
                    for k in 0..3 {
                        let coord1 = 3 * at1 + k;
                        let coord2 = 3 * at2 + k;
                        let fac1 = p * d_a[k];
                        let fac2 = p * d_b[k];
                        qshg[qshg_idx(nx, i, coord1)] -= fac1;
                        qshg[qshg_idx(nx, j, coord1)] -= fac1;
                        qshg[qshg_idx(nx, i, coord2)] -= fac2;
                        qshg[qshg_idx(nx, j, coord2)] -= fac2;
                    }
                }
            }
        }
    }
    Ok(())
}

pub(super) fn second_third_order_energy_gradient(
    mol: &XtbMol,
    d: &Distances,
    gmat: &[Vec<f64>],
    qsh: &[f64],
    qat: &[f64],
    qshg: &[f64],
    qatg: &[f64],
    grad: &mut [f64],
) {
    let nx = mol.nat * 3;
    // E3 term via atomic charge derivatives.
    for at in 0..mol.nat {
        let gamma = mol
            .shells
            .iter()
            .find(|sh| sh.atom == at)
            .map(|sh| sh.gamma)
            .unwrap_or(0.0);
        let q2 = qat[at] * qat[at];
        for coord in 0..nx {
            grad[coord] += q2 * qatg[cng_idx(nx, at, coord)] * gamma;
        }
    }

    // E2 term via qsh derivatives.
    for coord in 0..nx {
        let mut acc = 0.0;
        for i in 0..mol.nshell {
            let qi = qsh[i];
            for j in 0..mol.nshell {
                acc += qi * gmat[i][j] * qshg[qshg_idx(nx, j, coord)];
            }
        }
        grad[coord] += acc;
    }

    // E2 term via Gamma matrix derivatives.
    for i in 0..mol.nshell {
        let at_i = mol.shells[i].atom;
        let x1 = mol.x_bohr[at_i];
        for j in (i + 1)..mol.nshell {
            let at_j = mol.shells[j].atom;
            let x2 = mol.x_bohr[at_j];
            let r2 = d.r2[dist_idx(mol.nat, at_i, at_j)];
            let eta = 2.0 / (1.0 / mol.shells[i].eta_sc + 1.0 / mol.shells[j].eta_sc);
            let denom = (r2 + 1.0 / (eta * eta)).powf(1.5);
            let fac = qsh[i] * qsh[j] / denom;
            for k in 0..3 {
                let inc = (x2[k] - x1[k]) * fac;
                grad[3 * at_j + k] -= inc;
                grad[3 * at_i + k] += inc;
            }
        }
    }
}

pub(super) fn e1b_gradient(
    mol: &XtbMol,
    d: &Distances,
    cng: &[f64],
    h0: &[Vec<f64>],
    h_al: &[f64],
    pmat: &[Vec<f64>],
    grad: &mut [f64],
) {
    let nx = mol.nat * 3;
    for sh in mol.shells.iter() {
        let n1 = shell_ao_count(sh.shtyp);
        let mut fac = 0.0;
        for mu in 0..n1 {
            fac += pmat[sh.aosh + mu][sh.aosh + mu];
        }
        let pref = sh.ha * sh.k_cn;
        for coord in 0..nx {
            grad[coord] += fac * pref * cng[cng_idx(nx, sh.atom, coord)];
        }
    }

    for i in 0..mol.nshell {
        let sh1 = &mol.shells[i];
        let at1 = sh1.atom;
        let a1 = sh1.aosh;
        let n1 = shell_ao_count(sh1.shtyp);
        for j in (i + 1)..mol.nshell {
            let sh2 = &mol.shells[j];
            let at2 = sh2.atom;
            if at1 == at2 {
                continue;
            }
            let a2 = sh2.aosh;
            let n2 = shell_ao_count(sh2.shtyp);

            let mut fac2 = 0.0;
            for mu in 0..n1 {
                for nu in 0..n2 {
                    fac2 += 2.0 * pmat[a1 + mu][a2 + nu] * h0[a1 + mu][a2 + nu];
                }
            }

            let fac = h_al[i] + h_al[j];
            if fac != 0.0 {
                for coord in 0..nx {
                    let term = sh1.ha * sh1.k_cn * cng[cng_idx(nx, at1, coord)]
                        + sh2.ha * sh2.k_cn * cng[cng_idx(nx, at2, coord)];
                    grad[coord] += term * fac2 / fac;
                }
            }

            let rcov_ab = sh1.rcov + sh2.rcov;
            let rij = d.rab[dist_idx(mol.nat, at1, at2)];
            if rij == 0.0 {
                continue;
            }
            let rrat = (rij / rcov_ab).sqrt();
            let rprod = 2.0 * (rij * rcov_ab).sqrt();
            let pirab_i = 1.0 + sh1.k_poly * rrat;
            let pirab_j = 1.0 + sh2.k_poly * rrat;
            let pirab = pirab_i * pirab_j;
            let dpiraddr = sh1.k_poly / rprod * pirab_j + sh2.k_poly / rprod * pirab_i;
            let fac = dpiraddr * fac2 / (rij * pirab);
            for k in 0..3 {
                let inc = (mol.x_bohr[at2][k] - mol.x_bohr[at1][k]) * fac;
                grad[3 * at2 + k] += inc;
                grad[3 * at1 + k] -= inc;
            }
        }
    }
}

/// Build the AO overlap matrix `S`.
///
/// Notes:
/// - xTB’s djk coefficients already include primitive normalization, so we call
///   `overlap_ao_pair_no_norm` (no extra normalization inside the integral).
/// - Only s/s' and p shells exist in the exercise parameter file.
/// Build the shell–shell Coulomb kernel matrix G
///
/// Equation:
/// - eta = 2 / (1/eta_i + 1/eta_j) (harmonic mean)
/// - G_ij = sqrt( 1 / (R_ij^2 + 1/eta^2) )
/// Construct the “zeroth-order Hamiltonian” H0
///
/// Diagonal:
/// - H0_{μ μ} = H_A^l * (1 + kCN_l * CN_A) for AO μ in shell l on atom A.
///
/// Off-diagonal (shell–shell block scaling; then applied to the AO overlap block):
/// - H0_{μ ν} = S_{μ ν} * fac
/// - fac = KAB * k_{ll'} * hABll * enterm * Π_AB
/// - hABll = (H_A^l + H_B^{l'})/2
/// - enterm = 1 + kEN * (EN_A - EN_B)^2 (except when either shell is s', where enterm = 1)
/// - Π_AB = (1 + kpoly_A * sqrt(R_AB/Rcov_AB)) * (1 + kpoly_B * sqrt(R_AB/Rcov_AB))
fn shell_pair_kab(p: &XtbParams, att1: usize, att2: usize) -> f64 {
    p.pair_param
        .get(att1 * p.nattyp + att2)
        .copied()
        .unwrap_or(1.0)
}

fn h0_shell_scale(p: &XtbParams, sh1: &Shell, sh2: &Shell) -> f64 {
    let kdiff = p.kllp[1][1];
    if sh1.valence && sh2.valence {
        let enpoly = 1.0 + p.k_en * (sh1.en - sh2.en).powi(2);
        p.kllp[sh1.shtyp - 1][sh2.shtyp - 1] * enpoly * shell_pair_kab(p, sh1.attyp, sh2.attyp)
    } else if !sh1.valence && !sh2.valence {
        kdiff
    } else if !sh1.valence {
        0.5 * (p.kllp[sh2.shtyp - 1][sh2.shtyp - 1] + kdiff)
    } else {
        0.5 * (p.kllp[sh1.shtyp - 1][sh1.shtyp - 1] + kdiff)
    }
}

/// The overlap-independent coefficient in H0; also needed at symmetry zeros of S.
fn h0_shell_pair_prefactor(
    mol: &XtbMol, d: &Distances, p: &XtbParams, h_al: &[f64], i: usize, j: usize,
) -> f64 {
    let sh1 = &mol.shells[i];
    let sh2 = &mol.shells[j];
    let rij = d.rab[dist_idx(mol.nat, sh1.atom, sh2.atom)];
    let rrat = (rij / (sh1.rcov + sh2.rcov)).sqrt();
    h0_shell_scale(p, sh1, sh2) * 0.5 * (h_al[i] + h_al[j])
        * (1.0 + sh1.k_poly * rrat) * (1.0 + sh2.k_poly * rrat)
}

pub(super) fn zeroth_order_hamiltonian(
    mol: &XtbMol,
    d: &Distances,
    p: &XtbParams,
    cns: &[f64],
    s: &[Vec<f64>],
    field: [f64; 3],
) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut h0 = vec![vec![0.0f64; mol.nbf]; mol.nbf];
    let mut h_al = vec![0.0f64; mol.nshell];
    for i in 0..mol.nshell {
        let sh = &mol.shells[i];
        h_al[i] = sh.ha * (1.0 + sh.k_cn * cns[sh.atom]);
    }

    for i in 0..mol.nshell {
        let sh1 = &mol.shells[i];
        let sht1 = sh1.shtyp;
        let att1 = sh1.attyp;
        let a1 = sh1.aosh;
        let n1 = shell_ao_count(sht1);
        for mu in 0..n1 {
            h0[a1 + mu][a1 + mu] = h_al[i];
        }

        for j in (i + 1)..mol.nshell {
            let sh2 = &mol.shells[j];
            let sht2 = sh2.shtyp;
            let att2 = sh2.attyp;
            let a2 = sh2.aosh;
            let n2 = shell_ao_count(sht2);

            let fac = h0_shell_pair_prefactor(mol, d, p, &h_al, i, j);
            for mu in 0..n1 {
                for nu in 0..n2 {
                    let val = s[a1 + mu][a2 + nu] * fac;
                    h0[a1 + mu][a2 + nu] = val;
                    h0[a2 + nu][a1 + mu] = val;
                }
            }
        }
    }

    if field != [0.0, 0.0, 0.0] {
        apply_electric_field(&mut h0, mol, field);
    }

    (h0, h_al)
}

pub(super) fn zeroth_order_hamiltonian_array2_with_dipoles(
    mol: &XtbMol,
    d: &Distances,
    p: &XtbParams,
    cns: &[f64],
    s: &Array2<f64>,
    field: [f64; 3],
    dipoles: Option<&[Array2<f64>; 3]>,
) -> (Array2<f64>, Vec<f64>) {
    let mut h0 = Array2::<f64>::zeros((mol.nbf, mol.nbf));
    let mut h_al = vec![0.0f64; mol.nshell];
    for i in 0..mol.nshell {
        let sh = &mol.shells[i];
        h_al[i] = sh.ha * (1.0 + sh.k_cn * cns[sh.atom]);
    }

    for i in 0..mol.nshell {
        let sh1 = &mol.shells[i];
        let sht1 = sh1.shtyp;
        let att1 = sh1.attyp;
        let a1 = sh1.aosh;
        let n1 = shell_ao_count(sht1);
        for mu in 0..n1 {
            h0[(a1 + mu, a1 + mu)] = h_al[i];
        }

        for j in (i + 1)..mol.nshell {
            let sh2 = &mol.shells[j];
            let sht2 = sh2.shtyp;
            let att2 = sh2.attyp;
            let a2 = sh2.aosh;
            let n2 = shell_ao_count(sht2);

            let fac = h0_shell_pair_prefactor(mol, d, p, &h_al, i, j);
            for mu in 0..n1 {
                for nu in 0..n2 {
                    let ii = a1 + mu;
                    let jj = a2 + nu;
                    let val = s[(ii, jj)] * fac;
                    h0[(ii, jj)] = val;
                    h0[(jj, ii)] = val;
                }
            }
        }
    }

    if field != [0.0, 0.0, 0.0] {
        match dipoles {
            Some(dipoles) => apply_electric_field_array2_with_dipoles(&mut h0, mol, field, dipoles),
            None => apply_electric_field_array2(&mut h0, mol, field),
        }
    }

    (h0, h_al)
}

pub(super) fn zeroth_order_hamiltonian_array2(
    mol: &XtbMol,
    d: &Distances,
    p: &XtbParams,
    cns: &[f64],
    s: &Array2<f64>,
    field: [f64; 3],
) -> (Array2<f64>, Vec<f64>) {
    zeroth_order_hamiltonian_array2_with_dipoles(mol, d, p, cns, s, field, None)
}

/// Frobenius inner product Σ_ij A_ij * B_ij (used for Tr[P H0]).
///
/// Equation:
/// - dot_mat(P,H0) = Σ_{μν} P_{μν} H0_{μν}
/// Closed-shell density matrix P from MO coefficients C.
///
/// Equation:
/// - P = 2 * C_occ * C_occ^T
/// Update shell charges q_sh and atomic charges q_A.
///
/// Steps:
/// 1) Compute `SXP[i]` = Σ_j P_{j i} S_{j i} for each AO column i.
/// 2) Shell charge is the deviation from the reference shell population:
///    - for s/s': q_sh = n0 - `SXP[μ]`
///    - for p:    q_sh = n0 - (`SXP[px]` + `SXP[py]` + `SXP[pz]`)
/// 3) Atomic charge is the sum of the two shell charges on that atom:
///    - q_A = q_sh(shell1(A)) + q_sh(shell2(A))
/// Simple charge damping/mixing.
///
/// Rule:
/// - If iter <= 3 or max(|q_sh - q_sh_old|) > 1e-3 then:
///   - q_sh := 0.7*q_sh_old + 0.3*q_sh
///   - q_A  := 0.7*q_A_old  + 0.3*q_A
/// Build the SCF Fock matrix F from H0, overlap S, and the current charges.
///
/// Intermediate shell shift term:
/// - `shshf[i]` = Σ_k `q_sh[k]` * G_{k i} + q_A(atom(i))^2 * Γ_i
///
/// Then the Fock matrix is updated as:
/// - F_{μν} = H0_{μν} - S_{μν} * (shshf(shell(μ)) + shshf(shell(ν))) / 2
/// Build the xTB-specific shell basis for the current Molecule.
///
/// BuildMolec logic:
/// - Exactly two shells per atom type (as provided by xtb_parameters.dat).
/// - Shell types are s, s' (1,2) or p (3) and determine AO block sizes (1 or 3).
///
/// This implementation currently enforces:
/// - closed shell (multi == 1)
/// - even electron count after applying charge
/// Returns energies in Hartree (atomic units).
///
/// SCF outline:
/// 1) Precompute Erep, CN, Edisp.
/// 2) Build S, H0, and G.
/// 3) Initial guess: diagonalize H0 in Löwdin-orthogonalized basis, build P.
/// 4) Iterate:
///    - update shell/atomic charges from P and S
///    - compute E0th=Tr[P H0], E2nd=1/2 q^T G q, E3rd=1/3 Σ q_A^3 Γ_A
///    - check |ΔEelec| for convergence
///    - damp charges and rebuild F, diagonalize, update P

/// Backwards-compatible alias for the GFN1-xTB implementation.
pub fn xtb_energy_closed_shell(
    m: &Molecule,
    params: &XtbParams,
    verbosity: u8,
) -> Result<XtbEnergy> {
    gfn1_energy_closed_shell(m, params, verbosity)
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;
    use ndarray::ShapeBuilder;

    #[test]
    fn energy_weighted_density_gemm_matches_scalar_contraction() {
        let n = 13;
        let cmat = Array2::from_shape_fn((n, n), |(row, column)| {
            ((row * 17 + column * 11 + 2) as f64 * 0.09).sin() * 0.3
        });
        let energies = (0..n)
            .map(|orbital| -1.1 + orbital as f64 * 0.16)
            .collect::<Vec<_>>();
        let occupations = (0..n)
            .map(|orbital| ((orbital + 3) as f64 * 0.21).sin().abs())
            .collect::<Vec<_>>();
        let cmat_vec = crate::numeric::linalg::array2_to_vec2(&cmat);

        let reference = epsmat_from_c_with_occ(&cmat_vec, &energies, &occupations);
        let actual = epsmat_from_c_array2_with_occ(&cmat, &energies, &occupations);
        for row in 0..n {
            for column in 0..n {
                assert!((reference[row][column] - actual[(row, column)]).abs() < 2.0e-15);
            }
        }

        let reference_closed = epsmat_from_c(&cmat_vec, &energies, 6);
        let actual_closed = epsmat_from_c_array2(&cmat, &energies, 6);
        for row in 0..n {
            for column in 0..n {
                assert!(
                    (reference_closed[row][column] - actual_closed[(row, column)]).abs() < 2.0e-15
                );
            }
        }

        let cmat_fortran = Array2::from_shape_fn((n, n).f(), |index| cmat[index]);
        let actual_fortran = epsmat_from_c_array2_with_occ(&cmat_fortran, &energies, &occupations);
        for row in 0..n {
            for column in 0..n {
                assert!((reference[row][column] - actual_fortran[(row, column)]).abs() < 2.0e-15);
            }
        }
    }

    #[test]
    fn parallel_dispersion_gradient_matches_serial() -> Result<()> {
        let params = XtbParams::from_default_gfn1_json_file()?;
        let xyz = "6

C 1.396 0.000 0.000
C 0.698 1.209 0.000
C -0.698 1.209 0.000
C -1.396 0.000 0.000
C -0.698 -1.209 0.000
C 0.698 -1.209 0.000
";
        let molecule = Molecule::new(xyz);
        let mol = build_xtb_mol_from_molecule(&molecule, &params)?;
        let mut distances = Distances {
            rab: vec![0.0; mol.nat * mol.nat],
            r2: vec![0.0; mol.nat * mol.nat],
        };
        update_dists(&mol.x_bohr, &mut distances);
        let cns = coordination_numbers(&mol, &distances, &params);
        let cng = coordination_numbers_grad(&mol, &distances, &params);
        let serial_pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
        let parallel_pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
        let mut serial = vec![0.0; 3 * mol.nat];
        let mut parallel = vec![0.0; 3 * mol.nat];
        serial_pool
            .install(|| dispersion_energy_grad(&mol, &distances, &params, &cns, &cng, &mut serial));
        parallel_pool.install(|| {
            dispersion_energy_grad(&mol, &distances, &params, &cns, &cng, &mut parallel)
        });
        for (reference, actual) in serial.iter().zip(parallel.iter()) {
            assert!((reference - actual).abs() < 2.0e-14);
        }
        Ok(())
    }

    pub(super) fn set_coords(mol: &mut Molecule, x: &[f64]) {
        for i in 0..mol.natoms {
            let k = 3 * i;
            let c = [x[k], x[k + 1], x[k + 2]];
            mol.xyz[i] = c;
            mol.atom[i].coord = c;
        }
    }

    #[test]
    pub(super) fn gfn1_gradient_matches_finite_difference_h2() -> Result<()> {
        let params = XtbParams::from_default_gfn1_json_file()?;
        let xyz = "2

H 0.0 0.0 0.0
H 0.0 0.0 0.74
";
        let mut mol = Molecule::new(xyz);

        let (_e, grad) = gfn1_energy_gradient_closed_shell(&mol, &params, 0)?;
        let x0 = mol
            .xyz
            .iter()
            .flat_map(|c| c.iter().copied())
            .collect::<Vec<_>>();

        let h = 1e-4_f64;
        let mut fd = vec![0.0f64; x0.len()];
        for i in 0..x0.len() {
            let mut x_p = x0.clone();
            x_p[i] += h;
            set_coords(&mut mol, &x_p);
            let e_p = gfn1_energy_closed_shell(&mol, &params, 0)?.e_total;

            let mut x_m = x0.clone();
            x_m[i] -= h;
            set_coords(&mut mol, &x_m);
            let e_m = gfn1_energy_closed_shell(&mol, &params, 0)?.e_total;

            fd[i] = (e_p - e_m) / (2.0 * h);
        }

        let mut max_abs = 0.0_f64;
        for i in 0..fd.len() {
            max_abs = max_abs.max((fd[i] - grad[i]).abs());
        }

        assert!(
            max_abs < 1e-4,
            "analytic gradient mismatch (max abs {:.3e})",
            max_abs
        );
        Ok(())
    }

    #[test]
    pub(super) fn gfn1_gradient_rohf_matches_finite_difference_h2p() -> Result<()> {
        let params = XtbParams::from_default_gfn1_json_file()?;
        let xyz = "2

H 0.0 0.0 0.0
H 0.0 0.0 0.74
";
        let mut mol = Molecule::new(xyz).charge(1).multi(2);

        let (_e, grad) = gfn1_energy_gradient_rohf(&mol, &params, 0)?;
        let x0 = mol
            .xyz
            .iter()
            .flat_map(|c| c.iter().copied())
            .collect::<Vec<_>>();

        let h = 1e-4_f64;
        let mut fd = vec![0.0f64; x0.len()];
        for i in 0..x0.len() {
            let mut x_p = x0.clone();
            x_p[i] += h;
            set_coords(&mut mol, &x_p);
            let (e_p, _) = gfn1_energy_gradient_rohf(&mol, &params, 0)?;

            let mut x_m = x0.clone();
            x_m[i] -= h;
            set_coords(&mut mol, &x_m);
            let (e_m, _) = gfn1_energy_gradient_rohf(&mol, &params, 0)?;

            fd[i] = (e_p.e_total - e_m.e_total) / (2.0 * h);
        }

        let mut max_abs = 0.0_f64;
        for i in 0..fd.len() {
            max_abs = max_abs.max((fd[i] - grad[i]).abs());
        }

        assert!(
            max_abs < 1e-4,
            "ROHF analytic gradient mismatch (max abs {:.3e})",
            max_abs
        );
        Ok(())
    }

    #[test]
    pub(super) fn gfn1_gradient_spin_separated_charge_uhf_matches_finite_difference_h2p(
    ) -> Result<()> {
        let params = XtbParams::from_default_gfn1_json_file()?;
        let xyz = "2

H 0.0 0.0 0.0
H 0.0 0.0 0.74
";
        let mut mol = Molecule::new(xyz).charge(1).multi(2);

        let (_e, grad) = gfn1_energy_gradient_spin_separated_charge_uhf(&mol, &params, 0)?;
        let x0 = mol
            .xyz
            .iter()
            .flat_map(|c| c.iter().copied())
            .collect::<Vec<_>>();

        let h = 1e-4_f64;
        let mut fd = vec![0.0f64; x0.len()];
        for i in 0..x0.len() {
            let mut x_p = x0.clone();
            x_p[i] += h;
            set_coords(&mut mol, &x_p);
            let (e_p, _) = gfn1_energy_gradient_spin_separated_charge_uhf(&mol, &params, 0)?;

            let mut x_m = x0.clone();
            x_m[i] -= h;
            set_coords(&mut mol, &x_m);
            let (e_m, _) = gfn1_energy_gradient_spin_separated_charge_uhf(&mol, &params, 0)?;

            fd[i] = (e_p.e_total - e_m.e_total) / (2.0 * h);
        }

        let mut max_abs = 0.0_f64;
        for i in 0..fd.len() {
            max_abs = max_abs.max((fd[i] - grad[i]).abs());
        }

        assert!(
            max_abs < 1e-4,
            "UHF analytic gradient mismatch (max abs {:.3e})",
            max_abs
        );
        Ok(())
    }

    #[test]
    pub(super) fn gfn1_gradient_total_charge_uhf_matches_finite_difference_h2p() -> Result<()> {
        let params = XtbParams::from_default_gfn1_json_file()?;
        let xyz = "2

H 0.0 0.0 0.0
H 0.0 0.0 0.74
";
        let mut mol = Molecule::new(xyz).charge(1).multi(2);

        let (_e, grad) = gfn1_energy_gradient_total_charge_uhf(&mol, &params, 0)?;
        let x0 = mol
            .xyz
            .iter()
            .flat_map(|c| c.iter().copied())
            .collect::<Vec<_>>();

        let h = 1e-4_f64;
        let mut fd = vec![0.0f64; x0.len()];
        for i in 0..x0.len() {
            let mut x_p = x0.clone();
            x_p[i] += h;
            set_coords(&mut mol, &x_p);
            let (e_p, _) = gfn1_energy_gradient_total_charge_uhf(&mol, &params, 0)?;

            let mut x_m = x0.clone();
            x_m[i] -= h;
            set_coords(&mut mol, &x_m);
            let (e_m, _) = gfn1_energy_gradient_total_charge_uhf(&mol, &params, 0)?;

            fd[i] = (e_p.e_total - e_m.e_total) / (2.0 * h);
        }

        let mut max_abs = 0.0_f64;
        for i in 0..fd.len() {
            max_abs = max_abs.max((fd[i] - grad[i]).abs());
        }

        assert!(
            max_abs < 1e-4,
            "total-charge UHF analytic gradient mismatch (max abs {:.3e})",
            max_abs
        );
        Ok(())
    }

    fn max_abs_array2(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
        let mut max_abs = 0.0_f64;
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                max_abs = max_abs.max((a[(i, j)] - b[(i, j)]).abs());
            }
        }
        max_abs
    }

    fn identity_array2(n: usize) -> Array2<f64> {
        let mut eye = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            eye[(i, i)] = 1.0;
        }
        eye
    }

    #[test]
    pub(super) fn gfn1_pipek_mezey_localization_preserves_density_and_orthonormality_water(
    ) -> Result<()> {
        let params = XtbParams::from_default_gfn1_json_file()?;
        let xyz = "3

O 0.000000 0.000000 0.000000
H 0.758602 0.000000 0.504284
H -0.758602 0.000000 0.504284
";
        let mol = Molecule::new(xyz).elec_temp(0.0);

        let energy = gfn1_energy_closed_shell(&mol, &params, 0)?;
        let wfn = energy
            .wavefunction
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("wavefunction missing"))?;
        let occ_total = wfn
            .occ_alpha
            .iter()
            .zip(wfn.occ_beta.iter())
            .map(|(a, b)| a + b)
            .collect::<Vec<_>>();
        let (c_occ, occ, _) =
            occupied_coefficient_block(&wfn.c_alpha, &occ_total, &wfn.mo_energies_alpha, 1.0e-8)?;
        let p_before = crate::properties::localization::density_from_coefficients_with_occupations(
            &c_occ, &occ,
        )?;

        let localized = energy.localize_occupied_pipek_mezey(
            PipekMezeyOptions {
                threshold: 1.0e-10,
                ..PipekMezeyOptions::default()
            },
            1.0e-8,
        )?;
        let c_loc = &localized.alpha.localization.coefficients;
        let p_after = crate::properties::localization::density_from_coefficients_with_occupations(
            c_loc,
            &localized.alpha.occupations,
        )?;
        let s_c = wfn.overlap.dot(c_loc);
        let ctsc = c_loc.t().dot(&s_c);
        let eye = identity_array2(c_loc.ncols());

        assert!(localized.alpha.localization.converged);
        assert!(localized.alpha.analysis.is_some());
        assert!(localized.beta.is_none());
        assert!(
            localized.alpha.localization.objective_final
                > localized.alpha.localization.objective_initial
        );
        assert!(max_abs_array2(&p_before, &p_after) < 1.0e-9);
        assert!(max_abs_array2(&ctsc, &eye) < 1.0e-9);
        Ok(())
    }
}
