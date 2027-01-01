//! Initial guesses for SCC-xTB molecular dynamics.
//!
//! The MD driver should not know how to extrapolate electronic variables. This
//! module owns the short electronic history and produces charge-based SCF restart
//! guesses for consecutive force evaluations.

use anyhow::{anyhow, bail, Result};
use ndarray::Array2;

use crate::molecule::Molecule;
use crate::numeric::linalg::{Backend, LinAlg};

use super::core::{
    build_xtb_mol_from_molecule_unrestricted, density_matrix_from_c_with_occ_array2,
    grimme_shell_charge_guess, overlap_matrix_array2, overlap_shell_sao, shell_ao_count,
    update_qat_from_qsh_by_atom, update_shell_atom_charges_array2, XtbMol,
};
use super::gfn1::{XtbEnergy, XtbScfRestart, XtbSpinCharges, XtbWavefunction};
use super::{SpinPol, XtbParams};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XtbMdInitialGuessStrategy {
    Reference,
    PreviousCharges,
    LinearChargeExtrapolation,
    QuadraticChargeExtrapolation,
    DensityMatrixReuse,
    ProjectedDensity,
    ProjectedOrbitals,
    AuxiliaryChargeDynamics,
    Auto,
}

impl Default for XtbMdInitialGuessStrategy {
    fn default() -> Self {
        Self::Auto
    }
}

#[derive(Debug, Clone, Copy)]
pub struct XtbMdInitialGuessOptions {
    pub strategy: XtbMdInitialGuessStrategy,
    pub linear_alpha: f64,
    pub quadratic_alpha1: f64,
    pub quadratic_alpha2: f64,
    pub max_charge_step: f64,
    pub slow_iteration_factor: f64,
    pub slow_iteration_margin: usize,
    pub min_slow_iterations: usize,
    /// Dimensionless auxiliary oscillator parameter, `omega * dt`.
    pub auxiliary_omega_dt: f64,
    pub auxiliary_damping: f64,
}

impl Default for XtbMdInitialGuessOptions {
    fn default() -> Self {
        Self {
            strategy: XtbMdInitialGuessStrategy::Auto,
            linear_alpha: 0.5,
            quadratic_alpha1: 0.5,
            quadratic_alpha2: 0.1,
            max_charge_step: 0.2,
            slow_iteration_factor: 2.0,
            slow_iteration_margin: 4,
            min_slow_iterations: 12,
            auxiliary_omega_dt: 0.35,
            auxiliary_damping: 0.1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XtbMdInitialGuessKind {
    Reference,
    PreviousCharges,
    LinearChargeExtrapolation,
    QuadraticChargeExtrapolation,
    DensityMatrixReuse,
    ProjectedDensity,
    ProjectedOrbitals,
    AuxiliaryChargeDynamics,
}

#[derive(Debug, Clone)]
pub struct XtbMdInitialGuessCandidate {
    pub kind: XtbMdInitialGuessKind,
    pub restart: XtbScfRestart,
}

#[derive(Debug, Clone)]
pub struct XtbMdElectronicHistory {
    options: XtbMdInitialGuessOptions,
    q_last: Option<XtbScfRestart>,
    q_before_last: Option<XtbScfRestart>,
    q_two_before_last: Option<XtbScfRestart>,
    density_last: Option<Array2<f64>>,
    wavefunction_last: Option<XtbWavefunction>,
    mol_last: Option<XtbMol>,
    aux_last: Option<XtbScfRestart>,
    aux_before_last: Option<XtbScfRestart>,
    pub last_scc_iterations: Option<usize>,
    typical_scc_iterations: Option<f64>,
    pub last_scc_converged: bool,
}

impl XtbMdElectronicHistory {
    pub fn new(options: XtbMdInitialGuessOptions) -> Self {
        Self {
            options,
            q_last: None,
            q_before_last: None,
            q_two_before_last: None,
            density_last: None,
            wavefunction_last: None,
            mol_last: None,
            aux_last: None,
            aux_before_last: None,
            last_scc_iterations: None,
            typical_scc_iterations: None,
            last_scc_converged: false,
        }
    }

    pub fn with_default_options() -> Self {
        Self::new(XtbMdInitialGuessOptions::default())
    }

    pub fn should_retry_slow_success(
        &self,
        kind: XtbMdInitialGuessKind,
        scf_iterations: usize,
    ) -> bool {
        if matches!(kind, XtbMdInitialGuessKind::Reference) {
            return false;
        }
        let Some(typical) = self.typical_scc_iterations else {
            return false;
        };
        let factor_limit = (self.options.slow_iteration_factor * typical).ceil() as usize;
        let margin_limit = typical.ceil() as usize + self.options.slow_iteration_margin;
        let threshold = factor_limit
            .max(margin_limit)
            .max(self.options.min_slow_iterations);
        scf_iterations > threshold
    }

    pub fn max_shell_charge_step_from_last(&self, restart: &XtbScfRestart) -> Option<f64> {
        let last = self.q_last.as_ref()?;
        if last.charges_shell.len() != restart.charges_shell.len() {
            return None;
        }
        Some(
            last.charges_shell
                .iter()
                .zip(restart.charges_shell.iter())
                .map(|(a, b)| (b - a).abs())
                .fold(0.0, f64::max),
        )
    }

    pub fn candidate_restarts(
        &mut self,
        molecule: &Molecule,
        params: &XtbParams,
        spinpol: SpinPol,
    ) -> Result<Vec<XtbMdInitialGuessCandidate>> {
        let mol = build_xtb_mol_from_molecule_unrestricted(molecule, params)?;
        let mut candidates = Vec::new();

        match self.options.strategy {
            XtbMdInitialGuessStrategy::Reference => {
                self.push_reference(&mol, molecule.charge as f64, &mut candidates)?;
            }
            XtbMdInitialGuessStrategy::PreviousCharges => {
                self.push_previous_or_reference(&mol, molecule.charge as f64, &mut candidates)?;
            }
            XtbMdInitialGuessStrategy::LinearChargeExtrapolation => {
                self.push_linear_or_safer(&mol, molecule.charge as f64, &mut candidates)?;
            }
            XtbMdInitialGuessStrategy::QuadraticChargeExtrapolation => {
                self.push_quadratic_or_safer(&mol, molecule.charge as f64, &mut candidates)?;
            }
            XtbMdInitialGuessStrategy::DensityMatrixReuse => {
                self.push_density_reuse_or_safer(&mol, molecule.charge as f64, &mut candidates)?;
            }
            XtbMdInitialGuessStrategy::ProjectedDensity => {
                self.push_projected_density_or_safer(
                    &mol,
                    molecule.charge as f64,
                    &mut candidates,
                )?;
            }
            XtbMdInitialGuessStrategy::ProjectedOrbitals => {
                self.push_projected_orbitals_or_safer(
                    &mol,
                    molecule.charge as f64,
                    spinpol,
                    &mut candidates,
                )?;
            }
            XtbMdInitialGuessStrategy::AuxiliaryChargeDynamics => {
                self.push_auxiliary_or_safer(&mol, molecule.charge as f64, &mut candidates)?;
            }
            XtbMdInitialGuessStrategy::Auto => {
                self.push_linear_or_safer(&mol, molecule.charge as f64, &mut candidates)?;
            }
        }

        if candidates.is_empty() {
            self.push_reference(&mol, molecule.charge as f64, &mut candidates)?;
        }
        Ok(candidates)
    }

    pub fn record_success(
        &mut self,
        molecule: &Molecule,
        params: &XtbParams,
        _spinpol: SpinPol,
        energy: &XtbEnergy,
    ) -> Result<()> {
        let restart = energy.scf_restart();
        let mol = build_xtb_mol_from_molecule_unrestricted(molecule, params)?;
        validate_restart_dims(&mol, &restart)?;

        self.q_two_before_last = self.q_before_last.clone();
        self.q_before_last = self.q_last.clone();
        self.q_last = Some(restart.clone());

        if self.aux_last.is_none() {
            self.aux_last = Some(restart.clone());
            self.aux_before_last = Some(restart.clone());
        }

        self.density_last = energy
            .scf_data
            .as_ref()
            .map(|scf| &scf.p_alpha + &scf.p_beta);
        self.wavefunction_last = energy.wavefunction.clone();
        self.mol_last = Some(mol);
        self.last_scc_converged = true;
        self.last_scc_iterations = Some(energy.scf_iterations);
        self.typical_scc_iterations = Some(match self.typical_scc_iterations {
            Some(typical) => 0.8 * typical + 0.2 * energy.scf_iterations as f64,
            None => energy.scf_iterations as f64,
        });
        Ok(())
    }

    fn push_reference(
        &self,
        mol: &XtbMol,
        total_charge: f64,
        candidates: &mut Vec<XtbMdInitialGuessCandidate>,
    ) -> Result<()> {
        let (qsh, qat) = grimme_shell_charge_guess(mol, total_charge);
        push_unique(
            candidates,
            XtbMdInitialGuessKind::Reference,
            restart_checked(mol, qsh, qat, total_charge)?,
        );
        Ok(())
    }

    fn push_previous_or_reference(
        &self,
        mol: &XtbMol,
        total_charge: f64,
        candidates: &mut Vec<XtbMdInitialGuessCandidate>,
    ) -> Result<()> {
        if let Some(q_last) = self.q_last.as_ref() {
            push_unique(
                candidates,
                XtbMdInitialGuessKind::PreviousCharges,
                enforce_restart_total_charge(mol, q_last.clone(), total_charge)?,
            );
        }
        self.push_reference(mol, total_charge, candidates)
    }

    fn push_linear_or_safer(
        &self,
        mol: &XtbMol,
        total_charge: f64,
        candidates: &mut Vec<XtbMdInitialGuessCandidate>,
    ) -> Result<()> {
        if let (Some(q_last), Some(q_prev)) = (self.q_last.as_ref(), self.q_before_last.as_ref()) {
            let q = extrapolate_restart(
                mol,
                q_last,
                q_prev,
                None,
                self.options.linear_alpha,
                0.0,
                self.options.max_charge_step,
                total_charge,
            )?;
            push_unique(
                candidates,
                XtbMdInitialGuessKind::LinearChargeExtrapolation,
                q,
            );
        }
        self.push_previous_or_reference(mol, total_charge, candidates)
    }

    fn push_quadratic_or_safer(
        &self,
        mol: &XtbMol,
        total_charge: f64,
        candidates: &mut Vec<XtbMdInitialGuessCandidate>,
    ) -> Result<()> {
        if let (Some(q_last), Some(q_prev), Some(q_prev2)) = (
            self.q_last.as_ref(),
            self.q_before_last.as_ref(),
            self.q_two_before_last.as_ref(),
        ) {
            let q = extrapolate_restart(
                mol,
                q_last,
                q_prev,
                Some(q_prev2),
                self.options.quadratic_alpha1,
                self.options.quadratic_alpha2,
                self.options.max_charge_step,
                total_charge,
            )?;
            push_unique(
                candidates,
                XtbMdInitialGuessKind::QuadraticChargeExtrapolation,
                q,
            );
        }
        self.push_linear_or_safer(mol, total_charge, candidates)
    }

    fn push_density_reuse_or_safer(
        &self,
        mol: &XtbMol,
        total_charge: f64,
        candidates: &mut Vec<XtbMdInitialGuessCandidate>,
    ) -> Result<()> {
        if let Some(density) = self.density_last.as_ref() {
            if density.dim() == (mol.nbf, mol.nbf) {
                let smat = overlap_matrix_array2(mol);
                let q = charges_from_density(mol, density, &smat, total_charge)?;
                push_unique(candidates, XtbMdInitialGuessKind::DensityMatrixReuse, q);
            }
        }
        self.push_linear_or_safer(mol, total_charge, candidates)
    }

    fn push_projected_density_or_safer(
        &self,
        mol: &XtbMol,
        total_charge: f64,
        candidates: &mut Vec<XtbMdInitialGuessCandidate>,
    ) -> Result<()> {
        if let (Some(old_mol), Some(density)) = (self.mol_last.as_ref(), self.density_last.as_ref())
        {
            if basis_compatible(mol, old_mol) && density.dim() == (old_mol.nbf, old_mol.nbf) {
                let smat = overlap_matrix_array2(mol);
                let a = projection_operator(mol, old_mol, &smat)?;
                let linalg = LinAlg::new(Backend::Auto)?;
                let at = linalg.transpose(&a);
                let p = linalg.matmul(&linalg.matmul(&a, density), &at);
                let p = symmetrized(p);
                let q = charges_from_density(mol, &p, &smat, total_charge)?;
                push_unique(candidates, XtbMdInitialGuessKind::ProjectedDensity, q);
            }
        }
        self.push_linear_or_safer(mol, total_charge, candidates)
    }

    fn push_projected_orbitals_or_safer(
        &self,
        mol: &XtbMol,
        total_charge: f64,
        _spinpol: SpinPol,
        candidates: &mut Vec<XtbMdInitialGuessCandidate>,
    ) -> Result<()> {
        if let (Some(old_mol), Some(wfn)) =
            (self.mol_last.as_ref(), self.wavefunction_last.as_ref())
        {
            if basis_compatible(mol, old_mol) {
                let smat = overlap_matrix_array2(mol);
                let a = projection_operator(mol, old_mol, &smat)?;
                let p_alpha = projected_orbital_density(&a, &smat, &wfn.c_alpha, &wfn.occ_alpha)?;
                let p_beta = projected_orbital_density(&a, &smat, &wfn.c_beta, &wfn.occ_beta)?;
                let p = &p_alpha + &p_beta;
                let q = charges_from_density(mol, &p, &smat, total_charge)?;
                push_unique(candidates, XtbMdInitialGuessKind::ProjectedOrbitals, q);
            }
        }
        self.push_projected_density_or_safer(mol, total_charge, candidates)
    }

    fn push_auxiliary_or_safer(
        &mut self,
        mol: &XtbMol,
        total_charge: f64,
        candidates: &mut Vec<XtbMdInitialGuessCandidate>,
    ) -> Result<()> {
        let predicted = match (
            self.q_last.as_ref(),
            self.aux_last.as_ref(),
            self.aux_before_last.as_ref(),
        ) {
            (Some(q_last), Some(x_last), Some(x_prev)) => {
                let omega_dt2 = self.options.auxiliary_omega_dt * self.options.auxiliary_omega_dt;
                let gamma = self.options.auxiliary_damping.clamp(0.0, 1.0);
                let mut qsh = vec![0.0; mol.nshell];
                let mut qat = vec![0.0; mol.nat];
                for i in 0..mol.nshell {
                    let x_next = 2.0 * x_last.charges_shell[i] - x_prev.charges_shell[i]
                        + omega_dt2 * (q_last.charges_shell[i] - x_last.charges_shell[i]);
                    qsh[i] = (1.0 - gamma) * x_next + gamma * q_last.charges_shell[i];
                }
                for i in 0..mol.nat {
                    let x_next = 2.0 * x_last.charges_atom[i] - x_prev.charges_atom[i]
                        + omega_dt2 * (q_last.charges_atom[i] - x_last.charges_atom[i]);
                    qat[i] = (1.0 - gamma) * x_next + gamma * q_last.charges_atom[i];
                }
                Some(enforce_restart_total_charge(
                    mol,
                    clamp_restart_step(
                        mol,
                        XtbScfRestart {
                            charges_shell: qsh,
                            charges_atom: qat,
                            spin_charges: propagate_auxiliary_spin_charges(
                                mol, q_last, x_last, x_prev, omega_dt2, gamma,
                            )?,
                        },
                        q_last,
                        self.options.max_charge_step,
                    )?,
                    total_charge,
                )?)
            }
            (Some(q_last), _, _) => Some(enforce_restart_total_charge(
                mol,
                q_last.clone(),
                total_charge,
            )?),
            _ => None,
        };

        if let Some(predicted) = predicted {
            self.aux_before_last = self.aux_last.clone();
            self.aux_last = Some(predicted.clone());
            push_unique(
                candidates,
                XtbMdInitialGuessKind::AuxiliaryChargeDynamics,
                predicted,
            );
        }
        self.push_previous_or_reference(mol, total_charge, candidates)
    }
}

impl Default for XtbMdElectronicHistory {
    fn default() -> Self {
        Self::with_default_options()
    }
}

fn restart_checked(
    mol: &XtbMol,
    qsh: Vec<f64>,
    qat: Vec<f64>,
    total_charge: f64,
) -> Result<XtbScfRestart> {
    enforce_restart_total_charge(
        mol,
        XtbScfRestart {
            charges_shell: qsh,
            charges_atom: qat,
            spin_charges: None,
        },
        total_charge,
    )
}

fn validate_restart_dims(mol: &XtbMol, restart: &XtbScfRestart) -> Result<()> {
    if restart.charges_shell.len() != mol.nshell || restart.charges_atom.len() != mol.nat {
        bail!(
            "xTB MD initial guess dimensions do not match current molecule (shells {} != {}, atoms {} != {})",
            restart.charges_shell.len(),
            mol.nshell,
            restart.charges_atom.len(),
            mol.nat
        );
    }
    if let Some(spin) = restart.spin_charges.as_ref() {
        validate_spin_dims(mol, spin)?;
    }
    Ok(())
}

fn validate_spin_dims(mol: &XtbMol, spin: &XtbSpinCharges) -> Result<()> {
    if spin.charges_shell_alpha.len() != mol.nshell
        || spin.charges_shell_beta.len() != mol.nshell
        || spin.charges_atom_alpha.len() != mol.nat
        || spin.charges_atom_beta.len() != mol.nat
    {
        bail!("xTB MD spin-resolved initial guess dimensions do not match current molecule");
    }
    Ok(())
}

fn enforce_restart_total_charge(
    mol: &XtbMol,
    mut restart: XtbScfRestart,
    total_charge: f64,
) -> Result<XtbScfRestart> {
    validate_restart_dims(mol, &restart)?;
    update_qat_from_qsh_by_atom(mol, &restart.charges_shell, &mut restart.charges_atom);
    if mol.nat == 0 {
        return Ok(restart);
    }
    let current = restart.charges_atom.iter().sum::<f64>();
    let atom_delta = (total_charge - current) / mol.nat as f64;
    let mut shell_corrections = vec![0.0; mol.nshell];
    for atom in 0..mol.nat {
        let shell_indices = mol
            .shells
            .iter()
            .enumerate()
            .filter_map(|(idx, sh)| (sh.atom == atom).then_some(idx))
            .collect::<Vec<_>>();
        let valence = shell_indices
            .iter()
            .map(|&idx| mol.shells[idx].n0.max(0) as f64)
            .sum::<f64>();
        let equal_weight = if shell_indices.is_empty() {
            0.0
        } else {
            1.0 / shell_indices.len() as f64
        };
        for &idx in &shell_indices {
            let weight = if valence > 0.0 {
                mol.shells[idx].n0.max(0) as f64 / valence
            } else {
                equal_weight
            };
            let correction = atom_delta * weight;
            restart.charges_shell[idx] += correction;
            shell_corrections[idx] += correction;
        }
    }
    if let Some(spin) = restart.spin_charges.as_mut() {
        for (idx, correction) in shell_corrections.iter().enumerate() {
            spin.charges_shell_alpha[idx] += 0.5 * correction;
            spin.charges_shell_beta[idx] += 0.5 * correction;
        }
        update_qat_from_qsh_by_atom(mol, &spin.charges_shell_alpha, &mut spin.charges_atom_alpha);
        update_qat_from_qsh_by_atom(mol, &spin.charges_shell_beta, &mut spin.charges_atom_beta);
    }
    update_qat_from_qsh_by_atom(mol, &restart.charges_shell, &mut restart.charges_atom);
    Ok(restart)
}

fn extrapolate_restart(
    mol: &XtbMol,
    q_last: &XtbScfRestart,
    q_prev: &XtbScfRestart,
    q_prev2: Option<&XtbScfRestart>,
    alpha1: f64,
    alpha2: f64,
    max_charge_step: f64,
    total_charge: f64,
) -> Result<XtbScfRestart> {
    validate_restart_dims(mol, q_last)?;
    validate_restart_dims(mol, q_prev)?;
    if let Some(q_prev2) = q_prev2 {
        validate_restart_dims(mol, q_prev2)?;
    }

    let mut qsh = vec![0.0; mol.nshell];
    for i in 0..mol.nshell {
        let linear = q_last.charges_shell[i] - q_prev.charges_shell[i];
        let quadratic = q_prev2
            .map(|q| q_last.charges_shell[i] - 2.0 * q_prev.charges_shell[i] + q.charges_shell[i])
            .unwrap_or(0.0);
        qsh[i] = q_last.charges_shell[i] + alpha1 * linear + alpha2 * quadratic;
    }
    let mut qat = vec![0.0; mol.nat];
    update_qat_from_qsh_by_atom(mol, &qsh, &mut qat);
    let predicted = XtbScfRestart {
        charges_shell: qsh,
        charges_atom: qat,
        spin_charges: extrapolate_spin_charges(mol, q_last, q_prev, q_prev2, alpha1, alpha2)?,
    };
    let predicted = clamp_restart_step(mol, predicted, q_last, max_charge_step)?;
    enforce_restart_total_charge(mol, predicted, total_charge)
}

fn clamp_restart_step(
    mol: &XtbMol,
    mut predicted: XtbScfRestart,
    reference: &XtbScfRestart,
    max_charge_step: f64,
) -> Result<XtbScfRestart> {
    validate_restart_dims(mol, &predicted)?;
    validate_restart_dims(mol, reference)?;
    let dq = max_charge_step.abs();
    if dq > 0.0 {
        if let (Some(pred_spin), Some(ref_spin)) = (
            predicted.spin_charges.as_mut(),
            reference.spin_charges.as_ref(),
        ) {
            validate_spin_dims(mol, pred_spin)?;
            validate_spin_dims(mol, ref_spin)?;
            for i in 0..mol.nshell {
                let delta_a = pred_spin.charges_shell_alpha[i] - ref_spin.charges_shell_alpha[i];
                let delta_b = pred_spin.charges_shell_beta[i] - ref_spin.charges_shell_beta[i];
                pred_spin.charges_shell_alpha[i] =
                    ref_spin.charges_shell_alpha[i] + delta_a.clamp(-dq, dq);
                pred_spin.charges_shell_beta[i] =
                    ref_spin.charges_shell_beta[i] + delta_b.clamp(-dq, dq);
                predicted.charges_shell[i] =
                    pred_spin.charges_shell_alpha[i] + pred_spin.charges_shell_beta[i];
            }
            update_qat_from_qsh_by_atom(
                mol,
                &pred_spin.charges_shell_alpha,
                &mut pred_spin.charges_atom_alpha,
            );
            update_qat_from_qsh_by_atom(
                mol,
                &pred_spin.charges_shell_beta,
                &mut pred_spin.charges_atom_beta,
            );
        } else {
            for i in 0..mol.nshell {
                let delta = predicted.charges_shell[i] - reference.charges_shell[i];
                predicted.charges_shell[i] = reference.charges_shell[i] + delta.clamp(-dq, dq);
            }
        }
        update_qat_from_qsh_by_atom(mol, &predicted.charges_shell, &mut predicted.charges_atom);
    }
    Ok(predicted)
}

fn extrapolate_spin_charges(
    mol: &XtbMol,
    q_last: &XtbScfRestart,
    q_prev: &XtbScfRestart,
    q_prev2: Option<&XtbScfRestart>,
    alpha1: f64,
    alpha2: f64,
) -> Result<Option<XtbSpinCharges>> {
    let (Some(last), Some(prev)) = (q_last.spin_charges.as_ref(), q_prev.spin_charges.as_ref())
    else {
        return Ok(None);
    };
    validate_spin_dims(mol, last)?;
    validate_spin_dims(mol, prev)?;
    let prev2 = q_prev2.and_then(|q| q.spin_charges.as_ref());
    if let Some(prev2) = prev2 {
        validate_spin_dims(mol, prev2)?;
    }

    let mut shell_alpha = vec![0.0; mol.nshell];
    let mut shell_beta = vec![0.0; mol.nshell];
    for i in 0..mol.nshell {
        shell_alpha[i] = extrapolated_value(
            last.charges_shell_alpha[i],
            prev.charges_shell_alpha[i],
            prev2.map(|q| q.charges_shell_alpha[i]),
            alpha1,
            alpha2,
        );
        shell_beta[i] = extrapolated_value(
            last.charges_shell_beta[i],
            prev.charges_shell_beta[i],
            prev2.map(|q| q.charges_shell_beta[i]),
            alpha1,
            alpha2,
        );
    }
    let mut atom_alpha = vec![0.0; mol.nat];
    let mut atom_beta = vec![0.0; mol.nat];
    update_qat_from_qsh_by_atom(mol, &shell_alpha, &mut atom_alpha);
    update_qat_from_qsh_by_atom(mol, &shell_beta, &mut atom_beta);
    Ok(Some(XtbSpinCharges {
        charges_atom_alpha: atom_alpha,
        charges_shell_alpha: shell_alpha,
        charges_atom_beta: atom_beta,
        charges_shell_beta: shell_beta,
    }))
}

fn propagate_auxiliary_spin_charges(
    mol: &XtbMol,
    q_last: &XtbScfRestart,
    x_last: &XtbScfRestart,
    x_prev: &XtbScfRestart,
    omega_dt2: f64,
    gamma: f64,
) -> Result<Option<XtbSpinCharges>> {
    let (Some(q), Some(last), Some(prev)) = (
        q_last.spin_charges.as_ref(),
        x_last.spin_charges.as_ref(),
        x_prev.spin_charges.as_ref(),
    ) else {
        return Ok(None);
    };
    validate_spin_dims(mol, q)?;
    validate_spin_dims(mol, last)?;
    validate_spin_dims(mol, prev)?;

    let mut shell_alpha = vec![0.0; mol.nshell];
    let mut shell_beta = vec![0.0; mol.nshell];
    for i in 0..mol.nshell {
        let x_next_a = 2.0 * last.charges_shell_alpha[i] - prev.charges_shell_alpha[i]
            + omega_dt2 * (q.charges_shell_alpha[i] - last.charges_shell_alpha[i]);
        let x_next_b = 2.0 * last.charges_shell_beta[i] - prev.charges_shell_beta[i]
            + omega_dt2 * (q.charges_shell_beta[i] - last.charges_shell_beta[i]);
        shell_alpha[i] = (1.0 - gamma) * x_next_a + gamma * q.charges_shell_alpha[i];
        shell_beta[i] = (1.0 - gamma) * x_next_b + gamma * q.charges_shell_beta[i];
    }
    let mut atom_alpha = vec![0.0; mol.nat];
    let mut atom_beta = vec![0.0; mol.nat];
    update_qat_from_qsh_by_atom(mol, &shell_alpha, &mut atom_alpha);
    update_qat_from_qsh_by_atom(mol, &shell_beta, &mut atom_beta);
    Ok(Some(XtbSpinCharges {
        charges_atom_alpha: atom_alpha,
        charges_shell_alpha: shell_alpha,
        charges_atom_beta: atom_beta,
        charges_shell_beta: shell_beta,
    }))
}

fn extrapolated_value(last: f64, prev: f64, prev2: Option<f64>, alpha1: f64, alpha2: f64) -> f64 {
    let linear = last - prev;
    let quadratic = prev2.map(|q| last - 2.0 * prev + q).unwrap_or(0.0);
    last + alpha1 * linear + alpha2 * quadratic
}

fn charges_from_density(
    mol: &XtbMol,
    density: &Array2<f64>,
    smat: &Array2<f64>,
    total_charge: f64,
) -> Result<XtbScfRestart> {
    if density.dim() != (mol.nbf, mol.nbf) || smat.dim() != (mol.nbf, mol.nbf) {
        bail!("density/overlap dimensions are incompatible with the current xTB basis");
    }
    let mut qsh = vec![0.0; mol.nshell];
    let mut oqsh = vec![0.0; mol.nshell];
    let mut qat = vec![0.0; mol.nat];
    let mut oqat = vec![0.0; mol.nat];
    update_shell_atom_charges_array2(mol, density, smat, &mut qsh, &mut qat, &mut oqsh, &mut oqat);
    restart_checked(mol, qsh, qat, total_charge)
}

fn basis_compatible(new_mol: &XtbMol, old_mol: &XtbMol) -> bool {
    new_mol.nat == old_mol.nat
        && new_mol.nshell == old_mol.nshell
        && new_mol.nbf == old_mol.nbf
        && new_mol.attyp == old_mol.attyp
        && new_mol
            .shells
            .iter()
            .zip(old_mol.shells.iter())
            .all(|(a, b)| a.atom == b.atom && a.shtyp == b.shtyp && a.n0 == b.n0)
}

fn cross_overlap_matrix_array2(new_mol: &XtbMol, old_mol: &XtbMol) -> Result<Array2<f64>> {
    if !basis_compatible(new_mol, old_mol) {
        bail!("cannot build xTB cross-overlap for incompatible basis histories");
    }
    let mut s = Array2::<f64>::zeros((new_mol.nbf, old_mol.nbf));
    for i in 0..new_mol.nshell {
        let sh_new = &new_mol.shells[i];
        let a_new = sh_new.aosh;
        let n_new = shell_ao_count(sh_new.shtyp);
        let c_new = new_mol.x_bohr[sh_new.atom];
        for j in 0..old_mol.nshell {
            let sh_old = &old_mol.shells[j];
            let a_old = sh_old.aosh;
            let n_old = shell_ao_count(sh_old.shtyp);
            let c_old = old_mol.x_bohr[sh_old.atom];
            for mu in 0..n_new {
                for nu in 0..n_old {
                    s[(a_new + mu, a_old + nu)] =
                        overlap_shell_sao(sh_new, mu, &c_new, sh_old, nu, &c_old);
                }
            }
        }
    }
    Ok(s)
}

fn projection_operator(
    new_mol: &XtbMol,
    old_mol: &XtbMol,
    smat_new: &Array2<f64>,
) -> Result<Array2<f64>> {
    let s_cross = cross_overlap_matrix_array2(new_mol, old_mol)?;
    let linalg = LinAlg::new(Backend::Auto)?;
    let s_inv = linalg.inv(smat_new)?;
    Ok(linalg.matmul(&s_inv, &s_cross))
}

fn projected_orbital_density(
    projection: &Array2<f64>,
    smat_new: &Array2<f64>,
    c_old: &Array2<f64>,
    occ: &[f64],
) -> Result<Array2<f64>> {
    let linalg = LinAlg::new(Backend::Auto)?;
    let c_projected = linalg.matmul(projection, c_old);
    let st = linalg.matmul(&linalg.transpose(&c_projected), smat_new);
    let metric = linalg.matmul(&st, &c_projected);
    let metric_inv_sqrt = symmetric_inverse_sqrt(&metric)?;
    let c_orth = linalg.matmul(&c_projected, &metric_inv_sqrt);
    Ok(density_matrix_from_c_with_occ_array2(&c_orth, occ))
}

fn symmetric_inverse_sqrt(a: &Array2<f64>) -> Result<Array2<f64>> {
    let linalg = LinAlg::new(Backend::Auto)?;
    let (evals, evecs) = linalg.eigh(a)?;
    let n = evals.len();
    let mut d = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        let ev = evals[i];
        if ev <= 1e-12 {
            return Err(anyhow!(
                "projected orbital metric is not positive definite (lambda={ev:.3e})"
            ));
        }
        d[(i, i)] = 1.0 / ev.sqrt();
    }
    let tmp = linalg.matmul(&evecs, &d);
    Ok(linalg.matmul(&tmp, &linalg.transpose(&evecs)))
}

fn symmetrized(mut a: Array2<f64>) -> Array2<f64> {
    let (n, m) = a.dim();
    if n != m {
        return a;
    }
    for i in 0..n {
        for j in 0..i {
            let val = 0.5 * (a[(i, j)] + a[(j, i)]);
            a[(i, j)] = val;
            a[(j, i)] = val;
        }
    }
    a
}

fn push_unique(
    candidates: &mut Vec<XtbMdInitialGuessCandidate>,
    kind: XtbMdInitialGuessKind,
    restart: XtbScfRestart,
) {
    if candidates.iter().any(|candidate| candidate.kind == kind) {
        return;
    }
    candidates.push(XtbMdInitialGuessCandidate { kind, restart });
}

#[cfg(test)]
mod tests {
    use super::super::core::{Shell, XtbMol};
    use super::*;

    fn shell(atom: usize, aosh: usize) -> Shell {
        Shell {
            atom,
            attyp: 0,
            shtyp: 1,
            aosh,
            n0: 1,
            zeta: vec![1.0],
            djk: vec![1.0],
            ha: 0.0,
            k_cn: 0.0,
            k_poly: 0.0,
            en: 0.0,
            rcov: 1.0,
            eta_sc: 1.0,
            gamma: 1.0,
            valence: true,
        }
    }

    fn test_mol() -> XtbMol {
        XtbMol {
            nat: 2,
            nelec: 2,
            nocc: 1,
            nshell: 2,
            nbf: 2,
            attyp: vec![0, 0],
            shells: vec![shell(0, 0), shell(1, 1)],
            x_bohr: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        }
    }

    fn restart(q0: f64, q1: f64) -> XtbScfRestart {
        XtbScfRestart {
            charges_atom: vec![q0, q1],
            charges_shell: vec![q0, q1],
            spin_charges: None,
        }
    }

    fn assert_close(a: f64, b: f64) {
        assert!((a - b).abs() < 1.0e-12, "{a} != {b}");
    }

    #[test]
    fn first_auto_candidate_is_reference_without_history() -> Result<()> {
        let mol = test_mol();
        let history = XtbMdElectronicHistory::with_default_options();
        let mut candidates = Vec::new();
        history.push_linear_or_safer(&mol, 1.0, &mut candidates)?;

        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].kind, XtbMdInitialGuessKind::Reference);
        assert_close(candidates[0].restart.charges_atom.iter().sum::<f64>(), 1.0);
        Ok(())
    }

    #[test]
    fn second_auto_candidate_uses_previous_charges() -> Result<()> {
        let mol = test_mol();
        let mut history = XtbMdElectronicHistory::with_default_options();
        history.q_last = Some(restart(0.2, -0.2));
        let mut candidates = Vec::new();
        history.push_linear_or_safer(&mol, 0.0, &mut candidates)?;

        assert_eq!(candidates[0].kind, XtbMdInitialGuessKind::PreviousCharges);
        assert_eq!(candidates[1].kind, XtbMdInitialGuessKind::Reference);
        assert_close(candidates[0].restart.charges_shell[0], 0.2);
        assert_close(candidates[0].restart.charges_shell[1], -0.2);
        Ok(())
    }

    #[test]
    fn third_auto_candidate_uses_linear_extrapolation() -> Result<()> {
        let mol = test_mol();
        let mut history = XtbMdElectronicHistory::with_default_options();
        history.q_before_last = Some(restart(0.0, 0.0));
        history.q_last = Some(restart(0.1, -0.1));
        let mut candidates = Vec::new();
        history.push_linear_or_safer(&mol, 0.0, &mut candidates)?;

        assert_eq!(
            candidates[0].kind,
            XtbMdInitialGuessKind::LinearChargeExtrapolation
        );
        assert_close(candidates[0].restart.charges_shell[0], 0.15);
        assert_close(candidates[0].restart.charges_shell[1], -0.15);
        Ok(())
    }

    #[test]
    fn auto_fallback_order_is_linear_previous_reference() -> Result<()> {
        let mol = test_mol();
        let mut history = XtbMdElectronicHistory::with_default_options();
        history.q_before_last = Some(restart(0.0, 0.0));
        history.q_last = Some(restart(0.1, -0.1));
        let mut candidates = Vec::new();
        history.push_linear_or_safer(&mol, 0.0, &mut candidates)?;
        let kinds = candidates.iter().map(|c| c.kind).collect::<Vec<_>>();

        assert_eq!(
            kinds,
            vec![
                XtbMdInitialGuessKind::LinearChargeExtrapolation,
                XtbMdInitialGuessKind::PreviousCharges,
                XtbMdInitialGuessKind::Reference,
            ]
        );
        Ok(())
    }

    #[test]
    fn extrapolation_clamp_preserves_total_charge_for_conserved_history() -> Result<()> {
        let mol = test_mol();
        let q_last = restart(0.1, -0.1);
        let q_prev = restart(-0.7, 0.7);
        let predicted = extrapolate_restart(&mol, &q_last, &q_prev, None, 1.0, 0.0, 0.2, 0.0)?;

        assert_close(predicted.charges_atom.iter().sum::<f64>(), 0.0);
        assert_close(predicted.charges_shell[0], 0.3);
        assert_close(predicted.charges_shell[1], -0.3);
        Ok(())
    }

    #[test]
    fn fallback_order_for_quadratic_is_quadratic_linear_previous_reference() -> Result<()> {
        let mol = test_mol();
        let mut history = XtbMdElectronicHistory::with_default_options();
        history.q_two_before_last = Some(restart(-0.1, 0.1));
        history.q_before_last = Some(restart(0.0, 0.0));
        history.q_last = Some(restart(0.1, -0.1));
        let mut candidates = Vec::new();
        history.push_quadratic_or_safer(&mol, 0.0, &mut candidates)?;
        let kinds = candidates.iter().map(|c| c.kind).collect::<Vec<_>>();

        assert_eq!(
            kinds,
            vec![
                XtbMdInitialGuessKind::QuadraticChargeExtrapolation,
                XtbMdInitialGuessKind::LinearChargeExtrapolation,
                XtbMdInitialGuessKind::PreviousCharges,
                XtbMdInitialGuessKind::Reference,
            ]
        );
        Ok(())
    }

    #[test]
    fn spin_scaled_uhf_restart_preserves_total_charge() -> Result<()> {
        let mol = test_mol();
        let restart = restart(0.4, -0.2);
        let mut qsh_a = vec![0.0; mol.nshell];
        let mut qsh_b = vec![0.0; mol.nshell];
        let mut qat_a = vec![0.0; mol.nat];
        let mut qat_b = vec![0.0; mol.nat];

        restart.assign_spin_charges(
            &mol, 0.75, 0.25, &mut qsh_a, &mut qat_a, &mut qsh_b, &mut qat_b,
        )?;

        assert_close(qsh_a.iter().sum::<f64>() + qsh_b.iter().sum::<f64>(), 0.2);
        assert_close(qat_a.iter().sum::<f64>() + qat_b.iter().sum::<f64>(), 0.2);
        Ok(())
    }
}
