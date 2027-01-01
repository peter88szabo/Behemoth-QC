//! Spin diagnostics and spin-penalty operators for determinant CASCI.

use std::collections::HashMap;

use anyhow::{ensure, Result};
use ndarray::{Array1, Array2};

use crate::numeric::davidson::DavidsonOperator;

use super::determinant::{apply_operator_string, spin_orbital_index, Determinant};
use super::hamiltonian::CasciHamiltonian;
use super::types::{LeadingDeterminant, SpinLabel, SpinPenaltyMode, SpinPenaltyOptions};

pub fn spin_squared_apply(
    determinants: &[Determinant],
    n_orbitals: usize,
    n_alpha: usize,
    n_beta: usize,
    ci_vector: &Array1<f64>,
) -> Result<Array1<f64>> {
    ensure!(
        ci_vector.len() == determinants.len(),
        "CI vector length does not match determinant basis"
    );
    let ms = 0.5 * (n_alpha as f64 - n_beta as f64);
    let mut out = ci_vector.clone() * (ms * ms);

    let minus_basis = spin_flip_basis(determinants, n_orbitals, false);
    let plus_basis = spin_flip_basis(determinants, n_orbitals, true);

    let w_minus = spin_flip_apply(determinants, &minus_basis, n_orbitals, false, ci_vector)?;
    let u_plus_minus = spin_flip_apply(&minus_basis, determinants, n_orbitals, true, &w_minus)?;

    let w_plus = spin_flip_apply(determinants, &plus_basis, n_orbitals, true, ci_vector)?;
    let u_minus_plus = spin_flip_apply(&plus_basis, determinants, n_orbitals, false, &w_plus)?;

    for i in 0..out.len() {
        out[i] += 0.5 * (u_plus_minus[i] + u_minus_plus[i]);
    }
    Ok(out)
}

pub fn spin_squared_expectation(
    determinants: &[Determinant],
    n_orbitals: usize,
    n_alpha: usize,
    n_beta: usize,
    ci_vector: &Array1<f64>,
) -> Result<f64> {
    let s2c = spin_squared_apply(determinants, n_orbitals, n_alpha, n_beta, ci_vector)?;
    Ok(ci_vector.dot(&s2c))
}

/// Applies S^2 when alpha and beta spatial orbitals are separately
/// orthonormal. `alpha_beta_overlap[p,q] = <phi_p^alpha|phi_q^beta>` reduces
/// this expression to the common-orbital implementation when it is identity.
pub fn spin_squared_apply_with_alpha_beta_overlap(
    determinants: &[Determinant],
    n_orbitals: usize,
    n_alpha: usize,
    n_beta: usize,
    alpha_beta_overlap: &Array2<f64>,
    ci_vector: &Array1<f64>,
) -> Result<Array1<f64>> {
    ensure!(
        alpha_beta_overlap.dim() == (n_orbitals, n_orbitals),
        "alpha-beta active-orbital overlap has the wrong dimension"
    );
    ensure!(
        ci_vector.len() == determinants.len(),
        "CI vector length does not match determinant basis"
    );
    let ms = 0.5 * (n_alpha as f64 - n_beta as f64);
    let mut out = ci_vector.clone() * (ms * ms);
    let minus_basis =
        spin_flip_basis_with_overlap(determinants, n_orbitals, false, alpha_beta_overlap);
    let plus_basis =
        spin_flip_basis_with_overlap(determinants, n_orbitals, true, alpha_beta_overlap);
    let w_minus = spin_flip_apply_with_overlap(
        determinants,
        &minus_basis,
        n_orbitals,
        false,
        alpha_beta_overlap,
        ci_vector,
    )?;
    let u_plus_minus = spin_flip_apply_with_overlap(
        &minus_basis,
        determinants,
        n_orbitals,
        true,
        alpha_beta_overlap,
        &w_minus,
    )?;
    let w_plus = spin_flip_apply_with_overlap(
        determinants,
        &plus_basis,
        n_orbitals,
        true,
        alpha_beta_overlap,
        ci_vector,
    )?;
    let u_minus_plus = spin_flip_apply_with_overlap(
        &plus_basis,
        determinants,
        n_orbitals,
        false,
        alpha_beta_overlap,
        &w_plus,
    )?;
    for i in 0..out.len() {
        out[i] += 0.5 * (u_plus_minus[i] + u_minus_plus[i]);
    }
    Ok(out)
}

pub fn spin_squared_expectation_with_alpha_beta_overlap(
    determinants: &[Determinant],
    n_orbitals: usize,
    n_alpha: usize,
    n_beta: usize,
    alpha_beta_overlap: &Array2<f64>,
    ci_vector: &Array1<f64>,
) -> Result<f64> {
    let applied = spin_squared_apply_with_alpha_beta_overlap(
        determinants,
        n_orbitals,
        n_alpha,
        n_beta,
        alpha_beta_overlap,
        ci_vector,
    )?;
    Ok(ci_vector.dot(&applied))
}

pub fn leading_determinants(
    determinants: &[Determinant],
    ci_vector: &Array1<f64>,
    max_items: usize,
) -> Result<Vec<LeadingDeterminant>> {
    ensure!(
        ci_vector.len() == determinants.len(),
        "CI vector length does not match determinant basis"
    );
    let mut items = determinants
        .iter()
        .copied()
        .zip(ci_vector.iter().copied())
        .enumerate()
        .map(|(index, (determinant, coefficient))| LeadingDeterminant {
            index,
            determinant,
            coefficient,
            weight: coefficient * coefficient,
        })
        .collect::<Vec<_>>();
    items.sort_by(|a, b| {
        b.weight
            .partial_cmp(&a.weight)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    items.truncate(max_items);
    Ok(items)
}

pub fn determinant_occupation_string(determinant: Determinant, n_orbitals: usize) -> String {
    let (alpha, beta) = determinant_occupation_columns(determinant, n_orbitals);
    format!("alpha={} beta={}", alpha, beta)
}

pub fn determinant_occupation_columns(
    determinant: Determinant,
    n_orbitals: usize,
) -> (String, String) {
    let mut alpha = String::with_capacity(n_orbitals);
    let mut beta = String::with_capacity(n_orbitals);
    for p in 0..n_orbitals {
        alpha.push(if determinant.alpha_bits & (1_u64 << p) != 0 {
            '1'
        } else {
            '0'
        });
        beta.push(if determinant.beta_bits & (1_u64 << p) != 0 {
            '1'
        } else {
            '0'
        });
    }
    (alpha, beta)
}

#[derive(Debug, Clone)]
pub struct SpinPenaltyHamiltonian<'a> {
    pub hamiltonian: &'a CasciHamiltonian,
    pub options: SpinPenaltyOptions,
}

impl<'a> SpinPenaltyHamiltonian<'a> {
    pub fn new(hamiltonian: &'a CasciHamiltonian, options: SpinPenaltyOptions) -> Self {
        Self {
            hamiltonian,
            options,
        }
    }

    fn penalty_apply(&self, x: &Array1<f64>) -> Result<Array1<f64>> {
        let s0 = self.options.target_spin * (self.options.target_spin + 1.0);
        let lambda = self.options.effective_lambda();
        let sx = spin_squared_apply(
            &self.hamiltonian.determinants,
            self.hamiltonian.integrals.n_orbitals,
            self.hamiltonian.integrals.n_alpha,
            self.hamiltonian.integrals.n_beta,
            x,
        )?;
        match self.options.mode {
            SpinPenaltyMode::Linear => {
                let mut out = sx;
                for i in 0..out.len() {
                    out[i] -= s0 * x[i];
                    out[i] *= lambda;
                }
                Ok(out)
            }
            SpinPenaltyMode::Quadratic => {
                let ssx = spin_squared_apply(
                    &self.hamiltonian.determinants,
                    self.hamiltonian.integrals.n_orbitals,
                    self.hamiltonian.integrals.n_alpha,
                    self.hamiltonian.integrals.n_beta,
                    &sx,
                )?;
                let mut out = Array1::<f64>::zeros(x.len());
                for i in 0..out.len() {
                    out[i] = lambda * (ssx[i] - 2.0 * s0 * sx[i] + s0 * s0 * x[i]);
                }
                Ok(out)
            }
        }
    }
}

impl DavidsonOperator for SpinPenaltyHamiltonian<'_> {
    fn dimension(&self) -> usize {
        self.hamiltonian.dimension()
    }

    fn diagonal(&self) -> Result<Array1<f64>> {
        self.hamiltonian.diagonal()
    }

    fn apply(&self, x: &Array1<f64>) -> Result<Array1<f64>> {
        let mut out = self.hamiltonian.apply(x)?;
        let penalty = self.penalty_apply(x)?;
        for i in 0..out.len() {
            out[i] += penalty[i];
        }
        Ok(out)
    }

    fn apply_block(&self, x: &Array2<f64>) -> Result<Array2<f64>> {
        ensure!(
            x.nrows() == self.dimension(),
            "spin-penalty block dimension mismatch"
        );
        let mut out = Array2::<f64>::zeros((self.dimension(), x.ncols()));
        for col in 0..x.ncols() {
            let y = self.apply(&x.column(col).to_owned())?;
            out.column_mut(col).assign(&y);
        }
        Ok(out)
    }
}

fn spin_flip_basis(
    determinants: &[Determinant],
    n_orbitals: usize,
    beta_to_alpha: bool,
) -> Vec<Determinant> {
    let mut set = HashMap::<Determinant, ()>::new();
    for &det in determinants {
        for p in 0..n_orbitals {
            let from_alpha = !beta_to_alpha;
            let to_alpha = beta_to_alpha;
            let from = spin_orbital_index(n_orbitals, p, from_alpha);
            let to = spin_orbital_index(n_orbitals, p, to_alpha);
            if let Some(applied) = apply_operator_string(det, n_orbitals, &[to], &[from]) {
                set.insert(applied.determinant, ());
            }
        }
    }
    let mut basis = set.into_keys().collect::<Vec<_>>();
    basis.sort_unstable();
    basis
}

fn spin_flip_apply(
    source_basis: &[Determinant],
    target_basis: &[Determinant],
    n_orbitals: usize,
    beta_to_alpha: bool,
    vector: &Array1<f64>,
) -> Result<Array1<f64>> {
    ensure!(
        vector.len() == source_basis.len(),
        "spin-flip source vector length mismatch"
    );
    let target_index = target_basis
        .iter()
        .copied()
        .enumerate()
        .map(|(i, det)| (det, i))
        .collect::<HashMap<_, _>>();
    let mut out = Array1::<f64>::zeros(target_basis.len());
    for (source_index, &det) in source_basis.iter().enumerate() {
        let c = vector[source_index];
        if c.abs() == 0.0 {
            continue;
        }
        for p in 0..n_orbitals {
            let from_alpha = !beta_to_alpha;
            let to_alpha = beta_to_alpha;
            let from = spin_orbital_index(n_orbitals, p, from_alpha);
            let to = spin_orbital_index(n_orbitals, p, to_alpha);
            if let Some(applied) = apply_operator_string(det, n_orbitals, &[to], &[from]) {
                if let Some(&target) = target_index.get(&applied.determinant) {
                    out[target] += f64::from(applied.phase) * c;
                }
            }
        }
    }
    Ok(out)
}

fn spin_flip_basis_with_overlap(
    determinants: &[Determinant],
    n_orbitals: usize,
    beta_to_alpha: bool,
    overlap: &Array2<f64>,
) -> Vec<Determinant> {
    let mut set = HashMap::<Determinant, ()>::new();
    for &det in determinants {
        for to in 0..n_orbitals {
            for from in 0..n_orbitals {
                let coefficient = if beta_to_alpha {
                    overlap[(to, from)]
                } else {
                    overlap[(from, to)]
                };
                if coefficient.abs() < 1.0e-15 {
                    continue;
                }
                let from_spin = spin_orbital_index(n_orbitals, from, !beta_to_alpha);
                let to_spin = spin_orbital_index(n_orbitals, to, beta_to_alpha);
                if let Some(applied) =
                    apply_operator_string(det, n_orbitals, &[to_spin], &[from_spin])
                {
                    set.insert(applied.determinant, ());
                }
            }
        }
    }
    let mut basis = set.into_keys().collect::<Vec<_>>();
    basis.sort_unstable();
    basis
}

fn spin_flip_apply_with_overlap(
    source_basis: &[Determinant],
    target_basis: &[Determinant],
    n_orbitals: usize,
    beta_to_alpha: bool,
    overlap: &Array2<f64>,
    vector: &Array1<f64>,
) -> Result<Array1<f64>> {
    ensure!(
        vector.len() == source_basis.len(),
        "spin-flip source vector length mismatch"
    );
    let target_index = target_basis
        .iter()
        .copied()
        .enumerate()
        .map(|(i, det)| (det, i))
        .collect::<HashMap<_, _>>();
    let mut out = Array1::<f64>::zeros(target_basis.len());
    for (source_index, &det) in source_basis.iter().enumerate() {
        let c = vector[source_index];
        if c.abs() == 0.0 {
            continue;
        }
        for to in 0..n_orbitals {
            for from in 0..n_orbitals {
                let coefficient = if beta_to_alpha {
                    overlap[(to, from)]
                } else {
                    overlap[(from, to)]
                };
                if coefficient.abs() < 1.0e-15 {
                    continue;
                }
                let from_spin = spin_orbital_index(n_orbitals, from, !beta_to_alpha);
                let to_spin = spin_orbital_index(n_orbitals, to, beta_to_alpha);
                if let Some(applied) =
                    apply_operator_string(det, n_orbitals, &[to_spin], &[from_spin])
                {
                    if let Some(&target) = target_index.get(&applied.determinant) {
                        out[target] += coefficient * f64::from(applied.phase) * c;
                    }
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::super::determinant::generate_determinants;
    use super::*;
    use ndarray::array;

    #[test]
    fn spin_label_covers_common_multiplicities() {
        let cases = [
            (0.0, SpinLabel::Singlet),
            (0.75, SpinLabel::Doublet),
            (2.0, SpinLabel::Triplet),
            (3.75, SpinLabel::Quartet),
            (6.0, SpinLabel::Quintet),
            (8.75, SpinLabel::Sextet),
            (12.0, SpinLabel::Septet),
            (15.75, SpinLabel::Octet),
            (1.2, SpinLabel::MixedSpin),
        ];
        for (s2, label) in cases {
            assert_eq!(SpinLabel::from_spin_squared(s2), label);
        }
    }

    #[test]
    fn closed_shell_single_determinant_has_zero_spin() -> Result<()> {
        let determinants = generate_determinants(2, 1, 1)?;
        let index = determinants
            .iter()
            .position(|det| det.alpha_bits == 0b01 && det.beta_bits == 0b01)
            .unwrap();
        let mut c = Array1::<f64>::zeros(determinants.len());
        c[index] = 1.0;
        let s2 = spin_squared_expectation(&determinants, 2, 1, 1, &c)?;
        assert!(s2.abs() < 1.0e-12);
        Ok(())
    }

    #[test]
    fn triplet_ms_zero_combination_has_s2_two() -> Result<()> {
        let determinants = generate_determinants(2, 1, 1)?;
        let ia = determinants
            .iter()
            .position(|det| det.alpha_bits == 0b01 && det.beta_bits == 0b10)
            .unwrap();
        let ib = determinants
            .iter()
            .position(|det| det.alpha_bits == 0b10 && det.beta_bits == 0b01)
            .unwrap();
        let inv = 1.0 / 2.0_f64.sqrt();
        let mut c = Array1::<f64>::zeros(determinants.len());
        c[ia] = inv;
        c[ib] = -inv;
        let s2 = spin_squared_expectation(&determinants, 2, 1, 1, &c)?;
        assert!((s2 - 2.0).abs() < 1.0e-12);
        Ok(())
    }

    #[test]
    fn doublet_single_determinant_has_three_quarters() -> Result<()> {
        let determinants = generate_determinants(2, 1, 0)?;
        let c = array![1.0, 0.0];
        let s2 = spin_squared_expectation(&determinants, 2, 1, 0, &c)?;
        assert!((s2 - 0.75).abs() < 1.0e-12);
        Ok(())
    }

    #[test]
    fn overlap_aware_spin_operator_reduces_to_common_orbitals() -> Result<()> {
        let determinants = generate_determinants(2, 1, 1)?;
        let c = array![1.0, 0.0, 0.0, 0.0];
        let identity = Array2::eye(2);
        let ordinary = spin_squared_expectation(&determinants, 2, 1, 1, &c)?;
        let generalized = spin_squared_expectation_with_alpha_beta_overlap(
            &determinants,
            2,
            1,
            1,
            &identity,
            &c,
        )?;
        assert!((ordinary - generalized).abs() < 1.0e-12);
        Ok(())
    }
}
