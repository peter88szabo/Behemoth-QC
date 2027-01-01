//! Direct determinant CASCI Hamiltonian application.
//!
//! References:
//! I. Shavitt, The Method of Configuration Interaction, Methods of Electronic Structure Theory, 1977.
//! B. O. Roos, The complete active space self-consistent field method and its applications, Adv. Chem. Phys. 69, 1987.
//! E. R. Davidson, J. Comput. Phys. 17, 87-94, 1975, for the iterative diagonalizer used by this module.

use std::collections::HashMap;

use anyhow::{ensure, Result};
use ndarray::{Array1, Array2};

use crate::numeric::davidson::DavidsonOperator;

use super::determinant::{
    apply_operator_string, generate_determinants, spin_orbital_index, validate_spin_electrons,
    Determinant,
};
use super::types::ActiveSpaceIntegrals;

#[derive(Debug, Clone)]
pub struct CasciHamiltonian {
    pub integrals: ActiveSpaceIntegrals,
    pub determinants: Vec<Determinant>,
    index: HashMap<Determinant, usize>,
    diagonal_cache: Array1<f64>,
}

impl CasciHamiltonian {
    pub fn new(integrals: ActiveSpaceIntegrals) -> Result<Self> {
        integrals.validate()?;
        validate_spin_electrons(integrals.n_orbitals, integrals.n_alpha, integrals.n_beta)?;
        let determinants =
            generate_determinants(integrals.n_orbitals, integrals.n_alpha, integrals.n_beta)?;
        Self::with_determinants(integrals, determinants)
    }

    pub fn with_determinants(
        integrals: ActiveSpaceIntegrals,
        determinants: Vec<Determinant>,
    ) -> Result<Self> {
        integrals.validate()?;
        ensure!(!determinants.is_empty(), "CASCI determinant basis is empty");

        let mut index = HashMap::with_capacity(determinants.len());
        for (i, &det) in determinants.iter().enumerate() {
            ensure!(
                det.alpha_count() == integrals.n_alpha && det.beta_count() == integrals.n_beta,
                "determinant electron count does not match active-space spin sector"
            );
            ensure!(
                index.insert(det, i).is_none(),
                "duplicate determinant in CASCI basis"
            );
        }

        let mut hamiltonian = Self {
            integrals,
            determinants,
            index,
            diagonal_cache: Array1::<f64>::zeros(0),
        };
        hamiltonian.diagonal_cache = hamiltonian.compute_diagonal();
        Ok(hamiltonian)
    }

    pub fn dimension(&self) -> usize {
        self.determinants.len()
    }

    pub fn dense_matrix(&self) -> Array2<f64> {
        let n = self.dimension();
        let mut matrix = Array2::<f64>::zeros((n, n));
        for col in 0..n {
            let mut unit = Array1::<f64>::zeros(n);
            unit[col] = 1.0;
            let sigma = self.apply_ci_vector(&unit);
            for row in 0..n {
                matrix[(row, col)] = sigma[row];
            }
        }
        symmetrize_dense(&mut matrix);
        matrix
    }

    pub fn apply_ci_vector(&self, coefficients: &Array1<f64>) -> Array1<f64> {
        let n_det = self.dimension();
        assert_eq!(coefficients.len(), n_det);
        let mut sigma = Array1::<f64>::zeros(n_det);

        for (ket_index, &det) in self.determinants.iter().enumerate() {
            let c = coefficients[ket_index];
            if c.abs() == 0.0 {
                continue;
            }
            sigma[ket_index] += self.integrals.core_energy * c;
            self.accumulate_one_body(det, c, &mut sigma);
            self.accumulate_two_body(det, c, &mut sigma);
        }
        sigma
    }

    pub fn matrix_element(&self, bra: Determinant, ket: Determinant) -> f64 {
        let mut value = if bra == ket {
            self.integrals.core_energy
        } else {
            0.0
        };
        value += self.one_body_matrix_element(bra, ket);
        value += self.two_body_matrix_element(bra, ket);
        value
    }

    pub fn diagonal_element(&self, determinant_index: usize) -> f64 {
        self.diagonal_cache[determinant_index]
    }

    fn compute_diagonal(&self) -> Array1<f64> {
        let mut diagonal = Array1::<f64>::zeros(self.determinants.len());
        for (i, &det) in self.determinants.iter().enumerate() {
            diagonal[i] = self.matrix_element(det, det);
        }
        diagonal
    }

    fn accumulate_one_body(&self, ket: Determinant, coefficient: f64, sigma: &mut Array1<f64>) {
        let n = self.integrals.n_orbitals;
        for p in 0..n {
            for q in 0..n {
                let h = self.integrals.one_body[(p, q)];
                if h.abs() == 0.0 {
                    continue;
                }
                for &is_alpha in &[true, false] {
                    let p_spin = spin_orbital_index(n, p, is_alpha);
                    let q_spin = spin_orbital_index(n, q, is_alpha);
                    if let Some(applied) = apply_operator_string(ket, n, &[p_spin], &[q_spin]) {
                        if let Some(&bra_index) = self.index.get(&applied.determinant) {
                            sigma[bra_index] += h * f64::from(applied.phase) * coefficient;
                        }
                    }
                }
            }
        }
    }

    fn accumulate_two_body(&self, ket: Determinant, coefficient: f64, sigma: &mut Array1<f64>) {
        let n = self.integrals.n_orbitals;
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        let v = 0.5 * self.integrals.two_body[(p, q, r, s)];
                        if v.abs() == 0.0 {
                            continue;
                        }
                        for &spin_sigma in &[true, false] {
                            for &spin_tau in &[true, false] {
                                let p_spin = spin_orbital_index(n, p, spin_sigma);
                                let q_spin = spin_orbital_index(n, q, spin_sigma);
                                let r_spin = spin_orbital_index(n, r, spin_tau);
                                let s_spin = spin_orbital_index(n, s, spin_tau);
                                if let Some(applied) = apply_operator_string(
                                    ket,
                                    n,
                                    &[p_spin, r_spin],
                                    // a^+_p a^+_r a_s a_q: the helper accepts
                                    // each operator string in left-to-right
                                    // order and applies it right-to-left.
                                    &[s_spin, q_spin],
                                ) {
                                    if let Some(&bra_index) = self.index.get(&applied.determinant) {
                                        sigma[bra_index] +=
                                            v * f64::from(applied.phase) * coefficient;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn one_body_matrix_element(&self, bra: Determinant, ket: Determinant) -> f64 {
        let n = self.integrals.n_orbitals;
        let mut value = 0.0;
        for p in 0..n {
            for q in 0..n {
                let h = self.integrals.one_body[(p, q)];
                if h.abs() == 0.0 {
                    continue;
                }
                for &is_alpha in &[true, false] {
                    let p_spin = spin_orbital_index(n, p, is_alpha);
                    let q_spin = spin_orbital_index(n, q, is_alpha);
                    if let Some(applied) = apply_operator_string(ket, n, &[p_spin], &[q_spin]) {
                        if applied.determinant == bra {
                            value += h * f64::from(applied.phase);
                        }
                    }
                }
            }
        }
        value
    }

    fn two_body_matrix_element(&self, bra: Determinant, ket: Determinant) -> f64 {
        let n = self.integrals.n_orbitals;
        let mut value = 0.0;
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        let v = 0.5 * self.integrals.two_body[(p, q, r, s)];
                        if v.abs() == 0.0 {
                            continue;
                        }
                        for &spin_sigma in &[true, false] {
                            for &spin_tau in &[true, false] {
                                let p_spin = spin_orbital_index(n, p, spin_sigma);
                                let q_spin = spin_orbital_index(n, q, spin_sigma);
                                let r_spin = spin_orbital_index(n, r, spin_tau);
                                let s_spin = spin_orbital_index(n, s, spin_tau);
                                if let Some(applied) = apply_operator_string(
                                    ket,
                                    n,
                                    &[p_spin, r_spin],
                                    &[s_spin, q_spin],
                                ) {
                                    if applied.determinant == bra {
                                        value += v * f64::from(applied.phase);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        value
    }
}

impl DavidsonOperator for CasciHamiltonian {
    fn dimension(&self) -> usize {
        self.dimension()
    }

    fn diagonal(&self) -> Result<Array1<f64>> {
        Ok(self.diagonal_cache.clone())
    }

    fn apply(&self, x: &Array1<f64>) -> Result<Array1<f64>> {
        ensure!(
            x.len() == self.dimension(),
            "CASCI Davidson vector dimension mismatch"
        );
        Ok(self.apply_ci_vector(x))
    }

    fn apply_block(&self, x: &Array2<f64>) -> Result<Array2<f64>> {
        ensure!(
            x.nrows() == self.dimension(),
            "CASCI Davidson block dimension mismatch"
        );
        let mut out = Array2::<f64>::zeros((self.dimension(), x.ncols()));
        for col in 0..x.ncols() {
            let y = self.apply_ci_vector(&x.column(col).to_owned());
            out.column_mut(col).assign(&y);
        }
        Ok(out)
    }
}

fn symmetrize_dense(matrix: &mut Array2<f64>) {
    let n = matrix.nrows();
    for i in 0..n {
        for j in (i + 1)..n {
            let v = 0.5 * (matrix[(i, j)] + matrix[(j, i)]);
            matrix[(i, j)] = v;
            matrix[(j, i)] = v;
        }
    }
}
