//! CASCI Hamiltonian for references with distinct alpha and beta orbitals.

use super::determinant::{
    apply_operator_string, generate_determinants, spin_orbital_index, Determinant,
};
use super::spin::{leading_determinants, spin_squared_expectation_with_alpha_beta_overlap};
use super::types::{CasciOptions, CasciResult, CasciState, SolverMode, SpinLabel};
use crate::numeric::davidson::{davidson_lowest, DavidsonOperator};
use crate::numeric::linalg::LinAlg;
use anyhow::{ensure, Result};
use ndarray::{s, Array1, Array2, Array4};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct SpinResolvedActiveSpaceIntegrals {
    pub n_orbitals: usize,
    pub n_alpha: usize,
    pub n_beta: usize,
    pub core_energy: f64,
    pub one_alpha: Array2<f64>,
    pub one_beta: Array2<f64>,
    pub two_alpha_alpha: Array4<f64>,
    pub two_alpha_beta: Array4<f64>,
    pub two_beta_beta: Array4<f64>,
    /// Spatial overlap <phi_p^alpha|phi_q^beta> used for spin diagnostics.
    pub alpha_beta_overlap: Array2<f64>,
}

impl SpinResolvedActiveSpaceIntegrals {
    pub fn validate(&self) -> Result<()> {
        let n = self.n_orbitals;
        ensure!(
            n > 0 && n <= 64,
            "spin-resolved CASCI requires 1..=64 active orbitals"
        );
        ensure!(
            self.n_alpha <= n && self.n_beta <= n,
            "spin-resolved CASCI electron count exceeds the active orbitals"
        );
        ensure!(
            self.one_alpha.dim() == (n, n) && self.one_beta.dim() == (n, n),
            "spin-resolved CASCI one-electron integral shape mismatch"
        );
        let shape = (n, n, n, n);
        ensure!(
            self.two_alpha_alpha.dim() == shape
                && self.two_alpha_beta.dim() == shape
                && self.two_beta_beta.dim() == shape,
            "spin-resolved CASCI two-electron integral shape mismatch"
        );
        ensure!(
            self.alpha_beta_overlap.dim() == (n, n),
            "spin-resolved CASCI alpha-beta overlap shape mismatch"
        );
        ensure!(
            self.core_energy.is_finite(),
            "spin-resolved CASCI core energy is not finite"
        );
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct SpinResolvedCasciHamiltonian {
    pub integrals: SpinResolvedActiveSpaceIntegrals,
    pub determinants: Vec<Determinant>,
    index: HashMap<Determinant, usize>,
    diagonal_cache: Array1<f64>,
}

impl SpinResolvedCasciHamiltonian {
    pub fn new(integrals: SpinResolvedActiveSpaceIntegrals) -> Result<Self> {
        integrals.validate()?;
        let determinants =
            generate_determinants(integrals.n_orbitals, integrals.n_alpha, integrals.n_beta)?;
        let index = determinants
            .iter()
            .copied()
            .enumerate()
            .map(|(i, d)| (d, i))
            .collect();
        let mut result = Self {
            integrals,
            determinants,
            index,
            diagonal_cache: Array1::zeros(0),
        };
        result.diagonal_cache = result.compute_diagonal();
        Ok(result)
    }

    pub fn dimension(&self) -> usize {
        self.determinants.len()
    }

    pub fn apply_ci_vector(&self, coefficients: &Array1<f64>) -> Array1<f64> {
        assert_eq!(coefficients.len(), self.dimension());
        let mut out = Array1::zeros(self.dimension());
        for (ket_index, &det) in self.determinants.iter().enumerate() {
            let c = coefficients[ket_index];
            if c == 0.0 {
                continue;
            }
            out[ket_index] += self.integrals.core_energy * c;
            self.accumulate_one(det, c, &mut out);
            self.accumulate_two(det, c, &mut out);
        }
        out
    }

    pub fn dense_matrix(&self) -> Array2<f64> {
        let mut matrix = Array2::zeros((self.dimension(), self.dimension()));
        for col in 0..self.dimension() {
            let mut unit = Array1::zeros(self.dimension());
            unit[col] = 1.0;
            matrix.column_mut(col).assign(&self.apply_ci_vector(&unit));
        }
        for i in 0..self.dimension() {
            for j in (i + 1)..self.dimension() {
                let value = 0.5 * (matrix[(i, j)] + matrix[(j, i)]);
                matrix[(i, j)] = value;
                matrix[(j, i)] = value;
            }
        }
        matrix
    }

    pub fn diagonal_for_determinant(&self, determinant: Determinant) -> Result<f64> {
        let i = self.index.get(&determinant).copied().ok_or_else(|| {
            anyhow::anyhow!("reference determinant is outside the spin-resolved CASCI basis")
        })?;
        Ok(self.diagonal_cache[i])
    }

    fn accumulate_one(&self, ket: Determinant, c: f64, out: &mut Array1<f64>) {
        let n = self.integrals.n_orbitals;
        for p in 0..n {
            for q in 0..n {
                for &alpha in &[true, false] {
                    let h = if alpha {
                        self.integrals.one_alpha[(p, q)]
                    } else {
                        self.integrals.one_beta[(p, q)]
                    };
                    if h == 0.0 {
                        continue;
                    }
                    if let Some(applied) = apply_operator_string(
                        ket,
                        n,
                        &[spin_orbital_index(n, p, alpha)],
                        &[spin_orbital_index(n, q, alpha)],
                    ) {
                        if let Some(&row) = self.index.get(&applied.determinant) {
                            out[row] += h * f64::from(applied.phase) * c;
                        }
                    }
                }
            }
        }
    }

    fn eri(&self, p: usize, q: usize, r: usize, s: usize, a: bool, b: bool) -> f64 {
        match (a, b) {
            (true, true) => self.integrals.two_alpha_alpha[(p, q, r, s)],
            (true, false) => self.integrals.two_alpha_beta[(p, q, r, s)],
            (false, true) => self.integrals.two_alpha_beta[(r, s, p, q)],
            (false, false) => self.integrals.two_beta_beta[(p, q, r, s)],
        }
    }

    fn accumulate_two(&self, ket: Determinant, c: f64, out: &mut Array1<f64>) {
        let n = self.integrals.n_orbitals;
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        for &a in &[true, false] {
                            for &b in &[true, false] {
                                let v = 0.5 * self.eri(p, q, r, s, a, b);
                                if v == 0.0 {
                                    continue;
                                }
                                if let Some(applied) = apply_operator_string(
                                    ket,
                                    n,
                                    &[spin_orbital_index(n, p, a), spin_orbital_index(n, r, b)],
                                    &[spin_orbital_index(n, s, b), spin_orbital_index(n, q, a)],
                                ) {
                                    if let Some(&row) = self.index.get(&applied.determinant) {
                                        out[row] += v * f64::from(applied.phase) * c;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn compute_diagonal(&self) -> Array1<f64> {
        let mut diagonal = Array1::zeros(self.dimension());
        for i in 0..self.dimension() {
            let mut unit = Array1::zeros(self.dimension());
            unit[i] = 1.0;
            diagonal[i] = self.apply_ci_vector(&unit)[i];
        }
        diagonal
    }
}

impl DavidsonOperator for SpinResolvedCasciHamiltonian {
    fn dimension(&self) -> usize {
        self.dimension()
    }
    fn diagonal(&self) -> Result<Array1<f64>> {
        Ok(self.diagonal_cache.clone())
    }
    fn apply(&self, x: &Array1<f64>) -> Result<Array1<f64>> {
        ensure!(
            x.len() == self.dimension(),
            "spin-resolved CASCI Davidson vector dimension mismatch"
        );
        Ok(self.apply_ci_vector(x))
    }
}

pub fn solve_spin_resolved_casci(
    integrals: SpinResolvedActiveSpaceIntegrals,
    mut options: CasciOptions,
) -> Result<CasciResult> {
    integrals.validate()?;
    ensure!(options.n_roots > 0, "CASCI root count must be positive");
    ensure!(options.spin_penalty.is_none(), "spin penalty is not yet available with distinct alpha/beta orbitals; spin diagnostics remain available");
    options.davidson.backend = options.backend;
    let h = SpinResolvedCasciHamiltonian::new(integrals)?;
    ensure!(
        options.n_roots <= h.dimension(),
        "requested more CASCI roots than determinants"
    );
    let (evals, evecs, residuals, iterations, converged, dense) = match options.solver {
        SolverMode::Davidson => {
            let d = davidson_lowest(&h, options.n_roots, options.davidson.clone())?;
            let dense = options.build_dense_hamiltonian.then(|| h.dense_matrix());
            (
                d.eigenvalues,
                d.eigenvectors,
                d.residual_norms,
                d.iterations,
                d.converged,
                dense,
            )
        }
        SolverMode::Dense => {
            let matrix = h.dense_matrix();
            let (v, c) = LinAlg::new(options.backend)?.eigh(&matrix)?;
            let mut r = Array1::zeros(options.n_roots);
            for root in 0..options.n_roots {
                let x = c.slice(s![.., root]).to_owned();
                let dx = &matrix.dot(&x) - &(x * v[root]);
                r[root] = dx.dot(&dx).sqrt();
            }
            let retained = options.build_dense_hamiltonian.then_some(matrix);
            (v, c, r, 1, true, retained)
        }
    };
    let mut states = Vec::with_capacity(options.n_roots);
    for root in 0..options.n_roots {
        let ci = evecs.column(root).to_owned();
        let s2 = spin_squared_expectation_with_alpha_beta_overlap(
            &h.determinants,
            h.integrals.n_orbitals,
            h.integrals.n_alpha,
            h.integrals.n_beta,
            &h.integrals.alpha_beta_overlap,
            &ci,
        )?;
        states.push(CasciState {
            root,
            energy: evals[root],
            excitation_energy: evals[root] - evals[0],
            ci_vector: ci.clone(),
            residual_norm: residuals[root],
            spin_squared: s2,
            spin_label: SpinLabel::from_spin_squared(s2),
            leading_determinants: leading_determinants(
                &h.determinants,
                &ci,
                options.leading_determinants,
            )?,
        });
    }
    Ok(CasciResult {
        states,
        determinants: h.determinants,
        n_orbitals: h.integrals.n_orbitals,
        n_alpha: h.integrals.n_alpha,
        n_beta: h.integrals.n_beta,
        iterations,
        converged,
        dense_hamiltonian: dense,
    })
}

#[cfg(test)]
mod tests {
    use ndarray::{array, Array2, Array4};

    use super::*;
    use crate::correlation::xtb_correlation_methods::casci::{
        ActiveSpaceIntegrals, CasciHamiltonian,
    };

    #[test]
    fn common_orbital_limit_matches_original_casci_hamiltonian() {
        let one = array![[-1.1, 0.07], [0.07, -0.4]];
        let mut two = Array4::zeros((2, 2, 2, 2));
        for p in 0..2 {
            for q in 0..2 {
                for r in 0..2 {
                    for s in 0..2 {
                        two[(p, q, r, s)] = 0.2 / (1.0 + (p + q + r + s) as f64);
                    }
                }
            }
        }
        let common = CasciHamiltonian::new(
            ActiveSpaceIntegrals::new(2, 1, 1, 0.6, one.clone(), two.clone()).unwrap(),
        )
        .unwrap()
        .dense_matrix();
        let spin_resolved = SpinResolvedCasciHamiltonian::new(SpinResolvedActiveSpaceIntegrals {
            n_orbitals: 2,
            n_alpha: 1,
            n_beta: 1,
            core_energy: 0.6,
            one_alpha: one.clone(),
            one_beta: one,
            two_alpha_alpha: two.clone(),
            two_alpha_beta: two.clone(),
            two_beta_beta: two,
            alpha_beta_overlap: Array2::eye(2),
        })
        .unwrap()
        .dense_matrix();
        assert_eq!(common.dim(), spin_resolved.dim());
        for (&left, &right) in common.iter().zip(spin_resolved.iter()) {
            assert!((left - right).abs() < 1.0e-12);
        }
    }
}
