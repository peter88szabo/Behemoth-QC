use anyhow::{anyhow, Result};

use crate::numeric::linalg::{dot, gauss_jordan_solve};

#[path = "gaussian_diis.rs"]
mod gaussian;

pub struct Diis {
    max_vecs: usize,
    vecs: Vec<Vec<f64>>,
    errs: Vec<Vec<f64>>,
    // Dot products between retained errors never change. Extend and evict
    // this tiny Gram matrix with the history instead of rescanning old
    // O(n_AO^2) errors at every extrapolation.
    gram: Vec<Vec<f64>>,
    gaussian_prior: Option<Vec<f64>>,
}

//Pulay's Direct Iterative Inversion of the Subspace (DIIS) to
//accelerate the SCF convergence
impl Diis {
    pub fn new(max_vecs: usize) -> Self {
        Self {
            max_vecs: max_vecs.max(2),
            vecs: Vec::new(),
            errs: Vec::new(),
            gram: Vec::new(),
            gaussian_prior: None,
        }
    }

    pub fn push(&mut self, vec: Vec<f64>, err: Vec<f64>) {
        if !self.vecs.is_empty() && vec.len() != self.vecs[0].len() {
            return;
        }
        if !self.errs.is_empty() && err.len() != self.errs[0].len() {
            return;
        }
        let mut gram_row = Vec::with_capacity(self.errs.len() + 1);
        for (old, old_row) in self.errs.iter().zip(&mut self.gram) {
            let product = dot(old, &err);
            old_row.push(product);
            gram_row.push(product);
        }
        gram_row.push(dot(&err, &err));
        self.gram.push(gram_row);
        self.vecs.push(vec);
        self.errs.push(err);
        if let Some(prior) = self.gaussian_prior.as_mut() { prior.push(0.0); }
        if self.vecs.len() > self.max_vecs {
            self.vecs.remove(0);
            self.errs.remove(0);
            self.gram.remove(0);
            for row in &mut self.gram { row.remove(0); }
            if let Some(prior) = self.gaussian_prior.as_mut() { prior.remove(0); }
        }
    }

    /// Removes every stored vector and error so a guarded SCF driver can
    /// recover from a deteriorating or nearly singular extrapolation space.
    pub fn clear(&mut self) {
        self.vecs.clear();
        self.errs.clear();
        self.gram.clear();
        self.gaussian_prior = None;
    }

    /// Number of Fock/error pairs currently retained.
    pub fn len(&self) -> usize {
        self.vecs.len()
    }

    pub fn extrapolate(&self) -> Option<Vec<f64>> {
        self.extrapolate_with_damping(0.0)
    }

    pub fn extrapolate_with_damping(&self, damping: f64) -> Option<Vec<f64>> {
        self.extrapolate_regularized(damping, 0.0)
    }

    /// Empirical E1: PSD age-weighted discrepancy scaled by the newest
    /// actual commutator norm. Zero preserves ordinary DIIS exactly.
    pub fn extrapolate_regularized(&self, damping: f64, relative_ridge: f64) -> Option<Vec<f64>> {
        self.extrapolate_conditioned(damping, relative_ridge, false)
    }

    /// Uniformly scaling the residual Gram block preserves its constrained
    /// minimizer, while making the solver's pivot cutoff relative to its size.
    /// Kept opt-in for a controlled comparison with the historical solve.
    pub fn extrapolate_conditioned(&self, damping: f64, relative_ridge: f64, normalize: bool) -> Option<Vec<f64>> {
        let m = self.vecs.len();
        if m < 2 || !relative_ridge.is_finite() || relative_ridge < 0.0 {
            return None;
        }
        let coeffs = solve_diis_gram_conditioned(&self.gram, relative_ridge, normalize).ok()?;
        let mut out = vec![0.0f64; self.vecs[0].len()];
        for (c, v) in coeffs.iter().zip(self.vecs.iter()) {
            for i in 0..out.len() {
                out[i] += c * v[i];
            }
        }
        let damp = damping.clamp(0.0, 1.0);
        if damp > 0.0 {
            let last = self.vecs.last().unwrap();
            for i in 0..out.len() {
                out[i] = (1.0 - damp) * out[i] + damp * last[i];
            }
        }
        Some(out)
    }
}

fn solve_diis_coeffs(errs: &[Vec<f64>]) -> Result<Vec<f64>> {
    solve_diis_coeffs_regularized(errs, 0.0)
}

fn solve_diis_coeffs_regularized(errs: &[Vec<f64>], relative_ridge: f64) -> Result<Vec<f64>> {
    solve_diis_coeffs_conditioned(errs, relative_ridge, false)
}

fn solve_diis_coeffs_conditioned(errs: &[Vec<f64>], relative_ridge: f64, normalize: bool) -> Result<Vec<f64>> {
    let gram: Vec<Vec<f64>> = errs.iter().map(|a|
        errs.iter().map(|b| dot(a, b)).collect()).collect();
    solve_diis_gram_conditioned(&gram, relative_ridge, normalize)
}

fn solve_diis_gram_conditioned(gram: &[Vec<f64>], relative_ridge: f64, normalize: bool) -> Result<Vec<f64>> {
    let m = gram.len();
    let mut b = vec![vec![0.0f64; m + 1]; m + 1];
    for i in 0..m {
        for j in 0..m {
            b[i][j] = gram[i][j];
        }
        if relative_ridge > 0.0 {
            let age = (m - 1 - i) as f64 / (m - 1).max(1) as f64;
            b[i][i] += relative_ridge * gram[m-1][m-1] * (1.0 + age*age);
        }
        b[i][m] = -1.0;
        b[m][i] = -1.0;
    }
    if normalize {
        let scale = (0..m).map(|i| b[i][i]).fold(0.0, f64::max);
        if !scale.is_finite() || scale <= 0.0 {
            return Err(anyhow!("DIIS has no finite nonzero residual scale"));
        }
        for row in b.iter_mut().take(m) {
            for value in row.iter_mut().take(m) {
                *value /= scale;
            }
        }
    }
    let mut rhs = vec![0.0f64; m + 1];
    rhs[m] = -1.0;

    let sol = gauss_jordan_solve(&mut b, &mut rhs)?;
    Ok(sol[..m].to_vec())
}

#[cfg(test)]
mod kalman_conditioning_tests {
    use super::*;

    #[test]
    fn rijk_diis_cached_gram_matches_recomputed_history_after_eviction_and_clear() {
        let mut diis = Diis::new(4);
        for step in 0..14 {
            if step == 6 { diis.clear(); assert!(diis.gram.is_empty()); }
            diis.push(vec![step as f64; 3], (0..11).map(|p|
                1e-4 * ((step + 2) as f64 * (p*p + 3*p + 1) as f64).sin()).collect());
            assert_eq!(diis.gram.len(), diis.len());
            for i in 0..diis.len() { for j in 0..diis.len() {
                assert_eq!(diis.gram[i][j], dot(&diis.errs[i], &diis.errs[j]));
            }}
            if diis.len() >= 2 {
                for ridge in [0.0, 0.001, 0.1] { for normalize in [false, true] {
                    let expected = solve_diis_coeffs_conditioned(&diis.errs, ridge, normalize).unwrap();
                    let actual = solve_diis_gram_conditioned(&diis.gram, ridge, normalize).unwrap();
                    assert_eq!(actual, expected);
                }}
            }
            let old = diis.gram.clone();
            diis.push(vec![1.0; 2], vec![1.0; 11]);
            diis.push(vec![1.0; 3], vec![1.0; 10]);
            assert_eq!(diis.gram, old, "invalid input must not change cached history");
        }
        diis.clear();
        diis.push(vec![1.0; 3], vec![0.0; 11]);
        diis.push(vec![2.0; 3], vec![0.0; 11]);
        assert!(diis.extrapolate().is_none());
        diis.clear();
        assert_eq!(diis.len(), 0);
        assert!(diis.gram.is_empty());
    }

    #[test]
    fn kalman_diis_gram_scaling_preserves_affine_solution_and_small_residuals() {
        let errors = vec![vec![1.0, 0.2, -0.3], vec![0.1, -0.8, 0.4], vec![-0.2, 0.3, 0.9]];
        for ridge in [0.0, 0.001, 0.1] {
            let reference = solve_diis_coeffs_conditioned(&errors, ridge, false).unwrap();
            for magnitude in [1.0, 1e-6, 1e-12, 1e-50] {
                let scaled = errors.iter().map(|v| v.iter().map(|x| x*magnitude).collect()).collect::<Vec<Vec<f64>>>();
                let actual = solve_diis_coeffs_conditioned(&scaled, ridge, true).unwrap();
                assert!((actual.iter().sum::<f64>()-1.0).abs() < 1e-12);
                for (a,b) in actual.iter().zip(&reference) {
                    assert!((a-b).abs() < 1e-12);
                }
                if magnitude < 1e-10 {
                    assert!(solve_diis_coeffs_conditioned(&scaled, ridge, false).is_err());
                }
            }
        }
    }

    #[test]
    fn kalman_diis_conditioning_retains_singular_fallback() {
        assert!(solve_diis_coeffs_conditioned(&[vec![0.0], vec![0.0]], 0.0, true).is_err());
        assert!(solve_diis_coeffs_conditioned(&[vec![1.0], vec![1.0]], 0.0, true).is_err());
        let fixed = solve_diis_coeffs_conditioned(&[vec![1.0], vec![1.0]], 0.01, true).unwrap();
        assert!((fixed.iter().sum::<f64>()-1.0).abs() < 1e-12);
    }
}
