//! E2: Gaussian coefficient conditioning on the affine normalization plane.
//! A zero residual is an optimization target, not an independent measurement.
use super::*;

impl Diis {
    /// Fresh isotropic precision, centered on the newest vector or safely
    /// transported previous coefficients. No covariance from an old ordering
    /// is reused and no full Fock-action model is constructed.
    pub fn extrapolate_gaussian(
        &mut self,
        damping: f64,
        precision: f64,
        carry: bool,
    ) -> Option<Vec<f64>> {
        let m = self.vecs.len();
        if m < 2 || !precision.is_finite() || precision < 0.0 {
            return None;
        }
        let mut center = vec![0.0; m];
        center[m - 1] = 1.0;
        if carry {
            if let Some(prior) = self.gaussian_prior.as_ref().filter(|p| p.len() == m) {
                let total = prior.iter().sum::<f64>();
                if total.is_finite() && total.abs() > 1e-8 {
                    let projected = prior.iter().map(|x| x / total).collect::<Vec<_>>();
                    if projected.iter().map(|x| x.abs()).sum::<f64>() <= 20.0 {
                        center = projected;
                    }
                }
            }
        }
        let coefficients = gaussian_coefficients(&self.errs, &center, precision).ok()?;
        if coefficients.iter().any(|x| !x.is_finite())
            || coefficients.iter().map(|x| x.abs()).sum::<f64>() > 100.0
        {
            return None;
        }
        let mut output = vec![0.0; self.vecs[0].len()];
        for (c, v) in coefficients.iter().zip(&self.vecs) {
            for (out, x) in output.iter_mut().zip(v) {
                *out += c * x;
            }
        }
        let damping = damping.clamp(0.0, 1.0);
        if damping > 0.0 {
            for (out, last) in output.iter_mut().zip(self.vecs.last()?) {
                *out = (1.0 - damping) * *out + damping * last;
            }
        }
        self.gaussian_prior = Some(coefficients);
        Some(output)
    }
}

fn gaussian_coefficients(errors: &[Vec<f64>], center: &[f64], precision: f64) -> Result<Vec<f64>> {
    let m = errors.len();
    if m < 2 || center.len() != m {
        return Err(anyhow!("invalid E2 coefficient dimensions"));
    }
    let lambda = precision * dot(&errors[m - 1], &errors[m - 1]);
    let mut matrix = vec![vec![0.0; m + 1]; m + 1];
    let mut rhs = vec![0.0; m + 1];
    rhs[m] = 1.0;
    for i in 0..m {
        for j in 0..m {
            matrix[i][j] = dot(&errors[i], &errors[j]);
        }
        matrix[i][i] += lambda;
        rhs[i] = lambda * center[i];
        matrix[i][m] = 1.0;
        matrix[m][i] = 1.0;
    }
    let scale = (0..m).map(|i| matrix[i][i]).fold(0.0, f64::max);
    if !scale.is_finite() || scale <= 0.0 {
        return Err(anyhow!("invalid E2 residual scale"));
    }
    for i in 0..m {
        rhs[i] /= scale;
        for j in 0..m {
            matrix[i][j] /= scale;
        }
    }
    let answer = gauss_jordan_solve(&mut matrix, &mut rhs)?;
    if (answer[..m].iter().sum::<f64>() - 1.0).abs() > 1e-8 {
        return Err(anyhow!("E2 coefficients violate affine normalization"));
    }
    Ok(answer[..m].to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn kalman_e2_has_pulay_and_strong_prior_limits() {
        let errors = vec![vec![1.0, 0.2], vec![0.3, -0.4]];
        let reference = solve_diis_coeffs_conditioned(&errors, 0.0, true).unwrap();
        let ordinary = gaussian_coefficients(&errors, &[0.0, 1.0], 0.0).unwrap();
        assert!(ordinary
            .iter()
            .zip(reference)
            .all(|(a, b)| (a - b).abs() < 1e-12));
        let locked = gaussian_coefficients(&errors, &[0.0, 1.0], 1e14).unwrap();
        assert!(locked[0].abs() < 1e-10 && (locked[1] - 1.0).abs() < 1e-10);
        for magnitude in [1.0, 1e-12, 1e-50] {
            let scaled = errors
                .iter()
                .map(|v| v.iter().map(|x| x * magnitude).collect())
                .collect::<Vec<_>>();
            let a = gaussian_coefficients(&scaled, &[0.2, 0.8], 0.1).unwrap();
            let b = gaussian_coefficients(&errors, &[0.2, 0.8], 0.1).unwrap();
            assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-12));
        }
    }
    #[test]
    fn kalman_e2_transports_prior_with_actual_history_and_resets() {
        let mut diis = Diis::new(2);
        diis.push(vec![1.0], vec![1.0, 0.2]);
        diis.push(vec![2.0], vec![0.3, -0.4]);
        assert!((diis.extrapolate_gaussian(0.0, 1e14, true).unwrap()[0] - 2.0).abs() < 1e-10);
        diis.push(vec![3.0], vec![-0.2, 0.7]);
        assert!((diis.extrapolate_gaussian(0.0, 1e14, true).unwrap()[0] - 2.0).abs() < 1e-10);
        assert!((diis.extrapolate_gaussian(0.0, 1e14, false).unwrap()[0] - 3.0).abs() < 1e-10);
        diis.clear();
        assert!(diis.gaussian_prior.is_none());
    }
}
