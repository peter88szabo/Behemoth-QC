use anyhow::{anyhow, Result};

use crate::numeric::linalg::invert_matrix;
use crate::numeric::linalg::{dot, mat_vec, scale_vec, vec_add, vec_norm, vec_sub};

/// WARNING: This is an Experimental mixer!
/// This implementation tries to mirror Grimme's xTB's modified Broyden
/// (that is likely the implementation of Johnson's 1988) on input charges.
/// Prefer DIIS charge-residual unless you are explicitly testing Broyden behavior.
pub struct Broyden {
    n: usize,
    maxiter: usize,
    alpha: f64,
    iter: usize,
    omega0: f64,
    minw: f64,
    maxw: f64,
    wfac: f64,
    q_last: Vec<f64>,
    dq_last: Vec<f64>,
    df: Vec<Vec<f64>>,
    u: Vec<Vec<f64>>,
    a: Vec<Vec<f64>>,
    omega: Vec<f64>,
}

impl Broyden {
    pub fn new(size: usize, alpha: f64) -> Result<Self> {
        if size == 0 {
            return Err(anyhow!("Broyden: size must be > 0"));
        }
        let maxiter = 120usize;
        Ok(Self {
            n: size,
            maxiter,
            alpha,
            iter: 0,
            omega0: 0.01,
            minw: 1.0,
            maxw: 100000.0,
            wfac: 0.01,
            q_last: vec![0.0; size],
            dq_last: vec![0.0; size],
            df: vec![vec![0.0; size]; maxiter],
            u: vec![vec![0.0; size]; maxiter],
            a: vec![vec![0.0; maxiter]; maxiter],
            omega: vec![0.0; maxiter],
        })
    }

    pub fn mix(&mut self, q_in: &[f64], dq: &[f64]) -> Vec<f64> {
        self.iter += 1;
        if self.iter > self.maxiter {
            self.reset();
            self.iter = 1;
        }
        let it1 = self.iter - 1;
        if it1 == 0 {
            self.dq_last.copy_from_slice(dq);
            self.q_last.copy_from_slice(q_in);
            return vec_add(q_in, &scale_vec(dq, self.alpha));
        }

        let idx = it1 - 1;
        let mut omega = vec_norm(dq);
        if omega > (self.wfac / self.maxw) {
            omega = self.wfac / omega;
        } else {
            omega = self.maxw;
        }
        if omega < self.minw {
            omega = self.minw;
        }
        self.omega[idx] = omega;

        let mut df = vec_sub(dq, &self.dq_last);
        let df_norm = vec_norm(&df);
        let inv = if df_norm > 0.0 { 1.0 / df_norm } else { 0.0 };
        if inv == 0.0 {
            self.dq_last.copy_from_slice(dq);
            self.q_last.copy_from_slice(q_in);
            return vec_add(q_in, &scale_vec(dq, self.alpha));
        }
        for v in &mut df {
            *v *= inv;
        }
        self.df[idx].copy_from_slice(&df);

        let mut c = vec![0.0f64; it1];
        for i in 0..it1 {
            let a_ik = dot(&self.df[i], &self.df[idx]);
            self.a[i][idx] = a_ik;
            self.a[idx][i] = a_ik;
            c[i] = self.omega[i] * dot(&self.df[i], dq);
        }

        let mut beta = vec![vec![0.0f64; it1]; it1];
        for i in 0..it1 {
            for j in 0..it1 {
                beta[i][j] = self.omega[i] * self.omega[j] * self.a[i][j];
            }
            beta[i][i] += self.omega0 * self.omega0;
        }
        if invert_matrix(&mut beta).is_err() {
            self.dq_last.copy_from_slice(dq);
            self.q_last.copy_from_slice(q_in);
            return vec_add(q_in, &scale_vec(dq, self.alpha));
        }

        let gamma = mat_vec(&beta, &c).expect("Broyden: mat_vec dimension mismatch");

        let mut u = vec_sub(q_in, &self.q_last);
        for v in &mut u {
            *v *= inv;
        }
        for i in 0..self.n {
            u[i] += self.alpha * df[i];
        }
        self.u[idx].copy_from_slice(&u);

        self.dq_last.copy_from_slice(dq);
        self.q_last.copy_from_slice(q_in);

        let mut q = vec_add(q_in, &scale_vec(dq, self.alpha));
        for i in 0..it1 {
            let scale = self.omega[i] * gamma[i];
            for j in 0..self.n {
                q[j] -= scale * self.u[i][j];
            }
        }
        q
    }

    pub fn reset(&mut self) {
        self.iter = 0;
        self.q_last.fill(0.0);
        self.dq_last.fill(0.0);
        for row in &mut self.df {
            row.fill(0.0);
        }
        for row in &mut self.u {
            row.fill(0.0);
        }
        for row in &mut self.a {
            row.fill(0.0);
        }
        self.omega.fill(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn broyden_sign_convention_relaxes_toward_fixed_point() -> Result<()> {
        // Regression test for the sign convention used at call sites:
        // dq must be the fixed-point update delta (q_out - q_in).
        //
        // For a trivial fixed point map q_out = 0, mixing should drive q -> 0.
        let mut b = Broyden::new(1, 0.5)?;
        let mut q_in = vec![1.0f64];
        for _ in 0..12 {
            let q_out = 0.0f64;
            let dq = vec![q_out - q_in[0]];
            q_in = b.mix(&q_in, &dq);
        }
        assert!(
            q_in[0].abs() < 1e-3,
            "expected contraction toward 0, got {}",
            q_in[0]
        );
        Ok(())
    }
}

// (no local linear algebra helpers; use crate::numeric::linalg instead)
