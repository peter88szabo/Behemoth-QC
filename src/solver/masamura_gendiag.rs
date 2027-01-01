// Masamura-based generalized diagonalization
use anyhow::{anyhow, Result};
use ndarray::Array2;

use crate::numeric::linalg::symmetrize_in_place_vec2;
use crate::numeric::linalg::{Backend, LinAlg};

fn to_array2(a: &[Vec<f64>]) -> Result<Array2<f64>> {
    let n = a.len();
    if n == 0 {
        return Ok(Array2::<f64>::zeros((0, 0)));
    }
    if a.iter().any(|r| r.len() != n) {
        return Err(anyhow!("matrix must be square"));
    }
    let mut out = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..n {
            out[(i, j)] = a[i][j];
        }
    }
    Ok(out)
}

fn to_vec2(a: &Array2<f64>) -> Vec<Vec<f64>> {
    let (n, m) = a.dim();
    let mut out = vec![vec![0.0f64; m]; n];
    for i in 0..n {
        for j in 0..m {
            out[i][j] = a[(i, j)];
        }
    }
    out
}

// Core DET transform (Masamura). Produces H' in-place (symmetric) and P such that P^T S P = I.
fn det_masamura(
    n: usize,
    s: &mut [Vec<f64>],
    h: &mut [Vec<f64>],
    p: &mut [Vec<f64>],
) -> Result<(), &'static str> {
    const DEPS: f64 = 0.5e-8;

    // P := I
    for i in 0..n {
        for j in 0..n {
            p[i][j] = if i == j { 1.0 } else { 0.0 };
        }
    }

    // Elimination sweep
    for k in 0..(n - 1) {
        let skk = s[k][k];
        if skk.abs() <= DEPS {
            return Err("Masamura DET: pivot S[k][k] ~ 0 (ill-conditioned overlap)");
        }
        for j in ((k + 1)..n).rev() {
            let d = s[k][j] / skk;
            if d.abs() <= DEPS {
                continue;
            }
            for i in (k + 1)..=j {
                s[i][j] -= d * s[k][i];
                h[i][j] -= d * h[k][i];
            }
            for i in 0..=k {
                h[i][j] -= d * h[i][k];
            }
            for i in j..n {
                h[j][i] -= d * h[k][i];
            }
            for i in 0..=k {
                p[i][j] -= d * p[i][k];
            }
        }
    }

    // Final scaling (D = diag(sqrt(S[ii]))): H' = D^{-1} H D^{-1}, P(:,i) /= D_i
    for i in 0..n {
        let sii = s[i][i];
        if sii < -DEPS {
            return Err("Masamura DET: S[ii] < 0 (not SPD)");
        }
        let e = sii.sqrt();
        if e <= DEPS {
            return Err("Masamura DET: S[ii] ~ 0 (ill-conditioned)");
        }

        for j in 0..n {
            h[i][j] /= e;
        } // row i
        for j in 0..n {
            // full column i
            h[j][i] /= e;
            p[j][i] /= e;
        }
    }

    // Symmetrize H' for numerical hygiene
    symmetrize_in_place_vec2(h).map_err(|_| "Masamura DET: symmetrize failed")?;
    Ok(())
}

/// Generalized diagonalization via Masamura DET transform:
/// Returns Ok( (eigenvalues, eigenvectors C) ), where C solves H C = S C diag(e).
pub fn masamura_gendiag(
    n: usize,
    eps: f64,
    iord: usize,
    h: &[Vec<f64>],
    s: &[Vec<f64>],
) -> Result<(Vec<f64>, Vec<Vec<f64>>), &'static str> {
    // Copy inputs (we’ll transform in-place)
    let mut s_work = s.to_vec();
    let mut hprime = h.to_vec();
    for i in 0..n {
        for j in 0..i {
            s_work[i][j] = s_work[j][i];
            hprime[i][j] = hprime[j][i];
        }
    }
    let mut p = vec![vec![0.0; n]; n];

    // DET transform
    det_masamura(n, &mut s_work, &mut hprime, &mut p)?;

    // Diagonalize H' using the shared LinAlg backend.
    let linalg = LinAlg::new(Backend::Auto)
        .map_err(|_| "Masamura DET: failed to init linear algebra backend")?;

    // Sanity check: P^T S P should be close to I; otherwise fall back to Löwdin.
    let s_a = to_array2(s).map_err(|_| "Masamura DET: S not square")?;
    let p_a = to_array2(&p).map_err(|_| "Masamura DET: P not square")?;
    let pt = linalg.transpose(&p_a);
    let sprime = linalg.matmul(&pt, &linalg.matmul(&s_a, &p_a));
    let mut max_dev = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let target = if i == j { 1.0 } else { 0.0 };
            max_dev = max_dev.max((sprime[(i, j)] - target).abs());
        }
    }
    let tol = if eps > 0.0 { eps } else { 1e-10 };
    if max_dev > tol {
        return Err("Masamura DET: overlap orthonormalization check failed");
    }
    let mut hprime_a = to_array2(&hprime).map_err(|_| "Masamura DET: H' not square")?;

    if eps > 0.0 {
        symmetrize_in_place_vec2(&mut hprime).map_err(|_| "Masamura DET: symmetrize failed")?;
        hprime_a = to_array2(&hprime).map_err(|_| "Masamura DET: H' not square")?;
    }

    let (evals, mut u) = linalg
        .eigh(&hprime_a)
        .map_err(|_| "Masamura DET: eigensolve failed")?;

    let mut evals_vec = evals.to_vec();
    let mut u_mat = u;
    if iord == 2 {
        evals_vec.reverse();
        u_mat = u_mat.slice_move(ndarray::s![.., ..;-1]);
    }

    // Map back to original basis: C = P * U
    let c = linalg.matmul(&p_a, &u_mat);

    // Validate orthonormality: C^T S C ≈ I, otherwise fall back to Löwdin.
    let ct = linalg.transpose(&c);
    let cts = linalg.matmul(&ct, &s_a);
    let ctsc = linalg.matmul(&cts, &c);
    let mut max_dev_c = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let target = if i == j { 1.0 } else { 0.0 };
            max_dev_c = max_dev_c.max((ctsc[(i, j)] - target).abs());
        }
    }
    if max_dev_c > 1e-8_f64.max(eps * 10.0) {
        return Err("Masamura DET: C^T S C deviates from identity");
    }

    Ok((evals_vec, to_vec2(&c)))
}
