/// Diagonalize a real symmetric matrix by orthogonal Jacobi rotations.
///
/// Returns eigenvectors as columns and their paired eigenvalues. `iord = 1`
/// orders energies ascending, `-1` descending, and other values leave them
/// unsorted. Ordering also applies when the input is already diagonal: SCF
/// occupation selects the lowest columns, so skipping that permutation can
/// populate an excited orbital instead of the ground-state orbital.
/// `tol` is the absolute off-diagonal tolerance in the matrix's own units.
pub fn jacobi(
    a: &Vec<Vec<f64>>,
    itmax: usize,
    tol: f64,
    iord: i32, // +1 ascending, -1 descending
) -> (Vec<Vec<f64>>, Vec<f64>) {
    let n = a.len();
    assert!(a.iter().all(|row| row.len() == n), "Matrix must be square");
    if n == 0 {
        return (vec![], vec![]);
    }

    // Work on a copy so input isn't destroyed
    let mut a = a.clone();

    // Eigenvectors start as I
    let mut v = vec![vec![0.0; n]; n];
    for i in 0..n {
        v[i][i] = 1.0;
    }

    // Diagonal as initial eigenvalue estimates
    let mut d = (0..n).map(|i| a[i][i]).collect::<Vec<_>>();

    // Helper: off-diagonal norm (Frobenius, but only lower triangle counted once)
    let off = |mat: &Vec<Vec<f64>>| -> f64 {
        let mut s = 0.0;
        for i in 0..n {
            for j in 0..i {
                let x = mat[i][j];
                s += x * x;
            }
        }
        s.sqrt()
    };

    // Convergence target
    let mut offn = off(&a);
    let mut iter = 0usize;

    // A diagonal input needs no rotations, but must still reach the common
    // eigenpair sorting below so all backends honor the same ordering.
    while iter < itmax && offn > tol {
        let mut changed = false;

        // One **cyclic sweep** over all i>j
        for i in 1..n {
            for j in 0..i {
                let aij = a[i][j];
                if aij.abs() <= tol {
                    continue;
                }

                let aii = d[i];
                let ajj = d[j];

                // Stable Jacobi rotation (Golub–Van Loan)
                // tau = (ajj - aii) / (2 * aij)
                let tau = (ajj - aii) / (2.0 * aij);
                let t = {
                    // t = sign(tau) / (|tau| + sqrt(1 + tau^2))
                    // This minimizes cancellation and keeps |t| <= 1
                    let sign = if tau >= 0.0 { 1.0 } else { -1.0 };
                    sign / (tau.abs() + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;

                // Update diagonal eigenvalue estimates
                let aii_new = c * c * aii - 2.0 * s * c * aij + s * s * ajj;
                let ajj_new = s * s * aii + 2.0 * s * c * aij + c * c * ajj;
                d[i] = aii_new;
                d[j] = ajj_new;
                a[i][j] = 0.0;
                a[j][i] = 0.0;

                // Update off-diagonal rows/cols (preserve symmetry)
                for k in 0..n {
                    if k != i && k != j {
                        // rows k,i and k,j
                        let aki = a[k][i];
                        let akj = a[k][j];
                        let new_ki = c * aki - s * akj;
                        let new_kj = s * aki + c * akj;
                        a[k][i] = new_ki;
                        a[i][k] = new_ki;
                        a[k][j] = new_kj;
                        a[j][k] = new_kj;
                    }
                }

                // Update eigenvectors V = V * G(i,j)
                for k in 0..n {
                    let vki = v[k][i];
                    let vkj = v[k][j];
                    v[k][i] = c * vki - s * vkj;
                    v[k][j] = s * vki + c * vkj;
                }

                changed = true;
            }
        }

        iter += 1;

        // Check convergence every sweep
        offn = off(&a);
        if offn <= tol || !changed {
            break;
        }
    }

    if iter == itmax && offn > tol {
        eprintln!(
            "Warning: Jacobi reached itmax={} (offdiag norm = {:.3e})",
            itmax, offn
        );
    }

    // Sort eigenpairs if requested
    match iord {
        1 => sort_eigs(&mut d, &mut v, true),   // ascending
        -1 => sort_eigs(&mut d, &mut v, false), // descending
        _ => {}
    }

    // Orthonormality drift is usually tiny; optionally re-orthonormalize here.

    (v, d)
}

#[inline]
/// Apply one permutation to both eigenvalues and eigenvector columns,
/// preserving A V = V diag(e) while selecting the requested energy order.
fn sort_eigs(vals: &mut Vec<f64>, vecs: &mut Vec<Vec<f64>>, ascending: bool) {
    let n = vals.len();
    // Build permutation of indices
    let mut idx = (0..n).collect::<Vec<_>>();
    if ascending {
        idx.sort_by(|&i, &j| vals[i].partial_cmp(&vals[j]).unwrap());
    } else {
        idx.sort_by(|&i, &j| vals[j].partial_cmp(&vals[i]).unwrap());
    }
    // Apply permutation: vals and columns of vecs
    let vals_old = vals.clone();
    let vecs_old = vecs.clone();
    for (k, &p) in idx.iter().enumerate() {
        vals[k] = vals_old[p];
        for r in 0..n {
            vecs[r][k] = vecs_old[r][p];
        }
    }
}

#[cfg(test)]
#[path = "jacobi_diag_tests.rs"]
mod tests;
