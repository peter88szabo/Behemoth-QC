//! Ground-state XC quadrature with positive weights. This pilot is for
//! energies at a fixed geometry. It never replaces a production SCF grid.
//!
//! Match the electron count, the energy and the tangent to the energy of
//! a restricted determinant. Its independent variations are occupied to
//! virtual orbital rotations. This reduces the number of potential elements
//! to o*v and eliminates the overlap moments (S is analytic in the SCF).
//! The chosen support differs from the reference. Existence of a positive
//! solution on this support does not follow from Tchakaloff's theorem.
//! Verify every integral after the bounded linear solve.
use super::*;
use crate::correlation::dft::{
    functionals::{GgaOutput, MggaOutput},
    PreparedAoBasis,
};
use ndarray::{s, Array1};
use rayon::prelude::*;

/// Pack the moments in physical units. The first is a count, the others
/// are energies in hartree. Occupied index varies more slowly than virtual.
fn target(l: &LinAlg, c: &Mat, o: usize, t: &XcIntegrationResult) -> Array1<f64> {
    let cv = c.slice(s![.., o..]);
    let v = l.matmul_views(
        c.slice(s![.., ..o]).t(),
        l.matmul_views(t.xc_matrix.view(), cv).view(),
    );
    Array1::from_iter(
        [t.integrated_electron_count, t.xc_energy]
            .into_iter()
            .chain(v.iter().copied()),
    )
}

/// One row per quadrature node, multiplied by its original positive weight.
/// At the pilot determinant rho=2 sum_i phi_i^2, tau=sum_i |grad phi_i|^2.
/// V_ia = v_rho phi_i phi_a + 2 v_sigma grad rho . grad(phi_i phi_a)
///        + (v_tau/2) grad phi_i . grad phi_a. There is no v_tau for a GGA.
fn rows(m: &Molecule, method: Method, grid: &MolecularGrid, c: &Mat, o: usize) -> Result<Mat> {
    let n = c.ncols();
    let v = n - o;
    let r = o * v + 2;
    let basis = PreparedAoBasis::new(m, RhfBasisRepresentation::Spherical)?;
    let mut out = Mat::zeros((grid.len(), r));
    let block = 384;
    let _guard = crate::numeric::blas_threads::SingleThreadedBlas::acquire();
    let mgga = if method == Method::Scan {
        Some(scan()?)
    } else {
        None
    };
    out.as_slice_mut()
        .unwrap()
        .par_chunks_mut(r * block)
        .enumerate()
        .try_for_each(|(batch, a)| -> Result<()> {
            let l = LinAlg::new(Backend::Auto)?;
            let start = block * batch;
            let size = a.len() / r;
            let ao = basis.evaluate_batch_with_gradient(grid.batch(start..start + size));
            let to_mo = |f: &Mat| l.matmul_views(f.t(), c.view());
            let phi = to_mo(&ao.values);
            let grad = ao.gradient.each_ref().map(to_mo);
            let mut rho = vec![0.; size];
            let mut sigma = vec![0.; size];
            let mut tau = vec![0.; size];
            let mut d = vec![[0.; 3]; size];
            for p in 0..size {
                for i in 0..o {
                    let b = phi[(p, i)];
                    rho[p] += 2. * b * b;
                    for k in 0..3 {
                        let g = grad[k][(p, i)];
                        d[p][k] += 4. * b * g;
                        tau[p] += g * g;
                    }
                }
                sigma[p] = d[p].iter().map(|z| z * z).sum();
            }
            let values: Vec<_> = if let Some(f) = &mgga {
                let mut out = vec![MggaOutput::default(); size];
                f.evaluate_restricted_batch(&rho, &sigma, &tau, &mut out);
                out.into_iter()
                    .map(|q| {
                        (
                            q.energy_density,
                            q.restricted_potential(),
                            2. * q.restricted_sigma_potential(),
                            0.5 * q.restricted_tau_potential(),
                        )
                    })
                    .collect()
            } else {
                let mut out = vec![GgaOutput::default(); size];
                Pbe.evaluate_restricted_batch(&rho, &sigma, &mut out);
                out.into_iter()
                    .map(|q| {
                        (
                            q.energy_density,
                            q.restricted_potential(),
                            2. * q.restricted_sigma_potential(),
                            0.,
                        )
                    })
                    .collect()
            };
            let mut weighted = vec![0.; n];
            for (p, row) in a.chunks_exact_mut(r).enumerate() {
                let w = grid.weights()[start + p];
                ensure!(
                    w > 0. && w.is_finite(),
                    "candidate must have strictly positive weights"
                );
                let (exc, vr, vs, vt) = values[p];
                row[0] = rho[p] * w;
                row[1] = exc * w;
                for k in 0..n {
                    weighted[k] = vs * (0..3).map(|j| d[p][j] * grad[j][(p, k)]).sum::<f64>();
                }
                for i in 0..o {
                    let b = phi[(p, i)];
                    let x = w * (vr * b + weighted[i]);
                    for j in o..n {
                        let mut z = x * phi[(p, j)] + w * b * weighted[j];
                        if vt != 0. {
                            z += w
                                * vt
                                * (0..3)
                                    .map(|k| grad[k][(p, i)] * grad[k][(p, j)])
                                    .sum::<f64>();
                        }
                        row[2 + i * v + j - o] = z;
                    }
                }
            }
            Ok(())
        })?;
    Ok(out)
}

/// Relative least-change solve. For scaled feature matrix F with points in
/// rows, the unconstrained correction is F (F^t F)^+ (target - F^t 1).
/// Bound individual changes to [0.1,3] times the old weight, freeze violated
/// variables and solve again. This active-set heuristic may fail. Guard in
/// unscaled units rather than accepting a regularized least-squares residual.
fn rescale(l: &LinAlg, mut a: Mat, b: &Array1<f64>) -> Result<Vec<f64>> {
    let (n, r) = a.dim();
    let mut scale = Array1::<f64>::zeros(r);
    for row in a.rows() {
        for (s, x) in scale.iter_mut().zip(row) {
            *s += x * x;
        }
    }
    scale.mapv_inplace(|x| x.sqrt().max(1e-14));
    for mut row in a.rows_mut() {
        row /= &scale;
    }
    let mut residual = b / &scale - &a.sum_axis(ndarray::Axis(0));
    let mut weight = Array1::<f64>::ones(n);
    let mut movable = vec![true; n];
    // The full tangent solve is a scaling control. Report the cost and
    // residual even for a rejected trial. Avoid unbounded work on large tests.
    let max_steps = if r > 4000 { 3 } else { 10 };
    for it in 0..=max_steps {
        let error = (&residual * &scale)
            .iter()
            .fold(0.0_f64, |m, x| m.max(x.abs()));
        ensure!(error.is_finite(), "non-finite XC moments");
        eprintln!(
            "fit_step={it} max_abs={error:.5e} free={}",
            movable.iter().filter(|x| **x).count()
        );
        if error < 2e-9 {
            eprintln!("moment_conditions={r} steps={it} max_residual={error:.3e} min_scale={:.5} max_scale={:.5}",
                weight.iter().copied().fold(f64::INFINITY,f64::min),
                weight.iter().copied().fold(0.,f64::max));
            return Ok(weight.to_vec());
        }
        if it == max_steps {
            break;
        }
        let mut gram = l.matmul_views(a.t(), a.view());
        for v in gram.diag_mut() {
            *v += 1e-11;
        }
        l.cholesky_lower_in_place(gram.view_mut())?;
        let multiplier = l.solve_cholesky_vector(&gram, &residual)?;
        for (p, mut row) in a.rows_mut().into_iter().enumerate() {
            if !movable[p] {
                continue;
            }
            let x = row.dot(&multiplier);
            let old = weight[p];
            let raw = old + x;
            ensure!(raw.is_finite(), "non-finite XC weight");
            let next = raw.clamp(0.1, 3.);
            residual.scaled_add(old - next, &row);
            weight[p] = next;
            if next != raw {
                movable[p] = false;
                row.fill(0.);
            }
        }
    }
    anyhow::bail!("no verified positive rule on this support")
}

/// Calibrate one immutable candidate support, without modifying the parent.
/// Check a dense scratch bound before generating the occupied–virtual table.
pub(super) fn fit(
    m: &Molecule,
    method: Method,
    grid: &mut MolecularGrid,
    c: &Mat,
    o: usize,
    t: &XcIntegrationResult,
) -> Result<()> {
    let l = LinAlg::new(Backend::Auto)?;
    let count = (o * (c.ncols() - o) + 2) as u128;
    let memory = 8 * count * (grid.len() as u128 + 3 * count);
    ensure!(
        memory < 8_000_000_000 && count < 14000,
        "dense pilot moment budget exceeded"
    );
    let b = target(&l, c, o, t);
    let a = rows(m, method, grid, c, o)?;
    ensure!(
        a.iter().chain(&b).all(|x| x.is_finite()),
        "invalid XC calibration inputs"
    );
    let weights = rescale(&l, a, &b)?;
    grid.scale_positive_weights(&weights)
}
