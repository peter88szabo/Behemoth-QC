//! PC-NEVPT2 classes (-1)' `S_r` and (+1)' `S_i` from explicit (N-1)- and
//! (N+1)-electron vectors: the reference implementation the production route
//! ([`super::pc_class_single_external`], all in the N-electron space) is
//! tested against. Same functions and energies; about 10x the cost and
//! `3 n^3 N_det(N -+ 1)` memory per spin channel.
//!
//! The class functions are `E_rx E_yz Psi` (virtual `r`) and `E_xi E_yz Psi`
//! (core `i`) for every active `x, y, z`; the inactive/virtual orbital is a
//! spectator, so in the active space they are the pairs of spin channels
//!
//! ```text
//! u_xyz,s = a_xs E_yz Psi   or   a+_xs E_yz Psi,      <Phi'|Phi> = sum_s <u'_s|u_s>
//! ```
//!
//! The `n^3` vectors are orthonormalised (metric eigenvalues below the
//! threshold dropped), `H_v` is diagonalised among them once per class, and
//! each external orbital's SC perturber vector `v` is projected onto the
//! eigenvectors:
//!
//! ```text
//! E2 += - sum_mu <w_mu|v>^2 / (Delta eps - E_act + e_mu),   Delta eps = eps_r or -eps_i
//! ```

use anyhow::{bail, ensure, Context, Result};
use ndarray::{Array1, Array2, Array4};
use rayon::prelude::*;

use super::active_products::apply_excitation;
use super::class_single_external::{channels, Channel};
use super::context::NevptContext;
use super::pc_space::{mode_energy, orthogonalizer, validate_threshold};
use crate::correlation::casscf::ci::DirectCasHamiltonian;
use crate::correlation::casscf::strings::ExcitationTable;
use crate::correlation::xtb_correlation_methods::casci::ActiveSpaceIntegrals;
use crate::numeric::davidson::DavidsonOperator;
use crate::numeric::linalg::{Backend, LinAlg};
use crate::numeric::tensor_contractions::{
    row_major_matrix_product, row_major_matrix_product_left_transposed, row_major_matrix_product_right_transposed,
};

/// The two classes' PC energies, and the largest relative norm of an external
/// perturber vector left outside the class span (zero up to rounding; a test
/// of the basis).
pub struct SingleExternalEnergies {
    pub virtual_energy: f64,
    pub core_energy: f64,
    pub worst_outside_norm: f64,
    pub functions: usize,
    pub dropped: [usize; 2],
}

/// `a(+)_x vector` into `channel`'s space, added to `out`.
fn move_one(channel: &Channel, x: usize, vector: &[f64], n_beta_strings: usize, out: &mut [f64]) {
    let n_alpha_strings = vector.len() / n_beta_strings;
    let tb = channel.target_beta_strings;
    for &(from, to, sign) in &channel.moves[x] {
        if channel.alpha_channel {
            for b in 0..n_beta_strings {
                out[to * tb + b] += sign * vector[from * n_beta_strings + b];
            }
        } else {
            for a in 0..n_alpha_strings {
                out[a * tb + to] += sign * vector[a * n_beta_strings + from];
            }
        }
    }
}

/// One class: orthonormal eigenvectors of `H_v` in the class span, as the rows
/// `P_s` of each channel, and their energies.
struct ClassSpace {
    projectors: Vec<Array2<f64>>,
    energies: Array1<f64>,
    dropped: usize,
}

fn class_space(channels: &[Channel], e1: &Array2<f64>, n: usize, n_beta_strings: usize, threshold: f64) -> Result<ClassSpace> {
    let n3 = n * n * n;
    let n2 = n * n;
    let mut basis = Vec::with_capacity(channels.len());
    let mut metric = vec![0.0; n3 * n3];
    for channel in channels {
        let dim = channel.target_alpha_strings * channel.target_beta_strings;
        let mut u = vec![0.0; n3 * dim];
        u.par_chunks_mut(dim).enumerate().for_each(|(mu, row)| {
            let (x, yz) = (mu / n2, mu % n2);
            move_one(channel, x, e1.row(yz).as_slice().expect("contiguous"), n_beta_strings, row);
        });
        let mut part = vec![0.0; n3 * n3];
        row_major_matrix_product_right_transposed(n3, dim, n3, &u, &u, &mut part);
        metric.iter_mut().zip(&part).for_each(|(m, p)| *m += p);
        basis.push((u, dim));
    }
    let metric = Array2::from_shape_vec((n3, n3), metric)?;
    let metric = (&metric + &metric.t()) * 0.5;
    let linalg = LinAlg::new(Backend::Auto)?;
    let x = orthogonalizer(&metric, threshold, &linalg)?;
    let d = x.ncols();
    if d == 0 {
        let projectors = basis.into_iter().map(|(_, dim)| Array2::zeros((0, dim))).collect();
        return Ok(ClassSpace { projectors, energies: Array1::zeros(0), dropped: n3 });
    }
    let x_flat = x.as_slice().expect("contiguous");
    // Orthonormal vectors W_s = X^T U_s, then K = sum_s W_s (H_v W_s)^T.
    let mut orthonormal = Vec::with_capacity(channels.len());
    let mut k = vec![0.0; d * d];
    for (channel, (u, dim)) in channels.iter().zip(basis) {
        let mut w = vec![0.0; d * dim];
        row_major_matrix_product_left_transposed(n3, d, dim, x_flat, &u, &mut w);
        drop(u);
        let mut hw = vec![0.0; d * dim];
        hw.par_chunks_mut(dim).zip(w.par_chunks(dim)).try_for_each(|(out, row)| -> Result<()> {
            let sigma = channel.hamiltonian.apply(&Array1::from(row.to_vec()))?;
            out.copy_from_slice(sigma.as_slice().expect("contiguous"));
            Ok(())
        })?;
        let mut part = vec![0.0; d * d];
        row_major_matrix_product_right_transposed(d, dim, d, &w, &hw, &mut part);
        k.iter_mut().zip(&part).for_each(|(a, b)| *a += b);
        orthonormal.push((w, dim));
    }
    let k = Array2::from_shape_vec((d, d), k)?;
    let k = (&k + &k.t()) * 0.5;
    ensure!(k.iter().all(|v| v.is_finite()), "non-finite PC-NEVPT2 explicit-vector Hamiltonian");
    let (energies, v) = linalg.eigh(&k)?;
    ensure!(energies.iter().chain(v.iter()).all(|v| v.is_finite()), "non-finite PC-NEVPT2 explicit-vector eigensystem");
    let v = v.as_standard_layout().to_owned();
    let projectors = orthonormal
        .into_iter()
        .map(|(w, dim)| -> Result<Array2<f64>> {
            let mut p = vec![0.0; d * dim];
            row_major_matrix_product_left_transposed(d, d, dim, v.as_slice().expect("contiguous"), &w, &mut p);
            Ok(Array2::from_shape_vec((d, dim), p)?)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(ClassSpace { projectors, energies, dropped: n3 - d })
}

pub fn energies(
    ctx: &NevptContext,
    psi: &[f64],
    n_alpha: usize,
    n_beta: usize,
    threshold: f64,
    max_memory_mb: usize,
) -> Result<SingleExternalEnergies> {
    validate_threshold(threshold)?;
    let n = ctx.n;
    let alpha = ExcitationTable::build(n, n_alpha)?;
    let beta = ExcitationTable::build(n, n_beta)?;
    let n_beta_strings = beta.len();
    let n_det = alpha.len() * n_beta_strings;
    let mut e1 = Array2::<f64>::zeros((n * n, n_det));
    let mut out = vec![0.0; n_det];
    for y in 0..n {
        for z in 0..n {
            apply_excitation(psi, &alpha, &beta, y, z, &mut out);
            e1.row_mut(y * n + z).assign(&ndarray::ArrayView1::from(&out[..]));
        }
    }
    let psi_array = Array1::from(psi.to_vec());
    let integrals = ActiveSpaceIntegrals::new(
        n,
        n_alpha,
        n_beta,
        0.0,
        Array2::from_shape_fn((n, n), |(a, b)| ctx.kf[a * n + b]),
        Array4::from_shape_fn((n, n, n, n), |(a, b, c, d)| ctx.ga[((a * n + b) * n + c) * n + d]),
    )?;
    let e_act = DirectCasHamiltonian::new(&integrals)?.apply(&psi_array)?.dot(&psi_array);
    let e1_flat = e1.as_slice().expect("contiguous");

    let mut worst_outside_norm = 0.0_f64;
    let mut dropped = [0; 2];
    let mut class = |remove: bool, externals: &[usize], slot: usize| -> Result<f64> {
        let channels = channels(ctx, n_alpha, n_beta, remove)?;
        let dims: usize = channels.iter().map(|c| c.target_alpha_strings * c.target_beta_strings).sum();
        let megabytes = 3.0 * (n * n * n * dims * 8) as f64 / 1.0e6;
        if megabytes > max_memory_mb as f64 {
            bail!(
                "PC-NEVPT2 class {} needs about {megabytes:.0} MB for its {} active-space vectors (memory = {max_memory_mb}); \
                 raise memory or use @nevpt2 variant = sc",
                if remove { "(-1)'" } else { "(+1)'" },
                n * n * n
            );
        }
        let space = class_space(&channels, &e1, n, n_beta_strings, threshold)?;
        dropped[slot] = space.dropped;
        let _blas = crate::numeric::blas_threads::SingleThreadedBlas::acquire();
        let parts: Vec<(f64, f64)> = externals
            .par_iter()
            .map(|&external| -> Result<(f64, f64)> {
                let mut g = vec![0.0; n * n * n];
                let mut one = vec![0.0; n];
                for x in 0..n {
                    let ax = ctx.active[x];
                    for y in 0..n {
                        for z in 0..n {
                            let (ay, az) = (ctx.active[y], ctx.active[z]);
                            g[x * n * n + y * n + z] =
                                if remove { ctx.eri(external, ax, ay, az) } else { ctx.eri(ax, external, ay, az) };
                        }
                    }
                    one[x] = if remove { ctx.h_prime(external, x) } else { ctx.fi[(ax, external)] };
                }
                let mut w_flat = vec![0.0; n * n_det];
                row_major_matrix_product(n, n * n, n_det, &g, e1_flat, &mut w_flat);
                let mut w = Array2::from_shape_vec((n, n_det), w_flat)?;
                for x in 0..n {
                    w.row_mut(x).scaled_add(one[x], &psi_array);
                }
                let mut projections = Array1::<f64>::zeros(space.energies.len());
                let mut norm = 0.0;
                for (channel, projector) in channels.iter().zip(&space.projectors) {
                    let v = channel.gather(&w, n_beta_strings);
                    norm += v.dot(&v);
                    projections += &projector.dot(&v);
                }
                let delta = if remove { ctx.eps[external] } else { -ctx.eps[external] };
                let inside: f64 = projections.iter().map(|p| p * p).sum();
                ensure!(norm.is_finite() && inside.is_finite(), "non-finite PC-NEVPT2 explicit-vector norm");
                let energy = mode_energy(&space.energies, projections.iter().map(|p| p * p), delta - e_act)
                    .with_context(|| format!("PC-NEVPT2 explicit-vector orbital {external}"))?;
                let outside = if norm > ctx.zero_norm { (norm - inside).abs() / norm } else { 0.0 };
                Ok((energy, outside))
            })
            .collect::<Result<_>>()?;
        worst_outside_norm = parts.iter().fold(worst_outside_norm, |m, p| m.max(p.1));
        let energy: f64 = parts.iter().map(|p| p.0).sum();
        ensure!(energy.is_finite(), "non-finite PC-NEVPT2 explicit-vector energy");
        Ok(energy)
    };
    let virtual_energy = class(true, &ctx.virtuals, 0).context("PC-NEVPT2 explicit-vector Sr class")?;
    let core_energy = class(false, &ctx.core, 1).context("PC-NEVPT2 explicit-vector Si class")?;
    Ok(SingleExternalEnergies { virtual_energy, core_energy, worst_outside_norm, functions: n * n * n, dropped })
}
