//! Classes (-1)' `S_r` and (+1)' `S_i` from explicit (N-1)- and (N+1)-electron
//! perturber vectors -- no 4-body density matrix.
//!
//! In the textbook form these two classes need `<E E E E>` contracted with the
//! active integrals (Angeli 2002 A16, A22; PySCF's `f3ca`/`f3ac`). Instead the
//! strongly contracted perturber is built as a CI vector in the active space
//! with one electron fewer (virtual `r`) or one more (core `i`), and its norm
//! and `H_v` expectation value are a dot product and one sigma build
//! (Sokolov and Chan 2016 eq. 22 at tau = 0; Blunt, Mahajan and Sharma 2020
//! eq. 25):
//!
//! ```text
//! (-1)' r:  |v_r s> = sum_x a_xs  [ h'_rx   + sum_yz (rx|yz) E_yz ] |Psi>
//! (+1)' i:  |u_i s> = sum_x a+_xs [ F^I_xi  + sum_yz (xi|yz) E_yz ] |Psi>
//! N = sum_s <v|v>,  H = sum_s <v|H_v|v>,  E_act = <Psi|H_v|Psi>
//! E2 += - N^2 / [ H + (Delta eps - E_act) N ],   Delta eps = eps_r  or  -eps_i
//! ```
//!
//! `E_yz` acts first, which is why the one-body term of `v` carries the
//! `h' = F^I - sum_b (rb|bx)` correction and `u` does not. The two spin
//! channels land in different `M_s` spaces and do not interfere. This is exact
//! (full rank), so unlike the 4-RDM route it does not assume `Psi` is an
//! exactly converged eigenvector of `H_v`.
//!
//! `w_x = sum_yz g[x, yz] E_yz Psi` is one GEMM against `E_yz Psi` for every
//! `yz` over the whole determinant space (`n^2 x N_det`, 1 GB at CAS(12,12)).
//! With `low_memory` that array is never built: each external index forms
//! its `w` block by block from `<I|E_yz|Psi>` gathered out of `Psi`.

use std::collections::HashMap;

use anyhow::Result;
use ndarray::{Array1, Array2, Array4};
use rayon::prelude::*;

use super::active_products::apply_excitation;
use super::context::{add_parts, ClassParts, NevptContext};
use crate::correlation::casscf::ci::DirectCasHamiltonian;
use crate::correlation::casscf::strings::ExcitationTable;
use crate::correlation::xtb_correlation_methods::casci::determinant::generate_bitstrings;
use crate::correlation::xtb_correlation_methods::casci::ActiveSpaceIntegrals;
use crate::numeric::davidson::DavidsonOperator;
use crate::correlation::casscf::determinant_block_gather::gather_single_excitations;
use crate::numeric::tensor_contractions::{row_major_matrix_product, row_major_matrix_product_right_transposed};

/// Determinants per block on the low-memory path.
const BLOCK: usize = 512;

/// `(source string, target string, sign)` for one orbital, one spin channel.
pub(super) type Moves = Vec<Vec<(usize, usize, f64)>>;

/// Where each string goes when orbital `x` loses (`remove`) or gains an
/// electron, for every `x`.
pub(super) fn string_moves(n: usize, electrons: usize, remove: bool) -> Result<Option<(Moves, usize)>> {
    let target_electrons = if remove {
        if electrons == 0 {
            return Ok(None);
        }
        electrons - 1
    } else {
        if electrons >= n {
            return Ok(None);
        }
        electrons + 1
    };
    let sources = generate_bitstrings(n, electrons)?;
    let targets = generate_bitstrings(n, target_electrons)?;
    let index: HashMap<u64, usize> = targets.iter().enumerate().map(|(i, &s)| (s, i)).collect();
    let mut moves = vec![Vec::new(); n];
    for (from, &string) in sources.iter().enumerate() {
        for (x, list) in moves.iter_mut().enumerate() {
            let mask = 1_u64 << x;
            let occupied = string & mask != 0;
            if occupied != remove {
                continue;
            }
            let target = string ^ mask;
            let sign = if (string & (mask - 1)).count_ones() % 2 == 0 { 1.0 } else { -1.0 };
            list.push((from, index[&target], sign));
        }
    }
    Ok(Some((moves, targets.len())))
}

/// One spin channel of the shifted space: the moves and `H_v` there.
pub(super) struct Channel {
    pub(super) moves: Moves,
    pub(super) alpha_channel: bool,
    pub(super) target_alpha_strings: usize,
    pub(super) target_beta_strings: usize,
    pub(super) hamiltonian: DirectCasHamiltonian,
}

impl Channel {
    /// `sum_x a(+)_x w_x` into this channel's space.
    pub(super) fn gather(&self, w: &Array2<f64>, n_beta_strings: usize) -> Array1<f64> {
        let mut out = Array1::<f64>::zeros(self.target_alpha_strings * self.target_beta_strings);
        let n_alpha_strings = w.ncols() / n_beta_strings;
        for (x, list) in self.moves.iter().enumerate() {
            let row = w.row(x);
            if self.alpha_channel {
                for &(from, to, sign) in list {
                    for b in 0..n_beta_strings {
                        out[to * self.target_beta_strings + b] += sign * row[from * n_beta_strings + b];
                    }
                }
            } else {
                for &(from, to, sign) in list {
                    for a in 0..n_alpha_strings {
                        out[a * self.target_beta_strings + to] += sign * row[a * n_beta_strings + from];
                    }
                }
            }
        }
        out
    }
}

pub(super) fn channels(ctx: &NevptContext, n_alpha: usize, n_beta: usize, remove: bool) -> Result<Vec<Channel>> {
    let n = ctx.n;
    let one_body = Array2::from_shape_fn((n, n), |(a, b)| ctx.kf[a * n + b]);
    let two_body = Array4::from_shape_fn((n, n, n, n), |(a, b, c, d)| ctx.ga[((a * n + b) * n + c) * n + d]);
    let mut out = Vec::new();
    for alpha_channel in [true, false] {
        let electrons = if alpha_channel { n_alpha } else { n_beta };
        let Some((moves, _)) = string_moves(n, electrons, remove)? else { continue };
        let shifted = |e: usize| if remove { e - 1 } else { e + 1 };
        let (target_alpha, target_beta) = if alpha_channel { (shifted(n_alpha), n_beta) } else { (n_alpha, shifted(n_beta)) };
        let integrals = ActiveSpaceIntegrals::new(n, target_alpha, target_beta, 0.0, one_body.clone(), two_body.clone())?;
        out.push(Channel {
            moves,
            alpha_channel,
            target_alpha_strings: generate_bitstrings(n, target_alpha)?.len(),
            target_beta_strings: generate_bitstrings(n, target_beta)?.len(),
            hamiltonian: DirectCasHamiltonian::new(&integrals)?,
        });
    }
    Ok(out)
}

/// `(E(-1)', E(+1)')` for the state `psi`.
pub fn energies(ctx: &NevptContext, psi: &[f64], n_alpha: usize, n_beta: usize, low_memory: bool) -> Result<(f64, f64)> {
    let ((virtual_energy, _), (core_energy, _)) = evaluate(ctx, psi, &[], n_alpha, n_beta, low_memory)?;
    Ok((virtual_energy, core_energy))
}

/// The two classes' energies for the ket `psi` and their couplings to each
/// bra: the bra's perturber vector is built with the same (ket-root)
/// integrals and its overlap with the ket's is the transition norm
/// `<V bra|V ket>`, summed over both spin channels. Only the ket needs a
/// sigma build; a bra costs one `w` and one gather.
pub fn evaluate(
    ctx: &NevptContext,
    psi: &[f64],
    bras: &[&[f64]],
    n_alpha: usize,
    n_beta: usize,
    low_memory: bool,
) -> Result<(ClassParts, ClassParts)> {
    let n = ctx.n;
    let alpha = ExcitationTable::build(n, n_alpha)?;
    let beta = ExcitationTable::build(n, n_beta)?;
    let n_beta_strings = beta.len();
    let n_det = alpha.len() * n_beta_strings;
    // e1[(y,z), :] = E_yz Psi, unless the low-memory path gathers it per block.
    let e1 = if low_memory {
        None
    } else {
        let mut e1 = Array2::<f64>::zeros((n * n, n_det));
        let mut out = vec![0.0; n_det];
        for y in 0..n {
            for z in 0..n {
                apply_excitation(psi, &alpha, &beta, y, z, &mut out);
                e1.row_mut(y * n + z).assign(&ndarray::ArrayView1::from(&out[..]));
            }
        }
        Some(e1)
    };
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

    let _blas = crate::numeric::blas_threads::SingleThreadedBlas::acquire();
    let class = |remove: bool, externals: &[usize]| -> Result<ClassParts> {
        let channels = channels(ctx, n_alpha, n_beta, remove)?;
        let parts: Vec<ClassParts> = externals
            .par_iter()
            .map(|&external| -> Result<ClassParts> {
                // w_x = one_x Psi + sum_yz (external-dependent integral) E_yz Psi
                let mut g = Array2::<f64>::zeros((n, n * n));
                let mut one = vec![0.0; n];
                for x in 0..n {
                    let ax = ctx.active[x];
                    for y in 0..n {
                        for z in 0..n {
                            let (ay, az) = (ctx.active[y], ctx.active[z]);
                            g[(x, y * n + z)] = if remove { ctx.eri(external, ax, ay, az) } else { ctx.eri(ax, external, ay, az) };
                        }
                    }
                    one[x] = if remove { ctx.h_prime(external, x) } else { ctx.fi[(ax, external)] };
                }
                let g_flat = g.as_slice().expect("contiguous");
                // w_x for a CI vector: the stored E_yz Psi for the ket on the
                // full path, block-wise gathers otherwise (and for every bra).
                let build_w = |vector: &[f64], e1: Option<&Array2<f64>>| -> Result<Array2<f64>> {
                let mut w_flat = vec![0.0; n * n_det];
                match e1 {
                    Some(e1) => {
                        row_major_matrix_product(n, n * n, n_det, g_flat, e1.as_slice().expect("contiguous"), &mut w_flat)
                    }
                    None => {
                        let n2 = n * n;
                        let mut x1 = vec![0.0; BLOCK.min(n_det) * n2];
                        let mut part = vec![0.0; n * BLOCK.min(n_det)];
                        for start in (0..n_det).step_by(BLOCK) {
                            let end = (start + BLOCK).min(n_det);
                            let width = end - start;
                            let x1 = &mut x1[..width * n2];
                            gather_single_excitations(vector, &alpha, &beta, start, end, x1);
                            let part = &mut part[..n * width];
                            row_major_matrix_product_right_transposed(n, n2, width, g_flat, x1, part);
                            for x in 0..n {
                                w_flat[x * n_det + start..x * n_det + end].copy_from_slice(&part[x * width..(x + 1) * width]);
                            }
                        }
                    }
                }
                let mut w = Array2::from_shape_vec((n, n_det), w_flat)?;
                let vector_array = ndarray::ArrayView1::from(vector);
                for x in 0..n {
                    w.row_mut(x).scaled_add(one[x], &vector_array);
                }
                Ok(w)
                };
                let w = build_w(psi, e1.as_ref())?;
                let (mut norm, mut h) = (0.0, 0.0);
                let mut kets = Vec::with_capacity(channels.len());
                for channel in &channels {
                    let v = channel.gather(&w, n_beta_strings);
                    let sigma = channel.hamiltonian.apply(&v)?;
                    norm += v.dot(&v);
                    h += v.dot(&sigma);
                    kets.push(v);
                }
                drop(w);
                let delta = if remove { ctx.eps[external] } else { -ctx.eps[external] };
                let denominator = h + (delta - e_act) * norm;
                let energy = if norm > ctx.zero_norm { -norm * norm / denominator } else { 0.0 };
                let mut couplings = Vec::with_capacity(bras.len());
                for bra in bras {
                    let w_bra = build_w(bra, None)?;
                    let transition: f64 =
                        channels.iter().zip(&kets).map(|(channel, v)| channel.gather(&w_bra, n_beta_strings).dot(v)).sum();
                    couplings.push(if norm > ctx.zero_norm { -transition * norm / denominator } else { 0.0 });
                }
                Ok((energy, couplings))
            })
            .collect::<Result<_>>()?;
        Ok(parts.into_iter().fold((0.0, vec![0.0; bras.len()]), add_parts))
    };
    let virtual_parts = class(true, &ctx.virtuals)?;
    let core_parts = class(false, &ctx.core)?;
    Ok((virtual_parts, core_parts))
}
