//! PC-NEVPT2 classes (-1)' `S_r` and (+1)' `S_i` in the N-electron space:
//! no 4-body density matrix and no (N -+ 1)-electron vectors.
//!
//! The class functions are `E_rx E_yz Psi` (virtual `r`) and `E_xi E_yz Psi`
//! (core `i`), `mu = (x, y, z)` active; with `e_yz = E_yz Psi` their active
//! parts are `a_xs e_yz` and `a+_xs e_yz`. Their overlaps are 3-body
//! densities,
//!
//! ```text
//! M-[x'y'z', xyz] = <e_y'z'| E_x'x |e_yz>             = <E_z'y' E_x'x E_yz>
//! M+[x'y'z', xyz] = <e_y'z'| 2 d_x'x - E_xx' |e_yz>   = 2 d_x'x <E_z'y' E_yz> - <E_z'y' E_xx' E_yz>
//! ```
//!
//! and their `H_v` matrices follow from moving `H_v` past `a_x` / `a+_x`,
//!
//! ```text
//! [H_v, a_xs]  = - sum_q k'_xq a_qs - sum_q,rs (xq|rs) a_qs E_rs,   k'_xq = k_xq - sum_p (xp|pq)
//! [H_v, a+_xs] =   sum_p k_px a+_ps + sum_p,rs (px|rs) a+_ps E_rs
//! ```
//!
//! so that, with `f = e_yz`, `h = H_v e_yz` and `G_xq = sum_rs (xq|rs) E_rs f`,
//!
//! ```text
//! K-[., xyz] = <e_y'z'| E_x'x h - sum_q k'_xq E_x'q f - sum_q E_x'q G_xq >
//! K+[., xyz] = <e_y'z'| 2 d_x'x h - E_xx' h + sum_p k_px (2 d_x'p f - E_px' f) + 2 G_x'x - sum_p E_px' G_px >
//! ```
//!
//! -- per `yz` one sigma build, `2n^2 + 2n^3` one-body applications, one
//! `n^2 x n^2 x N_det` GEMM for `G` and two GEMMs over the rows `y'z' >= yz`
//! (`K` is symmetric): `n^6 N_det` in all, the cost of a 3-body density
//! (the N-electron route of Kollmar, Sivalingam, Guo and Neese, JCP 155,
//! 234104 (2021), applied to Angeli's PC classes). The spin sum is implicit.
//!
//! The class's part of `H Psi` for one external orbital is in this span:
//! `t_xyz = (rx|yz) + d_yz h'_rx / N_act` (virtual `r`) and
//! `t_xyz = (xi|yz) + d_yz F^I_xi / N_act` (core `i`), the one-body part through
//! `a_x Psi = (1/N_act) sum_y a_x E_yy Psi`. Then [`ContractedSpace`] does the
//! rest, with `K - E_act M` (`E_act = <Psi|H_v|Psi>`) and
//! `Delta eps = eps_r` or `-eps_i`.

use anyhow::{ensure, Context, Result};
use ndarray::{Array1, Array2, Array4};
use rayon::prelude::*;

use super::active_products::apply_excitation;
use super::context::NevptContext;
use super::pc_space::{ClassPair, ContractedSpace};
use crate::correlation::casscf::ci::DirectCasHamiltonian;
use crate::correlation::casscf::strings::ExcitationTable;
use crate::correlation::xtb_correlation_methods::casci::ActiveSpaceIntegrals;
use crate::numeric::davidson::DavidsonOperator;
use crate::numeric::tensor_contractions::{row_major_matrix_product, row_major_matrix_product_right_transposed};

/// The two classes (PC and, from the same matrices, SC) and their linear
/// dependencies.
pub struct SingleExternalEnergies {
    pub virtual_energy: ClassPair,
    pub core_energy: ClassPair,
    pub functions: usize,
    pub dropped: [usize; 2],
}

/// `out += scale E_pq vector`.
fn add_excitation(vector: &[f64], alpha: &ExcitationTable, beta: &ExcitationTable, p: usize, q: usize, scale: f64, out: &mut [f64]) {
    let n_beta = beta.len();
    for &(from, to, phase) in alpha.pair(p, q) {
        let (from, to, factor) = (from as usize * n_beta, to as usize * n_beta, scale * phase as f64);
        for b in 0..n_beta {
            out[to + b] += factor * vector[from + b];
        }
    }
    for &(from, to, phase) in beta.pair(p, q) {
        let (from, to, factor) = (from as usize, to as usize, scale * phase as f64);
        for a in 0..alpha.len() {
            out[a * n_beta + to] += factor * vector[a * n_beta + from];
        }
    }
}

pub fn energies(ctx: &NevptContext, psi: &[f64], n_alpha: usize, n_beta: usize, threshold: f64) -> Result<SingleExternalEnergies> {
    super::pc_space::validate_threshold(threshold)?;
    let n = ctx.n;
    let (n2, n3) = (n * n, n * n * n);
    let t = &ctx.tensors;
    let electrons = (n_alpha + n_beta) as f64;
    ensure!(n_alpha + n_beta > 0, "PC-NEVPT2 needs active electrons");
    let alpha = ExcitationTable::build(n, n_alpha)?;
    let beta = ExcitationTable::build(n, n_beta)?;
    let n_det = alpha.len() * beta.len();
    let ga = |a: usize, b: usize, c: usize, d: usize| ctx.ga[((a * n + b) * n + c) * n + d];

    // e1[yz] = E_yz Psi and h1[yz] = H_v E_yz Psi.
    let integrals = ActiveSpaceIntegrals::new(
        n,
        n_alpha,
        n_beta,
        0.0,
        Array2::from_shape_fn((n, n), |(a, b)| ctx.kf[a * n + b]),
        Array4::from_shape_fn((n, n, n, n), |(a, b, c, d)| ga(a, b, c, d)),
    )?;
    let hamiltonian = DirectCasHamiltonian::new(&integrals)?;
    let psi_array = Array1::from(psi.to_vec());
    let e_act = hamiltonian.apply(&psi_array)?.dot(&psi_array);
    let mut e1 = vec![0.0; n2 * n_det];
    e1.par_chunks_mut(n_det).enumerate().for_each(|(yz, row)| apply_excitation(psi, &alpha, &beta, yz / n, yz % n, row));
    let mut h1 = vec![0.0; n2 * n_det];
    h1.par_chunks_mut(n_det).zip(e1.par_chunks(n_det)).try_for_each(|(out, row)| -> Result<()> {
        let sigma = hamiltonian.apply(&Array1::from(row.to_vec()))?;
        out.copy_from_slice(sigma.as_slice().expect("contiguous"));
        Ok(())
    })?;

    // Metrics from the 3-body density.
    let mut m_minus = Array2::<f64>::zeros((n3, n3));
    let mut m_plus = Array2::<f64>::zeros((n3, n3));
    for xp in 0..n {
        for yzp in 0..n2 {
            let (yp, zp) = (yzp / n, yzp % n);
            for x in 0..n {
                for yz in 0..n2 {
                    let (y, z) = (yz / n, yz % n);
                    let (row, column) = (xp * n2 + yzp, x * n2 + yz);
                    m_minus[(row, column)] = t.t3[t.i6(zp, yp, xp, x, y, z)];
                    let delta = if xp == x { 2.0 * t.t2[t.i4(zp, yp, y, z)] } else { 0.0 };
                    m_plus[(row, column)] = delta - t.t3[t.i6(zp, yp, x, xp, y, z)];
                }
            }
        }
    }

    // H_v matrices, one block of columns (all x, fixed yz) at a time.
    let k_prime: Vec<f64> = (0..n2).map(|xq| ctx.kf[xq] - (0..n).map(|p| ga(xq / n, p, p, xq % n)).sum::<f64>()).collect();
    let integral_matrix: Vec<f64> = (0..n2 * n2).map(|flat| ga(flat / n2 / n, flat / n2 % n, flat % n2 / n, flat % n)).collect();
    let mut k_minus = Array2::<f64>::zeros((n3, n3));
    let mut k_plus = Array2::<f64>::zeros((n3, n3));
    let (mut ef, mut ehf, mut g) = (vec![0.0; n2 * n_det], vec![0.0; n2 * n_det], vec![0.0; n2 * n_det]);
    let (mut r_minus, mut r_plus) = (vec![0.0; n2 * n_det], vec![0.0; n2 * n_det]);
    let mut block = vec![0.0; n2 * n2];
    for yz in 0..n2 {
        let f = &e1[yz * n_det..(yz + 1) * n_det];
        let h = &h1[yz * n_det..(yz + 1) * n_det];
        ef.par_chunks_mut(n_det).enumerate().for_each(|(ab, row)| apply_excitation(f, &alpha, &beta, ab / n, ab % n, row));
        ehf.par_chunks_mut(n_det).enumerate().for_each(|(ab, row)| apply_excitation(h, &alpha, &beta, ab / n, ab % n, row));
        // G[xq] = sum_rs (xq|rs) E_rs f
        row_major_matrix_product(n2, n2, n_det, &integral_matrix, &ef, &mut g);
        r_minus.par_chunks_mut(n_det).zip(r_plus.par_chunks_mut(n_det)).enumerate().for_each(|(xpx, (minus, plus))| {
            let (xp, x) = (xpx / n, xpx % n);
            // (-1)': E_x'x h - sum_q k'_xq E_x'q f - sum_q E_x'q G_xq
            minus.copy_from_slice(&ehf[(xp * n + x) * n_det..(xp * n + x + 1) * n_det]);
            for q in 0..n {
                let (a, b) = (xp * n + q, x * n + q);
                minus.iter_mut().zip(&ef[a * n_det..(a + 1) * n_det]).for_each(|(m, v)| *m -= k_prime[x * n + q] * v);
                add_excitation(&g[b * n_det..(b + 1) * n_det], &alpha, &beta, xp, q, -1.0, minus);
            }
            // (+1)': 2 d_x'x h - E_xx' h + sum_p k_px (2 d_x'p f - E_px' f) + 2 G_x'x - sum_p E_px' G_px
            plus.iter_mut().zip(&ehf[(x * n + xp) * n_det..(x * n + xp + 1) * n_det]).for_each(|(o, v)| *o = -v);
            if xp == x {
                plus.iter_mut().zip(h).for_each(|(o, v)| *o += 2.0 * v);
            }
            for p in 0..n {
                let kpx = ctx.kf[p * n + x];
                if p == xp {
                    plus.iter_mut().zip(f).for_each(|(o, v)| *o += 2.0 * kpx * v);
                }
                plus.iter_mut().zip(&ef[(p * n + xp) * n_det..(p * n + xp + 1) * n_det]).for_each(|(o, v)| *o -= kpx * v);
                let b = p * n + x;
                add_excitation(&g[b * n_det..(b + 1) * n_det], &alpha, &beta, p, xp, -1.0, plus);
            }
            plus.iter_mut().zip(&g[(xp * n + x) * n_det..(xp * n + x + 1) * n_det]).for_each(|(o, v)| *o += 2.0 * v);
        });
        // K is symmetric: only the rows y'z' >= yz, mirrored.
        let rows_left = n2 - yz;
        for (target, rows) in [(&mut k_minus, &r_minus), (&mut k_plus, &r_plus)] {
            // block[y'z' - yz, x'x] = <e_y'z'| R_x'x>
            let block = &mut block[..rows_left * n2];
            row_major_matrix_product_right_transposed(rows_left, n_det, n2, &e1[yz * n_det..], rows, block);
            for yzp in yz..n2 {
                for xpx in 0..n2 {
                    let (xp, x) = (xpx / n, xpx % n);
                    let value = block[(yzp - yz) * n2 + xpx];
                    target[(xp * n2 + yzp, x * n2 + yz)] = value;
                    target[(x * n2 + yz, xp * n2 + yzp)] = value;
                }
            }
        }
    }
    let k_minus = k_minus - &(&m_minus * e_act);
    let k_plus = k_plus - &(&m_plus * e_act);
    let virtual_space = ContractedSpace::new(&m_minus, &k_minus, threshold).context("PC-NEVPT2 Sr metric and Koopmans problem")?;
    let core_space = ContractedSpace::new(&m_plus, &k_plus, threshold).context("PC-NEVPT2 Si metric and Koopmans problem")?;

    let class = |space: &ContractedSpace, externals: &[usize], remove: bool| -> Result<ClassPair> {
        space.sum_class(externals
            .par_iter()
            .map(|&external| {
                let mut coefficients = vec![0.0; n3];
                for x in 0..n {
                    let ax = ctx.active[x];
                    for y in 0..n {
                        for z in 0..n {
                            let (ay, az) = (ctx.active[y], ctx.active[z]);
                            coefficients[x * n2 + y * n + z] =
                                if remove { ctx.eri(external, ax, ay, az) } else { ctx.eri(ax, external, ay, az) };
                        }
                    }
                    let one = if remove { ctx.h_prime(external, x) } else { ctx.fi[(ax, external)] };
                    for y in 0..n {
                        coefficients[x * n2 + y * n + y] += one / electrons;
                    }
                }
                let delta = if remove { ctx.eps[external] } else { -ctx.eps[external] };
                Ok(ClassPair {
                    pc: space.energy(&coefficients, delta)?,
                    sc: space.sc_energy(&coefficients, delta)?,
                    ..ClassPair::default()
                })
            }))
    };
    Ok(SingleExternalEnergies {
        virtual_energy: class(&virtual_space, &ctx.virtuals, true).context("PC-NEVPT2 Sr energy")?,
        core_energy: class(&core_space, &ctx.core, false).context("PC-NEVPT2 Si energy")?,
        functions: n3,
        dropped: [virtual_space.dropped, core_space.dropped],
    })
}
