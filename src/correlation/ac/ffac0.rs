//! ffAC0: phAC0 with its class-IIIa term replaced by the particle-particle one.
//!
//! # The method (JPCL 2024, 15, 12001, eq 21; JCTC 2026, 22, 912, eq 87)
//!
//! ```text
//! E_ffAC0 = E_phAC0 - E_ph(IIIa) + E_pp(IIIa)
//! ```
//!
//! Class IIIa collects the integrals `<va|oa> = (vo|aa)`. In phAC0 it is the
//! inactive-virtual x active-active sector block, which `ac0` already reports;
//! the (vo)(aa) ph response is the one held responsible for the poor phAC0
//! excitation energies. Its pp dual comes from the (va) attachment and (oa)
//! removal pp-ERPA modes and their first-order coupling.
//!
//! # pp class IIIa from factors (derived from JPCL SI eq S.2, checked against
//! the dense spin-orbital path `pp_dense`)
//!
//! At alpha = 0 the pp (va) and (oa) blocks are the extended-Koopmans matrices
//! of the ph Oa / Av blocks (`zero_coupling`), shifted differently:
//!
//! ```text
//! pp (va), virtual a:   M^EA + eps_a   (ph Oa: M^EA - eps_i)   omega_k = lambda^EA_k + eps_a > 0, z^T S z = +1
//! pp (oa), inactive i:  M^IP - eps_i   (ph Av: M^IP + eps_a)   omega_l = -(lambda^IP_l - eps_i) < 0, z^T S z = -1
//! ```
//!
//! so their eigenvectors `C^EA`, `C^IP` are taken from the ph zero-coupling
//! blocks, never recomputed. For a natural-orbital CAS reference the
//! first-order coupling between the pair `(a, t)` and the pair `(i, u)`, summed
//! over the two spin types (same / opposite spin of `a` and `t`) that survive
//! the direct integral `<at|iu>`, is
//!
//! ```text
//! A1_ai[t,u] = -n_u [2 (ai|tu) - (au|ti)] + 1/2 sum_xy (ay|xi) Gamma_tuyx
//!              - sum_xy (ai|xy) Gamma_tuyx + delta_tu (f_ai - 2 n_t F^I_ai)
//! ```
//!
//! (`Gamma` spin-summed, Behemoth convention; `n` per spin; `f = F^I + F^A`.
//! The Dyall `H0` is block diagonal by orbital subset, so it has no (va)-(oa)
//! coupling and `A1 = A[H]` here; for a converged single-state CASSCF
//! `f_ai = 0` and the Fock term is `2 n_t F^A_ai`.) With the metric-normalised
//! vectors (`z_t = c_t / sqrt(1 - n_t)` for (va), `c_u / sqrt(n_u)` for (oa)),
//!
//! ```text
//! E_pp(IIIa) = 2 sum_ai sum_kl (C^EA^T A~1_ai C^IP)_kl (C^EA^T T_ai C^IP)_kl / (omega_l - omega_k)
//! A~1_ai[t,u] = A1_ai[t,u] / sqrt((1 - n_t) n_u),   T_ai[t,u] = -sqrt((1 - n_t) n_u) (ai|tu)
//! ```
//!
//! (the 2: each spin type occurs twice, alpha and beta for `a`).
//!
//! # Cost
//!
//! Two GEMMs `(n_v n_o) x Q x n_act^2` for the integrals, two
//! `(n_v n_o) x n_act^2 x n_act^2` for the density contractions, then
//! `O(n_v n_o n_act^3)` -- negligible next to phAC0.

use std::time::Instant;

use anyhow::{ensure, Result};
use ndarray::parallel::prelude::*;
use ndarray::Array2;

use super::mo_factors::MoFactors;
use super::pair_space::{PairSpace, Sector};
use super::reference::AcReference;
use super::zero_coupling::{BlockModes, ZeroCoupling};
use crate::numeric::tensor_contractions::{row_major_matrix_product, row_major_matrix_product_left_transposed};

/// The class-IIIa replacement and its timing.
#[derive(Debug, Clone, Copy)]
pub struct PpReplacement {
    /// `E_pp(IIIa)`.
    pub pp_iiia: f64,
    /// EA / IP modes used (active orbitals kept by the ph screening).
    pub attachment_modes: usize,
    /// Smallest `|omega_- - omega_+|` (Eh). Positive two-electron attachment
    /// and removal costs keep it large; an excited-state reference can have a
    /// negative attachment energy and then a small denominator (intruder).
    pub smallest_denominator: f64,
    pub removal_modes: usize,
    pub seconds: f64,
}

/// The extended-Koopmans modes of one ph zero-coupling block family.
struct KoopmansModes {
    /// MO indices of the active orbitals in the block.
    actives: Vec<usize>,
    /// `lambda` (block eigenvalues with the inactive/virtual shift removed).
    lambda: Vec<f64>,
    /// Orthonormal eigenvectors (columns), rows in the order of `actives`.
    vectors: Array2<f64>,
}

/// EA modes from the first ph `Oa` block, IP modes from the first `Av` block.
fn koopmans_modes(reference: &AcReference, pairs: &PairSpace, zero: &ZeroCoupling, sector: Sector) -> Option<KoopmansModes> {
    let (orbital, (start, end)) = match sector {
        Sector::Oa => *pairs.inactive_blocks.first()?,
        Sector::Av => *pairs.virtual_blocks.first()?,
        _ => return None,
    };
    let block = zero.blocks.iter().find(|b| b.start() == start)?;
    let BlockModes::Dense { omega, u, .. } = block else { return None };
    let shift = reference.fock[(orbital, orbital)];
    let (actives, lambda): (Vec<usize>, Vec<f64>) = match sector {
        // ph Oa omega = lambda^EA - eps_i, pair.p is the active orbital
        Sector::Oa => (pairs.pairs[start..end].iter().map(|p| p.p).collect(), omega.iter().map(|w| w + shift).collect()),
        // ph Av omega = lambda^IP + eps_a, pair.q is the active orbital
        _ => (pairs.pairs[start..end].iter().map(|p| p.q).collect(), omega.iter().map(|w| w - shift).collect()),
    };
    debug_assert_eq!(end - start, u.nrows());
    Some(KoopmansModes { actives, lambda, vectors: u.clone() })
}

/// `Q x (pairs)` columns `L^Q_{l r}` of all-MO factors.
pub(super) fn gather(factors: &MoFactors, left: &[usize], right: &[usize]) -> Array2<f64> {
    let n = factors.right.len();
    let rank = factors.rank();
    let mut out = Array2::<f64>::zeros((rank, left.len() * right.len()));
    for (x, &l) in left.iter().enumerate() {
        for (y, &r) in right.iter().enumerate() {
            out.column_mut(x * right.len() + y).assign(&factors.values.column(l * n + r));
        }
    }
    out
}

/// `L^T R` for `Q x m` and `Q x k` factor matrices (threaded CBLAS).
pub(super) fn factor_product(left: &Array2<f64>, right: &Array2<f64>) -> Array2<f64> {
    let (rank, m) = left.dim();
    let k = right.ncols();
    let (l, r) = (left.as_standard_layout(), right.as_standard_layout());
    let mut out = vec![0.0; m * k];
    row_major_matrix_product_left_transposed(rank, m, k, l.as_slice().unwrap(), r.as_slice().unwrap(), &mut out);
    Array2::from_shape_vec((m, k), out).expect("product shape")
}

pub(super) fn product(left: &Array2<f64>, right: &Array2<f64>) -> Array2<f64> {
    let (m, inner) = left.dim();
    let k = right.ncols();
    let (l, r) = (left.as_standard_layout(), right.as_standard_layout());
    let mut out = vec![0.0; m * k];
    row_major_matrix_product(m, inner, k, l.as_slice().unwrap(), r.as_slice().unwrap(), &mut out);
    Array2::from_shape_vec((m, k), out).expect("product shape")
}

/// `E_pp(IIIa)` from the all-MO factors (`left = right = 0..n`) and the ph
/// zero-coupling modes (see the module notes).
pub fn pp_class_iiia(reference: &AcReference, pairs: &PairSpace, zero: &ZeroCoupling, factors: &MoFactors) -> Result<PpReplacement> {
    let start = Instant::now();
    let n = reference.number_of_orbitals();
    ensure!(factors.left.len() == n && factors.right.len() == n, "pp class IIIa needs the all-MO factors");
    let (Some(ea), Some(ip)) =
        (koopmans_modes(reference, pairs, zero, Sector::Oa), koopmans_modes(reference, pairs, zero, Sector::Av))
    else {
        // no inactive-active or no active-virtual pairs: no class IIIa
        return Ok(PpReplacement {
            pp_iiia: 0.0,
            attachment_modes: 0,
            removal_modes: 0,
            smallest_denominator: f64::INFINITY,
            seconds: start.elapsed().as_secs_f64(),
        });
    };
    let virtuals = &reference.virtual_orbitals;
    // Frozen core orbitals are not correlated (`PairSpace::frozen`).
    let correlated: Vec<usize> = reference.inactive.iter().copied().filter(|i| pairs.frozen.binary_search(i).is_err()).collect();
    let inactives = &correlated;
    let active = &reference.active;
    let (nv, no, na) = (virtuals.len(), inactives.len(), active.len());
    let occ = &reference.occupations;
    let position = |t: usize| active.iter().position(|&x| x == t).expect("active orbital");

    // (ai|xy) as [(a,i), (x,y)] and (ay|xi) as [(a,y), (x,i)], all active x, y.
    let l_ai = gather(factors, virtuals, inactives);
    let l_xy = gather(factors, active, active);
    let l_ay = gather(factors, virtuals, active);
    let l_xi = gather(factors, active, inactives);
    let coulomb = factor_product(&l_ai, &l_xy); // (ai|xy)
    let crossed = factor_product(&l_ay, &l_xi); // (ay|xi)
    drop((l_ai, l_xy, l_ay, l_xi));

    // Gamma_tuyx as [(y,x),(t,u)] and [(x,y),(t,u)] (active positions)
    let gamma = &reference.active_two_rdm;
    let mut gamma_yx = Array2::<f64>::zeros((na * na, na * na));
    let mut gamma_xy = Array2::<f64>::zeros((na * na, na * na));
    for t in 0..na {
        for u in 0..na {
            for y in 0..na {
                for x in 0..na {
                    let value = gamma[(t, u, y, x)];
                    gamma_yx[(y * na + x, t * na + u)] = value;
                    gamma_xy[(x * na + y, t * na + u)] = value;
                }
            }
        }
    }
    // crossed rearranged to [(a,i),(y,x)]
    let mut crossed_ai = Array2::<f64>::zeros((nv * no, na * na));
    for a in 0..nv {
        for i in 0..no {
            for y in 0..na {
                for x in 0..na {
                    crossed_ai[(a * no + i, y * na + x)] = crossed[(a * na + y, x * no + i)];
                }
            }
        }
    }
    // 1/2 sum_xy (ay|xi) Gamma_tuyx - sum_xy (ai|xy) Gamma_tuyx, as [(a,i),(t,u)]
    let mut density_terms = product(&crossed_ai, &gamma_yx);
    density_terms.mapv_inplace(|v| 0.5 * v);
    density_terms -= &product(&coulomb, &gamma_xy);

    let ea_pos: Vec<usize> = ea.actives.iter().map(|&t| position(t)).collect();
    let ip_pos: Vec<usize> = ip.actives.iter().map(|&u| position(u)).collect();
    let fock = &reference.fock;
    let inactive_fock = &reference.inactive_fock;

    let smallest_denominator = {
        let mut smallest = f64::INFINITY;
        for &a in virtuals.iter() {
            for &i in inactives.iter() {
                for &lk in &ea.lambda {
                    for &ll in &ip.lambda {
                        let d = (-(ll - fock[(i, i)])) - (lk + fock[(a, a)]);
                        smallest = smallest.min(d.abs());
                    }
                }
            }
        }
        smallest
    };
    let energy: f64 = (0..nv * no)
        .into_par_iter()
        .map(|ai| {
            let (a_pos, i_pos) = (ai / no, ai % no);
            let (a, i) = (virtuals[a_pos], inactives[i_pos]);
            let (ke, kl) = (ea.actives.len(), ip.actives.len());
            // A~1_ai and T_ai over t in EA, u in IP
            let mut coupling = Array2::<f64>::zeros((ke, kl));
            let mut trace = Array2::<f64>::zeros((ke, kl));
            for (x, (&t, &tp)) in ea.actives.iter().zip(&ea_pos).enumerate() {
                for (y, (&u, &up)) in ip.actives.iter().zip(&ip_pos).enumerate() {
                    let ai_tu = coulomb[(ai, tp * na + up)];
                    let au_ti = crossed[(a_pos * na + up, tp * no + i_pos)];
                    let mut value = -occ[u] * (2.0 * ai_tu - au_ti) + density_terms[(ai, tp * na + up)];
                    if t == u {
                        value += fock[(a, i)] - 2.0 * occ[t] * inactive_fock[(a, i)];
                    }
                    let (hole, particle) = (1.0 - occ[t], occ[u]);
                    coupling[(x, y)] = value / (hole * particle).sqrt();
                    trace[(x, y)] = -(hole * particle).sqrt() * ai_tu;
                }
            }
            let b = ea.vectors.t().dot(&coupling).dot(&ip.vectors);
            let c = ea.vectors.t().dot(&trace).dot(&ip.vectors);
            let mut sum = 0.0;
            for k in 0..ke {
                let omega_k = ea.lambda[k] + fock[(a, a)];
                for l in 0..kl {
                    let omega_l = -(ip.lambda[l] - fock[(i, i)]);
                    sum += b[(k, l)] * c[(k, l)] / (omega_l - omega_k);
                }
            }
            sum
        })
        .sum::<f64>()
        * 2.0;
    Ok(PpReplacement {
        pp_iiia: energy,
        attachment_modes: ea.lambda.len(),
        removal_modes: ip.lambda.len(),
        smallest_denominator,
        seconds: start.elapsed().as_secs_f64(),
    })
}
