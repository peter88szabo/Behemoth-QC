//! Super-CI orbital step, the OpenMolcas RASSCF scheme (pure SX, `NOQUne`).
//!
//! Ported from OpenMolcas `src/rasscf` (`sxctl.F90`, `sxham.F90`, `sigvec.F90`,
//! `covlp.F90`, `davcre.F90`; Roos 1980, Malmqvist). The CASSCF wavefunction
//! is extended by its singly excited Brillouin states `E^-_{pr}|0>` and the
//! lowest root of that "super-CI" is found; its coefficients, in intermediate
//! normalisation, are the rotation:
//!
//! ```text
//! kappa_{pr} = N_{pr} c_{pr} / c_0
//! ```
//!
//! The super-CI Hamiltonian is not the exact one: OpenMolcas builds it from
//! the combined Fock matrix `FP = F^I + F^A` and the densities only, so it
//! needs no integrals beyond what the gradient already made. For an
//! inactive-virtual rotation it reduces to the diagonal Newton step
//! `-g / [4 (FP_aa - FP_ii)]`; the gain over a diagonal step comes from the
//! coupling between rotations and from solving an eigenproblem instead of a
//! linear system -- the eigenvalue acts as an automatic level shift, so the
//! step cannot run away along a soft direction the way a Newton step can.
//!
//! # Rows and columns
//!
//! A rotation takes an electron from an "occupied" orbital `r` (inactive or
//! active) to an "external" one `p` (active or virtual). For CAS the allowed
//! pairs are inactive->active `(i,t)`, inactive->virtual `(i,a)` and
//! active->virtual `(t,a)`. With `F` the generalised Fock (first index
//! occupied), the Brillouin element is `BM_pr = F_rp - F_pr`, which is half
//! of Behemoth's `gradient[(p, r)] = 2 (F_rp - F_pr)`. The packed parameters
//! are ordered by orbital index, not by class, so each entry carries the sign
//! that maps one orientation onto the other.
//!
//! # Matrices (OpenMolcas `SXHAM`)
//!
//! ```text
//! DIA   2 delta_ij (inactive), gamma_tu (active)              occ x occ
//! F1    FP[occ, occ]        F2  FP[ext, ext]
//! DF_tq sum_u gamma_tu FP_uq
//! G     G_ij = -2 FP_ij,  G_ti = G_it = -DF_ti,
//!       G_tu = sum_vx (Gamma_tuvx - gamma_tu gamma_vx) FP_vx      occ x occ
//! Hh    Hh_ut = G_tu + DF_tu + DF_ut,  Hh_at = Hh_ta = DF_ta,  Hh_ab = 0
//! sigma(C) = G C - C Hh + DIA C F2 + [F1 C_act gamma  in the active columns]
//! S(C)     = DIA C (virtual columns),  2 C - C gamma (inactive->active)
//! N_pr     1/sqrt(2 - gamma_tt), 1/sqrt 2, 1/sqrt(gamma_tt)
//! ```
//!
//! `Gamma` is in Behemoth's (Helgaker) normalisation, `E = (1/2) sum Gamma (pq|rs)`,
//! which is OpenMolcas's `2P`. The diagonal is shifted so its lowest entry is
//! at least [`LEVEL_SHIFT`] (`LVSHFT`), a damping [`DAMPING`] (`SXDAMP`) is
//! added to every rotation, and the overlap gets `1e-6` on its rotation block,
//! all as in OpenMolcas.

use std::collections::HashMap;

use anyhow::{ensure, Result};
use ndarray::{s, Array2};

use super::orbital_subspace::small_eigh;
use super::rotation_space::{dot, norm};
use super::second_order_step::{
    AcceptancePolicy, HessianProduct, Proposal, SecondOrderStep, StepContext, StepRequest,
};

/// OpenMolcas `LVSHFT`.
pub const LEVEL_SHIFT: f64 = 0.5;
/// OpenMolcas `SXDAMP`.
pub const DAMPING: f64 = 2.0e-4;
/// OpenMolcas COVLP's shift of the rotation overlaps.
const OVERLAP_SHIFT: f64 = 1.0e-6;
/// OpenMolcas `THRQ`.
const RESIDUAL_THRESHOLD: f64 = 1.0e-7;
const MAX_DAVIDSON: usize = 100;

/// One allowed rotation `r -> p`.
struct Entry {
    row: usize,
    column: usize,
    packed: usize,
    /// `+1` if the packed pair is `(p, r)`, `-1` if it is `(r, p)`.
    sign: f64,
    norm: f64,
    /// Normalised Brillouin element `N_pr BM_pr`.
    brillouin: f64,
    diagonal: f64,
}

/// The super-CI problem at one set of orbitals.
pub struct SuperCiProblem {
    n_inactive: usize,
    n_active: usize,
    n_occupied: usize,
    n_external: usize,
    g_matrix: Array2<f64>,
    h_hat: Array2<f64>,
    dia: Array2<f64>,
    f1: Array2<f64>,
    f2: Array2<f64>,
    gamma: Array2<f64>,
    entries: Vec<Entry>,
    shift: f64,
    dimension: usize,
}

impl SuperCiProblem {
    pub fn new(context: &StepContext, gradient: &[f64]) -> Result<Self> {
        let fp = context.combined_fock;
        let n_mo = fp.nrows();
        let inactive = context.inactive;
        let active = context.active;
        let (n_i, n_a) = (inactive.len(), active.len());
        let mut is_occupied = vec![false; n_mo];
        for &o in inactive.iter().chain(active) {
            is_occupied[o] = true;
        }
        let virtual_orbitals: Vec<usize> = (0..n_mo).filter(|o| !is_occupied[*o]).collect();
        let rows: Vec<usize> = inactive.iter().chain(active).copied().collect();
        let columns: Vec<usize> = active.iter().chain(&virtual_orbitals).copied().collect();
        let (n_occ, n_ext) = (rows.len(), columns.len());
        let gamma = context.rdms.one_particle.clone();
        let two = &context.rdms.two_particle;

        // DF_tq = sum_u gamma_tu FP_uq, over all q.
        let mut df = Array2::<f64>::zeros((n_a, n_mo));
        for t in 0..n_a {
            for q in 0..n_mo {
                df[(t, q)] = (0..n_a).map(|u| gamma[(t, u)] * fp[(active[u], q)]).sum();
            }
        }
        let mut dia = Array2::<f64>::zeros((n_occ, n_occ));
        for i in 0..n_i {
            dia[(i, i)] = 2.0;
        }
        dia.slice_mut(s![n_i.., n_i..]).assign(&gamma);
        let f1 = Array2::from_shape_fn((n_occ, n_occ), |(a, b)| fp[(rows[a], rows[b])]);
        let f2 = Array2::from_shape_fn((n_ext, n_ext), |(a, b)| fp[(columns[a], columns[b])]);

        let mut g_matrix = Array2::<f64>::zeros((n_occ, n_occ));
        for i in 0..n_i {
            for j in 0..n_i {
                g_matrix[(i, j)] = -2.0 * fp[(inactive[i], inactive[j])];
            }
        }
        for t in 0..n_a {
            for i in 0..n_i {
                let value = -df[(t, inactive[i])];
                g_matrix[(n_i + t, i)] = value;
                g_matrix[(i, n_i + t)] = value;
            }
        }
        for t in 0..n_a {
            for u in 0..n_a {
                let mut value = 0.0;
                for v in 0..n_a {
                    for x in 0..n_a {
                        value += (two[(t, u, v, x)] - gamma[(t, u)] * gamma[(v, x)])
                            * fp[(active[v], active[x])];
                    }
                }
                g_matrix[(n_i + t, n_i + u)] = value;
            }
        }
        let mut h_hat = Array2::<f64>::zeros((n_ext, n_ext));
        for u in 0..n_a {
            for t in 0..n_a {
                h_hat[(u, t)] =
                    g_matrix[(n_i + t, n_i + u)] + df[(t, active[u])] + df[(u, active[t])];
            }
        }
        for t in 0..n_a {
            for a in 0..virtual_orbitals.len() {
                let value = df[(t, virtual_orbitals[a])];
                h_hat[(n_a + a, t)] = value;
                h_hat[(t, n_a + a)] = value;
            }
        }

        let lookup: HashMap<(usize, usize), usize> = context
            .space
            .pairs
            .iter()
            .enumerate()
            .map(|(k, &pair)| (pair, k))
            .collect();
        let mut entries = Vec::new();
        for row in 0..n_occ {
            for column in 0..n_ext {
                let row_active = row >= n_i;
                let column_active = column < n_a;
                if row_active && column_active {
                    continue; // active-active: redundant in CAS
                }
                let norm_squared = match (row_active, column_active) {
                    (false, true) => 2.0 - gamma[(column, column)],
                    (false, false) => 2.0,
                    (true, false) => gamma[(row - n_i, row - n_i)],
                    (true, true) => unreachable!(),
                };
                if norm_squared < 1.0e-12 {
                    continue;
                }
                let (r, p) = (rows[row], columns[column]);
                let (pair, sign) = if p > r { ((p, r), 1.0) } else { ((r, p), -1.0) };
                let Some(&packed) = lookup.get(&pair) else {
                    continue;
                };
                let norm = 1.0 / norm_squared.sqrt();
                let brillouin = norm * 0.5 * sign * gradient[packed];
                let d_pp = if column_active { gamma[(column, column)] } else { 0.0 };
                let diagonal = (g_matrix[(row, row)] - h_hat[(column, column)]
                    + dia[(row, row)] * f2[(column, column)]
                    + d_pp * f1[(row, row)])
                    * norm
                    * norm;
                entries.push(Entry { row, column, packed, sign, norm, brillouin, diagonal });
            }
        }
        ensure!(!entries.is_empty(), "super-CI: no allowed rotations");
        let lowest = entries.iter().map(|e| e.diagonal).fold(f64::INFINITY, f64::min);
        let shift = (LEVEL_SHIFT - lowest).max(0.0);
        let dimension = context.space.dimension();
        Ok(Self {
            n_inactive: n_i,
            n_active: n_a,
            n_occupied: n_occ,
            n_external: n_ext,
            g_matrix,
            h_hat,
            dia,
            f1,
            f2,
            gamma,
            entries,
            shift,
            dimension,
        })
    }

    /// Un-normalised coefficient matrix `C_rp = N_pr c_pr`.
    fn coefficient_matrix(&self, vector: &[f64]) -> Array2<f64> {
        let mut c = Array2::<f64>::zeros((self.n_occupied, self.n_external));
        for (k, entry) in self.entries.iter().enumerate() {
            c[(entry.row, entry.column)] = entry.norm * vector[k + 1];
        }
        c
    }

    /// `H~ v` over `(c_0, c_pr)`.
    fn apply_hamiltonian(&self, vector: &[f64]) -> Vec<f64> {
        let c = self.coefficient_matrix(vector);
        let mut sigma = self.g_matrix.dot(&c) - c.dot(&self.h_hat) + self.dia.dot(&c).dot(&self.f2);
        let active_columns = self
            .f1
            .dot(&c.slice(s![.., ..self.n_active]))
            .dot(&self.gamma);
        let mut left = sigma.slice_mut(s![.., ..self.n_active]);
        left += &active_columns;
        let mut out = vec![0.0; vector.len()];
        for (k, entry) in self.entries.iter().enumerate() {
            let (r, p) = (entry.row, entry.column);
            out[k + 1] = entry.norm * (sigma[(r, p)] + DAMPING * c[(r, p)])
                + vector[0] * entry.brillouin
                + self.shift * vector[k + 1];
            out[0] += entry.brillouin * vector[k + 1];
        }
        out
    }

    /// `S~ v`: reference block 1, rotations as OpenMolcas COVLP.
    fn apply_overlap(&self, vector: &[f64]) -> Vec<f64> {
        let c = self.coefficient_matrix(vector);
        let n_a = self.n_active;
        let virtual_part = self.dia.dot(&c.slice(s![.., n_a..]));
        let inactive_active = c.slice(s![..self.n_inactive, ..n_a]).dot(&self.gamma);
        let mut out = vec![0.0; vector.len()];
        out[0] = vector[0];
        for (k, entry) in self.entries.iter().enumerate() {
            let (r, p) = (entry.row, entry.column);
            let value = if p >= n_a {
                virtual_part[(r, p - n_a)]
            } else {
                2.0 * c[(r, p)] - inactive_active[(r, p)]
            };
            out[k + 1] = entry.norm * value + OVERLAP_SHIFT * vector[k + 1];
        }
        out
    }

    /// Lowest root by generalised Davidson (OpenMolcas `DAVCRE`), returned as
    /// the packed step in Behemoth's orientation, plus the SX eigenvalue.
    pub fn solve(&self) -> Result<(Vec<f64>, f64)> {
        let n = self.entries.len() + 1;
        let mut basis: Vec<Vec<f64>> = Vec::new();
        let mut h_basis: Vec<Vec<f64>> = Vec::new();
        let mut s_basis: Vec<Vec<f64>> = Vec::new();
        let mut start = vec![0.0; n];
        start[0] = 1.0;
        let mut candidate = start;
        let mut result = (vec![0.0; n], 0.0);
        for _ in 0..MAX_DAVIDSON {
            // S-orthonormalise the candidate against the basis, twice.
            for _ in 0..2 {
                let s_candidate = self.apply_overlap(&candidate);
                for b in &basis {
                    let overlap = dot(b, &s_candidate);
                    for (target, value) in candidate.iter_mut().zip(b) {
                        *target -= overlap * value;
                    }
                }
            }
            let s_candidate = self.apply_overlap(&candidate);
            let length = dot(&candidate, &s_candidate).max(0.0).sqrt();
            if length < 1.0e-8 {
                break;
            }
            for value in &mut candidate {
                *value /= length;
            }
            h_basis.push(self.apply_hamiltonian(&candidate));
            s_basis.push(self.apply_overlap(&candidate));
            basis.push(candidate.clone());

            let m = basis.len();
            let reduced = Array2::from_shape_fn((m, m), |(i, j)| {
                0.5 * (dot(&basis[i], &h_basis[j]) + dot(&basis[j], &h_basis[i]))
            });
            let (values, vectors) = small_eigh(&reduced)?;
            let energy = values[0];
            let mut x = vec![0.0; n];
            let mut hx = vec![0.0; n];
            let mut sx = vec![0.0; n];
            for k in 0..m {
                let y = vectors[(k, 0)];
                for i in 0..n {
                    x[i] += y * basis[k][i];
                    hx[i] += y * h_basis[k][i];
                    sx[i] += y * s_basis[k][i];
                }
            }
            let residual: Vec<f64> = hx.iter().zip(&sx).map(|(h, s)| h - energy * s).collect();
            result = (x, energy);
            if norm(&residual) < RESIDUAL_THRESHOLD {
                break;
            }
            candidate = residual
                .iter()
                .enumerate()
                .map(|(i, q)| {
                    let diagonal = if i == 0 { 0.0 } else { self.entries[i - 1].diagonal + self.shift };
                    let denominator = energy - diagonal;
                    if denominator.abs() < 1.0e-6 { *q } else { q / denominator }
                })
                .collect();
        }
        let (x, energy) = result;
        ensure!(x[0].abs() > 1.0e-3, "super-CI root has no reference component ({:.2e})", x[0]);
        let mut step = vec![0.0; self.dimension];
        for (k, entry) in self.entries.iter().enumerate() {
            step[entry.packed] = entry.sign * entry.norm * x[k + 1] / x[0];
        }
        Ok((step, energy))
    }
}

/// Pure super-CI: every step accepted, no quasi-Newton correction.
pub struct SuperCi;

impl SuperCi {
    pub fn new() -> Self {
        Self
    }
}

impl Default for SuperCi {
    fn default() -> Self {
        Self::new()
    }
}

impl SecondOrderStep for SuperCi {
    fn propose(
        &mut self,
        request: &StepRequest,
        _hessian: &mut HessianProduct,
    ) -> Result<Proposal> {
        let (step, _) = SuperCiProblem::new(&request.context, request.gradient)?.solve()?;
        Ok(Proposal {
            gradient_along_step: dot(request.gradient, &step),
            curvature_along_step: 0.0,
            on_boundary: false,
            step,
            policy: AcceptancePolicy::Unconditional,
        })
    }

    fn name(&self) -> &'static str {
        "super-CI"
    }
}
