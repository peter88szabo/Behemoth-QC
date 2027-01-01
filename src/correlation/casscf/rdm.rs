//! Active-space reduced density matrices from CI vectors.
//!
//! ```text
//! gamma_pq   = sum_IJ c_I c_J <I| E_pq |J>
//! Gamma_pqrs = sum_IJ c_I c_J <I| E_pq E_rs - delta_qr E_ps |J>
//! ```
//!
//! with `E_pq = sum_sigma a^dagger_{p sigma} a_{q sigma}` the spin-summed
//! excitation operator.
//!
//! # One intermediate vector at a time
//!
//! The textbook implementation stores `E_rs|c>` for every `(r,s)` and then
//! forms `Gamma_pqrs = <t^qp | t^rs>`. That is `N_act^2 * N_det` doubles --
//! 1.3 GB at CAS(12,12), 18 GB at CAS(14,14). Since the reason for adopting the
//! van Lenthe-Pulay eigensolver is to reach *larger* active spaces, holding
//! that array would put the ceiling straight back where it was.
//!
//! So only one intermediate is live at a time:
//!
//! ```text
//! for each (r,s):
//!     t = E_rs |c>                              one pass, O(N_exc)
//!     accumulate G_pq = <c| E_pq |t>            one further pass
//!     Gamma[p][q][r][s] = G_pq
//! ```
//!
//! Memory is `O(N_det)` regardless of `N_act`, the cost is
//! `O(N_act^2 * N_exc)`, and the outer pair loop is independent across pairs.
//!
//! Excitations are tabulated **per spin string**, not per determinant. A
//! determinant-keyed table would cost `N_exc * 8` bytes -- about 340 MB at
//! CAS(12,12) -- but `E_pq` touches one spin channel at a time and the
//! determinant index factorises as `alpha * n_beta + beta`, so the table only
//! has to cover the strings. That is `n_strings * n_elec * n_orb` entries, a
//! few hundred for CAS(6,6), and it replaces a hash lookup per excitation with
//! an array index. Doing it the other way first cost 57 s on N2/STO-3G
//! CAS(6,6) where the whole calculation should take under a second.
//!
//! # The 2-RDM is not the memory problem
//!
//! `Gamma` itself is `N_act^4` -- 65 536 doubles at CAS(16,16). It is worth
//! saying because it is the first thing assumed to be the bottleneck. The CI
//! vector is.
//!
//! # Weighted states
//!
//! The builder takes a *list* of weighted states rather than one vector, so
//! state-averaged CASSCF needs no change here: it is the same contraction with
//! more than one term. Ground-state CASSCF is the one-element case with weight
//! one. Retrofitting this later would mean reworking the module that is
//! hardest to get right.

use anyhow::{bail, ensure, Result};
use ndarray::{Array2, Array4};
use rayon::prelude::*;

use super::strings::ExcitationTable;
use crate::correlation::xtb_correlation_methods::casci::determinant::Determinant;

/// One CI root and the weight it carries in the averaged density.
#[derive(Debug, Clone, Copy)]
pub struct WeightedState<'a> {
    pub ci_vector: &'a [f64],
    pub weight: f64,
}

/// The active-space one- and two-particle density matrices.
#[derive(Debug, Clone)]
pub struct ActiveSpaceRdms {
    /// `gamma_pq`, spin-summed.
    pub one_particle: Array2<f64>,
    /// `Gamma_pqrs`, spin-summed, in the convention where
    /// `E = sum_pq h_pq gamma_pq + (1/2) sum_pqrs (pq|rs) Gamma_pqrs`
    /// and `sum_pq Gamma_ppqq = N(N-1)`.
    pub two_particle: Array4<f64>,
    pub n_orbitals: usize,
}

impl ActiveSpaceRdms {
    /// Electrons implied by the one-particle density.
    pub fn electron_count(&self) -> f64 {
        (0..self.n_orbitals).map(|p| self.one_particle[(p, p)]).sum()
    }
}

/// `t = E_rs |c>` using the addressing tables.
///
/// `E_pq` touches one spin channel at a time, and the phase of a beta
/// excitation picks up the same factor of `(-1)^n_alpha` twice -- once
/// annihilating and once creating -- so it cancels. That is what lets the two
/// channels be tabulated independently.
pub(crate) fn apply_single_excitation(
    coefficients: &[f64],
    alpha: &ExcitationTable,
    beta: &ExcitationTable,
    r: usize,
    s: usize,
    target: &mut [f64],
) {
    // The per-pair lists hold exactly the excitations carrying (r, s), in the
    // same order a scan of `rows` would find them; scanning every row for
    // each of the n^2 pairs made the density build at CAS(12,12) take 10 s
    // per evaluation.
    let n_beta = beta.len();
    target.iter_mut().for_each(|value| *value = 0.0);
    for &(from, to, phase) in alpha.pair(r, s) {
        let phase = phase as f64;
        let from = from as usize * n_beta;
        let to = to as usize * n_beta;
        for b in 0..n_beta {
            target[to + b] += phase * coefficients[from + b];
        }
    }
    for &(from, to, phase) in beta.pair(r, s) {
        let phase = phase as f64;
        for a in 0..alpha.len() {
            target[a * n_beta + to as usize] += phase * coefficients[a * n_beta + from as usize];
        }
    }
}

/// `G_pq = <c| E_pq |t>` for all `p, q` in one pass over the tables.
pub(crate) fn accumulate_transition(
    left: &[f64],
    right: &[f64],
    alpha: &ExcitationTable,
    beta: &ExcitationTable,
    weight: f64,
    out: &mut Array2<f64>,
) {
    let n_beta = beta.len();
    for (a, row) in alpha.rows.iter().enumerate() {
        for excitation in row {
            let phase = weight * excitation.phase as f64;
            let from = a * n_beta;
            let to = excitation.target as usize * n_beta;
            let mut sum = 0.0;
            for b in 0..n_beta {
                sum += left[to + b] * right[from + b];
            }
            out[(excitation.p as usize, excitation.q as usize)] += phase * sum;
        }
    }
    for (b, row) in beta.rows.iter().enumerate() {
        for excitation in row {
            let phase = weight * excitation.phase as f64;
            let mut sum = 0.0;
            for a in 0..alpha.len() {
                sum += left[a * n_beta + excitation.target as usize] * right[a * n_beta + b];
            }
            out[(excitation.p as usize, excitation.q as usize)] += phase * sum;
        }
    }
}

/// Spin-summed one- and two-particle densities for a set of weighted states.
///
/// Takes the determinant-blocked builder ([`super::rdm_blocked`]): at
/// CAS(12,12) 0.43 s against 1.19 s for the one-GEMM builder
/// ([`super::rdm_gemm`], which holds `n^2 x N_det`, 1 GB there) and no
/// full-length arrays. The table-scanning builder below is kept for the
/// cases outside the blocked builder's conditions.
pub fn reduced_density_matrices(
    states: &[WeightedState],
    determinants: &[Determinant],
    n_orbitals: usize,
) -> Result<ActiveSpaceRdms> {
    let weight_sum: f64 = states.iter().map(|state| state.weight).sum();
    if !states.is_empty() && (weight_sum - 1.0).abs() <= 1.0e-10 && n_orbitals > 0 {
        return super::rdm_blocked::reduced_density_matrices_blocked(states, determinants, n_orbitals);
    }
    reduced_density_matrices_scan(states, determinants, n_orbitals)
}

/// The table-scanning builder: one `E_rs|Psi>` at a time, contracted by a pass
/// over the excitation table. No `n^2 x N_det` memory.
pub fn reduced_density_matrices_scan(
    states: &[WeightedState],
    determinants: &[Determinant],
    n_orbitals: usize,
) -> Result<ActiveSpaceRdms> {
    ensure!(!states.is_empty(), "CASSCF density needs at least one state");
    ensure!(n_orbitals > 0, "active space has no orbitals");
    let n_det = determinants.len();
    for state in states {
        ensure!(
            state.ci_vector.len() == n_det,
            "CI vector has {} entries but there are {n_det} determinants",
            state.ci_vector.len()
        );
    }
    let weight_sum: f64 = states.iter().map(|state| state.weight).sum();
    if (weight_sum - 1.0).abs() > 1.0e-10 {
        bail!("state weights sum to {weight_sum}, not 1");
    }

    // Electron counts come from the determinant list rather than being passed
    // in, so the tables cannot disagree with the CI vector they index.
    let first = determinants
        .first()
        .ok_or_else(|| anyhow::anyhow!("no determinants"))?;
    let n_alpha = first.alpha_bits.count_ones() as usize;
    let n_beta_electrons = first.beta_bits.count_ones() as usize;
    let alpha = ExcitationTable::build(n_orbitals, n_alpha)?;
    let beta = ExcitationTable::build(n_orbitals, n_beta_electrons)?;
    ensure!(
        alpha.len() * beta.len() == n_det,
        "determinant list has {n_det} entries but the strings imply {}",
        alpha.len() * beta.len()
    );

    let mut one_particle = Array2::<f64>::zeros((n_orbitals, n_orbitals));
    for state in states {
        accumulate_transition(
            state.ci_vector,
            state.ci_vector,
            &alpha,
            &beta,
            state.weight,
            &mut one_particle,
        );
    }

    let pairs: Vec<(usize, usize)> = (0..n_orbitals)
        .flat_map(|r| (0..n_orbitals).map(move |s| (r, s)))
        .collect();
    let blocks: Vec<((usize, usize), Array2<f64>)> = pairs
        .par_iter()
        .map(|&(r, s)| {
            let mut block = Array2::<f64>::zeros((n_orbitals, n_orbitals));
            let mut intermediate = vec![0.0f64; n_det];
            for state in states {
                apply_single_excitation(
                    state.ci_vector,
                    &alpha,
                    &beta,
                    r,
                    s,
                    &mut intermediate,
                );
                accumulate_transition(
                    state.ci_vector,
                    &intermediate,
                    &alpha,
                    &beta,
                    state.weight,
                    &mut block,
                );
            }
            ((r, s), block)
        })
        .collect();

    let mut two_particle = Array4::<f64>::zeros((n_orbitals, n_orbitals, n_orbitals, n_orbitals));
    for ((r, s), block) in blocks {
        for p in 0..n_orbitals {
            for q in 0..n_orbitals {
                two_particle[(p, q, r, s)] = block[(p, q)];
            }
        }
    }
    // The delta_qr E_ps term of e_pqrs = E_pq E_rs - delta_qr E_ps.
    for p in 0..n_orbitals {
        for q in 0..n_orbitals {
            for s in 0..n_orbitals {
                two_particle[(p, q, q, s)] -= one_particle[(p, s)];
            }
        }
    }

    Ok(ActiveSpaceRdms {
        one_particle,
        two_particle,
        n_orbitals,
    })
}
