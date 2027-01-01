//! Start vectors for the CI Davidson solver from an explicit P-space
//! Hamiltonian.
//!
//! # Why
//!
//! Davidson started from unit vectors on the lowest diagonal elements can
//! only reach roots that overlap the start space: its corrections
//! `(D - theta)^-1 r` never leave the symmetry sectors the start vectors span
//! (`H` and the diagonal preconditioner both conserve spatial symmetry). Water
//! STO-3G CAS(4,4), doublet: from the default 8 start vectors two of the four
//! lowest doublets are skipped, in determinants and CSFs alike
//!.
//!
//! # What
//!
//! The P space is a set of whole spatial configurations with the lowest
//! configuration-averaged diagonal, grown until it holds `target` functions
//! (CSFs of the requested spin, or determinants) and then extended by every
//! configuration degenerate with the last one, so a degenerate set is never
//! cut in half. `H` is built explicitly there (Slater-Condon rules between
//! determinants, transformed to CSFs per configuration pair) and
//! diagonalised; its lowest eigenvectors are the start vectors. Low-lying
//! roots of every symmetry are dominated by low-diagonal configurations, so
//! they are all represented; when the whole CI space fits, the start vectors
//! are the exact roots.
//!
//! This is OpenMolcas RASSCF's start (`CStart`/`ExplH2`, explicit Hamiltonian
//! over the `NSEL = 200` lowest CSFs) and PySCF's `pspace` (400 lowest
//! determinants, exact when the space fits; its start vectors are then still
//! unit vectors plus 1e-5 noise). Both codes also use point-group symmetry,
//! which Behemoth's CI does not, so the start must carry every symmetry by
//! itself. [`super::ci_root_probe`] checks afterwards that nothing was missed.
//!
//! # Slater-Condon in Behemoth's convention
//!
//! A determinant is `prod_{p in a} a+_{p alpha} prod_{q in b} a+_{q beta}|0>`
//! (alpha creators first, each string ascending). A spin-conserving
//! excitation is an even operator, so its phase comes from its own string
//! alone: `a+_p a_i` on a string gives `(-1)^(occupied orbitals strictly
//! between i and p)`. With `J = (a+_q a_j)(a+_p a_i) I` built step by step,
//!
//! ```text
//! single i -> p (spin s):  phase [h_pi + sum_{k in I_s, k != i} ((pi|kk) - (pk|ki)) + sum_{k in I_s'} (pi|kk)]
//! double, same spin:       phase_1 phase_2 [(pi|qj) - (pj|qi)]
//! double, opposite spins:  phase_alpha phase_beta (pi|qj)
//! ```
//!
//! The tests compare every element with the sigma build applied to unit
//! vectors.

use std::time::Instant;

use anyhow::{ensure, Result};
use ndarray::{Array1, Array2};
use rayon::prelude::*;

use super::csf_basis::{determinant_strings, CsfBasis};
use crate::correlation::xtb_correlation_methods::casci::ActiveSpaceIntegrals;
use crate::numeric::linalg::{Backend, LinAlg};

/// Default P-space size: PySCF's 400 (OpenMolcas: 200 CSFs).
pub const DEFAULT_PSPACE: usize = 400;

/// The missed-root probe ([`super::ci_root_probe`]) looks at a P space this
/// many times larger than the start's, so it sees configurations the start
/// did not use.
pub const PROBE_PSPACE_FACTOR: usize = 4;

/// Two diagonal values closer than this are treated as degenerate when the
/// P space is cut.
const DEGENERATE: f64 = 1.0e-8;

/// What the P-space start did.
#[derive(Debug, Clone, Copy, Default)]
pub struct PSpaceInfo {
    /// Functions in the P space (CSFs or determinants).
    pub dimension: usize,
    pub configurations: usize,
    /// The P space is the whole CI space: the start vectors are exact roots.
    pub complete: bool,
    pub seconds: f64,
}

/// `(-1)^(occupied orbitals of string strictly between i and p)`: the phase of
/// `a+_p a_i` on `string` (`i` occupied, `p` empty or `p = i`).
fn single_phase(string: u64, i: usize, p: usize) -> f64 {
    let (low, high) = if i < p { (i, p) } else { (p, i) };
    if high <= low + 1 {
        return 1.0;
    }
    let between = ((1_u64 << high) - 1) & !((1_u64 << (low + 1)) - 1);
    if (string & between).count_ones() % 2 == 0 {
        1.0
    } else {
        -1.0
    }
}

fn orbitals(bits: u64) -> impl Iterator<Item = usize> {
    let mut remaining = bits;
    std::iter::from_fn(move || {
        if remaining == 0 {
            return None;
        }
        let p = remaining.trailing_zeros() as usize;
        remaining &= remaining - 1;
        Some(p)
    })
}

/// `<J|H|I>` for determinants `left = J`, `right = I` given as
/// `(alpha, beta)` strings; the diagonal includes the core energy.
pub fn determinant_element(integrals: &ActiveSpaceIntegrals, left: (u64, u64), right: (u64, u64)) -> f64 {
    let h = &integrals.one_body;
    let g = &integrals.two_body;
    let ((ja, jb), (ia, ib)) = (left, right);
    let alpha_changes = (ia ^ ja).count_ones() / 2;
    let beta_changes = (ib ^ jb).count_ones() / 2;
    let single = |from: u64, to: u64, other: u64| -> f64 {
        let i = (from & !to).trailing_zeros() as usize;
        let p = (to & !from).trailing_zeros() as usize;
        let mut value = h[(p, i)];
        for k in orbitals(from) {
            if k != i {
                value += g[(p, i, k, k)] - g[(p, k, k, i)];
            }
        }
        for k in orbitals(other) {
            value += g[(p, i, k, k)];
        }
        single_phase(from, i, p) * value
    };
    let double_same = |from: u64, to: u64| -> f64 {
        let mut holes = orbitals(from & !to);
        let mut particles = orbitals(to & !from);
        let (i, j) = (holes.next().unwrap(), holes.next().unwrap());
        let (p, q) = (particles.next().unwrap(), particles.next().unwrap());
        let first = single_phase(from, i, p);
        let middle = from ^ (1_u64 << i) ^ (1_u64 << p);
        let second = single_phase(middle, j, q);
        first * second * (g[(p, i, q, j)] - g[(p, j, q, i)])
    };
    match (alpha_changes, beta_changes) {
        (0, 0) => diagonal_element(integrals, ia, ib),
        (1, 0) => single(ia, ja, ib),
        (0, 1) => single(ib, jb, ia),
        (2, 0) => double_same(ia, ja),
        (0, 2) => double_same(ib, jb),
        (1, 1) => {
            let (i, p) = ((ia & !ja).trailing_zeros() as usize, (ja & !ia).trailing_zeros() as usize);
            let (j, q) = ((ib & !jb).trailing_zeros() as usize, (jb & !ib).trailing_zeros() as usize);
            single_phase(ia, i, p) * single_phase(ib, j, q) * g[(p, i, q, j)]
        }
        _ => 0.0,
    }
}

/// `<I|H|I>` (same formula as the CI's own diagonal).
fn diagonal_element(integrals: &ActiveSpaceIntegrals, alpha: u64, beta: u64) -> f64 {
    let h = &integrals.one_body;
    let g = &integrals.two_body;
    let same_spin = |bits: u64| -> f64 {
        let mut value = 0.0;
        for p in orbitals(bits) {
            value += h[(p, p)];
            for q in orbitals(bits) {
                value += 0.5 * (g[(p, p, q, q)] - g[(p, q, q, p)]);
            }
        }
        value
    };
    let mut value = integrals.core_energy + same_spin(alpha) + same_spin(beta);
    for p in orbitals(alpha) {
        for q in orbitals(beta) {
            value += g[(p, p, q, q)];
        }
    }
    value
}

/// Spatial excitation level between two configurations `(doubly, open)`:
/// electrons that must move from one to reach the other.
fn excitation_level(left: (u64, u64), right: (u64, u64)) -> u32 {
    let occupation = |(doubly, open): (u64, u64), p: usize| -> u32 {
        2 * ((doubly >> p) & 1) as u32 + ((open >> p) & 1) as u32
    };
    (0..64)
        .filter(|&p| ((left.0 | left.1 | right.0 | right.1) >> p) & 1 == 1)
        .map(|p| occupation(left, p).saturating_sub(occupation(right, p)))
        .sum()
}

/// The configurations of `basis` with the lowest averaged determinant
/// diagonal, until `size(c)` sums to `target`, plus the configurations
/// degenerate with the last one.
fn select_configurations(basis: &CsfBasis, diagonal: &Array1<f64>, target: usize, size: impl Fn(usize) -> usize) -> Vec<usize> {
    let mut averaged: Vec<(f64, usize)> = (0..basis.n_configurations)
        .map(|c| {
            let members = basis.configuration_members(c);
            let sum: f64 = members.iter().map(|&d| diagonal[d as usize]).sum();
            (sum / members.len() as f64, c)
        })
        .collect();
    averaged.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
    let mut chosen = Vec::new();
    let mut total = 0;
    let mut last = f64::NEG_INFINITY;
    for &(value, c) in &averaged {
        if total >= target && value > last + DEGENERATE {
            break;
        }
        chosen.push(c);
        total += size(c);
        last = value;
    }
    chosen
}

/// `(doubly, open)` and the `(alpha, beta)` strings of every member of a
/// configuration.
struct ConfigurationStrings {
    key: (u64, u64),
    members: Vec<(u64, u64)>,
}

fn configuration_strings(basis: &CsfBasis, c: usize, alpha: &[u64], beta: &[u64]) -> ConfigurationStrings {
    let n_beta = beta.len();
    let members: Vec<(u64, u64)> = basis
        .configuration_members(c)
        .iter()
        .map(|&d| (alpha[d as usize / n_beta], beta[d as usize % n_beta]))
        .collect();
    let (a, b) = members[0];
    ConfigurationStrings { key: (a & b, a ^ b), members }
}

/// An explicit Hamiltonian over a P space of CSFs or determinants.
#[derive(Debug, Clone)]
pub struct PSpaceHamiltonian {
    /// Index of P function `k` in the full CI basis (CSF or determinant).
    pub indices: Vec<usize>,
    /// `H` between the P functions, including the core energy.
    pub hamiltonian: Array2<f64>,
    /// Dimension of the full CI basis.
    pub full_dimension: usize,
    pub info: PSpaceInfo,
}

impl PSpaceHamiltonian {
    /// Eigenvalues (ascending) and eigenvectors (columns) of `H_PP`.
    pub fn eigensystem(&self) -> Result<(Array1<f64>, Array2<f64>)> {
        LinAlg::new(Backend::Auto)?.eigh(&self.hamiltonian)
    }

    /// The lowest `n_vectors` eigenvectors, embedded as full-basis columns.
    pub fn start_vectors(&self, n_vectors: usize) -> Result<Array2<f64>> {
        let (_, vectors) = self.eigensystem()?;
        Ok(self.embed(&vectors, n_vectors))
    }

    /// The first `n_vectors` columns of `vectors` (P-space coordinates),
    /// embedded as full-basis columns.
    pub fn embed(&self, vectors: &Array2<f64>, n_vectors: usize) -> Array2<f64> {
        let n_vectors = n_vectors.min(self.indices.len());
        let mut start = Array2::<f64>::zeros((self.full_dimension, n_vectors));
        for (local, &global) in self.indices.iter().enumerate() {
            for k in 0..n_vectors {
                start[(global, k)] = vectors[(local, k)];
            }
        }
        start
    }
}

/// `H` in the P space of the **CSFs** of `basis` (about `target` of them,
/// whole configurations).
pub fn csf_pspace(
    integrals: &ActiveSpaceIntegrals,
    basis: &CsfBasis,
    determinant_diagonal: &Array1<f64>,
    target: usize,
) -> Result<PSpaceHamiltonian> {
    let start = Instant::now();
    let chosen = select_configurations(basis, determinant_diagonal, target, |c| basis.configuration_csfs(c).len());
    let (alpha, beta) = determinant_strings(integrals.n_orbitals, integrals.n_alpha, integrals.n_beta)?;
    let strings: Vec<ConfigurationStrings> = chosen.iter().map(|&c| configuration_strings(basis, c, &alpha, &beta)).collect();
    let transforms: Vec<Array2<f64>> = chosen.iter().map(|&c| basis.configuration_transform(c)).collect();
    let mut offsets = vec![0usize];
    for t in &transforms {
        offsets.push(offsets.last().unwrap() + t.ncols());
    }
    let dimension = *offsets.last().unwrap();

    // Blocks (x, y >= x) of T_x^T H T_y, only for configurations at most a
    // double excitation apart.
    let pairs: Vec<(usize, usize)> = (0..chosen.len()).flat_map(|x| (x..chosen.len()).map(move |y| (x, y))).collect();
    let blocks: Vec<(usize, usize, Array2<f64>)> = pairs
        .par_iter()
        .filter(|&&(x, y)| excitation_level(strings[x].key, strings[y].key) <= 2)
        .map(|&(x, y)| {
            let h = Array2::from_shape_fn((strings[x].members.len(), strings[y].members.len()), |(i, j)| {
                determinant_element(integrals, strings[x].members[i], strings[y].members[j])
            });
            (x, y, transforms[x].t().dot(&h).dot(&transforms[y]))
        })
        .collect();
    let mut hamiltonian = Array2::<f64>::zeros((dimension, dimension));
    for (x, y, block) in blocks {
        for ((i, j), &value) in block.indexed_iter() {
            hamiltonian[(offsets[x] + i, offsets[y] + j)] = value;
            hamiltonian[(offsets[y] + j, offsets[x] + i)] = value;
        }
    }
    let indices: Vec<usize> = chosen.iter().flat_map(|&c| basis.configuration_csfs(c)).collect();
    Ok(PSpaceHamiltonian {
        indices,
        hamiltonian,
        full_dimension: basis.n_csf,
        info: PSpaceInfo { dimension, configurations: chosen.len(), complete: dimension == basis.n_csf, seconds: start.elapsed().as_secs_f64() },
    })
}

/// `H` in a P space of **determinants** (whole configurations of the `M_s`
/// sector, every spin). `configurations` must be the `S = |M_s|` CSF basis
/// of the same sector, whose configurations are all of the sector's.
pub fn determinant_pspace(
    integrals: &ActiveSpaceIntegrals,
    configurations: &CsfBasis,
    determinant_diagonal: &Array1<f64>,
    target: usize,
) -> Result<PSpaceHamiltonian> {
    let start = Instant::now();
    ensure!(
        configurations.twice_spin == integrals.n_alpha.abs_diff(integrals.n_beta),
        "the determinant P space needs the S = |M_s| configuration list"
    );
    let chosen = select_configurations(configurations, determinant_diagonal, target, |c| configurations.configuration_members(c).len());
    let (alpha, beta) = determinant_strings(integrals.n_orbitals, integrals.n_alpha, integrals.n_beta)?;
    let n_beta = beta.len();
    let indices: Vec<usize> = chosen
        .iter()
        .flat_map(|&c| configurations.configuration_members(c).iter().map(|&d| d as usize))
        .collect();
    let strings: Vec<(u64, u64)> = indices.iter().map(|&d| (alpha[d / n_beta], beta[d % n_beta])).collect();
    let dimension = indices.len();
    let rows: Vec<Vec<f64>> = (0..dimension)
        .into_par_iter()
        .map(|i| (0..dimension).map(|j| determinant_element(integrals, strings[i], strings[j])).collect())
        .collect();
    let hamiltonian = Array2::from_shape_fn((dimension, dimension), |(i, j)| rows[i][j]);
    Ok(PSpaceHamiltonian {
        indices,
        hamiltonian,
        full_dimension: configurations.n_determinants,
        info: PSpaceInfo {
            dimension,
            configurations: chosen.len(),
            complete: dimension == configurations.n_determinants,
            seconds: start.elapsed().as_secs_f64(),
        },
    })
}

/// How many start vectors Davidson gets: its own default initial subspace,
/// `max(2 n_roots, 8)`.
pub fn start_vector_count(n_roots: usize) -> usize {
    (2 * n_roots).max(8)
}
