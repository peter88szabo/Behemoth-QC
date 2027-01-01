//! The alpha = 0 (Dyall) ERPA problem: block diagonal, solved block by block.
//!
//! # The blocks (derived from `kernel_general` with the Dyall `H^(0)`)
//!
//! `H^(0)` has no one-body coupling between the active space and the rest, and
//! two-body terms only inside the active space, so `K_+-^(0)` falls apart into
//! (checked against the dense
//! kernels in `zero_coupling_tests`):
//!
//! | sector | block | `K_+^(0) = K_-^(0)` |
//! |---|---|---|
//! | `Aa` | one dense block | general double commutator of `H_act` (`B != 0`) |
//! | `Oa` | one per inactive `i`, over active `t` | `M^EA - eps_i 1`, `M^EA_tu = (2 f_tu - F_tu) / (2 sqrt(m_t m_u))`, `m_t = 1 - n_t` |
//! | `Av` | one per virtual `a`, over active `t` | `M^IP + eps_a 1`, `M^IP_tu = -F_tu / (2 sqrt(m_t m_u))`, `m_t = n_t` |
//! | `Ov` | diagonal | `eps_a - eps_i` |
//!
//! `f = F^I + F^A`, `F` is the generalised Fock matrix (row = density index),
//! both from `casscf::orbital_gradient` via the reference; `eps` are the
//! semicanonical diagonal of `f`. `M^EA` and `M^IP` are the extended-Koopmans
//! electron-attachment and ionisation matrices of the active space in the
//! metric-normalised form: an `i -> t` excitation adds an electron to the
//! active space, a `t -> a` excitation removes one. `B^(0) = 0` in both, so
//! every `Oa` block shares the eigenvectors of `M^EA` (eigenvalues shifted by
//! `-eps_i`), and every `Av` block those of `M^IP` (shifted by `+eps_a`): two
//! `n_act x n_act` diagonalisations cover all of them.
//!
//! # Modes
//!
//! Each block returns its excitation energies `Omega` and the vectors
//! `U = X+Y`, `V = X-Y` (columns), normalised `U^T V = 1`, with
//! `K_+ = V Omega V^T`, `K_- = U Omega U^T` on the block. A non-positive
//! `Omega` means the zeroth-order problem is unstable, which for a stationary
//! CASSCF reference should not happen; it is an error.

use anyhow::{bail, ensure, Context, Result};
use ndarray::{Array1, Array2};

use super::active_response::{solve_active_block, DiscardedModes};
use super::kernel_general::GeneralKernel;
use super::pair_space::{PairSpace, Sector};
use super::reference::AcReference;
use super::response_dense::symmetrised;
use crate::correlation::gw::solve_response;
use crate::numeric::linalg::{Backend, LinAlg};

/// The alpha = 0 modes of one block of pairs.
#[derive(Debug, Clone)]
pub enum BlockModes {
    /// A dense block: `U`, `V` are `size x size`, column `k` is mode `k`.
    /// `kernel` holds the block's actual `(K_+^(0), K_-^(0))` when its modes
    /// do not span it (discarded negative excitations of an excited-state
    /// reference, `active_response`); `None` when `V Omega V^T`, `U Omega U^T`
    /// rebuild it exactly.
    Dense {
        start: usize,
        omega: Vec<f64>,
        u: Array2<f64>,
        v: Array2<f64>,
        sector: Sector,
        kernel: Option<(Array2<f64>, Array2<f64>)>,
    },
    /// A diagonal block (`Ov`): `U = V = 1`.
    Diagonal { start: usize, omega: Vec<f64> },
}

impl BlockModes {
    pub fn start(&self) -> usize {
        match self {
            BlockModes::Dense { start, .. } | BlockModes::Diagonal { start, .. } => *start,
        }
    }
    pub fn omega(&self) -> &[f64] {
        match self {
            BlockModes::Dense { omega, .. } | BlockModes::Diagonal { omega, .. } => omega,
        }
    }
    pub fn len(&self) -> usize {
        self.omega().len()
    }
    pub fn is_empty(&self) -> bool {
        self.omega().is_empty()
    }
}

/// All alpha = 0 blocks, in pair order (they tile `0..pairs.len()`).
#[derive(Debug, Clone)]
pub struct ZeroCoupling {
    pub blocks: Vec<BlockModes>,
    /// `Omega` of every mode, in pair order (mode `k` of the block starting at
    /// `s` is index `s + k`).
    pub omega: Array1<f64>,
    /// Active-active modes discarded (excited-state references only).
    pub active_discarded: DiscardedModes,
}

impl ZeroCoupling {
    /// Builds and diagonalises every block. `active_integrals[(t,u,v,w)] = (tu|vw)`
    /// over the active orbitals (positions in `reference.active`).
    pub fn build(reference: &AcReference, pairs: &PairSpace, active_integrals: &ndarray::Array4<f64>) -> Result<Self> {
        let mut blocks = Vec::new();
        let mut active_discarded = DiscardedModes::default();

        // Aa: general double commutator of the active Hamiltonian.
        let (aa_start, aa_end) = pairs.range(Sector::Aa);
        if aa_end > aa_start {
            let (block, discarded) = active_block(reference, pairs, active_integrals, aa_start, aa_end)?;
            blocks.push(block);
            active_discarded = discarded;
        }

        // Oa: M^EA - eps_i, one eigen-decomposition per distinct active list
        // (one list spin-free; one per spin for spin orbitals).
        let fock = &reference.fock;
        let gfock = &reference.generalised_fock;
        let n = &reference.occupations;
        let mut attachment_cache: Vec<(Vec<usize>, Vec<f64>, Array2<f64>)> = Vec::new();
        for &(i, (start, end)) in &pairs.inactive_blocks {
            let actives: Vec<usize> = pairs.pairs[start..end].iter().map(|pair| pair.p).collect();
            if !attachment_cache.iter().any(|(list, _, _)| *list == actives) {
                let attachment = Array2::from_shape_fn((actives.len(), actives.len()), |(x, y)| {
                    let (t, u) = (actives[x], actives[y]);
                    (2.0 * fock[(t, u)] - gfock[(t, u)]) / (2.0 * ((1.0 - n[t]) * (1.0 - n[u])).sqrt())
                });
                let (values, vectors) = eigen(&attachment)?;
                attachment_cache.push((actives.clone(), values, vectors));
            }
            let (_, values, vectors) = attachment_cache.iter().find(|(list, _, _)| *list == actives).expect("cached");
            let omega: Vec<f64> = values.iter().map(|lambda| lambda - fock[(i, i)]).collect();
            check_positive(&omega, "inactive-active", i)?;
            blocks.push(BlockModes::Dense { start, omega, u: vectors.clone(), v: vectors.clone(), sector: Sector::Oa, kernel: None });
        }

        // Av: M^IP + eps_a, one eigen-decomposition per distinct active list.
        let mut ionisation_cache: Vec<(Vec<usize>, Vec<f64>, Array2<f64>)> = Vec::new();
        for &(a, (start, end)) in &pairs.virtual_blocks {
            let actives: Vec<usize> = pairs.pairs[start..end].iter().map(|pair| pair.q).collect();
            if !ionisation_cache.iter().any(|(list, _, _)| *list == actives) {
                let ionisation = Array2::from_shape_fn((actives.len(), actives.len()), |(x, y)| {
                    let (t, u) = (actives[x], actives[y]);
                    -gfock[(t, u)] / (2.0 * (n[t] * n[u]).sqrt())
                });
                let (values, vectors) = eigen(&ionisation)?;
                ionisation_cache.push((actives.clone(), values, vectors));
            }
            let (_, values, vectors) = ionisation_cache.iter().find(|(list, _, _)| *list == actives).expect("cached");
            let omega: Vec<f64> = values.iter().map(|lambda| lambda + fock[(a, a)]).collect();
            check_positive(&omega, "active-virtual", a)?;
            blocks.push(BlockModes::Dense { start, omega, u: vectors.clone(), v: vectors.clone(), sector: Sector::Av, kernel: None });
        }

        // Ov: eps_a - eps_i.
        let (ov_start, ov_end) = pairs.range(Sector::Ov);
        if ov_end > ov_start {
            let omega: Vec<f64> =
                pairs.pairs[ov_start..ov_end].iter().map(|pair| fock[(pair.p, pair.p)] - fock[(pair.q, pair.q)]).collect();
            check_positive(&omega, "inactive-virtual", 0)?;
            blocks.push(BlockModes::Diagonal { start: ov_start, omega });
        }

        let mut omega = Array1::<f64>::zeros(pairs.len());
        let mut covered = 0;
        for block in &blocks {
            ensure!(block.start() == covered, "zero-coupling blocks do not tile the pair space");
            for (k, &value) in block.omega().iter().enumerate() {
                omega[block.start() + k] = value;
            }
            covered += block.len();
        }
        ensure!(covered == pairs.len(), "zero-coupling blocks cover {covered} of {} pairs", pairs.len());
        Ok(Self { blocks, omega, active_discarded })
    }

    /// `K_+- <- K_+- - K_+-^(0)` in place, block by block (turns `K[H]` into
    /// `K^(1)` without ever forming a dense `K^(0)`).
    pub fn subtract_from(&self, plus: &mut Array2<f64>, minus: &mut Array2<f64>) {
        for block in &self.blocks {
            match block {
                BlockModes::Diagonal { start, omega } => {
                    for (k, &value) in omega.iter().enumerate() {
                        plus[(start + k, start + k)] -= value;
                        minus[(start + k, start + k)] -= value;
                    }
                }
                BlockModes::Dense { start, omega, u, v, kernel, .. } => {
                    let size = omega.len();
                    let (block_plus, block_minus) = block_kernels(omega, u, v, kernel);
                    for i in 0..size {
                        for j in 0..size {
                            plus[(start + i, start + j)] -= block_plus[(i, j)];
                            minus[(start + i, start + j)] -= block_minus[(i, j)];
                        }
                    }
                }
            }
        }
    }

    /// `K_+-^(0)` as dense matrices, rebuilt from the modes (tests).
    pub fn dense_kernels(&self, dimension: usize) -> (Array2<f64>, Array2<f64>) {
        let mut plus = Array2::<f64>::zeros((dimension, dimension));
        let mut minus = Array2::<f64>::zeros((dimension, dimension));
        for block in &self.blocks {
            match block {
                BlockModes::Diagonal { start, omega } => {
                    for (k, &value) in omega.iter().enumerate() {
                        plus[(start + k, start + k)] = value;
                        minus[(start + k, start + k)] = value;
                    }
                }
                BlockModes::Dense { start, omega, u, v, kernel, .. } => {
                    let size = omega.len();
                    let (block_plus, block_minus) = block_kernels(omega, u, v, kernel);
                    for i in 0..size {
                        for j in 0..size {
                            plus[(start + i, start + j)] = block_plus[(i, j)];
                            minus[(start + i, start + j)] = block_minus[(i, j)];
                        }
                    }
                }
            }
        }
        (plus, minus)
    }
}

/// The active-active block: `A = 1/2 <[E_qp,[H_act,E_rs]]>`, `B = -1/2 <[E_qp,[H_act,E_sr]]>`
/// over the active space alone (the inactive/virtual parts of `H^(0)` commute
/// with active excitations), solved as an RPA problem.
fn active_block(
    reference: &AcReference,
    pairs: &PairSpace,
    active_integrals: &ndarray::Array4<f64>,
    start: usize,
    end: usize,
) -> Result<(BlockModes, DiscardedModes)> {
    let active = &reference.active;
    let n_act = active.len();
    let position = |p: usize| active.iter().position(|&t| t == p).expect("active pair index");
    let h_act = Array2::from_shape_fn((n_act, n_act), |(x, y)| reference.inactive_fock[(active[x], active[y])]);
    let gamma = Array2::from_shape_fn((n_act, n_act), |(x, y)| if x == y { reference.density_occupation(active[x]) } else { 0.0 });
    let half = reference.convention.density_scale();
    let kernel = GeneralKernel::new(&h_act, active_integrals, &gamma, &reference.active_two_rdm);
    let size = end - start;
    let mut plus = Array2::<f64>::zeros((size, size));
    let mut minus = Array2::<f64>::zeros((size, size));
    for x in 0..size {
        let left = pairs.pairs[start + x];
        let (p, q) = (position(left.p), position(left.q));
        for y in 0..size {
            let right = pairs.pairs[start + y];
            let (r, s) = (position(right.p), position(right.q));
            let a = half * kernel.double_commutator(q, p, r, s);
            let b = -half * kernel.double_commutator(q, p, s, r);
            let scale = 1.0 / (left.metric * right.metric).sqrt();
            plus[(x, y)] = (a + b) * scale;
            minus[(x, y)] = (a - b) * scale;
        }
    }
    let (plus, minus) = (symmetrised(&plus), symmetrised(&minus));
    // Ground state: K_+ and K_- positive definite -> the symmetric RPA route.
    // Otherwise (an excited-state reference): the general solver with
    // GammCor's treatment of negative excitations (`active_response`).
    let linalg = LinAlg::new(Backend::Auto)?;
    let lowest = |m: &Array2<f64>| -> Result<f64> {
        Ok(linalg.symmetric_eigenvalues(m)?.iter().copied().fold(f64::INFINITY, f64::min))
    };
    if lowest(&plus)? > 0.0 && lowest(&minus)? > 0.0 {
        let a = (&plus + &minus) * 0.5;
        let b = (&plus - &minus) * 0.5;
        let solution = solve_response(&a, &b, false).context("the active-active alpha = 0 ERPA block is unstable")?;
        return Ok((
            BlockModes::Dense {
                start,
                omega: solution.excitations,
                u: solution.x_plus_y.t().to_owned(),
                v: solution.x_minus_y.t().to_owned(),
                sector: Sector::Aa,
                kernel: None,
            },
            DiscardedModes::default(),
        ));
    }
    let modes = solve_active_block(&plus, &minus)?;
    Ok((
        BlockModes::Dense { start, omega: modes.omega, u: modes.u, v: modes.v, sector: Sector::Aa, kernel: Some((plus, minus)) },
        modes.discarded,
    ))
}

/// `(K_+, K_-)` of a dense block: stored, or `V Omega V^T`, `U Omega U^T`.
fn block_kernels(
    omega: &[f64],
    u: &Array2<f64>,
    v: &Array2<f64>,
    kernel: &Option<(Array2<f64>, Array2<f64>)>,
) -> (Array2<f64>, Array2<f64>) {
    if let Some((plus, minus)) = kernel {
        return (plus.clone(), minus.clone());
    }
    let size = omega.len();
    let scaled_v = Array2::from_shape_fn((size, size), |(i, k)| v[(i, k)] * omega[k]);
    let scaled_u = Array2::from_shape_fn((size, size), |(i, k)| u[(i, k)] * omega[k]);
    (scaled_v.dot(&v.t()), scaled_u.dot(&u.t()))
}

/// Symmetric eigendecomposition, ascending, eigenvectors as columns.
fn eigen(matrix: &Array2<f64>) -> Result<(Vec<f64>, Array2<f64>)> {
    let (values, vectors) = LinAlg::new(Backend::Auto)?.eigh(&symmetrised(matrix))?;
    Ok((values.to_vec(), vectors.as_standard_layout().into_owned()))
}

fn check_positive(omega: &[f64], sector: &str, orbital: usize) -> Result<()> {
    if let Some(&lowest) = omega.iter().min_by(|a, b| a.total_cmp(b)) {
        if lowest <= 0.0 {
            bail!("the {sector} alpha = 0 block of orbital {orbital} has a non-positive excitation energy {lowest:.3e} Eh");
        }
    }
    Ok(())
}
