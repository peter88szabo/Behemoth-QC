//! State averaging over several spin multiplicities at once (ORCA's
//! `mult 1,3` / `nroots` / `bweight`).
//!
//! One set of orbitals, optimised for a weighted average of states that do
//! not share a spin: say the lowest two singlets and the lowest triplet, so
//! that singlet-triplet gaps come from orbitals that favour neither.
//!
//! # Why one density is enough
//!
//! The orbital gradient needs only the spin-summed densities `gamma` and
//! `Gamma`, and for a pure spin state those do not depend on `M_s`: every
//! component of a multiplet is `S_-` applied to the top one, and `S_-`
//! commutes with the spin-free `E_pq`. So each multiplicity block is solved in
//! its own `M_s = S` determinant space -- the high-spin component, the smallest
//! space containing it -- and the blocks' densities are simply weighted and
//! added. The active-space Hamiltonian is built once per set of orbitals and
//! shared by every block; only `n_alpha` and `n_beta` change.
//!
//! Each block's CI carries the `S^2` penalty of [`super::spin_penalty`] with the
//! target `S`. At `M_s = S` every state has spin at least `S`, so the linear
//! penalty removes the higher multiplets (a quintet in the triplet block, a
//! triplet in the singlet block) and leaves the requested ones untouched.

use anyhow::{ensure, Result};
use ndarray::Array2;

use super::rdm::{reduced_density_matrices, ActiveSpaceRdms, WeightedState};
use super::ci_solve::solve_ci;
use super::options::{CiBasis, CiMethod};
use super::spin_penalty::{SpinPenalty, SpinSquared, DEFAULT_SPIN_SHIFT};
use super::transform::ActiveSpaceAtOrbitals;
use crate::correlation::casci::common::build_common_orbital_active_space_hamiltonian;
use crate::correlation::casci::AbInitioCasciActiveSpace;
use crate::correlation::xtb_correlation_methods::casci::{ActiveSpaceIntegrals, CasciOptions, Determinant};
use super::integral_source::CasscfIntegralSource;
use crate::molecule_integrals::PackedAoEri;

/// One multiplicity in a state average.
#[derive(Debug, Clone, PartialEq)]
pub struct SpinBlock {
    /// `2S + 1`.
    pub multiplicity: usize,
    /// Weight of each of this block's lowest roots. Over all blocks the
    /// weights sum to one.
    pub weights: Vec<f64>,
}

impl SpinBlock {
    /// ORCA's convention: `nroots` roots per block sharing the block weight
    /// `bweight` equally, with the block weights normalised over all blocks.
    pub fn from_orca(multiplicities: &[usize], roots: &[usize], block_weights: &[f64]) -> Result<Vec<Self>> {
        ensure!(
            multiplicities.len() == roots.len() && roots.len() == block_weights.len(),
            "multiplicities, roots and block weights must have the same length"
        );
        let total: f64 = block_weights.iter().sum();
        ensure!(total > 0.0, "block weights sum to zero");
        multiplicities
            .iter()
            .zip(roots)
            .zip(block_weights)
            .map(|((&multiplicity, &n_roots), &weight)| {
                ensure!(multiplicity >= 1, "multiplicity must be at least 1");
                ensure!(n_roots >= 1, "each multiplicity block needs at least one root");
                ensure!(weight >= 0.0, "block weights must be non-negative");
                Ok(Self {
                    multiplicity,
                    weights: vec![weight / total / n_roots as f64; n_roots],
                })
            })
            .collect()
    }
}

/// The CI solution of one block at one set of orbitals.
#[derive(Debug, Clone)]
pub struct BlockSolution {
    pub multiplicity: usize,
    pub energies: Vec<f64>,
    /// Columns are roots.
    pub vectors: Array2<f64>,
    pub determinants: Vec<Determinant>,
    pub spin_squared: Vec<f64>,
}

/// `(n_alpha, n_beta)` of the `M_s = S` component.
fn spin_sector(electrons: usize, multiplicity: usize) -> Result<(usize, usize)> {
    let unpaired = multiplicity - 1;
    ensure!(
        unpaired <= electrons && (electrons - unpaired) % 2 == 0,
        "multiplicity {multiplicity} is impossible for {electrons} active electrons"
    );
    Ok(((electrons + unpaired) / 2, (electrons - unpaired) / 2))
}

/// Solve every block's CI on one active-space Hamiltonian.
pub fn solve_blocks(
    integrals: &ActiveSpaceIntegrals,
    blocks: &[SpinBlock],
    ci_options: &CasciOptions,
    low_memory: bool,
    shift: f64,
    guesses: Option<&[BlockSolution]>,
    ci: CiMethod,
) -> Result<Vec<BlockSolution>> {
    let electrons = integrals.n_alpha + integrals.n_beta;
    blocks
        .iter()
        .enumerate()
        .map(|(index, block)| {
            let (n_alpha, n_beta) = spin_sector(electrons, block.multiplicity)?;
            ensure!(
                n_alpha <= integrals.n_orbitals,
                "multiplicity {} needs {n_alpha} alpha electrons in {} active orbitals",
                block.multiplicity,
                integrals.n_orbitals
            );
            let mut sector = integrals.clone();
            sector.n_alpha = n_alpha;
            sector.n_beta = n_beta;
            let spin = 0.5 * (block.multiplicity as f64 - 1.0);
            let guess = guesses.and_then(|g| g.get(index)).map(|g| &g.vectors);
            // One CI per multiplicity: in CSFs each block is exactly that spin;
            // in determinants the penalty keeps the other spins of the sector out.
            let (solved, _) = solve_ci(
                &sector,
                block.weights.len(),
                low_memory,
                ci_options.davidson.clone(),
                ci,
                (ci.basis == CiBasis::Determinants).then_some(SpinPenalty { shift, target_spin: Some(spin) }),
                spin,
                guess,
            )?;
            let s2 = SpinSquared::new(sector.n_orbitals, n_alpha, n_beta)?;
            let spin_squared = (0..block.weights.len())
                .map(|root| s2.expectation(&solved.vectors.column(root).to_vec()))
                .collect();
            Ok(BlockSolution {
                multiplicity: block.multiplicity,
                energies: solved.energies[..block.weights.len()].to_vec(),
                vectors: solved.vectors,
                determinants: solved.determinants,
                spin_squared,
            })
        })
        .collect()
}

/// Transform once, then solve every block. The returned record's single-block
/// fields hold the first block, for callers that read them; the densities
/// must come from [`block_densities`].
#[allow(clippy::too_many_arguments)]
pub fn solve_blocks_at_orbitals(
    molecular_orbitals: &Array2<f64>,
    core_hamiltonian: &Array2<f64>,
    nuclear_repulsion_energy: f64,
    ao_eris: &dyn CasscfIntegralSource,
    active_space: &AbInitioCasciActiveSpace,
    occupied_orbitals: usize,
    ci_options: &CasciOptions,
    max_memory_mb: usize,
    low_memory: bool,
    blocks: &[SpinBlock],
    spin_shift: Option<f64>,
    guesses: Option<&[BlockSolution]>,
    fused: bool,
    ci: CiMethod,
) -> Result<ActiveSpaceAtOrbitals> {
    let prepared = super::orbital_integrals::prepare(
        molecular_orbitals,
        core_hamiltonian,
        nuclear_repulsion_energy,
        ao_eris,
        active_space,
        occupied_orbitals,
        max_memory_mb,
        fused,
    )?;
    let inactive = prepared.inactive.clone();
    let active = prepared.active.clone();
    let transformation_seconds = prepared.seconds;
    let ci_start = std::time::Instant::now();
    let solutions = solve_blocks(
        &prepared.integrals,
        blocks,
        ci_options,
        low_memory,
        spin_shift.unwrap_or(DEFAULT_SPIN_SHIFT),
        guesses,
        ci,
    )?;
    let ci_seconds = ci_start.elapsed().as_secs_f64();
    let first = &solutions[0];
    Ok(ActiveSpaceAtOrbitals {
        ci_vectors: first.vectors.clone(),
        state_energies: solutions.iter().flat_map(|b| b.energies.iter().copied()).collect(),
        determinants: first.determinants.clone(),
        inactive,
        active,
        core_energy: prepared.integrals.core_energy,
        energy: first.energies[0],
        transformation_seconds,
        ci_seconds,
        spin_squared: solutions.iter().flat_map(|b| b.spin_squared.iter().copied()).collect(),
        blocks: solutions,
        integrals: prepared.orbital,
    })
}

/// Weighted densities and energy over all blocks.
///
/// Returns the densities, the averaged energy, and the state energies in
/// block order.
pub fn block_densities(
    solutions: &[BlockSolution],
    blocks: &[SpinBlock],
    n_orbitals: usize,
) -> Result<(ActiveSpaceRdms, f64, Vec<f64>)> {
    ensure!(solutions.len() == blocks.len(), "one CI solution per block");
    let mut one = Array2::<f64>::zeros((n_orbitals, n_orbitals));
    let mut two = ndarray::Array4::<f64>::zeros((n_orbitals, n_orbitals, n_orbitals, n_orbitals));
    let mut energy = 0.0;
    let mut states = Vec::new();
    for (solution, block) in solutions.iter().zip(blocks) {
        let share: f64 = block.weights.iter().sum();
        states.extend(solution.energies.iter().copied());
        if share == 0.0 {
            continue;
        }
        let vectors: Vec<Vec<f64>> = (0..block.weights.len())
            .map(|root| solution.vectors.column(root).to_vec())
            .collect();
        // `reduced_density_matrices` wants weights summing to one; the block's
        // share is applied afterwards.
        let weighted: Vec<WeightedState> = vectors
            .iter()
            .zip(&block.weights)
            .map(|(v, w)| WeightedState { ci_vector: v, weight: w / share })
            .collect();
        let rdms = reduced_density_matrices(&weighted, &solution.determinants, n_orbitals)?;
        one.scaled_add(share, &rdms.one_particle);
        two.scaled_add(share, &rdms.two_particle);
        energy += block.weights.iter().zip(&solution.energies).map(|(w, e)| w * e).sum::<f64>();
    }
    Ok((
        ActiveSpaceRdms { one_particle: one, two_particle: two, n_orbitals },
        energy,
        states,
    ))
}
