//! AC on the roots of a multi-spin state average (singlets and triplets in
//! one CASSCF: `casscf_multiplicities = 1,3`, ORCA's `mult`/`nroots`).
//!
//! Such a record keeps one CI per multiplicity (`CasscfResult::ci_blocks`,
//! each in its own `M_s = S` determinant sector) beside common orbitals;
//! `state_energies` / `state_spin_squared` run over the blocks in order. AC
//! is state-specific -- each root gets its own RDMs, natural orbitals and
//! Fock matrix -- so a root of a block needs nothing from the other blocks:
//! the record is narrowed to that root's block (same orbitals; the block's
//! CI vectors, determinants, energies and `<S^2>`) and handed to the existing
//! root paths, spin-free for singlets and spin-orbital for any other
//! multiplicity ([`super::driver::restricted_ac_root`]).
//!
//! Excitation energies across blocks (e.g. singlet-triplet gaps) come out of
//! one set of orbitals, which separate CASSCF calculations per spin cannot
//! give.

use anyhow::{ensure, Result};

use crate::correlation::casscf::CasscfResult;

/// `(block, local root)` of state `root` of a multi-spin record.
pub fn locate(casscf: &CasscfResult, root: usize) -> Result<(usize, usize)> {
    let mut offset = 0;
    for (index, block) in casscf.ci_blocks.iter().enumerate() {
        let n = block.energies.len();
        if root < offset + n {
            return Ok((index, root - offset));
        }
        offset += n;
    }
    anyhow::bail!("state {root} requested; the multi-spin CASSCF has {offset} state(s)")
}

/// The record of state `root` narrowed to its own block, and the root's
/// index within it.
pub fn single_block_view(casscf: &CasscfResult, root: usize) -> Result<(CasscfResult, usize)> {
    ensure!(!casscf.ci_blocks.is_empty(), "not a multi-spin record");
    let (index, local) = locate(casscf, root)?;
    let block = &casscf.ci_blocks[index];
    ensure!(
        block.vectors.ncols() >= block.energies.len() && block.spin_squared.len() == block.energies.len(),
        "block {index} (multiplicity {}) is incomplete",
        block.multiplicity
    );
    let mut view = casscf.clone();
    view.ci_vectors = block.vectors.clone();
    view.determinants = block.determinants.clone();
    view.state_energies = block.energies.clone();
    view.state_spin_squared = block.spin_squared.clone();
    view.ci_blocks = Vec::new();
    Ok((view, local))
}

/// Multiplicity of every state of the record, in state order.
pub fn state_multiplicities(casscf: &CasscfResult) -> Vec<usize> {
    casscf
        .state_spin_squared
        .iter()
        .map(|s| (1.0 + 4.0 * s.max(0.0)).sqrt().round() as usize)
        .collect()
}
