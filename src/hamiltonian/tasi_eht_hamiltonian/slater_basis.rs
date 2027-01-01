//! The Slater atomic-orbital basis for TASI, built from the parameter file.
//!
//! TASI's parameters have always been **Slater** exponents. The Gaussian path
//! (now reachable as `gtasi`) consumes them by taking an STO-3G fit for the
//! element and rescaling its primitive exponents as `alpha' = alpha zeta^2`,
//! which is the standard way to move an STO-nG expansion to a different
//! exponent. That is an approximation to the Slater function the parameters
//! actually describe, and with exact Slater integrals available in
//! [`crate::integrals::slater_ao`] it is no longer needed.
//!
//! # The basis is defined by the parameters, not by a basis-set file
//!
//! Each atom's `shells` map already states every shell it carries, with that
//! shell's `zeta` and `ionization`. This module turns that map directly into an
//! AO list. Two consequences are worth stating explicitly:
//!
//! * The Slater path needs **no external basis-set file**. `gtasi` requires one
//!   (it must have Gaussians to rescale); `tasi` does not.
//! * Shells that the Gaussian path silently ignored now take part. STO-3G
//!   defines no `d` shell for sulfur (`S, S, SP, SP`) or chlorine
//!   (`S, SP, SP`), so the fitted `3d` entries in the CHONClSF parameter file
//!   were never read by `zeta_scale_for_ao` — they were dead. Here they are
//!   live, which makes the two paths genuinely different models for `S` and
//!   `Cl`.
//!
//! For molecules built only from H, C, O and N the two shell lists coincide
//! exactly (`1s`, `2s`, `2p`), so `gtasi` and `tasi` differ there **only** in
//! how the integrals are evaluated. That is the controlled comparison, and
//! [`crate::hamiltonian::tasi_eht_hamiltonian`]'s tests use it.
//!
//! # Ordering
//!
//! AOs run atom-major, then shell in ascending `(n, l)`, then component in
//! Behemoth's own spherical order via
//! [`crate::integrals::nao_engine::conventions::spherical_component_m`] — so
//! `l = 1` is `px, py, pz`, matching the Gaussian backend's column order. Any
//! downstream consumer that already understands Behemoth's shell ordering sees
//! the layout it expects.

use anyhow::{anyhow, bail, Result};
use ndarray::Array2;
use rayon::prelude::*;

use super::sto3g_reference;
use super::{atom_type_label, TasiEhtParams};
use crate::integrals::nao_engine::conventions::{
    spherical_component_count, spherical_component_m,
};
use crate::integrals::slater_ao::block_gradient::two_centre_block_gradient;
use crate::integrals::slater_ao::multipole::dipole_block;
use crate::integrals::slater_ao::rotation::{two_centre_block, SlaterShell, TwoCentreOperator};
use crate::molecule::Molecule;

/// One Slater atomic orbital in the TASI basis.
#[derive(Debug, Clone, PartialEq)]
pub struct TasiSlaterAo {
    /// Index of the atom this orbital sits on.
    pub atom_index: usize,
    /// Principal quantum number.
    pub n: i32,
    /// Angular momentum.
    pub l: i32,
    /// Signed magnetic quantum number, Behemoth shell ordering.
    pub m: i32,
    /// Slater exponent from the parameter file, inverse bohr.
    pub zeta: f64,
    /// Shell ionization potential, hartree, used for `H_mu mu = -I_mu`.
    pub ionization: f64,
    /// Centre position in bohr.
    pub center: [f64; 3],
    /// Shell key as it appears in the parameter file, e.g. `2p`.
    pub shell_key: String,
}

/// A group of AOs sharing an atom, `n`, `l` and `zeta`.
///
/// Integrals are evaluated one shell pair at a time and scattered, because the
/// two-centre kernel produces a whole `(2 l_a + 1) x (2 l_b + 1)` block for the
/// cost of one frame construction.
#[derive(Debug, Clone)]
struct ShellGroup {
    shell: SlaterShell,
    /// AO index of each component, in the order the block produces them
    /// (`m = -l ..= l`).
    ao_of_component: Vec<usize>,
}

/// Parses a shell key such as `3d` into `(n, l)`.
fn parse_shell_key(key: &str) -> Result<(i32, i32)> {
    let mut characters = key.chars();
    let principal = characters
        .next()
        .and_then(|c| c.to_digit(10))
        .ok_or_else(|| anyhow!("shell key `{key}` does not start with a principal quantum number"))?
        as i32;
    let letter = characters
        .next()
        .ok_or_else(|| anyhow!("shell key `{key}` has no angular-momentum letter"))?
        .to_ascii_lowercase();
    let angular = match letter {
        's' => 0,
        'p' => 1,
        'd' => 2,
        'f' => 3,
        'g' => 4,
        other => bail!("unsupported angular-momentum letter `{other}` in shell key `{key}`"),
    };
    if characters.next().is_some() {
        bail!("shell key `{key}` has trailing characters");
    }
    if principal <= angular {
        bail!("shell key `{key}` violates n > l");
    }
    Ok((principal, angular))
}

/// Builds the Slater AO list for a molecule from the TASI parameters.
///
/// The molecule's Gaussian basis, if one is loaded, is not consulted.
pub fn build_slater_basis(mol: &Molecule, params: &TasiEhtParams) -> Result<Vec<TasiSlaterAo>> {
    let mut orbitals = Vec::new();
    for (atom_index, atom) in mol.atom.iter().enumerate() {
        let label = atom_type_label(&atom.element, params)?;
        let atom_params = params
            .atoms
            .get(&label)
            .ok_or_else(|| anyhow!("missing ATOM parameters for `{label}`"))?;
        if atom_params.shells.is_empty() {
            bail!(
                "atom type `{label}` has no `shells` entry; the Slater basis is defined by the \
                 parameter file, so every element needs one (use `gtasi` for the Gaussian path)"
            );
        }

        // Sort shells by (n, l) so the AO order is deterministic and does not
        // depend on the JSON map's iteration order.
        let mut shells: Vec<(i32, i32, String, f64, f64)> = Vec::new();
        for (key, shell) in &atom_params.shells {
            let (n, l) = parse_shell_key(key)?;
            if shell.zeta <= 0.0 {
                bail!("shell `{key}` of `{label}` has non-positive zeta {}", shell.zeta);
            }
            // TASI's `zeta` is a *scaling factor* on the element's tabulated
            // STO-3G, not an absolute Slater exponent (Tasi and Mizukami 1998,
            // p. 633). The exact-Slater engine therefore has to work with the
            // same effective exponent the Gaussian path produces, which is the
            // product with the exponent that STO-3G shell was fitted at.
            // Without this the two engines describe different orbitals and
            // only agree by accident for elements whose standard exponent
            // happens to be near one.
            let standard = sto3g_reference::standard_slater_exponent(
                &atom.element,
                n as u8,
                l as u8,
            )?;
            shells.push((n, l, key.clone(), shell.zeta * standard, shell.ionization));
        }
        shells.sort_by(|left, right| (left.0, left.1).cmp(&(right.0, right.1)));

        let center = [
            atom.coord[0],
            atom.coord[1],
            atom.coord[2],
        ];
        for (n, l, key, zeta, ionization) in shells {
            for component in 0..spherical_component_count(l as usize) {
                orbitals.push(TasiSlaterAo {
                    atom_index,
                    n,
                    l,
                    m: spherical_component_m(l as usize, component) as i32,
                    zeta,
                    ionization,
                    center,
                    shell_key: key.clone(),
                });
            }
        }
    }
    if orbitals.is_empty() {
        bail!("the TASI Slater basis is empty");
    }
    Ok(orbitals)
}

/// Groups consecutive AOs into shells for block evaluation.
fn group_shells(orbitals: &[TasiSlaterAo]) -> Vec<ShellGroup> {
    let mut groups: Vec<ShellGroup> = Vec::new();
    let mut index = 0usize;
    while index < orbitals.len() {
        let head = &orbitals[index];
        let count = spherical_component_count(head.l as usize);
        let mut ao_of_component = vec![usize::MAX; count];
        for offset in 0..count {
            let orbital = &orbitals[index + offset];
            // The block indexes components by m + l; the AO list uses
            // Behemoth's shell order, so this is where the two meet.
            ao_of_component[(orbital.m + orbital.l) as usize] = index + offset;
        }
        groups.push(ShellGroup {
            shell: SlaterShell {
                n: head.n,
                l: head.l,
                zeta: head.zeta,
                position: head.center,
            },
            ao_of_component,
        });
        index += count;
    }
    groups
}

/// Overlap matrix over the Slater basis, in the molecular frame.
pub fn build_slater_overlap_matrix(
    mol: &Molecule,
    params: &TasiEhtParams,
) -> Result<(Array2<f64>, Vec<TasiSlaterAo>)> {
    let orbitals = build_slater_basis(mol, params)?;
    let overlap = slater_overlap_from_basis(&orbitals);
    Ok((overlap, orbitals))
}

/// Shell pairs are only worth handing to a thread pool above this many.
///
/// Below it the pool costs more than it saves: at 81 atoms the Slater overlap
/// build was measurably *slower* on four cores than on one before this guard
/// existed. GFN1 carries the same idea in `xtb_parallel_worthwhile`.
const PARALLEL_MINIMUM_SHELL_PAIRS: usize = 256;

/// Every upper-triangle shell pair, as `(left group, right group)` indices.
fn shell_pair_list(count: usize) -> Vec<(usize, usize)> {
    (0..count)
        .flat_map(|left| (left..count).map(move |right| (left, right)))
        .collect()
}

/// One evaluated shell-pair block, ready to scatter.
struct PairBlock {
    left: usize,
    right: usize,
    values: Vec<Vec<f64>>,
    gradient: Option<[Vec<Vec<f64>>; 3]>,
}

/// Evaluates one shell pair, optionally with its Cartesian gradient.
fn evaluate_pair(
    groups: &[ShellGroup],
    orbitals: &[TasiSlaterAo],
    left: usize,
    right: usize,
    want_gradient: bool,
) -> PairBlock {
    let a = &groups[left];
    let b = &groups[right];
    let values = two_centre_block(&a.shell, &b.shell, TwoCentreOperator::Overlap);
    // Same centre: the derivative vanishes and the kernel refuses the zero
    // separation, so it is skipped rather than guarded downstream.
    let same_centre = left == right
        || orbitals[a.ao_of_component[0]].atom_index == orbitals[b.ao_of_component[0]].atom_index;
    let gradient = if want_gradient && !same_centre {
        Some(two_centre_block_gradient(
            &a.shell,
            &b.shell,
            TwoCentreOperator::Overlap,
        ))
    } else {
        None
    };
    PairBlock {
        left,
        right,
        values,
        gradient,
    }
}

/// Evaluates every shell pair, in parallel when there are enough of them.
fn evaluate_all_pairs(
    groups: &[ShellGroup],
    orbitals: &[TasiSlaterAo],
    want_gradient: bool,
) -> Vec<PairBlock> {
    let pairs = shell_pair_list(groups.len());
    if pairs.len() >= PARALLEL_MINIMUM_SHELL_PAIRS {
        pairs
            .par_iter()
            .map(|&(left, right)| evaluate_pair(groups, orbitals, left, right, want_gradient))
            .collect()
    } else {
        pairs
            .iter()
            .map(|&(left, right)| evaluate_pair(groups, orbitals, left, right, want_gradient))
            .collect()
    }
}

/// Overlap matrix for an already-built AO list.
pub fn slater_overlap_from_basis(orbitals: &[TasiSlaterAo]) -> Array2<f64> {
    let count = orbitals.len();
    let groups = group_shells(orbitals);
    let mut overlap = Array2::<f64>::zeros((count, count));
    for block in evaluate_all_pairs(&groups, orbitals, false) {
        let left = &groups[block.left];
        let right = &groups[block.right];
        for (left_component, &row) in left.ao_of_component.iter().enumerate() {
            for (right_component, &column) in right.ao_of_component.iter().enumerate() {
                let value = block.values[left_component][right_component];
                overlap[(row, column)] = value;
                overlap[(column, row)] = value;
            }
        }
    }
    overlap
}

/// Per-AO `(atom index, ionization)` for the shared Hamiltonian builder.
pub fn slater_ao_descriptors(orbitals: &[TasiSlaterAo]) -> Vec<(usize, f64)> {
    orbitals
        .iter()
        .map(|orbital| (orbital.atom_index, orbital.ionization))
        .collect()
}

/// Overlap matrix together with its Cartesian derivative.
///
/// `gradient[mu][nu]` is `d S_mu nu / d R_B`, the derivative with respect to the
/// centre carrying orbital `nu`. The derivative with respect to `mu`'s centre is
/// the exact negative, because the integral depends only on the displacement
/// between the two centres. Pairs on the same atom have zero gradient: both
/// orbitals move together, so the integral is unchanged.
pub fn slater_overlap_and_gradient(
    orbitals: &[TasiSlaterAo],
) -> (Array2<f64>, Vec<Vec<[f64; 3]>>) {
    let count = orbitals.len();
    let groups = group_shells(orbitals);
    let mut overlap = Array2::<f64>::zeros((count, count));
    let mut gradient = vec![vec![[0.0_f64; 3]; count]; count];

    for block in evaluate_all_pairs(&groups, orbitals, true) {
        let left = &groups[block.left];
        let right = &groups[block.right];
        for (left_component, &row) in left.ao_of_component.iter().enumerate() {
            for (right_component, &column) in right.ao_of_component.iter().enumerate() {
                let value = block.values[left_component][right_component];
                overlap[(row, column)] = value;
                overlap[(column, row)] = value;
                if let Some(derivative) = &block.gradient {
                    for axis in 0..3 {
                        let d = derivative[axis][left_component][right_component];
                        gradient[row][column][axis] = d;
                        gradient[column][row][axis] = -d;
                    }
                }
            }
        }
    }
    (overlap, gradient)
}

/// Cartesian AO dipole matrices over the Slater basis, about `origin`.
///
/// Returns `[x, y, z]`, matching the layout of the Gaussian path's
/// `tasi_scaled_dipole_matrices` so the two are interchangeable.
pub fn slater_dipole_matrices(
    orbitals: &[TasiSlaterAo],
    origin: [f64; 3],
) -> [Array2<f64>; 3] {
    let count = orbitals.len();
    let groups = group_shells(orbitals);
    let mut dipoles = [
        Array2::<f64>::zeros((count, count)),
        Array2::<f64>::zeros((count, count)),
        Array2::<f64>::zeros((count, count)),
    ];

    for (left_index, left) in groups.iter().enumerate() {
        for right in groups.iter().skip(left_index) {
            let block = dipole_block(&left.shell, &right.shell, origin);
            for (left_component, &row) in left.ao_of_component.iter().enumerate() {
                for (right_component, &column) in right.ao_of_component.iter().enumerate() {
                    for axis in 0..3 {
                        let value = block[left_component][right_component][axis];
                        dipoles[axis][(row, column)] = value;
                        // The position operator is Hermitian in a real basis.
                        dipoles[axis][(column, row)] = value;
                    }
                }
            }
        }
    }
    dipoles
}
