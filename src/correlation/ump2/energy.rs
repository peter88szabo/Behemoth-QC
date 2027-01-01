use anyhow::{bail, Result};
use ndarray::Array4;

/// One occupied-virtual block in the spin decomposition, in evaluation order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SpinBlock {
    AlphaAlpha,
    BetaBeta,
    AlphaBeta,
}

/// Internal spin-resolved UMP2 energy components before the public result is built.
pub(crate) struct UmpEnergyComponents {
    pub alpha_alpha: f64,
    pub beta_beta: f64,
    pub alpha_beta: f64,
    pub smallest_denominator: f64,
    pub excitation_terms: usize,
}

/// Evaluates the canonical UHF-reference (spin-unrestricted) MP2 energy.
/// `transform` supplies one owned (ia|jb) array in Hartree per spin block.
/// Each temporary is dropped at the end of its sector's statement, before
/// the next transformation starts. Only scalar sums and diagnostics survive.
///
/// This is a genuinely different formula from
/// [`super::super::mp2::energy::evaluate_closed_shell_mp2`], not a relabeling
/// of it. The closed-shell formula's `same_spin`/`opposite_spin` split is a
/// bookkeeping identity specific to doubly-occupied RHF orbitals (each
/// spatial pair maps to one same-spin-shaped and one opposite-spin-shaped
/// contribution); it is not the spin-orbital decomposition and must not be
/// imported into this module by analogy. The formula actually used here is
/// the standard three-spin-sector UMP2 expression (see e.g. Szabo & Ostlund,
/// *Modern Quantum Chemistry*, or Aikens et al., *Theor. Chem. Acc.* **110**,
/// 233 (2003), whose spin-orbital form spin-integrates to this):
///
/// ```text
///   E_aa = 1/4 sum_{ij in occ_a, ab in vir_a} [(ia|jb) - (ib|ja)]^2 / (e_i^a+e_j^a-e_a^a-e_b^a)
///   E_bb = 1/4 sum_{ij in occ_b, ab in vir_b} [(ia|jb) - (ib|ja)]^2 / (e_i^b+e_j^b-e_a^b-e_b^b)
///   E_ab =     sum_{i in occ_a, j in occ_b, a in vir_a, b in vir_b} (ia|jb)^2 / (e_i^a+e_j^b-e_a^a-e_b^b)
/// ```
///
/// with chemists'-notation integrals throughout, matching this crate's
/// existing convention. The same-spin sectors sum over *all* (i,j) and
/// (a,b) pairs (not `i > j`/`a > b`), so the `1/4` prefactor is required to
/// avoid quadruple-counting each unique double excitation; the opposite-spin
/// sector needs no such factor and no antisymmetrization, since alpha and
/// beta occupied/virtual orbitals are already distinguishable and the
/// exchange integral between orthogonal spin functions is exactly zero.
///
/// For a closed-shell reference described in the trivial UHF limit (alpha
/// orbitals identical to beta orbitals), `alpha_alpha + beta_beta +
/// alpha_beta` here must reproduce
/// `evaluate_closed_shell_mp2`'s `opposite_spin + same_spin` to numerical
/// precision -- this equivalence is the primary correctness test for this
/// function (see `tests.rs`), directly following the implementation notes'
/// own discipline of reproducing an existing, trusted energy from the same
/// class of tensors before trusting a new formula.
#[allow(clippy::too_many_arguments)]
pub(super) fn evaluate_unrestricted_mp2(
    mut transform: impl FnMut(SpinBlock) -> Result<Array4<f64>>,
    alpha_orbital_energies: &[f64],
    beta_orbital_energies: &[f64],
    alpha_occupied: usize,
    frozen_alpha_occupied: usize,
    beta_occupied: usize,
    frozen_beta_occupied: usize,
    denominator_tolerance: f64,
) -> Result<UmpEnergyComponents> {
    let (alpha_alpha, smallest_aa, terms_aa) = same_spin_sector(
        &transform(SpinBlock::AlphaAlpha)?,
        alpha_orbital_energies,
        alpha_occupied,
        frozen_alpha_occupied,
        denominator_tolerance,
    )?;
    let (beta_beta, smallest_bb, terms_bb) = same_spin_sector(
        &transform(SpinBlock::BetaBeta)?,
        beta_orbital_energies,
        beta_occupied,
        frozen_beta_occupied,
        denominator_tolerance,
    )?;
    let (alpha_beta, smallest_ab, terms_ab) = opposite_spin_sector(
        &transform(SpinBlock::AlphaBeta)?,
        alpha_orbital_energies,
        beta_orbital_energies,
        alpha_occupied,
        frozen_alpha_occupied,
        beta_occupied,
        frozen_beta_occupied,
        denominator_tolerance,
    )?;

    Ok(UmpEnergyComponents {
        alpha_alpha,
        beta_beta,
        alpha_beta,
        smallest_denominator: smallest_aa.min(smallest_bb).min(smallest_ab),
        excitation_terms: terms_aa + terms_bb + terms_ab,
    })
}

/// One same-spin sector (alpha-alpha or beta-beta): unrestricted sum over
/// all occupied and virtual pairs, antisymmetrized integral, `1/4` prefactor.
pub(crate) fn same_spin_sector(
    eris: &Array4<f64>,
    orbital_energies: &[f64],
    occupied: usize,
    frozen_occupied: usize,
    denominator_tolerance: f64,
) -> Result<(f64, f64, usize)> {
    let correlated_occupied = occupied - frozen_occupied;
    let virtual_orbitals = orbital_energies.len() - occupied;
    if eris.dim()
        != (
            correlated_occupied,
            virtual_orbitals,
            correlated_occupied,
            virtual_orbitals,
        )
    {
        bail!("UMP2 same-spin ERI block has an unexpected dimension");
    }

    let mut energy = 0.0;
    let mut smallest_denominator = f64::INFINITY;
    let mut excitation_terms = 0usize;
    for i_local in 0..correlated_occupied {
        let i_mo = frozen_occupied + i_local;
        for j_local in 0..correlated_occupied {
            let j_mo = frozen_occupied + j_local;
            for a_local in 0..virtual_orbitals {
                let a_mo = occupied + a_local;
                for b_local in 0..virtual_orbitals {
                    let b_mo = occupied + b_local;
                    let denominator = orbital_energies[i_mo] + orbital_energies[j_mo]
                        - orbital_energies[a_mo]
                        - orbital_energies[b_mo];
                    check_denominator(denominator, denominator_tolerance, i_mo, j_mo, a_mo, b_mo)?;
                    smallest_denominator = smallest_denominator.min(denominator.abs());

                    let coulomb = eris[(i_local, a_local, j_local, b_local)];
                    let exchange = eris[(i_local, b_local, j_local, a_local)];
                    let antisymmetrized = coulomb - exchange;
                    energy += antisymmetrized * antisymmetrized / denominator;
                    excitation_terms += 1;
                }
            }
        }
    }
    Ok((0.25 * energy, smallest_denominator, excitation_terms))
}

/// The alpha-beta (opposite-spin) sector: Coulomb-only, no restriction and
/// no antisymmetrization needed since alpha and beta indices are already
/// distinguishable and the cross-spin exchange integral vanishes exactly.
#[allow(clippy::too_many_arguments)]
pub(crate) fn opposite_spin_sector(
    eris: &Array4<f64>,
    alpha_orbital_energies: &[f64],
    beta_orbital_energies: &[f64],
    alpha_occupied: usize,
    frozen_alpha_occupied: usize,
    beta_occupied: usize,
    frozen_beta_occupied: usize,
    denominator_tolerance: f64,
) -> Result<(f64, f64, usize)> {
    let correlated_alpha_occupied = alpha_occupied - frozen_alpha_occupied;
    let alpha_virtual_orbitals = alpha_orbital_energies.len() - alpha_occupied;
    let correlated_beta_occupied = beta_occupied - frozen_beta_occupied;
    let beta_virtual_orbitals = beta_orbital_energies.len() - beta_occupied;
    if eris.dim()
        != (
            correlated_alpha_occupied,
            alpha_virtual_orbitals,
            correlated_beta_occupied,
            beta_virtual_orbitals,
        )
    {
        bail!("UMP2 alpha-beta ERI block has an unexpected dimension");
    }

    let mut energy = 0.0;
    let mut smallest_denominator = f64::INFINITY;
    let mut excitation_terms = 0usize;
    for i_local in 0..correlated_alpha_occupied {
        let i_mo = frozen_alpha_occupied + i_local;
        for a_local in 0..alpha_virtual_orbitals {
            let a_mo = alpha_occupied + a_local;
            for j_local in 0..correlated_beta_occupied {
                let j_mo = frozen_beta_occupied + j_local;
                for b_local in 0..beta_virtual_orbitals {
                    let b_mo = beta_occupied + b_local;
                    let denominator = alpha_orbital_energies[i_mo] + beta_orbital_energies[j_mo]
                        - alpha_orbital_energies[a_mo]
                        - beta_orbital_energies[b_mo];
                    check_denominator(denominator, denominator_tolerance, i_mo, j_mo, a_mo, b_mo)?;
                    smallest_denominator = smallest_denominator.min(denominator.abs());

                    let coulomb = eris[(i_local, a_local, j_local, b_local)];
                    energy += coulomb * coulomb / denominator;
                    excitation_terms += 1;
                }
            }
        }
    }
    Ok((energy, smallest_denominator, excitation_terms))
}

fn check_denominator(
    denominator: f64,
    tolerance: f64,
    i_mo: usize,
    j_mo: usize,
    a_mo: usize,
    b_mo: usize,
) -> Result<()> {
    if denominator.abs() < tolerance {
        bail!(
            "UMP2 denominator below tolerance for orbitals i={}, j={}, a={}, b={}: {:.6e} Hartree",
            i_mo + 1,
            j_mo + 1,
            a_mo + 1,
            b_mo + 1,
            denominator
        );
    }
    Ok(())
}
