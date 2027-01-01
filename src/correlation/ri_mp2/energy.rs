//! Frozen-core closed-shell RI-MP2 occupied-pair energy sweep.

use anyhow::{bail, Result};
use ndarray::{s, Array2};
use rayon::prelude::*;

use crate::correlation::mp2::frozen_core::FrozenCoreOrbitalSpaces;
use crate::numeric::linalg::{Backend, LinAlg};

/// Spin-resolved correlation energy and denominator diagnostics.
pub(crate) struct RiEnergyComponents {
    pub(crate) opposite_spin: f64,
    pub(crate) same_spin: f64,
    pub(crate) smallest_denominator: f64,
    pub(crate) excitation_terms: usize,
}

/// Forms each virtual-pair matrix K(i,j) = B(i) B(j) transpose by GEMM.
///
/// The energy is Eq. 1 of Hattig, Hellweg, and Kohn, Phys. Chem. Chem. Phys.
/// 8, 1159 (2006), DOI 10.1039/B515355G, expressed with Behemoth's negative
/// canonical denominator. The fitted integrals are their Eqs. 2 through 4.
pub(crate) fn evaluate_ri_mp2_energy(
    whitened_active_ov: &Array2<f64>,
    orbital_energies: &[f64],
    spaces: &FrozenCoreOrbitalSpaces,
    denominator_tolerance: f64,
) -> Result<RiEnergyComponents> {
    let occupied = spaces.active_occupied();
    let virtuals = spaces.active_virtual();
    let nocc = occupied.len();
    let nvir = virtuals.len();
    if whitened_active_ov.nrows() != nocc * nvir {
        bail!("RI occupied-virtual factor block has an unexpected number of rows");
    }
    if orbital_energies.len() != spaces.total_orbitals() {
        bail!("RI-MP2 orbital energies do not match the orbital partition");
    }

    // Hattig et al., DOI 10.1039/B515355G, identify occupied pairs as the
    // independent parallel work unit. A one-worker pool deliberately retains
    // the original scalar accumulation order and therefore its single-core
    // numerical result.
    if rayon::current_num_threads() > 1 && nocc > 1 {
        let partials = (0..nocc * nocc)
            .into_par_iter()
            .map(|pair| {
                evaluate_occupied_pair(
                    pair / nocc,
                    pair % nocc,
                    whitened_active_ov,
                    orbital_energies,
                    occupied,
                    virtuals,
                    denominator_tolerance,
                )
            })
            .collect::<Vec<_>>();
        let mut total = RiEnergyComponents {
            opposite_spin: 0.0,
            same_spin: 0.0,
            smallest_denominator: f64::INFINITY,
            excitation_terms: 0,
        };
        for partial in partials {
            let partial = partial?;
            total.opposite_spin += partial.opposite_spin;
            total.same_spin += partial.same_spin;
            total.smallest_denominator =
                total.smallest_denominator.min(partial.smallest_denominator);
            total.excitation_terms += partial.excitation_terms;
        }
        return Ok(total);
    }

    let linalg = LinAlg::new(Backend::Auto)?;
    let mut total = RiEnergyComponents {
        opposite_spin: 0.0,
        same_spin: 0.0,
        smallest_denominator: f64::INFINITY,
        excitation_terms: 0,
    };
    for (i, &i_mo) in occupied.iter().enumerate() {
        let factors_i = whitened_active_ov.slice(s![i * nvir..(i + 1) * nvir, ..]);
        for (j, &j_mo) in occupied.iter().enumerate() {
            let factors_j = whitened_active_ov.slice(s![j * nvir..(j + 1) * nvir, ..]);
            let integrals = linalg.matmul_transpose_right_views(factors_i.view(), factors_j.view());
            for (a, &a_mo) in virtuals.iter().enumerate() {
                for (b, &b_mo) in virtuals.iter().enumerate() {
                    let denominator = orbital_energies[i_mo] + orbital_energies[j_mo]
                        - orbital_energies[a_mo]
                        - orbital_energies[b_mo];
                    let magnitude = denominator.abs();
                    validate_denominator(
                        magnitude,
                        denominator,
                        denominator_tolerance,
                        i_mo,
                        j_mo,
                        a_mo,
                        b_mo,
                    )?;
                    total.smallest_denominator = total.smallest_denominator.min(magnitude);
                    let coulomb = integrals[(a, b)];
                    let exchange = integrals[(b, a)];
                    total.opposite_spin += coulomb * coulomb / denominator;
                    total.same_spin += coulomb * (coulomb - exchange) / denominator;
                    total.excitation_terms += 1;
                }
            }
        }
    }
    Ok(total)
}

fn evaluate_occupied_pair(
    i: usize,
    j: usize,
    factors: &Array2<f64>,
    orbital_energies: &[f64],
    occupied: &[usize],
    virtuals: &[usize],
    denominator_tolerance: f64,
) -> Result<RiEnergyComponents> {
    let nvir = virtuals.len();
    let linalg = LinAlg::new(Backend::Auto)?;
    let factors_i = factors.slice(s![i * nvir..(i + 1) * nvir, ..]);
    let factors_j = factors.slice(s![j * nvir..(j + 1) * nvir, ..]);
    let integrals = linalg.matmul_transpose_right_views(factors_i.view(), factors_j.view());
    let i_mo = occupied[i];
    let j_mo = occupied[j];
    let mut result = RiEnergyComponents {
        opposite_spin: 0.0,
        same_spin: 0.0,
        smallest_denominator: f64::INFINITY,
        excitation_terms: 0,
    };
    for (a, &a_mo) in virtuals.iter().enumerate() {
        for (b, &b_mo) in virtuals.iter().enumerate() {
            let denominator = orbital_energies[i_mo] + orbital_energies[j_mo]
                - orbital_energies[a_mo]
                - orbital_energies[b_mo];
            let magnitude = denominator.abs();
            validate_denominator(
                magnitude,
                denominator,
                denominator_tolerance,
                i_mo,
                j_mo,
                a_mo,
                b_mo,
            )?;
            result.smallest_denominator = result.smallest_denominator.min(magnitude);
            let coulomb = integrals[(a, b)];
            let exchange = integrals[(b, a)];
            result.opposite_spin += coulomb * coulomb / denominator;
            result.same_spin += coulomb * (coulomb - exchange) / denominator;
            result.excitation_terms += 1;
        }
    }
    Ok(result)
}

#[allow(clippy::too_many_arguments)]
fn validate_denominator(
    magnitude: f64,
    denominator: f64,
    tolerance: f64,
    i: usize,
    j: usize,
    a: usize,
    b: usize,
) -> Result<()> {
    if magnitude < tolerance {
        bail!(
            "RI-MP2 denominator below tolerance for orbitals i={}, j={}, a={}, b={}: {:.6e} Hartree",
            i + 1,
            j + 1,
            a + 1,
            b + 1,
            denominator
        );
    }
    Ok(())
}
