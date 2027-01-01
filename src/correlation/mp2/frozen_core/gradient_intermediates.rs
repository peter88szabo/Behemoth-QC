//! Relaxed densities for a conventional frozen-core MP2 gradient.
//!
//! This module mirrors the validated AO-direct all-electron construction but
//! keeps active and complete occupied spaces distinct.  MP2 amplitudes span
//! only active occupied orbitals.  The RHF response and overlap-weight terms
//! span every occupied orbital, and the explicit core--active density required
//! by the frozen-orbital Lagrangian is inserted before the Z-vector source is
//! completed.

use std::time::Instant;

use anyhow::{anyhow, bail, Result};
use ndarray::{s, Array2, Array4};

use crate::correlation::mp2::dense_pair_contractions::{
    contract_amplitude_overlap, contract_amplitude_pairs,
};
use crate::correlation::mp2::gradient_options::Mp2GradientOptions;
use crate::correlation::mp2::gradient_result::Mp2GradientTimings;
use crate::hamiltonian::hartree_fock::response::{
    apply_rhf_orbital_hessian, build_rhf_two_electron_operator, rhf_orbital_hessian_gap_diagonal,
};
use crate::hamiltonian::hartree_fock::RhfResult;
use crate::integrals::ao_to_mo::transform_ao_eri_block_with_memory;
use crate::numeric::krylov::{solve_with_pcg_and_gmres, KrylovOptions, KrylovReport};
use crate::numeric::linalg::{symmetrize_in_place_array2, Backend, LinAlg};

use super::gradient_pairs::FrozenCoreGradientPairs;

/// Frozen-core intermediates consumed by derivative-integral contractions.
pub(crate) struct FrozenCoreGradientIntermediates {
    pub first_stage_tbar: Array4<f64>,
    pub active_occupied_coefficients: Array2<f64>,
    pub w_prime: Array2<f64>,
    pub delta: Array2<f64>,
    pub core_active_density_norm: f64,
    pub z_vector_norm: f64,
    pub z_report: KrylovReport,
    pub timings: Mp2GradientTimings,
}

struct SharedYAndOverlapIntegrals {
    quarter_transformed_y: Array2<f64>,
    imat_ao: Array2<f64>,
}

/// Builds the stationary frozen-core MP2 one- and two-particle coefficients.
pub(crate) fn build_frozen_core_gradient_intermediates(
    reference: &RhfResult,
    pairs: &FrozenCoreGradientPairs,
    options: &Mp2GradientOptions,
    denominator_tolerance: f64,
    max_memory_mb: usize,
) -> Result<FrozenCoreGradientIntermediates> {
    let nocc = reference.occupied_orbitals;
    let nactive = pairs.active_occupied_orbitals();
    let nvir = pairs.virtual_orbitals();
    let nao = reference.molecular_orbitals.nrows();
    let nmo = reference.molecular_orbitals.ncols();
    if pairs.total_occupied_orbitals() != nocc || nocc + nvir != nmo {
        bail!("frozen-core MP2 pair data and RHF orbital spaces do not match");
    }

    let linalg = LinAlg::new(Backend::Auto)?;
    let occupied = reference
        .molecular_orbitals
        .slice(s![.., 0..nocc])
        .to_owned();
    let virtuals = reference
        .molecular_orbitals
        .slice(s![.., nocc..nmo])
        .to_owned();
    let active_occupied =
        selected_columns(&reference.molecular_orbitals, pairs.active_occupied_mos());

    let amplitude_back_start = Instant::now();
    let first_stage_tbar = back_transform_virtual_amplitudes(pairs, &virtuals, &linalg)?;
    let amplitude_back_transformation_seconds = amplitude_back_start.elapsed().as_secs_f64();

    let dense_start = Instant::now();
    let core_active_density =
        pairs.core_active_density(&reference.orbital_energies, denominator_tolerance)?;
    let core_active_density_norm = core_active_density
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    let (mut x, a_oo, mut y) = build_dense_intermediates(
        reference,
        pairs,
        &occupied,
        &active_occupied,
        &virtuals,
        &linalg,
    )?;

    // P(K,i) is a genuine occupied--occupied correlation density.  Transform
    // it into the AO representation and add it before constructing G(P), the
    // Z-vector source, and the energy-weighted overlap density.
    let core_active_ao = transform_square(&occupied, &core_active_density, &linalg);
    x += &core_active_ao;
    symmetrize_in_place_array2(&mut x);
    let dense_intermediate_seconds = dense_start.elapsed().as_secs_f64();

    let quarter_start = Instant::now();
    let shared_integrals = build_shared_y_and_overlap_integrals(
        reference,
        pairs,
        &occupied,
        &active_occupied,
        &linalg,
        max_memory_mb,
    )?;
    y += &shared_integrals.quarter_transformed_y;
    let quarter_transformed_y_seconds = quarter_start.elapsed().as_secs_f64();

    // The response source is defined on all occupied--virtual rotations.  The
    // active-only amplitude terms populate their proper columns, while G(x)
    // carries the new core--active density into the complete RHF response.
    let fock_occ = linalg.matmul(&reference.fock, &occupied);
    let fock_occ_a = linalg.matmul(&fock_occ, &a_oo);
    let gx = build_rhf_two_electron_operator(reference, &x)?;
    let gx_occ = linalg.matmul(&gx, &occupied);
    for mu in 0..nao {
        for occupied_mo in 0..nocc {
            y[(mu, occupied_mo)] +=
                -4.0 * fock_occ_a[(mu, occupied_mo)] + 4.0 * gx_occ[(mu, occupied_mo)];
        }
    }

    let z_start = Instant::now();
    let source = linalg.matmul_views(virtuals.t(), y.view());
    let source_values = source
        .as_slice()
        .ok_or_else(|| anyhow!("frozen-core MP2 Z-vector source is not contiguous"))?;
    let diagonal = rhf_orbital_hessian_gap_diagonal(reference);
    let solution = solve_with_pcg_and_gmres(
        source_values,
        &diagonal,
        options.z_preconditioner_floor,
        KrylovOptions {
            maximum_iterations: options.z_maximum_iterations,
            relative_tolerance: options.z_relative_tolerance,
            maximum_tolerance: options.z_maximum_tolerance,
            gmres_restart: options.z_gmres_restart,
        },
        |trial| {
            let trial = Array2::from_shape_vec((nvir, nocc), trial.to_vec()).map_err(|error| {
                anyhow!("could not shape frozen-core RHF response trial: {error}")
            })?;
            let sigma = apply_rhf_orbital_hessian(reference, &trial)?;
            Ok(sigma.into_raw_vec())
        },
    )?;
    if solution.report.relative_residual >= options.z_relative_tolerance
        || solution.report.maximum_residual >= options.z_maximum_tolerance
    {
        bail!(
            "frozen-core MP2 Z-vector did not converge: relative residual {:.3e}, maximum residual {:.3e}",
            solution.report.relative_residual,
            solution.report.maximum_residual
        );
    }
    let z_vo = Array2::from_shape_vec((nvir, nocc), solution.vector)
        .map_err(|error| anyhow!("could not shape frozen-core MP2 Z vector: {error}"))?;
    let z_vector_norm = z_vo.iter().map(|value| value * value).sum::<f64>().sqrt();
    let z_vector_seconds = z_start.elapsed().as_secs_f64();

    let effective_start = Instant::now();
    let z = symmetric_vo_ao_matrix(&virtuals, &z_vo, &occupied, &linalg)?;
    let mut delta = &reference.density + &x - &z;
    let mut w = build_relaxed_overlap_weight(
        reference,
        &shared_integrals.imat_ao,
        &x,
        &z,
        &occupied,
        &linalg,
    )?;
    symmetrize_in_place_array2(&mut w);
    symmetrize_in_place_array2(&mut delta);
    let effective_density_seconds = effective_start.elapsed().as_secs_f64();

    Ok(FrozenCoreGradientIntermediates {
        first_stage_tbar,
        active_occupied_coefficients: active_occupied,
        w_prime: w,
        delta,
        core_active_density_norm,
        z_vector_norm,
        z_report: solution.report,
        timings: Mp2GradientTimings {
            pair_integral_transformation_seconds: pairs.transformation_seconds(),
            amplitude_formation_seconds: pairs.amplitude_formation_seconds(),
            amplitude_back_transformation_seconds,
            dense_intermediate_seconds,
            quarter_transformed_y_seconds,
            z_vector_seconds,
            effective_density_seconds,
            ..Mp2GradientTimings::default()
        },
    })
}

/// Builds active-amplitude contributions to X, A, and the first Y term.
fn build_dense_intermediates(
    reference: &RhfResult,
    pairs: &FrozenCoreGradientPairs,
    occupied: &Array2<f64>,
    active_occupied: &Array2<f64>,
    virtuals: &Array2<f64>,
    linalg: &LinAlg,
) -> Result<(Array2<f64>, Array2<f64>, Array2<f64>)> {
    let nocc = pairs.total_occupied_orbitals();
    let nactive = pairs.active_occupied_orbitals();
    let nvir = pairs.virtual_orbitals();
    let nao = virtuals.nrows();
    // The active-space amplitude contractions are the only fifth-order
    // gradient steps that are not already matrix products. The shared kernel
    // evaluates them with large GEMMs distributed over occupied-index tasks.
    let (mut x1_vv, q_vo) = contract_amplitude_pairs(
        pairs.spin_adapted_amplitude_block(),
        pairs.amplitude_block(),
        pairs.kvo_block(),
        linalg,
    )?;
    let active_overlap = contract_amplitude_overlap(
        pairs.spin_adapted_amplitude_block(),
        pairs.amplitude_block(),
        linalg,
    )?;

    // A is expressed over the full occupied space, so the active block is
    // scattered back onto its parent molecular-orbital indices.
    let mut a_oo = Array2::<f64>::zeros((nocc, nocc));
    for (i, &i_mo) in pairs.active_occupied_mos().iter().enumerate() {
        for (k, &k_mo) in pairs.active_occupied_mos().iter().enumerate() {
            a_oo[(i_mo, k_mo)] = active_overlap[(i, k)];
        }
    }
    symmetrize_in_place_array2(&mut x1_vv);
    symmetrize_in_place_array2(&mut a_oo);

    let x1 = transform_square(virtuals, &x1_vv, linalg);
    let occupied_a = linalg.matmul(occupied, &a_oo);
    let occupied_a_occupied =
        linalg.matmul_transpose_right_views(occupied_a.view(), occupied.view());
    let mut x = Array2::<f64>::zeros((nao, nao));
    for mu in 0..nao {
        for nu in 0..nao {
            x[(mu, nu)] = 2.0 * (x1[(mu, nu)] - occupied_a_occupied[(mu, nu)]);
        }
    }
    symmetrize_in_place_array2(&mut x);

    let overlap_virtual = linalg.matmul(&reference.overlap, virtuals);
    let overlap_virtual_q = linalg.matmul(&overlap_virtual, &q_vo);
    let mut y = Array2::<f64>::zeros((nao, nocc));
    for mu in 0..nao {
        for occupied_mo in 0..nocc {
            y[(mu, occupied_mo)] = -4.0 * overlap_virtual_q[(mu, occupied_mo)];
        }
    }

    if active_occupied.dim() != (nao, nactive) {
        bail!("active occupied coefficient block has an unexpected dimension");
    }
    Ok((x, a_oo, y))
}

/// Forms amplitude-dependent orbital-source and overlap-weight integrals.
fn build_shared_y_and_overlap_integrals(
    reference: &RhfResult,
    pairs: &FrozenCoreGradientPairs,
    occupied: &Array2<f64>,
    active_occupied: &Array2<f64>,
    linalg: &LinAlg,
    max_memory_mb: usize,
) -> Result<SharedYAndOverlapIntegrals> {
    let packed = reference
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .ok_or_else(|| anyhow!("frozen-core overlap weight requires retained packed AO ERIs"))?;
    let nao = reference.molecular_orbitals.nrows();
    let nmo = reference.molecular_orbitals.ncols();
    let nocc = pairs.total_occupied_orbitals();
    let nactive = pairs.active_occupied_orbitals();
    let nvir = pairs.virtual_orbitals();
    if nocc + nvir != nmo
        || occupied.dim() != (nao, nocc)
        || active_occupied.dim() != (nao, nactive)
    {
        bail!("shared frozen-core Y/W intermediates have inconsistent dimensions");
    }

    // One AO unit-vector block leaves the last transformed index in the AO
    // representation.  The full occupied and full MO ranges are necessary:
    // frozen orbitals do not occur in amplitudes, but they do occur in the
    // orbital Lagrangian and overlap-weight blocks.
    let mut mixed_coefficients = Array2::<f64>::zeros((nao, nmo + nao));
    for mu in 0..nao {
        for orbital in 0..nmo {
            mixed_coefficients[(mu, orbital)] = reference.molecular_orbitals[(mu, orbital)];
        }
        mixed_coefficients[(mu, nmo + mu)] = 1.0;
    }
    let mixed_eris = transform_ao_eri_block_with_memory(
        packed,
        &mixed_coefficients,
        nocc..nmo,
        0..nocc,
        0..nmo,
        nmo..nmo + nao,
        max_memory_mb,
    )?;

    let first_columns = nactive * nactive * nvir;
    let mut first_integrals = Array2::<f64>::zeros((nao, first_columns));
    let mut first_amplitudes = Array2::<f64>::zeros((nvir, first_columns));
    for (i, &i_mo) in pairs.active_occupied_mos().iter().enumerate() {
        for (j, &j_mo) in pairs.active_occupied_mos().iter().enumerate() {
            for b in 0..nvir {
                let column = (i * nactive + j) * nvir + b;
                for p in 0..nao {
                    first_integrals[(p, column)] = mixed_eris[(b, j_mo, i_mo, p)];
                }
                for a in 0..nvir {
                    first_amplitudes[(a, column)] = pairs.tbar(i, j, a, b);
                }
            }
        }
    }
    let first_ao_virtual =
        linalg.matmul_transpose_right_views(first_integrals.view(), first_amplitudes.view());
    let virtuals = reference.molecular_orbitals.slice(s![.., nocc..nmo]);
    let first_ao = linalg.matmul_transpose_right_views(first_ao_virtual.view(), virtuals.view());

    let second_columns = nactive * nvir * nvir;
    let mut second_integrals = Array2::<f64>::zeros((nao, second_columns));
    let mut second_amplitudes = Array2::<f64>::zeros((nactive, second_columns));
    for (j, &j_mo) in pairs.active_occupied_mos().iter().enumerate() {
        for a in 0..nvir {
            for b in 0..nvir {
                let column = (j * nvir + a) * nvir + b;
                for p in 0..nao {
                    second_integrals[(p, column)] = mixed_eris[(b, j_mo, nocc + a, p)];
                }
                for i in 0..nactive {
                    second_amplitudes[(i, column)] = pairs.tbar(i, j, a, b);
                }
            }
        }
    }
    let second_ao_active =
        linalg.matmul_transpose_right_views(second_integrals.view(), second_amplitudes.view());
    let second_ao =
        linalg.matmul_transpose_right_views(second_ao_active.view(), active_occupied.view());

    let mut imat_ao = Array2::<f64>::zeros((nao, nao));
    let mut quarter_transformed_y = Array2::<f64>::zeros((nao, nocc));
    for p in 0..nao {
        for (i, &i_mo) in pairs.active_occupied_mos().iter().enumerate() {
            quarter_transformed_y[(p, i_mo)] = 4.0 * second_ao_active[(p, i)];
        }
        for q in 0..nao {
            imat_ao[(p, q)] = 2.0 * (first_ao[(p, q)] + second_ao[(p, q)]);
        }
    }

    Ok(SharedYAndOverlapIntegrals {
        quarter_transformed_y,
        imat_ao,
    })
}

/// Completes the total energy-weighted AO density for overlap derivatives.
fn build_relaxed_overlap_weight(
    reference: &RhfResult,
    imat_ao: &Array2<f64>,
    x: &Array2<f64>,
    z: &Array2<f64>,
    occupied: &Array2<f64>,
    linalg: &LinAlg,
) -> Result<Array2<f64>> {
    let nao = reference.molecular_orbitals.nrows();
    let nmo = reference.molecular_orbitals.ncols();
    let nocc = reference.occupied_orbitals;
    if imat_ao.dim() != (nao, nao)
        || x.dim() != (nao, nao)
        || z.dim() != (nao, nao)
        || occupied.dim() != (nao, nocc)
    {
        bail!("frozen-core overlap-weight intermediates have inconsistent dimensions");
    }

    let coefficients = &reference.molecular_orbitals;
    let left = linalg.matmul_views(coefficients.t(), imat_ao.view());
    let left_overlap = linalg.matmul(&left, &reference.overlap);
    let mut imat_mo = linalg.matmul(&left_overlap, coefficients);
    imat_mo.mapv_inplace(|value| -value);
    for a in nocc..nmo {
        for i in 0..nocc {
            imat_mo[(a, i)] = imat_mo[(i, a)];
        }
    }
    let coefficient_imat = linalg.matmul(coefficients, &imat_mo);
    let imat = linalg.matmul_transpose_right_views(coefficient_imat.view(), coefficients.view());

    let relaxed_correlation = x - z;
    let overlap_relaxed = linalg.matmul(&reference.overlap, &relaxed_correlation);
    let overlap_relaxed_overlap = linalg.matmul(&overlap_relaxed, &reference.overlap);
    let mo_left = linalg.matmul_views(coefficients.t(), overlap_relaxed_overlap.view());
    let relaxed_mo = linalg.matmul(&mo_left, coefficients);
    let mut zeta_mo = Array2::<f64>::zeros((nmo, nmo));
    for p in 0..nmo {
        for q in 0..nmo {
            let factor = if p < nocc && q >= nocc {
                reference.orbital_energies[p]
            } else if q < nocc && p >= nocc {
                reference.orbital_energies[q]
            } else {
                0.5 * (reference.orbital_energies[p] + reference.orbital_energies[q])
            };
            zeta_mo[(p, q)] = factor * relaxed_mo[(p, q)];
        }
    }
    let coefficient_zeta = linalg.matmul(coefficients, &zeta_mo);
    let zeta = linalg.matmul_transpose_right_views(coefficient_zeta.view(), coefficients.view());

    let doubled_relaxed = relaxed_correlation.mapv(|value| 2.0 * value);
    let relaxed_potential = build_rhf_two_electron_operator(reference, &doubled_relaxed)?;
    let occupied_density = reference.density.mapv(|value| 0.5 * value);
    let left_potential = linalg.matmul(&occupied_density, &relaxed_potential);
    let overlap_potential = linalg.matmul(&left_potential, &occupied_density);

    let mut weight = Array2::<f64>::zeros((nao, nao));
    for mu in 0..nao {
        for nu in 0..nao {
            let mut rhf_energy_weighted_density = 0.0;
            for i in 0..nocc {
                rhf_energy_weighted_density +=
                    2.0 * reference.orbital_energies[i] * occupied[(mu, i)] * occupied[(nu, i)];
            }
            weight[(mu, nu)] = -rhf_energy_weighted_density
                + 0.5 * (imat[(mu, nu)] + imat[(nu, mu)])
                - zeta[(mu, nu)]
                - overlap_potential[(mu, nu)];
        }
    }
    symmetrize_in_place_array2(&mut weight);
    Ok(weight)
}

fn back_transform_virtual_amplitudes(
    pairs: &FrozenCoreGradientPairs,
    virtuals: &Array2<f64>,
    linalg: &LinAlg,
) -> Result<Array4<f64>> {
    let nactive = pairs.active_occupied_orbitals();
    let nvir = pairs.virtual_orbitals();
    let nao = virtuals.nrows();
    let mut ao_tbar = Array4::<f64>::zeros((nactive, nactive, nao, nao));
    for i in 0..nactive {
        for j in 0..nactive {
            let tbar = Array2::from_shape_fn((nvir, nvir), |(a, b)| pairs.tbar(i, j, a, b));
            let transformed_tbar = transform_square(virtuals, &tbar, linalg);
            ao_tbar
                .slice_mut(s![i, j, .., ..])
                .assign(&transformed_tbar);
        }
    }
    Ok(ao_tbar)
}

fn selected_columns(coefficients: &Array2<f64>, indices: &[usize]) -> Array2<f64> {
    Array2::from_shape_fn((coefficients.nrows(), indices.len()), |(row, column)| {
        coefficients[(row, indices[column])]
    })
}

fn transform_square(
    coefficients: &Array2<f64>,
    matrix: &Array2<f64>,
    linalg: &LinAlg,
) -> Array2<f64> {
    let left = linalg.matmul(coefficients, matrix);
    linalg.matmul_transpose_right_views(left.view(), coefficients.view())
}

fn symmetric_vo_ao_matrix(
    virtuals: &Array2<f64>,
    vo: &Array2<f64>,
    occupied: &Array2<f64>,
    linalg: &LinAlg,
) -> Result<Array2<f64>> {
    if vo.dim() != (virtuals.ncols(), occupied.ncols()) {
        bail!("frozen-core virtual-occupied response matrix has an unexpected dimension");
    }
    let virtual_vo = linalg.matmul(virtuals, vo);
    let half = linalg.matmul_transpose_right_views(virtual_vo.view(), occupied.view());
    let mut symmetric = Array2::<f64>::zeros(half.dim());
    for mu in 0..half.nrows() {
        for nu in 0..half.ncols() {
            symmetric[(mu, nu)] = 0.5 * (half[(mu, nu)] + half[(nu, mu)]);
        }
    }
    Ok(symmetric)
}
