//! The closed-shell meta-GGA forms of Furche Eq. (25)'s `V_xc^(xi) P` and
//! `f_xc^(xi) (X+Y)(X+Y)`.
//!
//! The restricted counterpart of [`super::super::uks::mgga_kernel_gradient`],
//! and the tau-dependent counterpart of [`super::kernel_gradient`]. Closing the
//! shell collapses every spin index: the polarized file carries two densities,
//! three gradient invariants and two taus, this one carries a total of each.
//!
//! # The two integrands
//!
//! Write `n` for the density each term is contracted against, `m` for the
//! variation of `sigma = |grad rho|^2`, and `k` for the *tau* of that density,
//! `k = 1/2 sum n_{mu nu} grad chi_mu . grad chi_nu`. Then
//!
//! ```text
//! trace(P V_xc) = integral w [ f_rho n + f_sigma m + f_tau k ]
//! <n|K|n>       = integral w [ dv_rho n + dv_sigma m + dv_tau k + f_sigma s ]
//! ```
//!
//! with `m = 2 grad(rho) . grad(n)` and `s = 2 |grad n|^2`.
//!
//! # The term that is easy to lose
//!
//! `f_sigma s` in the second integrand has no counterpart in the first, and
//! omitting it is invisible except through the quadrature-weight derivative.
//! It arises because the kernel's axis weight carries `2 f_sigma grad n`, and
//! that meets `grad n` again on the second contraction. There is no tau
//! counterpart: `k` is built from the direction alone and does not depend on
//! the ground-state gradient at all.
//!
//! # The tau contraction
//!
//! The value and gradient rows contract exactly as a GGA's do. The tau row does
//! not, and it is why this file needs the AO Hessian for a second purpose. With
//! `k_M = 1/2 sum M_{mu nu} grad chi_mu . grad chi_nu`, moving atom `A` gives
//!
//! ```text
//! d k_M / d xi_A = - sum_{mu in A} sum_i H_mu[xi, i] (M grad_i chi)_mu
//! ```
//!
//! The factor is **minus one**, not minus two: tau's defining one half cancels
//! the doubling that a symmetric `M` would otherwise contribute. This is the
//! same rule the restricted ground-state gradient already uses in
//! [`super::gradient`], stated there against MRCC's `grtau`.

use anyhow::{bail, Context, Result};
use ndarray::{Array2, Axis};
use rayon::prelude::*;

use super::super::ao_grid::PreparedAoBasis;
use super::super::functionals::{
    MggaFunctional, MggaKernelFunctional, MggaOutput, MggaThirdDerivativeFunctional,
    RestrictedMggaKernelOutput,
};
use super::super::molecular_grid::MolecularGrid;
use super::super::partition::{BeckeGradientScratch, BeckePartition};
use super::kernel_gradient::XcGradientTerm;
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;
use crate::numeric::blas_threads::SingleThreadedBlas;
use crate::numeric::linalg::{Backend, LinAlg};

const AO_SCREENING_THRESHOLD: f64 = 1.0e-14;

/// The geometric derivative of the restricted meta-GGA kernel contracted twice
/// with the transition density.
#[allow(clippy::too_many_arguments)]
pub fn restricted_mgga_kernel_geometric_gradient<F>(
    molecule: &Molecule,
    representation: RhfBasisRepresentation,
    grid: &MolecularGrid,
    functional: &F,
    density: &Array2<f64>,
    transition: &Array2<f64>,
    atom_count: usize,
    partition: Option<&BeckePartition>,
) -> Result<Vec<[f64; 3]>>
where
    F: MggaThirdDerivativeFunctional,
{
    driver(
        molecule,
        representation,
        grid,
        functional,
        density,
        transition,
        atom_count,
        partition,
        XcGradientTerm::Kernel,
    )
}

/// The full geometric derivative of `trace(P V_xc[rho])`.
#[allow(clippy::too_many_arguments)]
pub fn restricted_mgga_potential_geometric_gradient<F>(
    molecule: &Molecule,
    representation: RhfBasisRepresentation,
    grid: &MolecularGrid,
    functional: &F,
    density: &Array2<f64>,
    difference: &Array2<f64>,
    atom_count: usize,
    partition: Option<&BeckePartition>,
) -> Result<Vec<[f64; 3]>>
where
    F: MggaThirdDerivativeFunctional,
{
    driver(
        molecule,
        representation,
        grid,
        functional,
        density,
        difference,
        atom_count,
        partition,
        XcGradientTerm::Potential,
    )
}

#[allow(clippy::too_many_arguments)]
fn driver<F>(
    molecule: &Molecule,
    representation: RhfBasisRepresentation,
    grid: &MolecularGrid,
    functional: &F,
    density: &Array2<f64>,
    transition: &Array2<f64>,
    atom_count: usize,
    partition: Option<&BeckePartition>,
    term: XcGradientTerm,
) -> Result<Vec<[f64; 3]>>
where
    F: MggaThirdDerivativeFunctional,
{
    let basis = PreparedAoBasis::new(molecule, representation)?;
    let number_of_aos = basis.number_of_aos();
    for matrix in [density, transition] {
        if matrix.dim() != (number_of_aos, number_of_aos) {
            bail!(
                "the restricted meta-GGA kernel gradient densities do not match the prepared \
                 AO basis"
            );
        }
    }
    if term == XcGradientTerm::Kernel && !functional.supports_restricted_third_derivatives() {
        bail!(
            "the exchange-correlation functional does not provide analytic third \
             derivatives, which the excited-state kernel gradient needs"
        );
    }
    let ao_atom_indices = basis.ao_atom_indices();
    let _blas_guard = SingleThreadedBlas::acquire();

    let batches: Vec<(usize, usize)> = (0..grid.len())
        .step_by(256)
        .map(|start| (start, (start + 256).min(grid.len())))
        .collect();
    let partials = batches
        .par_iter()
        .map(|&(start, end)| {
            batch(
                &basis,
                grid,
                functional,
                density,
                transition,
                &ao_atom_indices,
                atom_count,
                start,
                end,
                partition,
                term,
            )
        })
        .collect::<Result<Vec<_>>>()?;

    let mut total = vec![[0.0; 3]; atom_count];
    for partial in partials {
        for atom in 0..atom_count {
            for axis in 0..3 {
                total[atom][axis] += partial[atom][axis];
            }
        }
    }
    Ok(total)
}

/// Value, gradient and tau of one density on a grid batch, plus the
/// intermediate products the contraction needs.
struct Field {
    value: Vec<f64>,
    gradient: [Vec<f64>; 3],
    tau: Vec<f64>,
    /// `(M chi)_mu`, needed by every row.
    contracted: Array2<f64>,
    /// `(M grad_i chi)_mu`, needed by the tau row.
    contracted_gradient: [Array2<f64>; 3],
}

#[allow(clippy::too_many_arguments)]
fn batch<F>(
    basis: &PreparedAoBasis,
    grid: &MolecularGrid,
    functional: &F,
    density: &Array2<f64>,
    transition: &Array2<f64>,
    ao_atom_indices: &[usize],
    atom_count: usize,
    start: usize,
    end: usize,
    partition: Option<&BeckePartition>,
    term: XcGradientTerm,
) -> Result<Vec<[f64; 3]>>
where
    F: MggaThirdDerivativeFunctional,
{
    let point_count = end - start;
    let mut gradient = vec![[0.0; 3]; atom_count];
    let ao = basis.evaluate_batch_with_hessian(grid.batch(start..end));

    let mut active = Vec::new();
    for index in 0..ao.values.nrows() {
        let significant = ao
            .values
            .row(index)
            .iter()
            .any(|v| v.abs() > AO_SCREENING_THRESHOLD)
            || (0..3).any(|axis| {
                ao.gradient[axis]
                    .row(index)
                    .iter()
                    .any(|v| v.abs() > AO_SCREENING_THRESHOLD)
            });
        if significant {
            active.push(index);
        }
    }
    if active.is_empty() {
        return Ok(gradient);
    }
    let retained = active.len();

    let values = ao.values.select(Axis(0), &active);
    let ao_gradient = [
        ao.gradient[0].select(Axis(0), &active),
        ao.gradient[1].select(Axis(0), &active),
        ao.gradient[2].select(Axis(0), &active),
    ];
    let ao_hessian: Vec<Array2<f64>> = (0..6)
        .map(|component| ao.hessian[component].select(Axis(0), &active))
        .collect();
    // The symmetric Hessian's `(axis, direction)` component in packing
    // `xx, xy, xz, yy, yz, zz`.
    const HESSIAN: [[usize; 3]; 3] = [[0, 1, 2], [1, 3, 4], [2, 4, 5]];

    let screen = |matrix: &Array2<f64>| matrix.select(Axis(0), &active).select(Axis(1), &active);
    let screened: [Array2<f64>; 2] = [screen(density), screen(transition)];

    let linalg = LinAlg::new(Backend::Auto)
        .context("failed to initialize linear algebra for the restricted meta-GGA kernel gradient")?;
    let build_field = |matrix: &Array2<f64>| -> Field {
        let contracted = linalg.matmul(matrix, &values);
        let contracted_gradient: [Array2<f64>; 3] =
            std::array::from_fn(|axis| linalg.matmul(matrix, &ao_gradient[axis]));
        let mut value = vec![0.0; point_count];
        let mut field_gradient: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; point_count]);
        let mut tau = vec![0.0; point_count];
        for index in 0..retained {
            for point in 0..point_count {
                let c = contracted[(index, point)];
                value[point] += values[(index, point)] * c;
                for axis in 0..3 {
                    field_gradient[axis][point] += ao_gradient[axis][(index, point)] * c;
                    tau[point] += 0.5
                        * ao_gradient[axis][(index, point)]
                        * contracted_gradient[axis][(index, point)];
                }
            }
        }
        // Only the gradient row doubles.
        for component in &mut field_gradient {
            for entry in component.iter_mut() {
                *entry *= 2.0;
            }
        }
        Field {
            value,
            gradient: field_gradient,
            tau,
            contracted,
            contracted_gradient,
        }
    };
    let fields: Vec<Field> = screened.iter().map(build_field).collect();

    let dot = |left: &[Vec<f64>; 3], right: &[Vec<f64>; 3], point: usize| -> f64 {
        (0..3).map(|axis| left[axis][point] * right[axis][point]).sum()
    };
    let rho: Vec<f64> = fields[0].value.iter().map(|v| v.max(0.0)).collect();
    let tau_ground: Vec<f64> = fields[0].tau.iter().map(|v| v.max(0.0)).collect();
    let sigma: Vec<f64> = (0..point_count)
        .map(|p| dot(&fields[0].gradient, &fields[0].gradient, p).max(0.0))
        .collect();

    let mut potentials = vec![MggaOutput::default(); point_count];
    functional.evaluate_restricted_batch(&rho, &sigma, &tau_ground, &mut potentials);
    let mut kernels = vec![RestrictedMggaKernelOutput::default(); point_count];
    functional.evaluate_restricted_kernel_batch(&rho, &sigma, &tau_ground, &mut kernels)?;
    // The transition direction Q is fixed at this stage. Differentiate
    // the kernel term once with respect to the ground-state descriptors
    // using the same K[Q,Q] as in the coupled-response right-hand side.
    let curvature = if term == XcGradientTerm::Kernel {
        functional.evaluate_restricted_potential_curvature(
            &rho,
            &sigma,
            &tau_ground,
            &kernels,
            &|p| {
                (
                    std::array::from_fn(|axis| fields[0].gradient[axis][p]),
                    [
                        fields[1].value[p],
                        fields[1].gradient[0][p],
                        fields[1].gradient[1][p],
                        fields[1].gradient[2][p],
                        fields[1].tau[p],
                    ],
                )
            },
        )?
    } else {
        Vec::new()
    };
    // Per-point weights, one set per contracted density: value, three gradient
    // components, and tau.
    let mut value_weight: [Vec<f64>; 2] = std::array::from_fn(|_| vec![0.0; point_count]);
    let mut gradient_weight: [[Vec<f64>; 3]; 2] =
        std::array::from_fn(|_| std::array::from_fn(|_| vec![0.0; point_count]));
    let mut tau_weight: [Vec<f64>; 2] = std::array::from_fn(|_| vec![0.0; point_count]);
    let mut integrand = vec![0.0; point_count];

    for point in 0..point_count {
        let weight = grid.weights()[start + point];
        let kernel = kernels[point];
        let value = potentials[point];
        let f_rho = value.restricted_potential();
        let f_sigma = value.restricted_sigma_potential();
        let f_tau = value.restricted_tau_potential();
        let ground_gradient = &fields[0].gradient;
        let response_gradient = &fields[1].gradient;
        let n = fields[1].value[point];
        let k = fields[1].tau[point];

        // `m` is the variation of sigma along the direction; `s` is its own
        // slope, which only the kernel term needs.
        let m = 2.0 * dot(ground_gradient, response_gradient, point);
        let s = 2.0 * dot(response_gradient, response_gradient, point);

        let delta_v_rho =
            kernel.density_density * n + kernel.density_sigma * m + kernel.density_tau * k;
        let delta_v_sigma =
            kernel.density_sigma * n + kernel.sigma_sigma * m + kernel.sigma_tau * k;
        let delta_v_tau = kernel.density_tau * n + kernel.sigma_tau * m + kernel.tau_tau * k;

        // `Y`, the meta-GGA kernel's own axis weight.
        let axis_y = |axis: usize| -> f64 {
            2.0 * delta_v_sigma * ground_gradient[axis][point]
                + 2.0 * f_sigma * response_gradient[axis][point]
        };

        match term {
            XcGradientTerm::Potential => {
                integrand[point] = f_rho * n + f_sigma * m + f_tau * k;
                value_weight[0][point] = -2.0 * weight * delta_v_rho;
                value_weight[1][point] = -2.0 * weight * f_rho;
                tau_weight[0][point] = -weight * delta_v_tau;
                tau_weight[1][point] = -weight * f_tau;
                for axis in 0..3 {
                    // `W`, the ground-state potential's axis weight.
                    let w_coefficient = 2.0 * f_sigma * ground_gradient[axis][point];
                    gradient_weight[0][axis][point] = -2.0 * weight * axis_y(axis);
                    gradient_weight[1][axis][point] = -2.0 * weight * w_coefficient;
                }
            }
            XcGradientTerm::Kernel => {
                integrand[point] =
                    delta_v_rho * n + delta_v_sigma * m + delta_v_tau * k + f_sigma * s;

                let kqq = curvature[point];
                value_weight[0][point] = -2.0 * weight * kqq[0];
                value_weight[1][point] = -2.0 * weight * 2.0 * delta_v_rho;
                tau_weight[0][point] = -weight * kqq[4];
                tau_weight[1][point] = -weight * 2.0 * delta_v_tau;
                for axis in 0..3 {
                    // `Z`, the meta-GGA third derivative's axis weight.
                    gradient_weight[0][axis][point] = -2.0 * weight * kqq[1 + axis];
                    gradient_weight[1][axis][point] = -2.0 * weight * 2.0 * axis_y(axis);
                }
            }
        }
        if !value_weight
            .iter()
            .chain(tau_weight.iter())
            .all(|v| v[point].is_finite())
        {
            bail!(
                "the restricted meta-GGA kernel gradient weight is non-finite at grid point {}",
                start + point
            );
        }
    }

    // Two applications of the contraction rule.
    for which in 0..2 {
        let field = &fields[which];
        let point_value = &value_weight[which];
        let point_gradient = &gradient_weight[which];
        let point_tau = &tau_weight[which];
        let mut weighted = Array2::<f64>::zeros((retained, point_count));
        for index in 0..retained {
            for point in 0..point_count {
                weighted[(index, point)] = (0..3)
                    .map(|axis| point_gradient[axis][point] * ao_gradient[axis][(index, point)])
                    .sum();
            }
        }
        let beta = linalg.matmul(&screened[which], &weighted);
        for index in 0..retained {
            let atom = ao_atom_indices[active[index]];
            for point in 0..point_count {
                let c = field.contracted[(index, point)];
                let scalar = point_value[point] * c + beta[(index, point)];
                let sx = point_gradient[0][point];
                let sy = point_gradient[1][point];
                let sz = point_gradient[2][point];
                let mut contribution = [
                    ao_gradient[0][(index, point)] * scalar,
                    ao_gradient[1][(index, point)] * scalar,
                    ao_gradient[2][(index, point)] * scalar,
                ];
                // The gradient row's "bra moved" piece.
                contribution[0] += c
                    * (sx * ao_hessian[0][(index, point)]
                        + sy * ao_hessian[1][(index, point)]
                        + sz * ao_hessian[2][(index, point)]);
                contribution[1] += c
                    * (sx * ao_hessian[1][(index, point)]
                        + sy * ao_hessian[3][(index, point)]
                        + sz * ao_hessian[4][(index, point)]);
                contribution[2] += c
                    * (sx * ao_hessian[2][(index, point)]
                        + sy * ao_hessian[4][(index, point)]
                        + sz * ao_hessian[5][(index, point)]);
                // The tau row: the Hessian against `(M grad_i chi)_mu`.
                let tau_scale = point_tau[point];
                if tau_scale != 0.0 {
                    for axis in 0..3 {
                        let mut accumulated = 0.0;
                        for direction in 0..3 {
                            accumulated += ao_hessian[HESSIAN[axis][direction]][(index, point)]
                                * field.contracted_gradient[direction][(index, point)];
                        }
                        contribution[axis] += tau_scale * accumulated;
                    }
                }
                for axis in 0..3 {
                    gradient[atom][axis] += contribution[axis];
                    if partition.is_some() {
                        gradient[grid.owners()[start + point]][axis] -= contribution[axis];
                    }
                }
            }
        }
    }

    // The quadrature weights move too, each term weighted by its own integrand.
    if let Some(partition) = partition {
        let mut scratch = BeckeGradientScratch::new(atom_count);
        let mut dw = vec![[0.0; 3]; atom_count];
        for point in 0..point_count {
            let global = start + point;
            partition.owner_weight_gradient(
                grid.point(global),
                grid.owners()[global],
                &mut scratch,
                &mut dw,
            );
            let factor = grid.base_weights()[global] * integrand[point];
            for atom in 0..atom_count {
                for axis in 0..3 {
                    gradient[atom][axis] += factor * dw[atom][axis];
                }
            }
        }
    }
    Ok(gradient)
}
