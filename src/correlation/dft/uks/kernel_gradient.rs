//! The open-shell forms of Furche Eq. (25)'s `V_xc^(xi) P` and
//! `f_xc^(xi) (X+Y)(X+Y)`.
//!
//! The spin-polarized counterpart of [`super::super::rks::kernel_gradient`].
//! Both terms are *explicit* geometric derivatives: the density matrices are
//! held fixed and only the basis functions, and optionally the quadrature
//! weights, move.
//!
//! # The two integrands
//!
//! Write `n_s` for the spin blocks of the density the term is contracted
//! against, `m` for the mixed invariants the kernel already builds,
//!
//! ```text
//! m_aa = 2 grad(rho_a).grad(n_a)
//! m_ab =   grad(rho_a).grad(n_b) + grad(rho_b).grad(n_a)
//! m_bb = 2 grad(rho_b).grad(n_b)
//! ```
//!
//! and `sp` for their `lambda` slopes, `sp_pq = 2 grad(n_p).grad(n_q)`. Then
//!
//! ```text
//! trace(P V_xc) = integral w [ sum_s f_rho_s n_s + sum_p f_sigma_p m_p ]
//! <n|K|n>       = integral w [ sum_s dv_rho_s n_s + sum_p dv_sigma_p m_p
//!                            + sum_p f_sigma_p sp_p ]
//! ```
//!
//! where `dv` is the kernel's own variation along `n`.
//!
//! # Why no new coefficients appear
//!
//! Each integrand depends on position through four grid fields per spin --
//! `rho_s`, `grad(rho_s)`, `n_s` and `grad(n_s)` -- so four partial
//! derivatives are needed. Writing them out gives back quantities that already
//! exist and are already validated:
//!
//! | | `d/d rho_s` | `d/d grad(rho_s)` | `d/d n_s` | `d/d grad(n_s)` |
//! |---|---|---|---|---|
//! | potential | `dv_rho_s` | `Y_s` | `f_rho_s` | `W_s` |
//! | kernel | `slope_rho_s` | `Z_s` | `2 dv_rho_s` | `2 Y_s` |
//!
//! `Y_s` is the polarized kernel's own axis weight, `Z_s` the polarized third
//! derivative's, `W_s = 2 f_sigma_ss grad(rho_s) + f_sigma_ab grad(rho_s')`
//! the ground-state potential's. The kernel row is twice the potential row in
//! two places because `<n|K|n>` is quadratic in `n` while `trace(P V_xc)` is
//! linear.
//!
//! This is the reason the file is short: the geometric derivative and the
//! `lambda` derivative differentiate the same integrand, one through the basis
//! functions and one through the density, so they share every coefficient.
//!
//! # The contraction rule
//!
//! For an integrand `w [ X_s rho_M_s^xi + Y_s . (grad rho_M_s)^xi ]` with
//! `rho_M_s = sum M^s_{mu nu} chi_mu chi_nu`, the contribution is the AO
//! derivative contracted against `M^s` with per-point weights
//! `s_val = -2 w X_s` and `s_grad = -2 w Y_s`. The minus two is not a
//! convention: moving an atom moves its own basis functions, so
//! `d chi / d xi = - grad chi`, and a symmetric `M` contributes bra and ket
//! equally. Here it is applied four times, twice against the ground-state spin
//! densities and twice against the contracted density's.

use anyhow::{bail, Context, Result};
use ndarray::{Array2, Axis};
use rayon::prelude::*;

use super::super::ao_grid::PreparedAoBasis;
use super::super::functionals::{
    GgaFunctional, GgaOutput, GgaThirdDerivativeFunctional, SpinGgaKernelOutput,
    SpinGgaThirdDerivativeOutput,
};
use super::super::molecular_grid::MolecularGrid;
use super::super::partition::{BeckeGradientScratch, BeckePartition};
use super::super::rks::kernel_gradient::XcGradientTerm;
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;
use crate::numeric::blas_threads::SingleThreadedBlas;
use crate::numeric::linalg::{Backend, LinAlg};

const AO_SCREENING_THRESHOLD: f64 = 1.0e-14;

/// The two spin blocks of one density.
pub type SpinPair<'a> = [&'a Array2<f64>; 2];

/// The geometric derivative of the polarized kernel contracted twice with the
/// transition density.
///
/// The normalisation matches `apply_unrestricted_kernel` contracted twice, so
/// a caller scaling one must scale the other identically.
#[allow(clippy::too_many_arguments)]
pub fn unrestricted_kernel_geometric_gradient<F>(
    molecule: &Molecule,
    representation: RhfBasisRepresentation,
    grid: &MolecularGrid,
    functional: &F,
    density: SpinPair<'_>,
    transition: SpinPair<'_>,
    atom_count: usize,
    partition: Option<&BeckePartition>,
) -> Result<Vec<[f64; 3]>>
where
    F: GgaThirdDerivativeFunctional + GgaFunctional,
{
    unrestricted_geometric_gradient(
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

/// The full geometric derivative of `sum_s trace(P_s V_xc,s[rho])`.
///
/// As in the restricted case this is the complete derivative of the
/// Kohn-Sham matrix at fixed density, not Eq. (31)'s first-derivative form:
/// `P` multiplies that matrix, so the functional's arguments move too.
#[allow(clippy::too_many_arguments)]
pub fn unrestricted_potential_geometric_gradient<F>(
    molecule: &Molecule,
    representation: RhfBasisRepresentation,
    grid: &MolecularGrid,
    functional: &F,
    density: SpinPair<'_>,
    difference: SpinPair<'_>,
    atom_count: usize,
    partition: Option<&BeckePartition>,
) -> Result<Vec<[f64; 3]>>
where
    F: GgaThirdDerivativeFunctional + GgaFunctional,
{
    unrestricted_geometric_gradient(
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
fn unrestricted_geometric_gradient<F>(
    molecule: &Molecule,
    representation: RhfBasisRepresentation,
    grid: &MolecularGrid,
    functional: &F,
    density: SpinPair<'_>,
    transition: SpinPair<'_>,
    atom_count: usize,
    partition: Option<&BeckePartition>,
    term: XcGradientTerm,
) -> Result<Vec<[f64; 3]>>
where
    F: GgaThirdDerivativeFunctional + GgaFunctional,
{
    let basis = PreparedAoBasis::new(molecule, representation)?;
    let number_of_aos = basis.number_of_aos();
    for matrix in density.iter().chain(transition.iter()) {
        if matrix.dim() != (number_of_aos, number_of_aos) {
            bail!("the unrestricted kernel gradient densities do not match the prepared AO basis");
        }
    }
    if term == XcGradientTerm::Kernel && !functional.supports_third_derivatives() {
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
            unrestricted_geometric_gradient_batch(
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

#[allow(clippy::too_many_arguments)]
fn unrestricted_geometric_gradient_batch<F>(
    basis: &PreparedAoBasis,
    grid: &MolecularGrid,
    functional: &F,
    density: SpinPair<'_>,
    transition: SpinPair<'_>,
    ao_atom_indices: &[usize],
    atom_count: usize,
    start: usize,
    end: usize,
    partition: Option<&BeckePartition>,
    term: XcGradientTerm,
) -> Result<Vec<[f64; 3]>>
where
    F: GgaThirdDerivativeFunctional + GgaFunctional,
{
    let point_count = end - start;
    let mut gradient = vec![[0.0; 3]; atom_count];
    let ao = basis.evaluate_batch_with_hessian(grid.batch(start..end));

    let mut active = Vec::new();
    for index in 0..ao.values.nrows() {
        let significant = ao.values.row(index).iter().any(|v| v.abs() > AO_SCREENING_THRESHOLD)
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
    let screen = |matrix: &Array2<f64>| matrix.select(Axis(0), &active).select(Axis(1), &active);
    let screened: [Array2<f64>; 4] = [
        screen(density[0]),
        screen(density[1]),
        screen(transition[0]),
        screen(transition[1]),
    ];

    let linalg = LinAlg::new(Backend::Auto)
        .context("failed to initialize linear algebra for the unrestricted kernel gradient")?;
    let contracted: Vec<Array2<f64>> =
        screened.iter().map(|m| linalg.matmul(m, &values)).collect();

    // Grid fields: the scalar and its gradient for each of the four densities.
    let field = |contraction: &Array2<f64>| -> (Vec<f64>, [Vec<f64>; 3]) {
        let mut scalar = vec![0.0; point_count];
        let mut vector = std::array::from_fn::<_, 3, _>(|_| vec![0.0; point_count]);
        for mu in 0..retained {
            for point in 0..point_count {
                let c = contraction[(mu, point)];
                scalar[point] += values[(mu, point)] * c;
                for axis in 0..3 {
                    vector[axis][point] += ao_gradient[axis][(mu, point)] * c;
                }
            }
        }
        for axis in 0..3 {
            for point in 0..point_count {
                vector[axis][point] *= 2.0;
            }
        }
        (scalar, vector)
    };
    let fields: Vec<(Vec<f64>, [Vec<f64>; 3])> = contracted.iter().map(|c| field(c)).collect();

    let rho: [Vec<f64>; 2] = [
        fields[0].0.iter().map(|v| v.max(0.0)).collect(),
        fields[1].0.iter().map(|v| v.max(0.0)).collect(),
    ];
    let dot = |left: &[Vec<f64>; 3], right: &[Vec<f64>; 3], point: usize| -> f64 {
        (0..3).map(|axis| left[axis][point] * right[axis][point]).sum()
    };
    let sigma: [Vec<f64>; 3] = [
        (0..point_count).map(|p| dot(&fields[0].1, &fields[0].1, p).max(0.0)).collect(),
        (0..point_count).map(|p| dot(&fields[0].1, &fields[1].1, p)).collect(),
        (0..point_count).map(|p| dot(&fields[1].1, &fields[1].1, p).max(0.0)).collect(),
    ];

    let mut potentials = vec![GgaOutput::default(); point_count];
    functional.evaluate_batch(&rho[0], &rho[1], &sigma[0], &sigma[1], &sigma[2], &mut potentials);
    let mut kernels = vec![SpinGgaKernelOutput::default(); point_count];
    functional.evaluate_spin_kernel_batch(
        &rho[0], &rho[1], &sigma[0], &sigma[1], &sigma[2], &mut kernels,
    )?;
    // Only the kernel term needs third derivatives. `trace(P V_xc)` is linear
    // in the contracted density, so `rho` moving moves the functional's
    // arguments once and the second derivatives suffice.
    let mut third = vec![SpinGgaThirdDerivativeOutput::default(); point_count];
    if term == XcGradientTerm::Kernel {
        functional.evaluate_spin_third_derivative_batch(
            &rho[0], &rho[1], &sigma[0], &sigma[1], &sigma[2], &mut third,
        )?;
    }

    // Per-point weights, one set per contracted density.
    let mut value_weight: [Vec<f64>; 4] = std::array::from_fn(|_| vec![0.0; point_count]);
    let mut gradient_weight: [[Vec<f64>; 3]; 4] =
        std::array::from_fn(|_| std::array::from_fn(|_| vec![0.0; point_count]));
    let mut integrand = vec![0.0; point_count];

    for point in 0..point_count {
        let weight = grid.weights()[start + point];
        let kernel = kernels[point];
        let g3 = third[point];
        let value = potentials[point];
        let f_rho = [value.potential_alpha, value.potential_beta];
        let f_sigma = [
            value.potential_sigma_aa,
            value.potential_sigma_ab,
            value.potential_sigma_bb,
        ];
        let ground_gradient = [&fields[0].1, &fields[1].1];
        let response_gradient = [&fields[2].1, &fields[3].1];
        let n = [fields[2].0[point], fields[3].0[point]];

        // `m` and its lambda slope, exactly as the polarized kernel and third
        // derivative build them.
        let mut m = [0.0; 3];
        let mut slope = [0.0; 3];
        for axis in 0..3 {
            let (ga, gb) = (ground_gradient[0][axis][point], ground_gradient[1][axis][point]);
            let (na, nb) = (response_gradient[0][axis][point], response_gradient[1][axis][point]);
            m[0] += 2.0 * ga * na;
            m[1] += na * gb + ga * nb;
            m[2] += 2.0 * gb * nb;
            slope[0] += 2.0 * na * na;
            slope[1] += 2.0 * na * nb;
            slope[2] += 2.0 * nb * nb;
        }

        let delta_vrho = std::array::from_fn::<_, 2, _>(|spin| {
            (0..2).map(|other| kernel.density_density[spin][other] * n[other]).sum::<f64>()
                + (0..3).map(|p| kernel.density_sigma[spin][p] * m[p]).sum::<f64>()
        });
        let delta_vsigma = std::array::from_fn::<_, 3, _>(|p| {
            (0..2).map(|spin| kernel.density_sigma[spin][p] * n[spin]).sum::<f64>()
                + (0..3).map(|q| kernel.sigma_sigma[p][q] * m[q]).sum::<f64>()
        });

        match term {
            XcGradientTerm::Potential => {
                integrand[point] = (0..2).map(|s| f_rho[s] * n[s]).sum::<f64>()
                    + (0..3).map(|p| f_sigma[p] * m[p]).sum::<f64>();
                for spin in 0..2 {
                    value_weight[spin][point] = -2.0 * weight * delta_vrho[spin];
                    value_weight[2 + spin][point] = -2.0 * weight * f_rho[spin];
                }
                for axis in 0..3 {
                    let (ga, gb) =
                        (ground_gradient[0][axis][point], ground_gradient[1][axis][point]);
                    let (na, nb) =
                        (response_gradient[0][axis][point], response_gradient[1][axis][point]);
                    // Y_s, the polarized kernel's own axis weight.
                    let y = [
                        2.0 * delta_vsigma[0] * ga
                            + 2.0 * f_sigma[0] * na
                            + delta_vsigma[1] * gb
                            + f_sigma[1] * nb,
                        2.0 * delta_vsigma[2] * gb
                            + 2.0 * f_sigma[2] * nb
                            + delta_vsigma[1] * ga
                            + f_sigma[1] * na,
                    ];
                    // W_s, the ground-state potential's axis weight.
                    let w_coefficient = [
                        2.0 * f_sigma[0] * ga + f_sigma[1] * gb,
                        2.0 * f_sigma[2] * gb + f_sigma[1] * ga,
                    ];
                    for spin in 0..2 {
                        gradient_weight[spin][axis][point] = -2.0 * weight * y[spin];
                        gradient_weight[2 + spin][axis][point] =
                            -2.0 * weight * w_coefficient[spin];
                    }
                }
            }
            XcGradientTerm::Kernel => {
                integrand[point] = (0..2).map(|s| delta_vrho[s] * n[s]).sum::<f64>()
                    + (0..3).map(|p| delta_vsigma[p] * m[p]).sum::<f64>()
                    + (0..3).map(|p| f_sigma[p] * slope[p]).sum::<f64>();

                // The lambda slopes of the second-derivative blocks, the same
                // contractions the polarized third derivative performs.
                let slope_of_rho_rho = |first: usize, second: usize| {
                    (0..2).map(|s| g3.rho_rho_rho(first, second, s) * n[s]).sum::<f64>()
                        + (0..3)
                            .map(|p| g3.rho_rho_sigma(first, second, p) * m[p])
                            .sum::<f64>()
                };
                let slope_of_rho_sigma = |spin: usize, p: usize| {
                    (0..2).map(|o| g3.rho_rho_sigma(spin, o, p) * n[o]).sum::<f64>()
                        + (0..3).map(|q| g3.rho_sigma_sigma(spin, p, q) * m[q]).sum::<f64>()
                };
                let slope_of_sigma_sigma = |p: usize, q: usize| {
                    (0..2).map(|s| g3.rho_sigma_sigma(s, p, q) * n[s]).sum::<f64>()
                        + (0..3).map(|r| g3.sigma_sigma_sigma(p, q, r) * m[r]).sum::<f64>()
                };
                let slope_vrho = std::array::from_fn::<_, 2, _>(|spin| {
                    (0..2).map(|o| slope_of_rho_rho(spin, o) * n[o]).sum::<f64>()
                        + (0..3).map(|p| slope_of_rho_sigma(spin, p) * m[p]).sum::<f64>()
                        + (0..3).map(|p| kernel.density_sigma[spin][p] * slope[p]).sum::<f64>()
                });
                let slope_vsigma = std::array::from_fn::<_, 3, _>(|p| {
                    (0..2).map(|s| slope_of_rho_sigma(s, p) * n[s]).sum::<f64>()
                        + (0..3).map(|q| slope_of_sigma_sigma(p, q) * m[q]).sum::<f64>()
                        + (0..3).map(|q| kernel.sigma_sigma[p][q] * slope[q]).sum::<f64>()
                });

                for spin in 0..2 {
                    value_weight[spin][point] = -2.0 * weight * slope_vrho[spin];
                    value_weight[2 + spin][point] = -2.0 * weight * 2.0 * delta_vrho[spin];
                }
                for axis in 0..3 {
                    let (ga, gb) =
                        (ground_gradient[0][axis][point], ground_gradient[1][axis][point]);
                    let (na, nb) =
                        (response_gradient[0][axis][point], response_gradient[1][axis][point]);
                    let y = [
                        2.0 * delta_vsigma[0] * ga
                            + 2.0 * f_sigma[0] * na
                            + delta_vsigma[1] * gb
                            + f_sigma[1] * nb,
                        2.0 * delta_vsigma[2] * gb
                            + 2.0 * f_sigma[2] * nb
                            + delta_vsigma[1] * ga
                            + f_sigma[1] * na,
                    ];
                    // Z_s, the polarized third derivative's axis weight.
                    let z = [
                        2.0 * slope_vsigma[0] * ga
                            + 4.0 * delta_vsigma[0] * na
                            + slope_vsigma[1] * gb
                            + 2.0 * delta_vsigma[1] * nb,
                        2.0 * slope_vsigma[2] * gb
                            + 4.0 * delta_vsigma[2] * nb
                            + slope_vsigma[1] * ga
                            + 2.0 * delta_vsigma[1] * na,
                    ];
                    for spin in 0..2 {
                        gradient_weight[spin][axis][point] = -2.0 * weight * z[spin];
                        gradient_weight[2 + spin][axis][point] = -2.0 * weight * 2.0 * y[spin];
                    }
                }
            }
        }
        if !value_weight.iter().all(|v| v[point].is_finite()) {
            bail!(
                "the unrestricted kernel gradient weight is non-finite at grid point {}",
                start + point
            );
        }
    }

    // Four applications of the same contraction rule.
    for which in 0..4 {
        let contraction = &contracted[which];
        let value_weight = &value_weight[which];
        let gradient_weight = &gradient_weight[which];
        let mut weighted = Array2::<f64>::zeros((retained, point_count));
        for mu in 0..retained {
            for point in 0..point_count {
                weighted[(mu, point)] = (0..3)
                    .map(|axis| gradient_weight[axis][point] * ao_gradient[axis][(mu, point)])
                    .sum();
            }
        }
        let beta = linalg.matmul(&screened[which], &weighted);
        for mu in 0..retained {
            let atom = ao_atom_indices[active[mu]];
            for point in 0..point_count {
                let c = contraction[(mu, point)];
                let scalar = value_weight[point] * c + beta[(mu, point)];
                let sx = gradient_weight[0][point];
                let sy = gradient_weight[1][point];
                let sz = gradient_weight[2][point];
                let mut contribution = [
                    ao_gradient[0][(mu, point)] * scalar,
                    ao_gradient[1][(mu, point)] * scalar,
                    ao_gradient[2][(mu, point)] * scalar,
                ];
                contribution[0] += c
                    * (sx * ao_hessian[0][(mu, point)]
                        + sy * ao_hessian[1][(mu, point)]
                        + sz * ao_hessian[2][(mu, point)]);
                contribution[1] += c
                    * (sx * ao_hessian[1][(mu, point)]
                        + sy * ao_hessian[3][(mu, point)]
                        + sz * ao_hessian[4][(mu, point)]);
                contribution[2] += c
                    * (sx * ao_hessian[2][(mu, point)]
                        + sy * ao_hessian[4][(mu, point)]
                        + sz * ao_hessian[5][(mu, point)]);
                for axis in 0..3 {
                    gradient[atom][axis] += contribution[axis];
                    if partition.is_some() {
                        gradient[grid.owners()[start + point]][axis] -= contribution[axis];
                    }
                }
            }
        }
    }

    // The quadrature weights move too, and each term must be weighted by its
    // own integrand rather than by the exchange-correlation energy density.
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
