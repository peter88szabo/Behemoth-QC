//! The meta-GGA forms of Furche Eq. (25)'s `V_xc^(xi) P` and
//! `f_xc^(xi) (X+Y)(X+Y)`.
//!
//! The tau-dependent counterpart of [`super::kernel_gradient`]. One new field
//! per spin, and it brings a contraction pattern the rungs below do not have.
//!
//! # The two integrands
//!
//! Write `n_s` for the spin blocks of the density each term is contracted
//! against, `m_p` for the gradient-invariant pairings the kernel already
//! builds, and `k_s` for the *tau* of that density,
//! `k_s = 1/2 sum n^s_{mu nu} grad chi_mu . grad chi_nu`. Then
//!
//! ```text
//! trace(P V_xc) = integral w [ sum_s f_rho_s n_s + sum_p f_sigma_p m_p
//!                            + sum_s f_tau_s k_s ]
//! <n|K|n>       = integral w [ sum_s dv_rho_s n_s + sum_p dv_sigma_p m_p
//!                            + sum_s dv_tau_s k_s ]
//! ```
//!
//! # The six partial derivatives
//!
//! Each integrand depends on position through six fields per spin, and as on
//! the rungs below they give back quantities that already exist:
//!
//! | | `d/d rho_s` | `d/d grad rho_s` | `d/d tau_s` | `d/d n_s` | `d/d grad n_s` | `d/d k_s` |
//! |---|---|---|---|---|---|---|
//! | `trace(P V_xc)` | `dv_rho_s` | `Y_s` | `dv_tau_s` | `f_rho_s` | `W_s` | `f_tau_s` |
//! | `<n\|K\|n>` | `slope_rho_s` | `Z_s` | `slope_tau_s` | `2 dv_rho_s` | `2 Y_s` | `2 dv_tau_s` |
//!
//! `Y_s` is the meta-GGA kernel's own axis weight, `Z_s` the third
//! derivative's, and `W_s = 2 f_sigma_ss grad rho_s + f_sigma_ab grad rho_s'`
//! the ground-state potential's. The kernel row is twice the potential row
//! wherever the direction appears, because `<n|K|n>` is quadratic in it.
//!
//! # The tau contraction
//!
//! The value and gradient rows contract exactly as they do for a GGA. The tau
//! row does not, and it is the reason this file needs the AO Hessian for a
//! second purpose. With
//! `k_M = 1/2 sum M_{mu nu} grad chi_mu . grad chi_nu`, moving atom `A`
//! moves the basis functions centred on it, so
//!
//! ```text
//! d k_M / d xi_A = - sum_{mu in A} sum_i H_mu[xi, i] (M grad_i chi)_mu
//! ```
//!
//! where `H_mu[xi, i]` is the AO Hessian. The factor is **minus one**, not
//! minus two: the `1/2` in the definition of tau cancels the doubling that
//! comes from `M` being symmetric, which is the same asymmetry between the
//! gradient row and the tau row that appears when the response density is
//! built.

use anyhow::{bail, Context, Result};
use ndarray::{Array2, Axis};
use rayon::prelude::*;

use super::super::ao_grid::PreparedAoBasis;
use super::super::functionals::{
    MggaKernelOutput, MggaOutput, MggaThirdDerivativeFunctional, MggaThirdDerivativeOutput,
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

/// The geometric derivative of the meta-GGA kernel contracted twice with the
/// transition density.
#[allow(clippy::too_many_arguments)]
pub fn unrestricted_mgga_kernel_geometric_gradient<F>(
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

/// The full geometric derivative of `sum_s trace(P_s V_xc,s[rho])`.
#[allow(clippy::too_many_arguments)]
pub fn unrestricted_mgga_potential_geometric_gradient<F>(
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
    density: SpinPair<'_>,
    transition: SpinPair<'_>,
    atom_count: usize,
    partition: Option<&BeckePartition>,
    term: XcGradientTerm,
) -> Result<Vec<[f64; 3]>>
where
    F: MggaThirdDerivativeFunctional,
{
    let basis = PreparedAoBasis::new(molecule, representation)?;
    let number_of_aos = basis.number_of_aos();
    for matrix in density.iter().chain(transition.iter()) {
        if matrix.dim() != (number_of_aos, number_of_aos) {
            bail!("the meta-GGA kernel gradient densities do not match the prepared AO basis");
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
    F: MggaThirdDerivativeFunctional,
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
    // The symmetric Hessian's `(axis, direction)` component in LibXC-free
    // packing `xx, xy, xz, yy, yz, zz`.
    const HESSIAN: [[usize; 3]; 3] = [[0, 1, 2], [1, 3, 4], [2, 4, 5]];

    let screen = |matrix: &Array2<f64>| matrix.select(Axis(0), &active).select(Axis(1), &active);
    let screened: [Array2<f64>; 4] = [
        screen(density[0]),
        screen(density[1]),
        screen(transition[0]),
        screen(transition[1]),
    ];

    let linalg = LinAlg::new(Backend::Auto)
        .context("failed to initialize linear algebra for the meta-GGA kernel gradient")?;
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

    let rho: [Vec<f64>; 2] = [
        fields[0].value.iter().map(|v| v.max(0.0)).collect(),
        fields[1].value.iter().map(|v| v.max(0.0)).collect(),
    ];
    let tau_ground: [Vec<f64>; 2] = [
        fields[0].tau.iter().map(|v| v.max(0.0)).collect(),
        fields[1].tau.iter().map(|v| v.max(0.0)).collect(),
    ];
    let dot = |left: &[Vec<f64>; 3], right: &[Vec<f64>; 3], point: usize| -> f64 {
        (0..3).map(|axis| left[axis][point] * right[axis][point]).sum()
    };
    let sigma: [Vec<f64>; 3] = [
        (0..point_count).map(|p| dot(&fields[0].gradient, &fields[0].gradient, p).max(0.0)).collect(),
        (0..point_count).map(|p| dot(&fields[0].gradient, &fields[1].gradient, p)).collect(),
        (0..point_count).map(|p| dot(&fields[1].gradient, &fields[1].gradient, p).max(0.0)).collect(),
    ];

    let mut potentials = vec![MggaOutput::default(); point_count];
    functional.evaluate_batch(
        &rho[0], &rho[1], &sigma[0], &sigma[1], &sigma[2], &tau_ground[0], &tau_ground[1],
        &mut potentials,
    );
    let mut kernels = vec![MggaKernelOutput::default(); point_count];
    functional.evaluate_spin_kernel_batch(
        &rho[0], &rho[1], &sigma[0], &sigma[1], &sigma[2], &tau_ground[0], &tau_ground[1],
        &mut kernels,
    )?;
    let mut third = vec![MggaThirdDerivativeOutput::default(); point_count];
    if term == XcGradientTerm::Kernel {
        functional.evaluate_spin_third_derivative_batch(
            &rho[0], &rho[1], &sigma[0], &sigma[1], &sigma[2], &tau_ground[0], &tau_ground[1],
            &mut third,
        )?;
    }

    // Per-point weights, one set per contracted density: value, three gradient
    // components, and tau.
    let mut value_weight: [Vec<f64>; 4] = std::array::from_fn(|_| vec![0.0; point_count]);
    let mut gradient_weight: [[Vec<f64>; 3]; 4] =
        std::array::from_fn(|_| std::array::from_fn(|_| vec![0.0; point_count]));
    let mut tau_weight: [Vec<f64>; 4] = std::array::from_fn(|_| vec![0.0; point_count]);
    let mut integrand = vec![0.0; point_count];

    for point in 0..point_count {
        let weight = grid.weights()[start + point];
        let kernel = kernels[point];
        let value = potentials[point];
        let g3 = third[point];
        let f_rho = [value.potential_alpha, value.potential_beta];
        let f_sigma = [
            value.potential_sigma_aa,
            value.potential_sigma_ab,
            value.potential_sigma_bb,
        ];
        let f_tau = [value.potential_tau_alpha, value.potential_tau_beta];
        let ground_gradient = [&fields[0].gradient, &fields[1].gradient];
        let response_gradient = [&fields[2].gradient, &fields[3].gradient];
        let n = [fields[2].value[point], fields[3].value[point]];
        let k = [fields[2].tau[point], fields[3].tau[point]];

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

        let delta_v_rho = std::array::from_fn::<_, 2, _>(|s| {
            (0..2).map(|t| kernel.rho_rho(s, t) * n[t]).sum::<f64>()
                + (0..3).map(|p| kernel.rho_sigma(s, p) * m[p]).sum::<f64>()
                + (0..2).map(|t| kernel.rho_tau(s, t) * k[t]).sum::<f64>()
        });
        let delta_v_sigma = std::array::from_fn::<_, 3, _>(|p| {
            (0..2).map(|t| kernel.rho_sigma(t, p) * n[t]).sum::<f64>()
                + (0..3).map(|q| kernel.sigma_sigma(p, q) * m[q]).sum::<f64>()
                + (0..2).map(|t| kernel.sigma_tau(p, t) * k[t]).sum::<f64>()
        });
        let delta_v_tau = std::array::from_fn::<_, 2, _>(|s| {
            (0..2).map(|t| kernel.rho_tau(t, s) * n[t]).sum::<f64>()
                + (0..3).map(|p| kernel.sigma_tau(p, s) * m[p]).sum::<f64>()
                + (0..2).map(|t| kernel.tau_tau(s, t) * k[t]).sum::<f64>()
        });

        // `Y_s`, the meta-GGA kernel's own axis weight.
        let axis_y = |axis: usize| -> [f64; 2] {
            let (ga, gb) = (ground_gradient[0][axis][point], ground_gradient[1][axis][point]);
            let (na, nb) = (response_gradient[0][axis][point], response_gradient[1][axis][point]);
            [
                2.0 * delta_v_sigma[0] * ga
                    + 2.0 * f_sigma[0] * na
                    + delta_v_sigma[1] * gb
                    + f_sigma[1] * nb,
                2.0 * delta_v_sigma[2] * gb
                    + 2.0 * f_sigma[2] * nb
                    + delta_v_sigma[1] * ga
                    + f_sigma[1] * na,
            ]
        };

        match term {
            XcGradientTerm::Potential => {
                integrand[point] = (0..2).map(|s| f_rho[s] * n[s]).sum::<f64>()
                    + (0..3).map(|p| f_sigma[p] * m[p]).sum::<f64>()
                    + (0..2).map(|s| f_tau[s] * k[s]).sum::<f64>();
                for spin in 0..2 {
                    value_weight[spin][point] = -2.0 * weight * delta_v_rho[spin];
                    value_weight[2 + spin][point] = -2.0 * weight * f_rho[spin];
                    tau_weight[spin][point] = -weight * delta_v_tau[spin];
                    tau_weight[2 + spin][point] = -weight * f_tau[spin];
                }
                for axis in 0..3 {
                    let (ga, gb) =
                        (ground_gradient[0][axis][point], ground_gradient[1][axis][point]);
                    let y = axis_y(axis);
                    // `W_s`, the ground-state potential's axis weight.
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
                // The third term is easy to omit and its absence is invisible
                // except through the quadrature-weight derivative. Contracting
                // the kernel a second time against the direction leaves not
                // only `dv_sigma . m` but also `v_sigma . slope`, where
                // `slope_p` pairs two *direction* gradients: the kernel's axis
                // weight carries `2 v_sigma_ss grad n_s` terms, and those meet
                // `grad n_s` again on the second contraction. There is no tau
                // counterpart, because `dtau` does not depend on the
                // ground-state gradient.
                integrand[point] = (0..2).map(|s| delta_v_rho[s] * n[s]).sum::<f64>()
                    + (0..3).map(|p| delta_v_sigma[p] * m[p]).sum::<f64>()
                    + (0..2).map(|s| delta_v_tau[s] * k[s]).sum::<f64>()
                    + (0..3).map(|p| f_sigma[p] * slope[p]).sum::<f64>();

                let slope_of = |pick: &dyn Fn(usize, usize) -> f64| {
                    (0..2).map(|t| pick(0, t) * n[t]).sum::<f64>()
                        + (0..3).map(|p| pick(1, p) * m[p]).sum::<f64>()
                        + (0..2).map(|t| pick(2, t) * k[t]).sum::<f64>()
                };
                let slope_rho_rho = |a: usize, b: usize| {
                    slope_of(&|kind, i| match kind {
                        0 => g3.rho_rho_rho(a, b, i),
                        1 => g3.rho_rho_sigma(a, b, i),
                        _ => g3.rho_rho_tau(a, b, i),
                    })
                };
                let slope_rho_sigma = |a: usize, p: usize| {
                    slope_of(&|kind, i| match kind {
                        0 => g3.rho_rho_sigma(a, i, p),
                        1 => g3.rho_sigma_sigma(a, p, i),
                        _ => g3.rho_sigma_tau(a, p, i),
                    })
                };
                let slope_rho_tau = |a: usize, s: usize| {
                    slope_of(&|kind, i| match kind {
                        0 => g3.rho_rho_tau(a, i, s),
                        1 => g3.rho_sigma_tau(a, i, s),
                        _ => g3.rho_tau_tau(a, s, i),
                    })
                };
                let slope_sigma_sigma = |p: usize, q: usize| {
                    slope_of(&|kind, i| match kind {
                        0 => g3.rho_sigma_sigma(i, p, q),
                        1 => g3.sigma_sigma_sigma(p, q, i),
                        _ => g3.sigma_sigma_tau(p, q, i),
                    })
                };
                let slope_sigma_tau = |p: usize, s: usize| {
                    slope_of(&|kind, i| match kind {
                        0 => g3.rho_sigma_tau(i, p, s),
                        1 => g3.sigma_sigma_tau(p, i, s),
                        _ => g3.sigma_tau_tau(p, s, i),
                    })
                };
                let slope_tau_tau = |s: usize, t: usize| {
                    slope_of(&|kind, i| match kind {
                        0 => g3.rho_tau_tau(i, s, t),
                        1 => g3.sigma_tau_tau(i, s, t),
                        _ => g3.tau_tau_tau(s, t, i),
                    })
                };
                let slope_v_rho = std::array::from_fn::<_, 2, _>(|s| {
                    (0..2).map(|t| slope_rho_rho(s, t) * n[t]).sum::<f64>()
                        + (0..3).map(|p| slope_rho_sigma(s, p) * m[p]).sum::<f64>()
                        + (0..2).map(|t| slope_rho_tau(s, t) * k[t]).sum::<f64>()
                        + (0..3).map(|p| kernel.rho_sigma(s, p) * slope[p]).sum::<f64>()
                });
                let slope_v_sigma = std::array::from_fn::<_, 3, _>(|p| {
                    (0..2).map(|t| slope_rho_sigma(t, p) * n[t]).sum::<f64>()
                        + (0..3).map(|q| slope_sigma_sigma(p, q) * m[q]).sum::<f64>()
                        + (0..2).map(|t| slope_sigma_tau(p, t) * k[t]).sum::<f64>()
                        + (0..3).map(|q| kernel.sigma_sigma(p, q) * slope[q]).sum::<f64>()
                });
                let slope_v_tau = std::array::from_fn::<_, 2, _>(|s| {
                    (0..2).map(|t| slope_rho_tau(t, s) * n[t]).sum::<f64>()
                        + (0..3).map(|p| slope_sigma_tau(p, s) * m[p]).sum::<f64>()
                        + (0..2).map(|t| slope_tau_tau(s, t) * k[t]).sum::<f64>()
                        + (0..3).map(|p| kernel.sigma_tau(p, s) * slope[p]).sum::<f64>()
                });

                for spin in 0..2 {
                    value_weight[spin][point] = -2.0 * weight * slope_v_rho[spin];
                    value_weight[2 + spin][point] = -2.0 * weight * 2.0 * delta_v_rho[spin];
                    tau_weight[spin][point] = -weight * slope_v_tau[spin];
                    tau_weight[2 + spin][point] = -weight * 2.0 * delta_v_tau[spin];
                }
                for axis in 0..3 {
                    let (ga, gb) =
                        (ground_gradient[0][axis][point], ground_gradient[1][axis][point]);
                    let (na, nb) =
                        (response_gradient[0][axis][point], response_gradient[1][axis][point]);
                    let y = axis_y(axis);
                    // `Z_s`, the meta-GGA third derivative's axis weight.
                    let z = [
                        2.0 * slope_v_sigma[0] * ga
                            + 4.0 * delta_v_sigma[0] * na
                            + slope_v_sigma[1] * gb
                            + 2.0 * delta_v_sigma[1] * nb,
                        2.0 * slope_v_sigma[2] * gb
                            + 4.0 * delta_v_sigma[2] * nb
                            + slope_v_sigma[1] * ga
                            + 2.0 * delta_v_sigma[1] * na,
                    ];
                    for spin in 0..2 {
                        gradient_weight[spin][axis][point] = -2.0 * weight * z[spin];
                        gradient_weight[2 + spin][axis][point] = -2.0 * weight * 2.0 * y[spin];
                    }
                }
            }
        }
        if !value_weight.iter().chain(tau_weight.iter()).all(|v| v[point].is_finite()) {
            bail!(
                "the meta-GGA kernel gradient weight is non-finite at grid point {}",
                start + point
            );
        }
    }

    // Four applications of the contraction rule.
    for which in 0..4 {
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
