//! Furche Eq. (25)'s `f_xc^(xi) (X+Y)(X+Y)` term.
//!
//! # What is being differentiated
//!
//! The exchange-correlation part of the excitation energy is the kernel
//! contracted twice with the transition density. Writing `n` for the effective
//! density of Eq. (32), `g = grad rho`, `t = g . grad n` and `u = |grad n|^2`,
//! and contracting `apply_restricted_kernel`'s integrand a second time against
//! `n` gives
//!
//! ```text
//! E2 = integral w [ f_rr n^2 + 4 f_rs n t + 4 f_ss t^2 + 2 f_s u ]
//! ```
//!
//! This file computes the *explicit* geometric derivative of `E2`: the density
//! matrices are held fixed and only the basis functions, and optionally the
//! quadrature weights, move.
//!
//! # The derivative
//!
//! `E2` depends on position through four grid fields -- `rho`, `grad rho`, `n`
//! and `grad n` -- so
//!
//! ```text
//! dE2/dxi = integral w [ A rho^xi + (2 B g + 2 C grad n) . (grad rho)^xi
//!                      + 2 P n^xi + 4 Q . (grad n)^xi ]
//! ```
//!
//! with the same coefficients that appear in the kernel and its third
//! derivative:
//!
//! ```text
//! P = f_rr n + 2 f_rs t
//! Q = (f_rs n + 2 f_ss t) g + f_s grad n
//! A = f_rrr n^2 + 4 f_rrs n t + 4 f_rss t^2 + 2 f_rs u
//! B = f_rrs n^2 + 4 f_rss n t + 4 f_sss t^2 + 2 f_ss u
//! C = 2 (f_rs n + 2 f_ss t)
//! ```
//!
//! `A` and `B` carry third derivatives because `rho` moves, which moves the
//! functional's arguments. That is why this term cannot be assembled from the
//! kernel alone.
//!
//! # The contraction rule
//!
//! Both halves have the shape the ground-state exchange-correlation gradient
//! already uses. For an integrand `w [ X rho_M^xi + Y . (grad rho_M)^xi ]`
//! where `rho_M = sum M_{mu nu} chi_mu chi_nu`, the contribution is the AO
//! derivative contracted against `M`, with per-point weights
//!
//! ```text
//! s_val = -2 w X,    s_grad = -2 w Y
//! ```
//!
//! The factor of minus two is not a convention: moving an atom moves its own
//! basis functions, so `d chi / d xi = - grad chi`, and a symmetric `M`
//! contributes the bra and the ket equally. Checking it against the
//! ground-state case, where `X = f_rho` and `Y = 2 f_sigma g`, reproduces that
//! path's `-2 w vrho` and `-4 w vsigma g` exactly.
//!
//! So this term is two applications of that rule: one with `M` the
//! ground-state density and one with `M` the transition density.

use anyhow::{bail, Context, Result};
use ndarray::{Array2, Axis};
use rayon::prelude::*;

use super::super::ao_grid::PreparedAoBasis;
use super::super::functionals::{
    GgaFunctional, GgaThirdDerivativeFunctional, RestrictedGgaKernelOutput,
    RestrictedGgaThirdDerivativeOutput,
};
use super::super::molecular_grid::MolecularGrid;
use super::super::partition::{BeckeGradientScratch, BeckePartition};
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;
use crate::numeric::blas_threads::SingleThreadedBlas;
use crate::numeric::linalg::{Backend, LinAlg};

const AO_SCREENING_THRESHOLD: f64 = 1.0e-14;

/// Grid fields and per-point weights shared by the two contractions.
struct PointWeights {
    /// `-2 w A` and `-2 w (2 B g + 2 C grad n)`, contracted against `rho`.
    ground_value: Vec<f64>,
    ground_gradient: [Vec<f64>; 3],
    /// `-2 w (2 P)` and `-2 w (4 Q)`, contracted against the transition density.
    transition_value: Vec<f64>,
    transition_gradient: [Vec<f64>; 3],
    /// The integrand itself, for the quadrature-weight derivative.
    integrand: Vec<f64>,
}

/// Which of the two exchange-correlation gradient terms to build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XcGradientTerm {
    /// `d/dxi <n|K[rho]|n>` -- Eq. (25)'s `f_xc^(xi) (X+Y)(X+Y)`.
    ///
    /// `direction` is the transition density and enters quadratically.
    Kernel,
    /// `d/dxi trace(P V_xc[rho])` -- Eq. (25)'s `V_xc^(xi) P`.
    ///
    /// `direction` is the relaxed difference density and enters linearly.
    ///
    /// The **full** derivative, not only the part where the basis functions of
    /// `P` move. `P` multiplies the Kohn-Sham matrix in the Lagrangian, so what
    /// is wanted is the complete derivative of that matrix at fixed density,
    /// and the functional's arguments move too. Keeping only the
    /// first-derivative piece of Eq. (31) leaves a few per cent of this term
    /// behind -- measured at one to six per cent on water, and enough to put
    /// the assembled hybrid gradient out by nearly three per cent.
    Potential,
}

/// The geometric derivative of the exchange-correlation kernel contracted
/// twice with the transition density.
///
/// `density` is the ground-state density and `transition` the symmetric AO
/// transition density. The result has the same normalisation as
/// `PreparedGgaXcIntegrator::apply_restricted_kernel` contracted twice, so a
/// caller scaling one must scale the other identically.
#[allow(clippy::too_many_arguments)]
pub fn kernel_geometric_gradient<F>(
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
    F: GgaThirdDerivativeFunctional + GgaFunctional,
{
    geometric_gradient(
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
///
/// See `XcGradientTerm::Potential` for why this is the complete derivative
/// rather than Eq. (31)'s first-derivative form.
#[allow(clippy::too_many_arguments)]
pub fn potential_geometric_gradient<F>(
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
    F: GgaThirdDerivativeFunctional + GgaFunctional,
{
    geometric_gradient(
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
fn geometric_gradient<F>(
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
    F: GgaThirdDerivativeFunctional + GgaFunctional,
{
    let basis = PreparedAoBasis::new(molecule, representation)?;
    let number_of_aos = basis.number_of_aos();
    if density.dim() != (number_of_aos, number_of_aos)
        || transition.dim() != (number_of_aos, number_of_aos)
    {
        bail!("the kernel gradient densities do not match the prepared AO basis");
    }
    if !functional.supports_third_derivatives() {
        bail!(
            "the exchange-correlation functional does not provide analytic third \
             derivatives, which the kernel gradient needs"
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
            kernel_geometric_gradient_batch(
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
fn kernel_geometric_gradient_batch<F>(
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
    let screened_density = density.select(Axis(0), &active).select(Axis(1), &active);
    let screened_transition = transition.select(Axis(0), &active).select(Axis(1), &active);

    let linalg = LinAlg::new(Backend::Auto)
        .context("failed to initialize linear algebra for the kernel gradient")?;
    let c_density = linalg.matmul(&screened_density, &values);
    let c_transition = linalg.matmul(&screened_transition, &values);

    // Grid fields. `rho` and `n` and both gradients, exactly as the kernel
    // builds them.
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
    let (rho, grad_rho) = field(&c_density);
    let (n, grad_n) = field(&c_transition);

    let rho_clamped: Vec<f64> = rho.iter().map(|v| v.max(0.0)).collect();
    let sigma: Vec<f64> = (0..point_count)
        .map(|p| (0..3).map(|a| grad_rho[a][p].powi(2)).sum::<f64>().max(0.0))
        .collect();

    let mut values_out = vec![super::super::functionals::GgaOutput::default(); point_count];
    functional.evaluate_restricted_batch(&rho_clamped, &sigma, &mut values_out);
    let mut kernels = vec![RestrictedGgaKernelOutput::default(); point_count];
    functional.evaluate_restricted_kernel_batch(&rho_clamped, &sigma, &mut kernels)?;
    let mut third = vec![RestrictedGgaThirdDerivativeOutput::default(); point_count];
    functional.evaluate_restricted_third_derivative_batch(&rho_clamped, &sigma, &mut third)?;

    let mut w = PointWeights {
        ground_value: vec![0.0; point_count],
        ground_gradient: std::array::from_fn(|_| vec![0.0; point_count]),
        transition_value: vec![0.0; point_count],
        transition_gradient: std::array::from_fn(|_| vec![0.0; point_count]),
        integrand: vec![0.0; point_count],
    };
    for point in 0..point_count {
        let weight = grid.weights()[start + point];
        let k = kernels[point];
        let g3 = third[point];
        let f_s = values_out[point].restricted_sigma_potential();
        let nn = n[point];
        let t: f64 = (0..3).map(|a| grad_rho[a][point] * grad_n[a][point]).sum();
        let u: f64 = (0..3).map(|a| grad_n[a][point] * grad_n[a][point]).sum();

        let p_coefficient = k.density_density * nn + 2.0 * k.density_sigma * t;
        match term {
            XcGradientTerm::Kernel => {
                // Third derivatives, because `rho` moving moves the
                // functional's arguments, and the transition density enters
                // twice.
                let a = g3.rrr * nn * nn
                    + 4.0 * g3.rrs * nn * t
                    + 4.0 * g3.rss * t * t
                    + 2.0 * k.density_sigma * u;
                let b = g3.rrs * nn * nn
                    + 4.0 * g3.rss * nn * t
                    + 4.0 * g3.sss * t * t
                    + 2.0 * k.sigma_sigma * u;
                let c = 2.0 * (k.density_sigma * nn + 2.0 * k.sigma_sigma * t);
                w.integrand[point] = k.density_density * nn * nn
                    + 4.0 * k.density_sigma * nn * t
                    + 4.0 * k.sigma_sigma * t * t
                    + 2.0 * f_s * u;
                w.ground_value[point] = -2.0 * weight * a;
                w.transition_value[point] = -2.0 * weight * 2.0 * p_coefficient;
                for axis in 0..3 {
                    let q_axis = (k.density_sigma * nn + 2.0 * k.sigma_sigma * t)
                        * grad_rho[axis][point]
                        + f_s * grad_n[axis][point];
                    w.ground_gradient[axis][point] = -2.0
                        * weight
                        * (2.0 * b * grad_rho[axis][point] + 2.0 * c * grad_n[axis][point]);
                    w.transition_gradient[axis][point] = -2.0 * weight * 4.0 * q_axis;
                }
            }
            XcGradientTerm::Potential => {
                // `trace(P V_xc) = integral w [ f_r n + 2 f_s (g . grad n) ]`
                // with `n` the difference density. Differentiating moves the
                // basis functions of `n` -- the first-derivative form, second
                // half below -- and the functional's arguments through `rho`,
                // which is the first half and needs the kernel.
                let f_r = values_out[point].restricted_potential();
                w.integrand[point] = f_r * nn + 2.0 * f_s * t;
                w.ground_value[point] = -2.0 * weight * p_coefficient;
                w.transition_value[point] = -2.0 * weight * f_r;
                for axis in 0..3 {
                    let q_axis = (k.density_sigma * nn + 2.0 * k.sigma_sigma * t)
                        * grad_rho[axis][point]
                        + f_s * grad_n[axis][point];
                    w.ground_gradient[axis][point] = -2.0 * weight * 2.0 * q_axis;
                    w.transition_gradient[axis][point] =
                        -2.0 * weight * 2.0 * f_s * grad_rho[axis][point];
                }
            }
        }
        if !w.ground_value[point].is_finite() || !w.transition_value[point].is_finite() {
            bail!("the kernel gradient weight is non-finite at grid point {}", start + point);
        }
    }

    // Two applications of the same contraction rule, one per density.
    for (contraction, screened, value_weight, gradient_weight) in [
        (
            &c_density,
            &screened_density,
            &w.ground_value,
            &w.ground_gradient,
        ),
        (
            &c_transition,
            &screened_transition,
            &w.transition_value,
            &w.transition_gradient,
        ),
    ] {
        let mut weighted = Array2::<f64>::zeros((retained, point_count));
        for mu in 0..retained {
            for point in 0..point_count {
                weighted[(mu, point)] = (0..3)
                    .map(|axis| gradient_weight[axis][point] * ao_gradient[axis][(mu, point)])
                    .sum();
            }
        }
        let beta = linalg.matmul(screened, &weighted);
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
                // The "bra moved" piece of the gradient term: this AO's own
                // Hessian against the same per-point vector weight.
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
            let factor = grid.base_weights()[global] * w.integrand[point];
            for atom in 0..atom_count {
                for axis in 0..3 {
                    gradient[atom][axis] += factor * dw[atom][axis];
                }
            }
        }
    }
    Ok(gradient)
}
