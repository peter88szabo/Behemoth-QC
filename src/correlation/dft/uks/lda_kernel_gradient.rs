//! The open-shell LDA forms of Furche Eq. (25)'s `V_xc^(xi) P` and
//! `f_xc^(xi) (X+Y)(X+Y)`.
//!
//! The local counterpart of [`super::kernel_gradient`], and substantially
//! smaller for one structural reason: a local functional's integrand depends
//! on position only through the densities themselves, never through their
//! gradients. So where the GGA file needs AO values, gradients **and**
//! Hessians, this needs values and gradients only.
//!
//! # The two integrands
//!
//! With `n_s` the spin blocks of the density each term is contracted against,
//!
//! ```text
//! trace(P V_xc) = integral w sum_s f_rho_s n_s
//! <n|K|n>       = integral w sum_st f_{rho_s rho_t} n_s n_t
//! ```
//!
//! # The four partial derivatives
//!
//! Each integrand depends on position through `rho_s` and `n_s`, so two
//! derivatives per spin. As in the GGA case they give back quantities that
//! already exist:
//!
//! | | `d/d rho_s` | `d/d n_s` |
//! |---|---|---|
//! | `trace(P V_xc)` | `dv_rho_s` | `f_rho_s` |
//! | `<n\|K\|n>` | `slope_rho_s` | `2 dv_rho_s` |
//!
//! where `dv_rho_s = sum_t f_{st} n_t` is the polarized kernel's own weight
//! and `slope_rho_s = sum_tu f_{stu} n_t n_u` is the third derivative's. The
//! kernel row is twice the potential row because `<n|K|n>` is quadratic in `n`
//! while `trace(P V_xc)` is linear.
//!
//! # The contraction rule
//!
//! For an integrand `w X_s rho_M_s^xi` with
//! `rho_M_s = sum M^s_{mu nu} chi_mu chi_nu`, the contribution is the AO
//! derivative contracted against `M^s` with per-point weight `-2 w X_s`. The
//! minus two is not a convention: moving an atom moves its own basis
//! functions, so `d chi / d xi = - grad chi`, and a symmetric `M` contributes
//! bra and ket equally. It is applied four times, twice against the
//! ground-state spin densities and twice against the contracted density's.

use anyhow::{bail, Context, Result};
use ndarray::{Array2, Axis};
use rayon::prelude::*;

use super::super::ao_grid::PreparedAoBasis;
use super::super::functionals::{
    LdaFunctional, LdaKernelOutput, LdaOutput, LdaThirdDerivativeFunctional,
    LdaThirdDerivativeOutput,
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

/// The geometric derivative of the polarized LDA kernel contracted twice with
/// the transition density.
#[allow(clippy::too_many_arguments)]
pub fn unrestricted_lda_kernel_geometric_gradient<F>(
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
    F: LdaThirdDerivativeFunctional,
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
///
/// As in the GGA case this is the complete derivative of the Kohn-Sham matrix
/// at fixed density: `P` multiplies that matrix, so the functional's arguments
/// move too.
#[allow(clippy::too_many_arguments)]
pub fn unrestricted_lda_potential_geometric_gradient<F>(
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
    F: LdaThirdDerivativeFunctional,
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
    F: LdaThirdDerivativeFunctional,
{
    let basis = PreparedAoBasis::new(molecule, representation)?;
    let number_of_aos = basis.number_of_aos();
    for matrix in density.iter().chain(transition.iter()) {
        if matrix.dim() != (number_of_aos, number_of_aos) {
            bail!("the unrestricted LDA kernel gradient densities do not match the AO basis");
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
    F: LdaThirdDerivativeFunctional,
{
    let point_count = end - start;
    let mut gradient = vec![[0.0; 3]; atom_count];
    // Values and gradients only: a local functional's integrand has no
    // dependence on the AO gradients, so no Hessian is ever contracted.
    let ao = basis.evaluate_batch_with_gradient(grid.batch(start..end));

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
    let screen = |matrix: &Array2<f64>| matrix.select(Axis(0), &active).select(Axis(1), &active);
    let screened: [Array2<f64>; 4] = [
        screen(density[0]),
        screen(density[1]),
        screen(transition[0]),
        screen(transition[1]),
    ];

    let linalg = LinAlg::new(Backend::Auto)
        .context("failed to initialize linear algebra for the LDA kernel gradient")?;
    let contracted: Vec<Array2<f64>> =
        screened.iter().map(|m| linalg.matmul(m, &values)).collect();
    let field = |contraction: &Array2<f64>| -> Vec<f64> {
        (0..point_count)
            .map(|point| {
                (0..retained)
                    .map(|index| values[(index, point)] * contraction[(index, point)])
                    .sum::<f64>()
            })
            .collect()
    };
    let fields: Vec<Vec<f64>> = contracted.iter().map(|c| field(c)).collect();
    let rho: [Vec<f64>; 2] = [
        fields[0].iter().map(|v| v.max(0.0)).collect(),
        fields[1].iter().map(|v| v.max(0.0)).collect(),
    ];

    let mut potentials = vec![LdaOutput::default(); point_count];
    functional.evaluate_batch(&rho[0], &rho[1], &mut potentials);
    let mut kernels = vec![LdaKernelOutput::default(); point_count];
    functional.evaluate_kernel_batch(&rho[0], &rho[1], &mut kernels)?;
    // Only the kernel term needs third derivatives: `trace(P V_xc)` is linear
    // in the contracted density, so `rho` moving moves the functional's
    // arguments once and the second derivatives suffice.
    let mut third = vec![LdaThirdDerivativeOutput::default(); point_count];
    if term == XcGradientTerm::Kernel {
        functional.evaluate_third_derivative_batch(&rho[0], &rho[1], &mut third)?;
    }

    let mut weight = [
        vec![0.0; point_count],
        vec![0.0; point_count],
        vec![0.0; point_count],
        vec![0.0; point_count],
    ];
    let mut integrand = vec![0.0; point_count];
    for point in 0..point_count {
        let quadrature = grid.weights()[start + point];
        let kernel = kernels[point];
        let n = [fields[2][point], fields[3][point]];
        let f_rho = [potentials[point].potential_alpha, potentials[point].potential_beta];
        // The polarized second derivative as a 2x2 block, so the spin sums
        // below read the same way the kernel's own contraction does.
        let second = [
            [kernel.alpha_alpha, kernel.alpha_beta],
            [kernel.alpha_beta, kernel.beta_beta],
        ];
        let delta_vrho = std::array::from_fn::<_, 2, _>(|spin| {
            (0..2).map(|other| second[spin][other] * n[other]).sum::<f64>()
        });

        match term {
            XcGradientTerm::Potential => {
                integrand[point] = (0..2).map(|s| f_rho[s] * n[s]).sum();
                for spin in 0..2 {
                    weight[spin][point] = -2.0 * quadrature * delta_vrho[spin];
                    weight[2 + spin][point] = -2.0 * quadrature * f_rho[spin];
                }
            }
            XcGradientTerm::Kernel => {
                integrand[point] = (0..2).map(|s| delta_vrho[s] * n[s]).sum();
                let g3 = third[point];
                let slope_vrho = std::array::from_fn::<_, 2, _>(|spin| {
                    let mut total = 0.0;
                    for other in 0..2 {
                        for last in 0..2 {
                            total += g3.rho_rho_rho(spin, other, last) * n[other] * n[last];
                        }
                    }
                    total
                });
                for spin in 0..2 {
                    weight[spin][point] = -2.0 * quadrature * slope_vrho[spin];
                    weight[2 + spin][point] = -2.0 * quadrature * 2.0 * delta_vrho[spin];
                }
            }
        }
        if !weight.iter().all(|w| w[point].is_finite()) {
            bail!(
                "the unrestricted LDA kernel gradient weight is non-finite at grid point {}",
                start + point
            );
        }
    }

    // Four applications of the same contraction rule. With no gradient term in
    // the integrand there is no `beta` correction and no Hessian piece, so
    // each one is a single product.
    for which in 0..4 {
        let contraction = &contracted[which];
        let point_weight = &weight[which];
        for index in 0..retained {
            let atom = ao_atom_indices[active[index]];
            for point in 0..point_count {
                let scalar = point_weight[point] * contraction[(index, point)];
                for axis in 0..3 {
                    let contribution = ao_gradient[axis][(index, point)] * scalar;
                    gradient[atom][axis] += contribution;
                    if partition.is_some() {
                        gradient[grid.owners()[start + point]][axis] -= contribution;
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
