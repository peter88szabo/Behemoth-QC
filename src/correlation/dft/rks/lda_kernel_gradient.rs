//! The closed-shell LDA forms of Furche Eq. (25)'s `V_xc^(xi) P` and
//! `f_xc^(xi) (X+Y)(X+Y)`.
//!
//! The restricted counterpart of [`super::super::uks::lda_kernel_gradient`],
//! and the simplest member of the family in two independent ways: a local
//! functional's integrand depends on position only through the densities and
//! never through their gradients, so no AO Hessian is ever contracted; and a
//! closed shell has one density rather than two, so every spin sum collapses.
//!
//! # The two integrands
//!
//! With `n` the total density each term is contracted against, and derivatives
//! taken with respect to the **total** density in the spin-unpolarized sense:
//!
//! ```text
//! trace(P V_xc) = integral w f_rho n
//! <n|K|n>       = integral w f_rho_rho n^2
//! ```
//!
//! # The four partial derivatives
//!
//! Each integrand depends on position through `rho` and through `n`, giving
//! two derivatives each, and each one is a quantity that already exists:
//!
//! | | `d/d rho` | `d/d n` |
//! |---|---|---|
//! | `trace(P V_xc)` | `f_rho_rho n` | `f_rho` |
//! | `<n\|K\|n>` | `f_rho_rho_rho n^2` | `2 f_rho_rho n` |
//!
//! The kernel row is twice the potential row because `<n|K|n>` is quadratic in
//! `n` while `trace(P V_xc)` is linear in it.
//!
//! # The contraction rule
//!
//! For an integrand `w X rho_M^xi` with
//! `rho_M = sum M_{mu nu} chi_mu chi_nu`, the contribution is the AO
//! derivative contracted against `M` with per-point weight `-2 w X`. The minus
//! two is not a convention: moving an atom moves its own basis functions, so
//! `d chi / d xi = - grad chi`, and a symmetric `M` contributes bra and ket
//! equally. It is applied twice here -- once against the ground-state density
//! and once against the contracted one -- where the unrestricted file applies
//! it four times.
//!
//! # Which density
//!
//! Totals throughout, matching
//! [`super::super::xc_integrator::PreparedXcIntegrator::apply_restricted_kernel`]
//! and `apply_restricted_third_derivative`, both of which take the total
//! density and the total direction rather than per-spin halves. A caller
//! scaling one must scale all of them identically.

use anyhow::{bail, Context, Result};
use ndarray::{Array2, Axis};
use rayon::prelude::*;

use super::super::ao_grid::PreparedAoBasis;
use super::super::functionals::{LdaOutput, LdaThirdDerivativeFunctional};
use super::super::molecular_grid::MolecularGrid;
use super::super::partition::{BeckeGradientScratch, BeckePartition};
use super::kernel_gradient::XcGradientTerm;
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;
use crate::numeric::blas_threads::SingleThreadedBlas;
use crate::numeric::linalg::{Backend, LinAlg};

const AO_SCREENING_THRESHOLD: f64 = 1.0e-14;

/// The geometric derivative of the closed-shell LDA kernel contracted twice
/// with the transition density.
#[allow(clippy::too_many_arguments)]
pub fn restricted_lda_kernel_geometric_gradient<F>(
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

/// The full geometric derivative of `trace(P V_xc[rho])`.
///
/// The *complete* derivative, not Eq. (31)'s first-derivative form: `P`
/// multiplies the Kohn-Sham matrix, so the functional's own argument moves
/// with the nuclei too. Dropping that dependence is a trap this code has
/// already fallen into once, on the GGA path.
#[allow(clippy::too_many_arguments)]
pub fn restricted_lda_potential_geometric_gradient<F>(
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
    density: &Array2<f64>,
    transition: &Array2<f64>,
    atom_count: usize,
    partition: Option<&BeckePartition>,
    term: XcGradientTerm,
) -> Result<Vec<[f64; 3]>>
where
    F: LdaThirdDerivativeFunctional,
{
    let basis = PreparedAoBasis::new(molecule, representation)?;
    let number_of_aos = basis.number_of_aos();
    for matrix in [density, transition] {
        if matrix.dim() != (number_of_aos, number_of_aos) {
            bail!("the restricted LDA kernel gradient densities do not match the AO basis");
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
    let screened = [screen(density), screen(transition)];

    let linalg = LinAlg::new(Backend::Auto)
        .context("failed to initialize linear algebra for the restricted LDA kernel gradient")?;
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
    let rho: Vec<f64> = fields[0].iter().map(|v| v.max(0.0)).collect();

    let mut potentials = vec![LdaOutput::default(); point_count];
    functional.evaluate_restricted_batch(&rho, &mut potentials);
    let mut kernels = vec![0.0f64; point_count];
    functional.evaluate_restricted_kernel_batch(&rho, &mut kernels)?;
    // Only the kernel term needs third derivatives: `trace(P V_xc)` is linear
    // in the contracted density, so the functional's argument moving once is
    // covered by the second derivatives.
    let mut third = vec![0.0f64; point_count];
    if term == XcGradientTerm::Kernel {
        functional.evaluate_restricted_third_derivative_batch(&rho, &mut third)?;
    }

    // Two weights: one for the ground-state density and one for the contracted
    // density, in that order, matching `screened` above.
    let mut weight = [vec![0.0; point_count], vec![0.0; point_count]];
    let mut integrand = vec![0.0; point_count];
    for point in 0..point_count {
        let quadrature = grid.weights()[start + point];
        let n = fields[1][point];
        // `LdaOutput`'s alpha channel is the closed-shell potential when the
        // restricted evaluator filled it.
        let f_rho = potentials[point].potential_alpha;
        let f_rho_rho = kernels[point];

        match term {
            XcGradientTerm::Potential => {
                integrand[point] = f_rho * n;
                weight[0][point] = -2.0 * quadrature * f_rho_rho * n;
                weight[1][point] = -2.0 * quadrature * f_rho;
            }
            XcGradientTerm::Kernel => {
                integrand[point] = f_rho_rho * n * n;
                weight[0][point] = -2.0 * quadrature * third[point] * n * n;
                weight[1][point] = -2.0 * quadrature * 2.0 * f_rho_rho * n;
            }
        }
        if !weight.iter().all(|w| w[point].is_finite()) {
            bail!(
                "the restricted LDA kernel gradient weight is non-finite at grid point {}",
                start + point
            );
        }
    }

    // Two applications of the same contraction rule. With no gradient term in
    // the integrand there is no correction and no Hessian piece, so each one is
    // a single product.
    for which in 0..2 {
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
