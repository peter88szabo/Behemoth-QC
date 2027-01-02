//! Streamed derivative contractions for RI three-center integrals and metrics.

use anyhow::{bail, Result};
use ndarray::{Array1, Array2};
use rayon::prelude::*;
use std::ops::Range;
mod pure_j;
pub(crate) use pure_j::{contract_pure_j_three_center, contract_pure_j_metric};

use super::ri_auxiliary_basis::{AuxiliaryShell, RiAuxiliaryBasis};
use super::ri_three_center::RiThreeCenterScreening;
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::integrals::cartesian_to_spherical::{
    n_spherical, transform_four_index_adjoint_scalar, FourIndexSphericalScratch,
};
use crate::integrals::eri_gradient::{EriJet, EriValueAndGradient, PreparedGradientShellPair};
use crate::integrals::eri_mcmurchie::ContractedGaussian;
use crate::integrals::eri_obara_saika::{n_cart, os_shell_from_normalized_ao, OsShell, PreparedOsShellPair};
use crate::integrals::eri_obara_saika_and_grad::{
    eri_shell_block_hybrid_obara_saika_value_and_grad, EriGradientEngine,
};
use crate::integrals::eri_spherical::{spherical_eri_block_len, SphericalEriAlgorithm};
use crate::integrals::eri_spherical_and_grad::SphericalEriGradientEngine;
use crate::molecule::Molecule;
use crate::numeric::parallel::deterministic_cost_balanced_rows;

/// Separate fitted-integral force contributions for diagnostics.
pub(crate) struct RiFittedDerivativeGradient {
    pub(crate) three_center: Vec<[f64; 3]>,
    pub(crate) metric: Vec<[f64; 3]>,
}

/// Contracts analytic J derivatives and V derivatives with their adjoints.
///
/// The structure is Eq. 7 of Hattig, Hellweg, and Kohn, PCCP 8,
/// 1159 (2006), DOI 10.1039/B515355G, and Eqs. 22 and 23 of DiStasio et al.,
/// Journal of Computational Chemistry 28, 839 (2007), DOI 10.1002/jcc.20604.
/// Derivative blocks are consumed immediately and are never stored by nuclear
/// coordinate.
pub(crate) fn contract_ri_coulomb_derivatives(
    molecule: &Molecule,
    auxiliary_basis: &RiAuxiliaryBasis,
    representation: RhfBasisRepresentation,
    three_center_bar: &Array2<f64>,
    metric_bar: &Array2<f64>,
) -> Result<RiFittedDerivativeGradient> {
    let nao = number_of_orbital_functions(molecule, representation)?;
    let naux = auxiliary_basis.number_of_functions();
    let pair_count = nao * (nao + 1) / 2;
    if three_center_bar.dim() != (pair_count, naux) || metric_bar.dim() != (naux, naux) {
        bail!("RI fitted derivative adjoints have inconsistent dimensions");
    }
    contract_ri_coulomb_derivatives_with_coefficients(
        molecule,
        auxiliary_basis,
        representation,
        |pair, auxiliary| three_center_bar[(pair, auxiliary)],
        |first, second| {
            if first == second {
                metric_bar[(first, second)]
            } else {
                metric_bar[(first, second)] + metric_bar[(second, first)]
            }
        },
        0.0,
        None,
    )
}

/// Contracts RI-J derivatives directly from density and fitted coefficients.
///
/// The product-form adjoints are evaluated inside the derivative shell loops,
/// avoiding pair-by-auxiliary and auxiliary-by-auxiliary adjoint matrices.
pub(crate) fn contract_ri_j_derivatives(
    molecule: &Molecule,
    auxiliary_basis: &RiAuxiliaryBasis,
    representation: RhfBasisRepresentation,
    pair_density: &[f64],
    fitted_density: &Array1<f64>,
    integral_tolerance: f64,
    screening: Option<&RiThreeCenterScreening>,
) -> Result<RiFittedDerivativeGradient> {
    let nao = number_of_orbital_functions(molecule, representation)?;
    let naux = auxiliary_basis.number_of_functions();
    if pair_density.len() != nao * (nao + 1) / 2 || fitted_density.len() != naux {
        bail!("RI-J derivative density factors have inconsistent dimensions");
    }
    contract_ri_coulomb_derivatives_with_coefficients(
        molecule,
        auxiliary_basis,
        representation,
        |pair, auxiliary| pair_density[pair] * fitted_density[auxiliary],
        |first, second| {
            let multiplicity = if first == second { -0.5 } else { -1.0 };
            multiplicity * fitted_density[first] * fitted_density[second]
        },
        integral_tolerance,
        screening,
    )
}

fn contract_ri_coulomb_derivatives_with_coefficients<ThreeCenterCoefficient, MetricCoefficient>(
    molecule: &Molecule,
    auxiliary_basis: &RiAuxiliaryBasis,
    representation: RhfBasisRepresentation,
    three_center_coefficient: ThreeCenterCoefficient,
    metric_coefficient: MetricCoefficient,
    integral_tolerance: f64,
    screening: Option<&RiThreeCenterScreening>,
) -> Result<RiFittedDerivativeGradient>
where
    ThreeCenterCoefficient: Fn(usize, usize) -> f64 + Sync,
    MetricCoefficient: Fn(usize, usize) -> f64 + Sync,
{
    Ok(RiFittedDerivativeGradient {
        three_center: contract_three_center_with_coefficients(
            molecule,
            auxiliary_basis,
            representation,
            three_center_coefficient,
            integral_tolerance,
            screening,
            None,
            None,
            None,
        )?,
        metric: contract_metric_with_coefficients(
            molecule,
            auxiliary_basis,
            representation,
            metric_coefficient,
            false,
        ),
    })
}

/// Contract full packed three-centre and metric adjoints for a fitted
/// gradient (Eh/bohr). Use the same ordered panel kernel as the SCF
/// derivative, with the entire auxiliary space as one input panel. For
/// spherical functions, transform the scalar adjoint to Cartesian form
/// once per shell triple before taking the dot product with its jets.
/// Thus we do not transform nine separate Cartesian derivative tensors.
/// A screen can zero out an adjoint, but a vanishing *integral* never
/// suppresses its derivative. No integral or coefficient cutoff is used.
pub(crate) fn contract_ri_panel_derivatives(
    molecule: &Molecule,
    auxiliary_basis: &RiAuxiliaryBasis,
    representation: RhfBasisRepresentation,
    three_center_bar: &Array2<f64>,
    metric_bar: &Array2<f64>,
) -> Result<RiFittedDerivativeGradient> {
    let metric =
        contract_ri_metric_derivatives(molecule, auxiliary_basis, representation, metric_bar)?;
    let three_center = contract_ri_three_center_derivative_panel(
        molecule,
        auxiliary_basis,
        representation,
        0..auxiliary_basis.shells().len(),
        three_center_bar,
    )?;
    Ok(RiFittedDerivativeGradient {
        three_center,
        metric,
    })
}

/// Contracts a packed-pair by auxiliary-function panel. Auxiliary shell bounds
/// prevent revisiting other panels; AO off-diagonal weights belong in `bar`.
pub(crate) fn contract_ri_three_center_derivative_panel(
    molecule: &Molecule,
    auxiliary_basis: &RiAuxiliaryBasis,
    representation: RhfBasisRepresentation,
    shell_range: Range<usize>,
    bar: &Array2<f64>,
) -> Result<Vec<[f64; 3]>> {
    let shells = auxiliary_basis.shells();
    if shell_range.is_empty() || shell_range.end > shells.len() {
        bail!("invalid RI derivative auxiliary-shell panel");
    }
    let first = shells[shell_range.start].first_function;
    let last = &shells[shell_range.end - 1];
    let end = last.first_function + shell_count(last.shell.l, representation);
    let nao = number_of_orbital_functions(molecule, representation)?;
    if bar.dim() != (nao * (nao + 1) / 2, end - first) {
        bail!("RI derivative panel has inconsistent dimensions");
    }
    // An identically zero integral adjoint contributes no force, even if
    // the integral derivative itself is nonzero. Test this BEFORE entering
    // the expensive derivative kernel, not only while accumulating its output.
    let active_pairs = bar
        .outer_iter()
        .map(|row| row.iter().any(|&coefficient| coefficient != 0.0))
        .collect::<Vec<_>>();
    contract_three_center_with_coefficients(
        molecule,
        auxiliary_basis,
        representation,
        |pair, p| bar[(pair, p - first)],
        0.0,
        None,
        Some(shell_range),
        Some(&active_pairs),
        None,
    )
}

/// Contracts a full metric adjoint once. Off-diagonal entries are combined here.
pub(crate) fn contract_ri_metric_derivatives(
    molecule: &Molecule,
    auxiliary_basis: &RiAuxiliaryBasis,
    representation: RhfBasisRepresentation,
    bar: &Array2<f64>,
) -> Result<Vec<[f64; 3]>> {
    let naux = auxiliary_basis.number_of_functions();
    if bar.dim() != (naux, naux) {
        bail!("RI metric derivative adjoint has inconsistent dimensions");
    }
    Ok(contract_metric_with_coefficients(
        molecule,
        auxiliary_basis,
        representation,
        |p, q| {
            if p == q {
                bar[(p, q)]
            } else {
                bar[(p, q)] + bar[(q, p)]
            }
        },
        true,
    ))
}

#[allow(clippy::too_many_arguments)]
fn contract_three_center_with_coefficients<F>(
    molecule: &Molecule,
    auxiliary_basis: &RiAuxiliaryBasis,
    representation: RhfBasisRepresentation,
    three_center_coefficient: F,
    integral_tolerance: f64,
    screening: Option<&RiThreeCenterScreening>,
    panel: Option<Range<usize>>,
    active_pairs: Option<&[bool]>,
    separable: Option<(&[f64], &Array1<f64>)>,
) -> Result<Vec<[f64; 3]>>
where
    F: Fn(usize, usize) -> f64 + Sync,
{
    let orbital_shells = orbital_shells(molecule, representation)?;
    // New RI-JK panels use thread-count-independent rows and ordered reduction.
    // Other RI callers retain their established scheduler.
    let three_center_tasks = if panel.is_some() {
        (0..orbital_shells.len()).map(|row| vec![row]).collect()
    } else {
        scheduled_rows(&three_center_row_costs(
            &orbital_shells,
            auxiliary_basis.shells(),
            representation,
        ))
    };
    let optimize_order = panel.is_some();
    let separable = separable.filter(|_| optimize_order
        && matches!(representation, RhfBasisRepresentation::Spherical));
    let range = panel.unwrap_or(0..auxiliary_basis.shells().len());
    // Auxiliary/dummy pairs are immutable across every orbital pair in this
    // panel. Retain compact derivative seeds instead of rebuilding them for
    // each shell triple; the dummy fourth center never contributes a force.
    let prepared_auxiliaries = range.clone().map(|index| {
        let shell = &auxiliary_basis.shells()[index].shell;
        let constant = constant_shell(shell.cent);
        let raw = PreparedOsShellPair::from_shells(shell, &constant);
        let ket = PreparedGradientShellPair::from_energy_pair(&raw, 2, 3);
        let bra = optimize_order.then(|| PreparedGradientShellPair::from_energy_pair(&raw, 0, 1));
        // Pure J has bar_(ab),p = D_(ab) d_p. Transform d once per auxiliary
        // shell instead of retransforming its product with every orbital pair.
        let fitted_cartesian = separable.map(|(_, fitted)| {
            let auxiliary = &auxiliary_basis.shells()[index];
            let spherical = (0..shell_count(shell.l, representation))
                .map(|i| fitted[auxiliary.first_function+i]).collect::<Vec<_>>();
            let mut cartesian = vec![0.0; n_cart(shell.l)];
            transform_four_index_adjoint_scalar([shell.l,0,0,0], &spherical,
                &mut FourIndexSphericalScratch::default(), &mut cartesian);
            cartesian
        });
        (constant, ket, bra, fitted_cartesian)
    }).collect::<Vec<_>>();
    let three_center_partials = three_center_tasks
        .into_par_iter()
        // Reuse derivative engines and transform storage across the rows
        // handled by one Rayon job. Each row still returns its own gradient
        // and the indexed collection retains the original reduction order.
        .map_init(|| (
            RiGradientBlockEngine::new(representation), Vec::<f64>::new(),
            Vec::<f64>::new(), FourIndexSphericalScratch::default(),
            Vec::<f64>::new(),
        ), |(engine, spherical_coefficients, cartesian_coefficients, adjoint_scratch, cartesian_pair), shell_a_rows| {
            let mut gradient = vec![[0.0; 3]; molecule.atom.len()];
            for shell_a_index in shell_a_rows {
                let shell_a = &orbital_shells[shell_a_index];
                let count_a = shell_count(shell_a.shell.l, representation);
                for (shell_b_index, shell_b) in orbital_shells[..=shell_a_index].iter().enumerate()
                {
                    let count_b = shell_count(shell_b.shell.l, representation);
                    if active_pairs.is_some_and(|active| {
                        !(0..count_a).any(|component_a| {
                            let mu = shell_a.first_function + component_a;
                            (0..count_b).any(|component_b| {
                                let nu = shell_b.first_function + component_b;
                                nu <= mu && active[ao_pair_index(mu, nu)]
                            })
                        })
                    }) {
                        continue;
                    }
                    let swap_ab = optimize_order && shell_b.shell.l > shell_a.shell.l;
                    let (a, b) = if swap_ab {
                        (&shell_b.shell, &shell_a.shell)
                    } else {
                        (&shell_a.shell, &shell_b.shell)
                    };
                    let raw_pair = PreparedOsShellPair::from_shells(a, b);
                    let bra = PreparedGradientShellPair::from_energy_pair(&raw_pair, 0, 1);
                    let ket_orbital = optimize_order.then(||
                        PreparedGradientShellPair::from_energy_pair(&raw_pair, 2, 3));
                    if let Some((density, _)) = separable {
                        spherical_coefficients.resize(count_a*count_b,0.0);
                        spherical_coefficients.fill(0.0);
                        for ia in 0..count_a {
                            let mu = shell_a.first_function+ia;
                            for ib in 0..count_b {
                                let nu = shell_b.first_function+ib;
                                if shell_a_index == shell_b_index && nu > mu { continue; }
                                let ab = if swap_ab { ib*count_a+ia } else { ia*count_b+ib };
                                spherical_coefficients[ab] = density[ao_pair_index(mu,nu)];
                            }
                        }
                        cartesian_pair.resize(n_cart(a.l)*n_cart(b.l),0.0);
                        transform_four_index_adjoint_scalar([a.l,b.l,0,0],
                            spherical_coefficients,adjoint_scratch,cartesian_pair);
                    }
                    for (shell_p_index, (constant, ket, bra_auxiliary, fitted_cartesian)) in range.clone().zip(&prepared_auxiliaries) {
                        let shell_p = &auxiliary_basis.shells()[shell_p_index];
                        // Moving a single atom translates every real center of
                        // this integral together, so its net nuclear derivative
                        // is exactly zero. Atom identity, not coincident geometry,
                        // is essential: different nuclei still have separate forces.
                        if optimize_order && shell_a.atom_index == shell_b.atom_index
                            && shell_a.atom_index == shell_p.atom_index {
                            continue;
                        }
                        if screening.is_some_and(|bounds| {
                            bounds.screens(
                                shell_a_index,
                                shell_b_index,
                                shell_p_index,
                                integral_tolerance,
                            )
                        }) {
                            continue;
                        }
                        let count_p = shell_count(shell_p.shell.l, representation);
                        let p = &shell_p.shell;
                        let swap_pairs = optimize_order && (p.l, p.l, 0) > (a.l + b.l, a.l, b.l);
                        let (first, second, third, fourth, first_pair, second_pair) = if swap_pairs {
                            (p, constant, a, b,
                                bra_auxiliary.as_ref().unwrap(), ket_orbital.as_ref().unwrap())
                        } else {
                            (a, b, p, constant, &bra, ket)
                        };
                        let orbital_first = if swap_pairs { 2 } else { 0 };
                        let center_a = orbital_first + usize::from(swap_ab);
                        let center_b = orbital_first + usize::from(!swap_ab);
                        let center_p = if swap_pairs { 0 } else { 2 };
                        if optimize_order && matches!(representation, RhfBasisRepresentation::Spherical) {
                            // Contract <bar_s, T dI_c> as <T^t bar_s, dI_c>.
                            // Transform one scalar adjoint, not nine derivative
                            // channels. Preserve canonical AO-pair multiplicity
                            // by leaving the unused spherical triangle zero.
                            let angular = [first.l, second.l, third.l, fourth.l];
                            let cartesian_length = angular.map(n_cart).iter().product();
                            cartesian_coefficients.resize(cartesian_length, 0.0);
                            if let Some(fitted) = fitted_cartesian {
                                if swap_pairs {
                                    for (row,&factor) in cartesian_coefficients
                                        .chunks_mut(cartesian_pair.len()).zip(fitted) {
                                        for (out,&density) in row.iter_mut().zip(cartesian_pair.iter()) {
                                            *out = density*factor;
                                        }
                                    }
                                } else {
                                    for (row,&density) in cartesian_coefficients
                                        .chunks_mut(fitted.len()).zip(cartesian_pair.iter()) {
                                        for (out,&factor) in row.iter_mut().zip(fitted) {
                                            *out = density*factor;
                                        }
                                    }
                                }
                            } else {
                            spherical_coefficients.resize(count_a * count_b * count_p, 0.0);
                            spherical_coefficients.fill(0.0);
                            for ia in 0..count_a {
                                let mu = shell_a.first_function + ia;
                                for ib in 0..count_b {
                                    let nu = shell_b.first_function + ib;
                                    if shell_a_index == shell_b_index && nu > mu { continue; }
                                    let pair = ao_pair_index(mu, nu);
                                    let ab = if swap_ab { ib * count_a + ia } else { ia * count_b + ib };
                                    for ip in 0..count_p {
                                        let index = if swap_pairs { ip * count_a * count_b + ab }
                                            else { ab * count_p + ip };
                                        spherical_coefficients[index] = three_center_coefficient(
                                            pair, shell_p.first_function + ip);
                                    }
                                }
                            }
                            transform_four_index_adjoint_scalar(
                                angular, spherical_coefficients, adjoint_scratch,
                                cartesian_coefficients,
                            );
                            }
                            let block = engine.cartesian.evaluate_prepared_gradient_jets(
                                first, second, third, fourth, first_pair, second_pair, 0.0,
                                prefer_explicit_ri_gradient(angular),
                            );
                            let mut contracted = EriJet::ZERO;
                            for (&coefficient, integral) in cartesian_coefficients.iter().zip(block) {
                                if coefficient == 0.0 { continue; }
                                for component in 0..9 {
                                    contracted.derivative[component] += coefficient * integral.derivative[component];
                                }
                            }
                            for (atom, center) in [(shell_a.atom_index, center_a),
                                (shell_b.atom_index, center_b), (shell_p.atom_index, center_p)] {
                                accumulate_center(&mut gradient, atom, 1.0,
                                    jet_center_derivative(&contracted, center));
                            }
                            continue;
                        }
                        let block = engine.evaluate_prepared(
                            first, second, third, fourth, first_pair, second_pair,
                        );
                        for component_a in 0..count_a {
                            let mu = shell_a.first_function + component_a;
                            for component_b in 0..count_b {
                                let nu = shell_b.first_function + component_b;
                                if shell_a_index == shell_b_index && nu > mu {
                                    continue;
                                }
                                let pair = ao_pair_index(mu, nu);
                                for component_p in 0..count_p {
                                    let p = shell_p.first_function + component_p;
                                    let coefficient = three_center_coefficient(pair, p);
                                    if coefficient == 0.0 {
                                        continue;
                                    }
                                    let pair_component = if swap_ab {
                                        component_b * count_a + component_a
                                    } else {
                                        component_a * count_b + component_b
                                    };
                                    let index = if swap_pairs {
                                        component_p * count_a * count_b + pair_component
                                    } else {
                                        pair_component * count_p + component_p
                                    };
                                    let integral = &block[index];
                                    // A zero integral may have a nonzero derivative.
                                    // Zero tolerance explicitly requests unscreened derivatives.
                                    if integral_tolerance > 0.0
                                        && integral.value.abs() <= integral_tolerance
                                    {
                                        continue;
                                    }
                                    accumulate_center(
                                        &mut gradient,
                                        shell_a.atom_index,
                                        coefficient,
                                        jet_center_derivative(integral, center_a),
                                    );
                                    accumulate_center(
                                        &mut gradient,
                                        shell_b.atom_index,
                                        coefficient,
                                        jet_center_derivative(integral, center_b),
                                    );
                                    accumulate_center(
                                        &mut gradient,
                                        shell_p.atom_index,
                                        coefficient,
                                        jet_center_derivative(integral, center_p),
                                    );
                                }
                            }
                        }
                    }
                }
            }
            gradient
        })
        .collect::<Vec<_>>();
    Ok(reduce_gradients_in_task_order(
        three_center_partials,
        molecule.atom.len(),
    ))
}

fn contract_metric_with_coefficients<F>(
    molecule: &Molecule,
    auxiliary_basis: &RiAuxiliaryBasis,
    representation: RhfBasisRepresentation,
    metric_coefficient: F,
    fixed_rows: bool,
) -> Vec<[f64; 3]>
where
    F: Fn(usize, usize) -> f64 + Sync,
{
    let auxiliary_shells = auxiliary_basis.shells();
    let metric_tasks = if fixed_rows {
        (0..auxiliary_shells.len()).map(|row| vec![row]).collect()
    } else {
        scheduled_rows(&metric_row_costs(auxiliary_shells, representation))
    };
    let metric_partials = metric_tasks
        .into_par_iter()
        .map_init(|| (RiGradientBlockEngine::new(representation), Vec::new()),
            |(engine, block), shell_p_rows| {
            let mut gradient = vec![[0.0; 3]; molecule.atom.len()];
            for shell_p_index in shell_p_rows {
                let shell_p = &auxiliary_shells[shell_p_index];
                let count_p = shell_count(shell_p.shell.l, representation);
                let constant_p = constant_shell(shell_p.shell.cent);
                for (shell_q_index, shell_q) in
                    auxiliary_shells[..=shell_p_index].iter().enumerate()
                {
                    if fixed_rows && shell_p.atom_index == shell_q.atom_index {
                        continue;
                    }
                    let count_q = shell_count(shell_q.shell.l, representation);
                    let constant_q = constant_shell(shell_q.shell.cent);
                    block.resize(count_p * count_q, EriValueAndGradient::default());
                    engine.evaluate(
                        &shell_p.shell,
                        &constant_p,
                        &shell_q.shell,
                        &constant_q,
                        block,
                    );
                    for component_p in 0..count_p {
                        let p = shell_p.first_function + component_p;
                        for component_q in 0..count_q {
                            let q = shell_q.first_function + component_q;
                            if shell_p_index == shell_q_index && q > p {
                                continue;
                            }
                            let coefficient = metric_coefficient(p, q);
                            if coefficient == 0.0 {
                                continue;
                            }
                            let integral = &block[component_p * count_q + component_q];
                            accumulate_center(
                                &mut gradient,
                                shell_p.atom_index,
                                coefficient,
                                integral.center_derivatives[0],
                            );
                            accumulate_center(
                                &mut gradient,
                                shell_q.atom_index,
                                coefficient,
                                integral.center_derivatives[2],
                            );
                        }
                    }
                }
            }
            gradient
        })
        .collect::<Vec<_>>();
    reduce_gradients_in_task_order(metric_partials, molecule.atom.len())
}

fn number_of_orbital_functions(
    molecule: &Molecule,
    representation: RhfBasisRepresentation,
) -> Result<usize> {
    let shells = orbital_shells(molecule, representation)?;
    let number_of_aos = shells
        .last()
        .map(|shell| shell.first_function + shell_count(shell.shell.l, representation))
        .unwrap_or(0);
    if number_of_aos == 0 {
        bail!("RI derivative integrals require a nonempty orbital basis");
    }
    Ok(number_of_aos)
}

#[derive(Clone, Debug)]
pub(super) struct OrbitalShell {
    pub(super) first_function: usize,
    pub(super) atom_index: usize,
    pub(super) shell: OsShell,
}

pub(super) fn orbital_shells(
    molecule: &Molecule,
    representation: RhfBasisRepresentation,
) -> Result<Vec<OrbitalShell>> {
    let mut shells = Vec::new();
    let mut first_function = 0usize;
    for (atom_index, atom) in molecule.atom.iter().enumerate() {
        for basis_shell in &atom.basis.shells {
            let angular = basis_shell
                .lshells
                .first()
                .ok_or_else(|| anyhow::anyhow!("molecular basis contains an empty shell"))?;
            let shell = os_shell_from_normalized_ao(ContractedGaussian::new(
                &atom.coord,
                angular,
                &basis_shell.exponents,
                &basis_shell.coefficients,
            ));
            let count = shell_count(shell.l, representation);
            shells.push(OrbitalShell {
                first_function,
                atom_index,
                shell,
            });
            first_function += count;
        }
    }
    Ok(shells)
}

struct RiGradientBlockEngine {
    representation: RhfBasisRepresentation,
    cartesian: EriGradientEngine,
    spherical: SphericalEriGradientEngine,
}

// The scalar energy driver already routes dp-ds through the general OS
// recurrence. Measure the same choice for RI's constant-partner derivative
// blocks, without changing conventional four-center gradient dispatch.
fn prefer_explicit_ri_gradient(angular: [usize; 4]) -> bool {
    angular != [2, 1, 2, 0]
}

impl RiGradientBlockEngine {
    fn new(representation: RhfBasisRepresentation) -> Self {
        Self {
            representation,
            cartesian: EriGradientEngine::new(),
            spherical: SphericalEriGradientEngine::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_prepared(
        &mut self,
        a: &OsShell,
        b: &OsShell,
        c: &OsShell,
        d: &OsShell,
        bra: &PreparedGradientShellPair,
        ket: &PreparedGradientShellPair,
    ) -> &[EriJet] {
        let use_hybrid = prefer_explicit_ri_gradient([a.l, b.l, c.l, d.l]);
        match self.representation {
            RhfBasisRepresentation::Cartesian => self.cartesian.evaluate_prepared_gradient_jets(
                a, b, c, d, bra, ket, 0.0, use_hybrid,
            ),
            RhfBasisRepresentation::Spherical => self.spherical.evaluate_prepared_gradient_jets(
                a, b, c, d, bra, ket, 0.0, use_hybrid,
            ),
        }
    }

    fn evaluate(
        &mut self,
        a: &OsShell,
        b: &OsShell,
        c: &OsShell,
        d: &OsShell,
        output: &mut [EriValueAndGradient],
    ) {
        match self.representation {
            RhfBasisRepresentation::Cartesian => {
                eri_shell_block_hybrid_obara_saika_value_and_grad(
                    &mut self.cartesian,
                    a,
                    b,
                    c,
                    d,
                    output,
                );
            }
            RhfBasisRepresentation::Spherical => {
                debug_assert_eq!(output.len(), spherical_eri_block_len([a.l, b.l, c.l, d.l]));
                self.spherical.eri_shell_block_value_and_grad(
                    a,
                    b,
                    c,
                    d,
                    SphericalEriAlgorithm::HybridObaraSaika,
                    output,
                );
            }
        }
    }
}

pub(super) fn constant_shell(center: [f64; 3]) -> OsShell {
    OsShell {
        cent: center,
        l: 0,
        expos: vec![0.0],
        coefs: vec![1.0],
        scale: vec![1.0],
    }
}

#[inline]
pub(super) fn shell_count(angular: usize, representation: RhfBasisRepresentation) -> usize {
    match representation {
        RhfBasisRepresentation::Cartesian => n_cart(angular),
        RhfBasisRepresentation::Spherical => n_spherical(angular),
    }
}

#[inline]
fn ao_pair_index(first: usize, second: usize) -> usize {
    let (larger, smaller) = if first >= second {
        (first, second)
    } else {
        (second, first)
    };
    larger * (larger + 1) / 2 + smaller
}

#[inline]
fn jet_center_derivative(jet: &EriJet, center: usize) -> [f64; 3] {
    if center == 3 {
        std::array::from_fn(|axis|
            -jet.derivative[axis] - jet.derivative[3 + axis] - jet.derivative[6 + axis])
    } else {
        std::array::from_fn(|axis| jet.derivative[3 * center + axis])
    }
}

#[inline]
fn accumulate_center(
    gradient: &mut [[f64; 3]],
    atom: usize,
    coefficient: f64,
    derivative: [f64; 3],
) {
    for axis in 0..3 {
        gradient[atom][axis] += coefficient * derivative[axis];
    }
}

/// Keeps the established canonical traversal for a one-worker run and uses
/// cost-balanced logical tasks only when the caller has requested parallelism.
fn scheduled_rows(row_costs: &[u64]) -> Vec<Vec<usize>> {
    if rayon::current_num_threads() == 1 {
        vec![(0..row_costs.len()).collect()]
    } else {
        deterministic_cost_balanced_rows(row_costs)
    }
}

/// Estimates the relative recurrence work of one shell.
///
/// Component count and primitive contraction length dominate the work, while
/// the angular factor reflects the larger recurrence graph of higher shells.
/// This estimate only schedules exact work and never screens an integral.
fn shell_work(shell: &OsShell, representation: RhfBasisRepresentation) -> u64 {
    (shell_count(shell.l, representation) as u64)
        .saturating_mul(shell.expos.len() as u64)
        .saturating_mul((shell.l + 1) as u64)
}

fn three_center_row_costs(
    orbital_shells: &[OrbitalShell],
    auxiliary_shells: &[AuxiliaryShell],
    representation: RhfBasisRepresentation,
) -> Vec<u64> {
    let auxiliary_work = auxiliary_shells
        .iter()
        .map(|shell| shell_work(&shell.shell, representation))
        .fold(0_u64, u64::saturating_add);
    let orbital_work = orbital_shells
        .iter()
        .map(|shell| shell_work(&shell.shell, representation))
        .collect::<Vec<_>>();
    let mut prefix = 0_u64;
    orbital_work
        .iter()
        .map(|&work_a| {
            prefix = prefix.saturating_add(work_a);
            work_a.saturating_mul(prefix).saturating_mul(auxiliary_work)
        })
        .collect()
}

fn metric_row_costs(
    auxiliary_shells: &[AuxiliaryShell],
    representation: RhfBasisRepresentation,
) -> Vec<u64> {
    let auxiliary_work = auxiliary_shells
        .iter()
        .map(|shell| shell_work(&shell.shell, representation))
        .collect::<Vec<_>>();
    let mut prefix = 0_u64;
    auxiliary_work
        .iter()
        .map(|&work_p| {
            prefix = prefix.saturating_add(work_p);
            work_p.saturating_mul(prefix)
        })
        .collect()
}

/// Merges partial nuclear gradients in logical-task order.
///
/// No worker writes shared gradient storage. Fixed task order makes the result
/// reproducible for a fixed thread count and avoids synchronization in the
/// integral loops.
fn reduce_gradients_in_task_order(
    partials: Vec<Vec<[f64; 3]>>,
    atom_count: usize,
) -> Vec<[f64; 3]> {
    let mut gradient = vec![[0.0; 3]; atom_count];
    for partial in partials {
        for atom in 0..atom_count {
            for axis in 0..3 {
                gradient[atom][axis] += partial[atom][axis];
            }
        }
    }
    gradient
}

#[cfg(test)]
mod rijk_regression_tests {
    use super::*;
    use crate::integrals::ri_three_center::build_ri_coulomb_integrals;

    /// Compare separate metric and three-centre terms against differentiating
    /// the integrals first. Distinct atoms, dissimilar angular momenta, zero
    /// rows, nonsymmetric metric weights and a strided input are intentional.
    #[test]
    fn pt2_half_transformed_derivatives_match_unscreened_jets() {
        let molecule = Molecule::new(
            "3
Asymmetric H2O
O   0.06  0.10   0.13
H  -0.75  0.01  -0.47
H   0.80 -0.07  -0.44
",
        )
        .basis("cc-pvdz");
        for rep in [RhfBasisRepresentation::Cartesian, RhfBasisRepresentation::Spherical] {
            let aux = RiAuxiliaryBasis::load_coulomb_exchange(
                &molecule, "def2-universal-jkfit", rep,
            ).unwrap();
            let n = number_of_orbital_functions(&molecule, rep).unwrap();
            let m = aux.number_of_functions();
            let bar = Array2::from_shape_fn((m, n * (n + 1) / 2), |(p, k)| {
                if k % 5 == 0 { 0. } else { ((p * 19 + k * 7) as f64).cos() * 0.021 }
            }).reversed_axes();
            let w = Array2::from_shape_fn((m, m), |(i, j)| {
                ((11 * i + 17 * j + 5) as f64).sin() * 0.017
            });
            let expected = contract_ri_coulomb_derivatives(&molecule, &aux, rep, &bar, &w).unwrap();
            for threads in [1, 4] {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                let actual = pool.install(|| {
                    contract_ri_panel_derivatives(&molecule, &aux, rep, &bar, &w).unwrap()
                });
                for (a, b) in [
                    (&actual.three_center, &expected.three_center),
                    (&actual.metric, &expected.metric),
                ] {
                    assert_eq!(a.len(), 3);
                    for (x, y) in a.iter().flatten().zip(b.iter().flatten()) {
                        assert!((x - y).abs() < 1e-10, "{rep:?}, {threads} threads: {x} vs {y}");
                    }
                }
            }
        }
    }

    #[test]
    fn rijk_same_atom_derivatives_cancel_but_coincident_atoms_do_not() {
        for xyz in [
            "1
H
H .13 -.17 .09
",
            "1
C
C .13 -.17 .09
",
            "1
Cl
Cl .13 -.17 .09
",
            "2
coincident, distinct atom labels
H .13 -.17 .09
H .13 -.17 .09
",
        ] {
            for rep in [RhfBasisRepresentation::Cartesian, RhfBasisRepresentation::Spherical] {
                let molecule = Molecule::new(xyz).basis("def2-svp");
                let aux = RiAuxiliaryBasis::load_coulomb_exchange(
                    &molecule, "def2-universal-jkfit", rep).unwrap();
                let n = number_of_orbital_functions(&molecule, rep).unwrap();
                let m = aux.number_of_functions();
                let bar = Array2::from_shape_fn((n * (n + 1) / 2, m),
                    |(pair, p)| ((pair * 7 + p * 3 + 1) as f64).sin() * 0.03);
                let metric = Array2::from_shape_fn((m, m),
                    |(p, q)| ((p * 11 + q * 5 + 1) as f64).sin() * 0.02);
                // This non-panel oracle still evaluates every same-atom block.
                let expected = contract_ri_coulomb_derivatives(
                    &molecule, &aux, rep, &bar, &metric).unwrap();
                for threads in [1, 4] {
                    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                    let actual = pool.install(|| (
                        contract_ri_three_center_derivative_panel(
                            &molecule, &aux, rep, 0..aux.shells().len(), &bar).unwrap(),
                        contract_ri_metric_derivatives(&molecule, &aux, rep, &metric).unwrap(),
                    ));
                    for (a, b) in [(&actual.0, &expected.three_center), (&actual.1, &expected.metric)] {
                        assert!(a.iter().flatten().zip(b.iter().flatten())
                            .all(|(a, b)| (a - b).abs() < 1e-9));
                        if molecule.atom.len() == 1 {
                            assert!(a.iter().flatten().all(|&x| x == 0.0));
                        } else {
                            assert!(a[0].iter().any(|x| x.abs() > 1e-4),
                                "distinct coincident atoms must retain individual derivatives");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn rijk_dpds_route_matches_explicit_reference() {
        let shell = |cent, l| OsShell { cent, l, expos: vec![0.6, 1.3],
            coefs: vec![0.7, -0.1], scale: vec![1.0; n_cart(l)] };
        let shells = [shell([0.1, -0.2, 0.3], 2), shell([-0.4, 0.2, 0.1], 1),
            shell([0.3, 0.1, -0.2], 2), constant_shell([0.3, 0.1, -0.2])];
        let bra = PreparedGradientShellPair::from_energy_pair(
            &PreparedOsShellPair::from_shells(&shells[0], &shells[1]), 0, 1);
        let ket = PreparedGradientShellPair::from_energy_pair(
            &PreparedOsShellPair::from_shells(&shells[2], &shells[3]), 2, 3);
        for rep in [RhfBasisRepresentation::Cartesian, RhfBasisRepresentation::Spherical] {
            let count = shell_count(2, rep) * shell_count(1, rep) * shell_count(2, rep);
            let mut expected = vec![EriValueAndGradient::default(); count];
            let mut engine = RiGradientBlockEngine::new(rep);
            // The old expanded API retains the explicit four-center dispatch.
            engine.evaluate(&shells[0], &shells[1], &shells[2], &shells[3], &mut expected);
            let actual = engine.evaluate_prepared(
                &shells[0], &shells[1], &shells[2], &shells[3], &bra, &ket);
            for (a, b) in actual.iter().zip(expected) {
                let a = a.into_public();
                assert!((a.value - b.value).abs() < 1e-10);
                assert!(a.center_derivatives.iter().flatten().zip(b.center_derivatives.iter().flatten())
                    .all(|(a, b)| (a - b).abs() < 1e-10));
            }
        }
    }

    #[test]
    fn rijk_ordered_panel_contraction_matches_unswapped_dense() {
        for (xyz, basis) in [
            ("3
water
O .12 -.07 .18
H .04 .77 -.43
H -.08 -.68 -.57
", "def2-svp"),
            ("2
HCl
Cl .13 -.17 .09
H .27 .11 1.36
", "def2-svp"),
            ("3
water f shells
O .12 -.07 .18
H .04 .77 -.43
H -.08 -.68 -.57
", "def2-tzvp"),
        ] {
            for rep in [RhfBasisRepresentation::Cartesian, RhfBasisRepresentation::Spherical] {
                let molecule = Molecule::new(xyz).basis(basis);
                let aux = RiAuxiliaryBasis::load_coulomb_exchange(&molecule, "def2-universal-jkfit", rep).unwrap();
                let n = number_of_orbital_functions(&molecule, rep).unwrap();
                let m = aux.number_of_functions();
                let bar = Array2::from_shape_fn((n * (n + 1) / 2, m), |(pair, p)| {
                    ((pair * 7 + p * 3 + 1) as f64).sin() * 0.03
                });
                // Non-panel contraction retains the original shell order.
                let expected = contract_ri_coulomb_derivatives(
                    &molecule, &aux, rep, &bar, &Array2::zeros((m, m)),
                ).unwrap().three_center;
                let mut previous = None;
                for threads in [1, 4, 8] {
                    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                    let actual = pool.install(|| contract_ri_three_center_derivative_panel(
                        &molecule, &aux, rep, 0..aux.shells().len(), &bar,
                    )).unwrap();
                    for (a, b) in actual.iter().flatten().zip(expected.iter().flatten()) {
                        assert!((a - b).abs() < 1e-9, "{basis} {rep:?}: {a:e} versus {b:e}");
                    }
                    if let Some(previous) = &previous {
                        // The established adaptive spherical transform uses
                        // pair-matrix contractions on one worker and sparse
                        // axis contractions on multiple workers. Their order
                        // differs at roundoff; four/eight workers use the same
                        // path and must retain exact ordered reductions.
                        if threads == 4 && matches!(rep, RhfBasisRepresentation::Spherical) {
                            let previous: &Vec<[f64; 3]> = previous;
                            assert!(actual.iter().flatten().zip(previous.iter().flatten())
                                .all(|(a, b)| (a - b).abs() < 1e-12));
                        } else {
                            assert_eq!(&actual, previous);
                        }
                    }
                    previous = Some(actual);
                }
            }
        }
    }

    #[test]
    fn rijk_zero_value_three_center_integral_has_nonzero_derivative() {
        for representation in [RhfBasisRepresentation::Cartesian, RhfBasisRepresentation::Spherical] {
        let molecule =
            Molecule::new("2
Axial H2
H 0.0 0.0 0.0
H 0.0 0.0 0.8
").basis("def2-svp");
        let auxiliary = RiAuxiliaryBasis::load_coulomb_exchange(
            &molecule,
            "def2-universal-jkfit",
            representation,
        )
        .unwrap();
        let orbital = orbital_shells(&molecule, representation).unwrap();
        let mu = orbital
            .iter()
            .find(|s| s.atom_index == 1 && s.shell.l == 0)
            .unwrap()
            .first_function;
        let nu = 0;
        let p = auxiliary
            .shells()
            .iter()
            .find(|s| s.atom_index == 0 && s.shell.l == 1)
            .unwrap()
            .first_function;
        let values = build_ri_coulomb_integrals(&molecule, &auxiliary, representation).unwrap();
        assert!(values.three_center.get(mu, nu, p).abs() < 1.0e-14);
        let n = values.three_center.number_of_aos();
        let m = auxiliary.number_of_functions();
        let mut bar = Array2::zeros((n * (n + 1) / 2, m));
        bar[(ao_pair_index(mu, nu), p)] = 1.0;
        let derivative = contract_ri_coulomb_derivatives(
            &molecule,
            &auxiliary,
            representation,
            &bar,
            &Array2::zeros((m, m)),
        )
        .unwrap();
        for threads in [1, 4, 8] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let actual = pool.install(|| contract_ri_three_center_derivative_panel(
                &molecule, &auxiliary, representation, 0..auxiliary.shells().len(), &bar,
            )).unwrap();
            for (a, b) in actual.iter().flatten().zip(derivative.three_center.iter().flatten()) {
                assert!((a - b).abs() < 1e-12);
            }
            let empty = pool.install(|| contract_ri_three_center_derivative_panel(
                &molecule, &auxiliary, representation, 0..auxiliary.shells().len(), &Array2::zeros(bar.dim()),
            )).unwrap();
            assert!(empty.iter().flatten().all(|&x| x == 0.0));
        }
        assert!(derivative.three_center[1][0].abs() > 1.0e-4);
        let value = |offset: f64| {
            let mut displaced = molecule.clone();
            displaced.atom[1].coord[0] += offset;
            let aux = RiAuxiliaryBasis::load_coulomb_exchange(
                &displaced,
                "def2-universal-jkfit",
                representation,
            )
            .unwrap();
            build_ri_coulomb_integrals(&displaced, &aux, representation)
                .unwrap()
                .three_center
                .get(mu, nu, p)
        };
        let fd = (value(1.0e-5) - value(-1.0e-5)) / 2.0e-5;
        assert!((fd - derivative.three_center[1][0]).abs() < 1.0e-8);
        }
    }

    #[test]
    fn rijk_f_g_derivative_centers_and_constant_dummy() {
        for representation in [
            RhfBasisRepresentation::Cartesian,
            RhfBasisRepresentation::Spherical,
        ] {
            let make_shell = |cent, l| OsShell {
                cent,
                l,
                expos: vec![0.8],
                coefs: vec![0.7],
                scale: vec![1.0; n_cart(l)],
            };
            let shells = [
                make_shell([0.1, -0.2, 0.3], 3),
                make_shell([-0.4, 0.2, 0.1], 0),
                make_shell([0.3, 0.1, -0.2], 4),
                constant_shell([0.3, 0.1, -0.2]),
            ];
            let count = shell_count(3, representation) * shell_count(4, representation);
            let evaluate = |shells: &[OsShell; 4]| {
                let mut result = vec![EriValueAndGradient::default(); count];
                RiGradientBlockEngine::new(representation).evaluate(
                    &shells[0],
                    &shells[1],
                    &shells[2],
                    &shells[3],
                    &mut result,
                );
                result
            };
            let baseline = evaluate(&shells);
            let bra = PreparedGradientShellPair::from_energy_pair(
                &PreparedOsShellPair::from_shells(&shells[0], &shells[1]), 0, 1,
            );
            let ket = PreparedGradientShellPair::from_energy_pair(
                &PreparedOsShellPair::from_shells(&shells[2], &shells[3]), 2, 3,
            );
            let mut engine = RiGradientBlockEngine::new(representation);
            let compact = engine.evaluate_prepared(
                &shells[0], &shells[1], &shells[2], &shells[3], &bra, &ket,
            );
            for (jet, reference) in compact.iter().zip(&baseline) {
                let expanded = jet.into_public();
                assert!((expanded.value - reference.value).abs() < 1e-11);
                for (a, b) in expanded.center_derivatives.iter().flatten()
                    .zip(reference.center_derivatives.iter().flatten()) {
                    assert!((a - b).abs() < 1e-11);
                }
            }
            for center in 0..3 {
                for axis in 0..3 {
                    let mut plus = shells.clone();
                    let mut minus = shells.clone();
                    plus[center].cent[axis] += 1.0e-5;
                    minus[center].cent[axis] -= 1.0e-5;
                    for ((a, b), reference) in evaluate(&plus)
                        .iter()
                        .zip(evaluate(&minus).iter())
                        .zip(&baseline)
                    {
                        let fd = (a.value - b.value) / 2.0e-5;
                        assert!((fd - reference.center_derivatives[center][axis]).abs() < 1.0e-7);
                    }
                }
            }
            for integral in baseline {
                for axis in 0..3 {
                    assert!(integral.center_derivatives[3][axis].abs() < 1.0e-12);
                    assert!(
                        integral
                            .center_derivatives
                            .iter()
                            .map(|d| d[axis])
                            .sum::<f64>()
                            .abs()
                            < 1.0e-10
                    );
                }
            }
        }
    }
}
