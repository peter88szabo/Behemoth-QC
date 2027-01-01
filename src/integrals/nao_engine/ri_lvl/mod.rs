//! Pair-local Coulomb-metric resolution of the identity (RI-LVL).
//!
//! The global RI-V tensor couples every overlapping AO pair to every
//! long-ranged auxiliary potential. RI-LVL instead fits the product on atoms
//! A,B only in the auxiliary functions on A union B. The needed three-centre
//! quantities are genuine two-centre integrals: on either A or B, multiply an
//! AO by an auxiliary Coulomb potential, expand that angular product with
//! Gaunt coefficients, and translate it against the AO on the other centre by
//! spherical-Bessel transforms.
//!
//! This module is an independent Rust implementation of that mathematical
//! dataflow. It deliberately shares no source or tables with another code.

pub mod gradient;
mod on_site;

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use ndarray::Array2;

use super::auxiliary_basis::{MolecularAuxiliary, PlacedAuxiliary};
use super::basis::{NaoBasis, PlacedShell};
use super::conventions::{symmetric_pair_count, symmetric_pair_index};
use super::gaunt::product_expansion;
use super::ri_v::metric::{CoulombMetric, MetricOptions};
use super::ri_v::three_center::ThreeCenterTensor;
use super::sbt::{MomentumMesh, RadialTransformPlan};
use super::two_center::{
    prepare_translated_coulomb, prepare_translated_overlap, transform_channel, TransformedChannel,
    TranslatedRadial,
};
use crate::numeric::linalg::{Backend, LinAlg};

/// Numerical controls for the two-centre transforms.
#[derive(Clone, Copy, Debug)]
pub struct LocalRiOptions {
    pub momentum_points: usize,
    pub radial_points: usize,
    pub momentum_max: f64,
    pub absolute_metric_cut: f64,
    pub relative_metric_cut: f64,
}

/// Geometry pair tables retained from the energy build for analytic forces.
///
/// `TranslatedRadial` already contains both the radial integral and its
/// distance derivative. Keeping these compact tables avoids repeating the
/// dominant SBT translation work when a gradient follows an energy.
#[derive(Clone, Debug)]
pub(crate) struct LocalRiGradientCache {
    mesh: MomentumMesh,
    triple_translations: HashMap<(usize, usize, usize, usize), TranslatedRadial>,
    radial_onsite_energy_only: bool,
}
impl Default for LocalRiOptions {
    fn default() -> Self {
        Self {
            momentum_points: environment_usize("BEHEMOTH_NAO_LVL_K_POINTS", 300),
            radial_points: environment_usize("BEHEMOTH_NAO_LVL_RADIAL_POINTS", 360),
            momentum_max: environment_f64("BEHEMOTH_NAO_LVL_K_MAX", 60.0),
            absolute_metric_cut: 1.0e-12,
            relative_metric_cut: 1.0e-9,
        }
    }
}

/// Builds the molecular auxiliary Coulomb metric from atom-pair two-centre
/// SBT blocks, without touching the molecular integration grid.
pub fn build_two_center_metric(
    auxiliary: &MolecularAuxiliary,
    metric_options: &MetricOptions,
    options: &LocalRiOptions,
) -> Result<CoulombMetric> {
    let started = Instant::now();
    let mesh = MomentumMesh::new(1.0e-6, options.momentum_max, options.momentum_points)?;
    let mut plans = HashMap::<(usize, u64), RadialTransformPlan>::new();
    let mut transforms = HashMap::<usize, TransformedChannel>::new();

    for placed in auxiliary.placed() {
        let identity = Arc::as_ptr(&placed.channel) as usize;
        if transforms.contains_key(&identity) {
            continue;
        }
        let plan_key = (placed.angular_momentum(), placed.channel.r_cut().to_bits());
        if !plans.contains_key(&plan_key) {
            plans.insert(
                plan_key,
                RadialTransformPlan::new(
                    placed.angular_momentum(),
                    placed.channel.r_cut(),
                    options.radial_points,
                    &mesh,
                )?,
            );
        }
        let plan = plans
            .get(&plan_key)
            .expect("two-centre metric transform plan was just inserted");
        let radial_values: Vec<f64> = plan
            .radial_nodes()
            .iter()
            .map(|&r| placed.channel.radial_value(r))
            .collect();
        transforms.insert(
            identity,
            TransformedChannel {
                angular_momentum: placed.angular_momentum(),
                transformed: plan.apply(&radial_values)?,
            },
        );
    }

    let dimension = auxiliary.function_count();
    let mut values = Array2::<f64>::zeros((dimension, dimension));
    let mut translated_blocks = 0usize;
    let mut on_site = std::env::var_os("BEHEMOTH_NAO_LVL_RADIAL_ONSITE")
        .map(|_| on_site::OnSiteIntegrals::new(options.radial_points));
    for (left_index, left) in auxiliary.placed().iter().enumerate() {
        let left_identity = Arc::as_ptr(&left.channel) as usize;
        for (right_index, right) in auxiliary.placed().iter().enumerate().take(left_index + 1) {
            let right_identity = Arc::as_ptr(&right.channel) as usize;
            if left.atom_index == right.atom_index {
                if let Some(radial) = &mut on_site {
                    for lc in 0..left.component_count() {
                        for rc in 0..right.component_count() {
                            let row = left.first_function + lc;
                            let col = right.first_function + rc;
                            let value = radial.metric(left, lc, right, rc);
                            values[(row, col)] = value;
                            values[(col, row)] = value;
                        }
                    }
                    continue;
                }
            }
            let translated = prepare_translated_coulomb(
                &transforms[&left_identity],
                &transforms[&right_identity],
                subtract(right.center, left.center),
                &mesh,
            )?;
            translated_blocks += 1;
            for left_component in 0..left.component_count() {
                let right_end = if left_index == right_index {
                    left_component + 1
                } else {
                    right.component_count()
                };
                for right_component in 0..right_end {
                    let row = left.first_function + left_component;
                    let column = right.first_function + right_component;
                    let value = translated.contract(left_component, right_component)?;
                    values[(row, column)] = value;
                    values[(column, row)] = value;
                }
            }
        }
    }
    let metric = CoulombMetric::from_symmetric_values(values, metric_options)?;
    if std::env::var_os("BEHEMOTH_NAO_PROFILE").is_some() {
        eprintln!(
            "NAO RI-LVL two-centre metric: {:.3}s, {} species channels, {translated_blocks} translated blocks",
            started.elapsed().as_secs_f64(),
            transforms.len()
        );
    }
    Ok(metric)
}

/// Builds an RI-LVL tensor, represented in a metric-square-root factor so the
/// existing J/K contractions can consume it without four-centre integrals.
pub fn build_local_tensor(
    basis: &NaoBasis,
    auxiliary: &MolecularAuxiliary,
    metric: &CoulombMetric,
    options: &LocalRiOptions,
) -> Result<ThreeCenterTensor> {
    let started = Instant::now();
    let orbital_count = basis.orbital_count();
    let pair_count = symmetric_pair_count(orbital_count);
    let auxiliary_count = auxiliary.function_count();
    if metric.dimension() != auxiliary_count {
        bail!(
            "RI-LVL metric dimension {} does not match {auxiliary_count} auxiliaries",
            metric.dimension()
        );
    }
    if options.momentum_points < 8 || options.radial_points < 8 {
        bail!("RI-LVL transform grids need at least eight points");
    }

    let mesh = MomentumMesh::new(1.0e-6, options.momentum_max, options.momentum_points)?;
    let transform_started = Instant::now();
    // Shared species radials have identical transforms on the shared mesh.
    // Transform each once, not once for every atom carrying that species.
    let mut species_transforms = HashMap::<usize, TransformedChannel>::new();
    let mut orbital_transforms = Vec::with_capacity(basis.shells().len());
    for shell in basis.shells() {
        let identity = Arc::as_ptr(&shell.shell.radial) as usize;
        if !species_transforms.contains_key(&identity) {
            let transformed = transform_channel(
                shell.angular_momentum(),
                shell.r_cut(),
                options.radial_points,
                &mesh,
                |r| shell.shell.radial.eval_u(r).0 / r,
            )?;
            species_transforms.insert(identity, transformed);
        }
        orbital_transforms.push(species_transforms[&identity].clone());
    }
    let orbital_transform_time = transform_started.elapsed().as_secs_f64();

    let atom_count = basis
        .atom_of_orbital()
        .iter()
        .copied()
        .max()
        .map_or(0, |last| last + 1);
    if atom_count == 0 {
        bail!("RI-LVL received an empty AO basis");
    }
    let mut shells_by_atom = vec![Vec::<usize>::new(); atom_count];
    for (index, shell) in basis.shells().iter().enumerate() {
        shells_by_atom[shell.atom_index].push(index);
    }
    let mut auxiliary_by_atom = vec![Vec::<usize>::new(); atom_count];
    for (index, placed) in auxiliary.placed().iter().enumerate() {
        if placed.atom_index >= atom_count {
            bail!("auxiliary atom index is outside the AO molecule");
        }
        auxiliary_by_atom[placed.atom_index].push(index);
    }

    let mut auxiliary_owner = vec![(usize::MAX, usize::MAX); auxiliary_count];
    for (placed_index, placed) in auxiliary.placed().iter().enumerate() {
        for component in 0..placed.component_count() {
            auxiliary_owner[placed.first_function + component] = (placed_index, component);
        }
    }

    let linalg = LinAlg::new(Backend::Auto).context("initializing RI-LVL linear algebra")?;
    // A plan contains only quadrature weights and j_L(k*r). Its identity is
    // (cutoff,L), not the orbital radial it will subsequently transform.
    let mut transform_plans = HashMap::<(u64, usize), RadialTransformPlan>::new();
    let mut product_transforms = HashMap::<(usize, usize, usize), TransformedChannel>::new();
    let mut translated_radials = HashMap::<(usize, usize, usize, usize), TranslatedRadial>::new();
    let mut coefficients = Array2::<f64>::zeros((pair_count, auxiliary_count));
    let mut fitted_pairs = 0usize;
    let mut atom_pairs = 0usize;
    let block_started = Instant::now();
    let mut on_site = std::env::var_os("BEHEMOTH_NAO_LVL_RADIAL_ONSITE")
        .map(|_| on_site::OnSiteIntegrals::new(options.radial_points));

    for atom_a in 0..atom_count {
        for atom_b in atom_a..atom_count {
            let shell_pairs = overlapping_shell_pairs(
                basis,
                &shells_by_atom[atom_a],
                &shells_by_atom[atom_b],
                atom_a == atom_b,
            );
            if shell_pairs.is_empty() {
                continue;
            }
            atom_pairs += 1;

            let mut local_auxiliary = auxiliary_functions(auxiliary, &auxiliary_by_atom[atom_a]);
            if atom_b != atom_a {
                local_auxiliary.extend(auxiliary_functions(auxiliary, &auxiliary_by_atom[atom_b]));
            }
            if local_auxiliary.is_empty() {
                bail!("AO atom pair ({atom_a},{atom_b}) has no local auxiliary functions");
            }

            let mut rows = Vec::<usize>::new();
            let mut raw_rows = Vec::<f64>::new();
            for &(shell_a_index, shell_b_index) in &shell_pairs {
                let shell_a = &basis.shells()[shell_a_index];
                let shell_b = &basis.shells()[shell_b_index];
                for component_a in 0..shell_a.component_count() {
                    let component_b_end = if shell_a_index == shell_b_index {
                        component_a + 1
                    } else {
                        shell_b.component_count()
                    };
                    for component_b in 0..component_b_end {
                        let mu = shell_a.first_orbital + component_a;
                        let nu = shell_b.first_orbital + component_b;
                        rows.push(symmetric_pair_index(mu, nu));
                        for &global_auxiliary in &local_auxiliary {
                            let (placed_index, auxiliary_component) =
                                auxiliary_owner[global_auxiliary];
                            let placed = &auxiliary.placed()[placed_index];
                            let value = if atom_a == atom_b && on_site.is_some() {
                                on_site.as_mut().unwrap().triple(shell_a, component_a,
                                    shell_b, component_b, placed, auxiliary_component)
                            } else if placed.atom_index == atom_a {
                                local_three_center(
                                    shell_a_index,
                                    component_a,
                                    shell_b_index,
                                    component_b,
                                    placed_index,
                                    auxiliary_component,
                                    basis,
                                    auxiliary,
                                    &mut transform_plans,
                                    &orbital_transforms,
                                    &mut product_transforms,
                                    &mut translated_radials,
                                    &mesh,
                                    options.radial_points,
                                )?
                            } else {
                                local_three_center(
                                    shell_b_index,
                                    component_b,
                                    shell_a_index,
                                    component_a,
                                    placed_index,
                                    auxiliary_component,
                                    basis,
                                    auxiliary,
                                    &mut transform_plans,
                                    &orbital_transforms,
                                    &mut product_transforms,
                                    &mut translated_radials,
                                    &mesh,
                                    options.radial_points,
                                )?
                            };
                            raw_rows.push(value);
                        }
                    }
                }
            }

            let raw = Array2::from_shape_vec((rows.len(), local_auxiliary.len()), raw_rows)
                .context("forming an RI-LVL atom-pair block")?;
            let local_metric = metric_block(metric, &local_auxiliary);
            let inverse = local_metric_pseudoinverse(&local_metric, options, &linalg)?;
            let local_coefficients = raw.dot(&inverse);
            for (local_row, &global_pair) in rows.iter().enumerate() {
                for (local_column, &global_auxiliary) in local_auxiliary.iter().enumerate() {
                    coefficients[(global_pair, global_auxiliary)] =
                        local_coefficients[(local_row, local_column)];
                }
            }
            fitted_pairs += rows.len();
        }
    }
    let block_time = block_started.elapsed().as_secs_f64();

    // V X = U sqrt(lambda) is a square root of the retained global metric.
    // If C contains the sparse local fits, Z = C V X obeys
    // Z Z^T = C V C^T, exactly the RI-LVL four-centre approximation.
    let factor_started = Instant::now();
    let metric_sqrt = metric.values().dot(metric.whitening());
    let factorized = coefficients.dot(&metric_sqrt);
    let factor_time = factor_started.elapsed().as_secs_f64();

    if std::env::var_os("BEHEMOTH_NAO_PROFILE").is_some() {
        eprintln!(
            "NAO RI-LVL profile: orbital SBT {:.3}s, local blocks {:.3}s, metric factor {:.3}s, total {:.3}s",
            orbital_transform_time,
            block_time,
            factor_time,
            started.elapsed().as_secs_f64()
        );
        eprintln!(
            "NAO RI-LVL work: {atom_pairs} atom pairs, {fitted_pairs} AO-pair rows, {} transform plans, {} radial products, {} radial translations",
            transform_plans.len(),
            product_transforms.len(),
            translated_radials.len()
        );
    }

    let gradient_cache = Arc::new(LocalRiGradientCache {
        mesh,
        triple_translations: translated_radials,
        radial_onsite_energy_only: on_site.is_some(),
    });
    ThreeCenterTensor::from_local_factorized(
        orbital_count,
        factorized,
        coefficients,
        gradient_cache,
    )
}

fn local_three_center(
    product_shell_index: usize,
    product_component: usize,
    other_shell_index: usize,
    other_component: usize,
    auxiliary_index: usize,
    auxiliary_component: usize,
    basis: &NaoBasis,
    auxiliary: &MolecularAuxiliary,
    transform_plans: &mut HashMap<(u64, usize), RadialTransformPlan>,
    orbital_transforms: &[TransformedChannel],
    product_transforms: &mut HashMap<(usize, usize, usize), TransformedChannel>,
    translated_radials: &mut HashMap<(usize, usize, usize, usize), TranslatedRadial>,
    mesh: &MomentumMesh,
    radial_points: usize,
) -> Result<f64> {
    let product_shell = &basis.shells()[product_shell_index];
    let other_shell = &basis.shells()[other_shell_index];
    let placed_auxiliary = &auxiliary.placed()[auxiliary_index];
    debug_assert_eq!(product_shell.atom_index, placed_auxiliary.atom_index);
    let displacement = subtract(other_shell.center, product_shell.center);
    let shell_identity = Arc::as_ptr(&product_shell.shell.radial) as usize;
    let auxiliary_identity = Arc::as_ptr(&placed_auxiliary.channel) as usize;
    let mut value = 0.0;

    for channel in product_expansion(
        product_shell.angular_momentum(),
        product_component,
        placed_auxiliary.angular_momentum(),
        auxiliary_component,
    ) {
        let key = (shell_identity, auxiliary_identity, channel.angular_momentum);
        let plan_key = (product_shell.r_cut().to_bits(), channel.angular_momentum);
        if !transform_plans.contains_key(&plan_key) {
            transform_plans.insert(
                plan_key,
                RadialTransformPlan::new(
                    channel.angular_momentum,
                    product_shell.r_cut(),
                    radial_points,
                    mesh,
                )?,
            );
        }
        if !product_transforms.contains_key(&key) {
            let transformed = product_transform(
                product_shell,
                placed_auxiliary,
                transform_plans
                    .get(&plan_key)
                    .expect("RI-LVL transform plan was just inserted"),
            )?;
            product_transforms.insert(key, transformed);
        }
        let transformed = &product_transforms[&key];
        let translation_key = (
            product_shell_index,
            auxiliary_index,
            channel.angular_momentum,
            other_shell_index,
        );
        if !translated_radials.contains_key(&translation_key) {
            let translated = prepare_translated_overlap(
                transformed,
                &orbital_transforms[other_shell_index],
                displacement,
                mesh,
            )?;
            translated_radials.insert(translation_key, translated);
        }
        value += channel.coefficient
            * translated_radials[&translation_key].contract(channel.component, other_component)?;
    }
    Ok(value)
}

fn product_transform(
    shell: &PlacedShell,
    auxiliary: &PlacedAuxiliary,
    plan: &RadialTransformPlan,
) -> Result<TransformedChannel> {
    let radial_values: Vec<f64> = plan
        .radial_nodes()
        .iter()
        .map(|&r| {
            let orbital_radial = shell.shell.radial.eval_u(r).0 / r;
            orbital_radial * auxiliary.channel.radial_potential(r)
        })
        .collect();
    Ok(TransformedChannel {
        angular_momentum: plan.angular_momentum(),
        transformed: plan.apply(&radial_values)?,
    })
}

fn overlapping_shell_pairs(
    basis: &NaoBasis,
    left: &[usize],
    right: &[usize],
    onsite: bool,
) -> Vec<(usize, usize)> {
    let mut result = Vec::new();
    for (left_position, &left_index) in left.iter().enumerate() {
        let right_limit = if onsite {
            left_position + 1
        } else {
            right.len()
        };
        for &right_index in &right[..right_limit] {
            let left_shell = &basis.shells()[left_index];
            let right_shell = &basis.shells()[right_index];
            let separation = norm(subtract(right_shell.center, left_shell.center));
            if separation < left_shell.r_cut() + right_shell.r_cut() {
                result.push((left_index, right_index));
            }
        }
    }
    result
}

fn auxiliary_functions(auxiliary: &MolecularAuxiliary, placed_indices: &[usize]) -> Vec<usize> {
    let mut functions = Vec::new();
    for &placed_index in placed_indices {
        let placed = &auxiliary.placed()[placed_index];
        functions.extend(placed.first_function..placed.first_function + placed.component_count());
    }
    functions
}

fn metric_block(metric: &CoulombMetric, indices: &[usize]) -> Array2<f64> {
    let mut block = Array2::<f64>::zeros((indices.len(), indices.len()));
    for (row, &global_row) in indices.iter().enumerate() {
        for (column, &global_column) in indices.iter().enumerate() {
            block[(row, column)] = metric.values()[(global_row, global_column)];
        }
    }
    block
}

fn local_metric_pseudoinverse(
    metric: &Array2<f64>,
    options: &LocalRiOptions,
    linalg: &LinAlg,
) -> Result<Array2<f64>> {
    let (eigenvalues, eigenvectors) = linalg
        .eigh(metric)
        .context("diagonalizing an RI-LVL local Coulomb block")?;
    let largest = eigenvalues.iter().copied().fold(0.0_f64, f64::max);
    if largest <= 0.0 {
        bail!("RI-LVL local Coulomb block has no positive eigenvalue");
    }
    let floor = options
        .absolute_metric_cut
        .max(options.relative_metric_cut * largest);
    let dimension = metric.nrows();
    let mut inverse = Array2::<f64>::zeros((dimension, dimension));
    let mut retained = 0usize;
    for mode in 0..dimension {
        let eigenvalue = eigenvalues[mode];
        if eigenvalue <= floor {
            continue;
        }
        retained += 1;
        let scale = eigenvalue.recip();
        for row in 0..dimension {
            let left = eigenvectors[(row, mode)] * scale;
            for column in 0..dimension {
                inverse[(row, column)] += left * eigenvectors[(column, mode)];
            }
        }
    }
    if retained == 0 {
        bail!("RI-LVL local Coulomb rank cut retained no directions");
    }
    Ok(inverse)
}

#[inline]
fn subtract(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [left[0] - right[0], left[1] - right[1], left[2] - right[2]]
}

#[inline]
fn norm(vector: [f64; 3]) -> f64 {
    vector.iter().map(|value| value * value).sum::<f64>().sqrt()
}

fn environment_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn environment_f64(name: &str, default: f64) -> f64 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use super::*;
    use crate::integrals::nao_engine::auxiliary::{generate_species_auxiliary, AuxiliaryOptions};
    use crate::integrals::nao_engine::auxiliary_basis::{
        evaluate_auxiliary_grid_batch, AuxiliaryQuantity, MolecularAuxiliary,
    };
    use crate::integrals::nao_engine::eval::evaluate_batch;
    use crate::integrals::nao_engine::grid::molecular_grid::{NaoGrid, NaoGridOptions};
    use crate::integrals::nao_engine::numerical_gaussian::{
        species_from_gaussian_shells, GaussianShellSpec, TabulationOptions,
    };

    #[test]
    fn local_three_center_values_match_direct_grid_quadrature() {
        let species = Arc::new(
            species_from_gaussian_shells(
                6,
                "test-C-sp",
                &[
                    GaussianShellSpec {
                        angular_momentum: 0,
                        exponents: vec![6.0, 1.2, 0.30],
                        coefficients: vec![0.18, 0.55, 0.36],
                    },
                    GaussianShellSpec {
                        angular_momentum: 1,
                        exponents: vec![1.5, 0.35],
                        coefficients: vec![0.62, 0.47],
                    },
                ],
                &TabulationOptions::default(),
            )
            .unwrap(),
        );
        let auxiliary_species = Arc::new(
            generate_species_auxiliary(
                &species,
                &AuxiliaryOptions {
                    max_angular_momentum: Some(2),
                    local_relative_cut: 1.0e-8,
                    ..AuxiliaryOptions::default()
                },
            )
            .unwrap(),
        );
        let centers = [[0.0, 0.0, 0.0], [0.37, -0.51, 1.43]];
        let basis = NaoBasis::new(&centers, &[Arc::clone(&species), Arc::clone(&species)]).unwrap();
        let auxiliary = MolecularAuxiliary::new(
            &centers,
            &[
                Arc::clone(&auxiliary_species),
                Arc::clone(&auxiliary_species),
            ],
        )
        .unwrap();
        let cutoffs: Vec<f64> = basis
            .shells()
            .iter()
            .map(|shell| shell.r_cut())
            .chain(
                auxiliary
                    .placed()
                    .iter()
                    .map(|placed| placed.channel.r_cut()),
            )
            .collect();
        let grid = NaoGrid::build(
            &centers,
            &[6, 6],
            &NaoGridOptions {
                radial_shells: 180,
                angular_exactness: 47,
                batch_size: 128,
                ..NaoGridOptions::default()
            }
            .covering(cutoffs),
        )
        .unwrap();

        let orbital_count = basis.orbital_count();
        let auxiliary_count = auxiliary.function_count();
        let mut reference = vec![0.0; orbital_count * orbital_count * auxiliary_count];
        for batch in grid.batches() {
            let points = &grid.points()[batch.start..batch.end];
            let weights = &grid.weights()[batch.start..batch.end];
            let orbitals = evaluate_batch(&basis, points, batch, 0.0, false);
            let potentials = evaluate_auxiliary_grid_batch(
                &auxiliary,
                points,
                batch,
                AuxiliaryQuantity::Potential,
                0.0,
            );
            for (left_column, &left) in orbitals.active_orbitals.iter().enumerate() {
                let left_values = orbitals.column(left_column);
                for (right_column, &right) in orbitals.active_orbitals.iter().enumerate() {
                    let right_values = orbitals.column(right_column);
                    for (auxiliary_column, &function) in
                        potentials.active_functions.iter().enumerate()
                    {
                        let potential_values = potentials.column(auxiliary_column);
                        let slot = (left * orbital_count + right) * auxiliary_count + function;
                        for point in 0..points.len() {
                            reference[slot] += weights[point]
                                * left_values[point]
                                * right_values[point]
                                * potential_values[point];
                        }
                    }
                }
            }
        }

        let radial_points = 600;
        let mesh = MomentumMesh::new(1.0e-6, 80.0, 500).unwrap();
        let orbital_transforms: Vec<TransformedChannel> = basis
            .shells()
            .iter()
            .map(|shell| {
                transform_channel(
                    shell.angular_momentum(),
                    shell.r_cut(),
                    radial_points,
                    &mesh,
                    |r| shell.shell.radial.eval_u(r).0 / r,
                )
            })
            .collect::<Result<_>>()
            .unwrap();
        let mut transform_plans = HashMap::new();
        let mut product_transforms = HashMap::new();
        let mut translated_radials = HashMap::new();
        let mut reference_norm_squared = 0.0;
        let mut error_norm_squared = 0.0;
        let mut worst_absolute: f64 = 0.0;
        let mut largest_reference: f64 = 0.0;
        let mut compared = 0usize;

        for (left_shell_index, left_shell) in basis
            .shells()
            .iter()
            .enumerate()
            .filter(|(_, shell)| shell.atom_index == 0)
        {
            for (right_shell_index, right_shell) in basis
                .shells()
                .iter()
                .enumerate()
                .filter(|(_, shell)| shell.atom_index == 1)
            {
                for left_component in 0..left_shell.component_count() {
                    let left = left_shell.first_orbital + left_component;
                    for right_component in 0..right_shell.component_count() {
                        let right = right_shell.first_orbital + right_component;
                        for (placed_index, placed) in auxiliary.placed().iter().enumerate() {
                            for auxiliary_component in 0..placed.component_count() {
                                let function = placed.first_function + auxiliary_component;
                                let actual = if placed.atom_index == left_shell.atom_index {
                                    local_three_center(
                                        left_shell_index,
                                        left_component,
                                        right_shell_index,
                                        right_component,
                                        placed_index,
                                        auxiliary_component,
                                        &basis,
                                        &auxiliary,
                                        &mut transform_plans,
                                        &orbital_transforms,
                                        &mut product_transforms,
                                        &mut translated_radials,
                                        &mesh,
                                        radial_points,
                                    )
                                    .unwrap()
                                } else {
                                    local_three_center(
                                        right_shell_index,
                                        right_component,
                                        left_shell_index,
                                        left_component,
                                        placed_index,
                                        auxiliary_component,
                                        &basis,
                                        &auxiliary,
                                        &mut transform_plans,
                                        &orbital_transforms,
                                        &mut product_transforms,
                                        &mut translated_radials,
                                        &mesh,
                                        radial_points,
                                    )
                                    .unwrap()
                                };
                                let expected = reference
                                    [(left * orbital_count + right) * auxiliary_count + function];
                                let error = actual - expected;
                                reference_norm_squared += expected * expected;
                                error_norm_squared += error * error;
                                largest_reference = largest_reference.max(expected.abs());
                                worst_absolute = worst_absolute.max(error.abs());
                                compared += 1;
                            }
                        }
                    }
                }
            }
        }
        let relative_frobenius = (error_norm_squared / reference_norm_squared).sqrt();
        let worst_scaled = worst_absolute / largest_reference;
        println!(
            "compared {compared} local triples: relative Frobenius {relative_frobenius:.3e}, worst scaled {worst_scaled:.3e}"
        );
        assert!(
            relative_frobenius < 5.0e-3 && worst_scaled < 5.0e-3,
            "local RI-LVL triples disagree with direct grid quadrature: relative Frobenius {relative_frobenius:.3e}, worst scaled {worst_scaled:.3e}"
        );
    }
}
