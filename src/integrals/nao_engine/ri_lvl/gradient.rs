//! Analytic RI-LVL Coulomb and exact-exchange derivatives.
//!
//! The energy path fits every overlapping AO pair in the auxiliary functions
//! on its two atoms.  Its derivative therefore has the same locality: build
//! `dB` and `dV_local` for one atom pair, differentiate the small fit, contract
//! it immediately, and discard it.  No molecular-grid derivative tensor is
//! built.  This is the force analogue of the pair-table organization used by
//! fast NAO programs, implemented independently for Behemoth's conventions.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use ndarray::{Array1, Array2, ArrayView2};

use super::{
    auxiliary_functions, local_metric_pseudoinverse, metric_block, overlapping_shell_pairs,
    product_transform, subtract, LocalRiOptions,
};
use crate::integrals::nao_engine::auxiliary_basis::{MolecularAuxiliary, PlacedAuxiliary};
use crate::integrals::nao_engine::basis::NaoBasis;
use crate::integrals::nao_engine::conventions::{symmetric_pair_count, symmetric_pair_index};
use crate::integrals::nao_engine::gaunt::product_expansion;
use crate::integrals::nao_engine::ri_v::metric::CoulombMetric;
use crate::integrals::nao_engine::ri_v::three_center::ThreeCenterTensor;
use crate::integrals::nao_engine::sbt::{MomentumMesh, RadialTransformPlan};
use crate::integrals::nao_engine::two_center::{
    prepare_translated_coulomb, prepare_translated_overlap, transform_channel, TransformedChannel,
    TranslatedRadial,
};
use crate::numeric::linalg::{Backend, LinAlg};

/// Contracts the geometry derivative of the RI-LVL Coulomb energy and the
/// closed-shell exact-exchange energy directly into nuclear coordinates.
///
/// `density` is spin summed. `occupied` contains the occupation-one spatial
/// orbitals of either spin, so its exchange derivative is multiplied by
/// `2 * exchange_fraction` internally.
pub fn local_ri_gradient_contracted(
    basis: &NaoBasis,
    auxiliary: &MolecularAuxiliary,
    metric: &CoulombMetric,
    tensor: &ThreeCenterTensor,
    centers: &[[f64; 3]],
    density: ArrayView2<'_, f64>,
    occupied: &Array2<f64>,
    exchange_fraction: f64,
    options: &LocalRiOptions,
) -> Result<Array2<f64>> {
    let started = Instant::now();
    let atom_count = centers.len();
    let orbital_count = basis.orbital_count();
    let auxiliary_count = auxiliary.function_count();
    if density.dim() != (orbital_count, orbital_count) {
        bail!(
            "density is {:?} but the RI-LVL basis has {orbital_count} orbitals",
            density.dim()
        );
    }
    if occupied.nrows() != orbital_count {
        bail!(
            "occupied coefficients have {} rows but the RI-LVL basis has {orbital_count} orbitals",
            occupied.nrows()
        );
    }
    if metric.dimension() != auxiliary_count {
        bail!(
            "metric dimension {} does not match {auxiliary_count} auxiliary functions",
            metric.dimension()
        );
    }
    let coefficients = tensor
        .local_coefficients()
        .context("RI-LVL analytic derivatives need retained pair-local coefficients")?;
    let pair_count = symmetric_pair_count(orbital_count);
    if coefficients.dim() != (pair_count, auxiliary_count) {
        bail!(
            "local coefficient shape {:?} does not match ({pair_count}, {auxiliary_count})",
            coefficients.dim()
        );
    }
    if atom_count == 0
        || basis
            .atom_of_orbital()
            .iter()
            .any(|&atom| atom >= atom_count)
        || auxiliary
            .placed()
            .iter()
            .any(|placed| placed.atom_index >= atom_count)
    {
        bail!("RI-LVL basis, auxiliaries, and nuclear centres disagree on atom count");
    }

    let sensitivity_started = Instant::now();
    let (coefficient_sensitivity, metric_sensitivity) =
        energy_sensitivities(coefficients, metric, density, occupied, exchange_fraction)?;
    let sensitivity_time = sensitivity_started.elapsed().as_secs_f64();

    let local_cache = tensor
        .local_gradient_cache()
        .context("RI-LVL analytic derivatives need the retained energy pair tables")?;
    if local_cache.radial_onsite_energy_only {
        bail!("the experimental radial on-site RI-LVL correction supports energies only");
    }
    let mesh = &local_cache.mesh;
    let transform_started = Instant::now();
    let auxiliary_transforms = build_auxiliary_transforms(auxiliary, options, mesh)?;
    let transform_time = transform_started.elapsed().as_secs_f64();

    let mut shells_by_atom = vec![Vec::<usize>::new(); atom_count];
    for (index, shell) in basis.shells().iter().enumerate() {
        shells_by_atom[shell.atom_index].push(index);
    }
    let mut auxiliary_by_atom = vec![Vec::<usize>::new(); atom_count];
    for (index, placed) in auxiliary.placed().iter().enumerate() {
        auxiliary_by_atom[placed.atom_index].push(index);
    }
    let mut auxiliary_owner = vec![(usize::MAX, usize::MAX); auxiliary_count];
    for (placed_index, placed) in auxiliary.placed().iter().enumerate() {
        for component in 0..placed.component_count() {
            auxiliary_owner[placed.first_function + component] = (placed_index, component);
        }
    }

    let linalg = LinAlg::new(Backend::Auto).context("initializing RI-LVL gradient algebra")?;
    let mut gradient = Array2::<f64>::zeros((atom_count, 3));
    let mut metric_translations = HashMap::<(usize, usize), TranslatedRadial>::new();
    let local_started = Instant::now();
    let mut differentiated_pairs = 0usize;
    let mut rank_deficient_blocks = 0usize;
    let mut triple_contraction_time = 0.0;
    let mut inverse_time = 0.0;
    let mut local_metric_derivative_time = 0.0;
    let mut solve_time = 0.0;

    // On-site blocks are invariant when their atom and all attached functions
    // move together. Only distinct overlapping atoms contribute to dC.
    for atom_a in 0..atom_count {
        for atom_b in atom_a + 1..atom_count {
            let shell_pairs = overlapping_shell_pairs(
                basis,
                &shells_by_atom[atom_a],
                &shells_by_atom[atom_b],
                false,
            );
            if shell_pairs.is_empty() {
                continue;
            }
            differentiated_pairs += 1;

            let functions_a = auxiliary_functions(auxiliary, &auxiliary_by_atom[atom_a]);
            let functions_b = auxiliary_functions(auxiliary, &auxiliary_by_atom[atom_b]);
            let mut local_auxiliary = functions_a.clone();
            local_auxiliary.extend_from_slice(&functions_b);
            if local_auxiliary.is_empty() {
                bail!("AO atom pair ({atom_a},{atom_b}) has no local auxiliaries");
            }

            let pair_stage = Instant::now();
            let mut rows = Vec::<usize>::new();
            let mut raw_rows = Vec::<f64>::new();
            let mut derivative_rows: [Vec<f64>; 3] = std::array::from_fn(|_| Vec::new());
            for &(shell_a_index, shell_b_index) in &shell_pairs {
                let shell_a = &basis.shells()[shell_a_index];
                let shell_b = &basis.shells()[shell_b_index];
                for component_a in 0..shell_a.component_count() {
                    for component_b in 0..shell_b.component_count() {
                        let mu = shell_a.first_orbital + component_a;
                        let nu = shell_b.first_orbital + component_b;
                        rows.push(symmetric_pair_index(mu, nu));
                        for &global_auxiliary in &local_auxiliary {
                            let (placed_index, auxiliary_component) =
                                auxiliary_owner[global_auxiliary];
                            let placed = &auxiliary.placed()[placed_index];
                            let (value, derivative) = if placed.atom_index == atom_a {
                                local_three_center_with_gradient(
                                    shell_a_index,
                                    component_a,
                                    shell_b_index,
                                    component_b,
                                    placed_index,
                                    auxiliary_component,
                                    basis,
                                    auxiliary,
                                    local_cache,
                                )?
                            } else {
                                let (value, derivative) = local_three_center_with_gradient(
                                    shell_b_index,
                                    component_b,
                                    shell_a_index,
                                    component_a,
                                    placed_index,
                                    auxiliary_component,
                                    basis,
                                    auxiliary,
                                    local_cache,
                                )?;
                                (value, derivative.map(|component| -component))
                            };
                            raw_rows.push(value);
                            for axis in 0..3 {
                                derivative_rows[axis].push(derivative[axis]);
                            }
                        }
                    }
                }
            }

            let shape = (rows.len(), local_auxiliary.len());
            let raw = Array2::from_shape_vec(shape, raw_rows)
                .context("forming an RI-LVL derivative raw block")?;
            let d_raw: [Array2<f64>; 3] = derivative_rows
                .map(|values| Array2::from_shape_vec(shape, values))
                .into_iter()
                .collect::<Result<Vec<_>, _>>()
                .context("forming RI-LVL three-centre derivative blocks")?
                .try_into()
                .expect("three Cartesian derivative blocks");

            triple_contraction_time += pair_stage.elapsed().as_secs_f64();
            let pair_stage = Instant::now();
            let local_metric = metric_block(metric, &local_auxiliary);
            let inverse = local_metric_pseudoinverse(&local_metric, options, &linalg)?;
            let full_rank = inverse_is_full_rank(&local_metric, &inverse);
            if !full_rank {
                rank_deficient_blocks += 1;
            }
            inverse_time += pair_stage.elapsed().as_secs_f64();
            let pair_stage = Instant::now();
            let d_metric = local_metric_derivatives(
                auxiliary,
                &functions_a,
                &functions_b,
                &auxiliary_owner,
                &auxiliary_transforms,
                &mut metric_translations,
                mesh,
            )?;
            local_metric_derivative_time += pair_stage.elapsed().as_secs_f64();
            let pair_stage = Instant::now();
            let coefficient_block = gather_block(coefficients, &rows, &local_auxiliary);

            for axis in 0..3 {
                let derivative = if full_rank {
                    // C = B V^-1, hence dC = dB V^-1 - C dV V^-1.
                    d_raw[axis].dot(&inverse) - coefficient_block.dot(&d_metric[axis]).dot(&inverse)
                } else {
                    // Constant-rank Moore-Penrose derivative. This preserves
                    // finite-difference correctness if a local cut removes a
                    // genuine near-null direction.
                    let d_inverse =
                        pseudoinverse_derivative(&local_metric, &inverse, &d_metric[axis]);
                    d_raw[axis].dot(&inverse) + raw.dot(&d_inverse)
                };
                let contracted = contract_local_sensitivity(
                    &coefficient_sensitivity,
                    &derivative,
                    &rows,
                    &local_auxiliary,
                );
                gradient[(atom_a, axis)] -= contracted;
                gradient[(atom_b, axis)] += contracted;
            }
            solve_time += pair_stage.elapsed().as_secs_f64();
        }
    }
    let local_time = local_started.elapsed().as_secs_f64();

    let metric_started = Instant::now();
    contract_global_metric_derivative(
        auxiliary,
        &auxiliary_by_atom,
        &auxiliary_owner,
        &auxiliary_transforms,
        &metric_sensitivity,
        &mut metric_translations,
        mesh,
        &mut gradient,
    )?;
    let metric_time = metric_started.elapsed().as_secs_f64();

    if std::env::var_os("BEHEMOTH_NAO_PROFILE").is_some() {
        eprintln!(
            "NAO RI-LVL gradient: sensitivity {:.3}s transforms {:.3}s local dC {:.3}s global dV {:.3}s total {:.3}s",
            sensitivity_time,
            transform_time,
            local_time,
            metric_time,
            started.elapsed().as_secs_f64(),
        );
        eprintln!(
            "NAO RI-LVL gradient work: {differentiated_pairs} atom pairs, {rank_deficient_blocks} rank-deficient local blocks, {} retained triple translations, {} metric translations",
            local_cache.triple_translations.len(),
            metric_translations.len(),
        );
        eprintln!(
            "NAO RI-LVL local dC detail: triples {:.3}s inverses {:.3}s local dV {:.3}s solves {:.3}s",
            triple_contraction_time,
            inverse_time,
            local_metric_derivative_time,
            solve_time,
        );
    }
    Ok(gradient)
}

fn energy_sensitivities(
    coefficients: &Array2<f64>,
    metric: &CoulombMetric,
    density: ArrayView2<'_, f64>,
    occupied: &Array2<f64>,
    exchange_fraction: f64,
) -> Result<(Array2<f64>, Array2<f64>)> {
    let orbital_count = density.nrows();
    let pair_count = symmetric_pair_count(orbital_count);
    let auxiliary_count = metric.dimension();
    let mut packed_density = Array1::<f64>::zeros(pair_count);
    for mu in 0..orbital_count {
        for nu in 0..=mu {
            let weight = if mu == nu { 1.0 } else { 2.0 };
            packed_density[symmetric_pair_index(mu, nu)] = weight * density[(mu, nu)];
        }
    }
    let fitted_density = coefficients.t().dot(&packed_density);
    let potential = metric.values().dot(&fitted_density);
    let mut coefficient_sensitivity = Array2::<f64>::zeros((pair_count, auxiliary_count));
    for pair in 0..pair_count {
        let density_value = packed_density[pair];
        for auxiliary in 0..auxiliary_count {
            coefficient_sensitivity[(pair, auxiliary)] = density_value * potential[auxiliary];
        }
    }
    let mut metric_sensitivity = Array2::<f64>::zeros((auxiliary_count, auxiliary_count));
    for left in 0..auxiliary_count {
        for right in 0..auxiliary_count {
            metric_sensitivity[(left, right)] = 0.5 * fitted_density[left] * fitted_density[right];
        }
    }

    if exchange_fraction == 0.0 || occupied.ncols() == 0 {
        return Ok((coefficient_sensitivity, metric_sensitivity));
    }

    let occupied_count = occupied.ncols();
    let occupied_pairs = occupied_count * occupied_count;
    let mut transformed = Array2::<f64>::zeros((auxiliary_count, occupied_pairs));
    let mut slice = Array2::<f64>::zeros((orbital_count, orbital_count));
    for auxiliary in 0..auxiliary_count {
        for mu in 0..orbital_count {
            for nu in 0..=mu {
                let value = coefficients[(symmetric_pair_index(mu, nu), auxiliary)];
                slice[(mu, nu)] = value;
                slice[(nu, mu)] = value;
            }
        }
        let block = occupied.t().dot(&slice.dot(occupied));
        for i in 0..occupied_count {
            for j in 0..occupied_count {
                transformed[(auxiliary, i * occupied_count + j)] = block[(i, j)];
            }
        }
    }
    let metric_transformed = metric.values().dot(&transformed);
    for auxiliary in 0..auxiliary_count {
        let block = Array2::from_shape_vec(
            (occupied_count, occupied_count),
            metric_transformed.row(auxiliary).to_vec(),
        )
        .expect("occupied-pair row has a rectangular shape");
        let ao_sensitivity = occupied.dot(&block).dot(&occupied.t());
        for mu in 0..orbital_count {
            for nu in 0..=mu {
                let weight = if mu == nu { 1.0 } else { 2.0 };
                coefficient_sensitivity[(symmetric_pair_index(mu, nu), auxiliary)] -=
                    2.0 * exchange_fraction * weight * ao_sensitivity[(mu, nu)];
            }
        }
    }
    metric_sensitivity -= &(exchange_fraction * transformed.dot(&transformed.t()));
    Ok((coefficient_sensitivity, metric_sensitivity))
}

fn build_auxiliary_transforms(
    auxiliary: &MolecularAuxiliary,
    options: &LocalRiOptions,
    mesh: &MomentumMesh,
) -> Result<HashMap<usize, TransformedChannel>> {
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
                    mesh,
                )?,
            );
        }
        let plan = &plans[&plan_key];
        let values = plan
            .radial_nodes()
            .iter()
            .map(|&r| placed.channel.radial_value(r))
            .collect::<Vec<_>>();
        transforms.insert(
            identity,
            TransformedChannel {
                angular_momentum: placed.angular_momentum(),
                transformed: plan.apply(&values)?,
            },
        );
    }
    Ok(transforms)
}

fn local_three_center_with_gradient(
    product_shell_index: usize,
    product_component: usize,
    other_shell_index: usize,
    other_component: usize,
    auxiliary_index: usize,
    auxiliary_component: usize,
    basis: &NaoBasis,
    auxiliary: &MolecularAuxiliary,
    cache: &super::LocalRiGradientCache,
) -> Result<(f64, [f64; 3])> {
    let product_shell = &basis.shells()[product_shell_index];
    let placed_auxiliary = &auxiliary.placed()[auxiliary_index];
    debug_assert_eq!(product_shell.atom_index, placed_auxiliary.atom_index);
    let mut value = 0.0;
    let mut gradient = [0.0; 3];

    for channel in product_expansion(
        product_shell.angular_momentum(),
        product_component,
        placed_auxiliary.angular_momentum(),
        auxiliary_component,
    ) {
        let translation_key = (
            product_shell_index,
            auxiliary_index,
            channel.angular_momentum,
            other_shell_index,
        );
        let translated = cache
            .triple_translations
            .get(&translation_key)
            .with_context(|| {
                format!("RI-LVL energy pair table is missing translation {translation_key:?}")
            })?;
        let (channel_value, channel_gradient) =
            translated.contract_with_gradient(channel.component, other_component)?;
        value += channel.coefficient * channel_value;
        for axis in 0..3 {
            gradient[axis] += channel.coefficient * channel_gradient[axis];
        }
    }
    Ok((value, gradient))
}

fn local_metric_derivatives(
    auxiliary: &MolecularAuxiliary,
    functions_a: &[usize],
    functions_b: &[usize],
    auxiliary_owner: &[(usize, usize)],
    transforms: &HashMap<usize, TransformedChannel>,
    translations: &mut HashMap<(usize, usize), TranslatedRadial>,
    mesh: &MomentumMesh,
) -> Result<[Array2<f64>; 3]> {
    let dimension = functions_a.len() + functions_b.len();
    let mut derivative: [Array2<f64>; 3] =
        std::array::from_fn(|_| Array2::zeros((dimension, dimension)));
    for (local_a, &global_a) in functions_a.iter().enumerate() {
        let (placed_a_index, component_a) = auxiliary_owner[global_a];
        let placed_a = &auxiliary.placed()[placed_a_index];
        for (offset_b, &global_b) in functions_b.iter().enumerate() {
            let local_b = functions_a.len() + offset_b;
            let (placed_b_index, component_b) = auxiliary_owner[global_b];
            let placed_b = &auxiliary.placed()[placed_b_index];
            let key = (placed_a_index, placed_b_index);
            if !translations.contains_key(&key) {
                let identity_a = Arc::as_ptr(&placed_a.channel) as usize;
                let identity_b = Arc::as_ptr(&placed_b.channel) as usize;
                translations.insert(
                    key,
                    prepare_translated_coulomb(
                        &transforms[&identity_a],
                        &transforms[&identity_b],
                        subtract(placed_b.center, placed_a.center),
                        mesh,
                    )?,
                );
            }
            let (_, pair_gradient) =
                translations[&key].contract_with_gradient(component_a, component_b)?;
            for axis in 0..3 {
                derivative[axis][(local_a, local_b)] = pair_gradient[axis];
                derivative[axis][(local_b, local_a)] = pair_gradient[axis];
            }
        }
    }
    Ok(derivative)
}

fn contract_global_metric_derivative(
    auxiliary: &MolecularAuxiliary,
    auxiliary_by_atom: &[Vec<usize>],
    auxiliary_owner: &[(usize, usize)],
    transforms: &HashMap<usize, TransformedChannel>,
    sensitivity: &Array2<f64>,
    translations: &mut HashMap<(usize, usize), TranslatedRadial>,
    mesh: &MomentumMesh,
    gradient: &mut Array2<f64>,
) -> Result<()> {
    for atom_a in 0..auxiliary_by_atom.len() {
        let functions_a = auxiliary_functions(auxiliary, &auxiliary_by_atom[atom_a]);
        for atom_b in atom_a + 1..auxiliary_by_atom.len() {
            let functions_b = auxiliary_functions(auxiliary, &auxiliary_by_atom[atom_b]);
            for &global_a in &functions_a {
                let (placed_a_index, component_a) = auxiliary_owner[global_a];
                let placed_a = &auxiliary.placed()[placed_a_index];
                for &global_b in &functions_b {
                    let (placed_b_index, component_b) = auxiliary_owner[global_b];
                    let placed_b = &auxiliary.placed()[placed_b_index];
                    let key = (placed_a_index, placed_b_index);
                    if !translations.contains_key(&key) {
                        let identity_a = Arc::as_ptr(&placed_a.channel) as usize;
                        let identity_b = Arc::as_ptr(&placed_b.channel) as usize;
                        translations.insert(
                            key,
                            prepare_translated_coulomb(
                                &transforms[&identity_a],
                                &transforms[&identity_b],
                                subtract(placed_b.center, placed_a.center),
                                mesh,
                            )?,
                        );
                    }
                    let (_, pair_gradient) =
                        translations[&key].contract_with_gradient(component_a, component_b)?;
                    let scale =
                        sensitivity[(global_a, global_b)] + sensitivity[(global_b, global_a)];
                    for axis in 0..3 {
                        let contribution = scale * pair_gradient[axis];
                        gradient[(atom_a, axis)] -= contribution;
                        gradient[(atom_b, axis)] += contribution;
                    }
                }
            }
        }
    }
    Ok(())
}

fn gather_block(global: &Array2<f64>, rows: &[usize], columns: &[usize]) -> Array2<f64> {
    let mut block = Array2::<f64>::zeros((rows.len(), columns.len()));
    for (local_row, &global_row) in rows.iter().enumerate() {
        for (local_column, &global_column) in columns.iter().enumerate() {
            block[(local_row, local_column)] = global[(global_row, global_column)];
        }
    }
    block
}

fn contract_local_sensitivity(
    global: &Array2<f64>,
    derivative: &Array2<f64>,
    rows: &[usize],
    columns: &[usize],
) -> f64 {
    let mut result = 0.0;
    for (local_row, &global_row) in rows.iter().enumerate() {
        for (local_column, &global_column) in columns.iter().enumerate() {
            result += global[(global_row, global_column)] * derivative[(local_row, local_column)];
        }
    }
    result
}

fn inverse_is_full_rank(metric: &Array2<f64>, inverse: &Array2<f64>) -> bool {
    let projector = metric.dot(inverse);
    let mut residual: f64 = 0.0;
    for row in 0..metric.nrows() {
        for column in 0..metric.ncols() {
            let identity = if row == column { 1.0 } else { 0.0 };
            residual = residual.max((projector[(row, column)] - identity).abs());
        }
    }
    residual < 1.0e-6
}

/// Constant-rank derivative of a real symmetric Moore-Penrose inverse.
fn pseudoinverse_derivative(
    metric: &Array2<f64>,
    inverse: &Array2<f64>,
    derivative: &Array2<f64>,
) -> Array2<f64> {
    let dimension = metric.nrows();
    let projector = metric.dot(inverse);
    let mut complement = Array2::<f64>::zeros((dimension, dimension));
    for row in 0..dimension {
        for column in 0..dimension {
            complement[(row, column)] =
                if row == column { 1.0 } else { 0.0 } - projector[(row, column)];
        }
    }
    let inverse_squared = inverse.dot(inverse);
    -inverse.dot(derivative).dot(inverse)
        + inverse_squared.dot(derivative).dot(&complement)
        + complement.dot(derivative).dot(&inverse_squared)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::integrals::nao_engine::auxiliary::{
        generate_species_auxiliary, AuxiliaryOptions, SpeciesAuxiliary,
    };
    use crate::integrals::nao_engine::basis::SpeciesBasis;
    use crate::integrals::nao_engine::numerical_gaussian::{
        species_from_gaussian_shells, GaussianShellSpec, TabulationOptions,
    };
    use crate::integrals::nao_engine::ri_lvl::{build_local_tensor, build_two_center_metric};
    use crate::integrals::nao_engine::ri_v::metric::MetricOptions;

    fn build_system(
        centers: &[[f64; 3]; 2],
        orbital_species: &Arc<SpeciesBasis>,
        auxiliary_species: &Arc<SpeciesAuxiliary>,
        options: &LocalRiOptions,
    ) -> (
        NaoBasis,
        MolecularAuxiliary,
        CoulombMetric,
        ThreeCenterTensor,
    ) {
        let basis = NaoBasis::new(
            centers,
            &[Arc::clone(orbital_species), Arc::clone(orbital_species)],
        )
        .unwrap();
        let auxiliary = MolecularAuxiliary::new(
            centers,
            &[Arc::clone(auxiliary_species), Arc::clone(auxiliary_species)],
        )
        .unwrap();
        let metric =
            build_two_center_metric(&auxiliary, &MetricOptions::default(), options).unwrap();
        let tensor = build_local_tensor(&basis, &auxiliary, &metric, options).unwrap();
        (basis, auxiliary, metric, tensor)
    }

    fn interaction_energy(
        tensor: &ThreeCenterTensor,
        density: &Array2<f64>,
        occupied: &Array2<f64>,
        exchange_fraction: f64,
    ) -> f64 {
        let coulomb = tensor.coulomb_matrix(density).unwrap();
        let coulomb_energy = 0.5
            * density
                .iter()
                .zip(coulomb.iter())
                .map(|(d, j)| d * j)
                .sum::<f64>();
        let exchange = tensor.exchange_matrix(occupied).unwrap();
        let spin_density = occupied.dot(&occupied.t());
        let exchange_energy = -exchange_fraction
            * spin_density
                .iter()
                .zip(exchange.iter())
                .map(|(d, k)| d * k)
                .sum::<f64>();
        coulomb_energy + exchange_energy
    }

    #[test]
    fn contracted_local_jk_gradient_matches_fixed_density_difference() {
        let orbital_species = species_from_gaussian_shells(
            1,
            "test-H",
            &[GaussianShellSpec {
                angular_momentum: 0,
                exponents: vec![1.1, 0.24],
                coefficients: vec![0.65, 0.45],
            }],
            &TabulationOptions::default(),
        )
        .unwrap();
        let auxiliary_species = Arc::new(
            generate_species_auxiliary(&orbital_species, &AuxiliaryOptions::default()).unwrap(),
        );
        let centers = [[0.0, 0.0, 0.0], [0.37, -0.29, 1.31]];
        let options = LocalRiOptions {
            momentum_points: 240,
            radial_points: 280,
            ..LocalRiOptions::default()
        };
        let (basis, auxiliary, metric, tensor) =
            build_system(&centers, &orbital_species, &auxiliary_species, &options);
        let occupied = Array2::from_shape_vec((2, 1), vec![0.81, -0.36]).unwrap();
        let density: Array2<f64> = occupied.dot(&occupied.t()) * 2.0;
        let exchange_fraction = 0.23;
        let analytic = local_ri_gradient_contracted(
            &basis,
            &auxiliary,
            &metric,
            &tensor,
            &centers,
            density.view(),
            &occupied,
            exchange_fraction,
            &options,
        )
        .unwrap();

        let step = 2.0e-4;
        for axis in 0..3 {
            let mut plus = centers;
            let mut minus = centers;
            plus[1][axis] += step;
            minus[1][axis] -= step;
            let (_, _, _, plus_tensor) =
                build_system(&plus, &orbital_species, &auxiliary_species, &options);
            let (_, _, _, minus_tensor) =
                build_system(&minus, &orbital_species, &auxiliary_species, &options);
            let numerical =
                (interaction_energy(&plus_tensor, &density, &occupied, exchange_fraction)
                    - interaction_energy(&minus_tensor, &density, &occupied, exchange_fraction))
                    / (2.0 * step);
            let error = (analytic[(1, axis)] - numerical).abs();
            assert!(
                error < 2.0e-6,
                "axis {axis}: analytic {:.10e}, numerical {:.10e}, error {error:.3e}",
                analytic[(1, axis)],
                numerical,
            );
            assert!(
                (analytic[(0, axis)] + analytic[(1, axis)]).abs() < 1.0e-10,
                "RI-LVL interaction derivative is not translationally invariant"
            );
        }
    }
}
