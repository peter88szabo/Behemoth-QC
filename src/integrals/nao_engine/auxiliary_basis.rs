//! Placement and batch evaluation of auxiliary functions on a molecule.
//!
//! [`super::auxiliary`] generates one element's radial channels. This module
//! places them on nuclei, fixes the global auxiliary ordering, and evaluates
//! both the function and its Coulomb potential on grid batches:
//!
//! ```text
//! P_P(r) = xi_P(r_A)/r_A * Y_LM(r_A_hat),
//! Q_P(r) = q_P(r_A)/r_A * Y_LM(r_A_hat).
//! ```
//!
//! # Screening asymmetry
//!
//! `P` has strictly finite support, so it screens exactly like an orbital.
//! `Q` does not: a Coulomb potential is long ranged and falls off only as
//! `r^-(L+1)`. Screening `Q` therefore uses the exact multipolar far field
//! from the radial solve rather than a support test, and the three-centre
//! tensor is correspondingly less sparse in the auxiliary index than in the
//! AO-pair index.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{bail, Result};

use super::auxiliary::{AuxiliaryChannel, SpeciesAuxiliary};
use super::solid_harmonics;

use super::grid::molecular_grid::GridBatch;
/// One auxiliary channel placed on one nucleus.
#[derive(Clone, Debug, PartialEq)]
pub struct PlacedAuxiliary {
    pub atom_index: usize,
    pub center: [f64; 3],
    pub channel: Arc<AuxiliaryChannel>,
    /// Index of this channel's first auxiliary function.
    pub first_function: usize,
}

impl PlacedAuxiliary {
    #[inline]
    pub fn angular_momentum(&self) -> usize {
        self.channel.angular_momentum
    }

    #[inline]
    pub fn component_count(&self) -> usize {
        self.channel.component_count()
    }

    #[inline]
    fn distance_to(&self, point: [f64; 3]) -> f64 {
        let dx = point[0] - self.center[0];
        let dy = point[1] - self.center[1];
        let dz = point[2] - self.center[2];
        (dx * dx + dy * dy + dz * dz).sqrt()
    }
}

/// The molecular auxiliary basis, with a fixed function ordering.
#[derive(Clone, Debug, PartialEq)]
pub struct MolecularAuxiliary {
    placed: Vec<PlacedAuxiliary>,
    function_count: usize,
}

impl MolecularAuxiliary {
    /// Places one species auxiliary set per atom.
    pub fn new(centers: &[[f64; 3]], species: &[Arc<SpeciesAuxiliary>]) -> Result<Self> {
        if centers.len() != species.len() {
            bail!(
                "{} centers but {} auxiliary species",
                centers.len(),
                species.len()
            );
        }
        if centers.is_empty() {
            bail!("a molecular auxiliary basis needs at least one atom");
        }

        let mut placed = Vec::new();
        let mut shared_channels = HashMap::<(usize, usize), Arc<AuxiliaryChannel>>::new();
        let mut function_count = 0usize;
        for (atom_index, (center, element)) in centers.iter().zip(species).enumerate() {
            let species_key = Arc::as_ptr(element) as usize;
            for (channel_index, channel) in element.channels.iter().enumerate() {
                let components = channel.component_count();
                let shared = shared_channels
                    .entry((species_key, channel_index))
                    .or_insert_with(|| Arc::new(channel.clone()))
                    .clone();
                placed.push(PlacedAuxiliary {
                    atom_index,
                    center: *center,
                    channel: shared,
                    first_function: function_count,
                });
                function_count += components;
            }
        }

        Ok(Self {
            placed,
            function_count,
        })
    }

    #[inline]
    pub fn function_count(&self) -> usize {
        self.function_count
    }

    #[inline]
    pub fn placed(&self) -> &[PlacedAuxiliary] {
        &self.placed
    }
}

/// Which of the two auxiliary quantities a batch evaluation should produce.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuxiliaryQuantity {
    /// The auxiliary function `P` itself, which has finite support.
    Function,
    /// Its Coulomb potential `Q`, which is long ranged.
    Potential,
}

/// Auxiliary values for one batch, function-major.
///
/// Entry `[column * point_count + point]` holds
/// `active_functions[column]` at the batch's `point`-th point, matching the
/// AO batch layout so both feed the same dense kernels.
#[derive(Clone, Debug, Default)]
pub struct AuxiliaryBatchValues {
    pub point_count: usize,
    pub active_functions: Vec<usize>,
    pub values: Vec<f64>,
    /// Cartesian gradients, present only when requested.
    ///
    /// These are gradients with respect to the *observation point*. A
    /// derivative with respect to the auxiliary's own center is the negative,
    /// which is what the RI-V force assembly uses.
    pub gradient: [Vec<f64>; 3],
    /// Function index in the parent auxiliary basis, per active column.
    pub active_atoms: Vec<usize>,
}

impl AuxiliaryBatchValues {
    #[inline]
    pub fn function_count(&self) -> usize {
        self.active_functions.len()
    }

    #[inline]
    pub fn column(&self, column: usize) -> &[f64] {
        let start = column * self.point_count;
        &self.values[start..start + self.point_count]
    }

    #[inline]
    pub fn gradient_column(&self, axis: usize, column: usize) -> &[f64] {
        let start = column * self.point_count;
        &self.gradient[axis][start..start + self.point_count]
    }

    #[inline]
    pub fn has_gradients(&self) -> bool {
        !self.gradient[0].is_empty()
    }
}

/// Batch-local auxiliary potential columns after exact far-field compression.
///
/// Outside a channel's support, every radial channel on the same atom with
/// the same angular momentum is the same multipolar function times its radial
/// moment. `expansion[column]` maps that one evaluated column back to the
/// molecular auxiliary functions it represents.
#[derive(Clone, Debug, Default)]
pub struct CompressedAuxiliaryPotentials {
    pub point_count: usize,
    pub values: Vec<f64>,
    pub expansion: Vec<Vec<(usize, f64)>>,
}

impl CompressedAuxiliaryPotentials {
    #[inline]
    pub fn function_count(&self) -> usize {
        self.expansion.len()
    }

    fn push_column(&mut self, values: &[f64], targets: Vec<(usize, f64)>) {
        debug_assert_eq!(values.len(), self.point_count);
        self.values.extend_from_slice(values);
        self.expansion.push(targets);
    }
}

/// Collapses exactly proportional multipolar tails before a dense integral
/// kernel. Batches touching the finite support retain every original column.
pub fn compress_auxiliary_potential_far_field(
    auxiliary: &MolecularAuxiliary,
    batch: &GridBatch,
    full: &AuxiliaryBatchValues,
) -> CompressedAuxiliaryPotentials {
    let mut compressed = CompressedAuxiliaryPotentials {
        point_count: full.point_count,
        ..CompressedAuxiliaryPotentials::default()
    };
    let mut local_of_global = vec![usize::MAX; auxiliary.function_count()];
    for (local, &global) in full.active_functions.iter().enumerate() {
        local_of_global[global] = local;
    }

    let mut group_start = 0usize;
    while group_start < auxiliary.placed.len() {
        let atom = auxiliary.placed[group_start].atom_index;
        let angular_momentum = auxiliary.placed[group_start].angular_momentum();
        let mut group_end = group_start + 1;
        while group_end < auxiliary.placed.len()
            && auxiliary.placed[group_end].atom_index == atom
            && auxiliary.placed[group_end].angular_momentum() == angular_momentum
        {
            group_end += 1;
        }

        let active_channels: Vec<usize> = (group_start..group_end)
            .filter(|&channel| {
                local_of_global[auxiliary.placed[channel].first_function] != usize::MAX
            })
            .collect();
        if active_channels.is_empty() {
            group_start = group_end;
            continue;
        }

        let placed = &auxiliary.placed[group_start];
        let nearest = (placed.distance_to(batch.center) - batch.radius).max(0.0);
        let entirely_far = active_channels
            .iter()
            .all(|&channel| nearest >= auxiliary.placed[channel].channel.r_cut());

        if entirely_far && active_channels.len() > 1 {
            let reference = *active_channels
                .iter()
                .max_by(|&&left, &&right| {
                    auxiliary.placed[left]
                        .channel
                        .coulomb
                        .multipole_moment()
                        .abs()
                        .total_cmp(
                            &auxiliary.placed[right]
                                .channel
                                .coulomb
                                .multipole_moment()
                                .abs(),
                        )
                })
                .expect("the active far-field group is nonempty");
            let reference_moment = auxiliary.placed[reference]
                .channel
                .coulomb
                .multipole_moment();
            debug_assert!(reference_moment != 0.0);
            for component in 0..placed.component_count() {
                let reference_global = auxiliary.placed[reference].first_function + component;
                let source = local_of_global[reference_global];
                let targets = active_channels
                    .iter()
                    .map(|&channel| {
                        let target = auxiliary.placed[channel].first_function + component;
                        let scale = auxiliary.placed[channel].channel.coulomb.multipole_moment()
                            / reference_moment;
                        (target, scale)
                    })
                    .collect();
                compressed.push_column(full.column(source), targets);
            }
        } else {
            for &channel in &active_channels {
                let placed = &auxiliary.placed[channel];
                for component in 0..placed.component_count() {
                    let global = placed.first_function + component;
                    compressed
                        .push_column(full.column(local_of_global[global]), vec![(global, 1.0)]);
                }
            }
        }
        group_start = group_end;
    }

    compressed
}
/// Evaluates auxiliary functions or their potentials over a batch of points.
///
/// `tolerance` screens on a certified bound: support for [`AuxiliaryQuantity::Function`],
/// and the exact multipolar far field for [`AuxiliaryQuantity::Potential`].
pub fn evaluate_auxiliary_batch(
    auxiliary: &MolecularAuxiliary,
    points: &[[f64; 3]],
    quantity: AuxiliaryQuantity,
    tolerance: f64,
) -> AuxiliaryBatchValues {
    evaluate_auxiliary_batch_impl(auxiliary, points, None, quantity, tolerance, false)
}

/// Evaluates a spatial grid batch using its bounding sphere for screening.
pub fn evaluate_auxiliary_grid_batch(
    auxiliary: &MolecularAuxiliary,
    points: &[[f64; 3]],
    batch: &GridBatch,
    quantity: AuxiliaryQuantity,
    tolerance: f64,
) -> AuxiliaryBatchValues {
    evaluate_auxiliary_batch_impl(auxiliary, points, Some(batch), quantity, tolerance, false)
}

/// As [`evaluate_auxiliary_batch`], optionally also producing gradients.
///
/// For `F = g(r) Y_LM(Omega)` with `Y_LM = R_LM / r^L`,
///
/// ```text
/// grad_i F = r^-L [ R_LM d_i (g'/r - L g / r^2) + g d_i R_LM ].
/// ```
pub fn evaluate_auxiliary_batch_with_gradients(
    auxiliary: &MolecularAuxiliary,
    points: &[[f64; 3]],
    quantity: AuxiliaryQuantity,
    tolerance: f64,
    need_gradients: bool,
) -> AuxiliaryBatchValues {
    evaluate_auxiliary_batch_impl(auxiliary, points, None, quantity, tolerance, need_gradients)
}

fn evaluate_auxiliary_batch_impl(
    auxiliary: &MolecularAuxiliary,
    points: &[[f64; 3]],
    batch: Option<&GridBatch>,
    quantity: AuxiliaryQuantity,
    tolerance: f64,
    need_gradients: bool,
) -> AuxiliaryBatchValues {
    let point_count = points.len();
    let mut result = AuxiliaryBatchValues {
        point_count,
        ..AuxiliaryBatchValues::default()
    };
    if point_count == 0 {
        return result;
    }

    // Channels are ordered atom-major and angular-momentum-major. All radial
    // channels in one such group see the same displacements and solid
    // harmonics, so calculate that geometry once rather than once per radial
    // channel.
    let mut group_start = 0usize;
    while group_start < auxiliary.placed.len() {
        let group_atom = auxiliary.placed[group_start].atom_index;
        let angular_momentum = auxiliary.placed[group_start].angular_momentum();
        let mut group_end = group_start + 1;
        while group_end < auxiliary.placed.len()
            && auxiliary.placed[group_end].atom_index == group_atom
            && auxiliary.placed[group_end].angular_momentum() == angular_momentum
        {
            group_end += 1;
        }

        let active_channels: Vec<usize> = (group_start..group_end)
            .filter(|&index| {
                batch_can_contribute(&auxiliary.placed[index], points, batch, quantity, tolerance)
            })
            .collect();
        if active_channels.is_empty() {
            group_start = group_end;
            continue;
        }

        let center = auxiliary.placed[group_start].center;
        let harmonics = solid_harmonics::shell(angular_momentum);
        let component_count = harmonics.len();
        let mut displacement = vec![[0.0; 3]; point_count];
        let mut radius = vec![0.0; point_count];
        let mut harmonic_scale = vec![0.0; point_count];
        let mut harmonic_value = vec![0.0; component_count * point_count];
        let mut harmonic_gradient: [Vec<f64>; 3] = if need_gradients {
            std::array::from_fn(|_| vec![0.0; component_count * point_count])
        } else {
            std::array::from_fn(|_| Vec::new())
        };

        for (point_index, point) in points.iter().enumerate() {
            let delta = [
                point[0] - center[0],
                point[1] - center[1],
                point[2] - center[2],
            ];
            let r = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
            displacement[point_index] = delta;
            radius[point_index] = r;
            harmonic_scale[point_index] = if angular_momentum == 0 {
                1.0
            } else if r > 0.0 {
                r.powi(-(angular_momentum as i32))
            } else {
                0.0
            };
            for (component, harmonic) in harmonics.iter().enumerate() {
                let slot = component * point_count + point_index;
                if need_gradients {
                    let (value, gradient) = harmonic.value_and_gradient(delta);
                    harmonic_value[slot] = value;
                    for axis in 0..3 {
                        harmonic_gradient[axis][slot] = gradient[axis];
                    }
                } else {
                    harmonic_value[slot] = harmonic.value(delta);
                }
            }
        }

        for channel_index in active_channels {
            let placed = &auxiliary.placed[channel_index];
            let base = result.active_functions.len();
            for component in 0..component_count {
                result
                    .active_functions
                    .push(placed.first_function + component);
                result.active_atoms.push(placed.atom_index);
            }
            let new_len = result.active_functions.len() * point_count;
            result.values.resize(new_len, 0.0);
            if need_gradients {
                for axis in 0..3 {
                    result.gradient[axis].resize(new_len, 0.0);
                }
            }

            for point_index in 0..point_count {
                let r = radius[point_index];
                let radial = match quantity {
                    AuxiliaryQuantity::Function => placed.channel.radial_value(r),
                    AuxiliaryQuantity::Potential => placed.channel.radial_potential(r),
                };
                if radial == 0.0 {
                    continue;
                }
                let scale = harmonic_scale[point_index];
                let radial_derivative = if need_gradients {
                    match quantity {
                        AuxiliaryQuantity::Function => placed.channel.radial_value_derivative(r),
                        AuxiliaryQuantity::Potential => {
                            placed.channel.radial_potential_derivative(r)
                        }
                    }
                } else {
                    0.0
                };
                let inverse_r = if r > 0.0 { 1.0 / r } else { 0.0 };
                for component in 0..component_count {
                    let geometry_slot = component * point_count + point_index;
                    let output_slot = (base + component) * point_count + point_index;
                    let value = harmonic_value[geometry_slot];
                    result.values[output_slot] = radial * value * scale;
                    if need_gradients {
                        let angular = angular_momentum as f64;
                        let radial_part = (radial_derivative * inverse_r
                            - angular * radial * inverse_r * inverse_r)
                            * value;
                        for axis in 0..3 {
                            result.gradient[axis][output_slot] = scale
                                * (radial_part * displacement[point_index][axis]
                                    + radial * harmonic_gradient[axis][geometry_slot]);
                        }
                    }
                }
            }
        }
        group_start = group_end;
    }

    result
}

/// Certified test for whether a placed channel can matter on a batch.
fn batch_can_contribute(
    placed: &PlacedAuxiliary,
    points: &[[f64; 3]],
    batch: Option<&GridBatch>,
    quantity: AuxiliaryQuantity,
    tolerance: f64,
) -> bool {
    if tolerance <= 0.0 {
        return true;
    }
    let nearest = match batch {
        Some(spatial) => (placed.distance_to(spatial.center) - spatial.radius).max(0.0),
        None => points
            .iter()
            .map(|&point| placed.distance_to(point))
            .fold(f64::INFINITY, f64::min),
    };
    match quantity {
        // Finite support: exact.
        AuxiliaryQuantity::Function => nearest < placed.channel.r_cut(),
        // Long ranged: use the exact multipolar tail, which is only a valid
        // bound outside the support.
        AuxiliaryQuantity::Potential => {
            if nearest < placed.channel.r_cut() {
                true
            } else {
                placed.channel.coulomb.far_field_bound(nearest) > tolerance
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    use crate::integrals::nao_engine::auxiliary::{generate_species_auxiliary, AuxiliaryOptions};
    use crate::integrals::nao_engine::numerical_gaussian::{
        species_from_gaussian_shells, GaussianShellSpec, TabulationOptions,
    };

    fn hydrogen_auxiliary() -> Arc<SpeciesAuxiliary> {
        let orbital = species_from_gaussian_shells(
            1,
            "test-H",
            &[GaussianShellSpec {
                angular_momentum: 0,
                exponents: vec![3.42525091, 0.62391373, 0.16885540],
                coefficients: vec![0.15432897, 0.53532814, 0.44463454],
            }],
            &TabulationOptions::default(),
        )
        .unwrap();
        Arc::new(generate_species_auxiliary(&orbital, &AuxiliaryOptions::default()).unwrap())
    }

    #[test]
    fn placement_orders_functions_atom_major() {
        let aux = hydrogen_auxiliary();
        let molecular = MolecularAuxiliary::new(
            &[[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]],
            &[Arc::clone(&aux), Arc::clone(&aux)],
        )
        .unwrap();
        assert_eq!(molecular.function_count(), 2 * aux.function_count());
        assert_eq!(molecular.placed()[0].first_function, 0);
        assert_eq!(molecular.placed()[1].first_function, aux.function_count());
    }

    #[test]
    fn rejects_mismatched_centers() {
        let aux = hydrogen_auxiliary();
        assert!(MolecularAuxiliary::new(&[[0.0; 3], [0.0; 3]], &[aux]).is_err());
    }

    #[test]
    fn a_monopole_auxiliary_is_spherically_symmetric() {
        let aux = hydrogen_auxiliary();
        let molecular = MolecularAuxiliary::new(&[[0.0, 0.0, 0.0]], &[aux]).unwrap();
        let radius = 0.8;
        let points = [
            [radius, 0.0, 0.0],
            [0.0, radius, 0.0],
            [0.0, 0.0, radius],
            [
                -radius / 3f64.sqrt(),
                radius / 3f64.sqrt(),
                radius / 3f64.sqrt(),
            ],
        ];
        let values =
            evaluate_auxiliary_batch(&molecular, &points, AuxiliaryQuantity::Function, 0.0);
        let column = values.column(0);
        for value in column {
            assert!(
                (value - column[0]).abs() < 1.0e-10,
                "L=0 auxiliary is not spherically symmetric"
            );
        }
    }

    #[test]
    fn potential_far_field_matches_the_multipole_form() {
        let aux = hydrogen_auxiliary();
        let molecular = MolecularAuxiliary::new(&[[0.0, 0.0, 0.0]], &[Arc::clone(&aux)]).unwrap();
        let channel = &aux.channels[0];
        assert_eq!(channel.angular_momentum, 0);

        // Outside the support an L=0 auxiliary must look like charge/r.
        let far = [[0.0, 0.0, 40.0], [0.0, 0.0, 90.0]];
        let values = evaluate_auxiliary_batch(&molecular, &far, AuxiliaryQuantity::Potential, 0.0);
        let y00 = (4.0 * PI).sqrt().recip();
        for (index, point) in far.iter().enumerate() {
            let r = point[2];
            let expected = 4.0 * PI * channel.coulomb.multipole_moment() / r * y00;
            let actual = values.column(0)[index];
            assert!(
                (actual - expected).abs() < 1.0e-12 * expected.abs().max(1.0),
                "r={r}: {actual} vs {expected}"
            );
        }
    }

    #[test]
    fn function_screening_is_exact_outside_the_support() {
        let aux = hydrogen_auxiliary();
        let molecular = MolecularAuxiliary::new(&[[0.0, 0.0, 0.0]], &[Arc::clone(&aux)]).unwrap();
        let beyond = aux.channels[0].r_cut() * 2.0;
        let points = [[0.0, 0.0, beyond]];
        let values =
            evaluate_auxiliary_batch(&molecular, &points, AuxiliaryQuantity::Function, 1.0e-14);
        assert_eq!(values.function_count(), 0);
    }

    #[test]
    fn potential_is_not_screened_away_where_it_still_matters() {
        // A Coulomb tail must survive screening far outside the support,
        // unlike the function itself.
        let aux = hydrogen_auxiliary();
        let molecular = MolecularAuxiliary::new(&[[0.0, 0.0, 0.0]], &[Arc::clone(&aux)]).unwrap();
        let beyond = aux.channels[0].r_cut() * 2.0;
        let points = [[0.0, 0.0, beyond]];
        let potential =
            evaluate_auxiliary_batch(&molecular, &points, AuxiliaryQuantity::Potential, 1.0e-14);
        assert_eq!(potential.function_count(), aux.function_count());
        assert!(potential.column(0)[0].abs() > 1.0e-3);
    }

    #[test]
    fn evaluation_is_finite_at_the_nucleus() {
        let aux = hydrogen_auxiliary();
        let molecular = MolecularAuxiliary::new(&[[0.0, 0.0, 0.0]], &[aux]).unwrap();
        let origin = [[0.0, 0.0, 0.0]];
        for quantity in [AuxiliaryQuantity::Function, AuxiliaryQuantity::Potential] {
            let values = evaluate_auxiliary_batch(&molecular, &origin, quantity, 0.0);
            assert!(values.values.iter().all(|value| value.is_finite()));
        }
    }

    #[test]
    fn auxiliary_gradients_match_finite_differences() {
        // Covers both quantities: the auxiliary function itself and its
        // Coulomb potential, which use different radial factors but share the
        // angular chain rule.
        let species = hydrogen_auxiliary();
        let auxiliary = MolecularAuxiliary::new(
            &[[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]],
            &[Arc::clone(&species), Arc::clone(&species)],
        )
        .unwrap();
        let probes: Vec<[f64; 3]> =
            vec![[0.33, 0.21, 0.44], [-0.42, 0.65, 1.21], [0.9, -0.35, 0.15]];
        let step = 1.0e-6;

        for quantity in [AuxiliaryQuantity::Function, AuxiliaryQuantity::Potential] {
            let analytic =
                evaluate_auxiliary_batch_with_gradients(&auxiliary, &probes, quantity, 0.0, true);
            assert!(analytic.has_gradients());
            let mut worst: f64 = 0.0;
            for axis in 0..3 {
                let mut plus = probes.clone();
                let mut minus = probes.clone();
                for point in 0..probes.len() {
                    plus[point][axis] += step;
                    minus[point][axis] -= step;
                }
                let up = evaluate_auxiliary_batch(&auxiliary, &plus, quantity, 0.0);
                let down = evaluate_auxiliary_batch(&auxiliary, &minus, quantity, 0.0);
                for column in 0..analytic.function_count() {
                    for point in 0..probes.len() {
                        let numeric =
                            (up.column(column)[point] - down.column(column)[point]) / (2.0 * step);
                        worst = worst
                            .max((numeric - analytic.gradient_column(axis, column)[point]).abs());
                    }
                }
            }
            assert!(worst < 1.0e-4, "worst auxiliary gradient error {worst:.3e}");
        }
    }

    #[test]
    fn far_field_compression_reconstructs_every_radial_channel() {
        let orbital = species_from_gaussian_shells(
            1,
            "two-radial-s",
            &[
                GaussianShellSpec {
                    angular_momentum: 0,
                    exponents: vec![1.0],
                    coefficients: vec![1.0],
                },
                GaussianShellSpec {
                    angular_momentum: 0,
                    exponents: vec![0.2],
                    coefficients: vec![1.0],
                },
            ],
            &TabulationOptions::default(),
        )
        .unwrap();
        let species = Arc::new(
            generate_species_auxiliary(
                &orbital,
                &AuxiliaryOptions {
                    local_relative_cut: 1.0e-12,
                    ..AuxiliaryOptions::default()
                },
            )
            .unwrap(),
        );
        assert!(species.channels.len() > 1);
        let auxiliary = MolecularAuxiliary::new(&[[0.0; 3]], &[Arc::clone(&species)]).unwrap();
        let beyond = 2.0 * species.channels[0].r_cut();
        let points = [
            [beyond - 0.1, 0.0, 0.0],
            [beyond, 0.1, 0.0],
            [beyond + 0.1, 0.0, -0.1],
        ];
        let batch = GridBatch {
            start: 0,
            end: points.len(),
            center: [beyond, 0.0, 0.0],
            radius: 0.2,
        };
        let full = evaluate_auxiliary_grid_batch(
            &auxiliary,
            &points,
            &batch,
            AuxiliaryQuantity::Potential,
            0.0,
        );
        let compressed = compress_auxiliary_potential_far_field(&auxiliary, &batch, &full);
        assert!(compressed.function_count() < full.function_count());

        let mut rebuilt = vec![0.0; auxiliary.function_count() * points.len()];
        for (column, targets) in compressed.expansion.iter().enumerate() {
            for &(global, scale) in targets {
                for point in 0..points.len() {
                    rebuilt[global * points.len() + point] +=
                        scale * compressed.values[column * points.len() + point];
                }
            }
        }
        for (local, &global) in full.active_functions.iter().enumerate() {
            for point in 0..points.len() {
                let expected = full.column(local)[point];
                let actual = rebuilt[global * points.len() + point];
                assert!(
                    (actual - expected).abs() < 1.0e-12 * expected.abs().max(1.0),
                    "function {global}, point {point}: {actual} vs {expected}"
                );
            }
        }
    }
}
