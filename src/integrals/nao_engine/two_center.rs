//! Two-centre Coulomb integrals without a molecular grid.
//!
//! The Coulomb kernel is translation invariant, hence diagonal in momentum
//! space. For two atom-centered functions that each factor into a radial part
//! times a spherical harmonic, the angular part of the momentum integral is
//! analytic, and what remains is one one-dimensional integral over `k` per
//! coupling channel.
//!
//! For the monopole case -- both functions carrying `Y_00` -- there is only one
//! channel and the whole integral is
//!
//! ```text
//! (P|Q) = 8 int_0^inf dk f~_0(k) g~_0(k) j_0(k R),
//! ```
//!
//! where `f~_0` is the radial spherical-Bessel transform of the factor
//! multiplying `Y_00`. The prefactor follows from the convention chain: a
//! spherically symmetric `h(r)` has `h^(k) = 4 pi h~_0(k)`, the Coulomb
//! integral is `(2 pi)^-3 int P^*(k) (4 pi / k^2) Q^(k) d^3k`, the angular
//! integral of the displacement phase is `4 pi j_0(kR)`, and the `k^2` of
//! `d^3k` cancels the kernel's `1/k^2`.
//!
//! Cost is one dot product of length `n_k` per pair, independent of any
//! molecular grid. Compare grid quadrature, which touches every point where
//! either function is nonzero and additionally carries the partition-of-unity
//! error.
//!
//! # References
//!
//! * J. D. Talman, J. Comput. Phys. **29**, 35 (1978) -- the radial transforms.
//! * X. Ren et al., New J. Phys. **14**, 053020 (2012) -- resolution of
//!   identity with numeric atom-centered orbitals, including the two-centre
//!   momentum-space route for the Coulomb matrix.
//! * T. Ozaki, Phys. Rev. B **72**, 045121 (2005), and the OpenMX two-centre
//!   integral structure, for the shared-momentum-mesh organization that makes
//!   every pair a same-length dot product.

use anyhow::{bail, Result};

use super::bessel::spherical_bessel_into;
use super::conventions::spherical_component_count;
use super::gaunt::real_gaunt;
use super::sbt::{transform_radial, MomentumMesh, RadialQuadrature};
use super::solid_harmonics;

/// A radial channel transformed onto the shared momentum mesh.
#[derive(Clone, Debug)]
pub struct TransformedChannel {
    pub angular_momentum: usize,
    /// `f~_L(k)` on the mesh nodes.
    pub transformed: Vec<f64>,
}

/// Transforms one tabulated radial channel.
///
/// `sample` supplies `f_L(r)`, the factor multiplying the unit-sphere harmonic.
pub fn transform_channel<F: Fn(f64) -> f64>(
    angular_momentum: usize,
    r_cut: f64,
    radial_points: usize,
    mesh: &MomentumMesh,
    sample: F,
) -> Result<TransformedChannel> {
    let quadrature = RadialQuadrature::new(r_cut, radial_points)?;
    let values: Vec<f64> = quadrature.nodes().iter().map(|&r| sample(r)).collect();
    let transformed = transform_radial(angular_momentum, &values, &quadrature, mesh)?;
    Ok(TransformedChannel {
        angular_momentum,
        transformed,
    })
}

/// Monopole-monopole Coulomb integral at separation `distance`.
///
/// Both channels must carry `l = 0`; the general case needs the Gaunt
/// recoupling and is refused here rather than silently approximated.
pub fn monopole_coulomb(
    left: &TransformedChannel,
    right: &TransformedChannel,
    distance: f64,
    mesh: &MomentumMesh,
) -> Result<f64> {
    if left.angular_momentum != 0 || right.angular_momentum != 0 {
        bail!(
            "monopole_coulomb needs two l = 0 channels, got l = {} and {}",
            left.angular_momentum,
            right.angular_momentum
        );
    }
    if left.transformed.len() != mesh.len() || right.transformed.len() != mesh.len() {
        bail!("transformed channels do not match the momentum mesh");
    }

    let mut bessel = [0.0_f64; 1];
    let mut total = 0.0;
    for (index, (&k, &weight)) in mesh.nodes().iter().zip(mesh.weights()).enumerate() {
        // Coulomb carries the k^0 weight: the k^2 of d^3k cancels 4 pi / k^2.
        spherical_bessel_into(k * distance, 0, &mut bessel);
        total += weight * left.transformed[index] * right.transformed[index] * bessel[0];
    }
    Ok(8.0 * total)
}

/// Radial translation integrals shared by every magnetic-component pair of
/// two angular channels.
///
/// FHI-aims' fast two-centre triple path separates this radial work from the
/// angular recoupling. Keeping the same separation is essential: a shell pair
/// may have dozens of component combinations, but all of them use these same
/// `j_L(kR)` integrals.
#[derive(Clone, Debug)]
pub struct TranslatedRadial {
    left_l: usize,
    right_l: usize,
    direction: [f64; 3],
    distance: f64,
    radial_by_l: Vec<f64>,
    radial_derivative_by_l: Vec<f64>,
}

impl TranslatedRadial {
    /// Recouples one pair of real-harmonic components onto the cached radial
    /// translation channels.
    pub fn contract(&self, left_component: usize, right_component: usize) -> Result<f64> {
        if left_component >= spherical_component_count(self.left_l)
            || right_component >= spherical_component_count(self.right_l)
        {
            bail!("spherical component is outside its angular channel");
        }
        // Fetch the sparse angular expansion once per contraction, not once
        // per (L,M). real_gaunt otherwise locks and clones the same complete
        // expansion for every candidate, including exact selection-rule zeros.
        let channels = super::gaunt::product_expansion(
            self.left_l, left_component, self.right_l, right_component,
        );
        let mut total = 0.0;
        for big_l in self.left_l.abs_diff(self.right_l)..=self.left_l + self.right_l {
            if (self.left_l + self.right_l + big_l) % 2 != 0 {
                continue;
            }
            let phase =
                quarter_turn_real(self.left_l as isize - self.right_l as isize - big_l as isize);
            if phase == 0.0 || self.radial_by_l[big_l] == 0.0 {
                continue;
            }
            let mut angular = 0.0;
            for channel in channels.iter().filter(|c| c.angular_momentum == big_l) {
                angular += solid_harmonics::component(big_l, channel.component)
                    .value(self.direction) * channel.coefficient;
            }
            total += phase * angular * self.radial_by_l[big_l];
        }
        Ok(8.0 * total)
    }

    /// Returns the value and its Cartesian derivative with respect to the
    /// displacement of the right centre from the left centre.
    pub fn contract_with_gradient(
        &self,
        left_component: usize,
        right_component: usize,
    ) -> Result<(f64, [f64; 3])> {
        if self.distance == 0.0 {
            bail!("a Cartesian two-centre derivative needs distinct centres");
        }
        if left_component >= spherical_component_count(self.left_l)
            || right_component >= spherical_component_count(self.right_l)
        {
            bail!("spherical component is outside its angular channel");
        }
        let mut total = 0.0;
        let mut gradient = [0.0; 3];
        for big_l in self.left_l.abs_diff(self.right_l)..=self.left_l + self.right_l {
            if (self.left_l + self.right_l + big_l) % 2 != 0 {
                continue;
            }
            let phase =
                quarter_turn_real(self.left_l as isize - self.right_l as isize - big_l as isize);
            if phase == 0.0 || self.radial_by_l[big_l] == 0.0 {
                continue;
            }
            let mut angular = 0.0;
            let mut angular_gradient = [0.0; 3];
            for component in 0..spherical_component_count(big_l) {
                let gaunt = real_gaunt(
                    self.left_l,
                    left_component,
                    self.right_l,
                    right_component,
                    big_l,
                    component,
                );
                if gaunt == 0.0 {
                    continue;
                }
                let (harmonic, solid_gradient) =
                    solid_harmonics::component(big_l, component).value_and_gradient(self.direction);
                angular += harmonic * gaunt;
                for axis in 0..3 {
                    angular_gradient[axis] += gaunt
                        * (solid_gradient[axis] - big_l as f64 * harmonic * self.direction[axis])
                        / self.distance;
                }
            }
            total += phase * angular * self.radial_by_l[big_l];
            for axis in 0..3 {
                gradient[axis] += phase
                    * (angular_gradient[axis] * self.radial_by_l[big_l]
                        + angular * self.radial_derivative_by_l[big_l] * self.direction[axis]);
            }
        }
        for value in &mut gradient {
            *value *= 8.0;
        }
        Ok((8.0 * total, gradient))
    }
}

/// Precomputes the translated overlap radial channels for a shell pair.
pub fn prepare_translated_overlap(
    left: &TransformedChannel,
    right: &TransformedChannel,
    displacement: [f64; 3],
    mesh: &MomentumMesh,
) -> Result<TranslatedRadial> {
    prepare_translation(left, right, displacement, mesh, TranslationKernel::Overlap)
}

/// Precomputes translated kinetic-energy radial channels for a shell pair.
///
/// In momentum space `-nabla^2/2` multiplies an orbital by `k^2/2`, so this
/// differs from overlap only by that factor. Its value and Cartesian
/// derivative can consequently use the same angular recoupling machinery.
pub fn prepare_translated_kinetic(
    left: &TransformedChannel,
    right: &TransformedChannel,
    displacement: [f64; 3],
    mesh: &MomentumMesh,
) -> Result<TranslatedRadial> {
    prepare_translation(left, right, displacement, mesh, TranslationKernel::Kinetic)
}

/// Builds overlap and kinetic translation tables together.  The expensive
/// spherical-Bessel evaluation is shared, mirroring the pair-table structure
/// used by mature NAO engines while keeping Behemoth's own recoupling code.
pub fn prepare_translated_overlap_kinetic(
    left: &TransformedChannel,
    right: &TransformedChannel,
    displacement: [f64; 3],
    mesh: &MomentumMesh,
) -> Result<(TranslatedRadial, TranslatedRadial)> {
    if left.transformed.len() != mesh.len() || right.transformed.len() != mesh.len() {
        bail!("transformed channels do not match the momentum mesh");
    }
    let distance = displacement.iter().map(|x| x * x).sum::<f64>().sqrt();
    let direction = if distance > 0.0 {
        [
            displacement[0] / distance,
            displacement[1] / distance,
            displacement[2] / distance,
        ]
    } else {
        [0.0, 0.0, 1.0]
    };
    let maximum_l = left.angular_momentum + right.angular_momentum;
    let minimum_l = left.angular_momentum.abs_diff(right.angular_momentum);
    let mut bessel = vec![0.0; maximum_l + 2];
    let mut overlap = vec![0.0; maximum_l + 1];
    let mut overlap_derivative = vec![0.0; maximum_l + 1];
    let mut kinetic = vec![0.0; maximum_l + 1];
    let mut kinetic_derivative = vec![0.0; maximum_l + 1];
    for (node, (&k, &weight)) in mesh.nodes().iter().zip(mesh.weights()).enumerate() {
        let argument = k * distance;
        spherical_bessel_into(argument, maximum_l + 1, &mut bessel);
        let common = weight * left.transformed[node] * right.transformed[node];
        let overlap_radial = common * k * k;
        let kinetic_radial = overlap_radial * 0.5 * k * k;
        if overlap_radial == 0.0 && kinetic_radial == 0.0 {
            continue;
        }
        for big_l in minimum_l..=maximum_l {
            if (left.angular_momentum + right.angular_momentum + big_l) % 2 != 0 {
                continue;
            }
            let bessel_derivative = if big_l == 0 {
                -bessel[1]
            } else if argument == 0.0 {
                if big_l == 1 { 1.0 / 3.0 } else { 0.0 }
            } else {
                big_l as f64 / argument * bessel[big_l] - bessel[big_l + 1]
            };
            overlap[big_l] += overlap_radial * bessel[big_l];
            overlap_derivative[big_l] += overlap_radial * k * bessel_derivative;
            kinetic[big_l] += kinetic_radial * bessel[big_l];
            kinetic_derivative[big_l] += kinetic_radial * k * bessel_derivative;
        }
    }
    let make = |radial_by_l, radial_derivative_by_l| TranslatedRadial {
        left_l: left.angular_momentum,
        right_l: right.angular_momentum,
        direction,
        distance,
        radial_by_l,
        radial_derivative_by_l,
    };
    Ok((make(overlap, overlap_derivative), make(kinetic, kinetic_derivative)))
}

/// Translation-invariant overlap of two atom-centred angular channels.
/// Precomputes the translated Coulomb radial channels for an auxiliary-shell pair.
pub fn prepare_translated_coulomb(
    left: &TransformedChannel,
    right: &TransformedChannel,
    displacement: [f64; 3],
    mesh: &MomentumMesh,
) -> Result<TranslatedRadial> {
    prepare_translation(left, right, displacement, mesh, TranslationKernel::Coulomb)
}

pub fn translated_overlap(
    left: &TransformedChannel,
    left_component: usize,
    right: &TransformedChannel,
    right_component: usize,
    displacement: [f64; 3],
    mesh: &MomentumMesh,
) -> Result<f64> {
    prepare_translated_overlap(left, right, displacement, mesh)?
        .contract(left_component, right_component)
}

/// Translation-invariant kinetic-energy integral of two atom-centred angular
/// channels.
pub fn translated_kinetic(
    left: &TransformedChannel,
    left_component: usize,
    right: &TransformedChannel,
    right_component: usize,
    displacement: [f64; 3],
    mesh: &MomentumMesh,
) -> Result<f64> {
    prepare_translated_kinetic(left, right, displacement, mesh)?
        .contract(left_component, right_component)
}

/// Coulomb interaction of two general atom-centred angular channels.
pub fn translated_coulomb(
    left: &TransformedChannel,
    left_component: usize,
    right: &TransformedChannel,
    right_component: usize,
    displacement: [f64; 3],
    mesh: &MomentumMesh,
) -> Result<f64> {
    prepare_translated_coulomb(left, right, displacement, mesh)?
        .contract(left_component, right_component)
}

#[derive(Clone, Copy)]
enum TranslationKernel {
    Overlap,
    Kinetic,
    Coulomb,
}

fn prepare_translation(
    left: &TransformedChannel,
    right: &TransformedChannel,
    displacement: [f64; 3],
    mesh: &MomentumMesh,
    kernel: TranslationKernel,
) -> Result<TranslatedRadial> {
    if left.transformed.len() != mesh.len() || right.transformed.len() != mesh.len() {
        bail!("transformed channels do not match the momentum mesh");
    }
    let distance = displacement.iter().map(|x| x * x).sum::<f64>().sqrt();
    let direction = if distance > 0.0 {
        [
            displacement[0] / distance,
            displacement[1] / distance,
            displacement[2] / distance,
        ]
    } else {
        [0.0, 0.0, 1.0]
    };
    let maximum_l = left.angular_momentum + right.angular_momentum;
    let mut bessel = vec![0.0; maximum_l + 2];
    let mut radial_by_l = vec![0.0; maximum_l + 1];
    let mut radial_derivative_by_l = vec![0.0; maximum_l + 1];
    for (node, (&k, &weight)) in mesh.nodes().iter().zip(mesh.weights()).enumerate() {
        let argument = k * distance;
        spherical_bessel_into(argument, maximum_l + 1, &mut bessel);
        let kernel_weight = match kernel {
            TranslationKernel::Overlap => k * k,
            TranslationKernel::Kinetic => 0.5 * k.powi(4),
            TranslationKernel::Coulomb => 4.0 * std::f64::consts::PI,
        };
        let radial = weight * kernel_weight * left.transformed[node] * right.transformed[node];
        if radial == 0.0 {
            continue;
        }
        for big_l in left.angular_momentum.abs_diff(right.angular_momentum)..=maximum_l {
            if (left.angular_momentum + right.angular_momentum + big_l) % 2 == 0 {
                radial_by_l[big_l] += radial * bessel[big_l];
                let bessel_derivative = if big_l == 0 {
                    -bessel[1]
                } else if argument == 0.0 {
                    if big_l == 1 {
                        1.0 / 3.0
                    } else {
                        0.0
                    }
                } else {
                    big_l as f64 / argument * bessel[big_l] - bessel[big_l + 1]
                };
                radial_derivative_by_l[big_l] += radial * k * bessel_derivative;
            }
        }
    }
    Ok(TranslatedRadial {
        left_l: left.angular_momentum,
        right_l: right.angular_momentum,
        direction,
        distance,
        radial_by_l,
        radial_derivative_by_l,
    })
}

#[inline]
fn quarter_turn_real(exponent: isize) -> f64 {
    match exponent.rem_euclid(4) {
        0 => 1.0,
        2 => -1.0,
        _ => 0.0,
    }
}
#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::integrals::nao_engine::auxiliary::{generate_species_auxiliary, AuxiliaryOptions};
    use crate::integrals::nao_engine::auxiliary_basis::MolecularAuxiliary;
    use crate::integrals::nao_engine::grid::molecular_grid::{NaoGrid, NaoGridOptions};
    use crate::integrals::nao_engine::numerical_gaussian::{
        species_from_gaussian_shells, GaussianShellSpec, TabulationOptions,
    };
    use crate::integrals::nao_engine::ri_lvl::{build_two_center_metric, LocalRiOptions};
    use crate::integrals::nao_engine::ri_v::metric::{CoulombMetric, MetricOptions};

    /// Two hydrogen-like s functions, whose auxiliary set is monopole-only.
    fn hydrogen_auxiliary() -> Arc<crate::integrals::nao_engine::auxiliary::SpeciesAuxiliary> {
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
    fn the_momentum_space_monopole_metric_matches_the_grid_metric() {
        // The grid metric is validated to ~4e-6 against analytic four-centre
        // ERIs, so it is the reference. This is a genuinely different
        // algorithm for the same quantity: it touches no molecular grid, no
        // partition of unity, and no three-dimensional quadrature.
        let species = hydrogen_auxiliary();
        let centers = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]];
        let auxiliary =
            MolecularAuxiliary::new(&centers, &[Arc::clone(&species), Arc::clone(&species)])
                .unwrap();

        let cutoffs: Vec<f64> = auxiliary
            .placed()
            .iter()
            .map(|placed| placed.channel.r_cut())
            .collect();
        let grid = NaoGrid::build(
            &centers,
            &[1, 1],
            &NaoGridOptions {
                radial_shells: 140,
                angular_exactness: 35,
                ..NaoGridOptions::default()
            }
            .covering(cutoffs),
        )
        .unwrap();
        let reference = CoulombMetric::build(&auxiliary, &grid, &MetricOptions::default()).unwrap();

        let mesh = MomentumMesh::production();
        // Compare every monopole pair whose two functions sit on different
        // atoms, which is the case the momentum-space route is for.
        let placed = auxiliary.placed();
        let mut compared = 0usize;
        let mut worst: f64 = 0.0;
        for (left_index, left) in placed.iter().enumerate() {
            if left.angular_momentum() != 0 {
                continue;
            }
            for (right_index, right) in placed.iter().enumerate() {
                if right.angular_momentum() != 0 || right.atom_index == left.atom_index {
                    continue;
                }
                let left_channel = transform_channel(0, left.channel.r_cut(), 600, &mesh, |r| {
                    left.channel.radial_value(r)
                })
                .unwrap();
                let right_channel = transform_channel(0, right.channel.r_cut(), 600, &mesh, |r| {
                    right.channel.radial_value(r)
                })
                .unwrap();
                let separation = {
                    let d = [
                        left.center[0] - right.center[0],
                        left.center[1] - right.center[1],
                        left.center[2] - right.center[2],
                    ];
                    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
                };
                let analytic =
                    monopole_coulomb(&left_channel, &right_channel, separation, &mesh).unwrap();
                let grid_value = reference.values()[(left.first_function, right.first_function)];
                let scale = grid_value.abs().max(1.0e-6);
                let relative = (analytic - grid_value).abs() / scale;
                if relative > worst {
                    worst = relative;
                }
                compared += 1;
                let _ = (left_index, right_index);
            }
        }
        assert!(compared > 0, "no monopole cross-atom pairs were compared");
        println!("compared {compared} monopole pairs, worst relative {worst:.3e}");
        assert!(
            worst < 5.0e-3,
            "momentum-space metric disagrees with the grid metric by {worst:.3e}"
        );
    }

    #[test]
    fn the_general_angular_two_center_metric_matches_the_grid_metric() {
        let orbital = species_from_gaussian_shells(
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
        .unwrap();
        let species = Arc::new(
            generate_species_auxiliary(
                &orbital,
                &AuxiliaryOptions {
                    max_angular_momentum: Some(2),
                    local_relative_cut: 1.0e-8,
                    ..AuxiliaryOptions::default()
                },
            )
            .unwrap(),
        );
        let centers = [[0.0, 0.0, 0.0], [0.37, -0.51, 1.43]];
        let auxiliary =
            MolecularAuxiliary::new(&centers, &[Arc::clone(&species), Arc::clone(&species)])
                .unwrap();
        let cutoffs: Vec<f64> = auxiliary
            .placed()
            .iter()
            .map(|placed| placed.channel.r_cut())
            .collect();
        let grid = NaoGrid::build(
            &centers,
            &[6, 6],
            &NaoGridOptions {
                radial_shells: 180,
                angular_exactness: 47,
                ..NaoGridOptions::default()
            }
            .covering(cutoffs),
        )
        .unwrap();
        let metric_options = MetricOptions::default();
        let reference = CoulombMetric::build(&auxiliary, &grid, &metric_options).unwrap();
        let two_center = build_two_center_metric(
            &auxiliary,
            &metric_options,
            &LocalRiOptions {
                momentum_points: 500,
                radial_points: 600,
                momentum_max: 80.0,
                ..LocalRiOptions::default()
            },
        )
        .unwrap();

        let mut reference_norm_squared = 0.0;
        let mut error_norm_squared = 0.0;
        let mut worst_scaled: f64 = 0.0;
        for row in 0..auxiliary.function_count() {
            for column in 0..auxiliary.function_count() {
                let expected = reference.values()[(row, column)];
                let actual = two_center.values()[(row, column)];
                let error = actual - expected;
                reference_norm_squared += expected * expected;
                error_norm_squared += error * error;
                let pair_scale = (reference.values()[(row, row)]
                    * reference.values()[(column, column)])
                    .abs()
                    .sqrt()
                    .max(1.0e-8);
                worst_scaled = worst_scaled.max(error.abs() / pair_scale);
            }
        }
        let relative_frobenius = (error_norm_squared / reference_norm_squared).sqrt();
        println!(
            "general angular metric: relative Frobenius {relative_frobenius:.3e}, worst scaled {worst_scaled:.3e}"
        );
        assert!(
            relative_frobenius < 5.0e-3 && worst_scaled < 1.0e-2,
            "general two-centre metric disagrees with the grid metric: relative Frobenius {relative_frobenius:.3e}, worst scaled {worst_scaled:.3e}"
        );
    }

    #[test]
    fn translated_cartesian_gradients_match_central_differences() {
        let mesh = MomentumMesh::new(1.0e-6, 60.0, 400).unwrap();
        let displacement = [0.43, -0.71, 1.20];
        let step = 1.0e-5;
        let mut worst: f64 = 0.0;
        for left_l in 0..=2 {
            let left = transform_channel(left_l, 8.0, 500, &mesh, |r| {
                r.powi(left_l as i32) * (-0.8 * r * r).exp()
            })
            .unwrap();
            for right_l in 0..=2 {
                let right = transform_channel(right_l, 8.0, 500, &mesh, |r| {
                    r.powi(right_l as i32) * (-0.55 * r * r).exp()
                })
                .unwrap();
                for coulomb in [false, true] {
                    let translated = if coulomb {
                        prepare_translated_coulomb(&left, &right, displacement, &mesh).unwrap()
                    } else {
                        prepare_translated_overlap(&left, &right, displacement, &mesh).unwrap()
                    };
                    for left_component in 0..spherical_component_count(left_l) {
                        for right_component in 0..spherical_component_count(right_l) {
                            let (_, analytic) = translated
                                .contract_with_gradient(left_component, right_component)
                                .unwrap();
                            for axis in 0..3 {
                                let mut plus = displacement;
                                let mut minus = displacement;
                                plus[axis] += step;
                                minus[axis] -= step;
                                let plus_value = if coulomb {
                                    prepare_translated_coulomb(&left, &right, plus, &mesh)
                                } else {
                                    prepare_translated_overlap(&left, &right, plus, &mesh)
                                }
                                .unwrap()
                                .contract(left_component, right_component)
                                .unwrap();
                                let minus_value = if coulomb {
                                    prepare_translated_coulomb(&left, &right, minus, &mesh)
                                } else {
                                    prepare_translated_overlap(&left, &right, minus, &mesh)
                                }
                                .unwrap()
                                .contract(left_component, right_component)
                                .unwrap();
                                let numeric = (plus_value - minus_value) / (2.0 * step);
                                worst = worst.max((analytic[axis] - numeric).abs());
                            }
                        }
                    }
                }
            }
        }
        println!("worst translated Cartesian derivative error {worst:.3e}");
        assert!(worst < 2.0e-7, "translated derivative error {worst:.3e}");
    }
}
