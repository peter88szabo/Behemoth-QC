//! Smooth Becke partitioning of overlapping atom-centred grids.
//!
//! Every atomic radial-angular grid covers all space. A partition assigns a
//! smooth fraction of each point to every atom and normalizes the fractions to
//! one. Multiplying an atomic point by the fraction belonging to its generating
//! atom prevents double counting while retaining smooth molecular integrals.
//!
//! A. D. Becke, Journal of Chemical Physics 88, 2547-2553 (1988).

use anyhow::{bail, Result};
use crate::molecule::Molecule;

#[cfg(test)]
#[path = "ghost_grid_response_tests.rs"]
mod ghost_grid_response_tests;

mod gradient;
mod hessian;
pub(crate) use hessian::BeckeHessianScratch;
pub(crate) use gradient::BeckeGradientScratch;

/// Atomic-size correction applied before the Becke smoothing polynomial.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BeckeRadiusAdjustment {
    /// Original heteronuclear correction using Bragg-Slater atomic radii.
    #[default]
    BraggSlater,
    /// Equal-size atoms, useful as a reference and for targeted tests.
    None,
}

impl BeckeRadiusAdjustment {
    /// Label printed in grid diagnostics.
    pub const fn name(self) -> &'static str {
        match self {
            Self::BraggSlater => "Bragg-Slater",
            Self::None => "none",
        }
    }
}

/// Geometry-dependent data reused for every point in one molecular grid.
#[derive(Clone, Debug)]
pub struct BeckePartition {
    centers: Vec<[f64; 3]>,
    inverse_distances: Vec<f64>,
    radius_adjustments: Vec<f64>,
}

/// Centers in bohr and element identities for quadrature. A ghost retains
/// the parent grid and Bragg–Slater radius, even though its electrostatic
/// nuclear charge is zero. Energy, moving grids and derivatives must all
/// use these same labels in the original atom order.
pub(super) fn grid_centers(molecule: &Molecule) -> (Vec<[f64; 3]>, Vec<u8>) {
    molecule
        .atom
        .iter()
        .map(|atom| (atom.coord, atom.grid_charge()))
        .unzip()
}

impl BeckePartition {
    /// Build the derivative partition for the exact centers and radii used
    /// in `MolecularGrid::build`. A ghost displacement differentiates its
    /// basis and quadrature center. It does not create a nuclear charge.
    pub(crate) fn for_molecule(
        molecule: &Molecule,
        adjustment: BeckeRadiusAdjustment,
    ) -> Result<Self> {
        let (centers, charges) = grid_centers(molecule);
        Self::new(&centers, &charges, adjustment)
    }

    /// Prepares pair distances and heteronuclear corrections once per geometry.
    pub fn new(
        centers: &[[f64; 3]],
        nuclear_charges: &[u8],
        adjustment: BeckeRadiusAdjustment,
    ) -> Result<Self> {
        if centers.is_empty() {
            bail!("a Becke partition requires at least one atom");
        }
        if centers.len() != nuclear_charges.len() {
            bail!("Becke centers and nuclear charges have different lengths");
        }

        let atom_count = centers.len();
        let radii = if adjustment == BeckeRadiusAdjustment::BraggSlater {
            nuclear_charges.iter().map(|&charge| bragg_slater_radius_bohr(charge))
                .collect::<Result<Vec<_>>>()?
        } else {
            // Equal-size partitioning needs no element-specific radius table.
            vec![1.0; atom_count]
        };
        let mut inverse_distances = vec![0.0; atom_count * atom_count];
        let mut radius_adjustments = vec![0.0; atom_count * atom_count];
        for first in 0..atom_count {
            for second in 0..first {
                let distance = distance(centers[first], centers[second]);
                if distance <= f64::EPSILON {
                    bail!(
                        "Becke partition is undefined for coincident atoms {} and {}",
                        second + 1,
                        first + 1
                    );
                }
                let inverse = distance.recip();
                inverse_distances[first * atom_count + second] = inverse;
                inverse_distances[second * atom_count + first] = inverse;

                if adjustment == BeckeRadiusAdjustment::BraggSlater {
                    let ratio = radii[second] / radii[first];
                    let value = (0.25 * (ratio - ratio.recip())).clamp(-0.5, 0.5);
                    radius_adjustments[first * atom_count + second] = value;
                    radius_adjustments[second * atom_count + first] = -value;
                }
            }
        }

        Ok(Self {
            centers: centers.to_vec(),
            inverse_distances,
            radius_adjustments,
        })
    }

    /// Number of atomic cell functions in this partition.
    pub fn atom_count(&self) -> usize {
        self.centers.len()
    }

    /// Evaluates all normalized atomic fractions at one Cartesian point.
    ///
    /// output is overwritten and must contain one value per atom. The values
    /// are nonnegative to roundoff and sum to one. Supplying caller storage
    /// avoids one allocation for every molecular grid point.
    pub fn weights(&self, point: [f64; 3], output: &mut [f64]) {
        let mut distances = vec![0.0; self.atom_count()];
        self.weights_with_scratch(point, output, &mut distances);
    }

    /// Evaluates atomic fractions using caller-owned distance scratch.
    ///
    /// Molecular-grid construction calls this form in its innermost loop so
    /// no heap allocation occurs for an individual radial-angular point.
    pub(crate) fn weights_with_scratch(
        &self,
        point: [f64; 3],
        output: &mut [f64],
        distances: &mut [f64],
    ) {
        let atom_count = self.atom_count();
        assert_eq!(output.len(), atom_count);
        assert_eq!(distances.len(), atom_count);
        output.fill(1.0);

        for atom in 0..atom_count {
            distances[atom] = distance(point, self.centers[atom]);
        }

        for first in 0..atom_count {
            for second in 0..first {
                let pair = first * atom_count + second;
                let mut mu = (distances[first] - distances[second]) * self.inverse_distances[pair];
                let adjustment = self.radius_adjustments[pair];
                mu += adjustment * (1.0 - mu * mu);
                mu = mu.clamp(-1.0, 1.0);
                let smooth = becke_smooth_step(mu);
                output[first] *= 0.5 * (1.0 - smooth);
                output[second] *= 0.5 * (1.0 + smooth);
            }
        }

        let sum = output.iter().sum::<f64>();
        if sum > 0.0 && sum.is_finite() {
            for value in output {
                *value /= sum;
            }
            return;
        }

        // Extremely large atom counts can underflow every product. The exact
        // nearest-atom fallback preserves a normalized partition and is used
        // only after the smooth products have lost all floating-point range.
        let nearest = distances
            .iter()
            .enumerate()
            .min_by(|left, right| left.1.total_cmp(right.1))
            .map(|(atom, _)| atom)
            .expect("a Becke partition contains at least one atom");
        output.fill(0.0);
        output[nearest] = 1.0;
    }

    /// Two-centre cell fraction of atom `first` against atom `second` alone:
    /// the Becke weight `first` would receive if the molecule consisted of
    /// only this pair, `P_first / (P_first + P_second)`, with the same
    /// smoothing and heteronuclear radius adjustment as the full partition.
    /// `distance_first`/`distance_second` are the point's distances to the
    /// two centres. This is the pair weight of the AMG pruning model, not a
    /// molecular partition weight.
    pub(super) fn pair_fraction(
        &self,
        first: usize,
        second: usize,
        distance_first: f64,
        distance_second: f64,
    ) -> f64 {
        debug_assert_ne!(first, second);
        let pair = first * self.atom_count() + second;
        let mut mu = (distance_first - distance_second) * self.inverse_distances[pair];
        mu += self.radius_adjustments[pair] * (1.0 - mu * mu);
        mu = mu.clamp(-1.0, 1.0);
        0.5 * (1.0 - becke_smooth_step(mu))
    }

    /// Normalized Becke weights and analytic Cartesian derivatives with
    /// respect to the evaluation point followed by every atomic centre.
    /// `derivatives` is flattened as
    /// `weight_atom * (3 + 3 * atom_count) + coordinate`, where coordinates
    /// 0..3 are the point and the remainder are atom-major nuclear centres.
    pub(crate) fn weights_and_derivatives(
        &self,
        point: [f64; 3],
        output: &mut [f64],
        derivatives: &mut [f64],
    ) {
        let atom_count = self.atom_count();
        let coordinate_count = 3 + 3 * atom_count;
        assert_eq!(output.len(), atom_count);
        assert_eq!(derivatives.len(), atom_count * coordinate_count);
        output.fill(1.0);
        derivatives.fill(0.0);

        let mut distances = vec![0.0; atom_count];
        let mut distance_derivatives = vec![0.0; atom_count * coordinate_count];
        for atom in 0..atom_count {
            let displacement =
                std::array::from_fn::<_, 3, _>(|axis| point[axis] - self.centers[atom][axis]);
            let distance = displacement
                .iter()
                .map(|value| value * value)
                .sum::<f64>()
                .sqrt();
            distances[atom] = distance;
            if distance > f64::EPSILON {
                for axis in 0..3 {
                    let derivative = displacement[axis] / distance;
                    distance_derivatives[atom * coordinate_count + axis] = derivative;
                    distance_derivatives[atom * coordinate_count + 3 + 3 * atom + axis] =
                        -derivative;
                }
            }
        }

        for first in 0..atom_count {
            for second in 0..first {
                let pair = first * atom_count + second;
                let inverse_distance = self.inverse_distances[pair];
                let raw_mu = (distances[first] - distances[second]) * inverse_distance;
                let adjustment = self.radius_adjustments[pair];
                let adjusted_mu = raw_mu + adjustment * (1.0 - raw_mu * raw_mu);
                let clamped_mu = adjusted_mu.clamp(-1.0, 1.0);
                let mut mu_derivative = vec![0.0; coordinate_count];
                if adjusted_mu > -1.0 && adjusted_mu < 1.0 {
                    let pair_vector = std::array::from_fn::<_, 3, _>(|axis| {
                        self.centers[first][axis] - self.centers[second][axis]
                    });
                    let raw_prefactor = 1.0 - 2.0 * adjustment * raw_mu;
                    for coordinate in 0..coordinate_count {
                        let mut pair_distance_derivative = 0.0;
                        if coordinate >= 3 {
                            let atom = (coordinate - 3) / 3;
                            let axis = (coordinate - 3) % 3;
                            if atom == first {
                                pair_distance_derivative = pair_vector[axis] * inverse_distance;
                            } else if atom == second {
                                pair_distance_derivative = -pair_vector[axis] * inverse_distance;
                            }
                        }
                        let raw_derivative = inverse_distance
                            * (distance_derivatives[first * coordinate_count + coordinate]
                                - distance_derivatives[second * coordinate_count + coordinate])
                            - raw_mu * inverse_distance * pair_distance_derivative;
                        mu_derivative[coordinate] = raw_prefactor * raw_derivative;
                    }
                }

                let mut smooth = clamped_mu;
                let mut smooth_derivative = mu_derivative;
                for _ in 0..3 {
                    let derivative_factor = 1.5 * (1.0 - smooth * smooth);
                    for value in &mut smooth_derivative {
                        *value *= derivative_factor;
                    }
                    smooth = 0.5 * smooth * (3.0 - smooth * smooth);
                }
                let first_factor = 0.5 * (1.0 - smooth);
                let second_factor = 0.5 * (1.0 + smooth);
                multiply_partition_factor(
                    first,
                    first_factor,
                    -0.5,
                    &smooth_derivative,
                    coordinate_count,
                    output,
                    derivatives,
                );
                multiply_partition_factor(
                    second,
                    second_factor,
                    0.5,
                    &smooth_derivative,
                    coordinate_count,
                    output,
                    derivatives,
                );
            }
        }

        let sum = output.iter().sum::<f64>();
        if !(sum > 0.0 && sum.is_finite()) {
            self.weights(point, output);
            derivatives.fill(0.0);
            return;
        }
        let mut sum_derivative = vec![0.0; coordinate_count];
        for atom in 0..atom_count {
            for coordinate in 0..coordinate_count {
                sum_derivative[coordinate] += derivatives[atom * coordinate_count + coordinate];
            }
        }
        for atom in 0..atom_count {
            let unnormalized = output[atom];
            for coordinate in 0..coordinate_count {
                let index = atom * coordinate_count + coordinate;
                derivatives[index] = (derivatives[index] * sum
                    - unnormalized * sum_derivative[coordinate])
                    / (sum * sum);
            }
            output[atom] /= sum;
        }
    }
}

fn multiply_partition_factor(
    atom: usize,
    factor: f64,
    derivative_scale: f64,
    factor_derivative: &[f64],
    coordinate_count: usize,
    values: &mut [f64],
    derivatives: &mut [f64],
) {
    let old_value = values[atom];
    for coordinate in 0..coordinate_count {
        let index = atom * coordinate_count + coordinate;
        derivatives[index] = derivatives[index] * factor
            + old_value * derivative_scale * factor_derivative[coordinate];
    }
    values[atom] *= factor;
}

/// Applies Becke's third-order polynomial three times.
#[inline]
fn becke_smooth_step(mut value: f64) -> f64 {
    for _ in 0..3 {
        value = 0.5 * value * (3.0 - value * value);
    }
    value
}

/// Euclidean distance between two points in bohr.
#[inline]
fn distance(first: [f64; 3], second: [f64; 3]) -> f64 {
    ((first[0] - second[0]).powi(2)
        + (first[1] - second[1]).powi(2)
        + (first[2] - second[2]).powi(2))
    .sqrt()
}

/// Returns the modified Bragg-Slater radius used by Becke partitioning.
///
/// The integer table is in picometres and uses the conventional 35 pm value
/// for hydrogen. Converting here makes the provenance clearer than storing an
/// opaque list of floating-point bohr values.
pub(super) fn bragg_slater_radius_bohr(nuclear_charge: u8) -> Result<f64> {
    const PICOMETER_TO_BOHR: f64 = 0.018_897_261_245_650_62;
    const RADII_PM_H_TO_RA: [u16; 88] = [
        35, 140, 145, 105, 85, 70, 65, 60, 50, 150, 180, 150, 125, 110, 100, 100, 100, 180, 220,
        180, 160, 140, 135, 140, 140, 140, 135, 135, 135, 135, 130, 125, 115, 115, 115, 190,
        // Rb-Ra Bragg-Slater radii, also tabulated in PySCF data/radii.py.
        235,200,180,155,145,145,135,130,135,140,160,155,155,145,145,140,140,210,
        260,215,195,185,185,185,185,185,185,180,175,175,175,175,175,175,175,
        155,145,135,135,130,135,135,135,150,190,180,160,190,145,210,180,215,
    ];
    let index = nuclear_charge
        .checked_sub(1)
        .map(usize::from)
        .filter(|&value| value < RADII_PM_H_TO_RA.len())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Bragg-Slater Becke radii are available for H through Ra, not Z={nuclear_charge}"
            )
        })?;
    Ok(RADII_PM_H_TO_RA[index] as f64 * PICOMETER_TO_BOHR)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analytic_partition_response_matches_cartesian_finite_differences() {
        let centers = vec![[0.0, 0.0, 0.0], [1.7, 0.1, 0.0], [-0.4, 1.5, 0.2]];
        let charges = vec![8, 1, 1];
        let point = [0.35, 0.28, -0.17];
        let partition =
            BeckePartition::new(&centers, &charges, BeckeRadiusAdjustment::BraggSlater).unwrap();
        let coordinate_count = 3 + 3 * centers.len();
        let mut weights = vec![0.0; centers.len()];
        let mut derivatives = vec![0.0; centers.len() * coordinate_count];
        partition.weights_and_derivatives(point, &mut weights, &mut derivatives);

        let step = 2.0e-6;
        let mut maximum_error = 0.0_f64;
        for coordinate in 0..coordinate_count {
            let mut plus_centers = centers.clone();
            let mut minus_centers = centers.clone();
            let mut plus_point = point;
            let mut minus_point = point;
            if coordinate < 3 {
                plus_point[coordinate] += step;
                minus_point[coordinate] -= step;
            } else {
                let atom = (coordinate - 3) / 3;
                let axis = (coordinate - 3) % 3;
                plus_centers[atom][axis] += step;
                minus_centers[atom][axis] -= step;
            }
            let plus_partition =
                BeckePartition::new(&plus_centers, &charges, BeckeRadiusAdjustment::BraggSlater)
                    .unwrap();
            let minus_partition =
                BeckePartition::new(&minus_centers, &charges, BeckeRadiusAdjustment::BraggSlater)
                    .unwrap();
            let mut plus = vec![0.0; centers.len()];
            let mut minus = vec![0.0; centers.len()];
            plus_partition.weights(plus_point, &mut plus);
            minus_partition.weights(minus_point, &mut minus);
            for atom in 0..centers.len() {
                let finite_difference = (plus[atom] - minus[atom]) / (2.0 * step);
                maximum_error = maximum_error.max(
                    (finite_difference - derivatives[atom * coordinate_count + coordinate]).abs(),
                );
            }
        }
        assert!(
            maximum_error < 2.0e-8,
            "Becke response error = {maximum_error:e}"
        );
        for weight in 0..centers.len() {
            for axis in 0..3 {
                let translation = derivatives[weight * coordinate_count + axis]
                    + (0..centers.len())
                        .map(|atom| derivatives[weight * coordinate_count + 3 + 3 * atom + axis])
                        .sum::<f64>();
                assert!(translation.abs() < 2.0e-12);
            }
        }
    }
}
