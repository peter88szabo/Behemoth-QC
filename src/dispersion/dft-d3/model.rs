//! Coordination-number interpolation of D3 C6 coefficients.

use anyhow::{bail, Result};
use rayon::prelude::*;

use super::data::{
    covalent_radius, number_of_references, reference_c6, reference_cn, validate_atomic_number,
};

pub(super) const COORDINATION_STEEPNESS: f64 = 16.0;
const REFERENCE_WEIGHT: f64 = 4.0;

#[derive(Clone, Debug)]
pub(crate) struct D3Model {
    pub atomic_numbers: Vec<usize>,
    covalent_radii: Vec<f64>,
    reference_counts: Vec<usize>,
    reference_coordination: Vec<Vec<f64>>,
}

#[derive(Clone, Debug)]
pub(crate) struct AtomicC6 {
    pub values: Vec<f64>,
    /// Entry (i,j) is the derivative of C6(i,j) with respect to CN(i).
    pub derivatives: Vec<f64>,
}

impl D3Model {
    pub fn new(atomic_numbers: &[usize]) -> Result<Self> {
        if atomic_numbers.is_empty() {
            bail!("D3 requires at least one atom");
        }
        let mut covalent_radii = Vec::with_capacity(atomic_numbers.len());
        let mut reference_counts = Vec::with_capacity(atomic_numbers.len());
        let mut reference_coordination = Vec::with_capacity(atomic_numbers.len());
        for &z in atomic_numbers {
            validate_atomic_number(z)?;
            covalent_radii.push(covalent_radius(z)?);
            let count = number_of_references(z)?;
            reference_counts.push(count);
            reference_coordination.push(
                (0..count)
                    .map(|reference| reference_cn(z, reference))
                    .collect::<Result<Vec<_>>>()?,
            );
        }
        Ok(Self {
            atomic_numbers: atomic_numbers.to_vec(),
            covalent_radii,
            reference_counts,
            reference_coordination,
        })
    }

    pub fn coordination_numbers(
        &self,
        coordinates_bohr: &[[f64; 3]],
        cutoff_bohr: f64,
    ) -> Result<Vec<f64>> {
        self.validate_coordinates(coordinates_bohr)?;
        let cutoff2 = cutoff_bohr * cutoff_bohr;
        Ok((0..coordinates_bohr.len())
            .into_par_iter()
            .map(|i| {
                let mut coordination = 0.0;
                for j in 0..coordinates_bohr.len() {
                    if i == j {
                        continue;
                    }
                    let vector = subtract(coordinates_bohr[i], coordinates_bohr[j]);
                    let r2 = dot(vector, vector);
                    if r2 > cutoff2 || r2 < 1.0e-12 {
                        continue;
                    }
                    let r = r2.sqrt();
                    let radius = self.covalent_radii[i] + self.covalent_radii[j];
                    coordination +=
                        1.0 / (1.0 + (-COORDINATION_STEEPNESS * (radius / r - 1.0)).exp());
                }
                coordination
            })
            .collect())
    }

    pub fn atomic_c6(&self, coordination: &[f64]) -> Result<AtomicC6> {
        let nat = self.atomic_numbers.len();
        if coordination.len() != nat {
            bail!("D3 coordination-number vector has the wrong length");
        }
        let weights = (0..nat)
            .map(|atom| self.reference_weights(atom, coordination[atom]))
            .collect::<Vec<_>>();

        let rows = (0..nat)
            .into_par_iter()
            .map(|i| -> Result<(Vec<f64>, Vec<f64>)> {
                let mut c6_row = vec![0.0; nat];
                let mut derivative_row = vec![0.0; nat];
                for j in 0..nat {
                    let mut c6 = 0.0;
                    let mut derivative_i = 0.0;
                    for iref in 0..self.reference_counts[i] {
                        for jref in 0..self.reference_counts[j] {
                            let reference = reference_c6(
                                self.atomic_numbers[i],
                                iref,
                                self.atomic_numbers[j],
                                jref,
                            )?;
                            c6 += weights[i].0[iref] * weights[j].0[jref] * reference;
                            derivative_i += weights[i].1[iref] * weights[j].0[jref] * reference;
                        }
                    }
                    c6_row[j] = c6;
                    derivative_row[j] = derivative_i;
                }
                Ok((c6_row, derivative_row))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut values = Vec::with_capacity(nat * nat);
        let mut derivatives = Vec::with_capacity(nat * nat);
        for (row, derivative_row) in rows {
            values.extend(row);
            derivatives.extend(derivative_row);
        }
        Ok(AtomicC6 {
            values,
            derivatives,
        })
    }

    /// Adds the derivative transmitted through every atom's coordination
    /// number to an existing Cartesian gradient.
    pub fn add_coordination_gradient(
        &self,
        coordinates_bohr: &[[f64; 3]],
        cutoff_bohr: f64,
        derivative_energy_cn: &[f64],
        gradient: &mut [[f64; 3]],
    ) -> Result<()> {
        self.validate_coordinates(coordinates_bohr)?;
        let nat = coordinates_bohr.len();
        if derivative_energy_cn.len() != nat || gradient.len() != nat {
            bail!("D3 coordination-gradient dimensions do not match the molecule");
        }
        let cutoff2 = cutoff_bohr * cutoff_bohr;
        let contribution = (0..nat)
            .into_par_iter()
            .map(|i| {
                let mut atom_gradient = [0.0; 3];
                for j in 0..nat {
                    if i == j {
                        continue;
                    }
                    let vector = subtract(coordinates_bohr[i], coordinates_bohr[j]);
                    let r2 = dot(vector, vector);
                    if r2 > cutoff2 || r2 < 1.0e-12 {
                        continue;
                    }
                    let r = r2.sqrt();
                    let radius = self.covalent_radii[i] + self.covalent_radii[j];
                    let exponent = (-COORDINATION_STEEPNESS * (radius / r - 1.0)).exp();
                    let count = 1.0 / (1.0 + exponent);
                    let derivative = -count * (1.0 - count) * COORDINATION_STEEPNESS * radius / r2;
                    let coefficient =
                        derivative * (derivative_energy_cn[i] + derivative_energy_cn[j]) / r;
                    for axis in 0..3 {
                        atom_gradient[axis] += coefficient * vector[axis];
                    }
                }
                atom_gradient
            })
            .collect::<Vec<_>>();
        for atom in 0..nat {
            for axis in 0..3 {
                gradient[atom][axis] += contribution[atom][axis];
            }
        }
        Ok(())
    }

    fn reference_weights(&self, atom: usize, coordination: f64) -> (Vec<f64>, Vec<f64>) {
        let references = &self.reference_coordination[atom];
        let mut raw = references
            .iter()
            .map(|&reference| (-REFERENCE_WEIGHT * (coordination - reference).powi(2)).exp())
            .collect::<Vec<_>>();
        let norm = raw.iter().sum::<f64>();
        if !norm.is_finite() || norm <= f64::MIN_POSITIVE {
            let maximum = references
                .iter()
                .enumerate()
                .max_by(|left, right| left.1.total_cmp(right.1))
                .map(|(index, _)| index)
                .unwrap_or(0);
            raw.fill(0.0);
            raw[maximum] = 1.0;
            return (raw, vec![0.0; references.len()]);
        }

        let factor = 2.0 * REFERENCE_WEIGHT;
        let derivative_norm = raw
            .iter()
            .zip(references)
            .map(|(&weight, &reference)| factor * (reference - coordination) * weight)
            .sum::<f64>();
        let inverse_norm = 1.0 / norm;
        let weights = raw
            .iter()
            .map(|&weight| weight * inverse_norm)
            .collect::<Vec<_>>();
        let derivatives = raw
            .iter()
            .zip(references)
            .map(|(&weight, &reference)| {
                let derivative = factor * (reference - coordination) * weight;
                derivative * inverse_norm - weight * derivative_norm * inverse_norm.powi(2)
            })
            .collect::<Vec<_>>();
        (weights, derivatives)
    }

    /// Curvature of the same normalized Gaussian weights used in C6.
    /// For b_r=2 k (CN_ref,r - <CN_ref>), w'_r=w_r b_r and
    /// w''_r=w_r (b_r²-<b²>). A single selected fallback reference
    /// consequently has zero response at both derivative orders.
    pub(super) fn weight_curvatures(
        &self,
        i: usize,
        cn: f64,
    ) -> Vec<crate::dispersion::hessian::Jet<1>> {
        let refs = &self.reference_coordination[i];
        let (w, d) = self.reference_weights(i, cn);
        let mean = refs.iter().zip(&w).map(|(r, p)| r * p).sum::<f64>();
        let slope = |r: f64| 2. * REFERENCE_WEIGHT * (r - mean);
        let variance = refs
            .iter()
            .zip(&w)
            .map(|(&r, p)| p * slope(r).powi(2))
            .sum::<f64>();
        refs.iter()
            .enumerate()
            .map(|(j, &r)| crate::dispersion::hessian::Jet {
                v: w[j],
                d: [d[j]],
                h: [[w[j] * (slope(r).powi(2) - variance)]],
            })
            .collect()
    }

    fn validate_coordinates(&self, coordinates_bohr: &[[f64; 3]]) -> Result<()> {
        if coordinates_bohr.len() != self.atomic_numbers.len() {
            bail!("D3 coordinates and atomic-number vectors have different lengths");
        }
        if coordinates_bohr
            .iter()
            .flat_map(|coordinate| coordinate.iter())
            .any(|value| !value.is_finite())
        {
            bail!("D3 coordinates must be finite and expressed in bohr");
        }
        Ok(())
    }
}

pub(crate) fn subtract(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [left[0] - right[0], left[1] - right[1], left[2] - right[2]]
}

pub(crate) fn dot(left: [f64; 3], right: [f64; 3]) -> f64 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isolated_atoms_have_zero_coordination() {
        let model = D3Model::new(&[1, 8]).unwrap();
        let cn = model
            .coordination_numbers(&[[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]], 40.0)
            .unwrap();
        assert_eq!(cn, vec![0.0, 0.0]);
    }

    #[test]
    fn c6_matrix_and_oriented_derivatives_are_symmetric_as_expected() {
        let model = D3Model::new(&[6, 8]).unwrap();
        let c6 = model.atomic_c6(&[3.0, 1.0]).unwrap();
        assert!((c6.values[1] - c6.values[2]).abs() < 1.0e-13);
        // Reversing the matrix indices changes which atom's CN is differentiated.
        assert!(c6.derivatives[1].is_finite());
        assert!(c6.derivatives[2].is_finite());
    }
}
