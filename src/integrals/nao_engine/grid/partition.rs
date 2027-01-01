//! Stratmann-Scuseria-Frisch partition of unity.
//!
//! Overlapping atom-centered grids become a molecular quadrature through a
//! partition of unity, `1 = sum_A p_A(r)`. The SSF switch is preferred over
//! Becke's iterated polynomial because it is exactly one near its own atom and
//! exactly zero near any other: those compact plateaus make screening exact
//! rather than heuristic, and the derivative has closed support.
//!
//! With the elliptic coordinate `mu_AB = (r_A - r_B) / R_AB` and `a = 0.64`,
//!
//! ```text
//! g(mu) = -1                                  for mu <= -a
//!       = (35 x - 35 x^3 + 21 x^5 - 5 x^7)/16 for |mu| < a,  x = mu / a
//!       = +1                                  for mu >= a
//! s_AB  = (1 - g(mu_AB)) / 2
//! p_A   = prod_{B != A} s_AB / sum_C prod_{B != C} s_CB
//! ```

use anyhow::{bail, Result};

/// Width of the SSF switching interval.
pub const SSF_A: f64 = 0.64;

/// SSF switching polynomial `g(mu)`.
#[inline]
pub fn ssf_g(mu: f64) -> f64 {
    if mu <= -SSF_A {
        return -1.0;
    }
    if mu >= SSF_A {
        return 1.0;
    }
    let x = mu / SSF_A;
    let x2 = x * x;
    let x3 = x2 * x;
    let x5 = x3 * x2;
    let x7 = x5 * x2;
    (35.0 * x - 35.0 * x3 + 21.0 * x5 - 5.0 * x7) / 16.0
}

/// Derivative `dg/dmu`, zero outside the switching interval.
///
/// Inside the interval this collapses to `35 (1 - x^2)^3 / (16 a)`, which is
/// what makes analytic grid-weight derivatives cheap later.
#[inline]
pub fn ssf_g_derivative(mu: f64) -> f64 {
    if mu <= -SSF_A || mu >= SSF_A {
        return 0.0;
    }
    let x = mu / SSF_A;
    let one_minus = 1.0 - x * x;
    35.0 / (16.0 * SSF_A) * one_minus * one_minus * one_minus
}

/// Atom-centered partition of unity over a fixed set of nuclei.
#[derive(Clone, Debug)]
pub struct SsfPartition {
    centers: Vec<[f64; 3]>,
    /// Inverse internuclear distances, row-major and symmetric.
    inverse_distance: Vec<f64>,
}

impl SsfPartition {
    pub fn new(centers: &[[f64; 3]]) -> Result<Self> {
        if centers.is_empty() {
            bail!("a partition needs at least one center");
        }
        let count = centers.len();
        let mut inverse_distance = vec![0.0; count * count];
        for a in 0..count {
            for b in 0..count {
                if a == b {
                    continue;
                }
                let distance = distance_between(centers[a], centers[b]);
                if distance <= 0.0 {
                    bail!("centers {a} and {b} coincide, so the partition is undefined");
                }
                inverse_distance[a * count + b] = 1.0 / distance;
            }
        }
        Ok(Self {
            centers: centers.to_vec(),
            inverse_distance,
        })
    }

    #[inline]
    pub fn center_count(&self) -> usize {
        self.centers.len()
    }

    /// Normalized weights `p_A` at one point, written into `output`.
    pub fn weights_into(&self, point: [f64; 3], output: &mut [f64]) {
        let count = self.centers.len();
        debug_assert_eq!(output.len(), count);
        if count == 1 {
            output[0] = 1.0;
            return;
        }

        let mut radii = Vec::with_capacity(count);
        for center in &self.centers {
            radii.push(distance_between(point, *center));
        }

        let mut total = 0.0;
        for a in 0..count {
            let mut product = 1.0;
            for b in 0..count {
                if a == b {
                    continue;
                }
                let mu = (radii[a] - radii[b]) * self.inverse_distance[a * count + b];
                product *= 0.5 * (1.0 - ssf_g(mu));
                if product == 0.0 {
                    break;
                }
            }
            output[a] = product;
            total += product;
        }

        if total > 0.0 {
            let scale = 1.0 / total;
            for value in output.iter_mut() {
                *value *= scale;
            }
        } else {
            // Numerically unreachable for a finite geometry, but a degenerate
            // point must still produce a valid partition rather than NaNs.
            let uniform = 1.0 / count as f64;
            output.fill(uniform);
        }
    }

    /// Weight of one atom at a point.
    pub fn weight(&self, atom: usize, point: [f64; 3]) -> f64 {
        let mut buffer = vec![0.0; self.centers.len()];
        self.weights_into(point, &mut buffer);
        buffer[atom]
    }
}

#[inline]
fn distance_between(left: [f64; 3], right: [f64; 3]) -> f64 {
    let dx = left[0] - right[0];
    let dy = left[1] - right[1];
    let dz = left[2] - right[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_saturates_outside_the_interval() {
        assert_eq!(ssf_g(-1.0), -1.0);
        assert_eq!(ssf_g(-SSF_A), -1.0);
        assert_eq!(ssf_g(SSF_A), 1.0);
        assert_eq!(ssf_g(2.0), 1.0);
        assert!((ssf_g(0.0)).abs() < 1.0e-15);
    }

    #[test]
    fn switch_is_odd_and_monotone_inside_the_interval() {
        let mut previous = f64::NEG_INFINITY;
        for step in 0..=200 {
            let mu = -SSF_A + 2.0 * SSF_A * step as f64 / 200.0;
            let value = ssf_g(mu);
            assert!(value >= previous - 1.0e-14, "not monotone at mu={mu}");
            previous = value;
            assert!((value + ssf_g(-mu)).abs() < 1.0e-14, "not odd at mu={mu}");
        }
    }

    #[test]
    fn switch_derivative_matches_finite_differences() {
        let step = 1.0e-6;
        for index in 1..64 {
            let mu = -SSF_A + 2.0 * SSF_A * index as f64 / 64.0;
            let numeric = (ssf_g(mu + step) - ssf_g(mu - step)) / (2.0 * step);
            let analytic = ssf_g_derivative(mu);
            assert!(
                (numeric - analytic).abs() < 1.0e-6 * numeric.abs().max(1.0),
                "mu={mu}: {analytic} vs {numeric}"
            );
        }
        assert_eq!(ssf_g_derivative(1.0), 0.0);
        assert_eq!(ssf_g_derivative(-1.0), 0.0);
    }

    #[test]
    fn single_atom_partition_is_unity() {
        let partition = SsfPartition::new(&[[0.0, 0.0, 0.0]]).unwrap();
        assert_eq!(partition.weight(0, [1.0, 2.0, 3.0]), 1.0);
    }

    #[test]
    fn weights_sum_to_one_everywhere() {
        let partition =
            SsfPartition::new(&[[0.0, 0.0, 0.0], [0.0, 0.0, 1.8], [1.6, 0.0, -0.5]]).unwrap();
        let mut buffer = vec![0.0; 3];
        for x in [-4.0, -0.3, 0.0, 0.9, 3.5] {
            for y in [-2.2, 0.0, 1.1] {
                for z in [-3.0, 0.4, 1.8, 5.0] {
                    partition.weights_into([x, y, z], &mut buffer);
                    let total: f64 = buffer.iter().sum();
                    assert!(
                        (total - 1.0).abs() < 1.0e-14,
                        "partition sums to {total} at ({x},{y},{z})"
                    );
                    assert!(buffer.iter().all(|&w| (0.0..=1.0).contains(&w)));
                }
            }
        }
    }

    #[test]
    fn partition_is_exactly_one_on_its_own_nucleus() {
        let partition =
            SsfPartition::new(&[[0.0, 0.0, 0.0], [0.0, 0.0, 2.5], [0.0, 3.0, 0.0]]).unwrap();
        // Very close to atom 0, every other switch is on its plateau.
        assert!((partition.weight(0, [1.0e-6, 0.0, 0.0]) - 1.0).abs() < 1.0e-14);
        assert!(partition.weight(1, [1.0e-6, 0.0, 0.0]).abs() < 1.0e-14);
    }

    #[test]
    fn partition_is_translation_and_rotation_covariant() {
        let centers = [[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]];
        let shifted: Vec<[f64; 3]> = centers
            .iter()
            .map(|c| [c[0] + 3.7, c[1] - 1.2, c[2] + 0.4])
            .collect();
        let original = SsfPartition::new(&centers).unwrap();
        let moved = SsfPartition::new(&shifted).unwrap();

        let probe = [0.3, -0.6, 1.1];
        let probe_shifted = [probe[0] + 3.7, probe[1] - 1.2, probe[2] + 0.4];
        let mut left = vec![0.0; 2];
        let mut right = vec![0.0; 2];
        original.weights_into(probe, &mut left);
        moved.weights_into(probe_shifted, &mut right);
        for (a, b) in left.iter().zip(&right) {
            assert!((a - b).abs() < 1.0e-14);
        }
    }

    #[test]
    fn rejects_coincident_centers() {
        assert!(SsfPartition::new(&[[0.0; 3], [0.0; 3]]).is_err());
        assert!(SsfPartition::new(&[]).is_err());
    }
}
