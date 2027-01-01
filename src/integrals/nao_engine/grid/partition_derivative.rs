//! Nuclear derivatives of the SSF partition weights.
//!
//! A molecular quadrature weight is `W_g = w_radial w_angular p_H(r_g)`, and
//! both the partition value and the point itself move when a nucleus moves.
//! Omitting either piece produces a gradient that looks plausible and is
//! wrong, so both are handled here.
//!
//! Following the design notes, the product derivative uses prefix and suffix
//! products rather than dividing `P_A` by an individual switch: `s_AB` is
//! exactly zero throughout a neighbouring cell, which is precisely where the
//! division would be taken.

use super::partition::{ssf_g, ssf_g_derivative, SSF_A};

/// Reusable derivative of the one partition weight carried by a grid point.
/// Geometry is fixed throughout a force evaluation. Scratch is O(atoms),
/// rather than storing derivatives of every weight (O(atoms^2)) per point.
/// The full routine below remains an independent, deliberately simple oracle.
pub(crate) struct ParentPartitionGradient<'a> {
    centers: &'a [[f64; 3]],
    inverse: Vec<f64>,
    pair_unit: Vec<[f64; 3]>,
    radii: Vec<f64>,
    radial_unit: Vec<[f64; 3]>,
    switches: Vec<f64>,
    prefix: Vec<f64>,
    suffix: Vec<f64>,
    row: Vec<[f64; 3]>,
    normalization_derivative: Vec<[f64; 3]>,
    derivative: Vec<[f64; 3]>,
}

impl<'a> ParentPartitionGradient<'a> {
    pub(crate) fn new(centers: &'a [[f64; 3]]) -> Self {
        let n = centers.len();
        let mut inverse = vec![0.0; n * n];
        let mut pair_unit = vec![[0.0; 3]; n * n];
        for a in 0..n {
            for b in 0..n {
                if a != b {
                    inverse[a * n + b] = inverse_distance(centers, a, b);
                    pair_unit[a * n + b] = unit_between(centers, a, b);
                }
            }
        }
        Self {
            centers,
            inverse,
            pair_unit,
            radii: vec![0.0; n],
            radial_unit: vec![[0.0; 3]; n],
            switches: vec![1.0; n],
            prefix: vec![1.0; n + 1],
            suffix: vec![1.0; n + 1],
            row: vec![[0.0; 3]; n],
            normalization_derivative: vec![[0.0; 3]; n],
            derivative: vec![[0.0; 3]; n],
        }
    }

    /// d p_parent / d R_c, including the observation point's parent motion.
    /// There are no divisions by switches and no approximate screening.
    pub(crate) fn evaluate(&mut self, point: [f64; 3], parent: usize) -> &[[f64; 3]] {
        let n = self.centers.len();
        self.derivative.fill([0.0; 3]);
        self.normalization_derivative.fill([0.0; 3]);
        if n <= 1 {
            return &self.derivative;
        }
        for a in 0..n {
            let d = std::array::from_fn::<_, 3, _>(|k| point[k] - self.centers[a][k]);
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            self.radii[a] = r;
            self.radial_unit[a] = if r > 0.0 { d.map(|x| x / r) } else { [0.0; 3] };
        }
        let mut normalization = 0.0;
        let mut parent_product = 0.0;
        for a in 0..n {
            self.switches.fill(1.0);
            let mut zero_plateau = false;
            for b in 0..n {
                if a == b {
                    continue;
                }
                let mu = (self.radii[a] - self.radii[b]) * self.inverse[a * n + b];
                // On this plateau both s_ab AND its derivative are exactly
                // zero: P_a and every derivative of P_a can be skipped.
                // Do not apply this shortcut to rounded zeros inside the switch.
                if mu >= SSF_A {
                    zero_plateau = true;
                    break;
                }
                self.switches[b] = 0.5 * (1.0 - ssf_g(mu));
            }
            if zero_plateau {
                continue;
            }
            self.prefix[0] = 1.0;
            for b in 0..n {
                self.prefix[b + 1] = self.prefix[b] * self.switches[b];
            }
            self.suffix[n] = 1.0;
            for b in (0..n).rev() {
                self.suffix[b] = self.suffix[b + 1] * self.switches[b];
            }
            let product = self.prefix[n];
            normalization += product;
            self.row.fill([0.0; 3]);
            for b in 0..n {
                if a == b {
                    continue;
                }
                let others = self.prefix[b] * self.suffix[b + 1];
                if others == 0.0 {
                    continue;
                }
                let inverse = self.inverse[a * n + b];
                let difference = self.radii[a] - self.radii[b];
                let g_prime = ssf_g_derivative(difference * inverse);
                if g_prime == 0.0 {
                    continue;
                }
                // A switch depends only on its two atoms and the point's
                // parent. All other nuclear derivatives are exactly zero.
                for (slot, c) in [a, b, parent].into_iter().enumerate() {
                    if slot == 2 && (parent == a || parent == b) {
                        continue;
                    }
                    for alpha in 0..3 {
                        let d_ra =
                            (indicator(c, parent) - indicator(c, a)) * self.radial_unit[a][alpha];
                        let d_rb =
                            (indicator(c, parent) - indicator(c, b)) * self.radial_unit[b][alpha];
                        let d_rab =
                            (indicator(c, a) - indicator(c, b)) * self.pair_unit[a * n + b][alpha];
                        let d_mu = (d_ra - d_rb) * inverse - difference * inverse * inverse * d_rab;
                        self.row[c][alpha] += (-0.5 * g_prime * d_mu) * others;
                    }
                }
            }
            if a == parent {
                parent_product = product;
                self.derivative.copy_from_slice(&self.row);
            }
            for (total, row) in self.normalization_derivative.iter_mut().zip(&self.row) {
                for alpha in 0..3 {
                    total[alpha] += row[alpha];
                }
            }
        }
        if normalization > 0.0 {
            let inverse = 1.0 / normalization;
            let weight = parent_product * inverse;
            for (out, norm) in self
                .derivative
                .iter_mut()
                .zip(&self.normalization_derivative)
            {
                for alpha in 0..3 {
                    out[alpha] = (out[alpha] - weight * norm[alpha]) * inverse;
                }
            }
        } else {
            self.derivative.fill([0.0; 3]);
        }
        &self.derivative
    }
}

/// Derivatives of every normalized partition weight at one grid point.
///
/// `d_weight[a * 3 * atoms + c * 3 + alpha]` is `d p_a / d R_{c alpha}`.
#[derive(Clone, Debug)]
pub struct PartitionDerivative {
    atoms: usize,
    values: Vec<f64>,
    derivatives: Vec<f64>,
}

impl PartitionDerivative {
    /// Normalized partition weight of atom `a`.
    #[inline]
    pub fn weight(&self, a: usize) -> f64 {
        self.values[a]
    }

    /// `d p_a / d R_{c alpha}`.
    #[inline]
    pub fn derivative(&self, a: usize, c: usize, alpha: usize) -> f64 {
        self.derivatives[(a * self.atoms + c) * 3 + alpha]
    }
}

/// Computes `p_A` and every `d p_A / d R_C` at one grid point.
///
/// `parent` is the atom whose atomic grid generated the point, which is what
/// makes the point translate rigidly with that nucleus.
pub fn partition_derivative(
    centers: &[[f64; 3]],
    point: [f64; 3],
    parent: usize,
) -> PartitionDerivative {
    let atoms = centers.len();
    if atoms == 1 {
        return PartitionDerivative {
            atoms,
            values: vec![1.0],
            derivatives: vec![0.0; 3],
        };
    }

    // Distances from the point to each nucleus, and their unit vectors.
    let mut r = vec![0.0; atoms];
    let mut r_hat = vec![[0.0; 3]; atoms];
    for a in 0..atoms {
        let d = [
            point[0] - centers[a][0],
            point[1] - centers[a][1],
            point[2] - centers[a][2],
        ];
        let norm = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        r[a] = norm;
        if norm > 0.0 {
            r_hat[a] = [d[0] / norm, d[1] / norm, d[2] / norm];
        }
    }

    // Unnormalized cell products and their derivatives.
    let mut big_p = vec![1.0; atoms];
    // d P_a / d R_{c alpha}
    let mut d_big_p = vec![0.0; atoms * atoms * 3];

    for a in 0..atoms {
        // Switches s_ab for every b != a, in a compact list.
        let mut partners: Vec<usize> = Vec::with_capacity(atoms - 1);
        let mut switches: Vec<f64> = Vec::with_capacity(atoms - 1);
        for b in 0..atoms {
            if b == a {
                continue;
            }
            let inverse = inverse_distance(centers, a, b);
            let mu = (r[a] - r[b]) * inverse;
            partners.push(b);
            switches.push(0.5 * (1.0 - ssf_g(mu)));
        }

        let count = switches.len();
        big_p[a] = switches.iter().product();

        // prefix[i] = product of switches before i, suffix[i] = after i.
        let mut prefix = vec![1.0; count + 1];
        for i in 0..count {
            prefix[i + 1] = prefix[i] * switches[i];
        }
        let mut suffix = vec![1.0; count + 1];
        for i in (0..count).rev() {
            suffix[i] = suffix[i + 1] * switches[i];
        }

        for (i, &b) in partners.iter().enumerate() {
            let others = prefix[i] * suffix[i + 1];
            if others == 0.0 {
                continue;
            }
            let inverse = inverse_distance(centers, a, b);
            let mu = (r[a] - r[b]) * inverse;
            let g_prime = ssf_g_derivative(mu);
            if g_prime == 0.0 {
                continue;
            }
            let r_ab_hat = unit_between(centers, a, b);

            for c in 0..atoms {
                for alpha in 0..3 {
                    // D r_A = (delta_{c,parent} - delta_{c,A}) r_hat_A
                    let d_ra = (indicator(c, parent) - indicator(c, a)) * r_hat[a][alpha];
                    let d_rb = (indicator(c, parent) - indicator(c, b)) * r_hat[b][alpha];
                    // D R_AB = (delta_{c,A} - delta_{c,B}) R_hat_AB
                    let d_rab = (indicator(c, a) - indicator(c, b)) * r_ab_hat[alpha];
                    // D mu = (D r_A - D r_B)/R_AB - (r_A - r_B)/R_AB^2 D R_AB
                    let d_mu = (d_ra - d_rb) * inverse - (r[a] - r[b]) * inverse * inverse * d_rab;
                    if d_mu == 0.0 {
                        continue;
                    }
                    let d_s = -0.5 * g_prime * d_mu;
                    d_big_p[(a * atoms + c) * 3 + alpha] += d_s * others;
                }
            }
        }
    }

    let normalization: f64 = big_p.iter().sum();
    let mut d_normalization = vec![0.0; atoms * 3];
    for a in 0..atoms {
        for c in 0..atoms {
            for alpha in 0..3 {
                d_normalization[c * 3 + alpha] += d_big_p[(a * atoms + c) * 3 + alpha];
            }
        }
    }

    let mut values = vec![0.0; atoms];
    let mut derivatives = vec![0.0; atoms * atoms * 3];
    if normalization > 0.0 {
        let inverse_normalization = 1.0 / normalization;
        for a in 0..atoms {
            values[a] = big_p[a] * inverse_normalization;
            for c in 0..atoms {
                for alpha in 0..3 {
                    // d p_a = (d P_a Z - P_a d Z) / Z^2
                    derivatives[(a * atoms + c) * 3 + alpha] = (d_big_p
                        [(a * atoms + c) * 3 + alpha]
                        - values[a] * d_normalization[c * 3 + alpha])
                        * inverse_normalization;
                }
            }
        }
    }

    PartitionDerivative {
        atoms,
        values,
        derivatives,
    }
}

#[inline]
fn indicator(left: usize, right: usize) -> f64 {
    if left == right {
        1.0
    } else {
        0.0
    }
}

#[inline]
fn inverse_distance(centers: &[[f64; 3]], a: usize, b: usize) -> f64 {
    let d = [
        centers[a][0] - centers[b][0],
        centers[a][1] - centers[b][1],
        centers[a][2] - centers[b][2],
    ];
    1.0 / (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

#[inline]
fn unit_between(centers: &[[f64; 3]], a: usize, b: usize) -> [f64; 3] {
    let d = [
        centers[a][0] - centers[b][0],
        centers[a][1] - centers[b][1],
        centers[a][2] - centers[b][2],
    ];
    let norm = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    [d[0] / norm, d[1] / norm, d[2] / norm]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrals::nao_engine::grid::partition::SsfPartition;

    #[test]
    fn parent_workspace_matches_full_derivatives_and_reuses_storage() {
        for n in [1, 2, 4, 15, 35] {
            let centers: Vec<_> = (0..n)
                .map(|a| {
                    let x = a as f64;
                    [2.0 * (x * 1.73).cos(), 1.8 * (x * 0.81).sin(), 0.37 * x]
                })
                .collect();
            let mut work = ParentPartitionGradient::new(&centers);
            for sample in 0..90 {
                let t = sample as f64;
                let point = if sample < n {
                    centers[sample]
                } else {
                    [
                        4.0 * (t * 0.17).sin(),
                        3.0 * (t * 0.37).cos(),
                        0.13 * t - 2.0,
                    ]
                };
                for parent in 0..n {
                    let reference = partition_derivative(&centers, point, parent);
                    let actual = work.evaluate(point, parent);
                    for c in 0..n {
                        for axis in 0..3 {
                            assert!(
                                (actual[c][axis] - reference.derivative(parent, c, axis)).abs()
                                    < 3e-12,
                                "n={n} point={point:?} parent={parent} c={c} axis={axis}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn parent_workspace_matches_fd_at_switch_plateaus_and_boundaries() {
        let centers = [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.5, 0.3]];
        let mut work = ParentPartitionGradient::new(&centers);
        for x in [
            -0.99,
            -SSF_A - 1e-8,
            -SSF_A,
            -SSF_A + 1e-8,
            0.0,
            SSF_A - 1e-8,
            SSF_A,
            SSF_A + 1e-8,
            0.99,
        ] {
            let point = [x, 0.0, 0.0];
            for parent in 0..3 {
                let analytic = work.evaluate(point, parent);
                for c in 0..3 {
                    for axis in 0..3 {
                        let h = 1e-6;
                        let fd = (moved_weight(&centers, point, parent, parent, c, axis, h)
                            - moved_weight(&centers, point, parent, parent, c, axis, -h))
                            / (2.0 * h);
                        assert!((analytic[c][axis] - fd).abs() < 2e-8);
                    }
                }
            }
        }
    }

    /// Rebuilds `p_a` at a point that moves rigidly with its parent atom.
    ///
    /// This is the function the analytic derivative claims to differentiate:
    /// displacing atom `c` moves the nuclei *and*, when `c` is the parent,
    /// the observation point with it. Differentiating the partition at a
    /// fixed point would test the wrong function, exactly as the design notes
    /// warn.
    fn moved_weight(
        centers: &[[f64; 3]],
        point: [f64; 3],
        parent: usize,
        a: usize,
        c: usize,
        alpha: usize,
        step: f64,
    ) -> f64 {
        let mut moved: Vec<[f64; 3]> = centers.to_vec();
        moved[c][alpha] += step;
        let mut moved_point = point;
        if c == parent {
            moved_point[alpha] += step;
        }
        let partition = SsfPartition::new(&moved).unwrap();
        partition.weight(a, moved_point)
    }

    #[test]
    fn partition_derivatives_match_central_differences() {
        let centers = [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 2.1],
            [1.7, 0.3, -0.8],
            [-1.4, 1.1, 0.6],
        ];
        // Points chosen inside the switching region, where g' is nonzero and
        // the derivative is not trivially zero.
        let probes = [
            ([0.4, 0.1, 0.9], 0usize),
            ([0.2, -0.3, 1.5], 1),
            ([1.0, 0.2, -0.2], 2),
            ([-0.7, 0.6, 0.3], 3),
        ];
        let step = 1.0e-6;
        let mut worst: f64 = 0.0;
        let mut checked = 0usize;

        for &(point, parent) in &probes {
            let analytic = partition_derivative(&centers, point, parent);
            for a in 0..centers.len() {
                for c in 0..centers.len() {
                    for alpha in 0..3 {
                        let plus = moved_weight(&centers, point, parent, a, c, alpha, step);
                        let minus = moved_weight(&centers, point, parent, a, c, alpha, -step);
                        let numeric = (plus - minus) / (2.0 * step);
                        let difference = (numeric - analytic.derivative(a, c, alpha)).abs();
                        worst = worst.max(difference);
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 0);
        assert!(
            worst < 1.0e-6,
            "worst partition-derivative error {worst:.3e}"
        );
    }

    #[test]
    fn partition_derivatives_sum_to_zero_over_atoms() {
        // The weights sum to one everywhere, so their derivatives must cancel.
        let centers = [[0.0, 0.0, 0.0], [0.0, 0.0, 2.0], [1.5, 0.0, 0.5]];
        let derivative = partition_derivative(&centers, [0.3, 0.2, 0.8], 0);
        for c in 0..centers.len() {
            for alpha in 0..3 {
                let sum: f64 = (0..centers.len())
                    .map(|a| derivative.derivative(a, c, alpha))
                    .sum();
                assert!(
                    sum.abs() < 1.0e-12,
                    "sum {sum:.3e} for atom {c} axis {alpha}"
                );
            }
        }
    }

    #[test]
    fn a_rigid_translation_leaves_every_weight_unchanged() {
        // Moving every nucleus and the point together cannot change p_A.
        let centers = [[0.0, 0.0, 0.0], [0.0, 0.0, 2.0], [1.5, 0.0, 0.5]];
        let derivative = partition_derivative(&centers, [0.3, 0.2, 0.8], 1);
        for a in 0..centers.len() {
            for alpha in 0..3 {
                let sum: f64 = (0..centers.len())
                    .map(|c| derivative.derivative(a, c, alpha))
                    .sum();
                assert!(
                    sum.abs() < 1.0e-12,
                    "translation sum {sum:.3e} for weight {a} axis {alpha}"
                );
            }
        }
    }

    #[test]
    fn a_single_atom_has_no_partition_derivative() {
        let derivative = partition_derivative(&[[0.0, 0.0, 0.0]], [0.5, 0.2, 0.1], 0);
        assert_eq!(derivative.weight(0), 1.0);
        for alpha in 0..3 {
            assert_eq!(derivative.derivative(0, 0, alpha), 0.0);
        }
    }
}
