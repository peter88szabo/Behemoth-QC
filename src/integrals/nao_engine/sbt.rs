//! Radial spherical-Bessel transforms on a shared momentum mesh.
//!
//! A function of the form `f(r) = f_L(r) Y_LM(r_hat)` has a three-dimensional
//! Fourier transform of the *same* angular form, with only the radial part
//! transformed:
//!
//! ```text
//! f_L~(k) = int_0^inf f_L(r) j_L(k r) r^2 dr.
//! ```
//!
//! This is the whole reason two-centre integrals of atom-centered functions
//! need no molecular grid. The Coulomb kernel is diagonal in momentum space
//! (`4 pi / k^2`), so a Coulomb integral -- six-dimensional in real space --
//! becomes three-dimensional in momentum space, and because both factors carry
//! spherical harmonics the angular part collapses analytically into Gaunt
//! coefficients. What survives is a single one-dimensional integral over `k`.
//!
//! Note the weight bookkeeping, which is what makes the Coulomb case so clean.
//! With `d^3k = k^2 dk dOmega`, the `k^2` cancels the kernel's `1/k^2`:
//!
//! | integral  | weight in the k integrand |
//! |-----------|---------------------------|
//! | overlap   | `k^2`                     |
//! | kinetic   | `k^4`                     |
//! | Coulomb   | `k^0`                     |
//!
//! so the same machinery serves all three with one exponent changed.
//!
//! The transform is evaluated by Gauss-Legendre quadrature on a momentum mesh
//! shared by every species and every integral, so that every downstream
//! integral is a dot product of same-length aligned vectors. `k` here is an
//! ordinary radial integration variable of free space: there is no lattice, no
//! Brillouin zone, and nothing about this is restricted to periodic systems.
//!
//! # References
//!
//! * J. D. Talman, *Numerical Fourier and Bessel transforms in logarithmic
//!   variables*, J. Comput. Phys. **29**, 35 (1978). Gives the logarithmic-grid
//!   FFT algorithm for these transforms; the direct Gauss-Legendre quadrature
//!   used here is the simpler route and is adequate because the transform is
//!   computed once per radial function, not per atom pair.
//! * X. Ren et al., New J. Phys. **14**, 053020 (2012), and A. C. Ihrig et al.,
//!   New J. Phys. **17**, 093020 (2015), for the use of these transforms to
//!   build resolution-of-identity quantities with numeric atom-centered
//!   orbitals.

use anyhow::{bail, Result};

use super::bessel::{spherical_bessel_into, MAX_ORDER};
use super::grid::radial_rules::gauss_legendre_unit_interval;

/// A momentum mesh shared by every transform in a calculation.
///
/// Sharing one mesh is not a convenience: it is what makes every two-centre
/// integral a dot product between vectors that are already aligned, with no
/// interpolation between differently-sampled functions.
#[derive(Clone, Debug)]
pub struct MomentumMesh {
    nodes: Vec<f64>,
    weights: Vec<f64>,
}

impl MomentumMesh {
    /// Gauss-Legendre mesh on `[k_min, k_max]`.
    ///
    /// `k_max` sets the sharpest radial feature representable; production NAO
    /// codes use around 60 inverse bohr, corresponding to a plane-wave cutoff
    /// of a few thousand rydberg. `k_min` stays slightly above zero because the
    /// Coulomb-weighted integrand is finite but the transform's small-`k`
    /// behaviour is best sampled away from the exact origin.
    pub fn new(k_min: f64, k_max: f64, count: usize) -> Result<Self> {
        if !(k_max > k_min) || !(k_min >= 0.0) {
            bail!("momentum mesh needs 0 <= k_min < k_max");
        }
        if count < 8 {
            bail!("momentum mesh needs at least eight nodes");
        }
        let span = k_max - k_min;
        let mut nodes = Vec::with_capacity(count);
        let mut weights = Vec::with_capacity(count);
        for (position, weight) in gauss_legendre_unit_interval(count) {
            nodes.push(k_min + span * position);
            weights.push(span * weight);
        }
        Ok(Self { nodes, weights })
    }

    /// The default production mesh.
    pub fn production() -> Self {
        Self::new(1.0e-6, 60.0, 300).expect("valid default momentum mesh")
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    #[inline]
    pub fn nodes(&self) -> &[f64] {
        &self.nodes
    }

    #[inline]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }
}

/// A radial quadrature for the `r` integral of the transform.
#[derive(Clone, Debug)]
pub struct RadialQuadrature {
    nodes: Vec<f64>,
    /// Weight with the `r^2` volume factor already folded in.
    weights_with_volume: Vec<f64>,
}

impl RadialQuadrature {
    /// Gauss-Legendre nodes on `[0, r_cut]`, with `r^2 w` pre-fused.
    ///
    /// Fusing the volume factor into the weight once means the transform's
    /// inner loop is a bare three-factor product with no per-point arithmetic
    /// beyond the Bessel value.
    pub fn new(r_cut: f64, count: usize) -> Result<Self> {
        if !(r_cut > 0.0) {
            bail!("radial quadrature needs a positive cutoff");
        }
        if count < 8 {
            bail!("radial quadrature needs at least eight nodes");
        }
        let mut nodes = Vec::with_capacity(count);
        let mut weights_with_volume = Vec::with_capacity(count);
        for (position, weight) in gauss_legendre_unit_interval(count) {
            let r = r_cut * position;
            nodes.push(r);
            weights_with_volume.push(r_cut * weight * r * r);
        }
        Ok(Self {
            nodes,
            weights_with_volume,
        })
    }

    #[inline]
    pub fn nodes(&self) -> &[f64] {
        &self.nodes
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
}

/// Reusable spherical-Bessel transform kernel for one `(L, r_cut)` channel.
///
/// Constructing the Bessel matrix is substantially more expensive than
/// applying it. RI-LVL creates many orbital-times-auxiliary radial products
/// on the same orbital shell, so the matrix is built once and applied to all
/// of them, matching the batched-transform structure of production NAO codes.
#[derive(Clone, Debug)]
pub struct RadialTransformPlan {
    angular_momentum: usize,
    quadrature: RadialQuadrature,
    momentum_count: usize,
    /// Row-major `(momentum, radial-node)`, with radial volume weights fused.
    kernel: Vec<f64>,
}

impl RadialTransformPlan {
    pub fn new(
        angular_momentum: usize,
        r_cut: f64,
        radial_points: usize,
        mesh: &MomentumMesh,
    ) -> Result<Self> {
        if angular_momentum > MAX_ORDER {
            bail!("angular momentum {angular_momentum} exceeds the Bessel ceiling {MAX_ORDER}");
        }
        let quadrature = RadialQuadrature::new(r_cut, radial_points)?;
        let mut kernel = vec![0.0; mesh.len() * radial_points];
        let mut bessel = vec![0.0; angular_momentum + 1];
        for (momentum, &k) in mesh.nodes().iter().enumerate() {
            let row = momentum * radial_points;
            for (radial, &r) in quadrature.nodes.iter().enumerate() {
                spherical_bessel_into(k * r, angular_momentum, &mut bessel);
                kernel[row + radial] =
                    quadrature.weights_with_volume[radial] * bessel[angular_momentum];
            }
        }
        Ok(Self {
            angular_momentum,
            quadrature,
            momentum_count: mesh.len(),
            kernel,
        })
    }

    #[inline]
    pub fn angular_momentum(&self) -> usize {
        self.angular_momentum
    }

    #[inline]
    pub fn radial_nodes(&self) -> &[f64] {
        self.quadrature.nodes()
    }

    pub fn apply(&self, radial_values: &[f64]) -> Result<Vec<f64>> {
        let radial_count = self.quadrature.len();
        if radial_values.len() != radial_count {
            bail!(
                "{} radial samples for a {radial_count}-node transform plan",
                radial_values.len()
            );
        }
        let mut transformed = vec![0.0; self.momentum_count];
        for (momentum, target) in transformed.iter_mut().enumerate() {
            let row = &self.kernel[momentum * radial_count..(momentum + 1) * radial_count];
            *target = row
                .iter()
                .zip(radial_values)
                .map(|(kernel, value)| kernel * value)
                .sum();
        }
        Ok(transformed)
    }
}

/// Transforms one radial function, sampled on the quadrature's own nodes.
///
/// `radial_values[i]` must be `f_L(r_i)` for `r_i = quadrature.nodes()[i]`.
/// Returns `f_L~(k)` on every node of `mesh`.
pub fn transform_radial(
    angular_momentum: usize,
    radial_values: &[f64],
    quadrature: &RadialQuadrature,
    mesh: &MomentumMesh,
) -> Result<Vec<f64>> {
    if angular_momentum > MAX_ORDER {
        bail!("angular momentum {angular_momentum} exceeds the Bessel ceiling {MAX_ORDER}");
    }
    if radial_values.len() != quadrature.len() {
        bail!(
            "{} radial samples for a {}-node quadrature",
            radial_values.len(),
            quadrature.len()
        );
    }

    let mut transformed = vec![0.0; mesh.len()];
    let mut bessel = vec![0.0; angular_momentum + 1];
    for (index, &k) in mesh.nodes().iter().enumerate() {
        let mut total = 0.0;
        for (point, &r) in quadrature.nodes().iter().enumerate() {
            let value = radial_values[point];
            if value == 0.0 {
                continue;
            }
            spherical_bessel_into(k * r, angular_momentum, &mut bessel);
            total += quadrature.weights_with_volume[point] * value * bessel[angular_momentum];
        }
        transformed[index] = total;
    }
    Ok(transformed)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Closed form for the family `f_L(r) = r^L exp(-a r^2)`:
    ///
    /// ```text
    /// int_0^inf f_L(r) j_L(k r) r^2 dr
    ///     = sqrt(pi) k^L exp(-k^2/(4a)) / (2^(L+2) a^(L+3/2)).
    /// ```
    ///
    /// Verified against numerical quadrature to machine precision for
    /// L = 0..3 before being used as a reference here. Note the function must
    /// carry the `r^L` factor: pairing the `L = 1` formula with a plain
    /// Gaussian is a different integral entirely.
    fn gaussian_family_transform(angular_momentum: usize, a: f64, k: f64) -> f64 {
        let l = angular_momentum as i32;
        std::f64::consts::PI.sqrt() * k.powi(l) * (-k * k / (4.0 * a)).exp()
            / (2.0_f64.powi(l + 2) * a.powf(angular_momentum as f64 + 1.5))
    }

    #[test]
    fn transforms_a_gaussian_family_to_its_closed_form() {
        // Gaussians are the cleanest available check: smooth, so any error is
        // the quadrature's, and with a closed form at every L.
        let a = 0.9_f64;
        // Six e-folding lengths puts the truncated tail far below the
        // quadrature error, so the finite cutoff is not what is measured.
        let r_cut = 6.0 / a.sqrt();
        let quadrature = RadialQuadrature::new(r_cut, 400).unwrap();
        let mesh = MomentumMesh::new(0.05, 12.0, 60).unwrap();

        for angular_momentum in 0..=3usize {
            let values: Vec<f64> = quadrature
                .nodes()
                .iter()
                .map(|&r| r.powi(angular_momentum as i32) * (-a * r * r).exp())
                .collect();
            let transformed =
                transform_radial(angular_momentum, &values, &quadrature, &mesh).unwrap();

            // The transform decays over many orders across this momentum
            // range, so relative error at the far end would compare round-off
            // against a number that has effectively underflowed. Absolute
            // error scaled to the function's own peak is the meaningful test.
            let peak = mesh
                .nodes()
                .iter()
                .map(|&k| gaussian_family_transform(angular_momentum, a, k).abs())
                .fold(0.0_f64, f64::max);
            let mut worst: f64 = 0.0;
            for (index, &k) in mesh.nodes().iter().enumerate() {
                let expected = gaussian_family_transform(angular_momentum, a, k);
                worst = worst.max((transformed[index] - expected).abs() / peak);
            }
            assert!(
                worst < 1.0e-10,
                "L={angular_momentum}: worst error {worst:.3e} against a peak of {peak:.3e}"
            );
        }
    }

    #[test]
    fn the_transform_is_linear() {
        // Linearity is exact for any quadrature, so a failure here is a
        // bookkeeping bug rather than an accuracy question.
        let quadrature = RadialQuadrature::new(8.0, 200).unwrap();
        let mesh = MomentumMesh::new(0.1, 10.0, 40).unwrap();
        let first: Vec<f64> = quadrature
            .nodes()
            .iter()
            .map(|&r| (-0.7 * r * r).exp())
            .collect();
        let second: Vec<f64> = quadrature
            .nodes()
            .iter()
            .map(|&r| r * (-1.3 * r).exp())
            .collect();
        let combined: Vec<f64> = first
            .iter()
            .zip(&second)
            .map(|(a, b)| 2.0 * a - 3.0 * b)
            .collect();

        let transformed_first = transform_radial(0, &first, &quadrature, &mesh).unwrap();
        let transformed_second = transform_radial(0, &second, &quadrature, &mesh).unwrap();
        let transformed_combined = transform_radial(0, &combined, &quadrature, &mesh).unwrap();
        for index in 0..mesh.len() {
            let expected = 2.0 * transformed_first[index] - 3.0 * transformed_second[index];
            assert!(
                (transformed_combined[index] - expected).abs() < 1.0e-12,
                "linearity broken at node {index}"
            );
        }
    }

    #[test]
    fn the_zero_momentum_limit_is_the_plain_moment() {
        // j_0(0) = 1, so f~(k -> 0) is the integral of f r^2 dr.
        let quadrature = RadialQuadrature::new(10.0, 300).unwrap();
        let mesh = MomentumMesh::new(1.0e-8, 1.0e-7, 8).unwrap();
        let values: Vec<f64> = quadrature
            .nodes()
            .iter()
            .map(|&r| (-1.1 * r * r).exp())
            .collect();
        let transformed = transform_radial(0, &values, &quadrature, &mesh).unwrap();
        let moment: f64 = quadrature
            .nodes()
            .iter()
            .enumerate()
            .map(|(index, _)| quadrature.weights_with_volume[index] * values[index])
            .sum();
        for value in transformed {
            assert!(
                (value - moment).abs() / moment.abs() < 1.0e-10,
                "zero-momentum limit {value} versus moment {moment}"
            );
        }
    }

    #[test]
    fn rejects_inconsistent_input() {
        let quadrature = RadialQuadrature::new(5.0, 32).unwrap();
        let mesh = MomentumMesh::new(0.1, 5.0, 16).unwrap();
        assert!(transform_radial(0, &[1.0, 2.0], &quadrature, &mesh).is_err());
        assert!(transform_radial(MAX_ORDER + 1, &vec![0.0; 32], &quadrature, &mesh).is_err());
        assert!(MomentumMesh::new(5.0, 1.0, 32).is_err());
        assert!(RadialQuadrature::new(-1.0, 32).is_err());
    }
}
