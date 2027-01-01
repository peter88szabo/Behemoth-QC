//! Common data contract for generalized-gradient (GGA) functionals.
//!
//! This mirrors `LdaFunctional` in every respect except that the local energy
//! density and its potentials also depend on the density gradient. Grid
//! integration calls this interface with the alpha and beta densities and the
//! three independent dot products of their gradients at one point.
//!
//! The three gradient invariants follow the general spin-resolved convention
//! used by Perdew-Burke-Ernzerhof and by the wider GGA literature:
//! ```text
//! sigma_aa = grad(rho_alpha) . grad(rho_alpha)
//! sigma_ab = grad(rho_alpha) . grad(rho_beta)
//! sigma_bb = grad(rho_beta)  . grad(rho_beta)
//! ```
//! Exposing all three, rather than only the restricted total-density
//! invariant, keeps the mathematical interface correct for a future
//! unrestricted driver without any change to a functional's formulas.

use anyhow::Result;

/// Energy density and first derivatives at one integration point.
///
/// All values use atomic units. The energy density is energy per volume, so
/// integrating it directly over real space gives the exchange-correlation
/// energy, exactly as for `LdaOutput`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GgaOutput {
    /// Local exchange-correlation energy per unit volume.
    pub energy_density: f64,
    /// Partial derivative of energy_density with respect to rho_alpha.
    pub potential_alpha: f64,
    /// Partial derivative of energy_density with respect to rho_beta.
    pub potential_beta: f64,
    /// Partial derivative of energy_density with respect to sigma_aa.
    pub potential_sigma_aa: f64,
    /// Partial derivative of energy_density with respect to sigma_ab.
    pub potential_sigma_ab: f64,
    /// Partial derivative of energy_density with respect to sigma_bb.
    pub potential_sigma_bb: f64,
}

/// Restricted second derivatives of a GGA energy density.
///
/// The independent variables are the spin-summed density `rho` and
/// `sigma = grad(rho).grad(rho)`. These are exactly the three scalars returned
/// by LibXC's spin-unpolarized `xc_gga_fxc` interface.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RestrictedGgaKernelOutput {
    /// `d vrho / d rho`.
    pub density_density: f64,
    /// `d vrho / d sigma = d vsigma / d rho`.
    pub density_sigma: f64,
    /// `d vsigma / d sigma`.
    pub sigma_sigma: f64,
}

/// Restricted GGA third derivatives, in the same total-density convention as
/// [`RestrictedGgaKernelOutput`].
///
/// These are the `g^xc` of Furche Eqs. (21) and (24). They are taken from the
/// spin-unpolarized LibXC handle with the total density and the total
/// `sigma = |grad rho|^2`, exactly as the second derivatives are, so a
/// consumer can mix the two without a spin reduction in between.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RestrictedGgaThirdDerivativeOutput {
    /// `d3 f / d rho^3`.
    pub rrr: f64,
    /// `d3 f / d rho^2 d sigma`.
    pub rrs: f64,
    /// `d3 f / d rho d sigma^2`.
    pub rss: f64,
    /// `d3 f / d sigma^3`.
    pub sss: f64,
}

/// Complete spin-polarized GGA second-derivative tensor.
///
/// Density indices are ordered `[alpha, beta]`; gradient-invariant indices are
/// ordered `[sigma_aa, sigma_ab, sigma_bb]`. `density_density` and
/// `sigma_sigma` are symmetric Hessian blocks. `density_sigma[s][p]` is both
/// `d v_rho_s / d sigma_p` and, by Hessian symmetry,
/// `d v_sigma_p / d rho_s`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SpinGgaKernelOutput {
    pub density_density: [[f64; 2]; 2],
    pub density_sigma: [[f64; 3]; 2],
    pub sigma_sigma: [[f64; 3]; 3],
}

impl SpinGgaKernelOutput {
    #[inline]
    pub(crate) fn add(self, other: Self) -> Self {
        let mut result = self;
        for first in 0..2 {
            for second in 0..2 {
                result.density_density[first][second] += other.density_density[first][second];
            }
            for sigma in 0..3 {
                result.density_sigma[first][sigma] += other.density_sigma[first][sigma];
            }
        }
        for first in 0..3 {
            for second in 0..3 {
                result.sigma_sigma[first][second] += other.sigma_sigma[first][second];
            }
        }
        result
    }

    #[inline]
    pub(crate) fn scale(self, factor: f64) -> Self {
        let mut result = self;
        for row in &mut result.density_density {
            for value in row {
                *value *= factor;
            }
        }
        for row in &mut result.density_sigma {
            for value in row {
                *value *= factor;
            }
        }
        for row in &mut result.sigma_sigma {
            for value in row {
                *value *= factor;
            }
        }
        result
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.density_density
            .iter()
            .flatten()
            .chain(self.density_sigma.iter().flatten())
            .chain(self.sigma_sigma.iter().flatten())
            .all(|value| value.is_finite())
    }
}

impl RestrictedGgaThirdDerivativeOutput {
    /// Sums two contributions, for a method assembled from separate exchange
    /// and correlation functionals.
    #[inline]
    pub(crate) fn add(self, other: Self) -> Self {
        Self {
            rrr: self.rrr + other.rrr,
            rrs: self.rrs + other.rrs,
            rss: self.rss + other.rss,
            sss: self.sss + other.sss,
        }
    }
}

/// Complete spin-polarized GGA third-derivative tensor.
///
/// The four arrays are stored exactly as LibXC packs them. Rearranging them on
/// the way in would only move the place where an ordering mistake happens, so
/// instead the ordering is expressed once, here, in the accessors -- and those
/// accessors are what the tests check against numerical derivatives of the
/// kernel.
///
/// Density indices are `0 = alpha`, `1 = beta`. Sigma indices are
/// `0 = sigma_aa`, `1 = sigma_ab`, `2 = sigma_bb`. Every accessor is symmetric
/// under exchanging indices of the same kind, because the underlying third
/// derivative is.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SpinGgaThirdDerivativeOutput {
    /// `v3rho3`, ordered `aaa, aab, abb, bbb`.
    pub rho3: [f64; 4],
    /// `v3rho2sigma`, the symmetric density pair `(aa, ab, bb)` outermost.
    pub rho2_sigma: [f64; 9],
    /// `v3rhosigma2`, the density index outermost, six symmetric sigma pairs.
    pub rho_sigma2: [f64; 12],
    /// `v3sigma3`, the ten sorted sigma triples.
    pub sigma3: [f64; 10],
}

/// The position of a symmetric sigma pair in LibXC's six-element packing,
/// which runs `aa-aa, aa-ab, aa-bb, ab-ab, ab-bb, bb-bb`.
const SIGMA_PAIR: [[usize; 3]; 3] = [[0, 1, 2], [1, 3, 4], [2, 4, 5]];

impl SpinGgaThirdDerivativeOutput {
    /// `d3 f / d rho_a d rho_b d rho_c`.
    ///
    /// Only the number of beta indices matters, which is precisely why
    /// `v3rho3` has four entries and not eight.
    #[inline]
    pub fn rho_rho_rho(&self, first: usize, second: usize, third: usize) -> f64 {
        self.rho3[first + second + third]
    }

    /// `d3 f / d rho_first d rho_second d sigma_p`.
    #[inline]
    pub fn rho_rho_sigma(&self, first: usize, second: usize, sigma: usize) -> f64 {
        self.rho2_sigma[3 * (first + second) + sigma]
    }

    /// `d3 f / d rho_spin d sigma_p d sigma_q`.
    #[inline]
    pub fn rho_sigma_sigma(&self, spin: usize, first: usize, second: usize) -> f64 {
        self.rho_sigma2[6 * spin + SIGMA_PAIR[first][second]]
    }

    /// `d3 f / d sigma_p d sigma_q d sigma_r`.
    #[inline]
    pub fn sigma_sigma_sigma(&self, first: usize, second: usize, third: usize) -> f64 {
        let mut sorted = [first, second, third];
        sorted.sort_unstable();
        // The ten sorted triples in lexicographic order, which is how LibXC
        // enumerates them.
        let index = match sorted {
            [0, 0, 0] => 0,
            [0, 0, 1] => 1,
            [0, 0, 2] => 2,
            [0, 1, 1] => 3,
            [0, 1, 2] => 4,
            [0, 2, 2] => 5,
            [1, 1, 1] => 6,
            [1, 1, 2] => 7,
            [1, 2, 2] => 8,
            [2, 2, 2] => 9,
            _ => unreachable!("sigma indices are 0, 1 or 2"),
        };
        self.sigma3[index]
    }

    #[inline]
    pub(crate) fn add(self, other: Self) -> Self {
        let mut result = self;
        for (value, addend) in result.rho3.iter_mut().zip(other.rho3) {
            *value += addend;
        }
        for (value, addend) in result.rho2_sigma.iter_mut().zip(other.rho2_sigma) {
            *value += addend;
        }
        for (value, addend) in result.rho_sigma2.iter_mut().zip(other.rho_sigma2) {
            *value += addend;
        }
        for (value, addend) in result.sigma3.iter_mut().zip(other.sigma3) {
            *value += addend;
        }
        result
    }

    #[inline]
    pub(crate) fn scale(self, factor: f64) -> Self {
        let mut result = self;
        for value in result
            .rho3
            .iter_mut()
            .chain(result.rho2_sigma.iter_mut())
            .chain(result.rho_sigma2.iter_mut())
            .chain(result.sigma3.iter_mut())
        {
            *value *= factor;
        }
        result
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.rho3
            .iter()
            .chain(self.rho2_sigma.iter())
            .chain(self.rho_sigma2.iter())
            .chain(self.sigma3.iter())
            .all(|value| value.is_finite())
    }
}

impl RestrictedGgaKernelOutput {
    #[inline]
    pub(crate) fn add(self, other: Self) -> Self {
        Self {
            density_density: self.density_density + other.density_density,
            density_sigma: self.density_sigma + other.density_sigma,
            sigma_sigma: self.sigma_sigma + other.sigma_sigma,
        }
    }

    #[inline]
    pub(crate) fn scale(self, factor: f64) -> Self {
        Self {
            density_density: factor * self.density_density,
            density_sigma: factor * self.density_sigma,
            sigma_sigma: factor * self.sigma_sigma,
        }
    }
}

impl GgaOutput {
    /// Adds two independent functional contributions at the same density and
    /// gradient point. Composite functionals use this to combine exchange and
    /// correlation without allocating temporary batch arrays.
    #[inline]
    pub(crate) fn add(self, other: Self) -> Self {
        Self {
            energy_density: self.energy_density + other.energy_density,
            potential_alpha: self.potential_alpha + other.potential_alpha,
            potential_beta: self.potential_beta + other.potential_beta,
            potential_sigma_aa: self.potential_sigma_aa + other.potential_sigma_aa,
            potential_sigma_ab: self.potential_sigma_ab + other.potential_sigma_ab,
            potential_sigma_bb: self.potential_sigma_bb + other.potential_sigma_bb,
        }
    }

    /// Scales every field by a constant factor.
    ///
    /// Composite functionals that mix an exchange piece and a correlation
    /// piece at different weights (for example PBEh-3c's `(1-a_x) E_x + E_c`)
    /// use this together with `add` instead of allocating a second output.
    #[inline]
    pub(crate) fn scale(self, factor: f64) -> Self {
        Self {
            energy_density: self.energy_density * factor,
            potential_alpha: self.potential_alpha * factor,
            potential_beta: self.potential_beta * factor,
            potential_sigma_aa: self.potential_sigma_aa * factor,
            potential_sigma_ab: self.potential_sigma_ab * factor,
            potential_sigma_bb: self.potential_sigma_bb * factor,
        }
    }

    /// Returns the density potential for a restricted spin-summed density
    /// variation.
    ///
    /// Identical in meaning to `LdaOutput::restricted_potential`: a restricted
    /// density change is divided equally between the alpha and beta channels.
    #[inline]
    pub fn restricted_potential(self) -> f64 {
        0.5 * (self.potential_alpha + self.potential_beta)
    }

    /// Returns the gradient potential conjugate to the total-density gradient
    /// invariant sigma_total = grad(rho) . grad(rho), for a restricted
    /// density variation.
    ///
    /// A restricted variation splits equally into the alpha and beta
    /// channels, so grad(rho_alpha) = grad(rho_beta) = grad(rho)/2 exactly.
    /// Propagating a variation of the total density through
    /// sigma_aa = sigma_ab = sigma_bb = sigma_total/4 and collecting every
    /// contribution gives one-quarter of the sum of the three spin
    /// potentials. This is the same normalization used by restricted DFT
    /// codes that report one combined vsigma for a spin-unpolarized density.
    #[inline]
    pub fn restricted_sigma_potential(self) -> f64 {
        0.25 * (self.potential_sigma_aa + self.potential_sigma_ab + self.potential_sigma_bb)
    }
}

/// Mathematical interface implemented by a generalized-gradient functional.
///
/// Implementations are immutable and thread-safe, exactly like
/// `LdaFunctional`, so molecular integration can share one functional value
/// across deterministic Rayon workers.
pub trait GgaFunctional: Clone + Send + Sync {
    /// Short unambiguous method label used in calculation output.
    fn name(&self) -> &'static str;

    /// Extra parameters needed to identify this kernel when reusing an SCF
    /// result for a gradient. The concrete type and `name()` are checked
    /// separately. Supply stable parameter names and exact values, e.g.
    /// `omega.to_bits()` for an inverse-bohr range. Use `Some(Vec::new())`
    /// if the type and name identify all settings. A stateful kernel with
    /// no declared identity remains available to combined SCF and gradient
    /// drivers, which have the original functional.
    fn gradient_parameters(&self) -> Option<Vec<(&'static str, u64)>> {
        (std::mem::size_of::<Self>() == 0).then(Vec::new)
    }

    /// Evaluates the energy density and every spin and gradient potential at
    /// one grid point.
    ///
    /// rho_alpha and rho_beta are nonnegative electron densities in inverse
    /// bohr cubed. sigma_aa, sigma_ab, and sigma_bb are the corresponding
    /// gradient dot products in inverse bohr to the eighth power. The
    /// returned potentials and energy_density use the same units as
    /// `LdaOutput`.
    fn evaluate(
        &self,
        rho_alpha: f64,
        rho_beta: f64,
        sigma_aa: f64,
        sigma_ab: f64,
        sigma_bb: f64,
    ) -> GgaOutput;

    /// Evaluates a spin-unpolarized point from its spin-summed density and
    /// the squared magnitude of its total-density gradient.
    ///
    /// The default divides the density and the gradient invariant exactly as
    /// a closed-shell state requires: rho_alpha = rho_beta = rho/2, and
    /// because grad(rho_alpha) = grad(rho_beta) = grad(rho)/2 exactly, every
    /// one of the three spin-resolved invariants equals sigma_total/4. This
    /// default remains valid for every spin-resolved implementation. A
    /// composite restricted functional may override it to skip a spin
    /// interpolation whose weight is identically zero at zero polarization.
    #[inline]
    fn evaluate_restricted(&self, density: f64, sigma_total: f64) -> GgaOutput {
        self.evaluate(
            0.5 * density,
            0.5 * density,
            0.25 * sigma_total,
            0.25 * sigma_total,
            0.25 * sigma_total,
        )
    }

    /// Evaluates equal-length density and gradient slices into caller-owned
    /// output storage. The default loop avoids allocation and gives every
    /// functional a correct batch path.
    #[allow(clippy::too_many_arguments)]
    fn evaluate_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        output: &mut [GgaOutput],
    ) {
        assert_eq!(rho_alpha.len(), rho_beta.len());
        assert_eq!(rho_alpha.len(), sigma_aa.len());
        assert_eq!(rho_alpha.len(), sigma_ab.len());
        assert_eq!(rho_alpha.len(), sigma_bb.len());
        assert_eq!(rho_alpha.len(), output.len());
        for point in 0..output.len() {
            output[point] = self.evaluate(
                rho_alpha[point],
                rho_beta[point],
                sigma_aa[point],
                sigma_ab[point],
                sigma_bb[point],
            );
        }
    }

    /// Evaluates a batch of spin-unpolarized, spin-summed densities and
    /// total-density gradient invariants.
    fn evaluate_restricted_batch(
        &self,
        density: &[f64],
        sigma_total: &[f64],
        output: &mut [GgaOutput],
    ) {
        assert_eq!(density.len(), sigma_total.len());
        assert_eq!(density.len(), output.len());
        for point in 0..output.len() {
            output[point] = self.evaluate_restricted(density[point], sigma_total[point]);
        }
    }
}

/// Analytical second-derivative extension used by restricted GGA response.
///
/// Keeping this separate from [`GgaFunctional`] lets every existing
/// ground-state functional remain usable without pretending that it supplies
/// a reliable analytical `fxc` kernel.
pub trait GgaKernelFunctional: GgaFunctional {
    /// Evaluates the complete polarized GGA Hessian for a batch of points.
    #[allow(clippy::too_many_arguments)]
    fn evaluate_spin_kernel_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        output: &mut [SpinGgaKernelOutput],
    ) -> Result<()>;

    fn evaluate_restricted_kernel(
        &self,
        density: f64,
        sigma_total: f64,
    ) -> Result<RestrictedGgaKernelOutput> {
        let mut output = [RestrictedGgaKernelOutput::default()];
        self.evaluate_restricted_kernel_batch(&[density], &[sigma_total], &mut output)?;
        Ok(output[0])
    }

    fn evaluate_restricted_kernel_batch(
        &self,
        density: &[f64],
        sigma_total: &[f64],
        output: &mut [RestrictedGgaKernelOutput],
    ) -> Result<()>;
}

/// A GGA functional that also supplies analytic third derivatives.
///
/// Separate from [`GgaKernelFunctional`] because excitation *energies* need
/// only the kernel, while an excited-state *gradient* needs `g^xc` as well,
/// and not every functional LibXC exposes provides one.
pub trait GgaThirdDerivativeFunctional: GgaKernelFunctional {
    /// True when the functional provides analytic third derivatives.
    fn supports_third_derivatives(&self) -> bool;

    fn evaluate_restricted_third_derivative_batch(
        &self,
        density: &[f64],
        sigma_total: &[f64],
        output: &mut [RestrictedGgaThirdDerivativeOutput],
    ) -> Result<()>;

    /// The complete polarized third-derivative tensor for a batch of points.
    ///
    /// Needed by open-shell excited-state gradients, where the transition
    /// density has two independent spin blocks and the unpolarized handle no
    /// longer suffices.
    #[allow(clippy::too_many_arguments)]
    fn evaluate_spin_third_derivative_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        output: &mut [SpinGgaThirdDerivativeOutput],
    ) -> Result<()>;
}
