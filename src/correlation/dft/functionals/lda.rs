//! Common data contract for local spin-density functionals.
//!
//! Grid integration calls this interface with alpha and beta electron
//! densities at one point. Implementations return the local energy per volume
//! and the two functional derivatives needed to assemble a Kohn-Sham matrix.

use anyhow::Result;

/// Energy density and first density derivatives at one integration point.
///
/// All values use atomic units. The energy density is energy per volume, not
/// energy per electron. Integrating energy_density directly over real space
/// therefore gives the exchange-correlation energy.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LdaOutput {
    /// Local exchange-correlation energy per unit volume.
    pub energy_density: f64,
    /// Partial derivative of energy_density with respect to rho_alpha.
    pub potential_alpha: f64,
    /// Partial derivative of energy_density with respect to rho_beta.
    pub potential_beta: f64,
}

impl LdaOutput {
    /// Adds two independent functional contributions at the same density.
    ///
    /// Composite functionals use this operation to combine exchange and
    /// correlation without allocating temporary batch arrays.
    #[inline]
    pub(crate) fn add(self, other: Self) -> Self {
        Self {
            energy_density: self.energy_density + other.energy_density,
            potential_alpha: self.potential_alpha + other.potential_alpha,
            potential_beta: self.potential_beta + other.potential_beta,
        }
    }

    /// Returns the potential for a restricted spin-summed density variation.
    ///
    /// A restricted density change is divided equally between alpha and beta
    /// channels. Its derivative is consequently the average of the two spin
    /// potentials. They are equal for an exactly closed-shell density, but the
    /// average states the convention explicitly.
    #[inline]
    pub fn restricted_potential(self) -> f64 {
        0.5 * (self.potential_alpha + self.potential_beta)
    }
}

/// Spin-resolved second density derivatives of an LDA energy density.
///
/// LibXC calls this packed three-component quantity `v2rho2`. It is the local
/// adiabatic XC kernel needed by linear response: `f_{sigma,tau} =
/// d v_sigma / d rho_tau`. Equality of the two alpha-beta mixed derivatives
/// follows from the symmetry of a second derivative.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LdaKernelOutput {
    pub alpha_alpha: f64,
    pub alpha_beta: f64,
    pub beta_beta: f64,
}

/// Closed-shell spin adaptation of the local LDA response kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LdaKernelChannel {
    /// In-phase alpha/beta density response used by singlet TDDFT.
    Density,
    /// Out-of-phase alpha/beta spin response used by triplet TDDFT.
    Spin,
}

impl LdaKernelOutput {
    #[inline]
    pub(crate) fn add(self, other: Self) -> Self {
        Self {
            alpha_alpha: self.alpha_alpha + other.alpha_alpha,
            alpha_beta: self.alpha_beta + other.alpha_beta,
            beta_beta: self.beta_beta + other.beta_beta,
        }
    }

    /// Derivative of Behemoth's restricted potential with respect to the
    /// spin-summed density along the closed-shell path rho_a=rho_b=rho/2.
    ///
    /// Since `v_restricted=(v_a+v_b)/2`, the chain rule gives
    /// `(f_aa + 2 f_ab + f_bb)/4`.
    #[inline]
    pub fn restricted_kernel(self) -> f64 {
        0.25 * (self.alpha_alpha + 2.0 * self.alpha_beta + self.beta_beta)
    }

    /// Closed-shell spin-difference counterpart of [`Self::restricted_kernel`].
    ///
    /// At an unpolarized density spin symmetry gives `f_aa=f_bb`, so this is
    /// `(f_aa-f_ab)/2`. Contracting it with the symmetric spatial transition
    /// density, which contains a factor of two, gives the conventional triplet
    /// TDDFT kernel `f_aa-f_ab`.
    #[inline]
    pub fn restricted_spin_kernel(self) -> f64 {
        0.25 * (self.alpha_alpha - 2.0 * self.alpha_beta + self.beta_beta)
    }

    #[inline]
    pub fn closed_shell_kernel(self, channel: LdaKernelChannel) -> f64 {
        match channel {
            LdaKernelChannel::Density => self.restricted_kernel(),
            LdaKernelChannel::Spin => self.restricted_spin_kernel(),
        }
    }
}

/// LDA third derivatives with respect to the spin densities.
///
/// The LDA counterpart of the GGA third-derivative tensors, and far smaller:
/// with no gradient invariants there is only one family, LibXC's `v3rho3`,
/// and only four independent components. They are stored exactly as LibXC
/// orders them and the ordering is expressed once, in the accessors.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LdaThirdDerivativeOutput {
    /// `v3rho3`, ordered `aaa, aab, abb, bbb`.
    pub rho3: [f64; 4],
}

impl LdaThirdDerivativeOutput {
    /// `d3 f / d rho_s d rho_t d rho_u`, with `0 = alpha` and `1 = beta`.
    ///
    /// Only the *number* of beta indices matters, which is exactly why there
    /// are four components and not eight, and why the index is their sum.
    #[inline]
    pub fn rho_rho_rho(&self, first: usize, second: usize, third: usize) -> f64 {
        self.rho3[first + second + third]
    }

    /// Closed-shell reduction: `d2 v_restricted / d rho2` along
    /// `rho_a = rho_b = rho/2`.
    ///
    /// The third-derivative counterpart of
    /// [`LdaKernelOutput::restricted_kernel`], and written the same way it is
    /// derived. Behemoth's restricted potential is `(v_a + v_b)/2` and each
    /// `d rho_s / d rho` is `1/2`, so differentiating three times gives
    /// `(1/2)^3` times the sum over every spin combination. Writing the sum
    /// out rather than collapsing it to `(aaa + 3 aab + 3 abb + bbb)/8` keeps
    /// it obviously the same object the accessor describes.
    #[inline]
    pub fn restricted(self) -> f64 {
        let mut total = 0.0;
        for first in 0..2 {
            for second in 0..2 {
                for third in 0..2 {
                    total += self.rho_rho_rho(first, second, third);
                }
            }
        }
        0.125 * total
    }

    #[inline]
    pub(crate) fn add(self, other: Self) -> Self {
        let mut result = self;
        for (value, addend) in result.rho3.iter_mut().zip(other.rho3) {
            *value += addend;
        }
        result
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.rho3.iter().all(|value| value.is_finite())
    }
}

/// An LDA that also supplies analytic third derivatives.
///
/// Separate from [`LdaKernelFunctional`] for the same reason the GGA traits
/// are separated: excitation *energies* need only the kernel, an excited-state
/// *gradient* needs `g^xc` as well, and not every LibXC functional provides
/// one.
pub trait LdaThirdDerivativeFunctional: LdaKernelFunctional {
    /// True when the functional provides analytic third derivatives.
    fn supports_third_derivatives(&self) -> bool;

    /// The spin-resolved third derivatives for a batch of points.
    fn evaluate_third_derivative_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        output: &mut [LdaThirdDerivativeOutput],
    ) -> Result<()>;

    /// The closed-shell scalar third derivative from total densities.
    ///
    /// Routed through the polarized evaluation at `rho_a = rho_b = rho/2`,
    /// exactly as [`LdaKernelFunctional::evaluate_closed_shell_kernel_batch`]
    /// is, so that there is one code path and one place a reduction can be
    /// wrong.
    fn evaluate_restricted_third_derivative_batch(
        &self,
        density: &[f64],
        output: &mut [f64],
    ) -> Result<()> {
        assert_eq!(density.len(), output.len());
        let spin_density = density.iter().map(|rho| 0.5 * rho).collect::<Vec<_>>();
        let mut third = vec![LdaThirdDerivativeOutput::default(); density.len()];
        self.evaluate_third_derivative_batch(&spin_density, &spin_density, &mut third)?;
        for (value, entry) in output.iter_mut().zip(third) {
            *value = entry.restricted();
        }
        Ok(())
    }
}

/// Mathematical interface implemented by a local density functional.
///
/// Implementations are immutable and thread-safe. Molecular integration can
/// therefore share one functional value across deterministic Rayon workers.
pub trait LdaFunctional: Clone + Send + Sync {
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

    /// Evaluates the energy density and spin potentials at one grid point.
    ///
    /// rho_alpha and rho_beta are nonnegative electron densities in inverse
    /// bohr cubed. The returned potentials are Hartree and energy_density is
    /// Hartree per bohr cubed.
    fn evaluate(&self, rho_alpha: f64, rho_beta: f64) -> LdaOutput;

    /// Evaluates a spin-unpolarized point from its spin-summed density.
    ///
    /// The default remains valid for every spin-resolved implementation.
    /// Composite restricted functionals may override it to omit polarized
    /// branches whose interpolation coefficients are exactly zero.
    #[inline]
    fn evaluate_restricted(&self, density: f64) -> LdaOutput {
        self.evaluate(0.5 * density, 0.5 * density)
    }

    /// Evaluates equal-length density slices into caller-owned output storage.
    ///
    /// The default loop avoids allocation and gives every functional a correct
    /// batch path. A later kernel may override it when a fused vectorized loop
    /// is measurably faster.
    fn evaluate_batch(&self, rho_alpha: &[f64], rho_beta: &[f64], output: &mut [LdaOutput]) {
        assert_eq!(rho_alpha.len(), rho_beta.len());
        assert_eq!(rho_alpha.len(), output.len());
        for point in 0..output.len() {
            output[point] = self.evaluate(rho_alpha[point], rho_beta[point]);
        }
    }

    /// Evaluates a batch of spin-unpolarized, spin-summed densities.
    fn evaluate_restricted_batch(&self, density: &[f64], output: &mut [LdaOutput]) {
        assert_eq!(density.len(), output.len());
        for point in 0..output.len() {
            output[point] = self.evaluate_restricted(density[point]);
        }
    }
}

/// Optional second-derivative extension of [`LdaFunctional`].
///
/// Keeping this separate preserves every existing ground-state LDA
/// implementation: only functionals that actually provide a reliable `fxc`
/// need to implement the response interface.
pub trait LdaKernelFunctional: LdaFunctional {
    /// Evaluates the local spin-resolved adiabatic XC kernel.
    fn evaluate_kernel(&self, rho_alpha: f64, rho_beta: f64) -> Result<LdaKernelOutput>;

    /// Evaluates equal-length spin-density slices into caller-owned storage.
    fn evaluate_kernel_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        output: &mut [LdaKernelOutput],
    ) -> Result<()> {
        assert_eq!(rho_alpha.len(), rho_beta.len());
        assert_eq!(rho_alpha.len(), output.len());
        for point in 0..output.len() {
            output[point] = self.evaluate_kernel(rho_alpha[point], rho_beta[point])?;
        }
        Ok(())
    }

    /// Evaluates the restricted closed-shell scalar kernel from total density.
    #[inline]
    fn evaluate_restricted_kernel(&self, density: f64) -> Result<f64> {
        Ok(self
            .evaluate_kernel(0.5 * density, 0.5 * density)?
            .restricted_kernel())
    }

    /// Batched restricted kernel used by molecular-grid response contractions.
    fn evaluate_restricted_kernel_batch(&self, density: &[f64], output: &mut [f64]) -> Result<()> {
        self.evaluate_closed_shell_kernel_batch(density, LdaKernelChannel::Density, output)
    }

    /// Evaluates either closed-shell density or spin response from total
    /// ground-state density values.
    fn evaluate_closed_shell_kernel_batch(
        &self,
        density: &[f64],
        channel: LdaKernelChannel,
        output: &mut [f64],
    ) -> Result<()> {
        assert_eq!(density.len(), output.len());
        let spin_density = density.iter().map(|rho| 0.5 * rho).collect::<Vec<_>>();
        let mut kernels = vec![LdaKernelOutput::default(); density.len()];
        self.evaluate_kernel_batch(&spin_density, &spin_density, &mut kernels)?;
        for (value, kernel) in output.iter_mut().zip(kernels) {
            *value = kernel.closed_shell_kernel(channel);
        }
        Ok(())
    }
}

/// Maps roundoff-level negative density tails to the physical zero limit.
///
/// AO contractions can produce negative values at the last few ulps far from
/// a molecule. Non-finite inputs remain non-finite so the grid integrator can
/// report a failed contraction instead of silently hiding it.
#[inline]
pub(crate) fn nonnegative_density(value: f64) -> f64 {
    if value.is_finite() {
        value.max(0.0)
    } else {
        value
    }
}
