//! Common data contract for kinetic-energy-density meta-GGA functionals.
//!
//! The supported meta-GGA rung depends on the density, its gradient
//! invariants, and the positive kinetic-energy density
//! ```text
//! tau_sigma = 1/2 sum_i |grad psi_{i sigma}|^2.
//! ```
//! Density-Laplacian functionals deliberately do not implement this trait.
//! Keeping Laplacian dependence out of the contract makes it impossible for
//! the present first-derivative AO integrator to accept one silently.

use anyhow::Result;

/// Symmetric (rho, sigma, tau) entries in lexicographic multi-index order.
/// For any rank, counting sigma and tau labels suffices to index a row.
#[cfg(feature = "libxc")]
pub(crate) const fn packed_mgga_index<const R: usize>(idx: [usize; R]) -> usize {
    let (mut n, mut t) = (0, 0);
    let mut i = 0;
    while i < R {
        n += (idx[i] > 0) as usize;
        t += (idx[i] == 2) as usize;
        i += 1;
    }
    n * (n + 1) / 2 + t
}

/// Energy density and first derivatives at one integration point.
///
/// `energy_density` is the exchange-correlation energy per unit volume. Every
/// potential is the partial derivative of that volumetric energy density with
/// respect to the named descriptor.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MggaOutput {
    pub energy_density: f64,
    pub potential_alpha: f64,
    pub potential_beta: f64,
    pub potential_sigma_aa: f64,
    pub potential_sigma_ab: f64,
    pub potential_sigma_bb: f64,
    pub potential_tau_alpha: f64,
    pub potential_tau_beta: f64,
}

impl MggaOutput {
    /// Adds independent functional contributions evaluated at one point.
    #[inline]
    pub(crate) fn add(self, other: Self) -> Self {
        Self {
            energy_density: self.energy_density + other.energy_density,
            potential_alpha: self.potential_alpha + other.potential_alpha,
            potential_beta: self.potential_beta + other.potential_beta,
            potential_sigma_aa: self.potential_sigma_aa + other.potential_sigma_aa,
            potential_sigma_ab: self.potential_sigma_ab + other.potential_sigma_ab,
            potential_sigma_bb: self.potential_sigma_bb + other.potential_sigma_bb,
            potential_tau_alpha: self.potential_tau_alpha + other.potential_tau_alpha,
            potential_tau_beta: self.potential_tau_beta + other.potential_tau_beta,
        }
    }

    /// Potential conjugate to the restricted spin-summed density.
    #[inline]
    pub fn restricted_potential(self) -> f64 {
        0.5 * (self.potential_alpha + self.potential_beta)
    }

    /// Potential conjugate to sigma_total = |grad rho|^2 in an RKS state.
    #[inline]
    pub fn restricted_sigma_potential(self) -> f64 {
        0.25 * (self.potential_sigma_aa + self.potential_sigma_ab + self.potential_sigma_bb)
    }

    /// Potential conjugate to tau_total = tau_alpha + tau_beta in an RKS state.
    #[inline]
    pub fn restricted_tau_potential(self) -> f64 {
        0.5 * (self.potential_tau_alpha + self.potential_tau_beta)
    }
}

/// Restricted meta-GGA second derivatives, in the spin-summed convention.
///
/// The arguments are the totals `rho`, `sigma = |grad rho|^2` and
/// `tau = tau_alpha + tau_beta`, matching [`MggaFunctional::evaluate_restricted`]
/// and the three `restricted_*_potential` accessors on [`MggaOutput`]. A
/// consumer can therefore mix potentials and kernels without a spin reduction
/// in between, exactly as [`super::gga::RestrictedGgaKernelOutput`] allows on
/// the rung below.
///
/// The Laplacian families LibXC also fills are discarded: a Laplacian-dependent
/// functional is rejected at construction, so its input is zero throughout and
/// its output cannot contribute.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RestrictedMggaKernelOutput {
    /// `d vrho / d rho`.
    pub density_density: f64,
    /// `d vrho / d sigma = d vsigma / d rho`.
    pub density_sigma: f64,
    /// `d vrho / d tau = d vtau / d rho`.
    pub density_tau: f64,
    /// `d vsigma / d sigma`.
    pub sigma_sigma: f64,
    /// `d vsigma / d tau = d vtau / d sigma`.
    pub sigma_tau: f64,
    /// `d vtau / d tau`.
    pub tau_tau: f64,
}

impl RestrictedMggaKernelOutput {
    /// Adds independent functional contributions evaluated at one point.
    #[inline]
    pub(crate) fn add(self, other: Self) -> Self {
        Self {
            density_density: self.density_density + other.density_density,
            density_sigma: self.density_sigma + other.density_sigma,
            density_tau: self.density_tau + other.density_tau,
            sigma_sigma: self.sigma_sigma + other.sigma_sigma,
            sigma_tau: self.sigma_tau + other.sigma_tau,
            tau_tau: self.tau_tau + other.tau_tau,
        }
    }

    #[inline]
    pub(crate) fn is_finite(&self) -> bool {
        [
            self.density_density,
            self.density_sigma,
            self.density_tau,
            self.sigma_sigma,
            self.sigma_tau,
            self.tau_tau,
        ]
        .iter()
        .all(|value| value.is_finite())
    }
}

/// Restricted meta-GGA third derivatives, in the same total-density convention
/// as [`RestrictedMggaKernelOutput`].
///
/// These are the tau-dependent `g^xc` of Furche Eqs. (21) and (24). Ten
/// independent components, against the polarized tensor's eighty-four, because
/// closing the shell collapses every spin index.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RestrictedMggaThirdDerivativeOutput {
    /// `d3 f / d rho^3`.
    pub rrr: f64,
    /// `d3 f / d rho^2 d sigma`.
    pub rrs: f64,
    /// `d3 f / d rho^2 d tau`.
    pub rrt: f64,
    /// `d3 f / d rho d sigma^2`.
    pub rss: f64,
    /// `d3 f / d rho d sigma d tau`.
    pub rst: f64,
    /// `d3 f / d rho d tau^2`.
    pub rtt: f64,
    /// `d3 f / d sigma^3`.
    pub sss: f64,
    /// `d3 f / d sigma^2 d tau`.
    pub sst: f64,
    /// `d3 f / d sigma d tau^2`.
    pub stt: f64,
    /// `d3 f / d tau^3`.
    pub ttt: f64,
}

impl RestrictedMggaThirdDerivativeOutput {
    /// Adds independent functional contributions evaluated at one point.
    #[inline]
    pub(crate) fn add(self, other: Self) -> Self {
        Self {
            rrr: self.rrr + other.rrr,
            rrs: self.rrs + other.rrs,
            rrt: self.rrt + other.rrt,
            rss: self.rss + other.rss,
            rst: self.rst + other.rst,
            rtt: self.rtt + other.rtt,
            sss: self.sss + other.sss,
            sst: self.sst + other.sst,
            stt: self.stt + other.stt,
            ttt: self.ttt + other.ttt,
        }
    }

    #[inline]
    pub(crate) fn is_finite(&self) -> bool {
        [
            self.rrr, self.rrs, self.rrt, self.rss, self.rst, self.rtt, self.sss, self.sst,
            self.stt, self.ttt,
        ]
        .iter()
        .all(|value| value.is_finite())
    }
}

/// The position of a symmetric sigma pair in LibXC's six-element packing,
/// which runs `aa-aa, aa-ab, aa-bb, ab-ab, ab-bb, bb-bb`.
const SIGMA_PAIR: [[usize; 3]; 3] = [[0, 1, 2], [1, 3, 4], [2, 4, 5]];

/// Spin-polarized meta-GGA second derivatives, without the Laplacian.
///
/// Six coupled families, and the reason this type exists rather than a flat
/// list is that their index patterns all differ. Two `rho` indices are
/// symmetric and pack into three; a `rho` and a `sigma` index are different
/// variables and pack into `2 x 3 = 6` with no symmetry to exploit; and so on.
/// Getting one of those patterns wrong is completely silent.
///
/// So the arrays are stored exactly as LibXC fills them, named after the
/// LibXC output they come from, and the index convention is expressed once in
/// the accessors below -- which are what the tests pin against numerical
/// derivatives of the potential.
///
/// Density indices are `0 = alpha`, `1 = beta`. Gradient-invariant indices are
/// `0 = sigma_aa`, `1 = sigma_ab`, `2 = sigma_bb`.
///
/// Behemoth rejects Laplacian-dependent functionals at construction, so the
/// `lapl` families LibXC also returns are not represented here.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MggaKernelOutput {
    /// `v2rho2`, the symmetric pair `(aa, ab, bb)`.
    pub v2rho2: [f64; 3],
    /// `v2rhosigma`, density index outermost.
    pub v2rhosigma: [f64; 6],
    /// `v2rhotau`, density index outermost.
    pub v2rhotau: [f64; 4],
    /// `v2sigma2`, the six symmetric sigma pairs.
    pub v2sigma2: [f64; 6],
    /// `v2sigmatau`, sigma index outermost.
    pub v2sigmatau: [f64; 6],
    /// `v2tau2`, the symmetric pair `(aa, ab, bb)`.
    pub v2tau2: [f64; 3],
}

impl MggaKernelOutput {
    /// `d2 f / d rho_s d rho_t`. Symmetric, so only the index sum matters.
    #[inline]
    pub fn rho_rho(&self, first: usize, second: usize) -> f64 {
        self.v2rho2[first + second]
    }

    /// `d2 f / d rho_s d sigma_p`.
    #[inline]
    pub fn rho_sigma(&self, spin: usize, sigma: usize) -> f64 {
        self.v2rhosigma[3 * spin + sigma]
    }

    /// `d2 f / d rho_s d tau_t`. Not symmetric under swapping the indices:
    /// they count different variables.
    #[inline]
    pub fn rho_tau(&self, spin: usize, tau: usize) -> f64 {
        self.v2rhotau[2 * spin + tau]
    }

    /// `d2 f / d sigma_p d sigma_q`. Symmetric in its two indices.
    #[inline]
    pub fn sigma_sigma(&self, first: usize, second: usize) -> f64 {
        self.v2sigma2[SIGMA_PAIR[first][second]]
    }

    /// `d2 f / d sigma_p d tau_s`.
    #[inline]
    pub fn sigma_tau(&self, sigma: usize, spin: usize) -> f64 {
        self.v2sigmatau[2 * sigma + spin]
    }

    /// `d2 f / d tau_s d tau_t`. Symmetric, so only the index sum matters.
    #[inline]
    pub fn tau_tau(&self, first: usize, second: usize) -> f64 {
        self.v2tau2[first + second]
    }

    #[inline]
    pub(crate) fn add(self, other: Self) -> Self {
        let mut result = self;
        for (value, addend) in result
            .v2rho2
            .iter_mut()
            .chain(result.v2rhosigma.iter_mut())
            .chain(result.v2rhotau.iter_mut())
            .chain(result.v2sigma2.iter_mut())
            .chain(result.v2sigmatau.iter_mut())
            .chain(result.v2tau2.iter_mut())
            .zip(
                other
                    .v2rho2
                    .iter()
                    .chain(other.v2rhosigma.iter())
                    .chain(other.v2rhotau.iter())
                    .chain(other.v2sigma2.iter())
                    .chain(other.v2sigmatau.iter())
                    .chain(other.v2tau2.iter()),
            )
        {
            *value += *addend;
        }
        result
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.v2rho2
            .iter()
            .chain(self.v2rhosigma.iter())
            .chain(self.v2rhotau.iter())
            .chain(self.v2sigma2.iter())
            .chain(self.v2sigmatau.iter())
            .chain(self.v2tau2.iter())
            .all(|value| value.is_finite())
    }
}

/// Spin-polarized meta-GGA third derivatives, without the Laplacian.
///
/// Ten families and eighty-four components. LibXC returns twenty arrays; the
/// ten involving the density Laplacian are not represented, because
/// Laplacian-dependent functionals are rejected at construction.
///
/// As with the second derivatives, the arrays are stored exactly as LibXC
/// fills them and the index conventions live in the accessors. There is no
/// realistic way to audit eighty-four hand-written index expressions by
/// reading them, so every accessor is checked against a numerical derivative
/// of the corresponding second derivative.
///
/// The packing rule LibXC follows throughout is that the leftmost variable
/// varies slowest, and a group of indices of the *same* variable type is
/// packed symmetrically while different types are not. So `v3rho2sigma` is a
/// symmetric `rho` pair (3) times `sigma` (3), while `v3rhosigmatau` is a full
/// `2 x 3 x 2` with no symmetry anywhere.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MggaThirdDerivativeOutput {
    /// `v3rho3`: symmetric rho triple.
    pub v3rho3: [f64; 4],
    /// `v3rho2sigma`: symmetric rho pair, then sigma.
    pub v3rho2sigma: [f64; 9],
    /// `v3rho2tau`: symmetric rho pair, then tau.
    pub v3rho2tau: [f64; 6],
    /// `v3rhosigma2`: rho, then symmetric sigma pair.
    pub v3rhosigma2: [f64; 12],
    /// `v3rhosigmatau`: rho, then sigma, then tau. No symmetry.
    pub v3rhosigmatau: [f64; 12],
    /// `v3rhotau2`: rho, then symmetric tau pair.
    pub v3rhotau2: [f64; 6],
    /// `v3sigma3`: symmetric sigma triple.
    pub v3sigma3: [f64; 10],
    /// `v3sigma2tau`: symmetric sigma pair, then tau.
    pub v3sigma2tau: [f64; 12],
    /// `v3sigmatau2`: sigma, then symmetric tau pair.
    pub v3sigmatau2: [f64; 9],
    /// `v3tau3`: symmetric tau triple.
    pub v3tau3: [f64; 4],
}

/// The position of a sorted sigma triple in LibXC's ten-element packing.
#[inline]
fn sigma_triple(first: usize, second: usize, third: usize) -> usize {
    let mut sorted = [first, second, third];
    sorted.sort_unstable();
    match sorted {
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
    }
}

impl MggaThirdDerivativeOutput {
    /// `d3 f / d rho d rho d rho`.
    #[inline]
    pub fn rho_rho_rho(&self, a: usize, b: usize, c: usize) -> f64 {
        self.v3rho3[a + b + c]
    }

    /// `d3 f / d rho_a d rho_b d sigma_p`.
    #[inline]
    pub fn rho_rho_sigma(&self, a: usize, b: usize, p: usize) -> f64 {
        self.v3rho2sigma[3 * (a + b) + p]
    }

    /// `d3 f / d rho_a d rho_b d tau_s`.
    #[inline]
    pub fn rho_rho_tau(&self, a: usize, b: usize, s: usize) -> f64 {
        self.v3rho2tau[2 * (a + b) + s]
    }

    /// `d3 f / d rho_a d sigma_p d sigma_q`.
    #[inline]
    pub fn rho_sigma_sigma(&self, a: usize, p: usize, q: usize) -> f64 {
        self.v3rhosigma2[6 * a + SIGMA_PAIR[p][q]]
    }

    /// `d3 f / d rho_a d sigma_p d tau_s`.
    #[inline]
    pub fn rho_sigma_tau(&self, a: usize, p: usize, s: usize) -> f64 {
        self.v3rhosigmatau[6 * a + 2 * p + s]
    }

    /// `d3 f / d rho_a d tau_s d tau_t`.
    #[inline]
    pub fn rho_tau_tau(&self, a: usize, s: usize, t: usize) -> f64 {
        self.v3rhotau2[3 * a + s + t]
    }

    /// `d3 f / d sigma_p d sigma_q d sigma_r`.
    #[inline]
    pub fn sigma_sigma_sigma(&self, p: usize, q: usize, r: usize) -> f64 {
        self.v3sigma3[sigma_triple(p, q, r)]
    }

    /// `d3 f / d sigma_p d sigma_q d tau_s`.
    #[inline]
    pub fn sigma_sigma_tau(&self, p: usize, q: usize, s: usize) -> f64 {
        self.v3sigma2tau[2 * SIGMA_PAIR[p][q] + s]
    }

    /// `d3 f / d sigma_p d tau_s d tau_t`.
    #[inline]
    pub fn sigma_tau_tau(&self, p: usize, s: usize, t: usize) -> f64 {
        self.v3sigmatau2[3 * p + s + t]
    }

    /// `d3 f / d tau d tau d tau`.
    #[inline]
    pub fn tau_tau_tau(&self, s: usize, t: usize, u: usize) -> f64 {
        self.v3tau3[s + t + u]
    }

    #[inline]
    fn components_mut(&mut self) -> impl Iterator<Item = &mut f64> {
        self.v3rho3
            .iter_mut()
            .chain(self.v3rho2sigma.iter_mut())
            .chain(self.v3rho2tau.iter_mut())
            .chain(self.v3rhosigma2.iter_mut())
            .chain(self.v3rhosigmatau.iter_mut())
            .chain(self.v3rhotau2.iter_mut())
            .chain(self.v3sigma3.iter_mut())
            .chain(self.v3sigma2tau.iter_mut())
            .chain(self.v3sigmatau2.iter_mut())
            .chain(self.v3tau3.iter_mut())
    }

    #[inline]
    fn components(&self) -> impl Iterator<Item = &f64> {
        self.v3rho3
            .iter()
            .chain(self.v3rho2sigma.iter())
            .chain(self.v3rho2tau.iter())
            .chain(self.v3rhosigma2.iter())
            .chain(self.v3rhosigmatau.iter())
            .chain(self.v3rhotau2.iter())
            .chain(self.v3sigma3.iter())
            .chain(self.v3sigma2tau.iter())
            .chain(self.v3sigmatau2.iter())
            .chain(self.v3tau3.iter())
    }

    #[inline]
    pub(crate) fn add(mut self, other: Self) -> Self {
        let addends: Vec<f64> = other.components().copied().collect();
        for (value, addend) in self.components_mut().zip(addends) {
            *value += addend;
        }
        self
    }

    #[inline]
    pub fn is_finite(&self) -> bool {
        self.components().all(|value| value.is_finite())
    }
}

/// A meta-GGA that also supplies analytic third derivatives.
///
/// Separate from [`MggaKernelFunctional`] for the same reason the GGA traits
/// are separated: excitation energies need only the kernel, an excited-state
/// gradient needs `g^xc` as well.
pub trait MggaThirdDerivativeFunctional: MggaKernelFunctional {
    /// The spin-unpolarized third derivatives for a batch of points.
    ///
    /// The closed-shell counterpart of
    /// [`Self::evaluate_spin_third_derivative_batch`] uses the total
    /// invariants directly, including when a native Taylor expansion
    /// supplies higher derivatives absent from the unpolarized handle.
    fn evaluate_restricted_third_derivative_batch(
        &self,
        density: &[f64],
        sigma_total: &[f64],
        tau_total: &[f64],
        output: &mut [RestrictedMggaThirdDerivativeOutput],
    ) -> Result<()>;

    /// True when the functional provides analytic third derivatives.
    fn supports_third_derivatives(&self) -> bool;

    /// A closed-shell singlet needs only derivatives with respect to the
    /// three total invariants. A restricted-only implementation must not
    /// enable the independent seven-variable spin response.
    fn supports_restricted_third_derivatives(&self) -> bool {
        self.supports_third_derivatives()
    }

    /// Second variation of the Cartesian potential V=(E_n, E_g, E_tau)
    /// along one fixed spin-summed transition density Q. All inputs are in
    /// atomic units. At point i, fields(i) supplies the ground-state density
    /// gradient g and d=(Q, grad Q, tau_Q). The kernel belongs to that same
    /// ground-state grid. Both the Z-vector source and the explicit nuclear
    /// derivative of E''[Q,Q] require this *same* vector K[Q,Q].
    ///
    /// For y=(n,g.g,tau), y'=(Q,2g.grad Q,tau_Q) and y''=(0,2|grad Q|²,0).
    /// Differentiate the invariant potential twice and retain the variation
    /// of its Cartesian Jacobian. The AO 1/2 for tau is applied by the caller.
    /// Models with strongly cancelling partials may contract in a different
    /// coordinate system before returning the same Cartesian elements.
    fn evaluate_restricted_potential_curvature(
        &self,
        density: &[f64],
        sigma: &[f64],
        tau: &[f64],
        kernels: &[RestrictedMggaKernelOutput],
        fields: &dyn Fn(usize) -> ([f64; 3], [f64; 5]),
    ) -> Result<Vec<[f64; 5]>> {
        anyhow::ensure!(
            [sigma.len(), tau.len(), kernels.len()]
                .iter()
                .all(|&n| n == density.len()),
            "inconsistent restricted meta-GGA curvature batch lengths"
        );
        let mut thirds = vec![RestrictedMggaThirdDerivativeOutput::default(); density.len()];
        self.evaluate_restricted_third_derivative_batch(density, sigma, tau, &mut thirds)?;
        let mut result = Vec::with_capacity(density.len());
        for (i, k) in thirds.iter().enumerate() {
            let (g, [n, x, y, z, t]) = fields(i);
            let f = kernels[i];
            let s = 2. * (g[0] * x + g[1] * y + g[2] * z);
            let ss = 2. * (x * x + y * y + z * z);
            let dot = |a: f64, b: f64, c: f64| a * n + b * s + c * t;
            let rr = dot(k.rrr, k.rrs, k.rrt);
            let rs = dot(k.rrs, k.rss, k.rst);
            let rt = dot(k.rrt, k.rst, k.rtt);
            let st = dot(k.rst, k.sst, k.stt);
            let d = dot(f.density_sigma, f.sigma_sigma, f.sigma_tau);
            let dr = dot(rr, rs, rt) + f.density_sigma * ss;
            let ds = dot(rs, dot(k.rss, k.sss, k.sst), st) + f.sigma_sigma * ss;
            let dt = dot(rt, st, dot(k.rtt, k.stt, k.ttt)) + f.sigma_tau * ss;
            let curvature = [
                dr,
                2. * ds * g[0] + 4. * d * x,
                2. * ds * g[1] + 4. * d * y,
                2. * ds * g[2] + 4. * d * z,
                dt,
            ];
            anyhow::ensure!(
                curvature.iter().all(|v| v.is_finite()),
                "non-finite meta-GGA potential curvature at batch point {i}"
            );
            result.push(curvature);
        }
        Ok(result)
    }

    /// The complete polarized third-derivative tensor for a batch of points.
    #[allow(clippy::too_many_arguments)]
    fn evaluate_spin_third_derivative_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        tau_alpha: &[f64],
        tau_beta: &[f64],
        output: &mut [MggaThirdDerivativeOutput],
    ) -> Result<()>;
}

/// A meta-GGA that also supplies analytic second derivatives.
///
/// Separate from [`MggaFunctional`] because a ground-state SCF needs only the
/// potential, while a response calculation needs the kernel, and not every
/// LibXC meta-GGA provides one.
pub trait MggaKernelFunctional: MggaFunctional {
    /// True when the functional provides analytic second derivatives.
    fn supports_kernel(&self) -> bool;

    /// The complete polarized second-derivative tensor for a batch of points.
    #[allow(clippy::too_many_arguments)]
    fn evaluate_spin_kernel_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        tau_alpha: &[f64],
        tau_beta: &[f64],
        output: &mut [MggaKernelOutput],
    ) -> Result<()>;

    /// The spin-unpolarized second derivatives at one closed-shell point.
    fn evaluate_restricted_kernel(
        &self,
        density: f64,
        sigma_total: f64,
        tau_total: f64,
    ) -> Result<RestrictedMggaKernelOutput> {
        let mut output = [RestrictedMggaKernelOutput::default()];
        self.evaluate_restricted_kernel_batch(
            &[density],
            &[sigma_total],
            &[tau_total],
            &mut output,
        )?;
        Ok(output[0])
    }

    /// The spin-unpolarized second derivatives for a batch of points.
    ///
    /// Not derivable from [`Self::evaluate_spin_kernel_batch`] by passing equal
    /// spin blocks: that would evaluate the *polarized* functional at a
    /// symmetric point, which costs twice the work and returns six families
    /// that then have to be reduced. This takes LibXC's unpolarized handle,
    /// which is the same choice [`MggaFunctional::evaluate_restricted_batch`]
    /// makes for the potential.
    fn evaluate_restricted_kernel_batch(
        &self,
        density: &[f64],
        sigma_total: &[f64],
        tau_total: &[f64],
        output: &mut [RestrictedMggaKernelOutput],
    ) -> Result<()>;
}

/// Mathematical interface for a tau-dependent semilocal functional.
///
/// The spin-resolved contract is defined now so the later UKS implementation
/// can reuse it unchanged. The first molecular driver using this trait is RKS.
pub trait MggaFunctional: Clone + Send + Sync {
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

    #[allow(clippy::too_many_arguments)]
    fn evaluate(
        &self,
        rho_alpha: f64,
        rho_beta: f64,
        sigma_aa: f64,
        sigma_ab: f64,
        sigma_bb: f64,
        tau_alpha: f64,
        tau_beta: f64,
    ) -> MggaOutput;

    /// Evaluates a closed-shell point from spin-summed descriptors.
    #[inline]
    fn evaluate_restricted(&self, density: f64, sigma_total: f64, tau_total: f64) -> MggaOutput {
        self.evaluate(
            0.5 * density,
            0.5 * density,
            0.25 * sigma_total,
            0.25 * sigma_total,
            0.25 * sigma_total,
            0.5 * tau_total,
            0.5 * tau_total,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        tau_alpha: &[f64],
        tau_beta: &[f64],
        output: &mut [MggaOutput],
    ) {
        assert_eq!(rho_alpha.len(), rho_beta.len());
        assert_eq!(rho_alpha.len(), sigma_aa.len());
        assert_eq!(rho_alpha.len(), sigma_ab.len());
        assert_eq!(rho_alpha.len(), sigma_bb.len());
        assert_eq!(rho_alpha.len(), tau_alpha.len());
        assert_eq!(rho_alpha.len(), tau_beta.len());
        assert_eq!(rho_alpha.len(), output.len());
        for point in 0..output.len() {
            output[point] = self.evaluate(
                rho_alpha[point],
                rho_beta[point],
                sigma_aa[point],
                sigma_ab[point],
                sigma_bb[point],
                tau_alpha[point],
                tau_beta[point],
            );
        }
    }

    fn evaluate_restricted_batch(
        &self,
        density: &[f64],
        sigma_total: &[f64],
        tau_total: &[f64],
        output: &mut [MggaOutput],
    ) {
        assert_eq!(density.len(), sigma_total.len());
        assert_eq!(density.len(), tau_total.len());
        assert_eq!(density.len(), output.len());
        for point in 0..output.len() {
            output[point] =
                self.evaluate_restricted(density[point], sigma_total[point], tau_total[point]);
        }
    }
}
