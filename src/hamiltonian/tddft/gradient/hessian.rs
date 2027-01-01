//! Analytical nuclear Hessians of TDDFT and TDA states, including mixed
//! nuclear/electric response for excited-state IR and degenerate state blocks.
//!
//! The full spin-summed stationary functional is E(D) + F(D):P +
//! Q:K(D)Q/2 - R:K_exchange(R)/4, where P includes the orbital multiplier,
//! Q and R are the symmetric X+Y and skew X-Y densities, and K(D) is
//! the full derivative of the restricted Fock. All products use real AOs.
//! See Furche & Ahlrichs, JCP 117, 7433 (2002), Liu & Liang, JCP 135,
//! 184111 (2011).
//! The ground state is variational RKS or UKS. Exact and RI operators
//! are differentiated separately. Fixed-range exchange uses exact ERIs.
//! Equilibrium CPCM follows the electronic and nuclear perturbations.

mod assembly;
mod degenerate;
use super::state_target::Target;
pub use degenerate::{
    degenerate_excited_state_hessian, DegenerateStateHessian, StateMatrixElement,
};
mod fit;
mod frame;
mod matrix_free;
mod optical;
mod response;
mod spin;
#[cfg(test)]
mod tests;

use super::super::{
    integral_source::PreparedIntegrals,
    types::{ExactResponseMode, ExactResponseOptions, ExactSpinChannel, StateHessianSolver},
};
use super::restricted_kohn_sham_driver::{semilocal_root, RestrictedExcitedStateGradientResult};
use super::unrestricted_kohn_sham_driver::UnrestrictedExcitedStateGradientResult;
use crate::correlation::{
    dft::{
        hessian::{Pt2Grid, ResponseXc},
        DftTwoElectronMode, RksOptions, RksResult,
    },
    mp2::derivatives::Xc,
};
use crate::hamiltonian::hartree_fock::hessian::Reference;
use crate::molecule::Molecule;
use crate::numeric::{
    linalg::LinAlg,
    memory::{packed_eri_bytes, MemoryBudget},
};
use crate::solvation::{hessian::Equilibrium, ContinuumSolvation, SolventResponse};
use anyhow::{ensure, Context, Result};
use ndarray::{s, Array2};
pub use spin::{
    supports_unrestricted_excited_state_hessian, unrestricted_kohn_sham_excited_state_hessian,
    unrestricted_kohn_sham_excited_state_hessian_in_continuum,
};
use std::time::Instant;
type Mat = Array2<f64>;

/// Elapsed wall seconds for one central state. Each stage excludes
/// the others. Gradient.timings resolves the reference SCF, Casida
/// equation and adjoint Z-vector within the first stage.
#[derive(Clone, Copy, Debug, Default)]
pub struct RestrictedExcitedStateHessianTimings {
    /// Central state, including the reference SCF and gradient.
    pub gradient_seconds: f64,
    /// Storage checks, preparing AO and XC operators and the moving frame.
    pub setup_seconds: f64,
    /// First- and second-order one- and two-electron integral actions.
    pub integral_seconds: f64,
    /// Nuclear XC contractions through fourth order and mixed potentials.
    pub xc_seconds: f64,
    /// Construct both orbital Hessians and solve the CPKS equations.
    pub cpks_seconds: f64,
    /// Moving-frame curvature and explicit excitation-derivative forcing.
    pub tangent_seconds: f64,
    /// Bordered excitation response for all perturbations and its checks.
    pub excitation_seconds: f64,
    /// Total time inside the derivative driver, including other overhead.
    pub total_seconds: f64,
}

/// All derivatives belong to the same tracked root and geometry. No
/// mass weighting, projection of rotations or frequency scaling is applied.
#[derive(Debug)]
pub struct StateHessianResult<G> {
    /// Central relaxed force, energy, dipole and root properties.
    pub gradient: G,
    /// Resolved solver. Auto is replaced by the algorithm actually used.
    pub solver: StateHessianSolver,
    /// Block GCR iterations over all orbital perturbations (zero for dense).
    pub cpks_iterations: usize,
    /// Block GCR iterations over all state perturbations (zero for dense).
    pub amplitude_iterations: usize,
    /// Unprojected d²(E_RKS+omega)/dR² in Eh/bohr², atom then x,y,z.
    pub hessian: Mat,
    /// Permanent excited-state dipole Jacobian, (3N,3) in e, if requested.
    pub dipole_derivatives: Option<Mat>,
    /// Isolated singlet transition properties (opt-in optical driver only).
    pub optics: Option<crate::properties::optical_response::OpticalResponse>,
    /// Maximum absolute residual of the occupied-virtual response, au.
    pub cpks_residual: f64,
    /// Maximum central root and normalization residual, au.
    pub root_residual: f64,
    /// Maximum residual of the bordered state derivative system, au.
    pub amplitude_residual: f64,
    /// Largest discrepancy between differentiated excitation energy and
    /// the gradient Z-vector prediction, including fields when used, au.
    pub first_derivative_error: f64,
    /// Maximum absolute antisymmetry of b_x^T q_y before pairing x and y.
    pub reciprocity_error: f64,
    /// Wall seconds, excluding vibrational analysis and separate spectra.
    pub timings: RestrictedExcitedStateHessianTimings,
}

/// Preserve the public, typed gradient with each set of state curvatures.
pub type RestrictedExcitedStateHessianResult =
    StateHessianResult<RestrictedExcitedStateGradientResult>;
/// Spin-conserving analogue. Both spin blocks contribute to every property.
pub type UnrestrictedExcitedStateHessianResult =
    StateHessianResult<UnrestrictedExcitedStateGradientResult>;

/// Common two-electron and XC operators. The short/long-range exchange
/// fractions are applied once by the radial integrals, global ones here.
#[derive(Clone, Copy)]
struct Operators<'a> {
    /// Distinct orbital-relaxation operator, e.g. exact KS with RI-TDDFT.
    scf: Option<&'a PreparedIntegrals<'a>>,
    triplet: bool,
    matrix_free: bool,
    subspace: Option<&'a degenerate::Basis>,
    maxiter: usize,
    solvent: Option<&'a Equilibrium<'a>>,
    eri: &'a PreparedIntegrals<'a>,
    grid: &'a Pt2Grid,
    ax: f64,
}

/// A blank name denotes a true four-centre response. Use the same
/// argument in the gradient and Hessian paths for a fitted calculation.
fn auxiliary(options: &ExactResponseOptions) -> &str {
    match &options.integral_source {
        super::super::integral_source::ResponseIntegralSource::Exact => "",
        super::super::integral_source::ResponseIntegralSource::Fitted { auxiliary_basis } => {
            auxiliary_basis
        }
    }
}

/// Reserve the actual fitting domains. The SCF packed tensor and
/// screened exact tensor are counted separately.
fn fitted_bytes(
    reserve: usize,
    eri: &PreparedIntegrals<'_>,
    scf: Option<&PreparedIntegrals<'_>>,
) -> Result<usize> {
    let mut total = reserve;
    for op in std::iter::once(eri).chain(scf) {
        if let PreparedIntegrals::Fitted(ri) = op {
            total = total
                .checked_add(ri.resident_storage_bytes()?)
                .context("RI Hessian storage overflow")?;
        }
    }
    Ok(total)
}

impl Operators<'_> {
    /// The ground energy, gaps, constraint and CPKS equations always
    /// use this operator, including if only the excitation is fitted.
    fn reference(&self) -> Self {
        Self {
            eri: self.scf.unwrap_or(self.eri),
            scf: None,
            ..*self
        }
    }
    /// Exchange acting on both general and skew matrices. For restricted
    /// spin-summed inputs the coefficient is -a_x/2. For separate spin
    /// matrices it is -a_x and exchange never connects opposite spins.
    fn exchange<const S: usize>(&self, u: [&Mat; S]) -> Result<[Mat; S]> {
        let mut v = std::array::from_fn(|s| Mat::zeros(u[s].dim()));
        if self.ax != 0. {
            for s in 0..S {
                // The fitted general_exchange entry point is for
                // symmetric densities. A skew X-Y derivative must keep
                // its orientation. (T,I) is an exact factorization of T.
                let k = match self.eri {
                    PreparedIntegrals::Fitted(ri) => {
                        ri.build_transition_exchange(u[s], &Mat::eye(u[s].nrows()))?
                    }
                    _ => self.eri.general_exchange(u[s])?,
                };
                v[s] = k * (-0.5 * S as f64 * self.ax);
            }
        }
        Ok(v)
    }
    /// Hartree uses the spin sum. The density supplied as a transition
    /// already contains the normalization of the Casida eigenvector.
    fn kernel_eri<const S: usize>(&self, u: [&Mat; S]) -> Result<[Mat; S]> {
        let total = if S == 1 {
            std::borrow::Cow::Borrowed(u[0])
        } else {
            std::borrow::Cow::Owned(u[0] + u[1])
        };
        let mut j = self.eri.coulomb(&total)?;
        if let Some(env) = self.solvent {
            j += &env.field.apply(&total)?;
        }
        let mut v = self.exchange(u)?;
        for w in &mut v {
            *w += &j;
        }
        Ok(v)
    }
    /// Apply the full SCF kernel to a symmetric density (Eh). The grid
    /// response includes all mixed Cartesian and spin derivatives.
    fn kernel<const S: usize>(&self, u: [&Mat; S]) -> Result<[Mat; S]> {
        let mut v = self.kernel_eri(u)?;
        let xc = self.grid.response_refs(&u)?;
        for (a, b) in v.iter_mut().zip(xc) {
            *a += &b;
        }
        Ok(v)
    }
}

/// Check the model before choosing automatic Hessians in an input file.
/// A subsequent numerical failure (e.g. a degenerate root) is reported,
/// never converted silently to a finite-difference or ground-state job.
pub fn supports_restricted_excited_state_hessian(
    molecule: &Molecule,
    scf: &RksOptions,
    options: &ExactResponseOptions,
    spec: &str,
) -> bool {
    options.spin_channel != ExactSpinChannel::Unrestricted
        && check_excited_state_hessian(molecule, scf, options, spec).is_ok()
}

/// Explain the analytical Hessian capability *before* evaluating a state.
/// This is shared between the public probes and the input-file dispatcher.
/// An unsupported model can use gradient differences if its gradient is
/// available. A failed solve on a supported model always propagates.
pub fn check_excited_state_hessian(
    molecule: &Molecule,
    scf: &RksOptions,
    options: &ExactResponseOptions,
    spec: &str,
) -> Result<()> {
    ensure!(
        scf.grid_response,
        "an analytical state Hessian needs a moving molecular grid"
    );
    ensure!(
        matches!(scf.two_electron_mode, DftTwoElectronMode::Exact)
            || options.integral_source.is_fitted(),
        "an RI-JK reference requires fitted response integrals"
    );
    ensure!(
        scf.range_cholesky_threshold.is_none(),
        "range-separated Cholesky integrals lack the required second derivatives"
    );
    ensure!(
        scf.nonlocal_correlation.is_none(),
        "nonlocal correlation response is unavailable"
    );
    ensure!(
        matches!(
            options.solvent_response,
            None | Some(SolventResponse::Equilibrium)
        ),
        "only equilibrium solvent response has an analytical Hessian"
    );
    ensure!(
        molecule.method.polarizable_continuum.is_none()
            && molecule.method.coulomb_embedding.is_none(),
        "a pre-installed embedding field has no analytical excited-state Hessian"
    );
    if options.integral_source.is_fitted() {
        ResponseXc::require_full_range(spec)?;
    }
    let xc = ResponseXc::for_excitation(spec)?;
    let (fourth, channel) = match options.spin_channel {
        ExactSpinChannel::Singlet => (xc.has_fourth(), "charge"),
        ExactSpinChannel::Triplet | ExactSpinChannel::Unrestricted => {
            if let ResponseXc::Tau(f) = &xc {
                ensure!(
                    !f.requires_polarized_pauli_coordinates(),
                    "spin-resolved SCAN/SCAN0 fourth derivatives for {spec} are numerically unstable in the density tail"
                );
            }
            (xc.has_spin_fourth(), "spin-resolved")
        }
    };
    ensure!(
        fourth,
        "the required {channel} fourth XC derivatives (LXC) are unavailable for {spec}"
    );
    Ok(())
}

/// Dimensions of the spin-resolved orbital space and of the SCF
/// allocations already held while solving the nuclear perturbations.
/// Packed ERIs and grid storage are charged separately by Pt2Grid.
/// They affect the automatic solver choice but must not be reserved twice.
#[derive(Clone, Copy)]
struct ResponseSpace {
    nao: usize,
    rotations: usize,
    spins: usize,
    grid_points: usize,
    packed_ao: bool,
    separated: bool,
}

impl ResponseSpace {
    /// A restricted triplet is lifted to two identical spin spaces for
    /// the XC derivatives. The response solve later projects by parity.
    fn restricted(ks: &RksResult, triplet: bool) -> Result<Self> {
        let n = ks.density.nrows();
        let o = ks.occupied_orbitals;
        ensure!(
            o > 0 && o < n && ks.molecular_orbitals.dim() == ks.density.dim(),
            "analytical restricted Hessian requires a complete occupied and virtual MO frame"
        );
        let spins = if triplet { 2 } else { 1 };
        Ok(Self {
            nao: n,
            rotations: o * (n - o) * spins,
            spins,
            grid_points: ks.grid_points,
            packed_ao: ks.packed_ao_electron_repulsion_integrals.is_some(),
            separated: ks.range_separation.is_some(),
        })
    }

    /// Return the response storage reservation in bytes and the selected
    /// linear solver. Account for both fitting domains and equilibrium
    /// solvent even when they dominate the reference storage. The grid
    /// builder enforces the final budget including the number of workers.
    fn plan(
        self,
        nc: usize,
        coupled: bool,
        root: Target,
        opts: &ExactResponseOptions,
        other_bytes: usize,
    ) -> Result<(usize, bool)> {
        let (n, m, spins) = (self.nao as u128, self.rotations as u128, self.spins as u128);
        let q = nc as u128 + 3;
        let d = if coupled { 2 * m + 1 } else { m + 1 };
        // The coupled solve stores both forcing channels, but the only dense
        // bordered factorization is (m+1)-dimensional. Allow six work panels
        // for the original blocks and Cholesky congruence, in addition to
        // the eigensolver reservation shared with TDA and orbital response.
        // A multiple root instead uses the full signed Casida pencil with
        // one orthogonality constraint for each partner.
        let solve_panels = if root.count > 1 {
            7 * (d - 1 + root.count as u128).pow(2) + 6 * m * m
        } else {
            6 * (m + 1) * (m + 1) + 6 * m * m
        };

        let packed = if self.packed_ao || self.separated {
            packed_eri_bytes(self.nao).context("packed state ERI size overflow")? as u128
        } else {
            0
        };
        let other = other_bytes as u128 + if self.separated { packed } else { 0 };
        let other = other
            .checked_add(root.extra(n, m, nc))
            .context("multiplet storage overflow")?;
        let common = 14 * d * q + (26 * q + 60) * n * n * spins + 12 * q * q;
        let width = Pt2Grid::ACTION_WIDTH as u128;
        let gcr =
            2 * d * (matrix_free::RESTART as u128).min(d) + 6 * d * width + 10 * n * n * width;
        // The global dense blocks and one XC worker both have to fit.
        // Auto keeps the reference solve for small calculations. The
        // matrix-free path has linear work storage in the rotation count.
        let cap = opts.max_memory_mb as u128 * 1048576;

        // Leave half the remaining budget for the XC kernel, derivative
        // integral jobs and scratch blocks. The AO planes on the molecular
        // grid already cost at least four doubles per AO and grid point.
        let retained =
            other + if self.packed_ao { packed } else { 0 } + 32 * n * self.grid_points as u128;
        let allowance = cap.saturating_sub(retained);
        let matrix_free = match opts.hessian_solver {
            StateHessianSolver::MatrixFree => true,
            StateHessianSolver::Dense => false,
            StateHessianSolver::Auto => {
                gcr < solve_panels && 8 * (common + solve_panels + 2 * m * m) > allowance / 2
            }
        };
        let solve = if matrix_free { gcr } else { solve_panels };
        let bytes = other
            .checked_add(8 * (common + solve))
            .context("state response storage overflow")?;
        Ok((usize::try_from(bytes)?, matrix_free))
    }
}

/// Compute a zero-based singlet or triplet root's analytical Cartesian Hessian
/// and optionally all three field response columns in one geometry.
/// The resolved GGA or tau-meta-GGA semilocal energy needs derivatives
/// through fourth order. Pure, global and fixed-range hybrids use the
/// same real particle-hole response. Exact exchange is differentiated separately.
/// The result contains unweighted force constants (Eh/bohr²) and, when
/// requested, the relaxed dipole derivatives (elementary charges).
pub fn restricted_kohn_sham_excited_state_hessian(
    molecule: &mut Molecule,
    scf: &RksOptions,
    options: &ExactResponseOptions,
    spec: &str,
    root: usize,
    with_ir: bool,
) -> Result<RestrictedExcitedStateHessianResult> {
    state_hessian(
        molecule,
        scf,
        options,
        spec,
        Target {
            first: root,
            count: 1,
        },
        with_ir,
        None,
        None,
    )?
    .pop()
    .context("missing state Hessian")
}

/// Analytical electric transition response of a single, isolated RKS
/// singlet in vacuum. The state normalization, AO derivatives and
/// occupied/virtual relaxation are those of the analytical Hessian.
/// With `static_raman` the three ground-state field responses also yield
/// derivatives of the static polarizability. The reference charge
/// response remains coupled even for a Tamm-Dancoff optical state.
pub fn restricted_kohn_sham_optical_hessian(
    molecule: &mut Molecule,
    scf: &RksOptions,
    options: &ExactResponseOptions,
    spec: &str,
    root: usize,
    static_raman: bool,
) -> Result<RestrictedExcitedStateHessianResult> {
    ensure!(options.spin_channel==ExactSpinChannel::Singlet,
        "an electric transition response needs a restricted singlet");
    state_hessian(molecule, scf, options, spec, Target {first:root,count:1},
        true, None, Some(static_raman))?.pop().context("missing optical Hessian")
}

/// Equilibrium C-PCM curvature of the free energy G_0 + Omega, including
/// the induced charges, moving tesserae and area-dependent widths. Use a
/// fresh, unembedded molecule and the cavity at this very geometry.
pub fn restricted_kohn_sham_excited_state_hessian_in_continuum(
    molecule: &mut Molecule,
    scf: &RksOptions,
    options: &ExactResponseOptions,
    spec: &str,
    root: usize,
    with_ir: bool,
    solvent: &ContinuumSolvation,
) -> Result<RestrictedExcitedStateHessianResult> {
    state_hessian(
        molecule,
        scf,
        options,
        spec,
        Target {
            first: root,
            count: 1,
        },
        with_ir,
        Some(solvent),
        None,
    )?
    .pop()
    .context("missing state Hessian")
}

/// Share the gas-phase and equilibrium response algebra. Reject a
/// solvent flag without a cavity, or a cavity without the response flag.
fn state_hessian(
    molecule: &mut Molecule,
    scf: &RksOptions,
    options: &ExactResponseOptions,
    spec: &str,
    root: Target,
    with_ir: bool,
    solvent: Option<&ContinuumSolvation>,
    optics: Option<bool>,
) -> Result<Vec<RestrictedExcitedStateHessianResult>> {
    ensure!(
        options.solvent_response == solvent.map(|_| SolventResponse::Equilibrium),
        "provide a matching equilibrium C-PCM model for the state Hessian"
    );
    let start = Instant::now();
    ensure!(
        options.spin_channel != ExactSpinChannel::Unrestricted,
        "an RKS Hessian needs a singlet or triplet"
    );
    check_excited_state_hessian(molecule, scf, options, spec)?;
    let (settings, opts, budget) = response_settings(scf, options)?;
    let coupled = options.response_mode == ExactResponseMode::Coupled;
    let (ks, mut solved) = if let Some(solv) = solvent {
        let (eps, scaling) = solv.dielectric_model();
        super::restricted_kohn_sham_driver::semilocal_root_in_continuum(
            molecule,
            &settings,
            &opts,
            spec,
            auxiliary(&opts),
            root,
            solv,
            eps,
            scaling,
            SolventResponse::Equilibrium,
        )?
    } else {
        semilocal_root(
            molecule,
            &settings,
            &opts,
            spec,
            auxiliary(&opts),
            root,
            None,
        )?
    };
    let gradient_seconds = start.elapsed().as_secs_f64();
    let triplet = opts.spin_channel == ExactSpinChannel::Triplet;
    let space = ResponseSpace::restricted(&ks, triplet)?;
    let eri = PreparedIntegrals::prepare_for_range(
        molecule,
        ks.basis_representation,
        ks.packed_ao_electron_repulsion_integrals.as_ref(),
        &opts,
        ks.range_separation,
    )?;
    let scf_op = super::derivative_integrals::separate_reference(
        molecule,
        &settings,
        ks.packed_ao_electron_repulsion_integrals.as_ref(),
        &opts.integral_source,
        &eri,
        auxiliary(&opts),
    )?;
    let solvent_bytes = solvent
        .map(|s| Equilibrium::bytes(molecule, s))
        .transpose()?
        .unwrap_or(0);
    let other = fitted_bytes(solvent_bytes, &eri, scf_op.as_ref())?;
    let (reserve, matrix_free) =
        space.plan(3 * molecule.atom.len(), coupled, root, &opts, other)?;
    ensure!(
        budget.remaining_after(reserve) > 0,
        "insufficient memory for the state Hessian and reaction field"
    );
    let field = solvent
        .map(|s| Equilibrium::new(molecule, ks.basis_representation, s))
        .transpose()?;
    let one = triplet.then(|| &ks.density * 0.5);
    let (r, grid) = Pt2Grid::restricted_state(
        molecule,
        &settings,
        &ks,
        one.as_ref(),
        spec,
        reserve,
        matrix_free,
    )?;
    let ax = if ks.range_separation.is_some() {
        1.
    } else {
        ks.exact_exchange_fraction
    };
    // Retain every degenerate partner in the normalization constraint.
    // The pair probes are quadratic forms in precisely these MO frames.
    let probes = std::mem::take(&mut solved.probes);
    let mut states = Vec::with_capacity(probes.len() + 1);
    states.push(solved);
    states.extend(probes);
    let subspace = if root.count > 1 {
        let amplitudes = states.iter().take(root.count).map(|s| {
            (
                std::slice::from_ref(&s.plus),
                std::slice::from_ref(&s.minus),
            )
        });
        Some(degenerate::Basis::new(amplitudes, root.count, coupled)?)
    } else {
        None
    };
    let op = Operators {
        subspace: subspace.as_ref(),
        matrix_free,
        maxiter: opts.davidson_max_iterations,
        solvent: field.as_ref(),
        grid: &grid,
        eri: &eri,
        scf: scf_op.as_ref(),
        triplet,
        ax,
    };
    let setup_seconds = start.elapsed().as_secs_f64() - gradient_seconds;
    let mut results = Vec::with_capacity(states.len());
    for (i, solved) in states.into_iter().enumerate() {
        let probe = Instant::now();
        let integral = assembly::integral_options(
            ks.basis_representation,
            ks.exact_exchange_fraction,
            ks.range_separation,
        );
        let mut result = if triplet {
            // |T,0> = (|alpha> - |beta>)/sqrt(2). The relaxed
            // difference density is spin even and sums to P.
            let p = &solved.gradient.difference_density * 0.5;
            let x = solved.plus * std::f64::consts::FRAC_1_SQRT_2;
            let y = solved.minus * std::f64::consts::FRAC_1_SQRT_2;
            let (mx, my) = (-&x, -&y);
            let state = assembly::State::<RestrictedExcitedStateGradientResult, 2>::new(
                solved.gradient,
                [&p, &p],
                [&x, &mx],
                [&y, &my],
            );
            assembly::assemble(
                molecule,
                &ks.overlap,
                state,
                &r,
                &op,
                integral,
                coupled,
                budget,
                with_ir,
            )?
        } else {
            let p = solved.gradient.difference_density.clone();
            let mut state = assembly::State::<_, 1>::new(
                solved.gradient,
                [&p],
                [&solved.plus],
                [&solved.minus],
            );
            state.optics = optics;
            assembly::assemble(
                molecule,
                &ks.overlap,
                state,
                &r,
                &op,
                integral,
                coupled,
                budget,
                with_ir,
            )?
        };
        if i == 0 {
            result.timings.gradient_seconds = gradient_seconds;
            result.timings.setup_seconds += setup_seconds;
            result.timings.total_seconds = start.elapsed().as_secs_f64();
        } else {
            result.timings.total_seconds = probe.elapsed().as_secs_f64();
        }
        results.push(result);
    }
    Ok(results)
}

/// Validate physical tolerances before tightening numerical thresholds for
/// a second derivative. Share this contract across both spin conventions.
fn response_settings(
    scf: &RksOptions,
    options: &ExactResponseOptions,
) -> Result<(RksOptions, ExactResponseOptions, MemoryBudget)> {
    // Tighten tolerances only after validating the originals. In
    // particular, f64::min would silently replace a NaN by the cap.
    ensure!(
        options.number_of_roots != Some(0) && options.davidson_max_iterations > 0,
        "an analytical state Hessian requires a positive root count and iteration limit"
    );
    ensure!(
        !(options.response_mode == ExactResponseMode::Coupled
            && options.solver == super::super::types::ExactResponseSolver::DavidsonLowMemory),
        "low-memory Davidson is restricted to TDA"
    );
    for (name, tolerance) in [
        ("reference energy", scf.energy_tolerance),
        ("reference density", scf.density_tolerance),
        ("reference orbital gradient", scf.orbital_gradient_tolerance),
        ("response eigenpair", options.davidson_tolerance),
        ("response stability", options.stability_tolerance),
        ("gradient response", options.gradient_response_tolerance),
        ("Z-vector", options.zvector_tolerance),
    ] {
        ensure!(
            tolerance.is_finite() && tolerance > 0.,
            "invalid {name} tolerance for an analytical state Hessian"
        );
    }
    let mut settings = scf.clone();
    let mut opts = options.clone();
    // Bound first-order errors before they enter the stationary Hessian.
    // Always retain a tighter user threshold.
    settings.max_memory_mb = scf.max_memory_mb.min(opts.max_memory_mb);
    opts.max_memory_mb = settings.max_memory_mb;
    settings.energy_tolerance = settings.energy_tolerance.min(1e-11);
    settings.density_tolerance = settings.density_tolerance.min(1e-9);
    settings.orbital_gradient_tolerance = settings.orbital_gradient_tolerance.min(1e-9);
    opts.gradient_response_tolerance = opts.gradient_response_tolerance.min(1e-9);
    opts.zvector_tolerance = opts.zvector_tolerance.min(1e-9);
    let budget = MemoryBudget::from_megabytes(opts.max_memory_mb)?;
    Ok((settings, opts, budget))
}
