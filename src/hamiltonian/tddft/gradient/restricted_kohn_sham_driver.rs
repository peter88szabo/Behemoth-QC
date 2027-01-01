//! The production closed-shell Kohn-Sham excited-state gradient.
//!
//! The restricted counterpart of
//! [`super::unrestricted_kohn_sham_driver`]: one call takes a molecule, a
//! functional name and a root index, and returns that state's gradient
//! together with the properties that come nearly free alongside it.
//!
//! # Why this exists when the unrestricted driver already works
//!
//! A closed-shell molecule can be run through the unrestricted driver, and the
//! answer is right. It is simply about twice the work it needs to be, in
//! several places at once:
//!
//! * The response eigenproblem lives in `n_occupied x n_virtual` per spin, so
//!   the unrestricted configuration space is twice the restricted singlet one.
//!   Every Davidson-style iteration carries twice the vectors.
//! * Each kernel application asks LibXC for spin-resolved derivatives -- three
//!   `v2rho2` components rather than one -- and contracts all of them.
//! * The ground-state SCF is itself doubled.
//!
//! UKS excitation energies can interleave the two spin sectors.
//! A restricted root index counts only the requested multiplicity.
//! Triplets use the spin-odd kernel for the transition and the
//! charge kernel for orbital relaxation. The triplet transition
//! density gives no Hartree or reaction field, while the central
//! reference still feels both.
//!
//! # The normalisation, which is the one thing not shared
//!
//! Quantities quadratic in the response amplitudes carry twice the weight here
//! that they do unrestricted -- see
//! [`super::restricted_excited_state_xc`] for why. Concretely
//! [`KERNEL_TERM_WEIGHT`] is one half rather than one quarter, and the
//! operator's `third_derivative_weight` is one rather than one quarter (the
//! trait's default, which the restricted operator takes unchanged).
//!
//! Both values were pinned by the finite-difference test in
//! `kohn_sham_tests.rs` before this driver existed, so this module inherits
//! them rather than re-deriving them. The test
//! `the_restricted_and_unrestricted_gradients_agree` checks the two paths
//! against each other, which exercises every one of these constants at once.

use super::state_target::Target;
use anyhow::{ensure, Context, Result};
use ndarray::Array2;

use super::super::coupled_operator::{CoupledOperator, RestrictedAoCoupledOperator};
use super::super::integral_source::PreparedIntegrals;
use super::response_solver::{solve_coupled_gradient, solver_name};
use super::super::types::{
    ExactReferenceMethod, ExactResponseMode, ExactResponseOptions, ExactSpinChannel,
};
use super::driver::spin_adapted_gradient;
use super::excited_state_xc::{ExcitedStateXc,GgaExcitedStateXc,LdaExcitedStateXc,MggaExcitedStateXc};
use super::tda::solve_tamm_dancoff_from;
use super::timings::ExcitedStateGradientTimings;
use super::restricted_excited_state_xc::{
    RestrictedExcitedStateXc, RestrictedGgaExcitedStateXc, RestrictedLdaExcitedStateXc,
    RestrictedMggaExcitedStateXc,
};
use super::{energy_weighted_density, relaxed_difference_density, ZVectorOptions};
use crate::correlation::dft::functionals::{
    libxc_semilocal_family, LibxcSemilocalFamily, LibxcAssembledMgga, LibxcGga, LibxcGgaPair, LibxcHybridGga, LibxcLda,
    LibxcLdaPair,
};
use crate::correlation::dft::{
    restricted_kohn_sham_gga_gradient, restricted_kohn_sham_hybrid_gga_gradient,
    restricted_kohn_sham_lda_gradient_with_functional,
    BeckePartition, MolecularGrid, PreparedGgaXcIntegrator, PreparedMggaXcIntegrator,
    PreparedXcIntegrator, RksOptions, RksResult,
};
use super::derivative_integrals::{separate_reference, DerivativeIntegrals};
use super::lagrangian::GradientKernels;
use crate::molecule::Molecule;
use crate::properties::charge_transfer_distance::{
    charge_transfer_diagnostic, ChargeTransferDiagnostic,
};
use crate::properties::natural_transition_orbitals::{
    transition_orbital_diagnostic, NaturalTransitionOrbitals,
};

use super::unrestricted_kohn_sham_driver::ExcitedStateDipole;

/// Everything the excited-state terms need to know about a continuum.
///
/// Mirrors the unrestricted driver's context of the same name; kept separate
/// because the two drivers are otherwise independent and a shared type would
/// couple them for no benefit.
pub(crate) struct RestrictedContinuumContext<'a> {
    pub solvation: &'a crate::solvation::ContinuumSolvation,
    /// The accepted ground state, including the actual SCF field and energy.
    pub ground: &'a crate::solvation::ContinuumResult,
    /// The response of the field to a density change.
    pub field: &'a crate::solvation::ReactionFieldResponse,
    /// Weight of the transition-density solvation term.
    pub transition_weight: f64,
}

/// Weight of the transition-density solvation term for a restricted
/// reference.
///
/// One, twice the unrestricted half, and **derived** rather than measured.
///
/// [`crate::solvation::excited_state_solvation_gradient`] takes a single total
/// transition density in both paths, so the two weights are related by nothing
/// more than how that density is built. Unrestricted hands it the spin sum of
/// the two symmetrised blocks; on a closed shell each block is the restricted
/// amplitude over `sqrt(2)`, so the density it receives is
/// `2 * T / sqrt(2) = sqrt(2) T` where `T` is what the restricted path hands
/// it. The term is quadratic in that density, so the unrestricted call is
/// already `(sqrt(2))^2 = 2` times the restricted one, and its weight of one
/// half corresponds to a restricted weight of one.
const CONTINUUM_TRANSITION_WEIGHT: f64 = 1.0;

/// Weight of Eq. (25)'s `f_xc^(xi)` term for a restricted reference.
///
/// One half, twice the unrestricted quarter. The factor is the amplitude
/// normalisation discussed in the module documentation, and this value is the
/// one the finite-difference test in `kohn_sham_tests.rs` confirms.
const KERNEL_TERM_WEIGHT: f64 = 0.5;


/// Normalisation of the transition density when it is contracted with a
/// one-electron operator.
///
/// Derived, not fitted. Two factors meet here and partly cancel.
///
/// The closed-shell singlet transition dipole carries a spin-adaptation
/// `sqrt(2)`:
///
/// ```text
/// mu = sqrt(2) sum_ia (X+Y)_ia d_ia  =  sqrt(2) T
/// ```
///
/// while the transition density used throughout is symmetrised, `h + h^T`,
/// and the dipole matrices are symmetric, so contracting it gives `2 T` rather
/// than `T`. The factor that turns the second into the first is therefore
/// `sqrt(2) / 2 = 1 / sqrt(2)`.
///
/// Cross-check against the unrestricted path, whose own constant is validated
/// against ORCA: on a closed shell each unrestricted spin block is the
/// restricted amplitude over `sqrt(2)`, so its `0.5 * sum over two spins`
/// gives `0.5 * 2 * (2 T / sqrt(2)) = sqrt(2) T`. The two agree, which is what
/// `the_restricted_and_unrestricted_gradients_agree` checks numerically.
const TRANSITION_DIPOLE_NORM: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// A closed-shell excited state: its gradient, and what comes with it.
#[derive(Debug, Clone)]
pub struct RestrictedExcitedStateGradientResult {
    /// Which root, counting from zero, in the requested spin channel.
    pub root: usize,
    /// The excitation energy, in hartree.
    pub excitation_energy: f64,
    /// The ground-state total energy the excitation is measured from.
    pub ground_state_energy: f64,
    /// The gradient of `ground_state_energy + excitation_energy`, in hartree
    /// per bohr: the excited state's own gradient, which is what a geometry
    /// optimisation or a dynamics step wants.
    pub total: Vec<[f64; 3]>,
    /// With fixed external charges, explicit embedding contributions to
    /// d(E₀ + Ω)/dR in Eh/bohr. The QM rows are already in `total`. Site
    /// rows are the full state gradients in input order. For vacuum and
    /// a polarizable continuum there are no external-site rows.
    pub embedding: Option<crate::embedding::EmbeddingGradient>,
    /// The gradient of the excitation energy alone.
    pub excitation: Vec<[f64; 3]>,
    /// The electric transition dipole to this root, in atomic units.
    ///
    /// Its overall sign is arbitrary -- the response solver fixes each root's
    /// phase only up to one -- so compare magnitudes, or relative signs of
    /// components within one root, never the sign against another program's.
    pub transition_dipole: [f64; 3],
    /// The dimensionless oscillator strength, `(2/3) omega |mu|^2`.
    pub oscillator_strength: f64,
    /// Eq. (25) term by term, for diagnostics.
    pub one_electron: Vec<[f64; 3]>,
    pub overlap: Vec<[f64; 3]>,
    pub two_electron: Vec<[f64; 3]>,
    pub exchange_correlation: Vec<[f64; 3]>,
    /// How much of the relaxed difference density comes from orbital
    /// relaxation. Furche warns this "is often of the same order of magnitude
    /// as the unrelaxed part", so it is reported rather than assumed small.
    pub relaxation_weight: f64,
    /// The state's permanent dipole, and the ground state's.
    pub dipole: ExcitedStateDipole,
    /// Where the excitation moves charge from and to. A large distance from a
    /// semilocal functional is the warning that the state is a long-range
    /// charge transfer the functional cannot describe.
    /// An undefined centroid is reported here without invalidating the force.
    pub charge_transfer: ChargeTransferDiagnostic,
    /// The natural transition orbitals: which orbitals the excitation actually
    /// connects. One set, not two -- the spin blocks of a closed-shell singlet
    /// are identical.
    pub natural_transition_orbitals: NaturalTransitionOrbitals,
    /// Wall-clock breakdown of every stage, reported by default.
    pub timings: ExcitedStateGradientTimings,
    /// The spin-summed relaxed difference density `P`, in the AO basis. Any
    /// one-electron property follows as
    /// `<O>_excited = <O>_ground + trace(P O)`.
    pub difference_density: Array2<f64>,
}

/// Closed-shell spin-adapted gradient in vacuum or a fixed external field.
/// External sites receive d(E₀ + Ω)/dR in the returned embedding gradient.
/// The functional is a LibXC name or an exchange+correlation pair. The
/// response root is zero-based. The result includes both d(omega)/dR and
/// d(E0+omega)/dR in Hartree/bohr, plus the relaxed permanent dipole.
/// For fitted response `auxiliary_basis` must match its fitting basis.
/// The SCF can have a separate fitting domain or use exact ERIs. For
/// library calls with exact response the auxiliary argument is unused.
pub fn restricted_kohn_sham_excited_state_gradient(
    molecule: &mut Molecule,
    rks_options: &RksOptions,
    response_options: &ExactResponseOptions,
    functional_specification: &str,
    auxiliary_basis: &str,
    root: usize,
) -> Result<RestrictedExcitedStateGradientResult> {
    response_options.validate_gradient_solver()?;
    ensure!(
        response_options.solvent_response.is_none()
            && molecule.method.polarizable_continuum.is_none(),
        "a continuum gradient requires the in-continuum driver and a reaction-field kernel"
    );
    excited_state_gradient_inner(
        molecule,
        rks_options,
        response_options,
        functional_specification,
        auxiliary_basis,
        root,
        None,
    )
}

/// The excited-state gradient of a closed-shell Kohn-Sham reference in a
/// polarizable continuum.
///
/// The reference is converged self-consistently with the reaction field first,
/// and the field is then attached to the response operator -- which reaches
/// the excitation itself, the Lagrangian and the Z-vector equation together,
/// since all three are built from that one operator.
///
/// `treatment` must be [`crate::solvation::SolventResponse::Equilibrium`]. A
/// stable excited-state geometry implies a solvent relaxed around it, and the
/// non-equilibrium gradient is not implemented here (nor in PySCF; ORCA
/// silently substitutes equilibrium for it, which is how a user ends up
/// reporting numbers they did not ask for).
#[allow(clippy::too_many_arguments)]
pub fn restricted_kohn_sham_excited_state_gradient_in_continuum(
    molecule: &mut Molecule,
    rks_options: &RksOptions,
    response_options: &ExactResponseOptions,
    functional_specification: &str,
    auxiliary_basis: &str,
    root: usize,
    solvation: &crate::solvation::ContinuumSolvation,
    epsilon: f64,
    scaling: crate::solvation::conductor::Scaling,
    treatment: crate::solvation::SolventResponse,
) -> Result<RestrictedExcitedStateGradientResult> {
    let (ks, solved) = semilocal_root_in_continuum(
        molecule,
        rks_options,
        response_options,
        functional_specification,
        auxiliary_basis,
        root.into(),
        solvation,
        epsilon,
        scaling,
        treatment,
    )?;
    drop(ks);
    Ok(solved.gradient)
}

/// Retain the converged equilibrium SCF frame and both amplitudes for
/// second derivatives. This uses exactly the gradient's state selection,
/// field residual checks and free energy reference.
#[allow(clippy::too_many_arguments)]
pub(super) fn semilocal_root_in_continuum(
    molecule: &mut Molecule,
    rks_options: &RksOptions,
    response_options: &ExactResponseOptions,
    functional_specification: &str,
    auxiliary_basis: &str,
    root: Target,
    solvation: &crate::solvation::ContinuumSolvation,
    epsilon: f64,
    scaling: crate::solvation::conductor::Scaling,
    treatment: crate::solvation::SolventResponse,
) -> Result<(RksResult, SolvedRoot)> {
    ensure!(
        rks_options.grid_response
            && response_options.spin_channel != ExactSpinChannel::Unrestricted
            && !functional_specification.trim().is_empty(),
        "restricted solvent derivatives need a moving grid, RKS and a functional"
    );
    response_options.validate_gradient_solver()?;
    // The continuum SCF installs its own field. Overwriting a fixed
    // external potential would change the physical system being solved.
    ensure!(
        molecule.method.coulomb_embedding.is_none()
            || molecule.method.polarizable_continuum.is_some(),
        "a continuum TDDFT gradient cannot replace fixed external charges"
    );
    ensure!(
        treatment == crate::solvation::SolventResponse::Equilibrium,
        "an excited-state gradient in a continuum requires the equilibrium treatment: a \
         stable excited-state geometry implies a solvent relaxed around it, and the \
         non-equilibrium gradient is not implemented here (nor in PySCF, and ORCA silently \
         substitutes equilibrium for it). Use the equilibrium treatment, or ask only for \
         excitation energies."
    );
    ensure!(
        response_options.solvent_response == Some(treatment),
        "`ExactResponseOptions::solvent_response` must be set to the same treatment this \
         call uses, so that the response path and its environment guard agree"
    );

    // Converge the reference and the reaction field against each other first.
    // This leaves the final field installed on the molecule, so the inner
    // driver's own ground-state solve runs in exactly that field.
    let converged = crate::solvation::restricted_in_continuum(
        molecule,
        solvation,
        rks_options.basis_representation,
        epsilon,
        scaling,
        |mol| mol.density_functional_closed_shell_libxc(rks_options, functional_specification),
    )?;
    // The energy derivative assumes stationarity with respect to the
    // surface charges as well as the orbitals. An inner SCF can converge
    // even when the last permitted outer update still changes the field.
    ensure!(
        converged.continuum.converged,
        "the continuum reaction field did not converge in {} outer iterations. \
         An equilibrium excited-state gradient requires a converged field.",
        converged.continuum.outer_iterations
    );

    let field = crate::solvation::ReactionFieldResponse::new(
        molecule,
        solvation.cavity(),
        rks_options.basis_representation,
        epsilon,
        scaling,
        treatment,
    )?;
    let context = RestrictedContinuumContext {
        solvation,
        ground: &converged.continuum,
        field: &field,
        transition_weight: CONTINUUM_TRANSITION_WEIGHT,
    };
    let (ks, mut result) = semilocal_root(
        molecule,
        rks_options,
        response_options,
        functional_specification,
        auxiliary_basis,
        root,
        Some(&context),
    )?;

    // The inner driver verified the repeated SCF and added the
    // solvent terms using that SCF's density. Report G₀ + Ω.
    result.gradient.ground_state_energy = converged.continuum.free_energy;
    for other in &mut result.probes {
        other.gradient.ground_state_energy = converged.continuum.free_energy;
    }
    Ok((ks, result))
}

#[allow(clippy::too_many_arguments)]
fn excited_state_gradient_inner(
    molecule: &mut Molecule,
    rks_options: &RksOptions,
    response_options: &ExactResponseOptions,
    functional_specification: &str,
    auxiliary_basis: &str,
    root: usize,
    continuum: Option<&RestrictedContinuumContext<'_>>,
) -> Result<RestrictedExcitedStateGradientResult> {
    ensure!(
        rks_options.grid_response,
        "a restricted excited-state gradient needs `grid_response = true`: both \
         exchange-correlation terms differentiate the Becke quadrature weights, and without \
         the ground-state half doing the same the two are inconsistent."
    );
    ensure!(
        response_options.spin_channel != ExactSpinChannel::Unrestricted,
        "an unrestricted state requires the UKS driver"
    );
    ensure!(
        functional_specification.trim().len() > 0,
        "a functional specification is required"
    );

    semilocal_root(
        molecule,
        rks_options,
        response_options,
        functional_specification,
        auxiliary_basis,
        root.into(),
        continuum,
    )
    .map(|(_, solved)| solved.gradient)
}

/// Normalized central root. Keep both X+Y and X-Y in the actual orbital
/// gauge of the force calculation so a Hessian never reselects an eigenstate.
pub(super) struct SolvedRoot {
    pub gradient: RestrictedExcitedStateGradientResult,
    /// Remaining diagonal states followed by pairwise polarization probes.
    /// All use one common SCF and one diagonalization at this geometry.
    pub probes: Vec<Self>,
    pub plus: Array2<f64>,
    pub minus: Array2<f64>,
}

/// Return the central SCF, relaxed force and eigenvectors together.
/// Inputs use a zero-based spin-adapted root and the resolved LibXC name.
pub(super) fn semilocal_root(
    molecule: &mut Molecule,
    rks_options: &RksOptions,
    response_options: &ExactResponseOptions,
    functional_specification: &str,
    auxiliary_basis: &str,
    root: Target,
    continuum: Option<&RestrictedContinuumContext<'_>>,
) -> Result<(RksResult, SolvedRoot)> {
    // Local functionals go through the LDA machinery, which has its own LibXC
    // handle and its own third derivatives. Routing them through the GGA path
    // would give the same numbers after evaluating a great many AO gradients
    // and multiplying every one by zero.
    let lowered = functional_specification.to_ascii_lowercase();
    if lowered.starts_with("lda_") {
        return lda_path(
            molecule,
            rks_options,
            response_options,
            functional_specification,
            auxiliary_basis,
            root,
            continuum,
        );
    }

    // Resolve the rung before splitting an exchange/correlation pair.
    // The full semilocal tau kernel enters on the grid, including all
    // hybrid scales. For a fixed range kernel, the ERIs already carry
    // both exact-exchange coefficients, hence the factor one below.
    if matches!(
        libxc_semilocal_family(functional_specification)?,
        LibxcSemilocalFamily::Mgga | LibxcSemilocalFamily::HybridMgga
    ) {
        let (functional, ax, range) = LibxcAssembledMgga::for_response(functional_specification)?;
        if range.is_some() {
            ensure!(rks_options.range_cholesky_threshold.is_none()
                && !response_options.integral_source.is_fitted()
                && matches!(rks_options.two_electron_mode, crate::correlation::dft::DftTwoElectronMode::Exact),
                "range-separated meta-GGA derivatives require fixed omega and exact ERIs");
        }
        let ground = molecule
            .density_functional_closed_shell_libxc_gradient(rks_options, functional_specification)
            .context("the restricted meta-GGA ground-state force failed")?;
        ensure!(
            ground.rks.range_separation == range
                && (ground.rks.exact_exchange_fraction - ax).abs() < 1e-12,
            "meta-GGA SCF and response exchange operators differ"
        );
        return mgga_assemble(
            molecule,
            rks_options,
            response_options,
            ground,
            &functional,
            functional_specification,
            if range.is_some() { 1. } else { ax },
            auxiliary_basis,
            root,
            continuum,
        );
    }
    if let Some((exchange, correlation)) = functional_specification.split_once('+') {
        let pair = LibxcGgaPair::new(exchange.trim(), correlation.trim()).with_context(|| {
            format!("`{functional_specification}` is not a pair of LibXC GGA functionals")
        })?;
        let ground = restricted_kohn_sham_gga_gradient(
            molecule,
            rks_options,
            pair.clone(),
            functional_specification,
        )
        .context("the restricted GGA ground state failed")?;
        return gga_assemble(
            molecule,
            rks_options,
            response_options,
            ground,
            &pair,
            functional_specification,
            0.0,
            auxiliary_basis,
            root,
            continuum,
        );
    }

    // Range-separated exchange is weighted at integral generation.
    // The operator must apply unit weight to that already screened tensor.
    match LibxcHybridGga::new_for_scf(functional_specification) {
        Ok(hybrid) => {
            let (exact_exchange, ground) = if let Some(kernel) = hybrid.range_separation() {
                ensure!(
                    rks_options.range_cholesky_threshold.is_none()
                        && !response_options.integral_source.is_fitted()
                        && matches!(rks_options.two_electron_mode, crate::correlation::dft::DftTwoElectronMode::Exact)
                        && hybrid.vv10_parameters()?.is_none(),
                    "range-separated gradients require fixed omega, exact ERIs and no VV10"
                );
                let ground = molecule.density_functional_closed_shell_libxc_gradient(
                    rks_options, functional_specification,
                ).context("range-separated GGA ground-state force failed")?;
                ensure!(ground.rks.range_separation == Some(kernel),
                    "SCF and response range separation differ");
                (1.0, ground)
            } else {
                let hybrid = LibxcHybridGga::new(functional_specification)?;
                let ax = hybrid.exact_exchange_fraction();
                let ground = restricted_kohn_sham_hybrid_gga_gradient(
                    molecule, rks_options, hybrid, functional_specification, ax,
                ).context("the restricted hybrid-GGA ground state failed")?;
                (ax, ground)
            };
            gga_assemble(
                molecule,
                rks_options,
                response_options,
                ground,
                &hybrid,
                functional_specification,
                exact_exchange,
                auxiliary_basis,
                root,
                continuum,
            )
        }
        Err(_) => {
            let gga = LibxcGga::new(functional_specification).with_context(|| {
                format!("`{functional_specification}` is not a LibXC GGA or hybrid GGA")
            })?;
            let ground = restricted_kohn_sham_gga_gradient(
                molecule,
                rks_options,
                gga.clone(),
                functional_specification,
            )
            .context("the restricted GGA ground state failed")?;
            gga_assemble(
                molecule,
                rks_options,
                response_options,
                ground,
                &gga,
                functional_specification,
                0.0,
                auxiliary_basis,
                root,
                continuum,
            )
        }
    }
}

/// Builds the GGA integrator and hands over to [`assemble`].
#[allow(clippy::too_many_arguments)]
fn gga_assemble<F>(
    molecule: &mut Molecule,
    rks_options: &RksOptions,
    response_options: &ExactResponseOptions,
    ground: crate::correlation::dft::RksGradientResult,
    functional: &F,
    specification: &str,
    exact_exchange: f64,
    auxiliary_basis: &str,
    root: Target,
    continuum: Option<&RestrictedContinuumContext<'_>>,
) -> Result<(RksResult, SolvedRoot)>
where
    F: crate::correlation::dft::functionals::GgaThirdDerivativeFunctional
        + crate::correlation::dft::functionals::GgaFunctional
        + Clone,
{
    let rks = &ground.rks;
    let grid = MolecularGrid::build(molecule, &rks_options.grid)?;
    let integrator = PreparedGgaXcIntegrator::new(
        molecule,
        rks.basis_representation,
        grid,
        functional.clone(),
        rks_options.max_memory_mb,
    )?;
    let prepared = integrator
        .prepare_restricted_kernel_action(&rks.density)
        .context("failed to prepare the fixed-density GGA response kernel")?;
    let xc = RestrictedGgaExcitedStateXc {
        integrator: &integrator,
        prepared,
        functional,
        density: &rks.density,
    };
    // A charge-only derivative cannot supply the longitudinal spin
    // kernel. Reuse the same quadrature and one-spin projector D/2.
    let half = &rks.density * 0.5;
    let spin = if response_options.spin_channel == ExactSpinChannel::Triplet {
        Some(GgaExcitedStateXc {
            integrator: &integrator,
            functional,
            alpha_density: &half,
            beta_density: &half,
            prepared: integrator.prepare_unrestricted_kernel_action(&half, &half)?,
        })
    } else {
        None
    };
    let solved = assemble(
        molecule,
        rks_options,
        response_options,
        rks,
        &ground.gradient,
        &ground,
        &xc,
        spin.as_ref().map(|s| s as &dyn ExcitedStateXc),
        if exact_exchange == 0. {
            ExactReferenceMethod::Gga
        } else {
            ExactReferenceMethod::HybridGga
        },
        specification,
        exact_exchange,
        auxiliary_basis,
        root,
        continuum,
    )?;
    Ok((ground.rks, solved))
}

/// Prepare a singlet tau-dependent force and retain the converged RKS
/// orbitals with both normalized response amplitudes for differentiation.
/// The quadrature follows the SCF atom centers. The kernel and K[Q,Q]
/// are in total-density units, with tau = grad(phi).grad(phi)/2. The
/// nonlocal exchange coefficient is unity for preweighted range kernels.
/// The returned energy and gradient are in Eh and Eh/bohr, respectively.
#[allow(clippy::too_many_arguments)]
fn mgga_assemble<F>(
    molecule: &mut Molecule,
    rks_options: &RksOptions,
    response_options: &ExactResponseOptions,
    ground: crate::correlation::dft::RksGradientResult,
    functional: &F,
    specification: &str,
    exact_exchange: f64,
    auxiliary_basis: &str,
    root: Target,
    continuum: Option<&RestrictedContinuumContext<'_>>,
) -> Result<(RksResult, SolvedRoot)>
where
    F: crate::correlation::dft::functionals::MggaThirdDerivativeFunctional + Clone,
{
    let rks = &ground.rks;
    let grid = MolecularGrid::build(molecule, &rks_options.grid)?;
    let integrator = PreparedMggaXcIntegrator::new(
        molecule,
        rks.basis_representation,
        grid,
        functional.clone(),
        rks_options.max_memory_mb,
    )?;
    let xc = RestrictedMggaExcitedStateXc {
        integrator: &integrator,
        functional,
        density: &rks.density,
    };
    // A charge-only derivative cannot supply the longitudinal spin
    // kernel. Reuse the same quadrature and one-spin projector D/2.
    let half = &rks.density * 0.5;
    let spin = if response_options.spin_channel == ExactSpinChannel::Triplet {
        Some(MggaExcitedStateXc {
            integrator: &integrator,
            functional,
            alpha_density: &half,
            beta_density: &half,
        })
    } else {
        None
    };
    let solved = assemble(
        molecule,
        rks_options,
        response_options,
        rks,
        &ground.gradient,
        &ground,
        &xc,
        spin.as_ref().map(|s| s as &dyn ExcitedStateXc),
        if exact_exchange == 0. {
            ExactReferenceMethod::Mgga
        } else {
            ExactReferenceMethod::HybridMgga
        },
        specification,
        exact_exchange,
        auxiliary_basis,
        root,
        continuum,
    )?;
    Ok((ground.rks, solved))
}

/// Everything from the converged reference to the finished gradient.
///
/// The method tag records the reference family in the response operator.
/// The grid action itself comes from `xc`. For separated hybrids the
/// exchange operator already has the short- and long-range coefficients.
#[allow(clippy::too_many_arguments)]
fn assemble(
    molecule: &Molecule,
    rks_options: &RksOptions,
    response_options: &ExactResponseOptions,
    rks: &RksResult,
    ground_state_gradient: &[[f64; 3]],
    ground_result: &crate::correlation::dft::RksGradientResult,
    xc: &(dyn RestrictedExcitedStateXc + Send + Sync),
    spin_xc: Option<&dyn ExcitedStateXc>,
    method: ExactReferenceMethod,
    specification: &str,
    exact_exchange: f64,
    auxiliary_basis: &str,
    root: Target,
    continuum: Option<&RestrictedContinuumContext<'_>>,
) -> Result<SolvedRoot> {
    ensure!(rks.converged, "the restricted Kohn-Sham reference must converge");
    // The restricted capability includes native unpolarized partials
    // for functionals where the bundled LibXC stops at lower order.
    ensure!(
        spin_xc.map_or_else(
            || xc.supports_third_derivatives(),
            |x| x.supports_third_derivatives()
        ),
        "No analytic third derivatives are available for `{specification}`, which an \
         excited-state gradient needs. Excitation energies do not need them, so this \
         functional can still be used for a response calculation."
    );
    let atoms = molecule.atom.len();
    ensure!(atoms > 0, "an excited-state gradient needs atoms");
    ensure!(
        ground_state_gradient.len() == atoms,
        "the ground-state gradient covers {} atoms, expected {atoms}",
        ground_state_gradient.len()
    );

    let started = std::time::Instant::now();
    let mut phase = std::time::Instant::now();
    // The gradient SCF has just been repeated in the accepted field.
    // Verify its energy and both surface residuals before tracking any
    // roots. Tessera motion and conductor deformation must use the same
    // ground density as the fixed-charge part of this derivative.
    let ground_solvation = if let Some(context) = continuum {
        context.solvation.check_field_energy(context.ground, rks.total_energy)?;
        Some(context.solvation.gradient(
            &mut molecule.clone(),
            rks.basis_representation,
            &rks.density,
            &context.ground.charges,
        )?)
    } else {
        None
    };
    let ground_solvation_seconds = phase.elapsed().as_secs_f64();
    phase = std::time::Instant::now();
    let integrals = PreparedIntegrals::prepare_for_range(
        molecule,
        rks.basis_representation,
        rks.packed_ao_electron_repulsion_integrals.as_ref(),
        response_options,
        rks.range_separation,
    )?;
    let response_integral_seconds = phase.elapsed().as_secs_f64();
    phase = std::time::Instant::now();

    let reference = separate_reference(
        molecule,
        rks_options,
        rks.packed_ao_electron_repulsion_integrals.as_ref(),
        &response_options.integral_source,
        &integrals,
        auxiliary_basis,
    )?;
    // Only the two-electron model can differ. The orbital basis, XC
    // functional, spin convention and equilibrium solvent stay identical
    // in the excitation equation and the orbital stationarity equation.
    // The excitation is longitudinal spin density (alpha - beta) in
    // the triplet sector. Its *orbital* response is still a charge
    // response of the closed-shell ground state. Kxc[t,t] has even
    // spin parity and therefore enters the charge Z-vector equation.
    let triplet = response_options.spin_channel == ExactSpinChannel::Triplet;
    ensure!(
        spin_xc.is_some() == triplet,
        "incorrect spin kernel for restricted response"
    );
    let make_operator = |source, spin: ExactSpinChannel| {
        let operator = RestrictedAoCoupledOperator::new(
            method,
            &rks.orbital_energies,
            rks.occupied_orbitals,
            &rks.molecular_orbitals,
            source,
            spin,
            exact_exchange,
            move |directions: &[Array2<f64>]| {
                if spin == ExactSpinChannel::Triplet {
                    let kernel = spin_xc.context("triplet response requires polarized XC")?;
                    directions
                        .iter()
                        .map(|d| {
                            let t = d * 0.5;
                            let (a, b) = kernel.apply_kernel(&t, &(-&t))?;
                            Ok((a - b) * 0.5)
                        })
                        .collect()
                } else {
                    xc.apply_kernel_block(directions)
                }
            },
        )?
        .with_third_derivative(|transition: &Array2<f64>| {
            if let Some(kernel) = spin_xc {
                let t = transition * 0.5;
                let (a, b) = kernel.apply_third_derivative(&t, &(-&t))?;
                Ok((a + b) * 0.5)
            } else {
                xc.apply_third_derivative(transition)
            }
        });
        Ok::<_, anyhow::Error>(match continuum {
            None => operator,
            Some(_) if spin == ExactSpinChannel::Triplet => operator,
            Some(context) => operator.with_reaction_field(
                |density: &Array2<f64>| context.field.apply(density),
            ),
        })
    };
    let operator = make_operator(&integrals, response_options.spin_channel)?;
    let reference_operator = if triplet || reference.is_some() {
        Some(make_operator(
            reference.as_ref().unwrap_or(&integrals),
            ExactSpinChannel::Singlet,
        )?)
    } else {
        None
    };
    let kernels = GradientKernels {
        response: &operator,
        reference: reference_operator.as_ref().unwrap_or(&operator),
    };

    let operator_setup_seconds = phase.elapsed().as_secs_f64();
    phase = std::time::Instant::now();

    let (n_occupied, n_virtual) = (
        operator.occupied_orbitals().ncols(),
        operator.virtual_orbitals().ncols(),
    );

    // Tamm-Dancoff is `Y = 0`, so `(X+Y)` and `(X-Y)` are the same vector and
    // the RPA normalisation `<X+Y|X-Y> = 1` is met by the Davidson solver's
    // own orthonormality. Everything downstream -- the difference density, the
    // Z-vector equation, the energy-weighted density, the two-particle
    // contraction -- is the coupled code, reused unchanged.
    let casida_iterations;
    let casida_residual;
    // Molecular dynamics: start vectors extrapolated from the previous steps
    // (guess_extrapolation.rs); the converged roots are recorded afterwards.
    // A tracking window may exceed the number of particle-hole pairs
    // in a small basis. Only truncate the search window, never the state
    // requested by the caller.
    let available = n_occupied * n_virtual;
    let target=root;
    let root=target.first;
    ensure!(root < available, "requested zero-based root {root} exceeds the {available} available excitations");
    let mut root = root;
    let mut solve_roots = root + 1;
    solve_roots = solve_roots.max(target.window(available)?);
    target.check_storage(
        rks.overlap.nrows(),
        available,
        3 * molecule.natoms,
        response_options.max_memory_mb,
    )?;
    if response_options.root_following.is_some() {
        let window = response_options.number_of_roots.unwrap_or(root + 1).min(available);
        // Keep one outside state as a boundary check. Its gradient
        // cannot be returned as if it were inside the requested window.
        solve_roots = solve_roots.max(window.saturating_add(1).min(available));
    }
    let trajectory = molecule.method.tddft_guess_history.clone();
    let frame = match &trajectory {
        Some(_) => Some(super::super::guess_extrapolation::current_frame(molecule, &rks.overlap, &rks.molecular_orbitals)?),
        None => None,
    };
    let start_vectors = match (&trajectory, &frame) {
        (Some(history), Some((descriptor, lowdin))) => {
            let mut history = history.lock().map_err(|_| anyhow::anyhow!("TDDFT guess history poisoned"))?;
            let predicted = history.predict(descriptor, std::slice::from_ref(lowdin), &[n_occupied], solve_roots);
            match (predicted, history.extrapolate) {
                (Some(predicted), true) => Some(super::super::guess_extrapolation::start_vectors(
                    &predicted,
                    response_options.response_mode == ExactResponseMode::Tda,
                )),
                _ => None,
            }
        }
        _ => None,
    };
    let mut recorded_roots: Vec<(Vec<Array2<f64>>, Vec<Array2<f64>>)> = Vec::new();
    let probes;
    let (excitation_energy, x_plus_y, x_minus_y) = match response_options.response_mode {
        ExactResponseMode::Tda => {
            let solution = solve_tamm_dancoff_from(
                &operator,
                solve_roots,
                response_options,
                start_vectors.as_ref(),
            )
                .with_context(|| format!("the restricted TDA solve failed for root {root}"))?;
            ensure!(
                solution.excitation_energies.len() > root,
                "the TDA solve returned {} roots, which does not reach root {root}",
                solution.excitation_energies.len()
            );
            casida_iterations = solution.iterations;
            casida_residual = solution.maximum_residual;
            if let Some(tracker) = &response_options.root_following {
                ensure!(solution.excitation_energies.len() >= solve_roots,
                    "root-following window exceeds the available response states; reduce @tddft roots");
                let roots = (0..solve_roots).map(|k| Ok(vec![Array2::from_shape_vec(
                    (n_occupied,n_virtual),solution.amplitudes.column(k).to_vec())?])).collect::<Result<Vec<_>>>()?;
                root = super::super::root_following::select_response(tracker,
                    super::super::state_overlap::ResponseWavefunction::new(
                        vec![operator.occupied_orbitals().clone()],vec![operator.virtual_orbitals().clone()],
                        roots,molecule,rks.basis_representation==crate::hamiltonian::hartree_fock::RhfBasisRepresentation::Spherical),
                    root, solution.excitation_energies.iter().copied(), response_options)?;
            }
            probes = target.probes(
                root,
                &solution.excitation_energies.to_vec(),
                &solution.amplitudes,
                &solution.amplitudes,
            )?;
            if trajectory.is_some() {
                for k in 0..solve_roots {
                    let x = Array2::from_shape_vec((n_occupied, n_virtual), solution.amplitudes.column(k).to_vec())?;
                    recorded_roots.push((vec![x.t().to_owned()], vec![Array2::zeros((n_virtual, n_occupied))]));
                }
            }
            let amplitudes = Array2::from_shape_vec(
                (n_occupied, n_virtual),
                solution.amplitudes.column(root).to_vec(),
            )?;
            (
                solution.excitation_energies[root],
                amplitudes.clone(),
                amplitudes,
            )
        }
        ExactResponseMode::Coupled => {
            let solution = solve_coupled_gradient(
                &operator,
                solve_roots,
                response_options,
                start_vectors.as_ref(),
            )
            .with_context(|| format!("the restricted response solve failed for root {root}"))?;
            ensure!(
                solution.excitation_energies.len() > root,
                "the response solve returned {} roots, which does not reach root {root}",
                solution.excitation_energies.len()
            );
            casida_iterations = solution.iterations;
            casida_residual = solution.maximum_residual;
            if let Some(tracker) = &response_options.root_following {
                ensure!(solution.excitation_energies.len() >= solve_roots,
                    "root-following window exceeds the available response states; reduce @tddft roots");
                // Coupled response is identified by its physical transition
                // density X+Y, not by an approximate CIS wavefunction X.
                let roots = (0..solve_roots).map(|k| Ok(vec![Array2::from_shape_vec(
                    (n_occupied,n_virtual),solution.x_plus_y.column(k).to_vec())?])).collect::<Result<Vec<_>>>()?;
                root = super::super::root_following::select_response(tracker,
                    super::super::state_overlap::ResponseWavefunction::new(
                        vec![operator.occupied_orbitals().clone()],vec![operator.virtual_orbitals().clone()],
                        roots,molecule,rks.basis_representation==crate::hamiltonian::hartree_fock::RhfBasisRepresentation::Spherical),
                    root, solution.excitation_energies.iter().copied(), response_options)?;
            }
            probes = target.probes(
                root,
                &solution.excitation_energies,
                &solution.x_plus_y,
                &solution.x_minus_y,
            )?;
            if trajectory.is_some() {
                for k in 0..solve_roots {
                    let plus = Array2::from_shape_vec((n_occupied, n_virtual), solution.x_plus_y.column(k).to_vec())?;
                    let minus = Array2::from_shape_vec((n_occupied, n_virtual), solution.x_minus_y.column(k).to_vec())?;
                    let x = ((&plus + &minus) * 0.5).t().to_owned();
                    let y = ((&plus - &minus) * 0.5).t().to_owned();
                    recorded_roots.push((vec![x], vec![y]));
                }
            }
            (
                solution.excitation_energies[root],
                Array2::from_shape_vec(
                    (n_occupied, n_virtual),
                    solution.x_plus_y.column(root).to_vec(),
                )?,
                Array2::from_shape_vec(
                    (n_occupied, n_virtual),
                    solution.x_minus_y.column(root).to_vec(),
                )?,
            )
        }
    };

    let casida_solve_seconds = phase.elapsed().as_secs_f64();
    if let (Some(history), Some((descriptor, lowdin))) = (&trajectory, frame) {
        let report = history
            .lock()
            .map_err(|_| anyhow::anyhow!("TDDFT guess history poisoned"))?
            .record(descriptor, vec![lowdin], vec![n_occupied], recorded_roots, root);
        super::super::guess_extrapolation::print_step(root, excitation_energy, casida_iterations, casida_solve_seconds, &report);
    }
    let casida_mode = solver_name(response_options);
    // Keep the gauge of a degenerate subspace fixed while solving a
    // separate Z equation for each normalized linear combination.
    let mut evaluate=|x_plus_y:Array2<f64>,x_minus_y:Array2<f64>| -> Result<SolvedRoot> {
    phase = std::time::Instant::now();

    let relaxed = relaxed_difference_density(
        kernels,
        &x_plus_y,
        &x_minus_y,
        &ZVectorOptions {
            tolerance: response_options.zvector_tolerance,
            ..ZVectorOptions::default()
        },
    )?;
    let z_vector_seconds = phase.elapsed().as_secs_f64();
    phase = std::time::Instant::now();
    let energy_weighted = energy_weighted_density(
        kernels,
        &rks.orbital_energies,
        excitation_energy,
        &x_plus_y,
        &x_minus_y,
        &relaxed.ao,
        &relaxed.z_vector,
    )?;

    let energy_weighted_seconds = phase.elapsed().as_secs_f64();
    phase = std::time::Instant::now();

    // The symmetric transition density, and the factors of the antisymmetric
    // one. The antisymmetric channel stays factored because it is rank
    // `2 n_occupied`, not out of algebraic preference.
    let occupied = operator.occupied_orbitals();
    let virtuals = operator.virtual_orbitals();
    let half = occupied.dot(&x_plus_y).dot(&virtuals.t());
    let transition_plus = &half + &half.t();
    let minus_left = occupied.to_owned();
    let minus_right = virtuals.dot(&x_minus_y.t());

    // Eq. (25)'s two exchange-correlation terms. The Becke partition is passed
    // so the quadrature weight derivative is included; without it the gradient
    // is wrong by however much the grid itself moves.
    let partition = BeckePartition::for_molecule(molecule, rks_options.grid.radius_adjustment)?;
    let xc_grid = MolecularGrid::build(molecule, &rks_options.grid)?;
    let potential_term = xc.potential_gradient(
        molecule,
        rks.basis_representation,
        &xc_grid,
        &relaxed.ao,
        &partition,
    )?;
    let kernel_term = if let Some(kernel)=spin_xc{
        // For T=(ia+ai) in restricted normalization use densities
        // (T/2,-T/2). Contract the derivative of the full two-spin
        // kernel once and multiply by the restricted energy weight.
        let t=&transition_plus*0.5;
        kernel.kernel_gradient(molecule,rks.basis_representation,&xc_grid,[&t,&(-&t)],&partition)?
    }else{
        xc.kernel_gradient(molecule,rks.basis_representation,&xc_grid,&transition_plus,&partition)?
    };
    let mut exchange_correlation = vec![[0.0; 3]; atoms];
    for atom in 0..atoms {
        for axis in 0..3 {
            exchange_correlation[atom][axis] =
                potential_term[atom][axis] + KERNEL_TERM_WEIGHT * kernel_term[atom][axis];
        }
    }

    let excited_xc_gradient_seconds = phase.elapsed().as_secs_f64();
    phase = std::time::Instant::now();

    // The continuum's own excited-state terms, in the same place and of the
    // same shape as the exchange-correlation ones: an explicit geometric
    // derivative contracted with the relaxed difference density, and one
    // contracted twice with the transition density.
    let solvation_gradient = match continuum {
        None => vec![[0.0; 3]; atoms],
        Some(context) => crate::solvation::excited_state_solvation_gradient(
            &mut molecule.clone(),
            context.solvation,
            rks.basis_representation,
            &rks.density,
            &context.ground.charges,
            &relaxed.ao,
            &transition_plus,
            if triplet{0.}else{context.transition_weight},
            atoms,
        )?,
    };

    let solvation_seconds = ground_solvation_seconds + phase.elapsed().as_secs_f64();
    phase = std::time::Instant::now();

    // The transition dipole, from the same symmetrised transition density the
    // two-particle term uses.
    let dipoles = crate::properties::dipolemoment::ao_dipole_matrices(
        &mut molecule.clone(),
        rks.basis_representation,
    )?;
    let transition_dipole: [f64; 3] = std::array::from_fn(|axis| {
        if triplet{0.}else{TRANSITION_DIPOLE_NORM * (&transition_plus * &dipoles[axis]).sum()}
    });
    let oscillator_strength = (2.0 / 3.0)
        * excitation_energy
        * transition_dipole.iter().map(|v| v * v).sum::<f64>();

    let properties_dipole_seconds = phase.elapsed().as_secs_f64();
    phase = std::time::Instant::now();
    // Differentiate the very same ERIs used by each part of the Lagrangian.
    let provider = if let Some(kernel) = rks.range_separation {
        DerivativeIntegrals::separated(rks_options, kernel)
    } else {
        DerivativeIntegrals::new(rks_options, &integrals, reference.as_ref())?
    };
    let mut gradient = spin_adapted_gradient(
        triplet,
        molecule,
        provider,
        &rks.density,
        &relaxed.ao,
        &energy_weighted,
        &transition_plus,
        Some((&minus_left, &minus_right)),
        exact_exchange,
        Some(&exchange_correlation),
    )?;
    // The continuum branch already differentiates its own surface charges.
    let embedding = if continuum.is_none() {
        gradient.add_fixed_charge_gradient(
            rks.embedding.as_ref(),
            ground_result.embedding.as_ref(),
            &relaxed.ao,
        )?
    } else {
        None
    };

    let two_particle_gradient_seconds = phase.elapsed().as_secs_f64();
    phase = std::time::Instant::now();

    // The excited state's own gradient is the ground state's plus the
    // excitation energy's.
    let mut excitation = gradient.total.clone();
    for (slot, term) in excitation.iter_mut().zip(&solvation_gradient) {
        for axis in 0..3 {
            slot[axis] += term[axis];
        }
    }
    let mut total = vec![[0.0; 3]; atoms];
    for atom in 0..atoms {
        for axis in 0..3 {
            total[atom][axis] = ground_state_gradient[atom][axis] + excitation[atom][axis];
            if let Some(surface) = &ground_solvation {
                total[atom][axis] += surface[atom][axis];
            }
        }
    }

    // The state's own properties, from quantities the gradient already built.
    //
    // The dipole uses the defining property of the relaxed difference density,
    // <O>_excited - <O>_ground = trace(P O), which `gradient/tests.rs` checks
    // against a finite electric field. `relaxed.ao` is the spin-summed
    // difference density here, so half of it belongs to each spin.
    let half_difference = &relaxed.ao * 0.5;
    let half_ground = &rks.density * 0.5;
    let dipole = {
        let ground = crate::properties::dipolemoment::ab_initio_dipole_moment(
            &mut molecule.clone(),
            rks.basis_representation,
            &half_ground,
            &half_ground,
        )?;
        let excited_spin = &half_ground + &half_difference;
        let excited = crate::properties::dipolemoment::ab_initio_dipole_moment(
            &mut molecule.clone(),
            rks.basis_representation,
            &excited_spin,
            &excited_spin,
        )?;
        ExcitedStateDipole {
            ground_state: ground.mu_total,
            excited_state: excited.mu_total,
            difference: std::array::from_fn(|axis| {
                excited.mu_total[axis] - ground.mu_total[axis]
            }),
        }
    };

    ensure!(
        total.iter().flatten().all(|v| v.is_finite()) && excitation_energy.is_finite(),
        "the excited-state energy or gradient is non-finite"
    );
    let charge_transfer = charge_transfer_diagnostic(
        molecule,
        rks.basis_representation,
        &xc_grid,
        &relaxed.ao,
    )?;

    // X, not X+Y: the natural transition orbitals describe which orbitals the
    // excitation promotes between, and that is what X carries. The
    // de-excitation amplitudes Y are a separate, usually small admixture;
    // folding them in would put two different things under one weight.
    let x = 0.5 * (&x_plus_y + &x_minus_y);
    let natural = transition_orbital_diagnostic(&x, occupied, virtuals)?;

    let timings = ExcitedStateGradientTimings {
        ground_state: rks.timings.clone(),
        ground_state_iterations: rks.iterations,
        ground_one_electron_gradient_seconds: ground_result.one_electron_gradient_seconds,
        ground_two_electron_gradient_seconds: ground_result.two_electron_gradient_seconds,
        ground_xc_gradient_seconds: ground_result.xc_gradient_seconds,
        ground_pulay_gradient_seconds: ground_result.pulay_gradient_seconds,
        ground_nuclear_repulsion_gradient_seconds: ground_result
            .nuclear_repulsion_gradient_seconds,
        ground_gradient_seconds: ground_result.gradient_seconds,
        ground_total_seconds: ground_result.wall_time_seconds,
        response_integral_seconds,
        operator_setup_seconds,
        casida_solve_seconds,
        casida_mode,
        casida_iterations,
        casida_iteration_limit: (casida_iterations > 0).then_some(response_options.davidson_max_iterations),
        casida_residual,
        casida_tolerance: response_options.gradient_response_tolerance,
        zvector_tolerance: response_options.zvector_tolerance,
        grid_points: rks.grid_points,
        z_vector_seconds,
        energy_weighted_seconds,
        excited_xc_gradient_seconds,
        two_particle_gradient_seconds,
        solvation_seconds,
        properties_seconds: properties_dipole_seconds + phase.elapsed().as_secs_f64(),
        total_seconds: ground_result.wall_time_seconds + started.elapsed().as_secs_f64(),
    };

    let gradient = RestrictedExcitedStateGradientResult {
        root,
        excitation_energy,
        ground_state_energy: rks.total_energy,
        total,
        embedding,
        excitation,
        transition_dipole,
        oscillator_strength,
        one_electron: gradient.one_electron,
        overlap: gradient.overlap,
        two_electron: gradient.two_electron,
        exchange_correlation: gradient.exchange_correlation,
        relaxation_weight: relaxed.relaxation_weight(),
        dipole,
        charge_transfer,
        natural_transition_orbitals: natural,
        difference_density: relaxed.ao,
        timings,
    };
    Ok(SolvedRoot {gradient, plus: x_plus_y, minus: x_minus_y,probes:Vec::new()})
    };
    let mut center=evaluate(x_plus_y,x_minus_y)?;
    for(p,n) in probes {
        let shape=|x:Array2<f64>|Array2::from_shape_vec((n_occupied,n_virtual),x.into_raw_vec());
        center.probes.push(evaluate(shape(p)?,shape(n)?)?);
    }
    Ok(center)
}

/// The local branch, single name or `+` pair.
///
/// Separate only because `LibxcLda` and `LibxcLdaPair` are different types;
/// both end up in [`lda_assemble`] with a
/// [`RestrictedLdaExcitedStateXc`].
#[allow(clippy::too_many_arguments)]
fn lda_path(
    molecule: &mut Molecule,
    rks_options: &RksOptions,
    response_options: &ExactResponseOptions,
    specification: &str,
    auxiliary_basis: &str,
    root: Target,
    continuum: Option<&RestrictedContinuumContext<'_>>,
) -> Result<(RksResult, SolvedRoot)> {
    if let Some((exchange, correlation)) = specification.split_once('+') {
        let pair = LibxcLdaPair::new(exchange.trim(), correlation.trim()).with_context(|| {
            format!("`{specification}` is not a pair of LibXC LDA functionals")
        })?;
        let ground = restricted_kohn_sham_lda_gradient_with_functional(
            molecule,
            rks_options,
            pair.clone(),
            specification,
        )
        .context("the restricted LDA ground state failed")?;
        lda_assemble(
            molecule,
            rks_options,
            response_options,
            ground,
            &pair,
            specification,
            auxiliary_basis,
            root,
            continuum,
        )
    } else {
        let lda = LibxcLda::new(specification)
            .with_context(|| format!("`{specification}` is not a LibXC LDA"))?;
        let ground = restricted_kohn_sham_lda_gradient_with_functional(
            molecule,
            rks_options,
            lda.clone(),
            specification,
        )
        .context("the restricted LDA ground state failed")?;
        lda_assemble(
            molecule,
            rks_options,
            response_options,
            ground,
            &lda,
            specification,
            auxiliary_basis,
            root,
            continuum,
        )
    }
}

/// Builds the LDA integrator and hands over to [`assemble`].
#[allow(clippy::too_many_arguments)]
fn lda_assemble<F>(
    molecule: &mut Molecule,
    rks_options: &RksOptions,
    response_options: &ExactResponseOptions,
    ground: crate::correlation::dft::RksGradientResult,
    functional: &F,
    specification: &str,
    auxiliary_basis: &str,
    root: Target,
    continuum: Option<&RestrictedContinuumContext<'_>>,
) -> Result<(RksResult, SolvedRoot)>
where
    F: crate::correlation::dft::functionals::LdaThirdDerivativeFunctional + Clone + 'static,
{
    let rks = &ground.rks;
    let grid = MolecularGrid::build(molecule, &rks_options.grid)?;
    let integrator = PreparedXcIntegrator::new(
        molecule,
        rks.basis_representation,
        grid,
        functional.clone(),
        rks_options.max_memory_mb,
    )?;
    let xc = RestrictedLdaExcitedStateXc {
        integrator: &integrator,
        functional,
        density: &rks.density,
    };
    // A charge-only derivative cannot supply the longitudinal spin
    // kernel. Reuse the same quadrature and one-spin projector D/2.
    let half = &rks.density * 0.5;
    let spin = if response_options.spin_channel == ExactSpinChannel::Triplet {
        Some(LdaExcitedStateXc {
            integrator: &integrator,
            functional,
            alpha_density: &half,
            beta_density: &half,
        })
    } else {
        None
    };
    let solved = assemble(
        molecule,
        rks_options,
        response_options,
        rks,
        &ground.gradient,
        &ground,
        &xc,
        spin.as_ref().map(|s| s as &dyn ExcitedStateXc),
        ExactReferenceMethod::Lda,
        specification,
        0.0,
        auxiliary_basis,
        root,
        continuum,
    )?;
    Ok((ground.rks, solved))
}
