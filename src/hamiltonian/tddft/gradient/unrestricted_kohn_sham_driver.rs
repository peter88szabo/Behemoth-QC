//! Excited-state nuclear gradients for an unrestricted Kohn-Sham reference.
//!
//! The production entry point: a molecule and a functional in, the gradient of
//! one excitation energy out. Everything below it -- the response solve, the
//! Z vector, the two-particle density, the three exchange-correlation terms --
//! is assembled here so that a caller does not have to know the order or the
//! conventions.
//!
//! # What is supported
//!
//! | reference | status |
//! |---|---|
//! | hybrid GGA | validated against finite differences |
//! | pure GGA | validated end to end, including the ground-state half |
//! | LDA | validated against finite differences |
//! | meta-GGA | validated against finite differences |
//! | hybrid meta-GGA | TPSSh excitation derivative compared with finite differences |
//!
//! Global hybrids scale their exchange operator once. Fixed-range
//! hybrids use a preweighted exchange tensor and its derivatives.
//! The semilocal terms require polarized third derivatives. The
//! standard r²SCAN family supplies these by analytical Taylor expansion.
//! A functional without KXC cannot give state gradient differences.
//! The same stationary gradient supplies the relaxed density and
//! transition amplitudes to the analytical Hessian.
//!
//! # The three conventions
//!
//! Two constants and one operator method separate this code's normalisation
//! from the one Furche's equations are written in. All three are measured
//! rather than transcribed, and all three are documented where they are
//! defined:
//!
//! | quantity | value here | where |
//! |---|---|---|
//! | `transition_norm` | 1/2 | the operator, used by `W` |
//! | `projection_norm` | 1/2 | the operator, used by Eqs. (21) and (24) |
//! | `third_derivative_weight` | 1/4 | the operator, used by `g^xc` |
//! | `KERNEL_TERM_WEIGHT` | 1/4 | below, used by Eq. (25)'s `f_xc^(xi)` |
//!
//! The last two are both one quarter because they are the same contraction.

use super::state_target::Target;
use anyhow::{bail, ensure, Context, Result};
use ndarray::Array2;

use super::super::coupled_operator::CoupledOperator;
use super::super::integral_source::PreparedIntegrals;
use super::response_solver::{solve_coupled_gradient, solver_name};
use super::super::types::{ExactReferenceMethod, ExactResponseMode, ExactResponseOptions};
use super::super::unrestricted_coupled_operator::UnrestrictedAoCoupledOperator;
use super::unrestricted_driver::unrestricted_excited_state_gradient;
use super::tda::solve_tamm_dancoff_from;
use super::timings::{ExcitedStateGradientTimings, GroundGradientTimings};
use super::{
    energy_weighted_density_spin, relaxed_difference_density_spin, SpinBlocks, ZVectorOptions,
};
use super::excited_state_xc::{
    ExcitedStateXc, GgaExcitedStateXc, LdaExcitedStateXc, MggaExcitedStateXc,
};
use crate::correlation::dft::functionals::{
    LibxcAssembledGga, LibxcAssembledLda, LibxcAssembledMgga, LibxcGga, LibxcGgaPair, LibxcHybridGga, LibxcLda,
    LibxcLdaPair,
};
use crate::solvation::{ContinuumResult, ContinuumSolvation};
use crate::correlation::dft::{
    BeckePartition, MolecularGrid, PreparedGgaXcIntegrator, PreparedMggaXcIntegrator,
    PreparedXcIntegrator, RksOptions, UksGradientResult, UksResult,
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

/// Weight of Eq. (25)'s `f_xc^(xi)` term for an unrestricted reference.
///
/// One quarter, and **not** the one half the restricted path carries. The
/// solver normalises `<X+Y|X-Y> = 1` over the concatenated spin blocks, so on
/// a closed shell each block is the restricted amplitude over `sqrt(2)`; and
/// unlike exchange, which carries `delta_{sigma sigma'}` so that only the
/// same-spin combinations survive, the exchange-correlation kernel couples all
/// four. For a spin-unpolarized density `sum_{st} f_{rho_s rho_t} = 4 f_rr`,
/// so the sum over blocks is twice the restricted value.
///
/// Measured at `1.999996` by
/// `the_unrestricted_kernel_term_against_the_restricted_one`, which compares
/// the two paths on the same closed-shell singlet.
pub(crate) const KERNEL_TERM_WEIGHT: f64 = 0.25;

/// An equilibrium point contains the field applied to its UKS orbitals
/// and the corresponding free energy. The cavity must remain the same
/// for the reference derivative, the response operator and its derivative.
type Equilibrium<'a> = (&'a ContinuumSolvation, ContinuumResult);

struct ContinuumContext<'a> {
    solvation: &'a ContinuumSolvation,
    ground: ContinuumResult,
    field: crate::solvation::ReactionFieldResponse,
    /// Weight on the quadratic transition-density term.
    transition_weight: f64,
}

/// One excitation energy and its nuclear gradient.
#[derive(Clone, Debug)]
pub struct UnrestrictedExcitedStateGradientResult {
    /// Which root, counting from zero.
    pub root: usize,
    /// The excitation energy, in hartree.
    pub excitation_energy: f64,
    /// The ground-state total energy the excitation is measured from.
    pub ground_state_energy: f64,
    /// The gradient of `ground_state_energy + excitation_energy`, in hartree
    /// per bohr. This is the excited state's own gradient, which is what a
    /// geometry optimisation or a dynamics step wants.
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
    /// phase only up to one -- so compare magnitudes, or the relative signs of
    /// components within one root, and never the sign against another
    /// program's.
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
    /// The state's permanent dipole, and the ground state's, in atomic units.
    pub dipole: ExcitedStateDipole,
    /// Where the excitation moves charge from and to. A large distance from a
    /// semilocal functional is the warning that the state is a long-range
    /// charge transfer the functional cannot describe -- see
    /// [`crate::properties::charge_transfer_distance::ChargeTransferDistance`].
    /// An undefined centroid is reported here without invalidating the force.
    pub charge_transfer: ChargeTransferDiagnostic,
    /// The natural transition orbitals of the alpha and beta blocks, which say
    /// in one or two numbers which orbitals the excitation actually connects.
    pub natural_transition_orbitals: Vec<NaturalTransitionOrbitals>,
    /// The spin-summed relaxed difference density `P`, in the AO basis. Any
    /// one-electron property of the excited state follows from it as
    /// `<O>_excited = <O>_ground + trace(P O)`.
    pub difference_density: Array2<f64>,
    /// Wall-clock breakdown of every stage, reported by default.
    pub timings: ExcitedStateGradientTimings,
}

/// The permanent dipole of an excited state, beside the ground state's.
///
/// This is not the *transition* dipole, which measures how brightly the state
/// absorbs. It is what the molecule's own charge distribution looks like once
/// it is in the excited state -- the quantity a solvatochromic shift responds
/// to, and the one that says whether an excitation is charge-separating.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExcitedStateDipole {
    /// The ground state's total dipole (electronic and nuclear), in atomic
    /// units.
    pub ground_state: [f64; 3],
    /// The excited state's total dipole, in atomic units.
    pub excited_state: [f64; 3],
    /// `excited_state - ground_state`, which is purely electronic: the nuclei
    /// have not moved, so their contribution cancels exactly.
    pub difference: [f64; 3],
}

impl ExcitedStateDipole {
    /// Magnitude of the excited state's dipole, in debye.
    pub fn excited_state_debye(&self) -> f64 {
        const AU_TO_DEBYE: f64 = 2.541_746_473;
        self.excited_state.iter().map(|v| v * v).sum::<f64>().sqrt() * AU_TO_DEBYE
    }

    /// Magnitude of the change on excitation, in debye. Large values are the
    /// signature of a charge-transfer state and predict a strong solvent
    /// shift.
    pub fn difference_debye(&self) -> f64 {
        const AU_TO_DEBYE: f64 = 2.541_746_473;
        self.difference.iter().map(|v| v * v).sum::<f64>().sqrt() * AU_TO_DEBYE
    }
}

/// The excited-state gradient of an unrestricted Kohn-Sham reference in a
/// polarizable continuum.
///
/// The reference is converged self-consistently with the reaction field first,
/// and the field is then attached to the response operator -- which reaches
/// the excitation itself, the Lagrangian and the Z-vector equation together,
/// since all three are built from that one operator.
///
/// `treatment` chooses which part of the solvent's polarization follows the
/// excitation. For a **gradient** it must be
/// [`SolventResponse::Equilibrium`]: a stable excited-state geometry implies a
/// solvent that has relaxed around it, and no surveyed code implements the
/// non-equilibrium gradient. PySCF refuses it outright and ORCA silently
/// switches and warns; this refuses, because a silent switch is how a user
/// ends up reporting numbers they did not ask for.
#[allow(clippy::too_many_arguments)]
pub fn unrestricted_kohn_sham_excited_state_gradient_in_continuum(
    molecule: &mut Molecule,
    uks_options: &RksOptions,
    response_options: &ExactResponseOptions,
    functional_specification: &str,
    auxiliary_basis: &str,
    root: usize,
    solvation: &crate::solvation::ContinuumSolvation,
    epsilon: f64,
    scaling: crate::solvation::conductor::Scaling,
    treatment: crate::solvation::SolventResponse,
) -> Result<UnrestrictedExcitedStateGradientResult> {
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

    // The energy-only UKS stopping criterion may admit densities that
    // are inadequate for a force. Converge the solvent with the same
    // derivative-ready SCF that supplies the occupied and virtual spaces.
    solvation.check_model(epsilon, scaling)?;
    excited_state_gradient_inner(
        molecule,
        uks_options,
        response_options,
        functional_specification,
        auxiliary_basis,
        root.into(),
        Some(solvation),
    )
    .map(|(_, root)| root.gradient)
}

/// Normalisation of the transition dipole built from the symmetrised AO
/// transition density.
///
/// One half, and unlike the exchange-correlation weights elsewhere in this
/// file this one is **derived, not measured**. It is the symmetrisation
/// doubling and nothing else.
///
/// The transition density stored here is symmetrised,
///
/// ```text
/// T[s]_{mu nu} = sum_ia (X+Y)^s_ia [ C_{mu i} C_{nu a} + C_{nu i} C_{mu a} ]
/// ```
///
/// and the dipole matrix is symmetric, so `M_ia = M_ai` and
///
/// ```text
/// sum_{mu nu} T[s]_{mu nu} M_{mu nu} = sum_ia (X+Y)^s_ia [ M_ia + M_ai ]
///                                    = 2 sum_ia (X+Y)^s_ia M_ia
/// ```
///
/// The transition dipole is `sum_s sum_ia (X+Y)^s_ia <i|mu|a>`, so the
/// contraction must be halved. No spin factor enters: the dipole operator is
/// spin-independent, so the two blocks simply add.
///
/// `the_transition_dipole_matches_orca` checks this rather than fixing it. The
/// check is worth reading in that light: the stronger of the two roots agrees
/// with ORCA to 0.09%, which is what an exact constant looks like, where a
/// value fitted to both would have split their residuals.
const TRANSITION_DIPOLE_NORM: f64 = 0.5;

/// Weight of the transition-density solvation term in the gradient.
///
/// One half, and this one is **derivable** -- it is the symmetrisation
/// doubling, the same factor the transition dipole carries.
///
/// The density handed to the solvation term is the spin sum of the
/// *symmetrised* transition densities, and each of those carries a factor of
/// two relative to `sum_ia (X+Y)_ia C_{mu i} C_{nu a}`. The term being
/// differentiated is `(1/2) v[n] . q[n]`, quadratic in that density, so it
/// comes out `2^2 / 2 = 2` times the intended value and must be halved.
///
/// The finite difference confirms rather than fixes it. The gradient is linear
/// in this weight, so two runs locate it exactly: on the nitrogen `z`
/// component of NH2 the analytic value is `0.08560736` at zero and
/// `0.08325714` at one, against a finite difference of `0.08443210`, putting
/// the zero of the residual at `0.50006` -- one half to four figures.
const CONTINUUM_TRANSITION_WEIGHT: f64 = 0.5;

/// The excited-state gradient of an unrestricted Kohn-Sham reference.
///
/// `functional_specification` is a LibXC name, or two joined by `+` for a
/// method assembled from separate exchange and correlation functionals:
///
/// | specification | method |
/// |---|---|
/// | `hyb_gga_xc_pbeh` | PBE0, a hybrid; its exchange fraction comes from LibXC |
/// | `gga_x_pbe+gga_c_pbe` | PBE |
/// | `lda_x+lda_c_vwn` | SVWN5 |
/// | `gga_x_pbe` | PBE exchange only, which is a functional but not a method |
///
/// The `+` form matters: most pure functionals are published as an exchange
/// and a correlation part, and LibXC keeps them separate. Naming only the
/// exchange half is accepted, because it is a legitimate thing to study, but
/// it is not what "PBE" or "SVWN" means.
///
/// For fitted response `auxiliary_basis` must match the excitation basis.
/// Reference force terms use the actual UKS integral model.
///
/// The ground-state SCF is run here, so the caller passes a molecule rather
/// than a converged result: the response, the Z vector and the gradient must
/// all see the same orbitals, and taking them as arguments would make it
/// possible to pass orbitals from a different geometry.
pub(super) fn excited_state_gradient_inner(
    molecule: &mut Molecule,
    uks_options: &RksOptions,
    response_options: &ExactResponseOptions,
    functional_specification: &str,
    auxiliary_basis: &str,
    root: Target,
    solvent: Option<&ContinuumSolvation>,
) -> Result<(UksResult, SpinRoot)> {
    let lowered = functional_specification.to_ascii_lowercase();
    // The exchange-correlation terms below all include the quadrature weight
    // derivative, so the ground-state half must include it too or the two
    // halves of the excited state's gradient disagree about whether the grid
    // moves with the nuclei. The RI-JK ground-state gradient refuses without
    // it anyway; checking here says why in terms of this calculation.
    if !uks_options.grid_response {
        bail!(
            "an excited-state gradient needs `grid_response = true`: its \
             exchange-correlation terms differentiate the Becke quadrature weights, and a \
             ground-state gradient that does not would leave the two halves inconsistent"
        );
    }


    // Tau-dependent functionals have their own kernel, their own third
    // derivatives and their own geometric-derivative terms, because the tau
    // row contracts differently from everything below it.
    if lowered.starts_with("mgga_") || lowered.starts_with("hyb_mgga_") {
        use crate::correlation::dft::functionals::MggaThirdDerivativeFunctional;
        let (assembled, ax, range) = LibxcAssembledMgga::for_response(functional_specification)?;
        ensure!(assembled.supports_third_derivatives(),
            "spin-resolved third derivatives are unavailable for {functional_specification}. Cannot evaluate the state gradient or its finite differences");
        if range.is_some() {
            ensure!(
                !response_options.integral_source.is_fitted()
                    && matches!(
                        uks_options.two_electron_mode,
                        crate::correlation::dft::DftTwoElectronMode::Exact
                    )
                    && uks_options.range_cholesky_threshold.is_none(),
                "UKS separated exchange requires exact integrals and a fixed range"
            );
        }
        let (ground, continuum) = if let (Some(medium), Some(_)) = (solvent, range) {
            UksGradientResult::separated_in_continuum(
                molecule,
                uks_options,
                functional_specification,
                medium,
            )?
        } else if solvent.is_none() {
            (
                molecule.density_functional_unrestricted_libxc_gradient(
                    uks_options,
                    functional_specification,
                )?,
                None,
            )
        } else {
            UksGradientResult::mgga_with_optional_solvent(
                molecule,
                uks_options,
                assembled.clone(),
                functional_specification,
                (ax != 0.).then_some(ax),
                solvent,
            )?
        };
        let uks = &ground.uks;
        ensure!(
            uks.range_separation == range && (uks.exact_exchange_fraction - ax).abs() < 1e-12,
            "UKS and response exchange operators differ"
        );
        let integrals = PreparedIntegrals::prepare_for_range(
            molecule,
            uks.basis_representation,
            uks.packed_ao_electron_repulsion_integrals.as_ref(),
            response_options,
            range,
        )?;
        let grid = MolecularGrid::build(molecule, &uks_options.grid)?;
        let integrator = PreparedMggaXcIntegrator::new(
            molecule,
            uks.basis_representation,
            grid,
            assembled.clone(),
            uks_options.max_memory_mb,
        )?;
        let xc = MggaExcitedStateXc {
            integrator: &integrator,
            functional: &assembled,
            alpha_density: &uks.alpha_density,
            beta_density: &uks.beta_density,
        };
        let solved = assemble(
            molecule,
            uks_options,
            &ground,
            &integrals,
            response_options,
            &xc,
            functional_specification,
            if range.is_some() { 1. } else { ax },
            auxiliary_basis,
            root,
            continuum,
        )?;
        return Ok(solved.attach(ground.uks));
    }

    // Local functionals go through the LDA machinery, which has its own LibXC
    // handle and its own third derivatives. Routing them through the GGA path
    // would give the same numbers after evaluating a great many AO gradients
    // and multiplying every one by zero.
    if lowered.starts_with("lda_") {
        return lda_path(
            molecule,
            uks_options,
            response_options,
            functional_specification,
            auxiliary_basis,
            root,
            solvent,
        );
    }

    // Use the canonical LibXC SCF wrapper for the reference identity.
    // KXC is evaluated on its same pair of underlying handles.
    if let Some((exchange, correlation)) = functional_specification.split_once('+') {
        let pair = LibxcGgaPair::new(exchange.trim(), correlation.trim()).with_context(|| {
            format!("`{functional_specification}` is not a pair of LibXC GGA functionals")
        })?;
        let (ground, continuum) = crate::correlation::dft::UksGradientResult::gga_with_optional_solvent(
            molecule,
            uks_options,
            LibxcAssembledGga::Pair(pair.clone()),
            functional_specification,
            None,
            solvent,
        )?;
        return gga_assemble(
            molecule,
            uks_options,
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

    // A hybrid is a different Rust type with its own exchange fraction, so the
    // two cases diverge only here and converge again immediately.
    match LibxcHybridGga::new_for_scf(functional_specification) {
        Ok(hybrid) => {
            ensure!(
                hybrid.vv10_parameters()?.is_none(),
                "nonlocal VV10 response is unavailable"
            );
            if let Some(kernel) = hybrid.range_separation() {
                ensure!(
                    !response_options.integral_source.is_fitted()
                        && matches!(
                            uks_options.two_electron_mode,
                            crate::correlation::dft::DftTwoElectronMode::Exact
                        )
                        && uks_options.range_cholesky_threshold.is_none(),
                    "UKS separated exchange requires exact integrals and a fixed range"
                );
                let (ground, continuum) = if let Some(medium) = solvent {
                    UksGradientResult::separated_in_continuum(
                        molecule,
                        uks_options,
                        functional_specification,
                        medium,
                    )?
                } else {
                    (
                        molecule.density_functional_unrestricted_libxc_gradient(
                            uks_options,
                            functional_specification,
                        )?,
                        None,
                    )
                };
                ensure!(
                    ground.uks.range_separation == Some(kernel),
                    "UKS and response range parameters differ"
                );
                return gga_assemble(
                    molecule,
                    uks_options,
                    response_options,
                    ground,
                    &hybrid,
                    functional_specification,
                    1.,
                    auxiliary_basis,
                    root,
                    continuum,
                );
            }
            let exact_exchange = hybrid.exact_exchange_fraction();
            let (ground, continuum) = crate::correlation::dft::UksGradientResult::gga_with_optional_solvent(
                molecule,
                uks_options,
                hybrid.clone(),
                functional_specification,
                Some(exact_exchange),
                solvent,
            )?;
            gga_assemble(
                molecule,
                uks_options,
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
            let (ground, continuum) = crate::correlation::dft::UksGradientResult::gga_with_optional_solvent(
                molecule,
                uks_options,
                LibxcAssembledGga::Single(gga.clone()),
                functional_specification,
                None,
                solvent,
            )?;
            gga_assemble(
                molecule,
                uks_options,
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

/// Spin-conserving UKS gradient for a zero-based root in vacuum or a
/// fixed external field. The latter also gives site gradients of E₀ + Ω.
/// Returns both d(omega)/dR and d(E0+omega)/dR in Hartree/bohr plus the
/// relaxed permanent dipole. The LibXC functional is used for reference
/// and response. For fitted response `auxiliary_basis` must match its
/// fitting basis. Exact response ignores this auxiliary argument.
pub fn unrestricted_kohn_sham_excited_state_gradient(
    molecule: &mut Molecule,
    uks_options: &RksOptions,
    response_options: &ExactResponseOptions,
    functional_specification: &str,
    auxiliary_basis: &str,
    root: usize,
) -> Result<UnrestrictedExcitedStateGradientResult> {
    response_options.validate_gradient_solver()?;
    ensure!(
        response_options.solvent_response.is_none()
            && molecule.method.polarizable_continuum.is_none(),
        "a continuum gradient requires the in-continuum driver and a reaction-field kernel"
    );
    excited_state_gradient_inner(
        molecule,
        uks_options,
        response_options,
        functional_specification,
        auxiliary_basis,
        root.into(),
        None,
    )
    .map(|(_, root)| root.gradient)
}

/// The local branch, single name or `+` pair.
///
/// Separate from the semilocal one only because `LibxcLda` and `LibxcLdaPair`
/// are different types; both end up calling [`assemble`] with an
/// [`LdaExcitedStateXc`].
#[allow(clippy::too_many_arguments)]
fn lda_path(
    molecule: &mut Molecule,
    uks_options: &RksOptions,
    response_options: &ExactResponseOptions,
    specification: &str,
    auxiliary_basis: &str,
    root: Target,
    solvent: Option<&ContinuumSolvation>,
) -> Result<(UksResult, SpinRoot)> {
    if let Some((exchange, correlation)) = specification.split_once('+') {
        let pair = LibxcLdaPair::new(exchange.trim(), correlation.trim()).with_context(|| {
            format!("`{specification}` is not a pair of LibXC LDA functionals")
        })?;
        let (ground, continuum) = crate::correlation::dft::UksGradientResult::lda_with_optional_solvent(
            molecule,
            uks_options,
            LibxcAssembledLda::Pair(pair.clone()),
            specification,
            solvent,
        )?;
        lda_assemble(
            molecule,
            uks_options,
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
        let (ground, continuum) = crate::correlation::dft::UksGradientResult::lda_with_optional_solvent(
            molecule,
            uks_options,
            LibxcAssembledLda::Single(lda.clone()),
            specification,
            solvent,
        )?;
        lda_assemble(
            molecule,
            uks_options,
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

/// Builds the semilocal backend and hands off to [`assemble`].
#[allow(clippy::too_many_arguments)]
fn gga_assemble<F>(
    molecule: &mut Molecule,
    uks_options: &RksOptions,
    response_options: &ExactResponseOptions,
    ground: crate::correlation::dft::UksGradientResult,
    functional: &F,
    functional_specification: &str,
    exact_exchange: f64,
    auxiliary_basis: &str,
    root: Target,
    continuum: Option<Equilibrium<'_>>,
) -> Result<(UksResult, SpinRoot)>
where
    F: crate::correlation::dft::functionals::GgaThirdDerivativeFunctional
        + crate::correlation::dft::functionals::GgaFunctional
        + Clone
        + 'static,
{
    let uks = &ground.uks;
    let integrals = PreparedIntegrals::prepare_for_range(
        molecule,
        uks.basis_representation,
        uks.packed_ao_electron_repulsion_integrals.as_ref(),
        response_options,
        uks.range_separation,
    )?;
    let grid = MolecularGrid::build(molecule, &uks_options.grid)?;
    let integrator = PreparedGgaXcIntegrator::new(
        molecule,
        uks.basis_representation,
        grid,
        functional.clone(),
        uks_options.max_memory_mb,
    )?;
    let prepared = integrator
        .prepare_unrestricted_kernel_action(&uks.alpha_density, &uks.beta_density)
        .context("failed to prepare the fixed-density polarized GGA response kernel")?;
    let xc = GgaExcitedStateXc {
        integrator: &integrator,
        prepared,
        functional,
        alpha_density: &uks.alpha_density,
        beta_density: &uks.beta_density,
    };
    let solved = assemble(
        molecule,
        uks_options,
        &ground,
        &integrals,
        response_options,
        &xc,
        functional_specification,
        exact_exchange,
        auxiliary_basis,
        root,
        continuum,
    )?;
    Ok(solved.attach(ground.uks))
}

/// Builds the local backend and hands off to [`assemble`].
#[allow(clippy::too_many_arguments)]
fn lda_assemble<F>(
    molecule: &mut Molecule,
    uks_options: &RksOptions,
    response_options: &ExactResponseOptions,
    ground: crate::correlation::dft::UksGradientResult,
    functional: &F,
    specification: &str,
    auxiliary_basis: &str,
    root: Target,
    continuum: Option<Equilibrium<'_>>,
) -> Result<(UksResult, SpinRoot)>
where
    F: crate::correlation::dft::functionals::LdaThirdDerivativeFunctional + Clone + 'static,
{
    let uks = &ground.uks;
    let integrals = PreparedIntegrals::prepare(
        molecule,
        uks.basis_representation,
        uks.packed_ao_electron_repulsion_integrals.as_ref(),
        response_options,
    )?;
    let grid = MolecularGrid::build(molecule, &uks_options.grid)?;
    let integrator = PreparedXcIntegrator::new(
        molecule,
        uks.basis_representation,
        grid,
        functional.clone(),
        uks_options.max_memory_mb,
    )?;
    let xc = LdaExcitedStateXc {
        integrator: &integrator,
        functional,
        alpha_density: &uks.alpha_density,
        beta_density: &uks.beta_density,
    };
    let solved = assemble(
        molecule,
        uks_options,
        &ground,
        &integrals,
        response_options,
        &xc,
        specification,
        // A pure LDA has no exact exchange. A hybrid LDA is not a thing LibXC
        // exposes in a form this path would reach.
        0.0,
        auxiliary_basis,
        root,
        continuum,
    )?;
    Ok(solved.attach(ground.uks))
}

/// Everything after the ground-state SCF, shared by every functional family.
///
/// Written once against [`ExcitedStateXc`] rather than once per family: the
/// response solve, the Z vector, the two-particle density and the
/// derivative-integral contractions do not depend on which functional is in
/// play, and duplicating them per family is how the two halves of a gradient
/// drift apart.
#[allow(clippy::too_many_arguments)]
fn assemble(
    molecule: &Molecule,
    uks_options: &RksOptions,
    ground: &UksGradientResult,
    integrals: &PreparedIntegrals<'_>,
    response_options: &ExactResponseOptions,
    xc: &(dyn ExcitedStateXc + Send + Sync),
    specification: &str,
    exact_exchange: f64,
    auxiliary_basis: &str,
    root: Target,
    equilibrium: Option<Equilibrium<'_>>,
) -> Result<SpinRoot> {
    let uks = &ground.uks;
    let ground_state_gradient = &ground.gradient;
    let ground_result = GroundGradientTimings::from_unrestricted(ground);
    ensure!(uks.converged, "the unrestricted Kohn-Sham reference must converge");
    // Named rather than generic, because the functional most likely to hit
    // this is r2SCAN, whose excitation *energies* work perfectly well -- LibXC
    // simply provides no third derivative for it. A caller seeing only "the
    // functional" would reasonably suspect their own setup.
    ensure!(
        xc.supports_third_derivatives(),
        "LibXC provides no analytic third derivatives for `{specification}`, which an \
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
    // The reference gradient consumes the accepted UKS determinant and
    // grid directly. Only now allocate the solvent response tensor, after
    // releasing the derivative fitting provider. Equilibrium is the sole
    // treatment admitted by the gradient entry point.
    let context = if let Some((solvation, state)) = equilibrium {
        solvation.check_field_energy(&state, uks.total_energy)?;
        let (epsilon, scaling) = solvation.dielectric_model();
        let field = crate::solvation::ReactionFieldResponse::new(
            &mut molecule.clone(),
            solvation.cavity(),
            uks.basis_representation,
            epsilon,
            scaling,
            crate::solvation::SolventResponse::Equilibrium,
        )?;
        Some(ContinuumContext {
            solvation,
            ground: state,
            field,
            transition_weight: CONTINUUM_TRANSITION_WEIGHT,
        })
    } else {
        None
    };
    let continuum = context.as_ref();
    let ground_solvation = if let Some(context) = continuum {
        Some(context.solvation.gradient(
            &mut molecule.clone(),
            uks.basis_representation,
            &uks.density,
            &context.ground.charges,
        )?)
    } else {
        None
    };
    let ground_solvation_seconds = phase.elapsed().as_secs_f64();
    phase = std::time::Instant::now();
    let reference = separate_reference(
        molecule,
        uks_options,
        uks.packed_ao_electron_repulsion_integrals.as_ref(),
        &response_options.integral_source,
        integrals,
        auxiliary_basis,
    )?;
    // The response gaps and the Pulay term must use eigenpairs of
    // the final physical KS matrices. A converged projector can be
    // unchanged by a DIIS or shifted trial even if its virtual energies
    // are wrong. This matters even for a single occupied spin orbital.
    // Diagonalize Cᵀ F C within occupied and virtual spaces independently
    // in each spin. This preserves both densities and any followed
    // occupation. Keep the same rotations for X, Y, Z and history vectors.
    let (alpha_energies, alpha_orbitals) = crate::solver::direct_minimisation::canonicalise(
        &uks.alpha_molecular_orbitals,
        &uks.alpha_kohn_sham_matrix,
        uks.alpha_electrons,
    )?;
    let (beta_energies, beta_orbitals) = crate::solver::direct_minimisation::canonicalise(
        &uks.beta_molecular_orbitals,
        &uks.beta_kohn_sham_matrix,
        uks.beta_electrons,
    )?;
    // Only the two-electron model can differ. The orbital basis, XC
    // functional, spin convention and equilibrium solvent stay identical
    // in the excitation equation and the orbital stationarity equation.
    let make_operator = |source| {
        let operator = UnrestrictedAoCoupledOperator::new(
            ExactReferenceMethod::Gga,
            &alpha_energies,
            &beta_energies,
            uks.alpha_electrons,
            uks.beta_electrons,
            &alpha_orbitals,
            &beta_orbitals,
            source,
            exact_exchange,
            |alpha: &Array2<f64>, beta: &Array2<f64>| xc.apply_kernel(alpha, beta),
        )?
        .with_third_derivative(|alpha: &Array2<f64>, beta: &Array2<f64>| {
            xc.apply_third_derivative(alpha, beta)
        });
        Ok::<_, anyhow::Error>(match continuum {
            None => operator,
            Some(context) => operator.with_reaction_field(
                |density: &Array2<f64>| context.field.apply(density),
            ),
        })
    };
    let operator = make_operator(integrals)?;
    let reference_operator = reference.as_ref().map(make_operator).transpose()?;
    let kernels = GradientKernels {
        response: &operator,
        reference: reference_operator.as_ref().unwrap_or(&operator),
    };

    let operator_setup_seconds = phase.elapsed().as_secs_f64();
    phase = std::time::Instant::now();

    // Tamm-Dancoff is `Y = 0`: one vector serves as both `(X+Y)` and `(X-Y)`,
    // and everything downstream is the coupled code reused unchanged. See
    // [`super::tda`].
    let casida_iterations;
    let casida_residual;
    // Molecular dynamics: extrapolated start vectors and root records, as in
    // the restricted driver (guess_extrapolation.rs), one Lowdin frame per spin.
    // A tracking window may exceed the number of particle-hole pairs
    // in a small basis. Only truncate the search window, never the state
    // requested by the caller.
    let available: usize = (0..2)
        .map(|s| operator.occupied_orbitals_for(s).ncols() * operator.virtual_orbitals_for(s).ncols())
        .sum();
    let target=root;
    let root=target.first;
    ensure!(root < available, "requested zero-based root {root} exceeds the {available} available excitations");
    let mut root = root;
    let mut solve_roots = root + 1;
    solve_roots = solve_roots.max(target.window(available)?);
    target.check_storage(
        uks.overlap.nrows(),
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
    let uks_spherical = uks.basis_representation == crate::hamiltonian::hartree_fock::RhfBasisRepresentation::Spherical;
    let trajectory = molecule.method.tddft_guess_history.clone();
    let occupied_per_spin = [uks.alpha_electrons, uks.beta_electrons];
    let frame = match &trajectory {
        Some(_) => {
            let (descriptor, alpha) = super::super::guess_extrapolation::current_frame(
                molecule, &uks.overlap, &alpha_orbitals,
            )?;
            let (_, beta) = super::super::guess_extrapolation::current_frame(
                molecule, &uks.overlap, &beta_orbitals,
            )?;
            Some((descriptor, vec![alpha, beta]))
        }
        None => None,
    };
    let start_vectors = match (&trajectory, &frame) {
        (Some(history), Some((descriptor, lowdin))) => {
            let mut history = history.lock().map_err(|_| anyhow::anyhow!("TDDFT guess history poisoned"))?;
            let predicted = history.predict(descriptor, lowdin, &occupied_per_spin, solve_roots);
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
    // `(X, Y)` per spin as `(n_virtual, n_occupied)` for the history.
    let to_history = |plus: &SpinBlocks, minus: &SpinBlocks| -> (Vec<Array2<f64>>, Vec<Array2<f64>>) {
        plus.0
            .iter()
            .zip(&minus.0)
            .map(|(p, m)| (((p + m) * 0.5).t().to_owned(), ((p - m) * 0.5).t().to_owned()))
            .unzip()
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
                .with_context(|| format!("the unrestricted TDA solve failed for root {root}"))?;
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
                let roots = (0..solve_roots).map(|k| Ok(SpinBlocks::from_flat(&operator,
                    &solution.amplitudes.slice(ndarray::s![..,k..k+1]).to_owned())?.0)).collect::<Result<Vec<_>>>()?;
                root = super::super::root_following::select_response(tracker,
                    super::super::state_overlap::ResponseWavefunction::new(
                        (0..2).map(|s|operator.occupied_orbitals_for(s).clone()).collect(),
                        (0..2).map(|s|operator.virtual_orbitals_for(s).clone()).collect(),roots,molecule,uks_spherical),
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
                    let blocks = SpinBlocks::from_flat(&operator, &solution.amplitudes.slice(ndarray::s![.., k..k + 1]).to_owned())?;
                    let (xs, _) = to_history(&blocks, &blocks);
                    let ys = xs.iter().map(|x| Array2::zeros(x.dim())).collect();
                    recorded_roots.push((xs, ys));
                }
            }
            let column = solution
                .amplitudes
                .slice(ndarray::s![.., root..root + 1])
                .to_owned();
            (
                solution.excitation_energies[root],
                SpinBlocks::from_flat(&operator, &column)?,
                SpinBlocks::from_flat(&operator, &column)?,
            )
        }
        ExactResponseMode::Coupled => {
            let solution = solve_coupled_gradient(
                &operator,
                solve_roots,
                response_options,
                start_vectors.as_ref(),
            )
            .with_context(|| {
                format!("the unrestricted response solve failed for root {root}")
            })?;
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
                // Sum spin-block overlaps with their relative signs retained.
                let roots = (0..solve_roots).map(|k| Ok(SpinBlocks::from_flat(&operator,
                    &solution.x_plus_y.slice(ndarray::s![..,k..k+1]).to_owned())?.0)).collect::<Result<Vec<_>>>()?;
                root = super::super::root_following::select_response(tracker,
                    super::super::state_overlap::ResponseWavefunction::new(
                        (0..2).map(|s|operator.occupied_orbitals_for(s).clone()).collect(),
                        (0..2).map(|s|operator.virtual_orbitals_for(s).clone()).collect(),roots,molecule,uks_spherical),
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
                    let plus = SpinBlocks::from_flat(&operator, &solution.x_plus_y.slice(ndarray::s![.., k..k + 1]).to_owned())?;
                    let minus = SpinBlocks::from_flat(&operator, &solution.x_minus_y.slice(ndarray::s![.., k..k + 1]).to_owned())?;
                    recorded_roots.push(to_history(&plus, &minus));
                }
            }
            (
                solution.excitation_energies[root],
                SpinBlocks::from_flat(
                    &operator,
                    &solution.x_plus_y.slice(ndarray::s![.., root..root + 1]).to_owned(),
                )?,
                SpinBlocks::from_flat(
                    &operator,
                    &solution.x_minus_y.slice(ndarray::s![.., root..root + 1]).to_owned(),
                )?,
            )
        }
    };
    let casida_solve_seconds = phase.elapsed().as_secs_f64();
    if let (Some(history), Some((descriptor, lowdin))) = (&trajectory, frame) {
        let report = history
            .lock()
            .map_err(|_| anyhow::anyhow!("TDDFT guess history poisoned"))?
            .record(descriptor, lowdin, occupied_per_spin.to_vec(), recorded_roots, root);
        super::super::guess_extrapolation::print_step(root, excitation_energy, casida_iterations, casida_solve_seconds, &report);
    }
    let casida_mode = solver_name(response_options);
    // Keep the gauge of a degenerate subspace fixed while solving a
    // separate Z equation for each normalized linear combination.
    let mut evaluate=|x_plus_y:SpinBlocks,x_minus_y:SpinBlocks| -> Result<SpinRoot> {
    phase = std::time::Instant::now();
    let relaxed = relaxed_difference_density_spin(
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
    let energies: Vec<&[f64]> = vec![&alpha_energies, &beta_energies];
    let energy_weighted = energy_weighted_density_spin(
        kernels,
        &energies,
        excitation_energy,
        &x_plus_y,
        &x_minus_y,
        &relaxed.ao,
        &relaxed.z_vector,
    )?;

    // The symmetric transition density per spin, and the factors of the
    // antisymmetric one. The antisymmetric channel is kept factored because it
    // is rank `2 n_occupied`, not because of any algebraic preference.
    let mut transition_plus = Vec::with_capacity(2);
    let mut transition_minus = Vec::with_capacity(2);
    for spin in 0..2 {
        let occupied = operator.occupied_orbitals_for(spin);
        let virtuals = operator.virtual_orbitals_for(spin);
        let half = occupied.dot(&x_plus_y.0[spin]).dot(&virtuals.t());
        transition_plus.push(&half + &half.t());
        transition_minus.push((occupied.to_owned(), virtuals.dot(&x_minus_y.0[spin].t())));
    }

    // Eq. (25)'s two exchange-correlation terms. The Becke partition is passed
    // so the quadrature weight derivative is included; without it the gradient
    // is wrong by the amount the grid itself moves.
    let energy_weighted_seconds = phase.elapsed().as_secs_f64();
    phase = std::time::Instant::now();
    let partition = BeckePartition::for_molecule(molecule, uks_options.grid.radius_adjustment)?;
    let xc_grid = MolecularGrid::build(molecule, &uks_options.grid)?;
    let potential_term = xc.potential_gradient(
        molecule,
        uks.basis_representation,
        &xc_grid,
        [&relaxed.ao[0], &relaxed.ao[1]],
        &partition,
    )?;
    let kernel_term = xc.kernel_gradient(
        molecule,
        uks.basis_representation,
        &xc_grid,
        [&transition_plus[0], &transition_plus[1]],
        &partition,
    )?;
    let mut exchange_correlation = vec![[0.0; 3]; atoms];
    for atom in 0..atoms {
        for axis in 0..3 {
            exchange_correlation[atom][axis] =
                potential_term[atom][axis] + KERNEL_TERM_WEIGHT * kernel_term[atom][axis];
        }
    }

    // The continuum's own excited-state terms, in the same place and of the
    // same shape as the exchange-correlation ones: an explicit geometric
    // derivative contracted with the relaxed difference density, and one
    // contracted twice with the transition density.
    let excited_xc_gradient_seconds = phase.elapsed().as_secs_f64();
    phase = std::time::Instant::now();
    let difference_density = &relaxed.ao[0] + &relaxed.ao[1];
    let solvation_gradient = match continuum {
        None => vec![[0.0; 3]; atoms],
        Some(context) => {
            let transition_total = &transition_plus[0] + &transition_plus[1];
            let ground_total = &uks.alpha_density + &uks.beta_density;
            crate::solvation::excited_state_solvation_gradient(
                &mut molecule.clone(),
                context.solvation,
                uks.basis_representation,
                &ground_total,
                &context.ground.charges,
                &difference_density,
                &transition_total,
                context.transition_weight,
                atoms,
            )?
        }
    };

    // The transition dipole, from the same symmetrised transition density the
    // two-particle term uses. The spin blocks are summed because the dipole
    // operator is spin-independent.
    let dipoles = crate::properties::dipolemoment::ao_dipole_matrices(
        &mut molecule.clone(),
        uks.basis_representation,
    )?;
    let transition_dipole: [f64; 3] = std::array::from_fn(|axis| {
        TRANSITION_DIPOLE_NORM
            * (0..2)
                .map(|spin| (&transition_plus[spin] * &dipoles[axis]).sum())
                .sum::<f64>()
    });
    let oscillator_strength = (2.0 / 3.0)
        * excitation_energy
        * transition_dipole.iter().map(|v| v * v).sum::<f64>();

    let solvation_seconds = ground_solvation_seconds + phase.elapsed().as_secs_f64();
    phase = std::time::Instant::now();
    // Differentiate the very same ERIs used by each part of the Lagrangian.
    let provider = if let Some(kernel) = uks.range_separation {
        DerivativeIntegrals::separated(uks_options,kernel)
    } else {
        DerivativeIntegrals::new(uks_options, integrals, reference.as_ref())?
    };
    let mut gradient = unrestricted_excited_state_gradient(
        molecule,
        provider,
        &[uks.alpha_density.clone(), uks.beta_density.clone()],
        &relaxed.ao,
        &energy_weighted,
        &transition_plus,
        Some(&transition_minus),
        exact_exchange,
        Some(&exchange_correlation),
    )?;
    // The continuum branch already differentiates its own surface charges.
    let embedding = if continuum.is_none() {
        gradient.add_fixed_charge_gradient(
            uks.embedding.as_ref(),
            ground.embedding.as_ref(),
            &difference_density,
        )?
    } else {
        None
    };

    // The excited state's own gradient is the ground-state gradient plus the
    // gradient of the excitation energy.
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

    // The state's own properties. All three follow from quantities the
    // gradient already built, so they cost a few traces, two small eigensolves
    // and one pass over the grid that is already in hand.
    //
    // The dipole uses the defining property of the relaxed difference density,
    // <O>_excited - <O>_ground = trace(P O), which `gradient/tests.rs` checks
    // against a finite electric field. Feeding `rho_ground + P` to the ordinary
    // dipole routine therefore gives the excited state's dipole outright,
    // nuclear term included.
    let dipole = {
        let ground = crate::properties::dipolemoment::ab_initio_dipole_moment(
            &mut molecule.clone(),
            uks.basis_representation,
            &uks.alpha_density,
            &uks.beta_density,
        )?;
        let excited = crate::properties::dipolemoment::ab_initio_dipole_moment(
            &mut molecule.clone(),
            uks.basis_representation,
            &(&uks.alpha_density + &relaxed.ao[0]),
            &(&uks.beta_density + &relaxed.ao[1]),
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
        uks.basis_representation,
        &xc_grid,
        &difference_density,
    )?;

    // X, not X+Y: the natural transition orbitals describe which orbitals the
    // excitation promotes between, and that is what the excitation operator X
    // carries. The de-excitation amplitudes Y are a separate, usually small,
    // admixture; folding them in would mix two different things under one
    // weight. X = ((X+Y) + (X-Y)) / 2.
    let mut transition_orbitals = Vec::with_capacity(2);
    for spin in 0..2 {
        let x = 0.5 * (&x_plus_y.0[spin] + &x_minus_y.0[spin]);
        transition_orbitals.push(transition_orbital_diagnostic(
            &x,
            operator.occupied_orbitals_for(spin),
            operator.virtual_orbitals_for(spin),
        )?);
    }

    let two_particle_gradient_seconds = phase.elapsed().as_secs_f64();
    let timings = ExcitedStateGradientTimings {
        ground_state: uks.timings.clone(),
        ground_state_iterations: uks.iterations,
        ground_one_electron_gradient_seconds: ground_result.one_electron_seconds,
        ground_two_electron_gradient_seconds: ground_result.two_electron_seconds,
        ground_xc_gradient_seconds: ground_result.xc_seconds,
        ground_pulay_gradient_seconds: ground_result.pulay_seconds,
        ground_nuclear_repulsion_gradient_seconds: ground_result.nuclear_repulsion_seconds,
        ground_gradient_seconds: ground_result.gradient_seconds,
        ground_total_seconds: ground_result.wall_time_seconds,
        response_integral_seconds: 0.0,
        operator_setup_seconds,
        casida_solve_seconds,
        casida_mode,
        casida_iterations,
        casida_iteration_limit: (casida_iterations > 0).then_some(response_options.davidson_max_iterations),
        casida_residual,
        casida_tolerance: response_options.gradient_response_tolerance,
        zvector_tolerance: response_options.zvector_tolerance,
        grid_points: uks.grid_points,
        z_vector_seconds,
        energy_weighted_seconds,
        excited_xc_gradient_seconds,
        two_particle_gradient_seconds,
        solvation_seconds,
        properties_seconds: 0.0,
        total_seconds: ground_result.wall_time_seconds + started.elapsed().as_secs_f64(),
    };

    let result=UnrestrictedExcitedStateGradientResult {
        root,
        excitation_energy,
        ground_state_energy: continuum.map_or(uks.total_energy, |ctx| ctx.ground.free_energy),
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
        natural_transition_orbitals: transition_orbitals,
        difference_density,
        timings,
    };
    Ok(SpinRoot {
        gradient: result,
        plus: x_plus_y,
        minus: x_minus_y,
        relaxed: relaxed.ao,
        canonical: None,probes:Vec::new(),
    })
    };
    let mut center=evaluate(x_plus_y,x_minus_y)?;
    for(p,n) in probes {
        center.probes.push(evaluate(SpinBlocks::from_flat(&operator,&p)?,SpinBlocks::from_flat(&operator,&n)?)?);
    }
    center.canonical=Some([(alpha_energies,alpha_orbitals),(beta_energies,beta_orbitals)]);
    Ok(center)
}

/// The UKS Hessian uses the central amplitudes in the same canonical
/// occupied and virtual frames as the converged gradient. Keep the two
/// relaxed AO densities separately. Their sum alone loses spin response.
pub(super) struct SpinRoot {
    pub gradient: UnrestrictedExcitedStateGradientResult,
    /// Remaining diagonal states followed by pairwise polarization probes.
    /// All use one common SCF and one diagonalization at this geometry.
    pub probes: Vec<Self>,
    pub plus: SpinBlocks,
    pub minus: SpinBlocks,
    pub relaxed: Vec<Array2<f64>>,
    canonical: Option<[(Vec<f64>, Array2<f64>); 2]>,
}

impl SpinRoot {
    /// Transfer the aligned spin orbitals and energies without cloning
    /// either the packed ERIs or the solved state. The occupied projectors
    /// stay fixed under the two independent canonical rotations.
    fn attach(mut self, mut ks: UksResult) -> (UksResult, Self) {
        if let Some([(ae, ac), (be, bc)]) = self.canonical.take() {
            ks.alpha_molecular_orbitals = ac;
            ks.beta_molecular_orbitals = bc;
            ks.alpha_orbital_energies = ae;
            ks.beta_orbital_energies = be;
        }
        (ks, self)
    }
}
