//! State-specific Kohn-Sham energies, forces, Hessians and infrared data.
//!
//! The derivative target for state I is E_I(R) = E_0(R) + omega_I(R).
//! The gradient drivers supply the derivative of both terms, and the relaxed
//! density gives the static dipole of that same state. The state requested
//! by the user counts from one. The solver counts from zero.
//!
//! The optimization, scan and dynamics interface still returns an energy and
//! Cartesian gradient. Numerical vibrations also need the permanent dipole
//! and the actual index selected by transition-density overlap. Both paths
//! use the same evaluator, basis, fitting domain and molecular corrections.

use super::Cli;
use anyhow::{bail, ensure, Result};
use behemoth::molecule::Molecule;

#[cfg(feature = "libxc")]
mod multiplet;
#[cfg(feature = "libxc")]
use super::MethodChoice;
#[cfg(feature = "libxc")]
use behemoth::hamiltonian::tddft::{
    check_excited_state_hessian, restricted_kohn_sham_excited_state_gradient,
    restricted_kohn_sham_excited_state_gradient_in_continuum,
    restricted_kohn_sham_excited_state_hessian,
    restricted_kohn_sham_excited_state_hessian_in_continuum,
    unrestricted_kohn_sham_excited_state_gradient,
    unrestricted_kohn_sham_excited_state_gradient_in_continuum,
    unrestricted_kohn_sham_excited_state_hessian,
    unrestricted_kohn_sham_excited_state_hessian_in_continuum, ExactResponseOptions,
    ExactSpinChannel, ResponseIntegralSource, RestrictedExcitedStateGradientResult,
    StateHessianResult, UnrestrictedExcitedStateGradientResult,
};
#[cfg(feature = "libxc")]
use behemoth::solvation::{ContinuumSolvation, CpcmOptions, Scaling, SolventResponse};

/// Resolved once per job so the state tracker and its immutable anchor
/// survive all optimization trials and both sides of each finite difference.
#[cfg(feature = "libxc")]
struct ExcitedSurface {
    unrestricted: bool,
    specification: String,
    auxiliary_basis: String,
    options: behemoth::correlation::dft::RksOptions,
    response: ExactResponseOptions,
    continuum: Option<CpcmOptions>,
    root: usize,
}

/// Central state retained by the Hessian driver. It must also supply
/// all reported gradient and dipole properties without restarting SCF.
#[cfg(feature = "libxc")]
enum Center {
    Rks(RestrictedExcitedStateGradientResult),
    Uks(UnrestrictedExcitedStateGradientResult),
}

/// Keep the force and the state used to form its response together.
#[cfg(feature = "libxc")]
enum SolvedHessian {
    Rks(StateHessianResult<RestrictedExcitedStateGradientResult>),
    Uks(StateHessianResult<UnrestrictedExcitedStateGradientResult>),
}

/// One state at one geometry, including the additive molecular corrections.
/// Energy is in Hartree, derivatives in Hartree/bohr, the total permanent
/// dipole in e bohr. The selected root counts from zero in energy order.
#[cfg(feature = "libxc")]
struct StatePoint {
    /// E_I - E_0 (Eh) from the same response solution as the total derivative.
    excitation: f64,
    energy: f64,
    gradient: Vec<[f64; 3]>,
    dipole: [f64; 3],
    root: usize,
}

/// Raw X norms tell the two spin contributions apart. Pair weights are
/// normalized inside each block, so they cannot measure that contribution.
/// These fractions refer to X only, not the signed X² − Y² response norm.
#[cfg(feature = "libxc")]
fn print_transition_blocks(
    blocks: &[behemoth::properties::natural_transition_orbitals::NaturalTransitionOrbitals],
) {
    let sum: f64 = blocks.iter().map(|b| b.total_weight).sum();
    for (spin, block) in blocks.iter().enumerate() {
        let label = if blocks.len() == 1 { "restricted" } else if spin == 0 { "alpha" } else { "beta" };
        let norm = block.total_weight;
        let fraction = if sum > 0.0 { norm / sum } else { 0.0 };
        println!("  NTO {label}  ||X||^2 = {norm:.6e}  fraction of X weight = {fraction:.6e}");
        if let Some(reason) = &block.unavailable_reason {
            println!("    NTO pairs unavailable ({reason})");
        } else if let Some(pair) = block.dominant() {
            println!("    Leading pair weight within this block = {:.6}", pair.weight);
        }
    }
}

#[cfg(feature = "libxc")]
impl ExcitedSurface {
    /// Resolve a supported reference, spin channel, fitting basis and root.
    /// A restricted triplet needs a different response operator. The current
    /// restricted channel uses the selected singlet or triplet kernel.
    fn new(cli: &Cli, task: &str) -> Result<Self> {
        let unrestricted = match cli.method {
            MethodChoice::Rks => false,
            MethodChoice::Uks => true,
            _ => bail!("Excited-state derivatives for {task} require an RKS or UKS reference"),
        };
        cli.solvation.validate(cli)?;
        let mut response = cli.exact_response.resolved_options(cli);
        let continuum = if cli.solvation.enabled {
            // The same static dielectric must enter the reference SCF,
            // transition-density kernel and orbital-relaxation equations.
            response.solvent_response = Some(SolventResponse::Equilibrium);
            Some(cli.solvation.options()?)
        } else {
            None
        };
        let auxiliary_basis = match &response.integral_source {
            ResponseIntegralSource::Fitted { auxiliary_basis } => auxiliary_basis.clone(),
            ResponseIntegralSource::Exact => String::new(),
        };
        ensure!(
            unrestricted == (response.spin_channel == ExactSpinChannel::Unrestricted),
            "Excited-state derivatives require a spin-adapted RKS state or a spin-conserving UKS response"
        );
        let specification = super::optimization::libxc_specification(cli)?;
        let options = super::optimization::dft_options_for_cli(cli);
        if let Some(tracker) = &response.root_following {
            let input = &cli.exact_response;
            // Bind an on-disk anchor to the reference, continuum, external
            // charges and response kernel. Solver controls and the number
            // of roots may change when expanding the search on a restart.
            let files = if input.follow_read.is_some() || input.follow_write.is_some() {
                use sha2::{Digest, Sha256};
                use behemoth::correlation::dft::DftTwoElectronMode;
                use behemoth::workflows::frame_identity::basis_file_fingerprint;
                let sites = cli.point_charge_file
                    .as_ref()
                    .map(|p| std::fs::read(p).map(|data| Sha256::digest(data)))
                    .transpose()?;
                // Exact response has no auxiliary basis or external basis file.
                // Keep the existing fitted model identity unchanged.
                let fit = if response.integral_source.is_fitted() {
                    basis_file_fingerprint(&auxiliary_basis)?
                } else {
                    [0; 32]
                };
                let reference_fit = match &options.two_electron_mode {
                    DftTwoElectronMode::Rijk(ri) if ri.auxiliary_basis_name != auxiliary_basis => {
                        Some(basis_file_fingerprint(&ri.auxiliary_basis_name)?)
                    }
                    _ => None,
                };
                Some((sites, fit, reference_fit))
            } else {
                None
            };
            let model = format!(
                "{:?}",
                (
                    &specification,
                    &options,
                    &continuum,
                    response.spin_channel,
                    response.response_mode,
                    &auxiliary_basis,
                    files
                )
            );
            tracker
                .lock()
                .map_err(|_| anyhow::anyhow!("root-following state poisoned"))?
                .configure(model, input.follow_read.clone(), input.follow_write.clone())?;
        }
        Ok(Self {
            unrestricted,
            specification,
            auxiliary_basis,
            options,
            response,
            continuum,
            root: root_index(cli)?,
        })
    }

    /// Identify the requested reference state in user-facing output.
    fn label(&self) -> String {
        let mut label = format!(
            "{} {} excited state {}",
            match self.response.spin_channel {
                ExactSpinChannel::Unrestricted => "UKS",
                ExactSpinChannel::Triplet => "RKS triplet",
                ExactSpinChannel::Singlet => "RKS",
            },
            self.specification,
            self.root + 1
        );
        if let Some(options) = &self.continuum {
            let model = match options.scaling {
                Scaling::CPcm => "C-PCM",
                Scaling::Cosmo => "COSMO",
            };
            label.push_str(&format!(
                " [equilibrium {model}, epsilon = {}]",
                options.epsilon
            ));
        }
        label
    }

    /// Compute the linear-response state on a converged Kohn-Sham reference.
    /// The reference energy and the relaxation term both come from the same
    /// gradient solve. Add geometry-only corrections exactly once. They leave
    /// the electronic transition energy and relaxed molecular dipole unchanged.
    /// For a plain gradient, retain the original state-property report and
    /// optional QM and site derivative files in Eh/bohr. Displacements must
    /// never overwrite either file.
    fn evaluate(
        &self,
        molecule: &mut Molecule,
        cli: &Cli,
        report_gradient: bool,
    ) -> Result<StatePoint> {
        self.evaluate_with_center(molecule, cli, report_gradient, None)
    }

    /// Reuse the central solution of an analytical Hessian. This
    /// keeps the root, restart files, energy, relaxed dipole and engrad
    /// output on exactly the same state, with a single SCF and Z solve.
    fn evaluate_with_center(
        &self,
        molecule: &mut Molecule,
        cli: &Cli,
        report_gradient: bool,
        central: Option<Center>,
    ) -> Result<StatePoint> {
        let requested = self.root;
        // In solution the target is G_0 + omega_I. The continuum routines
        // supply the free energy including 1/2 V.q and the full derivative,
        // including motion of the cavity and response of the charges. Build
        // a new cavity at *each* geometry. The SCF leaves the final field
        // on its molecule, so use a private copy even on the error path.
        let mut solution = if let Some(options) = self.continuum.as_ref().filter(|_| central.is_none()) {
            ensure!(
                molecule.method.coulomb_embedding.is_none()
                    && molecule.method.polarizable_continuum.is_none(),
                "a continuum gradient requires an unembedded molecule"
            );
            let medium = ContinuumSolvation::new(molecule, options.clone())?;
            Some((molecule.clone(), medium, options))
        } else {
            None
        };
        let at_center = report_gradient || central.is_some();
        let (
            root,
            energy,
            excitation,
            gradient,
            dipole,
            transition_dipole,
            oscillator,
            transfer,
            orbitals,
            relaxation,
            timings,
            embedding,
        ) = if self.unrestricted {
            let r = if let Some(center) = central {
                let Center::Uks(r) = center else {
                    bail!("UKS Hessian has a restricted central state")
                };
                r
            } else if let Some((solute, medium, options)) = solution.as_mut() {
                unrestricted_kohn_sham_excited_state_gradient_in_continuum(
                    solute,
                    &self.options,
                    &self.response,
                    &self.specification,
                    &self.auxiliary_basis,
                    requested,
                    medium,
                    options.epsilon,
                    options.scaling,
                    SolventResponse::Equilibrium,
                )?
            } else {
                unrestricted_kohn_sham_excited_state_gradient(
                    molecule,
                    &self.options,
                    &self.response,
                    &self.specification,
                    &self.auxiliary_basis,
                    requested,
                )?
            };
            (
                r.root,
                r.ground_state_energy + r.excitation_energy,
                r.excitation_energy,
                r.total,
                r.dipole,
                r.transition_dipole,
                r.oscillator_strength,
                r.charge_transfer,
                r.natural_transition_orbitals,
                r.relaxation_weight,
                r.timings,
                r.embedding,
            )
        } else {
            let r = if let Some(center) = central {
                let Center::Rks(r) = center else {
                    bail!("RKS Hessian has an unrestricted central state")
                };
                r
            } else if let Some((solute, medium, options)) = solution.as_mut() {
                restricted_kohn_sham_excited_state_gradient_in_continuum(
                    solute,
                    &self.options,
                    &self.response,
                    &self.specification,
                    &self.auxiliary_basis,
                    requested,
                    medium,
                    options.epsilon,
                    options.scaling,
                    SolventResponse::Equilibrium,
                )?
            } else {
                restricted_kohn_sham_excited_state_gradient(
                    molecule,
                    &self.options,
                    &self.response,
                    &self.specification,
                    &self.auxiliary_basis,
                    requested,
                )?
            };
            (
                r.root,
                r.ground_state_energy + r.excitation_energy,
                r.excitation_energy,
                r.total,
                r.dipole,
                r.transition_dipole,
                r.oscillator_strength,
                r.charge_transfer,
                vec![r.natural_transition_orbitals],
                r.relaxation_weight,
                r.timings,
                r.embedding,
            )
        };
        let (energy, gradient) =
            super::optimization::finish_geometry_point(cli, molecule, energy, gradient)?;
        // A successful embedded calculation must supply the derivatives of
        // both sets of centres, even when only the QM file was requested.
        // Continuum tesserae belong to the cavity and follow the QM atoms.
        ensure!(
            embedding.is_some() == cli.point_charge_file.is_some(),
            "TDDFT gradient and requested external point charges disagree"
        );
        ensure!(
            dipole.excited_state.iter().all(|v| v.is_finite()),
            "Excited-state dipole is not finite"
        );
        if !cli.exact_response.follow_root && self.response.root_following.is_some() {
            ensure!(
                root == requested,
                "The electronic character of state {} moved to state {}. \
                 Set `follow_root = on` to follow the original state.",
                requested + 1,
                root + 1
            );
        }
        // Report the root used at the central geometry. Displaced gradients
        // in a finite-difference stencil must never replace that record.
        if at_center {
            crate::advanced::records::ordinary(|out| {
                use serde_json::json;
                out.insert("energy_hartree".into(), json!(energy));
                out.insert("reference_energy_hartree".into(), json!(energy - excitation));
                out.insert("dipole_au".into(), json!(dipole.excited_state));
                out.insert("target_root".into(), json!(root + 1));
                out.insert("gradient_hartree_per_bohr".into(), json!(gradient));
                out.insert("excitations".into(), json!([{
                    "root": root + 1, "energy_hartree": excitation,
                    "energy_ev": excitation * crate::advanced::HARTREE_TO_EV,
                    "oscillator_strength": oscillator, "transition_dipole_au": transition_dipole,
                }]));
            });
        }
        if report_gradient {
            const HARTREE_TO_EV: f64 = 27.211_386_245_988;
            println!();
            if let Some((_, medium, options)) = &solution {
                println!("  Equilibrium linear response for {}", self.label());
                println!(
                    "  Cavity with {} tesserae, {} points per sphere, radius scale {}",
                    medium.cavity().len(),
                    options.points_per_sphere,
                    options.radius_scale
                );
                println!(
                    "  Ground-state solution energy including corrections  {:.12} Eh",
                    energy - excitation
                );
                println!(
                    "  Solution energy G_0 + omega for root {}  {:.12} Eh",
                    root + 1,
                    energy
                );
                println!("  The solvent contribution is electrostatic only.");
            }
            println!(
                "  Excitation energy:      {:>16.8} Eh  ({:.4} eV)",
                excitation,
                excitation * HARTREE_TO_EV
            );
            println!("  Excited-state energy:   {energy:>16.8} Eh");
            println!("  Oscillator strength:    {oscillator:>16.8}");
            println!(
                "  Excited-state dipole:   {:>16.6} D   (change on excitation {:.6} D)",
                dipole.excited_state_debye(),
                dipole.difference_debye()
            );
            match transfer {
                Ok(value) => println!(
                    "  Charge-transfer distance:{:>15.4} A   ({:.4} e transferred)",
                    value.distance_angstrom(),
                    value.transferred_charge
                ),
                Err(reason) => println!("  Charge-transfer distance unavailable ({reason})"),
            }
            print_transition_blocks(&orbitals);
            println!("  Orbital-relaxation weight:{:>14.6}", relaxation);

            println!();
            println!("Units: Hartree/bohr");
            println!("--------------------------------------------------------------------------");
            println!(" Atom  Element             X                  Y                  Z");
            println!("--------------------------------------------------------------------------");
            for (index, atom) in molecule.atom.iter().enumerate() {
                let g = gradient[index];
                println!(
                    "{:>5}  {:>7}  {:>17.10e}  {:>17.10e}  {:>17.10e}",
                    index + 1,
                    atom.element,
                    g[0],
                    g[1],
                    g[2]
                );
            }
            println!("--------------------------------------------------------------------------");
            let maximum = gradient
                .iter()
                .flatten()
                .fold(0.0f64, |worst, value| worst.max(value.abs()));
            println!();
            println!("Maximum component: {maximum:.6e} Hartree/bohr");
            timings.report();
            super::embedding::finish_gradient(cli, embedding.as_ref())?;
            super::embedding::write_engrad(cli, energy, &gradient)?;
        }
        Ok(StatePoint {
            excitation,
            energy,
            gradient,
            dipole: dipole.excited_state,
            root,
        })
    }

    /// Choose the Hessian before computing the central solution. A
    /// singular state derivative must stay visible to the caller.
    fn analytical(&self, molecule: &Molecule, cli: &Cli) -> bool {
        cli.hessian_method == super::HessianMethod::Auto
            && self.hessian_capability(molecule).is_ok()
    }

    /// Keep a missing LXC distinct from a problem during the solve or a
    /// deliberate NumFreq / NumHessian request. Only the first case calls
    /// for a warning about the analytical derivative capability.
    fn hessian_capability(&self, molecule: &Molecule) -> Result<()> {
        check_excited_state_hessian(molecule, &self.options, &self.response, &self.specification)
    }

    /// Display a model-specific warning before the first displaced SCF.
    /// The fallback differentiates exactly the same state and spin channel.
    fn fallback_warning(&self, molecule: &Molecule, mode: &str) -> Option<String> {
        self.hessian_capability(molecule).err().map(|reason| format!(
            "Warning: only a numerical excited-state Hessian is available for {mode} {} because {reason}.\n  Using finite differences of the selected state's analytical gradients.",
            self.label()))
    }

    /// Converge the solvent more tightly than a single energy point. This
    /// keeps the induced-charge error small in a second derivative.
    fn hessian_solvent(&self, molecule: &Molecule) -> Result<Option<ContinuumSolvation>> {
        self.continuum
            .as_ref()
            .map(|options| {
                let mut tight = options.clone();
                tight.charge_tolerance = tight.charge_tolerance.min(1e-10);
                tight.potential_tolerance = tight.potential_tolerance.min(1e-9);
                tight.energy_tolerance = tight.energy_tolerance.min(1e-11);
                ContinuumSolvation::new(molecule, tight)
            })
            .transpose()
    }

    /// Report the electronic Hessian and permanent dipole response of the
    /// chosen root. Geometry-only corrections enter each energy derivative
    /// once and have no mixed electric derivative in this model.
    fn analytical_vibrations(&self, molecule: &mut Molecule, cli: &Cli, mode: &str) -> Result<()> {
        println!("\n{mode} analytical Hessian for {}", self.label());
        // The shared vibration reporter uses the analytical Jacobian as
        // a title marker if a library molecule has no input name.
        let with_ir = cli.freq || molecule.name.is_empty();
        match self.solve_hessian(molecule, with_ir)? {
            SolvedHessian::Rks(h) => self.report_analytical(molecule, cli, h, Center::Rks),
            SolvedHessian::Uks(h) => self.report_analytical(molecule, cli, h, Center::Uks),
        }
    }

    /// The frequency report and the crossed-gradient emission spectrum use
    /// the same state, fitting controls and response solver.
    fn solve_hessian(&self, molecule: &mut Molecule, with_ir: bool) -> Result<SolvedHessian> {
        let requested = self.root;
        if let Some(solvent) = self.hessian_solvent(molecule)? {
            // Keep the installed field private, including on failure. A
            // fresh equilibrium SCF supplies G0 and the state response.
            let mut solute = molecule.clone();
            println!("  Equilibrium solvent, moving cavity and induced-charge response");
            return if self.unrestricted {
                let h = unrestricted_kohn_sham_excited_state_hessian_in_continuum(
                    &mut solute,
                    &self.options,
                    &self.response,
                    &self.specification,
                    requested,
                    with_ir,
                    &solvent,
                )?;
                Ok(SolvedHessian::Uks(h))
            } else {
                let h = restricted_kohn_sham_excited_state_hessian_in_continuum(
                    &mut solute,
                    &self.options,
                    &self.response,
                    &self.specification,
                    requested,
                    with_ir,
                    &solvent,
                )?;
                Ok(SolvedHessian::Rks(h))
            };
        }
        if self.unrestricted {
            let h = unrestricted_kohn_sham_excited_state_hessian(
                molecule,
                &self.options,
                &self.response,
                &self.specification,
                requested,
                with_ir,
            )?;
            Ok(SolvedHessian::Uks(h))
        } else {
            let h = restricted_kohn_sham_excited_state_hessian(
                molecule,
                &self.options,
                &self.response,
                &self.specification,
                requested,
                with_ir,
            )?;
            Ok(SolvedHessian::Rks(h))
        }
    }

    /// Keep the already solved spin state and its diagnostics together
    /// through the geometry-only corrections and normal mode analysis.
    fn report_analytical<G>(
        &self,
        molecule: &mut Molecule,
        cli: &Cli,
        mut h: StateHessianResult<G>,
        center: fn(G) -> Center,
    ) -> Result<()> {
        let center =
            self.evaluate_with_center(molecule, cli, cli.gradient, Some(center(h.gradient)))?;
        let correction = crate::advanced::dft_corrections_from_cli(cli, molecule)?;
        if correction != Default::default() {
            h.hessian += &behemoth::dispersion::molecular_correction_hessian(molecule, &correction)?;
        }
        let max_gradient = center.gradient.iter().flatten().fold(0.0f64, |m, x| m.max(x.abs()));
        println!("  Selected root                           {}", center.root + 1);
        println!("  Electronic energy of the selected state  {:.12} Eh", center.energy);
        println!("  Maximum gradient component              {max_gradient:.4e} Eh/bohr");
        if cli.freq && max_gradient > 5e-4 {
            println!("  Warning: appreciable forces remain. Optimize this excited state before interpreting harmonic frequencies.");
        }
        println!("  Electronic Hessian solver              {:?}", h.solver);
        if h.solver == behemoth::hamiltonian::tddft::StateHessianSolver::MatrixFree {
            println!(
                "  Block GCR steps, CPKS and excitation    {}   {}",
                h.cpks_iterations, h.amplitude_iterations
            );
        }
        println!("  CPKS residual                           {:.4e}", h.cpks_residual);
        println!("  Normalized excitation residual          {:.4e}", h.root_residual);
        println!("  Excitation response residual            {:.4e}", h.amplitude_residual);
        println!("  Forward and adjoint derivative mismatch {:.4e} au", h.first_derivative_error);
        println!("  Excitation reciprocity error            {:.4e} au", h.reciprocity_error);
        let t = h.timings;
        println!("  Analytical Hessian wall times (s)");
        println!("    State and gradient including SCF     {:10.3}", t.gradient_seconds);
        println!("    Grid, integral and frame setup       {:10.3}", t.setup_seconds);
        println!("    Molecular integral derivatives       {:10.3}", t.integral_seconds);
        println!("    Explicit XC and higher derivatives   {:10.3}", t.xc_seconds);
        println!("    Response blocks and CPKS             {:10.3}", t.cpks_seconds);
        println!("    Orbital and excitation derivatives   {:10.3}", t.tangent_seconds);
        println!("    Bordered excitation response         {:10.3}", t.excitation_seconds);
        println!("    Complete state derivative            {:10.3}", t.total_seconds);
        if cli.freq {
            println!("  IR intensities from analytical derivatives of the relaxed permanent dipole.");
        }
        crate::advanced::report_vibrations(
            molecule, cli, center.energy, &h.hessian, None, h.dipole_derivatives.as_ref(),
        )
    }

    /// Install a fixed transition-density reference before the first
    /// displacement. With energy ordering, use overlap only as a guard and
    /// reject reordering. With follow_root, the solver can select a new index.
    /// An existing Opt + Freq anchor belongs to the initial optimization.
    fn prepare_stencil(&mut self) {
        self.response.root_following.get_or_insert_with(
            behemoth::hamiltonian::tddft::root_following::RootFollowing::shared,
        );
    }

    /// Evaluate an independent displaced copy in the shared electronic and
    /// grid context. Rejected trial geometries cannot update the anchor.
    fn displaced(&self, molecule: &Molecule, cli: &Cli) -> Result<StatePoint> {
        self.evaluate(&mut molecule.clone(), cli, false)
    }
}

/// Force constants for the relaxed upper surface, including the
/// geometry-only terms once. A failed response solve is a hard error.
/// Only a known missing analytical capability selects the gradient stencil.
#[cfg(feature = "libxc")]
pub(super) fn emission_hessian(
    molecule: &mut Molecule,
    cli: &Cli,
) -> Result<Option<ndarray::Array2<f64>>> {
    let surface = ExcitedSurface::new(cli, "emission")?;
    if let Some(warning) = surface.fallback_warning(molecule, "emission") {
        println!("{warning}");
        return Ok(None);
    }
    println!(
        "Emission study: analytical excited-state Hessian for {}",
        surface.label()
    );
    let mut hessian = match surface.solve_hessian(molecule, false)? {
        SolvedHessian::Rks(h) => h.hessian,
        SolvedHessian::Uks(h) => h.hessian,
    };
    let correction = crate::advanced::dft_corrections_from_cli(cli, molecule)?;
    if correction != Default::default() {
        hessian += &behemoth::dispersion::molecular_correction_hessian(molecule, &correction)?;
    }
    Ok(Some(hessian))
}

/// Build the gradient interface used by geometry optimization, scans,
/// emission and dynamics. The returned state energy includes the corrections.
#[cfg(feature = "libxc")]
pub(crate) fn excited_state_evaluator(
    cli: &Cli,
    task_description: &str,
) -> Result<(String, super::optimization::AoEvaluator)> {
    Ok(super::optimization::geometry_only(state_evaluator(
        cli,
        task_description,
    )?))
}

/// Expose the gap and matched root from the analytical force evaluation.
/// Common corrections and equilibrium solvent terms are already in E_I.
#[cfg(feature = "libxc")]
pub(super) fn state_evaluator(
    cli: &Cli,
    task_description: &str,
) -> Result<(String, super::optimization::StateEvaluator)> {
    let surface = ExcitedSurface::new(cli, task_description)?;
    let settings = cli.clone();
    Ok((
        surface.label(),
        Box::new(move |molecule| {
            let point = surface.evaluate(molecule, &settings, false)?;
            Ok(super::optimization::StatePoint {
                energy: point.energy,
                gradient: point.gradient,
                transition: Some((point.root, point.excitation)),
            })
        }),
    ))
}

#[cfg(not(feature = "libxc"))]
pub(crate) fn excited_state_evaluator(
    _cli: &Cli,
    task_description: &str,
) -> Result<(String, super::optimization::AoEvaluator)> {
    bail!("excited-state derivatives for {task_description} need the `libxc` feature")
}

/// Validate the one-based input against the requested response window
/// before converting to the zero-based library index.
pub(crate) fn root_index(cli: &Cli) -> Result<usize> {
    let root = cli.exact_response.root;
    ensure!(
        root >= 1,
        "`@tddft root` (--tddft-root) counts from one, matching the printed spectrum table; got {root}"
    );
    let requested = cli
        .exact_response
        .resolved_options(cli)
        .number_of_roots
        .unwrap_or(0);
    ensure!(
        requested >= root,
        "`@tddft root = {root}` (--tddft-root) needs at least {root} roots solved; raise `@tddft roots` (--tddft-roots) (currently \
         {requested})"
    );
    Ok(root - 1)
}

/// For a projected state Hessian the five or six rigid modes are the
/// eigenvalues closest to zero. A signed eigensort puts imaginary
/// vibrations before them. Keep those vibrations in the internal block
/// together with their mass and dipole contraction. A soft internal mode
/// may also fall below the normal-mode zero threshold, so move exactly
/// the expected number of columns and preserve the original order in
/// each group. This permutation is strictly for display.
fn state_mode_order(frequencies: &[f64], linear: bool) -> Vec<usize> {
    let n_rigid = 6 - usize::from(linear);
    let mut order: Vec<_> = (0..frequencies.len()).collect();
    order.sort_by(|&i, &j| frequencies[i].abs().total_cmp(&frequencies[j].abs()));
    let (rigid, internal) = order.split_at_mut(n_rigid.min(frequencies.len()));
    rigid.sort_unstable();
    internal.sort_unstable();
    order
}

/// Print the same sorted columns to the console and vibrational data
/// file for analytical, numerical and centroid spectra. Units are
/// atomic frequency, amu and km/mol. Preserve the eigensolver arrays
/// used for thermochemistry, including their original indices.
pub(crate) fn print_state_frequencies(
    name: &str,
    frequencies: &[f64],
    linear: bool,
    mass: &[f64],
    ir: Option<&[f64]>,
) -> Result<()> {
    ensure!(
        mass.len() == frequencies.len() && ir.is_none_or(|v| v.len() == frequencies.len()),
        "inconsistent dimensions of excited-state vibrational data"
    );
    let order = state_mode_order(frequencies, linear);
    let permute = |x: &[f64]| order.iter().map(|&i| x[i]).collect::<Vec<_>>();
    if ir.is_some()
        && order
            .iter()
            .skip(6 - usize::from(linear))
            .any(|&i| frequencies[i] < 0.)
    {
        println!("  IR values on imaginary modes are formal dipole derivatives squared. They have no absorption line assignment.");
    }
    behemoth::normalmode::print_frequencies(
        name,
        &permute(frequencies),
        linear,
        Some(&permute(mass)),
        ir.map(permute).as_deref(),
    )
}

/// Describe the choice between energy order and initial-state character.
pub(crate) fn print_state_following_warning(root: usize, following: bool) {
    if following {
        println!("Following initial state {root} by transition-density overlap. A low or ambiguous overlap stops the workflow.");
        return;
    }
    println!("State {root} uses energy order. Geometry workflows stop on a change of character. Set `@tddft follow_root = on` to follow the initial transition density.");
}

/// Compute one reported derivative job. The undisplaced solution establishes
/// the reference energy used for thermochemistry and anchors the transition
/// density before a numerical stencil. Analytical jobs evaluate the energy
/// curvature directly. Both paths use the relaxed permanent dipole
/// in atomic units, including nuclei, along the same state's normal modes.
/// They do not involve the optical transition dipole or its arbitrary phase.
#[cfg(feature = "libxc")]
pub(crate) fn run_excited_state_derivatives(molecule: &mut Molecule, cli: &Cli) -> Result<()> {
    let mut surface = ExcitedSurface::new(cli, "a nuclear derivative")?;
    let vibrational = cli.freq || cli.hessian;
    let mode = if cli.exact_response.tda {
        "TDA"
    } else {
        "TDDFT"
    };
    if cli.exact_response.degenerate_roots > 1 {
        return multiplet::run(&surface, molecule, cli, mode);
    }
    if cli.gradient {
        println!(
            "\nExcited-state nuclear gradient: {} {}, state {}",
            if surface.unrestricted { "UKS" } else { "RKS" },
            surface.specification,
            surface.root + 1
        );
        if surface.continuum.is_some() {
            println!("  {mode} with equilibrium solvent response");
        }
    }
    print_state_following_warning(surface.root + 1, cli.exact_response.follow_root);
    if vibrational {
        use behemoth::correlation::dft::functionals::{
            libxc_semilocal_family, LibxcSemilocalFamily,
        };
        // One occupied spatial orbital gives tau=tau_W. Near a stationary
        // point of that orbital both can vanish. An atom-centered grid may
        // sample a very sharp integrand along a symmetry axis. Even perfectly
        // consistent derivatives of that grid can give poor frequencies.
        if !surface.unrestricted
            && molecule.atom.len() > 1
            && molecule.electron_count()? == 2
            && matches!(
                libxc_semilocal_family(&surface.specification),
                Ok(LibxcSemilocalFamily::Mgga | LibxcSemilocalFamily::HybridMgga)
            )
        {
            println!("  Warning: with one occupied orbital, meta-GGA curvatures can be very sensitive to grid orientation.");
            println!("  Check a rotated geometry and a finer grid before interpreting these frequencies.");
        }
        if surface.analytical(molecule, cli) {
            return surface.analytical_vibrations(molecule, cli, mode);
        }
        if let Some(warning) = surface.fallback_warning(molecule, mode) {
            println!("  {warning}");
        }
        surface.prepare_stencil();
    }
    let center = surface.evaluate(molecule, cli, cli.gradient)?;
    if !vibrational {
        return Ok(());
    }
    println!(
        "\n{mode} numerical Hessian for {} (reference root {})",
        surface.label(),
        center.root + 1
    );
    println!(
        "  Electronic energy of the selected state  {:.12} Eh",
        center.energy
    );
    if !cli.exact_response.follow_root {
        println!("  Checking state identity at each displacement by transition-density overlap.");
    }
    if cli.freq {
        println!("  Infrared intensities use the relaxed permanent dipole of this state.");
    }
    crate::advanced::run_numerical_hessian_and_frequencies(
        molecule,
        cli,
        center.energy,
        |d| Ok(surface.displaced(d, cli)?.gradient),
        |d| Ok(surface.displaced(d, cli)?.dipole),
    )
}

#[cfg(not(feature = "libxc"))]
pub(crate) fn run_excited_state_derivatives(_molecule: &mut Molecule, _cli: &Cli) -> Result<()> {
    bail!("Excited-state derivatives need the `libxc` feature")
}

#[cfg(all(test, feature = "libxc"))]
#[path = "excited_state_derivative_tests.rs"]
mod tests;
