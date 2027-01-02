//! CLI controls and reporting for the full occupied-virtual response engine.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};
use behemoth::correlation::dft::{RksOptions, RksResult, UksResult};
use behemoth::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfResult};
use behemoth::symmetry::molecule::{configuration_terms, ConfigurationSpectrum};
use ndarray::Array2;
use behemoth::hamiltonian::tddft::dominant::dominant_configurations;
use behemoth::hamiltonian::tddft::{
    tdhf_from_rhf, ExactResponseMode, ExactResponseOptions, ExactResponseResult,
    ExactResponseSolver, ExactSpinChannel, ResponseIntegralSource, StateHessianSolver,
};
use behemoth::molecule::Molecule;

#[cfg(feature = "libxc")]
use super::FunctionalChoice;
use super::{Cli, MethodChoice, SpinPol, TwoElectronChoice};

#[derive(Debug, Clone)]
pub(crate) struct ExactResponseCli {
    pub enabled: bool,
    pub tda: bool,
    pub options: ExactResponseOptions,
    /// Which excited state derivatives are taken for, counting from **one**
    /// so that it matches the printed spectrum table and ORCA's `IROOT`.
    pub root: usize,
    /// Number of degenerate roots, starting at root. A value of one
    /// requests the normal isolated-state derivative.
    pub degenerate_roots: usize,
    /// Match transition-density character to the initial geometry in a
    /// derivative workflow. An Opt + Freq job shares one fixed reference.
    pub follow_root: bool,
    /// Explicit, independent jobs never share a reference implicitly.
    pub follow_read: Option<String>,
    pub follow_write: Option<String>,
    /// Spin-flip TDA from a high-spin reference, ORCA's `%tddft SF true`.
    ///
    /// A different method rather than a setting: the reference is the
    /// high-spin determinant, the excitations flip one spin, and the states
    /// reached have `M_S` one lower. Sharing the `--tddft` flag family keeps
    /// the roots and solver keywords meaning the same thing.
    pub spin_flip: bool,
    spin_explicit: bool,
    settings_explicit: bool,
    /// Explicit fitted request, or inherited from a fitted DFT reference.
    fitted: bool,
    /// Keep a deliberate four-centre response even when RI-JK is the DFT default.
    pub(super) exact_requested: bool,
    /// Auxiliary basis override; `None` reuses the reference's own JK basis.
    fitted_auxiliary_basis: Option<String>,
}

impl Default for ExactResponseCli {
    fn default() -> Self {
        Self {
            enabled: false,
            tda: false,
            options: ExactResponseOptions {
                response_mode: ExactResponseMode::Coupled,
                // Dense while the nS x nS matrices are cheap, matrix-free
                // (Davidson for TDA, Stratmann for full TDDFT) beyond
                // AUTO_MATRIX_FREE_DIMENSION configurations.
                solver: ExactResponseSolver::Auto,
                ..ExactResponseOptions::default()
            },
            root: 1,
            degenerate_roots: 1,
            follow_root: false,
            follow_read: None,
            follow_write: None,
            spin_flip: false,
            spin_explicit: false,
            settings_explicit: false,
            fitted: false,
            exact_requested: false,
            fitted_auxiliary_basis: None,
        }
    }
}

impl ExactResponseCli {
    pub fn parse_argument(&mut self, args: &[String], index: &mut usize) -> Result<bool> {
        let flag = args[*index].as_str();
        match flag {
            "--tddft-follow-read" | "--tddft-follow-write" => {
                self.settings_explicit = true;
                *index += 1;
                let path = super::value(args, *index, flag)?.to_string();
                ensure!(!path.trim().is_empty(), "{flag} needs a nonempty filename");
                if flag.ends_with("-read") {
                    self.follow_read = Some(path);
                } else {
                    self.follow_write = Some(path);
                }
            }
            "--tddft-follow-root" => {
                self.settings_explicit = true;
                *index += 1;
                self.follow_root = super::input::parse_input_bool(super::value(args,*index,flag)?)?;
            }
            "--tddft" | "--tdhf" => self.enabled = true,
            "--tddft-tda" | "--tda-exact" => {
                self.enabled = true;
                self.tda = true;
            }
            "--tddft-ri" | "--tddft-fitted" => {
                self.settings_explicit = true;
                self.fitted = true;
            }
            "--tddft-exact" => {
                self.settings_explicit = true;
                self.exact_requested = true;
            }
            "--spin-flip" | "--tddft-sf" => {
                self.enabled = true;
                self.tda = true;
                self.spin_flip = true;
            }
            "--tddft-root" | "--tddft-iroot" => {
                self.settings_explicit = true;
                *index += 1;
                let value = super::value(args, *index, "--tddft-root")?;
                let parsed: usize = value.parse()?;
                if parsed == 0 {
                    bail!(
                        "`@tddft root` (--tddft-root) counts from one, matching the printed spectrum table                          (state 1 is the lowest excitation)"
                    );
                }
                self.root = parsed;
            }
            "--tddft-roots" | "--tddft-degenerate-roots" | "--tddft-solver" | "--tddft-hessian-solver" | "--tddft-spin" | "--tddft-tolerance"
            | "--tddft-maxiter" | "--tddft-aux" | "--tddft-grad-tolerance"
            | "--tddft-zvector-tolerance" => {
                *index += 1;
                let value = super::value(args, *index, flag)?;
                self.settings_explicit = true;
                match flag {
                    "--tddft-roots" => self.options.number_of_roots = Some(value.parse()?),
                    "--tddft-degenerate-roots" => {
                        self.degenerate_roots = value.parse()?;
                        ensure!(
                            self.degenerate_roots > 0,
                            "degenerate_roots must be positive"
                        );
                    }
                    "--tddft-aux" => {
                        // Naming a basis is itself a request for fitted
                        // integrals; requiring both flags would only create a
                        // silently ignored setting.
                        self.fitted = true;
                        self.fitted_auxiliary_basis = Some(value.to_string());
                    }
                    "--tddft-tolerance" => self.options.davidson_tolerance = value.parse()?,
                    "--tddft-maxiter" => self.options.davidson_max_iterations = value.parse()?,
                    "--tddft-grad-tolerance" => {
                        self.options.gradient_response_tolerance = value.parse()?;
                    }
                    "--tddft-zvector-tolerance" => {
                        self.options.zvector_tolerance = value.parse()?;
                    }
                    "--tddft-hessian-solver" => {
                        self.options.hessian_solver =
                            match value.trim().to_ascii_lowercase().as_str() {
                                "auto" => StateHessianSolver::Auto,
                                "dense" => StateHessianSolver::Dense,
                                "matrix_free" | "matrix-free" | "matrixfree" => {
                                    StateHessianSolver::MatrixFree
                                }
                                _ => {
                                    bail!("TDDFT hessian_solver must be auto, dense or matrix_free")
                                }
                            };
                    }
                    "--tddft-solver" => {
                        self.options.solver = match value.to_ascii_lowercase().as_str() {
                            "auto" => ExactResponseSolver::Auto,
                            "dense" => ExactResponseSolver::Dense,
                            "davidson" => ExactResponseSolver::Davidson,
                            // Van Lenthe and Pulay's space-saving recursion.
                            // Several spellings because the input file, not the
                            // command line, is how this is normally reached.
                            "lowmem" | "low-memory" | "low_memory" | "space-saving"
                            | "vlp" => ExactResponseSolver::DavidsonLowMemory,
                            _ => bail!(
                                "--tddft-solver must be auto, dense, davidson or lowmem \
                                 (lowmem is van Lenthe and Pulay's space-saving Davidson: \
                                 a few vectors instead of a growing expansion space, at roughly \
                                 twice the operator applications)"
                            ),
                        };
                    }
                    "--tddft-spin" => {
                        self.spin_explicit = true;
                        self.options.spin_channel = match value.to_ascii_lowercase().as_str() {
                            "singlet" => ExactSpinChannel::Singlet,
                            "triplet" => ExactSpinChannel::Triplet,
                            "unrestricted" => ExactSpinChannel::Unrestricted,
                            _ => bail!("--tddft-spin must be singlet, triplet, or unrestricted"),
                        };
                    }
                    _ => unreachable!(),
                }
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Selects fitted response integrals programmatically, as `--tddft-ri`
    /// would; used by workflows that decide the integral source themselves.
    pub fn enable_fitted(&mut self) {
        self.fitted = true;
    }

    /// Resolve method and solver defaults. An independent job gets a fresh
    /// root anchor. A continuation inherits the one its optimizer used.
    pub fn resolved_options(&self, cli: &Cli) -> ExactResponseOptions {
        let mut options = self.options.clone();
        // Geometry workflows in energy order use the same fixed reference
        // as a guard. A relabelled state is accepted only with follow_root.
        let guard = cli.opt
            || cli.scan
            || cli.has_new_optimizer_task()
            || cli.emission
            || cli.opt_meci
            || cli.moldyn.is_some();
        if self.follow_root || guard {
            options.root_following.get_or_insert_with(
                behemoth::hamiltonian::tddft::root_following::RootFollowing::shared,
            );
        } else {
            options.root_following = None;
        }
        options.response_mode = if self.tda {
            ExactResponseMode::Tda
        } else {
            ExactResponseMode::Coupled
        };
        if !self.spin_explicit && cli.method == MethodChoice::Uks {
            options.spin_channel = ExactSpinChannel::Unrestricted;
        }
        if let Some(memory) = cli.max_memory_mb {
            options.max_memory_mb = memory;
        }
        options.integral_source = if self.fitted {
            ResponseIntegralSource::Fitted {
                // Defaulting to the reference's own JK basis keeps ground state
                // and response on one fitting domain unless overridden.
                auxiliary_basis: self
                    .fitted_auxiliary_basis
                    .clone()
                    .unwrap_or_else(|| cli.jk_basis.clone()),
            }
        } else {
            ResponseIntegralSource::Exact
        };
        options
    }

    pub fn validate(&self, cli: &Cli) -> Result<()> {
        ensure!(!(self.fitted && self.exact_requested),
            "Choose one TD integral source. Exact response integrals conflict with a fitted TD basis or --tddft-ri");
        if !self.enabled {
            if self.settings_explicit {
                bail!("TDDFT settings require --tddft or --tddft-tda");
            }
            return Ok(());
        }
        // Spin flip inverts the usual requirement: it needs an *open-shell*
        // Hartree-Fock reference, because the high-spin determinant is the one
        // that is a single determinant. So it is checked on its own terms
        // rather than against the closed-shell response rule below.
        if self.spin_flip {
            if !matches!(cli.method, MethodChoice::Hf | MethodChoice::Uhf) {
                bail!(
                    "spin-flip TDA is implemented for a Hartree-Fock reference, where it is \
                     exact SF-CIS: use --method hf or --method uhf. The collinear spin-flip \
                     exchange-correlation kernel a Kohn-Sham reference would need is not \
                     implemented."
                );
            }
        } else if !matches!(
            cli.method,
            MethodChoice::Hf | MethodChoice::Rks | MethodChoice::Uks
        ) || (cli.method == MethodChoice::Hf
            && (cli.multiplicity != 1 || cli.spin != SpinPol::Rhf))
        {
            bail!("full TDDFT/TDHF currently requires RKS, UKS, or closed-shell RHF");
        }
        // Check the functional's actual derivative/kernel boundary before a
        // generic suggestion to switch integral backend. A separated excited-
        // state gradient cannot be enabled by selecting fitted integrals.
        if matches!(cli.method, MethodChoice::Rks | MethodChoice::Uks) && !self.spin_flip {
            validate_functional(cli, self.resolved_options(cli).spin_channel)?;
        }
        if !self.spin_flip && cli.two_electron != TwoElectronChoice::Exact && !self.fitted {
            bail!(
                "full TDDFT/TDHF with --two-electron {} requires fitted response integrals; \
                 add `ri_aux = true` to @tddft (optionally `aux = BASIS`; --tddft-ri-aux true / --tddft-aux on the command line), or run the reference on exact integrals (no -RIJK)",
                cli.two_electron
            );
        }
        // Excited-state derivatives exist for Kohn-Sham references through the
        // response gradient; everything else still has spectra only.
        let wants_derivatives = cli.gradient
            || cli.hessian
            || cli.freq
            || cli.opt
            || cli.conformer_search
            || cli.scan
            || cli.has_new_optimizer_task()
            || cli.opt_meci
            || cli.emission
            || cli.moldyn.is_some();
        // A non-smooth branch has no individual harmonic Hessian. Keep
        // the complete electronic block together and never pass this
        // request to a geometry or finite-difference single-state driver.
        if self.degenerate_roots > 1 {
            ensure!((cli.hessian || cli.freq) && !cli.opt && !self.follow_root
                    && !cli.gradient && cli.hessian_method == super::HessianMethod::Auto,
                    "degenerate_roots requires a standalone analytical Hessian or Freq without follow_root");
            let solved = self.resolved_options(cli).number_of_roots.unwrap_or(0);
            ensure!(
                self.root
                    .checked_add(self.degenerate_roots - 1)
                    .is_some_and(|last| last <= solved),
                "increase @tddft roots to include the full degenerate block"
            );
        }
        if self.follow_root && !wants_derivatives {
            bail!("@tddft follow_root requires a geometry/gradient workflow; a standalone spectrum has no reference state to follow");
        }
        if self.follow_read.is_some() || self.follow_write.is_some() {
            ensure!(
                self.follow_root,
                "TDDFT follow_read and follow_write require follow_root = on"
            );
            ensure!(
                self.follow_read.is_none() || self.follow_write.is_none(),
                "choose either TDDFT follow_read or follow_write"
            );
        }
        if (cli.hessian || cli.freq)
            && (cli.scan || cli.has_new_optimizer_task() || cli.moldyn.is_some()
                || cli.emission || cli.opt_meci)
        {
            bail!("TDDFT Hessian or Freq requires a single reference geometry. Use a standalone job or Opt followed by Freq.");
        }
        if wants_derivatives {
            let response = self.resolved_options(cli);
            response.validate_gradient_solver()?;
            if !matches!(cli.method, MethodChoice::Rks | MethodChoice::Uks) {
                bail!(
                    "excited-state derivatives need a Kohn-Sham reference: use --method rks or                      --method uks. TDHF from a bare Hartree-Fock reference has excitation                      energies only."
                );
            }
            if !self.fitted {
                ensure!(
                    cli.point_charge_file.is_none(),
                    "exact-integral TDDFT derivatives do not support fixed external charges"
                );
            }
            if self.root < 1 {
                bail!("`@tddft root` (--tddft-root) counts from one");
            }
            let solved = self.resolved_options(cli).number_of_roots.unwrap_or(0);
            if solved < self.root {
                bail!(
                    "`@tddft root = {}` (--tddft-root) needs at least {} roots solved; raise `@tddft roots` (--tddft-roots)                      (currently {solved})",
                    self.root,
                    self.root
                );
            }
            if cli.opt_meci {
                ensure!(cli.meci_lower >= 1 && cli.meci_upper >= 1 && cli.meci_lower != cli.meci_upper
                    && cli.meci_lower.max(cli.meci_upper) <= solved,
                    "MECI requires two distinct excited states in the solved root window (1 through {solved})");
            }
            if cli.conformer_search {
                bail!(
                    "excited-state conformer search is not wired yet; --gradient, --opt, --freq, \
                     --hessian, --scan and molecular dynamics (todo = mdrun) are"
                );
            }
        }
        if self.spin_flip {
            if cli.multiplicity < 3 {
                bail!(
                    "spin-flip starts from the **high-spin** reference, so the multiplicity must \
                     be at least 3; got {}. For a closed-shell singlet target, use the triplet.",
                    cli.multiplicity
                );
            }
            if cli.gradient || cli.hessian || cli.freq || cli.opt || cli.scan {
                bail!("spin-flip states have no analytic gradient yet, so derivatives are unavailable");
            }
        }
        if cli.stda || cli.stddft || cli.tda || cli.rpa || cli.apsg || cli.casci {
            bail!("choose full TDDFT/TDHF or another correlation/response task in one invocation");
        }
        let options = self.resolved_options(cli);
        if options.number_of_roots == Some(0)
            || options.davidson_max_iterations == 0
            || !options.davidson_tolerance.is_finite()
            || options.davidson_tolerance <= 0.0
        {
            bail!(
                "TDDFT roots, iteration limit, and finite convergence tolerance must be positive"
            );
        }
        if (cli.method == MethodChoice::Uks)
            != (options.spin_channel == ExactSpinChannel::Unrestricted)
        {
            bail!("UKS requires --tddft-spin unrestricted; RHF/RKS require singlet or triplet");
        }
        Ok(())
    }
}

#[cfg(feature = "libxc")]
pub(super) fn functional_specification(cli: &Cli) -> Result<&str> {
    let name = cli
        .functional
        .as_deref()
        .context("TDDFT requires a functional")?;
    Ok(match crate::advanced::parse_native_xc(name) {
        Some(FunctionalChoice::Svwn5) => "lda_x+lda_c_vwn",
        Some(FunctionalChoice::SlaterPw92) => "lda_x+lda_c_pw",
        Some(_) => bail!("full TDDFT requires analytical XC response kernels; select a production functional such as SVWN5, PBE, or PBE0"),
        None => crate::advanced::named_libxc_method(name).unwrap_or_else(|| name.strip_prefix("libxc:").unwrap_or(name)),
    })
}

#[cfg(feature = "libxc")]
fn validate_functional(cli: &Cli, spin: ExactSpinChannel) -> Result<()> {
    // Double hybrids assemble their own weighted semilocal components.
    // Validating a monolithic XC identifier here would use the wrong
    // response and bypass the perturbative model.
    if cli.functional.as_deref().and_then(
        behemoth::correlation::double_hybrid::DoubleHybridMethod::resolve
    ).is_some() {
        return super::double_hybrid::validate(cli);
    }
    use behemoth::correlation::dft::functionals::{
        libxc_semilocal_family, LibxcAssembledGga, LibxcAssembledLda, LibxcAssembledMgga,
        GgaThirdDerivativeFunctional, LdaThirdDerivativeFunctional, LibxcHybridGga,
        LibxcSemilocalFamily, MggaThirdDerivativeFunctional, Pbeh3cGga,
    };
    let wants_derivatives = cli.gradient
        || cli.hessian
        || cli.freq
        || cli.opt
        || cli.scan
        || cli.emission
        || cli.opt_meci
        || cli.has_new_optimizer_task()
        || cli.moldyn.is_some();
    if cli
        .functional
        .as_deref()
        .is_some_and(crate::advanced::is_pbeh_3c_functional)
    {
        Pbeh3cGga::new()?;
    } else {
        let spec = functional_specification(cli)?;
        let family = libxc_semilocal_family(spec)?;
        match family {
            LibxcSemilocalFamily::Lda => {
                let kxc = match LibxcAssembledLda::parse(spec)? {
                    LibxcAssembledLda::Single(f) => f.supports_third_derivatives(),
                    LibxcAssembledLda::Pair(f) => f.supports_third_derivatives(),
                };
                ensure!(!wants_derivatives || kxc,
                    "LibXC lacks analytical third derivatives for {spec}. No state gradient is available for an analytical Hessian or gradient differences.");
            }
            LibxcSemilocalFamily::Gga => {
                let kxc = match LibxcAssembledGga::parse(spec)? {
                    LibxcAssembledGga::Single(f) => f.supports_third_derivatives(),
                    LibxcAssembledGga::Pair(f) => f.supports_third_derivatives(),
                };
                ensure!(!wants_derivatives || kxc,
                    "LibXC lacks analytical third derivatives for {spec}. No state gradient is available for an analytical Hessian or gradient differences.");
            }
            LibxcSemilocalFamily::HybridGga => {
                let f=LibxcHybridGga::new_for_scf(spec)?;
                ensure!(f.vv10_parameters()?.is_none(),"VV10 nonlocal TDDFT/TDA kernel is not implemented");
                if f.range_separation().is_some() { validate_range_response(cli)?; }
                if wants_derivatives {
                    ensure!(f.supports_third_derivatives(),
                        "LibXC lacks analytical third derivatives for {spec}. No state gradient is available for an analytical Hessian or gradient differences.");
                }
            }
            LibxcSemilocalFamily::Mgga | LibxcSemilocalFamily::HybridMgga => {
                let (f, _, range) = LibxcAssembledMgga::for_response(spec)?;
                if range.is_some() {
                    validate_range_response(cli)?;
                }
                if wants_derivatives {
                    // KXC is needed even for differences of gradients. LXC
                    // selects the analytical Hessian later, once the actual
                    // RKS and response settings (including RI) are known.
                    let kxc =
                        if cli.method == MethodChoice::Uks || spin == ExactSpinChannel::Triplet {
                            f.supports_third_derivatives()
                        } else {
                            f.supports_restricted_third_derivatives()
                        };
                    ensure!(kxc,
                        "LibXC lacks analytical third derivatives for {spec}. No state gradient is available for an analytical Hessian or gradient differences.");
                }
            }
        }
    }
    Ok(())
}

/// Keep the screened reference and response on the same integral model.
/// The same fixed exchange kernel is used in solution and in vacuum.
#[cfg(feature = "libxc")]
fn validate_range_response(cli:&Cli)->Result<()> {
    let options=cli.exact_response.resolved_options(cli);
    ensure!(!options.integral_source.is_fitted(),
        "range-separated TDDFT/TDA currently requires exact response integrals");
    ensure!(cli.two_electron==TwoElectronChoice::Exact && cli.dft_cholesky_threshold.is_none(),
        "range-separated TDDFT/TDA requires an exact SCF reference; RI/Cholesky response is not connected");
    if cli.gradient || cli.hessian || cli.freq || cli.opt || cli.scan || cli.conformer_search
        || cli.has_new_optimizer_task() || cli.opt_meci || cli.emission || cli.moldyn.is_some()
    {
        ensure!(
            matches!(cli.method, MethodChoice::Rks | MethodChoice::Uks)
                && cli.point_charge_file.is_none(),
            "range-separated derivatives require RKS or UKS without external point charges"
        );
    }
    Ok(())
}

#[cfg(not(feature = "libxc"))]
fn validate_functional(_cli: &Cli, _spin: ExactSpinChannel) -> Result<()> {
    bail!("full DFT response requires a build with the libxc feature; RHF TDHF remains available")
}

pub(crate) fn run_rhf(molecule: &mut Molecule, cli: &Cli, reference: &RhfResult) -> Result<()> {
    if !cli.exact_response.enabled {
        return Ok(());
    }
    let started = Instant::now();
    let response = tdhf_from_rhf(
        molecule,
        reference,
        cli.exact_response.resolved_options(cli),
    )?;
    let terms = restricted_terms(molecule, reference.basis_representation, &reference.molecular_orbitals, &reference.orbital_energies, &response);
    report(&response, started.elapsed().as_secs_f64(), &terms)
}

pub(crate) fn run_rks(
    molecule: &mut Molecule,
    cli: &Cli,
    reference: &RksResult,
    scf: &RksOptions,
) -> Result<()> {
    if !cli.exact_response.enabled {
        return Ok(());
    }
    #[cfg(feature = "libxc")]
    {
        use behemoth::correlation::dft::functionals::*;
        use behemoth::hamiltonian::tddft::*;
        let started = Instant::now();
        let options = cli.exact_response.resolved_options(cli);
        let response = if cli
            .functional
            .as_deref()
            .is_some_and(crate::advanced::is_pbeh_3c_functional)
        {
            hybrid_gga_tddft_from_rks_with_functional(
                molecule,
                reference,
                scf,
                Pbeh3cGga::new()?,
                reference.exact_exchange_fraction,
                options,
            )?
        } else {
            let spec = functional_specification(cli)?;
            match libxc_semilocal_family(spec)? {
                LibxcSemilocalFamily::Lda => lda_tddft_from_rks_with_functional(
                    molecule,
                    reference,
                    scf,
                    LibxcAssembledLda::parse(spec)?,
                    options,
                )?,
                LibxcSemilocalFamily::Gga => gga_tddft_from_rks_with_functional(
                    molecule,
                    reference,
                    scf,
                    LibxcAssembledGga::parse(spec)?,
                    options,
                )?,
                LibxcSemilocalFamily::HybridGga => {
                    hybrid_gga_tddft_from_rks(molecule, reference, scf, spec, options)?
                }
                // Exhaustive on purpose. A `_` arm here is what kept the
                // meta-GGA families unreachable from the command line long
                // after the kernels themselves existed: adding a variant to
                // `LibxcSemilocalFamily` produced no compiler error, only a
                // runtime message.
                LibxcSemilocalFamily::Mgga => {
                    mgga_tddft_from_rks(molecule, reference, scf, spec, options)?
                }
                LibxcSemilocalFamily::HybridMgga => {
                    hybrid_mgga_tddft_from_rks(molecule, reference, scf, spec, options)?
                }
            }
        };
        let terms = restricted_terms(molecule, reference.basis_representation, &reference.molecular_orbitals, &reference.orbital_energies, &response);
        report(&response, started.elapsed().as_secs_f64(), &terms)
    }
    #[cfg(not(feature = "libxc"))]
    {
        let _ = (molecule, reference, scf);
        validate_functional(cli, ExactSpinChannel::Singlet)
    }
}

pub(crate) fn run_uks(
    molecule: &mut Molecule,
    cli: &Cli,
    reference: &UksResult,
    scf: &RksOptions,
) -> Result<()> {
    if !cli.exact_response.enabled {
        return Ok(());
    }
    #[cfg(feature = "libxc")]
    {
        use behemoth::correlation::dft::functionals::*;
        use behemoth::hamiltonian::tddft::*;
        let started = Instant::now();
        let options = cli.exact_response.resolved_options(cli);
        let response = if cli
            .functional
            .as_deref()
            .is_some_and(crate::advanced::is_pbeh_3c_functional)
        {
            unrestricted_hybrid_gga_tddft_from_uks_with_functional(
                molecule,
                reference,
                scf,
                Pbeh3cGga::new()?,
                reference.exact_exchange_fraction,
                options,
            )?
        } else {
            let spec = functional_specification(cli)?;
            match libxc_semilocal_family(spec)? {
                LibxcSemilocalFamily::Lda => unrestricted_lda_tddft_from_uks_with_functional(
                    molecule,
                    reference,
                    scf,
                    LibxcAssembledLda::parse(spec)?,
                    options,
                )?,
                LibxcSemilocalFamily::Gga => {
                    unrestricted_gga_tddft_from_uks(molecule, reference, scf, spec, options)?
                }
                LibxcSemilocalFamily::HybridGga => {
                    unrestricted_hybrid_gga_tddft_from_uks(molecule, reference, scf, spec, options)?
                }
                // Exhaustive, for the same reason the restricted arm is.
                LibxcSemilocalFamily::Mgga => {
                    unrestricted_mgga_tddft_from_uks(molecule, reference, scf, spec, options)?
                }
                LibxcSemilocalFamily::HybridMgga => {
                    unrestricted_hybrid_mgga_tddft_from_uks(molecule, reference, scf, spec, options)?
                }
            }
        };
        report(&response, started.elapsed().as_secs_f64(), &[])
    }
    #[cfg(not(feature = "libxc"))]
    {
        let _ = (molecule, reference, scf);
        validate_functional(cli, ExactSpinChannel::Unrestricted)
    }
}

/// Symmetry terms of the roots of a restricted (singlet or triplet)
/// spectrum (`behemoth::symmetry`): the notice of the detected point group
/// is printed here; `None` per root for an unrestricted reference or
/// without symmetry.
fn restricted_terms(
    molecule: &Molecule,
    representation: RhfBasisRepresentation,
    coefficients: &Array2<f64>,
    orbital_energies: &[f64],
    response: &ExactResponseResult,
) -> Vec<Option<String>> {
    let multiplicity = match response.spin_channel {
        ExactSpinChannel::Singlet => 1,
        ExactSpinChannel::Triplet => 3,
        ExactSpinChannel::Unrestricted => return vec![None; response.excitation_energies.len()],
    };
    let configurations: Vec<(usize, usize)> = response.configurations.iter().map(|c| (c.occupied, c.virtual_orbital)).collect();
    let spectrum = ConfigurationSpectrum { vectors: response.transition_vectors.view(), energies: &response.excitation_energies, multiplicity };
    configuration_terms(molecule, representation, coefficients.view(), orbital_energies, &configurations, &[spectrum]).remove(0)
}

fn report(response: &ExactResponseResult, seconds: f64, terms: &[Option<String>]) -> Result<()> {
    let name = response
        .reference_method
        .response_name(response.response_mode);
    crate::advanced::records::spectrum(
        name, response.spin_channel.as_str(), &response.excitation_energies,
        response.oscillator_strengths.as_deref(),
    );
    crate::advanced::records::collect(|out| {
        if let Some(states) = out.get_mut("excitations").and_then(serde_json::Value::as_array_mut) {
            for (i, state) in states.iter_mut().enumerate() {
                let dipole = response.transition_dipoles.as_ref()
                    .and_then(|values| values.get(i)).copied().unwrap_or([0.; 3]);
                state["transition_dipole_au"] = serde_json::json!(dipole);
            }
        }
    });
    let path = if response.response_mode == ExactResponseMode::Tda {
        "exact_tda_spectrum.dat"
    } else {
        "tddft_spectrum.dat"
    };
    let mut output =
        BufWriter::new(File::create(path).with_context(|| format!("creating {path}"))?);
    writeln!(
        output,
        "# {name}; {} channel",
        response.spin_channel.as_str()
    )?;
    writeln!(
        output,
        "# root energy_Hartree energy_eV wavelength_nm oscillator_strength"
    )?;
    println!(
        "\nFull {name} excitation spectrum ({})",
        response.spin_channel.as_str()
    );
    println!("  Configurations: {}", response.configurations.len());
    // The symmetry column (`behemoth::symmetry`) when the roots carry terms.
    let labelled = terms.iter().any(Option::is_some);
    let symmetry_header = if labelled { "  Symmetry" } else { "" };
    println!("  Root       Energy / eV   Wavelength / nm   Oscillator strength  Dominant          Weight{symmetry_header}");
    // The dominant pair (relative to the frontier) of each root: with the
    // orbitals (wf2molden) it gives the state's symmetry and character.
    let dominant = dominant_configurations(&response.configurations, &response.transition_vectors);
    for (root, &energy) in response.excitation_energies.iter().enumerate() {
        let ev = energy * 27.211_386_245_988;
        let wavelength = if ev > 0.0 {
            1239.841_984_332_002_6 / ev
        } else {
            f64::INFINITY
        };
        let strength = response
            .oscillator_strengths
            .as_ref()
            .map(|values| format!("{:.10}", values[root]))
            .unwrap_or_else(|| "unavailable".to_string());
        let (pair, weight) = dominant.get(root).map(|d| (d.label(), d.weight)).unwrap_or_else(|| ("-".to_string(), f64::NAN));
        let term = if labelled { format!("  {}", terms.get(root).cloned().flatten().unwrap_or_else(|| "?".into())) } else { String::new() };
        println!(
            "  {:4}  {:16.8}  {:16.4}  {strength:>20}  {pair:<16}  {weight:.3}{term}",
            root + 1,
            ev,
            wavelength
        );
        writeln!(
            output,
            "{} {energy:.14} {ev:.10} {wavelength:.8} {strength}",
            root + 1
        )?;
    }
    output.flush()?;
    if let Some(iterations) = response.diagnostics.davidson_iterations {
        println!("  Davidson iterations: {iterations}");
    }
    // The matrix-free operator accumulates its own component times. Printing
    // them turns "the response was slow" into a statement about which
    // contraction was slow, which is otherwise only visible from a debugger.
    // Opt-in component times of the matrix-free operator, printed under the
    // same BEHEMOTH_PROFILE_* convention as the Davidson subspace trace so the
    // default output is unchanged.
    if std::env::var_os("BEHEMOTH_PROFILE_RESPONSE").is_some() {
        if let Some(timings) = response.diagnostics.operator_timings {
            println!("  Operator applications: {}", timings.applications);
            for (label, value) in [
                ("transition density", timings.transition_density_seconds),
                ("Coulomb", timings.coulomb_seconds),
                ("exact exchange", timings.exchange_seconds),
                ("XC kernel", timings.xc_kernel_seconds),
                ("projection", timings.projection_seconds),
            ] {
                println!("    {label:<20} {value:>10.3} s");
            }
        }
        if let Some(phases) = behemoth::correlation::dft::response_kernel_profile() {
            println!("  XC kernel phases (worker-summed CPU seconds; batches = count):");
            for (label, value) in phases {
                println!("    {label:<20} {value:>12.3}");
            }
        }
    }
    println!("  Response time: {seconds:.6} s");
    println!("  Spectrum written to {path}");
    Ok(())
}
