//! CC2 and ADC(2) input and execution share one frozen partition, spin sector and
//! target root across single points, geometry trials and frequency jobs.
//! The RHF reference is closed shell. Triplet selects a *response*
//! sector and never changes the reference multiplicity.
use super::{
    energy_ledger, optimization::AoEvaluator, Cli, MethodChoice, SpinPol, TwoElectronChoice,
};
use crate::advanced::{
    ab_initio_dipole_moment, auxiliary_basis_for, print_atomic_gradient, print_dipole_moment,
    print_encoded_auxiliary_basis, report_vibrations, restricted_hartree_fock,
    rhf_options_from_cli, run_numerical_hessian_and_frequencies,
    run_reference_population_and_localization, use_analytical_hf_hessian, HARTREE_TO_EV,
};
use anyhow::{bail, ensure, Context, Result};
use behemoth::correlation::{
    adc2::{
        closed_shell_adc2, closed_shell_adc2_gradient, closed_shell_adc2_hessian, Adc2Options,
        Adc2Scaling,
    },
    cc2::{
        closed_shell_cc2, closed_shell_cc2_gradient, closed_shell_cc2_hessian, Cc2Gradient,
        Cc2Hessian, Cc2Options, Cc2Result, Cc2Spin,
    },
    frozen_core::FrozenCorePolicy,
};
use behemoth::hamiltonian::{
    hartree_fock::{RhfOptions, RhfResult},
    tddft::root_following::{RootFollowing, SharedRootFollowing},
};
use behemoth::molecule::Molecule;
use behemoth::reference::OrbitalReferenceAdapter;

/// Parsed @cc2 or @adc2 block. A missing root is different from an explicit
/// ground-state selection when the user has asked for a spectrum.
#[derive(Clone, Debug)]
pub(crate) struct Settings {
    pub(super) frozen_core: FrozenCorePolicy,
    pub(super) roots: Option<usize>,
    pub(super) root: Option<usize>,
    pub(super) spin: Option<Cc2Spin>,
    pub(super) auxiliary_basis: Option<String>,
    options: Cc2Options,
    follow: SharedRootFollowing,
    used: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            frozen_core: FrozenCorePolicy::default(),
            roots: None,
            root: None,
            spin: None,
            auxiliary_basis: None,
            options: Cc2Options::default(),
            follow: RootFollowing::shared(),
            used: false,
        }
    }
}
impl Settings {
    /// Shared file/command-line conversion. Root 0 is the ground state, root
    /// 1 the lowest state in the chosen spin channel. Never round counts.
    pub(super) fn set(&mut self, flag: &str, raw: &str) -> Result<()> {
        let count = || {
            raw.parse::<usize>()
                .with_context(|| format!("{flag} requires a nonnegative integer"))
        };
        let tolerance = || -> Result<f64> {
            let v = raw.parse::<f64>()?;
            ensure!(
                v.is_finite() && v > 0. && v < 1.,
                "{flag} must be finite and between zero and one"
            );
            Ok(v)
        };
        self.used = true;
        let key = flag
            .strip_prefix("--cc2-")
            .or_else(|| flag.strip_prefix("--adc2-"))
            .with_context(|| format!("unknown response setting {flag}"))?;
        match key {
            "frozen-core" => self.frozen_core = FrozenCorePolicy::parse(raw)?,
            "aux" => self.auxiliary_basis = Some(raw.to_string()),
            "root" => self.root = Some(count()?),
            "roots" => self.roots = Some(count()?),
            "spin" => {
                self.spin = Some(match raw.to_ascii_lowercase().as_str() {
                    "singlet" | "s" => Cc2Spin::Singlet,
                    "triplet" | "t" => Cc2Spin::Triplet,
                    _ => bail!("{flag} must be singlet or triplet"),
                })
            }
            "tolerance" => self.options.tolerance = tolerance()?,
            "pole-tolerance" => self.options.pole_tolerance = tolerance()?,
            "max-iterations" => {
                self.options.max_iterations = count()?;
                ensure!(self.options.max_iterations > 0, "{flag} must be positive");
            }
            _ => bail!("unknown response setting {flag}"),
        }
        Ok(())
    }
    /// Thermochemistry counts spin components of the target level.
    /// Spectra with root zero still describe the reference multiplicity.
    pub(crate) fn surface_multiplicity(&self, reference: usize) -> usize {
        if self.root.unwrap_or(0) > 0 && self.spin == Some(Cc2Spin::Triplet) {
            3
        } else {
            reference
        }
    }
    /// A lone root setting also specifies the minimum number of roots.
    fn count(&self) -> usize {
        self.roots.unwrap_or_else(|| self.root.unwrap_or(0))
    }
}

/// Reject ambiguous derivatives and mismatched method blocks before
/// the first SCF call. A triplet is a response of closed-shell RHF.
pub(crate) fn validate(cli: &Cli) -> Result<()> {
    let adc = matches!(cli.method, MethodChoice::Adc2 { .. });
    let cc = matches!(cli.method, MethodChoice::Cc2 | MethodChoice::RiCc2);
    ensure!(
        !cli.cc2.used || cc,
        "@cc2 requires method = HF CC2 or HF RI-CC2"
    );
    ensure!(
        !cli.adc2.used || adc,
        "@adc2 requires method = HF ADC(2) or an RI, SCS or SOS variant"
    );
    if !adc && !cc {
        return Ok(());
    }
    let (c, name, block) = if adc {
        (&cli.adc2, "ADC(2)", "@adc2")
    } else {
        (&cli.cc2, "CC2", "@cc2")
    };
    ensure!(
        !cli.solvation.enabled && !cli.emission && !cli.opt_meci,
        "{name} does not support continuum solvation, emission or a conical intersection search"
    );
    ensure!(cli.multiplicity==1 && cli.spin==SpinPol::Rhf && cli.two_electron==TwoElectronChoice::Exact,
    "{name} requires a conventional RHF reference with multi = 1. Select an excited triplet with spin = triplet in {block}");
    ensure!(
        c.auxiliary_basis.is_none()
            || matches!(
                cli.method,
                MethodChoice::RiCc2 | MethodChoice::Adc2 { ri: true, .. }
            ),
        "a {name} auxiliary basis requires an RI method"
    );
    ensure!(
        c.root.unwrap_or(0) <= c.count(),
        "{name} root cannot exceed the number of roots"
    );
    ensure!(
        c.spin.is_none() || c.count() > 0,
        "{name} spin selects an excitation sector. Specify roots or a positive root in {block}"
    );
    ensure!(c.count()==0 || c.root.is_some() || !(cli.needs_analytic_gradient()||cli.scan||cli.hessian||cli.freq),
    "select a derivative surface in {block} with root = 1 for the first excited state or root = 0 for the ground state");
    ensure!(
        !cli.natural_orbitals,
        "{name} natural orbital output is unavailable"
    );
    ensure!(
        !cli.exact_response.enabled
            && !cli.gw.any_requested()

            && !cli.casscf.enabled
            && !cli.casci
            && !cli.stda
            && !cli.stddft,
        "{name} is a separate correlation and excitation method. Specify its spectrum in {block}"
    );
    Ok(())
}

/// Resolve the reference, correlation fit and geometry-independent inputs
/// once. The RHF occupation fixes the active partition at each geometry.
struct Surface {
    name: &'static str,
    hf: RhfOptions,
    core: FrozenCorePolicy,
    opt: Cc2Options,
    /// None selects CC2. ADC scaling and the fit remain fixed through geometry trials.
    adc: Option<Adc2Scaling>,
}
impl Surface {
    /// Decode method and fit choices once for the full energy surface.
    fn new(cli: &Cli) -> Result<Self> {
        validate(cli)?;
        let (c, adc, ri, name) = match cli.method {
            MethodChoice::Adc2 { scaling, ri } => (&cli.adc2, Some(scaling), ri, scaling.name(ri)),
            MethodChoice::Cc2 => (&cli.cc2, None, false, "CC2"),
            MethodChoice::RiCc2 => (&cli.cc2, None, true, "RI-CC2"),
            _ => bail!("expected a CC2 or ADC(2) request"),
        };
        let hf = rhf_options_from_cli(cli);
        let mut opt = c.options.clone();
        opt.roots = c.count();
        opt.spin = c.spin.unwrap_or(Cc2Spin::Singlet);
        opt.state = c.root.and_then(|i| i.checked_sub(1));
        if opt.state.is_some() {
            opt.root_following = Some(c.follow.clone());
        }
        opt.max_memory_mb = hf.max_memory_mb;
        opt.verbosity = cli.verbosity as usize;
        opt.auxiliary_basis = if ri {
            Some(match c.auxiliary_basis.as_deref() {
                Some(aux) if !aux.eq_ignore_ascii_case("auto") => aux.to_owned(),
                _ => auxiliary_basis_for(
                    cli.basis
                        .as_deref()
                        .with_context(|| format!("{name} needs an orbital basis"))?,
                )?,
            })
        } else {
            None
        };
        Ok(Self {
            name,
            adc,
            hf,
            core: c.frozen_core,
            opt,
        })
    }
    /// Freeze the same number of spatial orbitals in the ground, excited,
    /// adjoint and nuclear derivative equations.
    fn reference(&self, m: &mut Molecule) -> Result<(RhfResult, Cc2Options)> {
        let r = restricted_hartree_fock(m, &self.hf)?;
        ensure!(r.converged, "the {} reference did not converge", self.name);
        let mut opt = self.opt.clone();
        opt.frozen_occupied_orbitals = self.core.frozen_occupied(m, r.occupied_orbitals)?;
        Ok((r, opt))
    }
    /// Analytical gradient of the total energy on a trial geometry.
    fn displaced(&self, m: &mut Molecule) -> Result<Cc2Gradient> {
        let (r, opt) = self.reference(m)?;
        self.gradient(m, &r, &opt)
    }

    /// The same options (including the shared root anchor) are used
    /// on the central geometry and for every requested derivative.
    fn adc_options(&self, opt: &Cc2Options) -> Option<Adc2Options> {
        self.adc.map(|scaling| Adc2Options {
            scaling,
            response: opt.clone(),
        })
    }

    /// Compute the spectrum, ground energy and selected total in hartree.
    fn energy(&self, m: &Molecule, hf: &RhfResult, opt: &Cc2Options) -> Result<Cc2Result> {
        if let Some(adc) = self.adc_options(opt) {
            closed_shell_adc2(m, hf, &self.hf, &adc)
        } else {
            closed_shell_cc2(m, hf, &self.hf, opt)
        }
    }

    /// Analytical gradient of the chosen state in Eh/bohr, including
    /// orbital response and the motion of the frozen core.
    fn gradient(&self, m: &mut Molecule, hf: &RhfResult, opt: &Cc2Options) -> Result<Cc2Gradient> {
        if let Some(adc) = self.adc_options(opt) {
            closed_shell_adc2_gradient(m, hf, &self.hf, &adc)
        } else {
            closed_shell_cc2_gradient(m, hf, &self.hf, opt)
        }
    }

    /// Hessian in Eh/bohr^2 and mixed nuclear/field derivatives of
    /// the identical surface, with one reference solve per geometry.
    fn hessian(&self, m: &mut Molecule, hf: &RhfResult, opt: &Cc2Options) -> Result<Cc2Hessian> {
        if let Some(adc) = self.adc_options(opt) {
            closed_shell_adc2_hessian(m, hf, &self.hf, &adc)
        } else {
            closed_shell_cc2_hessian(m, hf, &self.hf, opt)
        }
    }
    /// Quiet trial geometries preserve the method and root tracker.
    fn quiet(&mut self) {
        self.hf.verbosity = 0;
        self.opt.verbosity = 0;
    }
}

/// Geometry tools must return the same total energy and selected-state
/// analytical gradient as a single point. The anchor survives all calls.
pub(crate) fn evaluator(cli: &Cli) -> Result<(String, AoEvaluator)> {
    Ok(super::optimization::geometry_only(state_evaluator(cli)?))
}

/// Keep the neutral gap relative to the same CC2 or ADC ground surface
/// used in the total derivative. The matched index can change on relaxation.
pub(super) fn state_evaluator(cli: &Cli) -> Result<(String, super::optimization::StateEvaluator)> {
    let mut surface = Surface::new(cli)?;
    if let Some(i) = surface.opt.state {
        println!(
            "  {} following {:?} root {} using initial right singles overlaps ({} roots)",
            surface.name,
            surface.opt.spin,
            i + 1,
            surface.opt.roots
        );
    }
    surface.quiet();
    let label = surface.name.to_owned();
    Ok((
        label,
        Box::new(move |m| {
            let g = surface.displaced(m)?;
            Ok(super::optimization::StatePoint {
                energy: g.energy.total_energy,
                gradient: g.gradient,
                transition: g.energy.state.map(|i| (i, g.energy.roots[i].excitation_energy)),
            })
        }),
    ))
}

/// Keep the spectrum in energy order. Mark the current target after
/// overlap matching so that the surface is visible at a root crossing.
fn summary(name: &str, opt: &Cc2Options, e: &Cc2Result) {
    crate::advanced::records::collect(|out| {
        out.insert("energy_hartree".into(), serde_json::json!(e.total_energy));
        out.insert("ground_energy_hartree".into(), serde_json::json!(e.ground_state_energy));
        out.insert("target_root".into(), serde_json::json!(e.state.map(|i| i + 1)));
        out.insert("spectrum_method".into(), serde_json::json!(name));
        let states = e.roots.iter().enumerate().map(|(i, root)| {
            serde_json::json!({
                "root": i + 1, "spin": format!("{:?}", opt.spin),
                "energy_hartree": root.excitation_energy,
                "energy_ev": root.excitation_energy * HARTREE_TO_EV,
                "residual_hartree": root.residual_norm,
            })
        }).collect();
        out.insert("excitations".into(), serde_json::Value::Array(states));
    });
    println!(
        "  {name} occupied orbitals, frozen {} active {} virtual {}",
        opt.frozen_occupied_orbitals, e.active_occupied, e.virtual_orbitals
    );
    if let Some(rank) = e.fitting_rank {
        println!("  {name} correlation fitting rank {rank}");
    }
    if e.iterations > 0 {
        println!(
            "  {name} amplitude iterations {} residual {:.3e} Eh",
            e.iterations, e.amplitude_residual
        );
    }
    println!(
        "  RHF reference energy       {:>20.12} Hartree",
        e.reference_energy
    );
    println!(
        "  {name} correlation energy  {:>20.12} Hartree",
        e.correlation_energy
    );
    println!(
        "  {name} ground-state energy {:>20.12} Hartree",
        e.ground_state_energy
    );
    if !e.roots.is_empty() {
        println!(
            "  {name} {:?} excitations ({} iterations)",
            opt.spin, e.response_iterations
        );
        println!(
            "  Root   Excitation (Eh)     Excitation (eV)     Total energy (Eh)   Residual (Eh)"
        );
        for (i, root) in e.roots.iter().enumerate() {
            let w = root.excitation_energy;
            let mark = if e.state == Some(i) { " *" } else { "" };
            println!(
                "  {:4}   {:15.10}    {:16.8}   {:19.12}   {:12.3e}{mark}",
                i + 1,
                w,
                w * HARTREE_TO_EV,
                e.ground_state_energy + w,
                root.residual_norm
            );
        }
        if let Some(i) = e.state {
            println!(
                "  {name} selected {:?} root {} (initial root {})",
                opt.spin,
                i + 1,
                opt.state.unwrap() + 1
            );
        } else {
            println!("  {name} selected ground state");
        }
    }
    println!("  {name} total energy {:>20.12} Hartree", e.total_energy);
}

/// Run RHF and the requested second-order calculation once. A Hessian contains
/// the selected total energy, relaxed gradient and field derivatives.
/// NumFreq and NumHessian displace the very same analytic surface.
pub(crate) fn run(mol: &mut Molecule, cli: &Cli) -> Result<()> {
    let mut surface = Surface::new(cli)?;
    let (hf, opt) = surface.reference(mol)?;
    let name = surface.name;
    if let Some(aux) = opt.auxiliary_basis.as_ref() {
        print_encoded_auxiliary_basis(&format!("{name} correlation auxiliary basis"), aux, mol);
    }
    if let Some(scaling) = surface.adc {
        let (ss, os) = scaling.coefficients();
        println!("  {name} MP2 ground state and Hermitian neutral response, same-spin {ss:.8} opposite-spin {os:.8}");
    }
    let hessian = cli.hessian || cli.freq;
    let h = if hessian && use_analytical_hf_hessian(mol, cli, &surface.hf) {
        Some(surface.hessian(mol, &hf, &opt)?)
    } else {
        None
    };
    let g = if cli.gradient && h.is_none() {
        Some(surface.gradient(mol, &hf, &opt)?)
    } else {
        None
    };
    let response = h.as_ref().map(|h| &h.gradient).or(g.as_ref());
    let single;
    let energy = match response {
        Some(g) => &g.energy,
        None => {
            single = surface.energy(mol, &hf, &opt)?;
            &single
        }
    };
    summary(name, &opt, energy);
    let total = energy.total_energy;
    energy_ledger::record("RHF", hf.total_energy);
    energy_ledger::record(name, total);
    if let Some(g) = response {
        println!(
            "  {name} adjoint residual {:.3e}    orbital Z residual {:.3e}",
            g.adjoint_residual, g.z_residual
        );
        if cli.gradient {
            print_atomic_gradient(&format!("Analytical {name} nuclear gradient"), &g.gradient);
        }
        println!("  Relaxed {name} density of the selected state");
        let p = &g.relaxed_density * 0.5;
        print_dipole_moment(mol, surface.hf.basis_representation, &p, &p)?;
    }
    if cli.population || cli.localize.is_some() || cli.wf2molden {
        println!("  Orbital analysis uses the RHF reference");
        let reference = hf.to_orbital_reference(mol)?;
        run_reference_population_and_localization(mol, cli, &reference)?;
    }
    if let Some(h) = h {
        println!("Analytical {name} Hessian (orbital and amplitude response)");
        println!(
            "  CPHF residual {:.3e}    tangent residual {:.3e}",
            h.cphf_residual, h.tangent_residual
        );
        println!(
            "  Translation residual {:.3e} Eh/bohr^2",
            h.translation_residual
        );
        if cli.freq {
            println!(
                "  IR intensities from analytical dipole derivatives (relaxed {name} density)"
            );
        }
        return report_vibrations(
            mol,
            cli,
            total,
            &h.hessian,
            None,
            Some(&h.dipole_derivatives),
        );
    }
    if hessian {
        surface.quiet();
        run_numerical_hessian_and_frequencies(
            mol,
            cli,
            total,
            |m| Ok(surface.displaced(&mut m.clone())?.gradient),
            |m| {
                let mut m = m.clone();
                let p = surface.displaced(&mut m)?.relaxed_density * 0.5;
                Ok(
                    ab_initio_dipole_moment(&mut m, surface.hf.basis_representation, &p, &p)?
                        .mu_total,
                )
            },
        )?;
    }
    Ok(())
}
