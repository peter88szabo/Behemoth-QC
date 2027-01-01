//! EOM-CCSD input and execution share one frozen partition, spin sector and
//! target root across single points, geometry trials and frequency jobs.
//! The RHF reference is closed shell. Triplet selects a *response*
//! sector and never changes the reference multiplicity.
use super::{
    energy_ledger, optimization::AoEvaluator, Cli, MethodChoice, SpinPol, TwoElectronChoice,
};
use crate::advanced::{
    ab_initio_dipole_moment, auxiliary_basis_for, print_atomic_gradient, print_dipole_moment,
    print_encoded_auxiliary_basis, restricted_hartree_fock, rhf_options_from_cli,
    run_numerical_hessian_and_frequencies, run_reference_population_and_localization,
    HARTREE_TO_EV,
};
use anyhow::{bail, ensure, Context, Result};
use behemoth::correlation::{
    eom_ccsd::{
        closed_shell_eom_ccsd, closed_shell_eom_ccsd_gradient, EomAlgorithm, EomGradient,
        EomOptions, EomResult, EomSpin,
    },
    frozen_core::FrozenCorePolicy,
};
use behemoth::hamiltonian::{
    hartree_fock::{RhfOptions, RhfResult},
    tddft::root_following::{RootFollowing, SharedRootFollowing},
};
use behemoth::molecule::Molecule;
use behemoth::reference::OrbitalReferenceAdapter;

/// Parsed @eom block. A missing root is different from an explicit
/// ground-state selection when the user has asked for a spectrum.
#[derive(Clone, Debug)]
pub(crate) struct Settings {
    pub(super) frozen_core: FrozenCorePolicy,
    pub(super) auxiliary_basis: Option<String>,
    pub(super) roots: Option<usize>,
    pub(super) root: Option<usize>,
    pub(super) spin: Option<EomSpin>,
    options: EomOptions,
    follow: SharedRootFollowing,
    used: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            frozen_core: FrozenCorePolicy::default(),
            auxiliary_basis: None,
            roots: None,
            root: None,
            spin: None,
            options: EomOptions::default(),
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
        match flag {
            "--eom-aux" => self.auxiliary_basis = Some(raw.to_string()),
            "--eom-frozen-core" => self.frozen_core = FrozenCorePolicy::parse(raw)?,
            "--eom-root" => self.root = Some(count()?),
            "--eom-roots" => self.roots = Some(count()?),
            "--eom-algorithm" => {
                self.options.algorithm = match raw.to_ascii_lowercase().as_str() {
                    "auto" => EomAlgorithm::Auto,
                    "compact" => EomAlgorithm::Compact,
                    "legacy" => EomAlgorithm::Legacy,
                    _ => bail!("EOM-CCSD algorithm must be auto, compact or legacy"),
                }
            }
            "--eom-spin" => {
                self.spin = Some(match raw.to_ascii_lowercase().as_str() {
                    "singlet" | "s" => EomSpin::Singlet,
                    "triplet" | "t" => EomSpin::Triplet,
                    _ => bail!("EOM-CCSD spin must be singlet or triplet"),
                })
            }
            "--eom-tolerance" => self.options.tolerance = tolerance()?,
            "--eom-max-iterations" => {
                self.options.max_iterations = count()?;
                ensure!(self.options.max_iterations > 0, "{flag} must be positive");
            }
            _ => bail!("unknown EOM-CCSD setting {flag}"),
        }
        Ok(())
    }

    /// Thermochemistry counts spin components of the target level.
    /// Spectra with root zero still describe the reference multiplicity.
    pub(crate) fn surface_multiplicity(&self, reference: usize) -> usize {
        if self.root.unwrap_or(0) > 0 && self.spin == Some(EomSpin::Triplet) {
            3
        } else {
            reference
        }
    }
    /// A single point defaults to a one-root spectrum. A derivative needs
    /// an explicit state to prevent accidental ground-state optimization.
    fn count(&self) -> usize {
        self.roots.unwrap_or_else(|| self.root.unwrap_or(1))
    }
}

/// Reject inconsistent surfaces before SCF. In particular a request
/// for several roots and a derivative must name which energy to use.
pub(crate) fn validate(cli: &Cli) -> Result<()> {
    let c = &cli.eom;
    if !matches!(
        cli.method,
        MethodChoice::EomCcsd | MethodChoice::RiEomCcsd | MethodChoice::EomCcsdStar
    ) {
        ensure!(
            !c.used,
            "@eom requires HF EOM-CCSD, HF RI-EOM-CCSD or HF EOM-CCSD*"
        );
        return Ok(());
    }
    ensure!(
        !cli.solvation.enabled && !cli.emission && !cli.opt_meci,
        "EOM-CCSD does not support continuum solvation, emission or a conical intersection search"
    );
    ensure!(
        cli.multiplicity == 1
            && cli.spin == SpinPol::Rhf
            && cli.two_electron == TwoElectronChoice::Exact,
        "EOM-CCSD requires conventional RHF with multi = 1. \
         Select an excited triplet with spin = triplet in @eom"
    );
    let star = cli.method == MethodChoice::EomCcsdStar;
    let ri = cli.method == MethodChoice::RiEomCcsd;
    ensure!(
        ri || c.auxiliary_basis.is_none(),
        "a correlation fitting basis requires RI-EOM-CCSD"
    );
    ensure!(
        !ri || c.options.algorithm != EomAlgorithm::Legacy,
        "RI-EOM-CCSD requires algorithm = auto or compact"
    );
    ensure!(
        !(star && c.options.algorithm == EomAlgorithm::Compact),
        "EOM-CCSD* requires the legacy intermediates. Use algorithm = auto or legacy"
    );
    ensure!(
        !star || (c.count() > 0 && c.root != Some(0)),
        "EOM-CCSD* corrects excited states. \
         Use CCSD or EOM-CCSD with root = 0 for a ground-state calculation"
    );
    ensure!(
        c.root.unwrap_or(0) <= c.count(),
        "EOM-CCSD root cannot exceed the number of roots"
    );
    ensure!(
        c.spin.is_none() || c.count() > 0,
        "EOM-CCSD spin selects an excitation sector. Specify roots or a positive root in @eom"
    );
    let derivative = cli.needs_analytic_gradient() || cli.scan || cli.hessian || cli.freq;
    ensure!(
        c.count() == 0 || c.root.is_some() || !derivative,
        "select a derivative surface in @eom with root = 1 for the first excited state \
         or root = 0 for the ground state"
    );
    ensure!(
        !cli.natural_orbitals,
        "EOM-CCSD natural orbital output is unavailable"
    );
    ensure!(
        !cli.exact_response.enabled
            && !cli.gw.any_requested()
            && !cli.casscf.enabled
            && !cli.casci
            && !cli.apsg
            && !cli.rpa
            && !cli.tda
            && !cli.stda
            && !cli.stddft,
        "EOM-CCSD is a separate correlation and excitation method. Specify its spectrum in @eom"
    );
    Ok(())
}

/// Resolve the reference, correlation model and geometry-independent inputs
/// once. The RHF occupation fixes the active partition at each geometry.
struct Surface {
    name: &'static str,
    hf: RhfOptions,
    core: FrozenCorePolicy,
    opt: EomOptions,
}
impl Surface {
    /// Decode the method and root choices once for the full energy surface.
    fn new(cli: &Cli) -> Result<Self> {
        validate(cli)?;
        let c = &cli.eom;
        let mut hf = rhf_options_from_cli(cli);
        let ri = cli.method == MethodChoice::RiEomCcsd;
        if ri && hf.use_integral_direct_fock {
            hf.retain_ao_eri_tensor = false;
        }
        let star = cli.method == MethodChoice::EomCcsdStar;
        let mut opt = c.options.clone();
        opt.roots = c.count();
        opt.spin = c.spin.unwrap_or(EomSpin::Singlet);
        opt.state = c.root.and_then(|i| i.checked_sub(1));
        if opt.state.is_some() {
            opt.root_following = Some(c.follow.clone());
        }
        opt.max_memory_mb = hf.max_memory_mb;
        opt.verbosity = cli.verbosity as usize;
        opt.perturbative_triples = star;
        if ri {
            // File input has already resolved per-atom overrides. CLI runs
            // without --eom-aux use the matching orbital-family RIFIT set.
            opt.auxiliary_basis = Some(match c.auxiliary_basis.as_deref() {
                Some(name) if !name.eq_ignore_ascii_case("auto") => name.to_owned(),
                _ => auxiliary_basis_for(
                    cli.basis
                        .as_deref()
                        .context("RI-EOM-CCSD requires an orbital basis")?,
                )
                .context("RI-EOM-CCSD needs a correlation basis. Supply auxbasis or --eom-aux")?,
            });
        }
        Ok(Self {
            name: if ri {
                "RI-EOM-CCSD"
            } else if star {
                "EOM-CCSD*"
            } else {
                "EOM-CCSD"
            },
            hf,
            core: c.frozen_core,
            opt,
        })
    }
    /// Freeze the same number of spatial orbitals in the ground, excited,
    /// adjoint and nuclear derivative equations.
    fn reference(&self, m: &mut Molecule) -> Result<(RhfResult, EomOptions)> {
        let r = restricted_hartree_fock(m, &self.hf)?;
        ensure!(r.converged, "the EOM-CCSD reference did not converge");
        let mut opt = self.opt.clone();
        opt.frozen_occupied_orbitals = self.core.frozen_occupied(m, r.occupied_orbitals)?;
        Ok((r, opt))
    }
    /// Analytical gradient of the total energy on a trial geometry.
    fn displaced(&self, m: &mut Molecule) -> Result<EomGradient> {
        let (r, opt) = self.reference(m)?;
        closed_shell_eom_ccsd_gradient(m, &r, &self.hf, &opt)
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

/// EOM-CCSD* reports its triples-corrected excitation relative to CCSD.
/// Use that same root and gap at both ends of a relaxation.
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
                transition: g
                    .energy
                    .state
                    .map(|i| (i, g.energy.roots[i].excitation_energy)),
            })
        }),
    ))
}

/// Keep the spectrum in parent root order. Mark the current target after
/// overlap matching so that the surface is visible at a root crossing.
fn summary(name: &str, opt: &EomOptions, e: &EomResult) {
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
                "singles_weight": root.singles_weight,
                "triples_correction_hartree": root.triples_correction,
                "residual_hartree": root.residual_norm,
            })
        }).collect();
        out.insert("excitations".into(), serde_json::Value::Array(states));
    });
    let algorithm = if opt.use_compact() {
        "compact"
    } else {
        "legacy"
    };
    println!("  {name} in-memory algorithm {algorithm}");
    if let Some(rank) = e.fitting_rank {
        println!("  {name} correlation metric rank {rank}");
    }
    println!(
        "  {name} occupied orbitals, frozen {} active {} virtual {}",
        opt.frozen_occupied_orbitals, e.active_occupied, e.virtual_orbitals
    );

    println!(
        "  {name} amplitude iterations {} residual {:.3e} Eh",
        e.iterations, e.amplitude_residual
    );
    println!(
        "  RHF reference energy       {:>20.12} Hartree",
        e.reference_energy
    );
    println!(
        "  CCSD correlation energy  {:>20.12} Hartree",
        e.correlation_energy
    );
    println!(
        "  CCSD ground-state energy {:>20.12} Hartree",
        e.ground_state_energy
    );
    if !e.roots.is_empty() {
        println!(
            "  {name} {:?} excitations ({} iterations)",
            opt.spin, e.response_iterations
        );
        println!(
            "  Root   Excitation (Eh)     Excitation (eV)     Total energy (Eh)   Residual (Eh)   % singles"
        );
        for (i, root) in e.roots.iter().enumerate() {
            let w = root.excitation_energy;
            let mark = if e.state == Some(i) { " *" } else { "" };
            println!(
                "  {:4}   {:15.10}    {:16.8}   {:19.12}   {:12.3e}   {:8.3}{mark}",
                i + 1,
                w,
                w * HARTREE_TO_EV,
                e.ground_state_energy + w,
                root.residual_norm,
                100. * root.singles_weight
            );
        }
        if opt.perturbative_triples {
            println!("  Root   Parent EOM-CCSD (Eh)    Triples shift (Eh)   [relative to CCSD]");
            for (i, root) in e.roots.iter().enumerate() {
                println!(
                    "  {:4}      {:16.10}      {:+16.10}",
                    i + 1,
                    root.ccsd_excitation_energy,
                    root.triples_correction.unwrap()
                );
            }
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

/// Anchor the selected state at the undisturbed geometry. For Hessian
/// and frequency jobs, follow the same state on both sides of each
/// central displacement and differentiate its analytical gradient.
pub(crate) fn run(mol: &mut Molecule, cli: &Cli) -> Result<()> {
    let mut surface = Surface::new(cli)?;
    let (hf, opt) = surface.reference(mol)?;
    let name = surface.name;
    if let Some(aux) = opt.auxiliary_basis.as_ref() {
        print_encoded_auxiliary_basis(&format!("{name} correlation auxiliary basis"), aux, mol);
    }

    let hessian = cli.hessian || cli.freq;
    if hessian {
        println!("  {name} Hessian from central finite differences of analytical gradients.");
        if cli.freq {
            println!("  IR intensities from finite differences of relaxed {name} dipoles.");
        }
    }
    let g = if cli.gradient {
        Some(closed_shell_eom_ccsd_gradient(mol, &hf, &surface.hf, &opt)?)
    } else {
        None
    };
    let response = g.as_ref();
    let single;
    let energy = match response {
        Some(g) => &g.energy,
        None => {
            single = closed_shell_eom_ccsd(mol, &hf, &surface.hf, &opt)?;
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
