//! GW, BSE and dRPA energy surfaces for geometry jobs.
//!
//! `todo = gradient`, `opt`, `scan` and `md` on a `method = HF G0W0` (or
//! `RKS <functional> G0W0`, `... BSE`, `... evGW`, `... dRPA`) input follow
//! one of these analytic surfaces:
//!
//! * GW, `gw_state = cation`: `E_{N-1} = E_ground - E_QP(gw_orbital)`, HOMO
//!   by default;
//! * GW, `gw_state = anion`: `E_{N+1} = E_ground + E_QP(gw_orbital)`, LUMO by
//!   default;
//! * BSE: `E_ground + Omega(bse_root)`, followed by transition-density overlap
//!   unless `bse_follow = off`;
//! * dRPA: `E_EXX + E_c^dRPA` (plasmon formula) on the reference orbitals.
//!
//! Every quasiparticle surface uses the SRG-regularised self-energy (Marie and
//! Loos) unless `gw_regularization = none`, and the job says so in its
//! output: an unregularised Newton root jumps branch when a self-energy pole
//! crosses it, which makes the surface discontinuous.
//!
//! BSE and evGW use every quasiparticle energy of the window. SRG does not
//! make the roots of high virtuals unique (they sit among strong poles), so
//! these jobs solve the quasiparticle equation only for orbitals within
//! `gw_qp_window` eV (default 10) of the gap and, walking outwards from the
//! HOMO and LUMO, with a G0W0 spectral weight `Z >= gw_qp_min_weight`
//! (default 0.5), fixed by count at the first geometry; every other orbital
//! takes the HOMO (occupied) or LUMO (virtual) correction
//! (`gw_qp_window = all` solves every orbital).
//!
//! `E_ground` is the SCF energy (`gw_ground = scf`, the default) or
//! `E_EXX + E_c^dRPA` (`gw_ground = rpa`). The charge and multiplicity of the
//! input are those of the closed-shell N-electron reference.
//!
//! The GW/BSE correlation part uses exact, density-fitted (`gw_integrals =
//! fitted`) or pivoted-Cholesky (`gw_integrals = cholesky`) integrals, or the
//! contour-deformation self-energy (`gw_self_energy = contour`, fitted). The
//! reference SCF must keep exact four-centre integrals.

pub(crate) mod crossing;

use anyhow::{anyhow, bail, ensure, Result};

use behemoth::correlation::bse::BseSpin;
use behemoth::correlation::dft::RksResult;
use behemoth::correlation::gw::{
    closed_shell_bse_gradient, closed_shell_evgw_gradient, closed_shell_g0w0,
    closed_shell_g0w0_fitted, closed_shell_kohn_sham_g0w0, closed_shell_kohn_sham_g0w0_fitted, closed_shell_g0w0_contour_gradient,
    closed_shell_g0w0_gradient, closed_shell_rpa_gradient, kohn_sham_windows_for, windows_for,
    BseRootFollower, BseStateSelection, GwGradientOptions, GwIntegralSource, GwOptions,
    QuasiparticleWindow, ResponseKernel, SelfEnergyRegularisation,
};
use behemoth::hamiltonian::hartree_fock::{
    restricted_hartree_fock, restricted_hartree_fock_gradient, RhfBasisRepresentation, RhfResult,
};
use behemoth::integrals::cholesky_eri::full_pivoted::cholesky_from_packed;
use behemoth::integrals::cholesky_eri::CholeskyFactors;
use behemoth::integrals::ri_jk::InCoreRiJk;
use behemoth::molecule::Molecule;

use super::gw::{GwChargedState, GwCli, GwGroundState, GwRegularizationChoice, OrbitalSelector};
use super::optimization::AoEvaluator;
use super::{Cli, MethodChoice};
use crate::advanced::rhf_options_from_cli;

#[cfg(test)]
#[path = "gw_surface_tests.rs"]
mod surface_tests;

/// Quasiparticle-equation residual (hartree) for geometry jobs.
const GRADIENT_QUASIPARTICLE_TOLERANCE: f64 = 1.0e-10;

/// What a geometry job on a GW-family input differentiates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Surface {
    ChargedState,
    Excited(BseSpin),
    Rpa,
}

/// Which integrals the correlation part uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IntegralChoice {
    Exact,
    Fitted,
    Cholesky,
    Contour,
}

/// Only methods with an implemented energy/gradient surface participate.
/// Validation rejects ambiguous combinations before dispatch. Settings for
/// tables, cutoffs and quadrature never enter this decision.
pub(crate) fn requested(cli: &Cli) -> bool {
    cli.gw.enabled || cli.gw.direct_rpa.is_some()
}

/// Require one supported electronic target whenever a geometry derivative
/// is needed. A single point may print several spectra and energies. A force
/// must belong to one choice of electron number and excited-state root.
/// GW followed by BSE is one neutral excitation. A simultaneous explicit
/// dRPA request would be a second surface. The `ground = rpa` option remains
/// available to choose the reference energy within a GW or BSE surface.
pub(crate) fn validate_surface(cli: &Cli) -> Result<()> {
    let gw = &cli.gw;
    if !gw.any_requested() {
        return Ok(());
    }
    ensure!(
        !gw.galmig && !gw.rpa_spectrum && !gw.ring_series
            && gw.rpa_energy_kernel != ResponseKernel::Exchange,
        "GalMig, phRPAx, RPA spectra and ring-series calculations support single points only. \
         Run them separately at a fixed geometry."
    );
    ensure!(
        !(cli.exact_response.enabled || cli.emission || cli.opt_meci),
        "Choose one electronic surface for geometry derivatives. TDDFT and GW, BSE or dRPA \
         cannot drive the same geometry job."
    );
    ensure!(
        !(gw.enabled && gw.direct_rpa.is_some()),
        "Choose one electronic surface for geometry derivatives. To use a dRPA ground energy \
         for GW or BSE, set `ground = rpa` in @gw and remove the separate dRPA method."
    );
    ensure!(gw.bse || !(cli.hessian || cli.freq), "GW and dRPA support gradients and geometry optimization");
    ensure!(!gw.qsgw, "qsGW has no analytic gradient. Use G0W0, evGW or evGW0.");
    Ok(())
}

/// Everything one evaluation needs, frozen at construction.
#[derive(Clone)]
struct Settings {
    cli: Cli,
    kohn_sham: Option<KohnSham>,
    surface: Surface,
    integrals: IntegralChoice,
    gradient: GwGradientOptions,
    /// Pole-term regulariser of `Sig_c` for this job (SRG unless the input
    /// says otherwise; none for dRPA and contour deformation).
    regularisation: SelfEnergyRegularisation,
}

#[derive(Clone)]
#[cfg_attr(not(feature = "libxc"), allow(dead_code))]
struct KohnSham {
    options: behemoth::correlation::dft::RksOptions,
    specification: String,
}

/// One evaluated point of the surface, with its parts.
struct SurfacePoint {
    /// Tracked zero-based exciton index. Absent on the ground and charged surfaces.
    state: Option<usize>,
    ground_energy: f64,
    ground_label: &'static str,
    /// `-/+ E_QP`, `Omega` or `E_c^dRPA`.
    correlation_energy: f64,
    correlation_label: String,
    gradient: Vec<[f64; 3]>,
}

impl SurfacePoint {
    fn total(&self) -> f64 {
        self.ground_energy + self.correlation_energy
    }
}

fn settings(cli: &Cli) -> Result<Settings> {
    validate_surface(cli)?;
    ensure!(requested(cli), "A GW, BSE or dRPA geometry requires an explicit method");
    let gw = &cli.gw;
    let kohn_sham = match cli.method {
        MethodChoice::Hf => {
            ensure!(
                crate::advanced::requested_spin_pol(cli) == crate::advanced::HfSpinPol::Rhf,
                "GW/BSE/dRPA gradients need a closed-shell (RHF) reference"
            );
            None
        }
        MethodChoice::Rks => Some(kohn_sham_settings(cli)?),
        _ => bail!(
            "GW/BSE/dRPA gradients are implemented for closed-shell RHF and RKS (GGA or hybrid GGA) \
             references; `{}` is not one",
            cli.method.name()
        ),
    };
    ensure!(!(gw.bse && gw.bse_dynamical), "The BSE gradient requires the static kernel. Drop `bse_dynamical`");
    let surface = if gw.direct_rpa.is_some() {
        Surface::Rpa
    } else if gw.bse {
        let spin = match (gw.bse_singlet, gw.bse_triplet) {
            (true, false) => BseSpin::Singlet,
            (false, true) => BseSpin::Triplet,
            _ => bail!("a BSE geometry job follows one channel; set `bse_spin = singlet` or `triplet`"),
        };
        Surface::Excited(spin)
    } else {
        Surface::ChargedState
    };
    // The imaginary-frequency dRPA route has its own RI requirement.
    // Do not change the provider of an independent GW calculation.
    let fitted = if surface == Surface::Rpa {
        gw.rpa_energy_fitted()
    } else {
        gw.fitted
    };
    let integrals = match (gw.contour, gw.cholesky, fitted) {
        (true, true, _) => bail!("contour deformation is built on density fitting, not Cholesky vectors"),
        (true, false, _) => IntegralChoice::Contour,
        (false, true, true) => {
            bail!("`gw_integrals` is either fitted or cholesky; the input asks for both")
        }
        (false, true, false) => IntegralChoice::Cholesky,
        (false, false, true) => IntegralChoice::Fitted,
        (false, false, false) => IntegralChoice::Exact,
    };
    if integrals == IntegralChoice::Contour {
        ensure!(
            surface == Surface::ChargedState && !gw.evgw,
            "the contour-deformation gradient is for G0W0 quasiparticle energies; BSE, evGW and \
             dRPA gradients use the spectral formulation (`gw_self_energy = spectral`)"
        );
    }
    let mut gradient = GwGradientOptions::default();
    if let Some(memory) = cli.max_memory_mb {
        gradient.max_memory_mb = memory;
    }
    let regularisation = geometry_regularisation(gw, surface, integrals);
    let scissor_surface = surface != Surface::Rpa && (gw.bse || gw.evgw) && integrals != IntegralChoice::Contour;
    ensure!(gw.qp_counts.is_none() || scissor_surface,
        "explicit GW frontier counts require a BSE or evGW geometry derivative");
    if scissor_surface && gw.qp_window.is_none() && gw.qp_counts.is_none() {
        println!(
            "  WARNING: @gw qp_window = all: every quasiparticle equation is solved. High virtuals \
             can change root between geometries even with the SRG self-energy, which makes the \
             surface jump; the default 10 eV window avoids this."
        );
    }
    Ok(Settings { cli: cli.clone(), kohn_sham, surface, integrals, gradient, regularisation })
}

/// The regulariser a geometry job uses, announced once in the output.
///
/// Every geometry job on a quasiparticle surface uses the SRG-regularised
/// self-energy unless `@gw regularization` says otherwise: unregularised
/// G0W0 roots jump branch when a self-energy pole crosses them, which makes
/// the surface discontinuous.
fn geometry_regularisation(gw: &GwCli, surface: Surface, integrals: IntegralChoice) -> SelfEnergyRegularisation {
    if surface == Surface::Rpa {
        return SelfEnergyRegularisation::None;
    }
    if integrals == IntegralChoice::Contour {
        println!(
            "  Note: contour-deformation G0W0 has no regularised form; the self-energy is \
             unregularised (the HOMO/LUMO surfaces it supports are not affected by satellite jumps)"
        );
        return SelfEnergyRegularisation::None;
    }
    let choice = gw.regularization.unwrap_or(GwRegularizationChoice::Srg);
    let regularisation = gw.self_energy_regularisation(Some(choice));
    match regularisation {
        SelfEnergyRegularisation::Srg { flow } => println!(
            "  WARNING: this geometry job uses the SRG-regularised GW self-energy (Marie and Loos, \
             JCTC 19, 3943 (2023)), flow s = {flow} Eh^-2: every pole term 1/D becomes \
             (1 - exp(-2 s D^2))/D. Quasiparticle energies, BSE excitations and gradients differ \
             from unregularised G0W0 for orbitals within ~{:.2} eV of a self-energy pole; in \
             exchange quasiparticle roots no longer switch branch, so the surface is smooth \
             (together with the frontier window below). @gw regularization = none restores \
             plain G0W0; @gw srg_flow = s changes s (default 200).",
            27.211_386_245_988 / (2.0 * flow).sqrt()
        ),
        SelfEnergyRegularisation::None => println!(
            "  WARNING: @gw regularization = none: the GW self-energy is unregularised; \
             quasiparticle roots can jump branch between geometries (the frontier scissor, \
             @gw qp_window, keeps satellite-dominated orbitals out of the quasiparticle solve)"
        ),
    }
    regularisation
}

#[cfg(feature = "libxc")]
fn kohn_sham_settings(cli: &Cli) -> Result<KohnSham> {
    use behemoth::correlation::dft::DftTwoElectronMode;
    let mut options = super::optimization::dft_options_for_cli(cli);
    ensure!(
        matches!(options.two_electron_mode, DftTwoElectronMode::Exact),
        "the GW/BSE/dRPA gradient relaxes the orbitals with the exact four-centre integrals of the \
         SCF; run the Kohn-Sham reference with exact integrals (no RI-JK / Cholesky two-electron mode)"
    );
    options.grid_response = true;
    Ok(KohnSham { options, specification: super::optimization::libxc_specification(cli)? })
}

#[cfg(not(feature = "libxc"))]
fn kohn_sham_settings(_cli: &Cli) -> Result<KohnSham> {
    bail!("Kohn-Sham GW/BSE/dRPA gradients need the `libxc` feature")
}

fn label(settings: &Settings) -> String {
    let gw = &settings.cli.gw;
    let reference = match &settings.kohn_sham {
        None => "RHF".to_string(),
        Some(ks) => format!("RKS {}", ks.specification),
    };
    let flavour = if gw.evgw {
        if gw.evgw_frozen_screening { "evGW0" } else { "evGW" }
    } else {
        "G0W0"
    };
    let integrals = match settings.integrals {
        IntegralChoice::Exact => "exact integrals".to_string(),
        IntegralChoice::Fitted => "density fitting".to_string(),
        IntegralChoice::Cholesky => format!("Cholesky {:.0e}", gw.cholesky_threshold),
        IntegralChoice::Contour => {
            format!("contour deformation, {} frequencies", gw.quadrature.points)
        }
    };
    let ground = match gw.ground {
        GwGroundState::SelfConsistentField => "E_SCF",
        GwGroundState::Rpa => "E_EXX + E_c^dRPA",
    };
    match settings.surface {
        Surface::Rpa => {
            // Geometry jobs use a consistent plasmon energy/gradient pair.
            // Make the distinction from a finite ACFD grid visible in every
            // workflow, including MD, which reports the evaluator label.
            if matches!(gw.direct_rpa, Some(behemoth::correlation::gw::DirectRpaRoute::AdiabaticConnection)) {
                format!("dRPA@{reference} (plasmon formula, {integrals}, ACFD quadrature applies to single points only)")
            } else {
                format!("dRPA@{reference} (plasmon formula, {integrals})")
            }
        }
        Surface::ChargedState => {
            let (state, sign) = match gw.geometry_state {
                GwChargedState::Cation => ("cation", "-"),
                GwChargedState::Anion => ("anion", "+"),
            };
            format!(
                "{flavour}@{reference} {state}: {ground} {sign} E_QP({}) [{integrals}]",
                orbital_name(gw)
            )
        }
        Surface::Excited(spin) => format!(
            "{}{}@{flavour}@{reference} {} root {}{}: {ground} + Omega [{integrals}]",
            if gw.cbse {"cBSE"} else {"BSE"},
            if gw.bse_tamm_dancoff {"-TDA"} else {""},
            match spin {
                BseSpin::Singlet => "singlet",
                BseSpin::Triplet => "triplet",
            },
            gw.bse_root,
            if gw.bse_follow { " (root following)" } else { "" }
        ),
    }
}

fn orbital_selector(gw: &GwCli) -> OrbitalSelector {
    gw.geometry_orbital.unwrap_or(match gw.geometry_state {
        GwChargedState::Cation => OrbitalSelector::Homo(0),
        GwChargedState::Anion => OrbitalSelector::Lumo(0),
    })
}

fn orbital_name(gw: &GwCli) -> String {
    match orbital_selector(gw) {
        OrbitalSelector::Homo(0) => "HOMO".to_string(),
        OrbitalSelector::Homo(k) => format!("HOMO-{k}"),
        OrbitalSelector::Lumo(0) => "LUMO".to_string(),
        OrbitalSelector::Lumo(k) => format!("LUMO+{k}"),
        OrbitalSelector::Number(n) => format!("MO {n}"),
    }
}

/// The analytic energy/gradient evaluator of a GW-family geometry job.
pub(crate) fn evaluator(cli: &Cli, _task_description: &str) -> Result<(String, AoEvaluator)> {
    Ok(super::optimization::geometry_only(state_evaluator(cli)?))
}

/// Keep the excitation from the same evaluation as the gradient for adiabatic endpoints.
pub(super) fn state_evaluator(cli: &Cli) -> Result<(String, super::optimization::StateEvaluator)> {
    let settings = settings(cli)?;
    let label = label(&settings);
    let mut follower = (settings.cli.gw.bse && settings.cli.gw.bse_follow)
        .then(|| BseRootFollower::new(settings.cli.gw.bse_root - 1));
    let mut window = None;
    Ok((
        label,
        Box::new(move |molecule| {
            let point = evaluate(molecule, &settings, follower.as_mut(), &mut window)?;
            Ok(super::optimization::StatePoint {
                energy: point.total(),
                gradient: point.gradient,
                transition: point.state.map(|i| (i, point.correlation_energy)),
            })
        }),
    ))
}

/// `todo = gradient`: one analytic gradient, printed with its parts.
pub(crate) fn run_gradient(molecule: &mut Molecule, cli: &Cli) -> Result<()> {
    let settings = settings(cli)?;
    println!();
    println!("Analytic nuclear gradient: {}", label(&settings));
    let mut follower = None;
    let point = evaluate(molecule, &settings, follower.as_mut(), &mut None)?;
    println!("  {:<28} {:>20.10} Eh", point.ground_label, point.ground_energy);
    println!("  {:<28} {:>20.10} Eh", point.correlation_label, point.correlation_energy);
    println!("  {:<28} {:>20.10} Eh", "total", point.total());
    crate::advanced::records::collect(|out| {
        out.insert("energy_hartree".into(), serde_json::json!(point.total()));
        out.insert("reference_energy_hartree".into(), serde_json::json!(point.ground_energy));
        out.insert("surface".into(), serde_json::json!({
            "method": label(&settings), "reference": point.ground_label,
            "root": point.state.map(|i| i + 1), "increment": point.correlation_label,
            "increment_hartree": point.correlation_energy,
        }));
    });
    crate::advanced::print_atomic_gradient("Gradient", &point.gradient);
    Ok(())
}

/// The reference at this geometry and, for `gw_ground = scf`, its gradient.
/// Optimize the exact ground-state contribution included in the selected total energy.
pub(super) fn adiabatic_ground(cli: &Cli) -> Result<AoEvaluator> {
    let mut s = settings(cli)?;
    ensure!(matches!(s.surface, Surface::Excited(_)), "expected a BSE state");
    if s.cli.gw.ground == GwGroundState::Rpa {
        s.surface = Surface::Rpa;
        s.cli.gw.qp_counts = None;
    }
    Ok(Box::new(move |mol| {
        let (energy, gradient) = if s.surface == Surface::Rpa {
            let p = evaluate(mol, &s, None, &mut None)?;
            (p.total(), p.gradient)
        } else {
            reference(mol, &s, true)?.1
                .ok_or_else(|| anyhow::anyhow!("missing BSE reference gradient"))?
        };
        super::optimization::finish_geometry_point(&s.cli, mol, energy, gradient)
    }))
}

enum Reference {
    HartreeFock(RhfResult),
    // HF-only builds keep the same response enum and exhaustiveness checks.
    #[cfg_attr(not(feature = "libxc"), allow(dead_code))]
    KohnSham(Box<RksResult>),
}

impl Reference {
    fn occupied(&self) -> usize {
        match self {
            Reference::HartreeFock(r) => r.occupied_orbitals,
            Reference::KohnSham(r) => r.occupied_orbitals,
        }
    }
    fn orbitals(&self) -> usize {
        match self {
            Reference::HartreeFock(r) => r.orbital_energies.len(),
            Reference::KohnSham(r) => r.orbital_energies.len(),
        }
    }
    fn representation(&self) -> RhfBasisRepresentation {
        match self {
            Reference::HartreeFock(r) => r.basis_representation,
            Reference::KohnSham(r) => r.basis_representation,
        }
    }
    fn packed(&self) -> Result<&behemoth::molecule_integrals::PackedAoEri> {
        match self {
            Reference::HartreeFock(r) => r.packed_ao_electron_repulsion_integrals.as_ref(),
            Reference::KohnSham(r) => r.packed_ao_electron_repulsion_integrals.as_ref(),
        }
        .ok_or_else(|| {
            anyhow!(
                "the GW/BSE/dRPA gradient needs the packed AO integrals of a conventional SCF; \
                 direct and RI-JK SCF references are not supported"
            )
        })
    }
}

/// Runs the SCF; with `with_gradient` also returns `E_SCF` and its gradient.
fn reference(
    molecule: &mut Molecule,
    settings: &Settings,
    with_gradient: bool,
) -> Result<(Reference, Option<(f64, Vec<[f64; 3]>)>)> {
    match &settings.kohn_sham {
        None => {
            let mut options = rhf_options_from_cli(&settings.cli);
            options.verbosity = 0;
            if with_gradient {
                let result = restricted_hartree_fock_gradient(molecule, &options)?;
                let ground = (result.rhf.total_energy, result.gradient);
                Ok((Reference::HartreeFock(result.rhf), Some(ground)))
            } else {
                Ok((Reference::HartreeFock(restricted_hartree_fock(molecule, &options)?), None))
            }
        }
        #[cfg(feature = "libxc")]
        Some(ks) => {
            if with_gradient {
                let result = molecule
                    .density_functional_closed_shell_libxc_gradient(&ks.options, &ks.specification)?;
                let ground = (result.rks.total_energy, result.gradient);
                Ok((Reference::KohnSham(Box::new(result.rks)), Some(ground)))
            } else {
                let result =
                    molecule.density_functional_closed_shell_libxc(&ks.options, &ks.specification)?;
                Ok((Reference::KohnSham(Box::new(result)), None))
            }
        }
        #[cfg(not(feature = "libxc"))]
        Some(_) => bail!("Kohn-Sham GW/BSE/dRPA gradients need the `libxc` feature"),
    }
}

/// The integral providers of one geometry; they borrow nothing.
struct Providers {
    fitted: Option<InCoreRiJk>,
    cholesky: Option<CholeskyFactors>,
}

impl Providers {
    fn build(molecule: &Molecule, settings: &Settings, reference: &Reference) -> Result<Self> {
        let fitted = match settings.integrals {
            IntegralChoice::Fitted | IntegralChoice::Contour => {
                Some(fitting_domain(molecule, &settings.cli, reference.representation())?)
            }
            _ => None,
        };
        let cholesky = match settings.integrals {
            IntegralChoice::Cholesky => Some(cholesky_from_packed(
                reference.packed()?,
                settings.cli.gw.cholesky_threshold,
                settings.gradient.max_memory_mb,
            )?),
            _ => None,
        };
        Ok(Self { fitted, cholesky })
    }

    fn source(&self) -> GwIntegralSource<'_> {
        match (&self.fitted, &self.cholesky) {
            (Some(provider), _) => GwIntegralSource::Ri(provider),
            (None, Some(factors)) => GwIntegralSource::Cholesky(factors),
            (None, None) => GwIntegralSource::Exact,
        }
    }
}

/// `gw_aux`, or `<orbital basis>-rifit`.
fn fitting_domain(
    molecule: &Molecule,
    cli: &Cli,
    representation: RhfBasisRepresentation,
) -> Result<InCoreRiJk> {
    let basis = match &cli.gw.auxiliary_basis {
        Some(name) => name.clone(),
        None => {
            let orbital = cli.basis.as_deref().ok_or_else(|| {
                anyhow!("fitted GW needs `gw_aux = BASIS` or an orbital basis to resolve `<basis>-rifit`")
            })?;
            crate::advanced::auxiliary_basis_for(orbital)?
        }
    };
    InCoreRiJk::new(molecule, &basis, representation)
}

fn evaluate(
    molecule: &mut Molecule,
    settings: &Settings,
    follower: Option<&mut BseRootFollower>,
    window: &mut Option<QuasiparticleWindow>,
) -> Result<SurfacePoint> {
    let rpa_ground = settings.cli.gw.ground == GwGroundState::Rpa || settings.surface == Surface::Rpa;
    let (reference, scf) = reference(molecule, settings, !rpa_ground)?;
    let providers = Providers::build(molecule, settings, &reference)?;
    evaluate_prepared(molecule, settings, follower, window, &reference, scf, &providers)
}

/// At a spin crossing reuse one SCF solution, its gradient, and the
/// two-electron integral provider between the two spin channels.
fn evaluate_prepared(
    molecule: &mut Molecule,
    settings: &Settings,
    follower: Option<&mut BseRootFollower>,
    window: &mut Option<QuasiparticleWindow>,
    reference: &Reference,
    scf: Option<(f64, Vec<[f64;3]>)>,
    providers: &Providers,
) -> Result<SurfacePoint> {
    let rpa_ground = settings.cli.gw.ground == GwGroundState::Rpa || settings.surface == Surface::Rpa;
    let gw_cli = settings.cli.gw.resolved(molecule, reference.occupied())?;
    let mut gw = if gw_cli.evgw { gw_cli.self_consistent_options() } else { gw_cli.options() };
    gw.g0w0.regularisation = settings.regularisation;
    // An analytic gradient is the derivative of the exact root: the single-
    // point stopping rule (residual 1e-6 Eh, QuAcK's) leaves errors of that size
    // in every E_QP, which evGW and BSE carry into the energy surface.
    let quasiparticle = &mut gw.g0w0.quasiparticle;
    quasiparticle.tolerance = quasiparticle.tolerance.min(GRADIENT_QUASIPARTICLE_TOLERANCE);
    quasiparticle.max_iterations = quasiparticle.max_iterations.max(200);
    let source = providers.source();
    // Frontier scissor for surfaces that use every quasiparticle energy (BSE,
    // evGW): fixed by orbital count at the first geometry so that no orbital
    // changes treatment during a geometry job.
    let scissored = settings.surface != Surface::Rpa
        && (gw_cli.bse || gw_cli.evgw)
        && settings.integrals != IntegralChoice::Contour;
    let mut gradient_options = settings.gradient.clone();
    if let Some(counts) = gw_cli.qp_counts {
        // A separate displaced gradient should reconstruct the
        // *same* piece of the quasiparticle surface as the last Opt step.
        // Never clip user-specified counts or silently repeat Z selection.
        let occ = reference.occupied();
        let no = occ.saturating_sub(gw_cli.frozen_core);
        let nv = (reference.orbitals() - occ).saturating_sub(gw_cli.frozen_virtual);
        ensure!(counts.occupied <= no && counts.virtuals <= nv,
            "GW qp_window = {}:{} exceeds the available {no} occupied and {nv} virtual active orbitals",
            counts.occupied, counts.virtuals);
        if let Some(previous) = *window {
            ensure!(previous == counts, "GW frontier counts changed within a geometry job");
        } else {
            println!(
                "  GW frontier scissor: fixed qp_window = {}:{} (MOs {} to {}, no energy or weight reselection)",
                counts.occupied, counts.virtuals, occ + 1 - counts.occupied, occ + counts.virtuals
            );
            *window = Some(counts);
        }
        gradient_options.quasiparticle_window = Some(counts);
    } else if let (true, Some(width)) = (scissored, gw_cli.qp_window) {
        let frozen = match *window {
            Some(frozen) => frozen,
            None => {
                let weights = if gw_cli.qp_min_weight > 0.0 {
                    Some(spectral_weights(reference, &gw, providers)?)
                } else {
                    None
                };
                let mut selection =
                    quasiparticle_window(reference, width, weights.as_ref(), gw_cli.qp_min_weight);
                // The automatic choice also respects the active G window.
                // Report the counts that the solver will actually receive.
                let occ = reference.occupied();
                selection.window.occupied = selection.window.occupied.min(occ.saturating_sub(gw_cli.frozen_core));
                selection.window.virtuals = selection.window.virtuals.min(
                    (reference.orbitals() - occ).saturating_sub(gw_cli.frozen_virtual)
                );
                ensure!(selection.window.occupied > 0 && selection.window.virtuals > 0,
                    "the GW window must retain an occupied and a virtual orbital");
                selection.report(width, gw_cli.qp_min_weight);
                *window = Some(selection.window);
                selection.window
            }
        };
        gradient_options.quasiparticle_window = Some(frozen);
    }
    let options = &gradient_options;

    let (ground_energy, mut gradient, ground_label) = if rpa_ground {
        let rpa = rpa_gradient(molecule, settings, reference, &gw, source)?;
        if settings.surface == Surface::Rpa {
            return Ok(SurfacePoint {
                state: None,
                ground_energy: rpa.reference_energy,
                ground_label: "E_EXX (reference orbitals)",
                correlation_energy: rpa.correlation_energy,
                correlation_label: "E_c^dRPA".to_string(),
                gradient: rpa.gradient,
            });
        }
        (rpa.reference_energy + rpa.correlation_energy, rpa.gradient, "E_EXX + E_c^dRPA")
    } else {
        let (energy, gradient) = scf.expect("the SCF gradient was requested");
        (energy, gradient, "E_SCF")
    };

    let mut state = None;
    let (correlation_energy, correlation_gradient, correlation_label) = match settings.surface {
        Surface::Rpa => unreachable!("returned above"),
        Surface::ChargedState => {
            let (seed, label) = quasiparticle_seed(reference, &gw, &gw_cli)?;
            let result = match (reference, settings.integrals) {
                (Reference::HartreeFock(r), IntegralChoice::Contour) => closed_shell_g0w0_contour_gradient(
                    molecule,
                    r,
                    providers.fitted.as_ref().expect("contour needs fitting"),
                    &gw,
                    &gw_cli.quadrature,
                    &seed,
                    options,
                )?,
                (Reference::HartreeFock(r), _) if gw_cli.evgw => closed_shell_evgw_gradient(
                    molecule, r, &gw, &gw_cli.evgw_options(), source, &seed, options,
                )?,
                (Reference::HartreeFock(r), _) => {
                    closed_shell_g0w0_gradient(molecule, r, &gw, source, &seed, options)?
                }
                (Reference::KohnSham(r), choice) => kohn_sham_quasiparticle(
                    molecule, settings, options, r, &gw, &gw_cli, choice, providers, &seed,
                )?,
            };
            (result.objective, result.gradient, label)
        }
        Surface::Excited(spin) => {
            let mut bse = gw_cli.bse_options();
            bse.gw = gw.clone();
            let selection = match follower {
                Some(follower) => BseStateSelection::Follow(follower),
                None => BseStateSelection::Index(gw_cli.bse_root - 1),
            };
            let result = match reference {
                Reference::HartreeFock(r) => {
                    closed_shell_bse_gradient(molecule, r, &bse, source, spin, selection, options)?
                }
                Reference::KohnSham(r) => {
                    kohn_sham_bse(molecule, settings, options, r, &bse, source, spin, selection)?
                }
            };
            state=Some(result.state);
            report_following(&gw_cli, &result);
            let (i, a, w) = result.leading_configuration;
            println!(
                "  BSE root {}  Omega = {:.8} Eh  MO {} -> MO {} ({:.2}% of squared X norm)",
                result.state + 1, result.excitation_energy, i + 1, a + 1, 100. * w
            );
            (result.excitation_energy, result.gradient, format!("Omega (BSE root {})", result.state + 1))
        }
    };
    ensure!(gradient.len() == correlation_gradient.len(), "gradient size mismatch");
    for (total, part) in gradient.iter_mut().zip(&correlation_gradient) {
        for axis in 0..3 {
            total[axis] += part[axis];
        }
    }
    Ok(SurfacePoint { state, ground_energy, ground_label, correlation_energy, correlation_label, gradient })
}

fn report_following(gw: &GwCli, result: &behemoth::correlation::gw::BseGradientResult) {
    if gw.bse_follow && result.state + 1 != gw.bse_root {
        println!(
            "  BSE root following: differentiating root {} (requested {}), Omega = {:.6} Eh",
            result.state + 1,
            gw.bse_root,
            result.excitation_energy
        );
    }
}

/// Orbitals within `width` eV below the HOMO / above the LUMO.
/// One-shot G0W0 spectral weights `Z` over the Green's window, at this
/// geometry: `(first orbital of the window, Z per window orbital)`.
///
/// The window test uses G0W0 weights for evGW too: the first iteration is
/// where a satellite-dominated orbital shows up, and the frozen window must
/// be known before the evGW cycle starts.
fn spectral_weights(
    reference: &Reference,
    gw: &GwOptions,
    providers: &Providers,
) -> Result<(usize, Vec<f64>)> {
    let result = match (reference, &providers.fitted) {
        (Reference::HartreeFock(r), Some(provider)) => closed_shell_g0w0_fitted(r, provider, gw)?,
        (Reference::HartreeFock(r), None) => closed_shell_g0w0(r, gw)?,
        (Reference::KohnSham(r), Some(provider)) => closed_shell_kohn_sham_g0w0_fitted(r, provider, gw)?,
        (Reference::KohnSham(r), None) => closed_shell_kohn_sham_g0w0(r, gw)?,
    };
    Ok((result.window.active_orbitals().start, result.quasiparticle.renormalisation))
}

/// The frozen scissor window and why it ends where it does.
struct WindowSelection {
    window: QuasiparticleWindow,
    /// First occupied / virtual orbital left out because of a low `Z`:
    /// `(label, Z)`.
    occupied_stop: Option<(String, f64)>,
    virtual_stop: Option<(String, f64)>,
    /// HOMO / LUMO weights below the threshold (they are always solved).
    weak_frontier: Vec<(String, f64)>,
}

impl WindowSelection {
    fn report(&self, width: f64, min_weight: f64) {
        let weight_rule = if min_weight > 0.0 {
            format!(" with spectral weight Z >= {min_weight}")
        } else {
            String::new()
        };
        println!(
            "  GW frontier scissor: quasiparticle equations solved for HOMO-{}..LUMO+{} \
             (reference energies within {width} eV of the gap{weight_rule}, fixed for this job); \
             every other orbital takes the HOMO/LUMO correction \
             (reuse with @gw qp_window = {}:{})",
            self.window.occupied - 1,
            self.window.virtuals - 1,
            self.window.occupied,
            self.window.virtuals
        );
        for (side, stop) in [("occupied", &self.occupied_stop), ("virtual", &self.virtual_stop)] {
            if let Some((label, z)) = stop {
                println!(
                    "    {side} window stops before {label}: Z = {z:.3} < {min_weight} \
                     (satellite-dominated; its quasiparticle root can change branch)"
                );
            }
        }
        for (label, z) in &self.weak_frontier {
            println!(
                "    warning: {label} has Z = {z:.3} < {min_weight}; it is always solved, but its \
                 quasiparticle energy may jump between geometries"
            );
        }
    }
}

/// Orbitals within `width` eV (reference energies) below the HOMO and above
/// the LUMO. With `weights`, each side stops at the first orbital whose
/// G0W0 spectral weight is below `min_weight`, so the solved range stays
/// contiguous and holds no satellite-dominated orbital. HOMO and LUMO are
/// always solved.
fn quasiparticle_window(
    reference: &Reference,
    width: f64,
    weights: Option<&(usize, Vec<f64>)>,
    min_weight: f64,
) -> WindowSelection {
    const HARTREE_TO_EV: f64 = 27.211_386_245_988;
    let energies = match reference {
        Reference::HartreeFock(r) => &r.orbital_energies,
        Reference::KohnSham(r) => &r.orbital_energies,
    };
    let occupied = reference.occupied();
    let limit = width / HARTREE_TO_EV;
    let homo = energies[occupied - 1];
    let lumo = energies[occupied];
    let weight = |orbital: usize| -> Option<f64> {
        let (start, z) = weights?;
        orbital.checked_sub(*start).and_then(|k| z.get(k)).copied()
    };
    let label = |orbital: usize| -> String {
        if orbital < occupied {
            match occupied - 1 - orbital {
                0 => "HOMO".to_string(),
                k => format!("HOMO-{k}"),
            }
        } else {
            match orbital - occupied {
                0 => "LUMO".to_string(),
                k => format!("LUMO+{k}"),
            }
        }
    };
    let mut weak_frontier = Vec::new();
    for orbital in [occupied - 1, occupied] {
        if let Some(z) = weight(orbital).filter(|z| *z < min_weight) {
            weak_frontier.push((label(orbital), z));
        }
    }
    // Walk outwards from the frontier orbital; stop at the width or at the
    // first low-weight orbital, whichever comes first.
    let walk = |orbitals: &mut dyn Iterator<Item = usize>| -> (usize, Option<(String, f64)>) {
        let mut count = 1;
        for orbital in orbitals {
            let distance = if orbital < occupied { homo - energies[orbital] } else { energies[orbital] - lumo };
            if distance > limit {
                return (count, None);
            }
            if let Some(z) = weight(orbital).filter(|z| *z < min_weight) {
                return (count, Some((label(orbital), z)));
            }
            count += 1;
        }
        (count, None)
    };
    let (occupied_count, occupied_stop) = walk(&mut (0..occupied - 1).rev());
    let (virtual_count, virtual_stop) = walk(&mut (occupied + 1..energies.len()));
    WindowSelection {
        window: QuasiparticleWindow { occupied: occupied_count, virtuals: virtual_count },
        occupied_stop,
        virtual_stop,
        weak_frontier,
    }
}

/// `-1` (cation) or `+1` (anion) on the chosen orbital of the Green's window.
fn quasiparticle_seed(
    reference: &Reference,
    gw: &GwOptions,
    gw_cli: &GwCli,
) -> Result<(Vec<f64>, String)> {
    let windows = match reference {
        Reference::HartreeFock(r) => windows_for(r, gw)?,
        Reference::KohnSham(r) => kohn_sham_windows_for(r, gw)?,
    };
    let green = windows.green().active_orbitals();
    let orbital = orbital_selector(gw_cli).index(reference.occupied(), reference.orbitals())?;
    ensure!(
        green.contains(&orbital),
        "orbital {} is outside the GW window (MOs {}..={}); adjust gw_frozen_core / gw_frozen_virtual",
        orbital + 1,
        green.start + 1,
        green.end
    );
    let (weight, sign) = match gw_cli.geometry_state {
        GwChargedState::Cation => (-1.0, "-"),
        GwChargedState::Anion => (1.0, "+"),
    };
    let mut seed = vec![0.0; green.len()];
    seed[orbital - green.start] = weight;
    Ok((seed, format!("{sign}E_QP({}, MO {})", orbital_name(gw_cli), orbital + 1)))
}

struct RpaPoint {
    reference_energy: f64,
    correlation_energy: f64,
    gradient: Vec<[f64; 3]>,
}

fn rpa_gradient(
    molecule: &mut Molecule,
    settings: &Settings,
    reference: &Reference,
    gw: &GwOptions,
    source: GwIntegralSource<'_>,
) -> Result<RpaPoint> {
    ensure!(
        settings.integrals != IntegralChoice::Contour,
        "the dRPA gradient uses the plasmon formula; exact, fitted or Cholesky integrals"
    );
    let result = match reference {
        Reference::HartreeFock(r) => closed_shell_rpa_gradient(molecule, r, gw, source, &settings.gradient)?,
        #[cfg(feature = "libxc")]
        Reference::KohnSham(r) => {
            let ks = settings.kohn_sham.as_ref().expect("Kohn-Sham settings");
            behemoth::correlation::gw::closed_shell_kohn_sham_rpa_gradient(
                molecule, r, &ks.options, &ks.specification, gw, source, &settings.gradient,
            )?
        }
        #[cfg(not(feature = "libxc"))]
        Reference::KohnSham(_) => bail!("Kohn-Sham dRPA gradients need the `libxc` feature"),
    };
    Ok(RpaPoint {
        reference_energy: result.reference_energy,
        correlation_energy: result.correlation_energy,
        gradient: result.gradient,
    })
}

#[cfg(feature = "libxc")]
#[allow(clippy::too_many_arguments)]
fn kohn_sham_quasiparticle(
    molecule: &mut Molecule,
    settings: &Settings,
    options: &GwGradientOptions,
    reference: &RksResult,
    gw: &GwOptions,
    gw_cli: &GwCli,
    choice: IntegralChoice,
    providers: &Providers,
    seed: &[f64],
) -> Result<behemoth::correlation::gw::G0W0GradientResult> {
    use behemoth::correlation::gw::{
        closed_shell_kohn_sham_evgw_gradient, closed_shell_kohn_sham_g0w0_contour_gradient,
        closed_shell_kohn_sham_g0w0_gradient,
    };
    let ks = settings.kohn_sham.as_ref().expect("Kohn-Sham settings");
    if choice == IntegralChoice::Contour {
        return closed_shell_kohn_sham_g0w0_contour_gradient(
            molecule,
            reference,
            &ks.options,
            &ks.specification,
            providers.fitted.as_ref().expect("contour needs fitting"),
            gw,
            &gw_cli.quadrature,
            seed,
            options,
        );
    }
    if gw_cli.evgw {
        return closed_shell_kohn_sham_evgw_gradient(
            molecule,
            reference,
            &ks.options,
            &ks.specification,
            gw,
            &gw_cli.evgw_options(),
            providers.source(),
            seed,
            options,
        );
    }
    closed_shell_kohn_sham_g0w0_gradient(
        molecule,
        reference,
        &ks.options,
        &ks.specification,
        gw,
        providers.source(),
        seed,
        options,
    )
}

#[cfg(not(feature = "libxc"))]
#[allow(clippy::too_many_arguments)]
fn kohn_sham_quasiparticle(
    _: &mut Molecule,
    _: &Settings,
    _: &GwGradientOptions,
    _: &RksResult,
    _: &GwOptions,
    _: &GwCli,
    _: IntegralChoice,
    _: &Providers,
    _: &[f64],
) -> Result<behemoth::correlation::gw::G0W0GradientResult> {
    bail!("Kohn-Sham GW gradients need the `libxc` feature")
}

#[cfg(feature = "libxc")]
#[allow(clippy::too_many_arguments)]
fn kohn_sham_bse(
    molecule: &mut Molecule,
    settings: &Settings,
    options: &GwGradientOptions,
    reference: &RksResult,
    bse: &behemoth::correlation::bse::BseOptions,
    source: GwIntegralSource<'_>,
    spin: BseSpin,
    selection: BseStateSelection<'_>,
) -> Result<behemoth::correlation::gw::BseGradientResult> {
    let ks = settings.kohn_sham.as_ref().expect("Kohn-Sham settings");
    behemoth::correlation::gw::closed_shell_kohn_sham_bse_gradient(
        molecule,
        reference,
        &ks.options,
        &ks.specification,
        bse,
        source,
        spin,
        selection,
        options,
    )
}

#[cfg(not(feature = "libxc"))]
#[allow(clippy::too_many_arguments)]
fn kohn_sham_bse(
    _: &mut Molecule,
    _: &Settings,
    _: &GwGradientOptions,
    _: &RksResult,
    _: &behemoth::correlation::bse::BseOptions,
    _: GwIntegralSource<'_>,
    _: BseSpin,
    _: BseStateSelection<'_>,
) -> Result<behemoth::correlation::gw::BseGradientResult> {
    bail!("Kohn-Sham BSE gradients need the `libxc` feature")
}
