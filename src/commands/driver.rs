use anyhow::{bail, ensure, Context, Result};
use ndarray::Array2;
use std::env;
use std::fs;
use std::io::Write;
use std::time::Instant;

use behemoth::solver::minus_one_electron_guess::DEFAULT_GUESS_BASIS as MINUS_ONE_ELECTRON_GUESS_BASIS;
use behemoth::correlation::casci::{
    restricted_hartree_fock_casci, restricted_hartree_fock_ri_casci, restricted_kohn_sham_casci,
    restricted_kohn_sham_ri_casci, restricted_open_shell_hartree_fock_casci,
    restricted_open_shell_hartree_fock_ri_casci, unrestricted_kohn_sham_casci,
    unrestricted_kohn_sham_ri_casci, AbInitioCasciActiveSpace, AbInitioCasciOptions,
    AbInitioCasciResult, RiCasciOptions, SolverMode,
};
use behemoth::correlation::dft::functionals::{LdaFunctionalChoice, Pbe};
use behemoth::correlation::dft::lowspin_roks::RoksSolver;
use behemoth::correlation::dft::{named_libxc_method, DftTwoElectronMode, RksOptions};
#[cfg(feature = "libxc")]
use behemoth::correlation::dft::{RksResult,UksResult};
#[cfg(feature = "libxc")]
use behemoth::hamiltonian::stddft::{stddft_spectrum_from_rks, stddft_spectrum_from_uks, StddftKernelParameterization, StddftResponseMode, UnrestrictedStddftResult};
use behemoth::correlation::mp2::{
    closed_shell_mp2, closed_shell_mp2_gradient, Mp2GradientOptions, Mp2Options,
};
use behemoth::correlation::ri_mp2::{
    closed_shell_frozen_core_ri_mp2, closed_shell_frozen_core_ri_mp2_gradient, RiMp2Options,
};
use behemoth::correlation::rijk::RiJkOptions;
use behemoth::correlation::xtb_correlation_methods::apsg_frozen::{
    frozen_apsg_correction_from_xtb, FrozenApsgLocalization, FrozenApsgOptions,
};
use behemoth::correlation::xtb_correlation_methods::apsg_rossolov::{
    rassolov_ssg_correction_from_xtb, RassolovSsgLocalization, RassolovSsgOptions,
};
use behemoth::correlation::xtb_correlation_methods::casci::{
    natural_orbitals_from_density, natural_orbitals_from_spin_summed_density, NaturalOrbitalResult,
};
use behemoth::correlation::xtb_correlation_methods::rpa_xtb::{
    rpa_xtb_correction_from_xtb, tda_xtb_spectrum_from_xtb, RpaXtbOptions, RpaXtbResult,
    TdaXtbResult,
};
use behemoth::dispersion::dft_d3::{D3Config, D3Damping};
use behemoth::dispersion::dft_d4::{D4Config, D4ModelParameters};
use behemoth::dispersion::gcp::GcpConfig;
use behemoth::dispersion::{evaluate_molecular_corrections, MolecularCorrectionOptions};
use behemoth::driver::{execute_calculation, CalculationExecutor};
use behemoth::hamiltonian::hartree_fock::{
    build_packed_eris_for_reference, restricted_hartree_fock, restricted_hartree_fock_gradient,
    restricted_hartree_fock_os_z,
    restricted_open_shell_hartree_fock, restricted_open_shell_hartree_fock_gradient,
    unrestricted_hartree_fock, unrestricted_hartree_fock_gradient, HartreeFockTwoElectronMode,
    RhfBasisRepresentation, RhfEriAlgorithm, RhfInitialGuess, RhfOptions,
};
use behemoth::hamiltonian::stddft::{
    stda_spectrum_from_original_xtb, stda_spectrum_from_tasi, stda_spectrum_from_xtb,
    tasi_stda_default_options,
    OriginalStdaXtbOptions, StddftOptions, StddftOrbitalSource, StddftResult,
};
use behemoth::hamiltonian::tasi_eht_hamiltonian::periodic::{
    PeriodicTasiOptions, PeriodicTasiResult,
};
use behemoth::hamiltonian::tasi_eht_hamiltonian::{
    TasiBasisKind, TasiEhtParams, TasiEhtResult, TasiRepulsionKind,
};
use behemoth::hamiltonian::xtb_hamiltonian::{
    write_external_point_charge_gradient, PointChargeEmbedding, SpinPol, XtbEnergy,
    XtbLocalizationOptions, XtbMdInitialGuessOptions, XtbParams, XtbWavefunction,
};
use behemoth::moldyn::{MdConfig, MdEnsemble, MdThermostat};
use behemoth::molecule::{detect_linear, MethodModel, Molecule, ScfMixer};
use behemoth::normalmode::ir_intensity::{
    ir_intensities_fd, reduced_masses_amu, DEFAULT_IR_FD_STEP_Q,
};
use behemoth::normalmode::thermofuncs::{brot_from_coords, eval_thermo, print_thermo};
use behemoth::normalmode::{coord_labels, normal_modes, print_frequencies, print_hessian_matrix};
use behemoth::numeric::linalg::Backend;
use behemoth::optimizer::{
    follow_irc, generate_rda_ts_guess, optimize_transition_state,
    GeomOptOptions, InternalReferenceKind, IrcCoordinateMode, IrcOptions, Objective,
    RdaConditionalCoordinates, RdaDistanceMode, RdaOptions,
    TransitionStateCoordinateMode, TransitionStateOptions, TransitionStateReactionMode,
    WeightedInternalReference, XtbGfn1Objective,
};
use behemoth::properties::boys_approx::{boys_approx_localize, BoysApproxOptions};
use behemoth::properties::dipolemoment::{
    ab_initio_dipole_moment, ao_dipole_matrices, AU_TO_DEBYE,
};
use behemoth::properties::dispersion::ab_initio_ts_dispersion;
use behemoth::properties::localization::{pipek_mezey_localize, PipekMezeyOptions};
use behemoth::properties::localized_orbital_analysis::{
    analyze_localized_orbitals, AoAngularKind, LocalizedOrbitalAnalysisInput,
    LocalizedOrbitalAnalysisOptions,
};
use behemoth::properties::polarizability_finitefield::{
    dipole_from_scf, ts_alpha_from_scf, ts_dispersion_from_scf,
};
use behemoth::properties::{ao_to_atom_mapping, population_analysis, PopulationAnalysisInput};
use behemoth::reference::{OrbitalReference, OrbitalReferenceAdapter, ReferenceMethod};
use behemoth::solver::restricted_scf::ScfAcceleratorKind;
use behemoth::writers::write_molden_files;

#[path = "cli/mod.rs"]
mod cli;
pub(crate) mod records;

use cli::{HessianMethod,
    build_ao_optimizer_objective, run_ao_moldyn, run_conformer_search_cli, AbInitioScfOverrides,
    AoOptimizerObjective, CasciIntegralChoice, CasciSolverChoice, Cli, FunctionalChoice,
    LocalizationChoice, MethodChoice, OptimizationCoordinateChoice, ThermostatChoice, TwoElectronChoice,
};

const OCC_THRESHOLD: f64 = 1.0e-8;
const HARTREE_TO_EV: f64 = 27.211_386_245_988;
const EV_NM_PRODUCT: f64 = 1239.841_984_332_002_6;

/// Parse and execute an extended molecular calculation. Validation resolves
/// the electronic method and all keywords before SCF or integral setup.
/// Run only in the executable or a dedicated worker because the text
/// drivers change process-wide settings. The parent Python process is isolated.
pub(crate) fn execute(args: Vec<String>, check: bool) -> Result<()> {
    let wall_start = Instant::now();
    ensure!(!args.is_empty(), "expected an input path or calculation arguments");
    if Cli::print_information(&args)? {
        return Ok(());
    }
    if args.len() == 1 && args[0].ends_with(".kinetics.toml") {
        return cli::kinetics::run(&args[0], check);
    }
    execute_parsed(parse_native(args)?, check, wall_start)
}

/// Parse before starting the solver. Never retry a failed calculation on a
/// different driver, including after a convergence or output-file failure.
fn parse_native(args: Vec<String>) -> Result<Cli> {
    if args.len() == 1 && !args[0].starts_with('-') {
        Cli::from_input_file(&args[0])
    } else {
        Cli::parse(args)
    }
}

/// Prefer the original CLI for ordinary calculation reports. The JSON
/// exporter and library-only input forms have their own result contract.
/// A native parser miss is allowed only before the first electronic step.
pub(crate) fn try_native_report(
    argv: &[String],
    job: &behemoth::engine::Calculation,
) -> Result<bool> {
    use behemoth::engine::{Method, Task};
    if job.control.verbosity == 0 || job.control.orbitals
        || job.task.is_spectroscopy()
        || matches!(job.control.relax.unwrap_or(job.task), Task::TransitionState | Task::Irc)
        || matches!(job.method, Method::DirectRpa | Method::Gfn1Xtb)
    {
        return Ok(false);
    }
    let start = Instant::now();
    let args = match argv {
        [flag, file] if matches!(flag.as_str(), "--input" | "-i") => vec![file.clone()],
        _ => argv.to_vec(),
    };
    let parsed = match (&args[..], &job.excitations) {
        ([path], Some(response)) if !path.starts_with('-') => {
            Cli::from_response_file(path, response.tda)
        }
        _ => parse_native(args),
    };
    let Ok(cli) = parsed else {
        return Ok(false);
    };
    if cli.exact_response.enabled != job.excitations.is_some() {
        return Ok(false);
    }
    records::begin_ordinary();
    execute_parsed(cli, false, start)?;
    Ok(true)
}

/// Execute the original report path regardless of which front end selected it.
fn execute_parsed(mut cli: Cli, check: bool, wall_start: Instant) -> Result<()> {
    apply_b97_3c_composite_defaults(&mut cli)?;
    apply_r2scan_3c_composite_defaults(&mut cli)?;
    apply_pbeh_3c_composite_defaults(&mut cli)?;
    apply_b3lyp_3c_composite_defaults(&mut cli)?;
    apply_hf3c_composite_defaults(&mut cli)?;
    records::collect(|out| {
        out.insert("reference".into(), serde_json::json!(format!("{:?}", cli.method)));
        out.insert("charge".into(), serde_json::json!(cli.charge));
        out.insert("multiplicity".into(), serde_json::json!(cli.multiplicity));
    });
    if check {
        if cli.nao.species_dir.is_none() && cli.qmmm.task.is_none() && !cli.uses_endpoint_geometries() {
            let xyz = cli_xyz_text(&cli)?;
            let molecule = Molecule::try_new(&xyz)?
                .charge(cli.charge)
                .multi(cli.multiplicity);
            let _ = apply_cli_ao_basis(molecule, &cli)?;
        }
        println!("Valid input  {:?}  Q = {}  multiplicity = {}", cli.method, cli.charge, cli.multiplicity);
        return Ok(());
    }
    if let Some(reason) = &cli.fitting_fallback {
        eprintln!("Automatic RI-JK unavailable ({reason}). Using conventional J/K.");
    } else if !cli.explicit_two_electron && cli.two_electron == TwoElectronChoice::Rijk {
        println!("DFT default RI-JK with {} (NoRIJK selects conventional J/K)", cli.jk_basis);
    }
    // Before anything prints an orbital table.
    cli::gw_runner::apply_frontier_window(&cli);
    run(cli)?;
    if let Some(seconds) = behemoth::correlation::gw::total_gw_seconds() {
        println!("\nTotal GW wall time:        {seconds:.2} s");
    }
    print_total_run_time(wall_start.elapsed().as_millis());
    Ok(())
}

/// Basis set B97-3c is parametrized for, shipped in `basis/`.
const B97_3C_BASIS: &str = "def2-mtzvp-b973c";

/// Expands the `B97-3c` composite method into its full published recipe.
///
/// B97-3c (Brandenburg, Bannwarth, Hansen, Grimme, J. Chem. Phys. 148,
/// 064104 (2018), doi:10.1063/1.5012601) is not a bare density functional
/// but a composite whose total energy is defined by that paper's Eq. (10):
///
/// ```text
///   E_tot^(B97-3c) = E_tot^(mB97) + E_D3 + E_SRB
/// ```
///
/// so selecting it has to pull in three things a user should not have to
/// remember individually:
///
/// 1. the refitted mB97 GGA itself (LibXC `gga_xc_b97_3c`, resolved by
///    `named_libxc_method`) — a pure GGA, 0% Fock exchange;
/// 2. the specific *modified* valence-triple-zeta basis the functional was
///    fitted in, def2-mTZVP (Table II and supporting-information Table S1
///    of the paper). This is deliberately NOT interchangeable with plain
///    def2-TZVP: the hydrogen p polarization function is removed and oxygen
///    gains a second d function. Using the wrong basis silently produces a
///    different method, so it is defaulted here;
/// 3. BOTH semi-classical corrections, with their published parameters —
///    D3 with Becke-Johnson damping *including* the Axilrod-Teller-Muto
///    three-body term, and the SRB short-range basis correction. Neither
///    lives in LibXC (both are functions of interatomic distances and
///    nuclear charges, which a semilocal XC kernel never sees), and the
///    paper's own supporting information (Table S5) shows dropping D3
///    degrades the S66x8 mean absolute deviation from 0.3 to 2.5 kcal/mol,
///    i.e. they are constitutive rather than optional. ORCA likewise
///    reports "Using three-body term ABC" for this method, so the ATM term
///    is enabled rather than left to the user.
///
/// Anything the user set explicitly is left untouched, so this only fills in
/// what was omitted; the D3 and SRB parameter values themselves are not
/// hard-coded here but come from the project's existing `b973c` entries in
/// the D3 parameter database and the gCP/SRB parameter table.
fn apply_b97_3c_composite_defaults(cli: &mut Cli) -> Result<()> {
    let is_b97_3c = cli.functional.as_deref().is_some_and(|functional| {
        functional
            .chars()
            .filter(|character| character.is_ascii_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect::<String>()
            == "b973c"
    });
    if !is_b97_3c {
        return Ok(());
    }
    if !matches!(cli.method, MethodChoice::Rks | MethodChoice::Uks) {
        bail!(
            "B97-3c is a Kohn-Sham GGA composite method; request it as `--method rks --functional b97-3c` \
             (closed shell) or `--method uks --functional b97-3c` (open shell)"
        );
    }

    if cli.basis.is_none() && cli.basis_by_atom.is_none() {
        cli.basis = Some(B97_3C_BASIS.to_string());
    }
    if cli.dispersion.is_none() {
        cli.dispersion = Some("d3bj".to_string());
    }
    cli.d3_atm = true;
    if cli.gcp.is_none() {
        cli.gcp = Some("b973c".to_string());
    }
    Ok(())
}

/// Basis set r2SCAN-3c is parametrized for, shipped in `basis/`.
const R2SCAN_3C_BASIS: &str = "def2-mtzvpp-r2scan3c";

fn is_r2scan_3c_functional(cli: &Cli) -> bool {
    cli.functional.as_deref().is_some_and(|functional| {
        functional
            .chars()
            .filter(|character| character.is_ascii_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect::<String>()
            == "r2scan3c"
    })
}

/// Expands `r2SCAN-3c` into its full published recipe, the same way
/// [`apply_b97_3c_composite_defaults`] does for B97-3c.
///
/// r2SCAN-3c (Grimme, Hansen, Ehlert, Mewes, J. Chem. Phys. 154, 064103
/// (2021), doi:10.1063/5.0040021) uses the *unmodified* r2SCAN meta-GGA
/// (confirmed against Psi4's own definition: no refitting, unlike B97-3c's
/// mB97), paired with:
///
/// 1. the modified valence-triple-zeta-plus-polarization basis def2-mTZVPP
///    (not interchangeable with plain def2-TZVPP);
/// 2. D4 dispersion with *non-default* charge-model parameters
///    (`ga=2.0, gc=1.0` instead of D4's own defaults `3.0, 2.0`) and its own
///    published damping (`s8=0, a1=0.42, a2=5.65`) plus the
///    Axilrod-Teller-Muto three-body term at `s9=2.0` (not the usual `1.0`)
///    — confirmed against both dftd4's `parameters.toml` and Psi4's own
///    r2scan-3c preset;
/// 3. a real, damped geometric-counterpoise (gCP) correction (unlike
///    B97-3c, which uses only the unrelated SRB correction through the same
///    module) — already present in `src/dispersion/gcp/parameters.rs` under
///    `Method::R2scan3c`.
fn apply_r2scan_3c_composite_defaults(cli: &mut Cli) -> Result<()> {
    if !is_r2scan_3c_functional(cli) {
        return Ok(());
    }
    if !matches!(cli.method, MethodChoice::Rks | MethodChoice::Uks) {
        bail!(
            "r2SCAN-3c is a Kohn-Sham meta-GGA composite method; request it as \
             `--method rks --functional r2scan-3c` (closed shell) or \
             `--method uks --functional r2scan-3c` (open shell)"
        );
    }

    if cli.basis.is_none() && cli.basis_by_atom.is_none() {
        cli.basis = Some(R2SCAN_3C_BASIS.to_string());
    }
    if cli.dispersion.is_none() {
        cli.dispersion = Some("d4".to_string());
    }
    cli.d3_atm = true;
    if cli.gcp.is_none() {
        cli.gcp = Some("r2scan3c".to_string());
    }
    Ok(())
}

/// Basis set PBEh-3c is parametrized for, shipped in `basis/`.
const PBEH_3C_BASIS: &str = "def2-msvp-pbeh3c";

fn is_pbeh_3c_functional(name: &str) -> bool {
    let normalized = name
        .chars()
        .filter(|character| character.is_ascii_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect::<String>();
    normalized == "pbeh3c"
}

/// Expands `PBEh-3c` into its full published recipe, the same way
/// [`apply_b97_3c_composite_defaults`]/[`apply_r2scan_3c_composite_defaults`]
/// do for the other composite methods.
///
/// PBEh-3c (Grimme, Brandenburg, Bannwarth, Hansen, J. Chem. Phys. 143,
/// 054107 (2015), doi:10.1063/1.4927476) is not a bare LibXC method: its
/// exchange-correlation functional itself (Eq. 6-7, Table II) reparametrizes
/// standard PBE's `kappa`/`mu`/`beta` and is 42% exact exchange, which
/// `run_pbeh_3c`/`Pbeh3cGga` build directly rather than through the LibXC
/// spec parser. This fills in the rest of the recipe:
///
/// 1. the modified split-valence basis def2-mSVP (Table II; H loses its p
///    polarization function and has its s-exponents scaled by 1.2^2 relative
///    to plain def2-SVP, B-Ne gain an extra 1S function);
/// 2. D3(BJ) dispersion with `s8=0` (already present as the `pbeh3c` entry
///    in the D3 parameter table) plus the Axilrod-Teller-Muto three-body
///    term, which the paper's Eq. 3 adds by default;
/// 3. the damped geometric-counterpoise correction (Eq. 4-5: gCP folded
///    together with a short-range `k1_dmp`/`k2_dmp` damping, rather than a
///    separate SRB term) — already present in
///    `src/dispersion/gcp/parameters.rs` under `Method::Pbeh3c`.
fn apply_pbeh_3c_composite_defaults(cli: &mut Cli) -> Result<()> {
    if !cli.functional.as_deref().is_some_and(is_pbeh_3c_functional) {
        return Ok(());
    }
    if !matches!(cli.method, MethodChoice::Rks | MethodChoice::Uks) {
        bail!(
            "PBEh-3c is a Kohn-Sham hybrid-GGA composite method; request it as \
             `--method rks --functional pbeh-3c` (closed shell) or \
             `--method uks --functional pbeh-3c` (open shell)"
        );
    }

    if cli.basis.is_none() && cli.basis_by_atom.is_none() {
        cli.basis = Some(PBEH_3C_BASIS.to_string());
    }
    if cli.dispersion.is_none() {
        cli.dispersion = Some("d3bj".to_string());
    }
    cli.d3_atm = true;
    if cli.gcp.is_none() {
        cli.gcp = Some("pbeh3c".to_string());
    }
    Ok(())
}

/// Basis set B3LYP-3c is parametrized for, shipped in `basis/` -- the same
/// def2-mSVP file PBEh-3c uses (Grimme et al.'s B3LYP-3c paper cites the
/// PBEh-3c paper for the exact basis composition, since it is literally the
/// same basis set, not a B3LYP-3c-specific modification).
const B3LYP_3C_BASIS: &str = "def2-msvp-pbeh3c";

fn is_b3lyp_3c_functional(name: &str) -> bool {
    let normalized = name
        .chars()
        .filter(|character| character.is_ascii_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect::<String>();
    normalized == "b3lyp3c"
}

/// Expands `B3LYP-3c` into its full published recipe, the same way the
/// other `apply_*_composite_defaults` functions do for B97-3c/r2SCAN-3c/
/// PBEh-3c.
///
/// B3LYP-3c (Pracht, Grant and Grimme, J. Chem. Theory Comput. 16, 7044–7060
/// (2020), <https://doi.org/10.1021/acs.jctc.0c00877>, introduced in an IR-spectra
/// benchmark study) is "a standard self-consistent B3LYP-D3(BJ)^ATM-gCP/
/// def2-mSVP calculation": *unmodified* B3LYP (unlike PBEh-3c, whose PBE
/// exchange-correlation is itself reparametrized), paired with:
///
/// 1. the same def2-mSVP basis PBEh-3c uses;
/// 2. D3(BJ) dispersion using B3LYP's own *standard*, unmodified damping
///    parameters (Grimme et al. 2011's `a1=0.3981, a2=4.4211, s8=1.9889`,
///    mirrored under the `b3lyp3c` key in the D3 parameter table so this
///    composite has its own entry, exactly as B97-3c/r2SCAN-3c/PBEh-3c do)
///    plus the Axilrod-Teller-Muto three-body term;
/// 3. a *generic* geometric-counterpoise correction for the def2-SV(P)
///    basis at the DFT level (Turbomole's `$gcp dft/sv(p)` keyword) --
///    unlike PBEh-3c's own specially fit, short-range-damped gCP, this is
///    the ordinary, undamped gCP fit already present in
///    `src/dispersion/gcp/parameters.rs` under basis key `sv_p`.
fn apply_b3lyp_3c_composite_defaults(cli: &mut Cli) -> Result<()> {
    if !cli
        .functional
        .as_deref()
        .is_some_and(is_b3lyp_3c_functional)
    {
        return Ok(());
    }
    if !matches!(cli.method, MethodChoice::Rks | MethodChoice::Uks) {
        bail!(
            "B3LYP-3c is a Kohn-Sham hybrid-GGA composite method; request it as \
             `--method rks --functional b3lyp-3c` (closed shell) or \
             `--method uks --functional b3lyp-3c` (open shell)"
        );
    }

    if cli.basis.is_none() && cli.basis_by_atom.is_none() {
        cli.basis = Some(B3LYP_3C_BASIS.to_string());
    }
    if cli.dispersion.is_none() {
        cli.dispersion = Some("d3bj".to_string());
    }
    cli.d3_atm = true;
    if cli.gcp.is_none() {
        cli.gcp = Some("b3lyp/sv(p)".to_string());
    }
    Ok(())
}

/// Basis set HF-3c is parametrized for, shipped in `basis/`.
const HF_3C_BASIS: &str = "minix";

/// Expands `HF-3c` into its full published recipe, the same way the
/// `apply_*_composite_defaults` functions do for the DFT-based composites.
///
/// HF-3c (Sure, Grimme, J. Comput. Chem. 2013, doi:10.1002/jcc.23317) is
/// plain Hartree-Fock, not a DFT method, so unlike every other composite
/// in this project it is selected via `--method hf-3c` (see [`Cli::hf3c`]
/// and `parse_method`) rather than `--functional`. Its own Eq. 1 defines:
///
/// ```text
///   E_tot^HF-3c = E_tot^HF/MINIX + E_disp^D3(BJ) + E_BSSE^gCP + E_SRB
/// ```
///
/// 1. the MINIX basis (Table 1 of the paper: MINIS for H-He/B-Ne,
///    MINIS+1(p) for Li-Be/Na-Mg, MINIS+1(d) for Al-Ar, SV for K-Zn, SVP
///    for Ga-Kr, def2-SV(P)+ECP for Rb-Xe -- the last row is out of scope
///    here, matching this project's existing all-electron-only, no-ECP
///    policy and Psi4's own MINIX file, which this basis was imported
///    from);
/// 2. D3(BJ) dispersion with HF-3c's own refitted parameters (`a1=0.4171,
///    a2=2.9149, s8=0.8777`, already present under the `hf3c` key in the D3
///    parameter table) -- *without* the Axilrod-Teller-Muto three-body
///    term, unlike the later "3c" methods: Eq. 1 has no such term, and
///    HF-3c predates the ATM-by-default convention PBEh-3c introduced;
/// 3. the geometrical counterpoise (gCP) correction fitted for HF/MINIX,
///    *combined* with a short-range-bond (SRB) correction for
///    electronegative-element bond lengths (Eq. 3-4 of the paper) -- both
///    already present in `src/dispersion/gcp/parameters.rs` under
///    `Method::Hf3c` (the `hf3c_base` flag there enables the SRB term with
///    HF-3c's own `s=0.03, gamma=0.7`).
fn apply_hf3c_composite_defaults(cli: &mut Cli) -> Result<()> {
    if !cli.hf3c {
        return Ok(());
    }
    if !matches!(cli.method, MethodChoice::Hf) {
        bail!(
            "HF-3c is a Hartree-Fock composite method; request it as `--method hf-3c` \
             (RHF/UHF/ROHF are chosen automatically from charge and multiplicity, exactly \
             like plain `--method hf`)"
        );
    }

    if cli.basis.is_none() && cli.basis_by_atom.is_none() {
        cli.basis = Some(HF_3C_BASIS.to_string());
    }
    if cli.dispersion.is_none() {
        cli.dispersion = Some("d3bj".to_string());
    }
    if cli.gcp.is_none() {
        cli.gcp = Some("hf3c".to_string());
    }
    Ok(())
}

fn print_total_run_time(total_milliseconds: u128) {
    const MILLISECONDS_PER_SECOND: u128 = 1_000;
    const SECONDS_PER_MINUTE: u128 = 60;
    const MINUTES_PER_HOUR: u128 = 60;
    const HOURS_PER_DAY: u128 = 24;

    let milliseconds = total_milliseconds % MILLISECONDS_PER_SECOND;
    let total_seconds = total_milliseconds / MILLISECONDS_PER_SECOND;
    let seconds = total_seconds % SECONDS_PER_MINUTE;
    let total_minutes = total_seconds / SECONDS_PER_MINUTE;
    let minutes = total_minutes % MINUTES_PER_HOUR;
    let total_hours = total_minutes / MINUTES_PER_HOUR;
    let hours = total_hours % HOURS_PER_DAY;
    let days = total_hours / HOURS_PER_DAY;
    println!();
    println!(
        "Total run time (s): {:.3}",
        total_milliseconds as f64 / MILLISECONDS_PER_SECOND as f64
    );
    println!(
        "Total run time (days:hours:minutes:s): {days}:{hours:02}:{minutes:02}:{seconds:02}.{milliseconds:03}"
    );
}

fn run(mut cli: Cli) -> Result<()> {
    let request = cli.calculation_request();
    configure_resource_limits(&cli);
    print_run_resources(&cli);

    if cli.nao.species_dir.is_some() {
        return cli::nao::run(&cli);
    }
    if cli.qmmm.task.is_some() {
        return cli::qmmm::run(&cli);
    }
    // `todo = counterpoise`: the complex and every fragment in the complex and
    // in its own basis, each through this same function.
    if cli.counterpoise.is_some() {
        let xyz = cli_xyz_text(&cli)?;
        return cli::counterpoise::run(&cli, &xyz, run);
    }
    if let Ok(xyz) = cli_xyz_text(&cli) {
        cli::ghost_atom_checks::refuse_unsupported(&cli, &xyz)?;
    }
    // CASSCF has no nuclear gradient: every geometry workflow below would run
    // on the reference method and return before CASSCF, silently.
    let geometry_tasks = cli::casscf::geometry_tasks_with_casscf(&cli);
    if !geometry_tasks.is_empty() {
        bail!(
            "CASSCF has no nuclear gradient yet, so `{}` cannot be combined with method = HF CASSCF[..]: the task would run on \
             the HF reference and CASSCF would never be reached. Run CASSCF at a fixed geometry (optimised separately), \
             or remove the geometry task.",
            geometry_tasks.join(", ")
        );
    }

    if cli.opt_poormans_neb || cli.rda || (cli.opt_ts_with_rda && (cli.method != MethodChoice::Xtb)) {
        return run_rda_neb_cli(&cli);
    }
    if cli.opt_ts {
        return run_ts_cli(&cli);
    }
    if cli.opt_irc {
        return run_irc_cli(&cli);
    }
    // Each photochemistry driver owns its geometry workflow and report.
    if cli.emission || cli.opt_meci || cli.bse_crossing.is_some() {
        let xyz = cli_xyz_text(&cli)?;
        let mut mol = Molecule::try_new(&xyz)?
            .name(cli_geometry_name(&cli))
            .charge(cli.charge)
            .multi(cli.multiplicity);
        mol = apply_cli_ao_basis(mol, &cli)?;
        print_basis_summary(&mol, &cli);
        let _grid = behemoth::correlation::dft::TrajectoryGridFreeze::for_calculation();
        if cli.bse_crossing.is_some() {
            return cli::gw_geometry::crossing::run(&mol, &cli);
        }
        return if cli.emission {
            cli::photochemistry_driver::run_emission(&mut mol, &cli)
        } else {
            cli::photochemistry_driver::run_meci(&mut mol, &cli)
        };
    }
    if cli.uses_endpoint_geometries() {
        return Err(anyhow::anyhow!(
            "{} is parsed and validated, but the RDA/poor-man's-NEB CLI driver is not wired yet; use the optimizer_examples binaries for now",
            cli.optimizer_task_label()
        ));
    }
    if cli.has_new_optimizer_task() {
        return Err(anyhow::anyhow!(
            "{} is parsed and validated, but this optimizer CLI driver is not wired yet; use the optimizer_examples binaries for now",
            cli.optimizer_task_label()
        ));
    }

    let xyz = cli_xyz_text(&cli)?;
    let mut mol = Molecule::try_new(&xyz)?
        .name(cli_geometry_name(&cli))
        .charge(cli.charge)
        .multi(cli.multiplicity);

    mol = apply_cli_ao_basis(mol, &cli)?;
    cli::embedding::prepare(&mut mol, &cli)?;

    records::molecule(&mol, (cli.two_electron == TwoElectronChoice::Rijk).then_some(cli.jk_basis.as_str()));
    print_basis_summary(&mol, &cli);
    behemoth::utils::ghost_atoms::print_ghost_summary(&mol);


    // The continuum SCF driver computes G_0 only. TDDFT derivatives use
    // their own self-consistent field and solvent response at each geometry.
    if cli.adiabatic.is_some() {
        return cli::adiabatic::run(&mut mol, &cli);
    }
    if cli.solvation.enabled && !cli.exact_response.enabled {
        return cli::solvation::run(&cli, &mut mol);
    }

    if cli.conformer_search {
        return run_conformer_search_cli(&mol, &cli);
    }
    if cli.opt && request.method.requires_ao_basis() {
        // An Opt + Freq continuation must retain the original transition
        // density even if the tracked state's energy ordering has changed.
        if (cli.hessian || cli.freq) && cli.exact_response.enabled && cli.exact_response.follow_root {
            cli.exact_response.options.root_following = Some(
                behemoth::hamiltonian::tddft::root_following::RootFollowing::shared(),
            );
        }
        run_ao_minimum_optimization(&mut mol, &cli)?;
        cli.opt = false;
        // Opt Grad already prints the optimizer's cached final gradient.
        cli.gradient = false;
        if !cli.hessian && !cli.freq && cli.moldyn.is_none() {
            return Ok(());
        }
    }
    if cli.scan {
        if !request.method.requires_ao_basis() {
            bail!("the wired scan frontend currently targets HF, MP2/RI-MP2, RKS, and UKS");
        }
        return cli::run_ao_scan(&mol, &cli);
    }
    if cli.moldyn.is_some() && (request.method.requires_ao_basis() || cli.method == MethodChoice::Tasi) {
        if cli.opt && cli.method == MethodChoice::Tasi {
            // TASI's optimizer updates its local molecule; use its combined
            // Opt/MD path below so the optimized coordinates are retained.
            return run_tasi(&mut mol, &cli);
        }
        let cfg = md_config(&cli)?;
        let ensemble_label = match cfg.ensemble {
            MdEnsemble::Nve => "NVE",
            MdEnsemble::Nvt => "NVT",
        };
        println!("Molecular dynamics ({ensemble_label})");
        let (method_label, result) = run_ao_moldyn(&mut mol, &cli, cfg)?;
        records::dynamics(&result);
        println!("  method     : {method_label}");
        println!("  steps      : {}", result.steps);
        println!("  trajectory : {}", result.trajectory_path);
        return Ok(());
    }

    // Start after optimization and MD dispatch. A frequency calculation
    // plans at its own reference geometry, before either displacement or
    // the first IR dipole. Each counterpoise child also enters separately.
    let _grid = if cli.gw.bse && (cli.freq || cli.hessian) {
        behemoth::correlation::dft::TrajectoryGridFreeze::engage()
    } else {
        behemoth::correlation::dft::TrajectoryGridFreeze::for_calculation()
    };
    if cli.gw.bse && (cli.hessian || cli.freq) {
        let (label, mut objective) = build_ao_optimizer_objective(mol.clone(), &cli)?;
        let x = objective.x0();
        let mut gradient = vec![0.0; x.len()];
        let energy = objective.energy_gradient(&x, &mut gradient)?;
        if cli.gradient {
            cli::cartesian::print_gradient(&cli, energy, &gradient)?;
        }
        return cli::cartesian::hessian(&mol, &cli, &label, energy, &mut objective);
    }

    // `todo = gradient` on a GW-family method line is the gradient of that
    // surface (GW charged state, BSE excited state, dRPA ground state).
    if cli.gradient && !cli.hessian && !cli.freq && cli::gw_geometry::requested(&cli) {
        return cli::gw_geometry::run_gradient(&mut mol, &cli);
    }
    // Excited-state derivatives share one central energy, gradient and
    // reference transition density across Grad + Hessian + Freq.
    // CC2, ADC(2) and EOM-CCSD handle combined requests in their own drivers.
    if cli.method.requires_ao_basis() && cli.gradient && (cli.hessian || cli.freq)
        && !cli.exact_response.enabled
        && !matches!(cli.method, MethodChoice::Cc2 | MethodChoice::RiCc2 | MethodChoice::Adc2 { .. } | MethodChoice::EomCcsd | MethodChoice::RiEomCcsd | MethodChoice::EomCcsdStar)
    {
        let mut gradient_cli = cli.clone();
        gradient_cli.hessian = false;
        gradient_cli.freq = false;
        execute_calculation(&gradient_cli.calculation_request(), &mut CliCalculationExecutor {
            molecule: &mut mol, cli: &gradient_cli,
        })?;
        cli.gradient = false;
    }
    execute_calculation(
        &cli.calculation_request(),
        &mut CliCalculationExecutor {
            molecule: &mut mol,
            cli: &cli,
        },
    )
}

struct CliCalculationExecutor<'a> {
    molecule: &'a mut Molecule,
    cli: &'a Cli,
}

impl CalculationExecutor for CliCalculationExecutor<'_> {
    type Output = ();
    type Error = anyhow::Error;

    fn run_xtb(&mut self) -> Result<()> {
        run_xtb(self.molecule, self.cli)
    }

    fn run_tasi(&mut self) -> Result<()> {
        run_tasi(self.molecule, self.cli)
    }

    fn run_hf(&mut self) -> Result<()> {
        run_hf(self.molecule, self.cli, requested_spin_pol(self.cli))
    }

    fn run_uhf(&mut self) -> Result<()> {
        run_hf(self.molecule, self.cli, HfSpinPol::Uhf)
    }

    fn run_rohf(&mut self) -> Result<()> {
        run_hf(self.molecule, self.cli, HfSpinPol::Rohf)
    }

    fn run_mp2(&mut self) -> Result<()> {
        run_mp2(self.molecule, self.cli)
    }

    fn run_pccd(&mut self) -> Result<()> {
        run_pccd(self.molecule, self.cli)
    }

    fn run_eom_ccsd(&mut self) -> Result<()> {
        cli::eom::run(self.molecule, self.cli)
    }
    /// ADC(2) shares the spin, root and geometry controls with CC2.
    /// The chosen model is retained through every displaced evaluation.
    fn run_adc2(&mut self) -> Result<()> {
        cli::cc2::run(self.molecule, self.cli)
    }

    fn run_cc2(&mut self) -> Result<()> {
        cli::cc2::run(self.molecule, self.cli)
    }

    fn run_ccsd(&mut self) -> Result<()> {
        run_ccsd(self.molecule, self.cli)
    }

    fn run_uccsd(&mut self) -> Result<()> {
        run_uccsd(self.molecule, self.cli)
    }

    fn run_ump2(&mut self) -> Result<()> {
        cli::pt2::run_unrestricted(self.molecule, self.cli)
    }

    fn run_ri_ump2(&mut self) -> Result<()> {
        cli::pt2::run_unrestricted(self.molecule, self.cli)
    }

    fn run_unoslgpt2(&mut self) -> Result<()> {
        run_unoslgpt2(self.molecule, self.cli)
    }

    fn run_ri_mp2(&mut self) -> Result<()> {
        run_ri_mp2(self.molecule, self.cli)
    }

    fn run_rks(&mut self) -> Result<()> {
        run_kohn_sham(self.molecule, self.cli, false)
    }

    fn run_uks(&mut self) -> Result<()> {
        run_kohn_sham(self.molecule, self.cli, true)
    }

    fn run_lowspin_roks(&mut self) -> Result<()> {
        run_lowspin_roks(self.molecule, self.cli)
    }

    fn run_lowspin_rohf(&mut self) -> Result<()> {
        run_lowspin_rohf(self.molecule, self.cli)
    }
}

/// Load atom-specific orbital/ECP pairs and report the explicit-electron model.
/// Chemical Z stays unchanged; Z minus the replaced core enters the Hamiltonian.
fn apply_cli_ao_basis(mut molecule: Molecule, cli: &Cli) -> Result<Molecule> {
    molecule.method.ecp_backend = cli.ecp_backend;
    molecule.method.elec_field = cli.electric_field;
    if !cli.method.requires_ao_basis() {
        return Ok(molecule);
    }
    let basis = cli
        .basis
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--basis is required for --method {}", cli.method.name()))?;
    molecule = if let Some(basis_by_atom) = &cli.basis_by_atom {
        molecule.basis_by_atom(basis_by_atom)?
    } else {
        molecule.basis(&basis.to_ascii_lowercase())
    };
    if molecule.has_ecp() {
        println!("Scalar ECP Hamiltonian ({})", molecule.method.ecp_backend.resolved()?.name());
        for (index, atom) in molecule.atom.iter().enumerate() {
            if let Some(ecp) = &atom.ecp {
                println!("  Atom {} {}: {}, {} core electrons replaced, ionic charge {}",
                    index + 1, atom.element, ecp.name, ecp.core_electrons,
                    atom.effective_nuclear_charge());
            }
        }
        println!("  Explicit electrons: {}", molecule.electron_count()?);
    }
    Ok(molecule)
}

fn print_report_heading(title: &str) {
    const RULE: &str =
        "============================================================================";
    println!();
    println!("{RULE}");
    println!("{title:^76}");
    println!("{RULE}");
    println!();
}

fn print_run_resources(cli: &Cli) {
    let cores = cli.nproc.unwrap_or_else(rayon::current_num_threads);
    let memory_mb = cli
        .max_memory_mb
        .unwrap_or_else(|| RhfOptions::default().max_memory_mb);
    println!("Run resources");
    println!("Compute cores: {cores}");
    println!("Memory limit:  {memory_mb} MiB");
    println!();
}

fn print_basis_summary(molecule: &Molecule, cli: &Cli) {
    println!();
    println!("Basis set summary");
    match cli.method {
        MethodChoice::Xtb => {
            println!("Orbital basis: method-internal xTB valence basis");
            return;
        }
        MethodChoice::Tasi => {
            println!("Orbital basis: sto-3g (method-internal TASI basis)");
            return;
        }
        _ => {}
    }

    let names = cli.basis_by_atom.clone().unwrap_or_else(|| {
        vec![
            cli.basis
                .clone()
                .unwrap_or_else(|| "unknown".to_string())
                .to_ascii_lowercase();
            molecule.atom.len()
        ]
    });
    print_atomwise_basis_table("Orbital basis", &names, molecule);

    if cli.two_electron == TwoElectronChoice::Rijk {
        print_encoded_auxiliary_basis("RI-JK J/K auxiliary basis", &cli.jk_basis, molecule);
    }
    if matches!(cli.method, MethodChoice::RiMp2 | MethodChoice::RiUmp2) {
        if let Some(auxiliary) = &cli.ri_mp2_auxiliary_basis {
            print_encoded_auxiliary_basis(
                if cli.method == MethodChoice::RiUmp2 { "RI-UMP2 correlation auxiliary basis" } else { "RI-MP2 correlation auxiliary basis" },
                auxiliary,
                molecule,
            );
        }
    }
}

fn print_encoded_auxiliary_basis(label: &str, encoded: &str, molecule: &Molecule) {
    let names = if let Some(atomwise) = encoded.strip_prefix("atomwise:") {
        atomwise.split('|').map(ToString::to_string).collect()
    } else {
        vec![encoded.to_string(); molecule.atom.len()]
    };
    print_atomwise_basis_table(label, &names, molecule);
}

fn print_atomwise_basis_table(label: &str, names: &[String], molecule: &Molecule) {
    if names.is_empty() {
        println!("{label}: none");
        return;
    }
    let uniform = names
        .windows(2)
        .all(|pair| pair[0].eq_ignore_ascii_case(&pair[1]));
    if uniform {
        let mut elements = molecule
            .atom
            .iter()
            .map(|atom| atom.element.clone())
            .collect::<Vec<_>>();
        elements.sort();
        elements.dedup();
        println!(
            "{label}: {} (all {} atoms; elements {})",
            names[0],
            molecule.atom.len(),
            elements.join(",")
        );
        return;
    }

    println!("{label} assignments:");
    println!("  {:<24} {:<10} Atom indices", "Basis", "Element");
    let mut groups: Vec<(String, String, Vec<usize>)> = Vec::new();
    for (atom_index, (atom, basis)) in molecule.atom.iter().zip(names.iter()).enumerate() {
        if let Some((_, _, indices)) = groups.iter_mut().find(|(known_basis, element, _)| {
            known_basis.eq_ignore_ascii_case(basis) && element == &atom.element
        }) {
            indices.push(atom_index + 1);
        } else {
            groups.push((basis.clone(), atom.element.clone(), vec![atom_index + 1]));
        }
    }
    for (basis, element, indices) in groups {
        println!(
            "  {:<24} {:<10} {}",
            basis,
            element,
            format_index_ranges(&indices)
        );
    }
}

fn format_index_ranges(indices: &[usize]) -> String {
    let mut ranges = Vec::new();
    let mut start = 0usize;
    while start < indices.len() {
        let first = indices[start];
        let mut end = start;
        while end + 1 < indices.len() && indices[end + 1] == indices[end] + 1 {
            end += 1;
        }
        if end == start {
            ranges.push(first.to_string());
        } else {
            ranges.push(format!("{}-{}", first, indices[end]));
        }
        start = end + 1;
    }
    ranges.join(",")
}

fn cli_xyz_text(cli: &Cli) -> Result<String> {
    if let Some(xyz) = &cli.xyz_inline {
        return Ok(xyz.clone());
    }
    fs::read_to_string(&cli.xyz_path)
        .with_context(|| format!("failed to read XYZ file {}", cli.xyz_path.display()))
}

fn cli_geometry_name(cli: &Cli) -> &str {
    cli.input_source
        .as_ref()
        .or(Some(&cli.xyz_path))
        .and_then(|path| path.file_stem())
        .and_then(|stem| stem.to_str())
        .unwrap_or("behemoth_cli")
}

/// Applies `--nproc` and `--memory` process-wide, before any calculation
/// starts. Both env vars and the process's own Rayon pool / BLAS thread
/// count are set here, since setting the env var alone after the process has
/// started does not reach an already-loaded threaded BLAS library.
fn configure_resource_limits(cli: &Cli) {
    if let Some(nproc) = cli.nproc {
        let nproc_string = nproc.to_string();
        for variable in [
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS",
            "RAYON_NUM_THREADS",
        ] {
            env::set_var(variable, &nproc_string);
        }
        // Best-effort: only the first configuration in a process can build
        // the global Rayon pool, but nothing else builds one before this call.
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(nproc)
            .build_global();
        behemoth::numeric::blas_threads::set_process_blas_threads(nproc as i32);
    }
    if let Some(max_memory_mb) = cli.max_memory_mb {
        env::set_var("BEHEMOTH_MAX_MEMORY_MB", max_memory_mb.to_string());
        // The environment variable alone came too late: defaults built while
        // the input was parsed (e.g. `UccsdOptions::default()`) had already
        // read and cached the 1024 MB fallback, so every kernel that plans
        // against the process-wide budget (RI-JK setup, GW, dRPA, ring series)
        // ignored `memory = ...`. Setting the budget overwrites that cache.
        if let Err(error) = behemoth::numeric::memory::set_max_memory_mb(max_memory_mb) {
            eprintln!("warning: memory = {max_memory_mb} was not applied: {error}");
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HfSpinPol {
    Rhf,
    Uhf,
    Rohf,
}

enum GeometryObjective {
    Xtb(XtbGfn1Objective),
    Ao(AoOptimizerObjective),
}

impl Objective for GeometryObjective {
    fn energy(&mut self, x: &[f64]) -> Result<f64> {
        match self {
            Self::Xtb(objective) => objective.energy(x),
            Self::Ao(objective) => objective.energy(x),
        }
    }

    fn gradient(&mut self, x: &[f64], gradient: &mut [f64]) -> Result<()> {
        match self {
            Self::Xtb(objective) => objective.gradient(x, gradient),
            Self::Ao(objective) => objective.gradient(x, gradient),
        }
    }

    fn energy_gradient(&mut self, x: &[f64], gradient: &mut [f64]) -> Result<f64> {
        match self {
            Self::Xtb(objective) => objective.energy_gradient(x, gradient),
            Self::Ao(objective) => objective.energy_gradient(x, gradient),
        }
    }
}

impl GeometryObjective {
    /// Atomic masses in input order for Eckart projection. The optimizer
    /// expects amu even though the objective returns Eh and Eh/bohr.
    fn masses_amu(&self) -> Vec<f64> {
        match self {
            Self::Xtb(objective) => objective.masses_amu(),
            Self::Ao(objective) => objective.masses_amu(),
        }
    }

    fn connectivity_model(
        &self,
    ) -> Result<behemoth::optimizer::internal_coords::ConnectivityModel> {
        match self {
            Self::Xtb(objective) => objective.connectivity_model(),
            Self::Ao(objective) => Ok(objective.connectivity_model()),
        }
    }
}

/// `--method hf` picks restricted Hartree-Fock unless the requested
/// multiplicity implies unpaired electrons, in which case it picks
/// unrestricted Hartree-Fock -- or restricted open-shell when a CASSCF
/// follows, which needs one set of spatial orbitals for both spins.
fn requested_spin_pol(cli: &Cli) -> HfSpinPol {
    if cli.multiplicity > 1 && cli.casscf.enabled {
        HfSpinPol::Rohf
    } else if cli.multiplicity > 1 {
        HfSpinPol::Uhf
    } else {
        HfSpinPol::Rhf
    }
}

pub(crate) fn rhf_options_from_cli(cli: &Cli) -> RhfOptions {
    let two_electron_mode = match cli.two_electron {
        TwoElectronChoice::Exact => HartreeFockTwoElectronMode::Exact,
        TwoElectronChoice::Rijk => HartreeFockTwoElectronMode::Rijk(rijk_options_from_cli(cli)),
    };
    let mut options = RhfOptions {
        scf_direct_minimisation_fallback: !cli.no_scf_fallback,
        scf_stall: cli.scf_stall.clone(),
        minus_one_electron_guess: cli.minus_1electron_guess,
        minus_one_electron_guess_basis: cli
            .minus_1electron_guess_basis
            .clone()
            .unwrap_or_else(|| MINUS_ONE_ELECTRON_GUESS_BASIS.to_string()),
        max_memory_mb: cli
            .max_memory_mb
            .unwrap_or_else(|| RhfOptions::default().max_memory_mb),
        basis_representation: RhfBasisRepresentation::Spherical,
        eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
        two_electron_mode,
        use_integral_direct_fock: cli.direct_scf,
        rijk_start_for_direct: !cli.direct_scf_plain,
        kalman_diis: cli.kalman_diis.clone(),
        verbosity: cli.verbosity.max(1),
        ..RhfOptions::default()
    };
    apply_ab_initio_scf_overrides(
        &cli.ab_initio_scf,
        &mut options.max_iterations,
        &mut options.energy_tolerance,
        &mut options.density_tolerance,
        &mut options.orbital_gradient_tolerance,
        &mut options.density_damping,
        &mut options.diis_subspace,
        &mut options.scf_accelerator,
    );
    apply_ab_initio_scf_convergence_overrides(
        &cli.ab_initio_scf,
        &mut options.initial_guess,
        &mut options.level_shift,
    );
    if let Some(value) = cli.ab_initio_scf.uhf_stability {
        options.uhf_stability_analysis = value;
    }
    if let Some(value) = cli.ab_initio_scf.uhf_guess_mix {
        options.uhf_guess_mix = value;
    }
    options
}

fn apply_ab_initio_scf_overrides(
    overrides: &AbInitioScfOverrides,
    max_iterations: &mut usize,
    energy_tolerance: &mut f64,
    density_tolerance: &mut f64,
    orbital_gradient_tolerance: &mut f64,
    density_damping: &mut f64,
    diis_subspace: &mut usize,
    accelerator: &mut ScfAcceleratorKind,
) {
    // A named tier supplies the whole consistent threshold set first, so that
    // an individual threshold flag below still wins over it.
    if let Some(tier) = overrides.convergence_tier {
        let thresholds = tier.thresholds();
        *max_iterations = thresholds.max_iterations;
        *energy_tolerance = thresholds.energy_tolerance;
        *density_tolerance = thresholds.density_tolerance;
        *orbital_gradient_tolerance = thresholds.orbital_gradient_tolerance;
    }
    if let Some(value) = overrides.orbital_gradient_tolerance {
        *orbital_gradient_tolerance = value;
    }
    // The initial guess and level shift arrive through
    // `apply_ab_initio_scf_convergence_overrides`.

    if let Some(value) = overrides.max_iterations {
        *max_iterations = value;
    }
    if let Some(value) = overrides.energy_tolerance {
        *energy_tolerance = value;
    }
    if let Some(value) = overrides.density_tolerance {
        *density_tolerance = value;
    }
    if let Some(value) = overrides.density_damping {
        *density_damping = value;
    }
    if let Some(value) = overrides.diis_subspace {
        *diis_subspace = value;
    }
    if let Some(mixer) = overrides.mixer {
        *accelerator = match mixer {
            ScfMixer::Diis => ScfAcceleratorKind::AdaptiveDiis,
            ScfMixer::Broyden => ScfAcceleratorKind::Broyden,
        };
    }
}

/// Applies the initial-guess, level-shift, and orbital-gradient overrides.
///
/// These are kept separate from [`apply_ab_initio_scf_overrides`] so that the
/// existing call sites, which thread individual fields, do not all have to
/// grow three more arguments.
fn apply_ab_initio_scf_convergence_overrides(
    overrides: &AbInitioScfOverrides,
    initial_guess: &mut RhfInitialGuess,
    level_shift: &mut f64,
) {
    if let Some(value) = overrides.initial_guess {
        *initial_guess = value;
    }
    if let Some(value) = overrides.level_shift {
        *level_shift = value;
    }
}

/// Applies `--roks-*` CLI overrides onto a base [`RoksSolverOptions`],
/// leaving every unset field at whichever default the caller already put
/// there. Mirrors [`apply_ab_initio_scf_overrides`]'s override-merge shape.
fn apply_lowspin_roks_overrides(
    overrides: &cli::LowspinRoksOverrides,
    options: &mut behemoth::correlation::dft::lowspin_roks::RoksSolverOptions,
) {
    if let Some(value) = overrides.max_iterations {
        options.sgm.max_iterations = value;
        options.gfdiis.max_iterations = value;
        options.bfgs.max_iterations = value;
    }
    if let Some(value) = overrides.gradient_tolerance {
        options.sgm.gradient_tolerance = value;
        options.gfdiis.gradient_tolerance = value;
        options.bfgs.gradient_tolerance = value;
    }
    if let Some(value) = overrides.square_gradient_tolerance {
        options.sgm.square_gradient_tolerance = value;
        options.gfdiis.square_gradient_tolerance = value;
    }
    if let Some(value) = overrides.sgm_finite_difference_step {
        options.sgm.finite_difference_step = value;
    }
    if let Some(value) = overrides.sgm_initial_trust_radius {
        options.sgm.initial_trust_radius = value;
    }
    if let Some(value) = overrides.sgm_max_trust_radius {
        options.sgm.max_trust_radius = value;
    }
    if let Some(value) = overrides.sgm_min_trust_radius {
        options.sgm.min_trust_radius = value;
    }
    if let Some(value) = overrides.gfdiis_diis_history {
        options.gfdiis.diis_history = value;
    }
    if let Some(value) = overrides.gfdiis_level_shift_closed_open {
        options.gfdiis.level_shift_closed_open = value;
    }
    if let Some(value) = overrides.gfdiis_level_shift_open_virtual {
        options.gfdiis.level_shift_open_virtual = value;
    }
    if let Some(value) = overrides.gfdiis_level_shift_open_open {
        options.gfdiis.level_shift_open_open = value;
    }
    if let Some(value) = overrides.gfdiis_shift_removal_gradient_threshold {
        options.gfdiis.shift_removal_gradient_threshold = value;
    }
    if let Some(value) = overrides.gfdiis_state_tracking {
        options.gfdiis.state_tracking = value;
    }
    if let Some(value) = overrides.bfgs_initial_trust_radius {
        options.bfgs.initial_trust_radius = value;
    }
    if let Some(value) = overrides.bfgs_max_trust_radius {
        options.bfgs.max_trust_radius = value;
    }
    if let Some(value) = overrides.bfgs_min_trust_radius {
        options.bfgs.min_trust_radius = value;
    }
    if let Some(value) = overrides.bfgs_sufficient_decrease {
        options.bfgs.sufficient_decrease = value;
    }
    if let Some(value) = overrides.bfgs_curvature_floor {
        options.bfgs.curvature_floor = value;
    }
    if let Some(value) = overrides.bfgs_minimum_occupied_subspace_overlap {
        options.bfgs.minimum_occupied_subspace_overlap = value;
    }
}

fn rijk_options_from_cli(cli: &Cli) -> RiJkOptions {
    RiJkOptions {
        auxiliary_basis_name: cli.jk_basis.clone(),
    }
}

pub(crate) fn dft_two_electron_mode_from_cli(cli: &Cli) -> DftTwoElectronMode {
    match cli.two_electron {
        TwoElectronChoice::Exact => DftTwoElectronMode::Exact,
        TwoElectronChoice::Rijk => DftTwoElectronMode::Rijk(rijk_options_from_cli(cli)),
    }
}

/// D4's charge/CN-model parameters (`ga`, `gc`, `wf`) for a given functional.
/// These are independent of the damping parameters looked up from
/// `functional_parameters.json` — most functionals use D4's own defaults,
/// but r2SCAN-3c overrides `ga`/`gc` (confirmed against both dftd4's
/// `parameters.toml`, which only carries damping, and Psi4's own r2scan-3c
/// preset, which carries the model parameters separately).
fn d4_model_parameters_for_functional(functional: &str) -> D4ModelParameters {
    let normalized = functional
        .chars()
        .filter(|character| character.is_ascii_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect::<String>();
    if normalized == "r2scan3c" {
        D4ModelParameters {
            ga: 2.0,
            gc: 1.0,
            wf: 6.0,
        }
    } else {
        D4ModelParameters::default()
    }
}

fn dft_corrections_from_cli(cli: &Cli, molecule: &Molecule) -> Result<MolecularCorrectionOptions> {
    let functional = cli
        .functional
        .as_deref()
        .expect("DFT functional presence is validated by the CLI");
    // Complete named recipes already specify their dispersion. Reject an
    // additional input before a generic lookup can select different damping.
    if let Some(recipe) = behemoth::correlation::dft::range_separated_methods::resolve(functional) {
        use behemoth::correlation::dft::range_separated_methods::Correction;
        if recipe.correction != Correction::None || recipe.keyword.ends_with("-v") {
            anyhow::ensure!(cli.dispersion.is_none(),
                "{} already defines its dispersion; remove the separate dispersion request", recipe.keyword);
        }
        if matches!(recipe.correction, Correction::D3Zero | Correction::D3Bj) {
            anyhow::ensure!(!cli.d3_atm, "{} defines two-body D3 without ATM", recipe.keyword);
        }
    }
    let mut result = molecular_corrections_for(cli, molecule, functional)?;
    if let Some(recipe) = behemoth::correlation::dft::range_separated_methods::resolve(functional) {
        recipe.apply_corrections(&mut result)?;
    }
    Ok(result)
}

/// Same molecular-correction assembly [`dft_corrections_from_cli`] uses for
/// RKS/UKS, but for HF-3c, which has no `--functional` at all (plain HF is
/// not parametrized by an XC functional) -- `functional` here is the
/// pseudo-functional name `"hf3c"` used purely to look up D3/gCP
/// parameters, not an actual exchange-correlation choice.
fn hf_corrections_from_cli(cli: &Cli, molecule: &Molecule) -> Result<MolecularCorrectionOptions> {
    molecular_corrections_for(cli, molecule, "hf3c")
}

fn molecular_corrections_for(
    cli: &Cli,
    molecule: &Molecule,
    functional: &str,
) -> Result<MolecularCorrectionOptions> {
    let dispersion_is_d4 = cli.dispersion.as_deref().is_some_and(|label| {
        matches!(
            label.trim().to_ascii_lowercase().as_str(),
            "d4" | "d4bj" | "d4-bj" | "d4eeqatm" | "d4-eeq-atm"
        )
    });
    let d3 = if dispersion_is_d4 {
        None
    } else {
        cli.dispersion
            .as_deref()
            .map(|label| -> Result<D3Config> {
                let damping = D3Damping::parse(label)?;
                let config = D3Config::new(functional, damping).with_three_body(cli.d3_atm);
                config.validate()?;
                Ok(config)
            })
            .transpose()?
    };
    let d4 = if dispersion_is_d4 {
        let config = D4Config::new(functional)
            .with_three_body(cli.d3_atm)
            .with_model_parameters(d4_model_parameters_for_functional(functional));
        config.validate()?;
        Some(config)
    } else {
        None
    };

    let gcp = cli
        .gcp
        .as_deref()
        .map(|request| -> Result<GcpConfig> {
            let normalized = request.trim().to_ascii_lowercase();
            let config = if normalized == "auto" {
                let basis = cli
                    .basis
                    .as_deref()
                    .context("gCP auto selection requires one orbital basis")?;
                if cli.basis_by_atom.as_ref().is_some_and(|names| {
                    names
                        .first()
                        .is_some_and(|first| names.iter().any(|name| name != first))
                }) {
                    bail!("gCP auto selection requires one uniform orbital basis, not mixed atom-wise bases");
                }
                GcpConfig::new(gcp_level_for_functional(functional)?, basis)
            } else if let Some((method, basis)) = request.split_once('/') {
                GcpConfig::new(method, basis)
            } else {
                GcpConfig::new(request, "")
            };
            let atomic_numbers = molecule
                .atom
                .iter()
                .map(|atom| atom.nproton as usize)
                .collect::<Vec<_>>();
            config.validate_for_atomic_numbers(&atomic_numbers)?;
            Ok(config)
        })
        .transpose()?;
    Ok(MolecularCorrectionOptions { d3, d4, gcp, chg:false })
}

fn gcp_level_for_functional(functional: &str) -> Result<&'static str> {
    let normalized = functional
        .chars()
        .filter(|character| character.is_ascii_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect::<String>();
    match normalized.as_str() {
        "b3lyp" => return Ok("b3lyp"),
        "blyp" => return Ok("blyp"),
        "tpss" => return Ok("tpss"),
        "pw6b95" => return Ok("pw6b95"),
        "pbeh3c" => return Ok("pbeh3c"),
        "hse3c" => return Ok("hse3c"),
        "r2scan3c" => return Ok("r2scan3c"),
        "b3pbe3c" => return Ok("b3pbe3c"),
        // B97-3c carries no actual gCP term (see Table I of the B97-3c
        // paper: gCP "No"); this level exists purely to deliver its SRB
        // short-range basis correction, which shares the gCP module's
        // pairwise machinery.
        "b973c" => return Ok("b973c"),
        "hf3c" => return Ok("hf3c"),
        _ => {}
    }

    #[cfg(feature = "libxc")]
    {
        use behemoth::correlation::dft::functionals::{
            libxc_semilocal_family, LibxcSemilocalFamily,
        };
        let spec = named_libxc_method(functional)
            .or_else(|| functional.strip_prefix("libxc:"))
            .unwrap_or(functional);
        return match libxc_semilocal_family(spec)? {
            LibxcSemilocalFamily::HybridGga | LibxcSemilocalFamily::HybridMgga => Ok("hybrid"),
            LibxcSemilocalFamily::Lda | LibxcSemilocalFamily::Gga | LibxcSemilocalFamily::Mgga => {
                Ok("gga")
            }
        };
    }
    #[cfg(not(feature = "libxc"))]
    {
        let _ = normalized;
        Ok("gga")
    }
}

fn print_atomic_gradient(title: &str, gradient: &[[f64; 3]]) {
    records::gradient(None, gradient);
    println!("{title}");
    println!("Units: Hartree/bohr");
    for (atom_index, [gx, gy, gz]) in gradient.iter().enumerate() {
        println!(
            "  atom {:>4}   {gx:>16.10}  {gy:>16.10}  {gz:>16.10}",
            atom_index + 1
        );
    }
}

/// Prints the exact ab-initio electric dipole moment (a.u. and Debye) from a
/// converged alpha/beta density pair, shared by every ab-initio method.
fn print_dipole_moment(
    mol: &mut Molecule,
    basis: RhfBasisRepresentation,
    alpha_density: &Array2<f64>,
    beta_density: &Array2<f64>,
) -> Result<()> {
    let dipole = ab_initio_dipole_moment(mol, basis, alpha_density, beta_density)?;
    records::collect(|out| {
        out.insert("dipole_au".into(), serde_json::json!(dipole.mu_total));
    });
    println!();
    println!("Electric dipole moment");
    println!(
        "Atomic units:  x={:>12.8}  y={:>12.8}  z={:>12.8}",
        dipole.mu_total[0], dipole.mu_total[1], dipole.mu_total[2]
    );
    println!(
        "Debye:         x={:>12.6}  y={:>12.6}  z={:>12.6}",
        dipole.mu_total_debye[0], dipole.mu_total_debye[1], dipole.mu_total_debye[2]
    );
    println!("Magnitude:     {:>12.6} Debye", dipole.mu_total_norm_debye);
    Ok(())
}

/// Prints the dipole moment for a closed-shell (spin-summed) density, where
/// alpha and beta densities are each exactly half of the total.
fn print_closed_shell_dipole_moment(
    mol: &mut Molecule,
    basis: RhfBasisRepresentation,
    spin_summed_density: &Array2<f64>,
) -> Result<()> {
    let p_half = spin_summed_density * 0.5;
    print_dipole_moment(mol, basis, &p_half, &p_half)
}

/// Prints per-atom Tkatchenko-Scheffler polarizabilities/C6 coefficients
/// (Stohr partitioning) and the total polarizability, from a converged
/// alpha/beta density pair, shared by every ab-initio method. This is
/// essentially free after any SCF (no extra integrals, no extra SCF
/// cycles), so it is printed unconditionally alongside the dipole moment.
fn print_ts_dispersion(
    mol: &mut Molecule,
    basis: RhfBasisRepresentation,
    alpha_density: &Array2<f64>,
    beta_density: &Array2<f64>,
) -> Result<()> {
    // This is an automatic optional report after SCF, not an energy term.
    // A valence-only ECP density cannot use the all-electron TS reference
    // populations. Omit these estimates explicitly while keeping the valid
    // energy/dipole/transport result; the property API itself rejects ECPs.
    if mol.has_ecp() {
        println!("TS polarizability/C6: unavailable for ECP densities (core reconstruction required)");
        return Ok(());
    }
    let ts = ab_initio_ts_dispersion(mol, basis, alpha_density, beta_density)?;
    const BOHR_TO_ANGSTROM: f64 = 0.529_177_210_903;
    println!(
        "Total TS polarizability: {:.6} a0^3   {:.6} Ang^3",
        ts.alpha_total,
        ts.alpha_total * BOHR_TO_ANGSTROM.powi(3)
    );
    println!("TS atomic polarizabilities and C6 coefficients");
    println!(" Atom  Element      alpha (a0^3)      C6 (Eh*a0^6)");
    for (atom_index, atom) in mol.atom.iter().enumerate() {
        println!(
            "  {:>4} {:<3} {:>12.6} {:>14.6}",
            atom_index + 1,
            atom.element,
            ts.alpha_a[atom_index],
            ts.c6_a[atom_index]
        );
    }
    Ok(())
}

/// Same as [`print_ts_dispersion`], but for a closed-shell (spin-summed)
/// density, where alpha and beta densities are each exactly half of the
/// total.
fn print_closed_shell_ts_dispersion(
    mol: &mut Molecule,
    basis: RhfBasisRepresentation,
    spin_summed_density: &Array2<f64>,
) -> Result<()> {
    let p_half = spin_summed_density * 0.5;
    print_ts_dispersion(mol, basis, &p_half, &p_half)
}

/// Same as [`print_ts_dispersion`], but from xTB's own `PopulationAnalysisInput`
/// (its own minimal-valence AO basis, unrelated to the ab-initio
/// `RhfBasisRepresentation`/AODataFlat pipeline).
fn print_xtb_ts_dispersion(scf: &PopulationAnalysisInput) -> Result<()> {
    let ts = ts_dispersion_from_scf(scf)?;
    const BOHR_TO_ANGSTROM: f64 = 0.529_177_210_903;
    println!(
        "Total TS polarizability: {:.6} a0^3   {:.6} Ang^3",
        ts.alpha_total,
        ts.alpha_total * BOHR_TO_ANGSTROM.powi(3)
    );
    println!("TS atomic polarizabilities and C6 coefficients");
    println!(" Atom  Element      alpha (a0^3)      C6 (Eh*a0^6)");
    for (atom_index, label) in scf.atom_labels.iter().enumerate() {
        println!(
            "  {:>4} {:<3} {:>12.6} {:>14.6}",
            atom_index + 1,
            label,
            ts.alpha_a[atom_index],
            ts.c6_a[atom_index]
        );
    }
    Ok(())
}

/// Finite-difference step for every numerical Hessian below, matching the
/// established GFN1-xTB finite-difference Hessian's own step.
const NUMERICAL_HESSIAN_STEP_BOHR: f64 = 5.0e-3;

/// Builds a displaced copy of `mol` with new Cartesian coordinates (bohr),
/// keeping charge, multiplicity, basis, and every other setting unchanged.
fn displaced_molecule(mol: &Molecule, coords_bohr: &[f64]) -> Molecule {
    let mut displaced = mol.clone();
    for (atom_index, xyz) in displaced.xyz.iter_mut().enumerate() {
        let k = 3 * atom_index;
        *xyz = [coords_bohr[k], coords_bohr[k + 1], coords_bohr[k + 2]];
    }
    for (atom_index, atom) in displaced.atom.iter_mut().enumerate() {
        atom.coord = displaced.xyz[atom_index];
    }
    displaced
}

/// The Hessian assembly scheme the user asked for, in library terms.
fn hessian_assembly_from_cli(cli: &Cli) -> behemoth::normalmode::fd_hessian_coloured::HessianAssembly {
    use behemoth::normalmode::fd_hessian_coloured::HessianAssembly;
    const ANGSTROM_TO_BOHR: f64 = 1.0 / 0.529_177_210_903;
    match cli.hessian_method {
        HessianMethod::Auto | HessianMethod::Full => HessianAssembly::Dense,
        HessianMethod::Coloured => HessianAssembly::Coloured {
            cutoff_bohr: cli.hessian_cutoff_angstrom * ANGSTROM_TO_BOHR,
        },
    }
}

/// Computes a numerical (finite-difference-of-analytic-gradient) Hessian for
/// `mol` and, depending on `cli.hessian`/`cli.freq`, prints the Cartesian
/// Hessian, the normal-mode frequencies, and thermochemistry.
///
/// `gradient_fn` must reconverge the method from scratch at the displaced
/// geometry it is given (no restart is attempted between displacements,
/// exactly like the existing GFN1-xTB finite-difference Hessian) and return
/// the analytic Cartesian gradient in Hartree/bohr, one three-component entry
/// per atom in `mol`'s atom order.
///
/// `dipole_fn` must likewise reconverge the method from scratch at the
/// displaced geometry it is given and return the total (electronic +
/// nuclear) dipole moment in a.u.; it is only called when `cli.freq` is set,
/// to build IR intensities from a finite difference of the dipole along
/// each normal mode (mirroring the existing GFN1-xTB IR intensity scheme,
/// see [`behemoth::normalmode::ir_intensity::ir_intensities_fd`]).
fn run_numerical_hessian_and_frequencies<F, D>(
    mol: &Molecule,
    cli: &Cli,
    reference_energy: f64,
    mut gradient_fn: F,
    mut dipole_fn: D,
) -> Result<()>
where
    F: FnMut(&Molecule) -> Result<Vec<[f64; 3]>>,
    D: FnMut(&Molecule) -> Result<[f64; 3]>,
{
    if cli.hessian {
        println!(
            "Numerical Hessian from central differences of Cartesian gradients (step {NUMERICAL_HESSIAN_STEP_BOHR:.1e} bohr)"
        );
    }
    if cli.freq {
        println!();
        println!(
            "Note: these are numerical frequencies, from a central finite difference of the \
             analytical Cartesian gradient (step {NUMERICAL_HESSIAN_STEP_BOHR:.1e} bohr), not an \
             analytic Hessian."
        );
    }

    let coords_bohr: Vec<f64> = mol.xyz.iter().flat_map(|c| c.iter().copied()).collect();
    let mut flattened_gradient = |displaced_coords: &[f64]| -> Result<Vec<f64>> {
        let displaced = displaced_molecule(mol, displaced_coords);
        let gradient = gradient_fn(&displaced)?;
        if gradient.len() != mol.atom.len() {
            bail!(
                "gradient callback returned {} atoms, expected {}",
                gradient.len(),
                mol.atom.len()
            );
        }
        Ok(gradient.into_iter().flatten().collect())
    };
    let hessian = behemoth::normalmode::fd_hessian_coloured::assemble_numerical_hessian(
        &coords_bohr,
        NUMERICAL_HESSIAN_STEP_BOHR,
        cli.verbosity,
        hessian_assembly_from_cli(cli),
        &mut flattened_gradient,
    )?;

    report_hessian_and_frequencies(mol, cli, reference_energy, &hessian, Some(&mut dipole_fn))
}

/// Print Cartesian curvature (Eh/bohr²), projected harmonic frequencies
/// and thermal corrections to the supplied total energy (Eh). A separate
/// dipole callback is optional. Only methods with a consistent molecular
/// dipole can supply IR intensities. An optimizer may reuse its converged
/// Cartesian Hessian instead of evaluating another displacement stencil.
fn report_hessian_and_frequencies(
    mol: &Molecule,
    cli: &Cli,
    reference_energy: f64,
    hessian: &Array2<f64>,
    dipole_fn: Option<&mut dyn FnMut(&Molecule) -> Result<[f64; 3]>>,
) -> Result<()> {
    report_vibrations(mol, cli, reference_energy, hessian, dipole_fn, None)
}

/// Shared normal-mode and thermochemistry analysis. An analytical surface
/// supplies its relaxed dipole Jacobian (e bohr/bohr) from the same
/// response equations as its Hessian. Other surfaces may supply a callback
/// for evaluating dipoles at the two displaced geometries per mode.
fn report_vibrations(
    mol: &Molecule,
    cli: &Cli,
    reference_energy: f64,
    hessian: &Array2<f64>,
    dipole_fn: Option<&mut dyn FnMut(&Molecule) -> Result<[f64; 3]>>,
    jacobian: Option<&Array2<f64>>,
) -> Result<()> {
    records::ordinary(|out| {
        out.insert("hessian_kind".into(), serde_json::json!(
            if jacobian.is_some() { "analytical" } else { "numerical" }
        ));
    });
    records::collect(|out| {
        out.insert("energy_hartree".into(), serde_json::json!(reference_energy));
        let rows: Vec<_> = hessian.rows().into_iter().map(|row| row.to_vec()).collect();
        out.insert("hessian_hartree_per_bohr2".into(), serde_json::json!(rows));
    });
    if cli.hessian {
        let elements: Vec<String> = mol.atom.iter().map(|atom| atom.element.clone()).collect();
        let labels = coord_labels(&elements);
        let title = if mol.name.is_empty() && jacobian.is_some() {
            "Analytical Hessian"
        } else if mol.name.is_empty() {
            "Numerical Hessian"
        } else {
            &mol.name
        };
        print_hessian_matrix(title, hessian, &labels);
    }

    if cli.freq {
        let coords_bohr: Vec<f64> = mol.xyz.iter().flatten().copied().collect();
        let linear = detect_linear(&coords_bohr, 1.0e-6);
        let nm = normal_modes(&mol.mass, hessian, linear, &coords_bohr)?;
        if let Some(path) = &cli.save_modes {
            cli::archive_modes::save(path, mol, &nm)?;
        }
        let reduced_masses = reduced_masses_amu(&mol.mass, &nm.modes)?;
        let ir_intensities = if let Some(j) = jacobian {
            Some(behemoth::normalmode::ir_intensity::ir_intensities_analytic(&nm.modes, j)?)
        } else if let Some(dipole) = dipole_fn {
            Some(ir_intensities_fd(
                &coords_bohr,
                &nm.modes,
                DEFAULT_IR_FD_STEP_Q,
                |x| dipole(&displaced_molecule(mol, x)),
            )?)
        } else {
            println!("IR intensities unavailable for this surface (no relaxed dipole derivative).");
            None
        };
        if cli.exact_response.enabled
            || matches!(cli.method, MethodChoice::Cc2 | MethodChoice::RiCc2 | MethodChoice::Adc2 { .. } | MethodChoice::EomCcsd | MethodChoice::RiEomCcsd | MethodChoice::EomCcsdStar)
        {
            cli::excited_state_derivatives::print_state_frequencies(
                &mol.name,
                &nm.frequencies_au,
                linear,
                &reduced_masses,
                ir_intensities.as_deref(),
            )?;
        } else {
            print_frequencies(
                &mol.name,
                &nm.frequencies_au,
                linear,
                Some(&reduced_masses),
                ir_intensities.as_deref(),
            )?;
        }

        let freqs_cm1_all = behemoth::normalmode::thermofuncs::freqs_au_to_cm1(&nm.frequencies_au);
        records::collect(|out| {
            out.insert("vibrations".into(), serde_json::json!({
                "frequencies_cm1": freqs_cm1_all,
                "ir_intensities_km_mol": ir_intensities,
            }));
        });
        let imaginary_cutoff_cm1 = 5.0_f64;
        let imaginary_count = freqs_cm1_all
            .iter()
            .filter(|freq| **freq < -imaginary_cutoff_cm1)
            .count();
        if imaginary_count == 1 {
            println!(
                "Note: one imaginary frequency detected; treating as transition state for thermal properties."
            );
        } else if imaginary_count > 1 {
            println!(
                "Warning: {imaginary_count} imaginary frequencies detected; geometry may be \
                 incomplete. Interpret thermal properties with care."
            );
        }
        // Filtering the *converted* array by raw sign (`freq > 0.0`) is not
        // robust: a translation/rotation mode's floating-point Eckart
        // residual can land on either side of exactly zero from one run to
        // the next (it is numerical noise, not a real eigenvalue), so doing
        // that let a "leaked" TR mode randomly contribute a spurious ~kT to
        // every thermochemistry total depending on the sign of noise well
        // below any physical frequency. `positive_indices` instead comes
        // from `normal_modes_with_projection`'s own classification against
        // a deliberate ~0.01 cm^-1 tolerance, so it reliably excludes every
        // TR mode regardless of which side of zero its residual falls on.
        let freqs_cm1: Vec<f64> = nm
            .positive_indices
            .iter()
            .map(|&i| freqs_cm1_all[i])
            .collect();

        let brot = brot_from_coords(&mol.xyz, &mol.mass);
        let sigma = behemoth::normalmode::thermofuncs::symmetry_number_from_coords(&mol.xyz, &mol.mass);
        let mass_total: f64 = mol.mass.iter().sum();
        let temperature_kelvin = 298.15;
        let pressure_pascal = 101_325.0;
        let vibrational_cutoff_cm1 = 100.0;
        // Electronic levels of the input (`electronic_levels`), otherwise the ground level with the multiplicity.
        let thermo = if cli.electronic_levels.is_empty() {
            eval_thermo(
                &freqs_cm1,
                &brot,
                sigma,
                mass_total,
                // The RHF determinant stays a singlet for CC2, ADC(2) and EOM triplets.
                // Count the spin components of the selected energy surface.
                cli.eom.surface_multiplicity(cli.adc2.surface_multiplicity(cli.cc2.surface_multiplicity(mol.multi))) as f64,
                temperature_kelvin,
                pressure_pascal,
                vibrational_cutoff_cm1,
            )
        } else {
            behemoth::normalmode::thermofuncs::eval_thermo_with_electronic_levels(
                &freqs_cm1,
                &brot,
                sigma,
                mass_total,
                &cli.electronic_levels,
                temperature_kelvin,
                pressure_pascal,
                vibrational_cutoff_cm1,
            )
        };
        // The text report includes all projected translations and rotations.
        // Keep only the physical modes in the ordinary Python result, in
        // exactly the same order as the engine API, including imaginary modes.
        records::ordinary(|out| {
            let mut indices: Vec<_> = (0..nm.frequencies_au.len()).collect();
            indices.sort_by(|&i, &j| nm.frequencies_au[i].abs().total_cmp(&nm.frequencies_au[j].abs()));
            let removed = indices.len().min(if linear { 5 } else { 6 });
            indices.drain(..removed);
            indices.sort_unstable();
            let pick = |values: &[f64]| indices.iter().map(|&i| values[i]).collect::<Vec<_>>();
            let zpe: f64 = indices.iter().map(|&i| 0.5 * nm.frequencies_au[i].max(0.0)).sum();
            let modes: Vec<_> = indices.iter().map(|&i| nm.modes.column(i).to_vec()).collect();
            out.insert("vibrations".into(), serde_json::json!({
                "frequencies_cm1": pick(&freqs_cm1_all),
                "ir_intensities_km_mol": ir_intensities.as_deref().map(pick),
                "modes": modes,
                "zero_point_hartree": zpe,
                "thermochemistry": {
                    "rotational_symmetry": sigma,
                    "qrrho_cutoff_cm1": vibrational_cutoff_cm1,
                    "temperature_k": temperature_kelvin,
                    "pressure_pa": pressure_pascal,
                    "enthalpy_correction_hartree": thermo.htot,
                    "gibbs_correction_hartree": thermo.gtot,
                    "entropy_j_mol_k": thermo.stot * 2_625_499.639,
                },
            }));
        });
        print_thermo(
            &thermo,
            temperature_kelvin,
            vibrational_cutoff_cm1,
            Some(reference_energy),
        );
    }

    Ok(())
}

/// Use CPHF only when its Hamiltonian is the requested energy surface.
/// Explicit stencils stay available for validation. A failed analytical
/// solve propagates its diagnostic without switching methods mid-run.
fn use_analytical_hf_hessian(mol: &Molecule, cli: &Cli, _o: &RhfOptions) -> bool {
    cli.hessian_method == HessianMethod::Auto
        && !cli.exact_response.enabled
        && !cli.casci && !cli.casscf.enabled && !cli.gw.any_requested()
        && mol.method.elec_field == [0.; 3]
        && mol.method.coulomb_embedding.is_none()
        && mol.method.polarizable_continuum.is_none()
}

/// Select CPKS for eligible ground-state LibXC LDA, GGA and τ-meta-GGA
/// models, including global and fixed-omega range-separated exchange.
/// Unsupported energy contributions use the full gradient stencil in
/// auto mode. Once an analytical solve starts, errors propagate.
#[cfg(feature = "libxc")]
fn use_analytical_ks_hessian(mol: &Molecule, cli: &Cli, o: &RksOptions, spec: &str) -> bool {
    if cli.hessian_method != HessianMethod::Auto
        || cli.exact_response.enabled
        || cli.stda
        || cli.stddft
        || cli.casci
        || cli.casscf.enabled
        || cli.gw.any_requested()
    {
        return false;
    }
    if let Err(reason) = behemoth::correlation::dft::hessian::check_libxc_hessian_model(mol, o, spec) {
        println!("Using a numerical Hessian for this energy model ({reason})");
        return false;
    }
    true
}

/// Report the solved HF response with its method-specific label.
fn report_hf_hessian(
    mol: &Molecule,
    cli: &Cli,
    mut h: behemoth::hamiltonian::hartree_fock::HfHessianResult,
    corrections: Option<&MolecularCorrectionOptions>,
) -> Result<()> {
    // Unlike KS, the HF reference is the bare electronic determinant.
    // HF-3c adds D3(BJ), gCP and SRB once to the energy and curvature.
    if let Some(options) = corrections {
        let reference = evaluate_molecular_corrections(mol, options)?;
        h.total_energy += reference.energy;
        h.add_molecular_correction_curvature(mol, options, &reference)?;
    }
    report_scf_hessian(mol, cli, &h, "Hartree-Fock", "CPHF")
}

/// Share the unprojected diagnostics and dipole-Jacobian path for the
/// stationary HF and KS surfaces. No additional SCF is needed for IR.
fn report_scf_hessian(
    mol: &Molecule,
    cli: &Cli,
    h: &behemoth::hamiltonian::hartree_fock::HfHessianResult,
    method: &str,
    response: &str,
) -> Result<()> {
    println!("Analytical {method} Hessian ({response}, {:?}, {} rotations)", h.solver, h.rotations);
    println!("  Maximum {response} residual       {:12.4e} Eh/bohr", h.maximum_residual);
    println!("  Translation residual        {:12.4e} Eh/bohr^2", h.translation_residual);
    println!("  Integral derivatives {:.3} s, orbital response {:.3} s", h.integral_seconds, h.response_seconds);
    if cli.freq {
        println!("  IR intensities from analytical dipole derivatives");
    }
    report_vibrations(mol, cli, h.total_energy, &h.hessian, None, Some(&h.dipole_derivatives))
}

fn run_hf(mol: &mut Molecule, cli: &Cli, spin: HfSpinPol) -> Result<()> {
    if cli.casscf.enabled && spin == HfSpinPol::Uhf {
        bail!(
            "CASSCF needs one set of spatial orbitals for both spins: use method = ROHF (or method = HF, which \
             picks ROHF for multiplicity > 1 when CASSCF follows); UHF orbitals enter as initguess = UHF-natorb"
        );
    }
    if cli.casscf.enabled && cli.hf3c {
        bail!("CASSCF on the composite HF-3c energy is not defined; use method = HF with an explicit orbital basis");
    }
    if cli.casci && spin == HfSpinPol::Uhf {
        bail!("UHF-CASCI is not yet connected to the reusable spin-resolved adapter used by UKS-CASCI; use ROHF-CASCI for common orbitals or UKS-CASCI for distinct alpha/beta orbitals");
    }
    if cli.casci && cli.hf3c {
        bail!("CASCI on the composite HF-3c energy is not defined; use method = HF with an explicit orbital basis");
    }
    let mut options = rhf_options_from_cli(cli);
    if matches!(cli.eri_engine, Some(cli::EnergyEriEngine::Os | cli::EnergyEriEngine::Z(_))) {
        options.eri_algorithm = RhfEriAlgorithm::ObaraSaika;
    }
    print_two_electron_model(cli);
    let corrections = if cli.hf3c {
        Some(hf_corrections_from_cli(cli, mol)?)
    } else {
        None
    };
    // HF-3c's D3/gCP+SRB correction, plumbed onto plain HF the same way the
    // RKS/UKS drivers already add it internally: computed once per geometry
    // and folded into both the reported energy/gradient and the displaced
    // geometries a numerical Hessian/frequency calculation evaluates, since
    // vibrational frequencies are one of HF-3c's flagship uses (Sure &
    // Grimme, J. Comput. Chem. 2013, doi:10.1002/jcc.23317).
    let energy_with_corrections = |molecule: &Molecule, base_energy: f64| -> Result<f64> {
        match &corrections {
            Some(options) => {
                Ok(base_energy + evaluate_molecular_corrections(molecule, options)?.energy)
            }
            None => Ok(base_energy),
        }
    };
    let gradient_with_corrections =
        |molecule: &Molecule, mut gradient: Vec<[f64; 3]>| -> Result<Vec<[f64; 3]>> {
            if let Some(options) = &corrections {
                let correction = evaluate_molecular_corrections(molecule, options)?;
                for atom in 0..gradient.len() {
                    for axis in 0..3 {
                        gradient[atom][axis] += correction.gradient[atom][axis];
                    }
                }
            }
            Ok(gradient)
        };
    let print_hf3c_breakdown = |molecule: &Molecule, scf_energy: f64| -> Result<()> {
        if let Some(options) = &corrections {
            let correction = evaluate_molecular_corrections(molecule, options)?;
            println!();
            println!("Molecular corrections");
            if correction.d3_enabled {
                println!(
                    "D3 dispersion:          {:>18.10} Hartree",
                    correction.d3_energy
                );
            }
            if correction.gcp_enabled {
                println!(
                    "gCP/SRB correction:     {:>18.10} Hartree",
                    correction.gcp_energy
                );
            }
            println!("------------------------------------------------------");
            println!(
                "Total energy (all terms): {:>18.10} Hartree",
                scf_energy + correction.energy
            );
            println!("======================================================");
        }
        Ok(())
    };
    match spin {
        HfSpinPol::Rhf => {
            if cli.gradient {
                let result = restricted_hartree_fock_gradient(mol, &options)?;
                cli::embedding::finish_gradient(cli, result.embedding.as_ref())?;
                if corrections.is_none() {
                    records::gradient(Some(result.rhf.total_energy), &result.gradient);
                }
                if cli.engrad {
                    let gradient = gradient_with_corrections(mol, result.gradient.clone())?;
                    cli::embedding::write_engrad(
                        cli,
                        energy_with_corrections(mol, result.rhf.total_energy)?,
                        &gradient,
                    )?;
                }
                if corrections.is_some() {
                    let gradient = gradient_with_corrections(mol, result.gradient)?;
                    print_hf3c_breakdown(mol, result.rhf.total_energy)?;
                    print_atomic_gradient("Total corrected nuclear gradient", &gradient);
                }
            } else {
                let result = if let Some(cli::EnergyEriEngine::Z(variant)) = cli.eri_engine {
                    restricted_hartree_fock_os_z(mol, &options, variant)?
                } else {
                    restricted_hartree_fock(mol, &options)?
                };
                records::scf(result.total_energy, result.iterations, None);
                cli::exact_response::run_rhf(mol, cli, &result)?;
                let total_energy = energy_with_corrections(mol, result.total_energy)?;
                print_hf3c_breakdown(mol, result.total_energy)?;
                if cli.casci {
                    run_rhf_casci_from_cli(mol, cli, &options, &result)?;
                }
                cli::casscf_runner::run_rhf(mol, cli, &options, &result)?;
                // The dipole and the TS polarizabilities come from the
                // reference density, so they belong with the reference rather
                // than after a GW or BSE section they had no part in.
                print_closed_shell_dipole_moment(
                    mol,
                    options.basis_representation,
                    &result.density,
                )?;
                print_closed_shell_ts_dispersion(
                    mol,
                    options.basis_representation,
                    &result.density,
                )?;
                if cli.gw.any_requested() {
                    cli::gw_runner::run_restricted_hartree_fock(mol, cli, &result)?;
                }
                let reference = result.to_orbital_reference(mol)?;
                run_reference_population_and_localization(mol, cli, &reference)?;
                if cli.hessian || cli.freq {
                    if use_analytical_hf_hessian(mol, cli, &options) {
                        let h = behemoth::hamiltonian::hartree_fock::restricted_hartree_fock_hessian_from_result(
                            mol, &result, &options,
                        )?;
                        return report_hf_hessian(mol, cli, h, corrections.as_ref());
                    }
                    let reference_energy = total_energy;
                    run_numerical_hessian_and_frequencies(
                        mol,
                        cli,
                        reference_energy,
                        |displaced| {
                            let mut displaced = displaced.clone();
                            let result =
                                restricted_hartree_fock_gradient(&mut displaced, &options)?;
                            gradient_with_corrections(&displaced, result.gradient)
                        },
                        |displaced| {
                            let mut displaced = displaced.clone();
                            let r = restricted_hartree_fock(&mut displaced, &options)?;
                            let p_half = &r.density * 0.5;
                            Ok(ab_initio_dipole_moment(
                                &mut displaced,
                                options.basis_representation,
                                &p_half,
                                &p_half,
                            )?
                            .mu_total)
                        },
                    )?;
                }
            }
        }
        HfSpinPol::Uhf => {
            if cli.gradient {
                let result = unrestricted_hartree_fock_gradient(mol, &options)?;
                cli::embedding::finish_gradient(cli, result.embedding.as_ref())?;
                if corrections.is_none() {
                    records::gradient(Some(result.uhf.total_energy), &result.gradient);
                }
                if cli.engrad {
                    let gradient = gradient_with_corrections(mol, result.gradient.clone())?;
                    cli::embedding::write_engrad(
                        cli,
                        energy_with_corrections(mol, result.uhf.total_energy)?,
                        &gradient,
                    )?;
                }
                if corrections.is_some() {
                    let gradient = gradient_with_corrections(mol, result.gradient)?;
                    print_hf3c_breakdown(mol, result.uhf.total_energy)?;
                    print_atomic_gradient("Total corrected nuclear gradient", &gradient);
                }
            } else {
                let result = unrestricted_hartree_fock(mol, &options)?;
                records::scf(result.total_energy, result.iterations, None);
                let total_energy = energy_with_corrections(mol, result.total_energy)?;
                print_hf3c_breakdown(mol, result.total_energy)?;
                if cli.gw.any_requested() {
                    cli::gw_runner::run_unrestricted_hartree_fock(mol, cli, &result)?;
                }
                // Spin flip is its own method rather than a property of the
                // reference, so it runs here on the converged high-spin
                // determinant and prints its own table.
                if cli.exact_response.spin_flip {
                    cli::spin_flip_runner::run(mol, cli, &result)?;
                    return Ok(());
                }
                print_dipole_moment(
                    mol,
                    options.basis_representation,
                    &result.alpha_density,
                    &result.beta_density,
                )?;
                print_ts_dispersion(
                    mol,
                    options.basis_representation,
                    &result.alpha_density,
                    &result.beta_density,
                )?;
                let reference = result.to_orbital_reference(mol)?;
                run_reference_population_and_localization(mol, cli, &reference)?;
                if cli.hessian || cli.freq {
                    if use_analytical_hf_hessian(mol, cli, &options) {
                        let h = behemoth::hamiltonian::hartree_fock::unrestricted_hartree_fock_hessian_from_result(
                            mol, &result, &options,
                        )?;
                        return report_hf_hessian(mol, cli, h, corrections.as_ref());
                    }
                    let reference_energy = total_energy;
                    run_numerical_hessian_and_frequencies(
                        mol,
                        cli,
                        reference_energy,
                        |displaced| {
                            let mut displaced = displaced.clone();
                            let result =
                                unrestricted_hartree_fock_gradient(&mut displaced, &options)?;
                            gradient_with_corrections(&displaced, result.gradient)
                        },
                        |displaced| {
                            let mut displaced = displaced.clone();
                            let r = unrestricted_hartree_fock(&mut displaced, &options)?;
                            Ok(ab_initio_dipole_moment(
                                &mut displaced,
                                options.basis_representation,
                                &r.alpha_density,
                                &r.beta_density,
                            )?
                            .mu_total)
                        },
                    )?;
                }
            }
        }
        HfSpinPol::Rohf => {
            if cli.gradient {
                let result = restricted_open_shell_hartree_fock_gradient(mol, &options)?;
                cli::embedding::finish_gradient(cli, result.embedding.as_ref())?;
                if corrections.is_none() {
                    records::gradient(Some(result.rohf.total_energy), &result.gradient);
                }
                if cli.engrad {
                    let gradient = gradient_with_corrections(mol, result.gradient.clone())?;
                    cli::embedding::write_engrad(
                        cli,
                        energy_with_corrections(mol, result.rohf.total_energy)?,
                        &gradient,
                    )?;
                }
                if corrections.is_some() {
                    let gradient = gradient_with_corrections(mol, result.gradient)?;
                    print_hf3c_breakdown(mol, result.rohf.total_energy)?;
                    print_atomic_gradient("Total corrected nuclear gradient", &gradient);
                }
            } else {
                let result = restricted_open_shell_hartree_fock(mol, &options)?;
                records::scf(result.total_energy, result.iterations, None);
                if cli.gw.any_requested() {
                    cli::gw_runner::run_restricted_open_shell_hartree_fock(mol, cli, &result)?;
                }
                let total_energy = energy_with_corrections(mol, result.total_energy)?;
                print_hf3c_breakdown(mol, result.total_energy)?;
                if cli.casci {
                    run_rohf_casci_from_cli(mol, cli, &options, &result)?;
                }
                cli::casscf_runner::run_rohf(mol, cli, &options, &result)?;
                print_dipole_moment(
                    mol,
                    options.basis_representation,
                    &result.alpha_density,
                    &result.beta_density,
                )?;
                print_ts_dispersion(
                    mol,
                    options.basis_representation,
                    &result.alpha_density,
                    &result.beta_density,
                )?;
                let reference = result.to_orbital_reference(mol)?;
                run_reference_population_and_localization(mol, cli, &reference)?;
                if cli.hessian || cli.freq {
                    if use_analytical_hf_hessian(mol, cli, &options) {
                        let h = behemoth::hamiltonian::hartree_fock::restricted_open_shell_hartree_fock_hessian_from_result(
                            mol, &result, &options,
                        )?;
                        return report_hf_hessian(mol, cli, h, corrections.as_ref());
                    }
                    let reference_energy = total_energy;
                    run_numerical_hessian_and_frequencies(
                        mol,
                        cli,
                        reference_energy,
                        |displaced| {
                            let mut displaced = displaced.clone();
                            let result = restricted_open_shell_hartree_fock_gradient(
                                &mut displaced,
                                &options,
                            )?;
                            gradient_with_corrections(&displaced, result.gradient)
                        },
                        |displaced| {
                            let mut displaced = displaced.clone();
                            let r = restricted_open_shell_hartree_fock(&mut displaced, &options)?;
                            Ok(ab_initio_dipole_moment(
                                &mut displaced,
                                options.basis_representation,
                                &r.alpha_density,
                                &r.beta_density,
                            )?
                            .mu_total)
                        },
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn casci_options_from_cli(cli: &Cli) -> AbInitioCasciOptions {
    let mut options = AbInitioCasciOptions::default();
    if let Some(max_memory_mb) = cli.max_memory_mb {
        options.max_memory_mb = max_memory_mb;
    }
    options.print = cli.casci_print;
    options.solver.n_roots = cli.casci_roots;
    options.solver.solver = match cli.casci_solver {
        CasciSolverChoice::Davidson => SolverMode::Davidson,
        CasciSolverChoice::Dense => SolverMode::Dense,
    };
    options.solver.build_dense_hamiltonian = cli.casci_solver == CasciSolverChoice::Dense;
    options.solver.davidson.tolerance = cli.casci_davidson_tolerance;
    options.solver.davidson.max_iter = cli.casci_davidson_max_iterations;
    options.solver.davidson.verbose = cli.casci_davidson_verbose;
    options.solver.leading_determinants = cli.casci_leading_determinants;
    options
}

fn closed_shell_active_space_from_cli(
    cli: &Cli,
    number_of_mos: usize,
    occupied_orbitals: usize,
    reference_label: &str,
) -> Result<AbInitioCasciActiveSpace> {
    if !cli.casci_active_orbitals.is_empty() {
        let electrons = cli.casci_electrons.expect("CASCI input was validated");
        let orbitals = cli.casci_orbitals.expect("CASCI input was validated");
        ensure!(
            electrons % 2 == 0,
            "{reference_label} CAS({electrons}e,{orbitals}o) requires an even active-electron count"
        );
        let selected_occupied = cli
            .casci_active_orbitals
            .iter()
            .filter(|&&orbital| orbital < occupied_orbitals)
            .count();
        ensure!(
            2 * selected_occupied == electrons,
            "the hand-selected {reference_label} active_orbitals contain {selected_occupied} occupied MOs ({} reference electrons), but CASCI declares {electrons} active electrons",
            2 * selected_occupied
        );
        let sector = cli
            .casci_spin_sector
            .unwrap_or((selected_occupied, selected_occupied));
        ensure!(
            sector.0 + sector.1 == electrons,
            "CASCI spin_sector ({},{}) contains {} electrons, but CASCI declares {electrons}",
            sector.0,
            sector.1,
            sector.0 + sector.1
        );
        return Ok(
            AbInitioCasciActiveSpace::new(cli.casci_active_orbitals.clone())
                .with_spin_sector(sector.0, sector.1),
        );
    }
    let electrons = cli.casci_electrons.expect("CASCI input was validated");
    let orbitals = cli.casci_orbitals.expect("CASCI input was validated");
    ensure!(
        electrons % 2 == 0,
        "{reference_label} automatic CAS({electrons}e,{orbitals}o) requires an even active-electron count"
    );
    let active_occupied = electrons / 2;
    ensure!(
        active_occupied <= occupied_orbitals,
        "{reference_label} CAS({electrons}e,{orbitals}o) requests more active occupied orbitals than the reference contains"
    );
    let first = occupied_orbitals - active_occupied;
    ensure!(
        first + orbitals <= number_of_mos,
        "{reference_label} CAS({electrons}e,{orbitals}o) does not fit in {number_of_mos} molecular orbitals"
    );
    let sector = cli
        .casci_spin_sector
        .unwrap_or((active_occupied, active_occupied));
    ensure!(
        sector.0 + sector.1 == electrons,
        "CASCI spin_sector ({},{}) contains {} electrons, but CASCI declares {electrons}",
        sector.0,
        sector.1,
        sector.0 + sector.1
    );
    Ok(
        AbInitioCasciActiveSpace::new((first..first + orbitals).collect())
            .with_spin_sector(sector.0, sector.1),
    )
}

fn rohf_active_space_from_cli(
    cli: &Cli,
    number_of_mos: usize,
    alpha_electrons: usize,
    beta_electrons: usize,
) -> Result<AbInitioCasciActiveSpace> {
    if !cli.casci_active_orbitals.is_empty() {
        let electrons = cli.casci_electrons.expect("CASCI input was validated");
        let orbitals = cli.casci_orbitals.expect("CASCI input was validated");
        let open_orbitals = alpha_electrons - beta_electrons;
        ensure!(
            electrons >= open_orbitals && (electrons - open_orbitals) % 2 == 0,
            "ROHF CAS({electrons}e,{orbitals}o) is incompatible with {open_orbitals} singly occupied reference orbitals"
        );
        let selected_reference_electrons = cli
            .casci_active_orbitals
            .iter()
            .map(|&orbital| {
                if orbital < beta_electrons {
                    2
                } else if orbital < alpha_electrons {
                    1
                } else {
                    0
                }
            })
            .sum::<usize>();
        ensure!(
            selected_reference_electrons == electrons,
            "the hand-selected ROHF active_orbitals contain {selected_reference_electrons} reference electrons, but CASCI declares {electrons} active electrons"
        );
        ensure!(
            (beta_electrons..alpha_electrons)
                .all(|orbital| cli.casci_active_orbitals.contains(&orbital)),
            "hand-selected ROHF active_orbitals must contain every singly occupied reference MO"
        );
        let active_beta = (electrons - open_orbitals) / 2;
        let active_alpha = active_beta + open_orbitals;
        let sector = cli.casci_spin_sector.unwrap_or((active_alpha, active_beta));
        ensure!(
            sector.0 + sector.1 == electrons,
            "CASCI spin_sector ({},{}) contains {} electrons, but CASCI declares {electrons}",
            sector.0,
            sector.1,
            sector.0 + sector.1
        );
        return Ok(
            AbInitioCasciActiveSpace::new(cli.casci_active_orbitals.clone())
                .with_spin_sector(sector.0, sector.1),
        );
    }
    let electrons = cli.casci_electrons.expect("CASCI input was validated");
    let orbitals = cli.casci_orbitals.expect("CASCI input was validated");
    let open_orbitals = alpha_electrons - beta_electrons;
    ensure!(
        electrons >= open_orbitals && (electrons - open_orbitals) % 2 == 0,
        "ROHF CAS({electrons}e,{orbitals}o) is incompatible with {open_orbitals} singly occupied reference orbitals"
    );
    let active_beta = (electrons - open_orbitals) / 2;
    let active_alpha = active_beta + open_orbitals;
    ensure!(
        active_beta <= beta_electrons,
        "ROHF CAS({electrons}e,{orbitals}o) requests more active closed orbitals than the reference contains"
    );
    let first = beta_electrons - active_beta;
    ensure!(
        first + orbitals <= number_of_mos && first + orbitals >= alpha_electrons,
        "ROHF CAS({electrons}e,{orbitals}o) cannot contain all singly occupied orbitals within {number_of_mos} molecular orbitals"
    );
    let sector = cli.casci_spin_sector.unwrap_or((active_alpha, active_beta));
    ensure!(
        sector.0 + sector.1 == electrons,
        "CASCI spin_sector ({},{}) contains {} electrons, but CASCI declares {electrons}",
        sector.0,
        sector.1,
        sector.0 + sector.1
    );
    Ok(
        AbInitioCasciActiveSpace::new((first..first + orbitals).collect())
            .with_spin_sector(sector.0, sector.1),
    )
}

fn run_rhf_casci_from_cli(
    molecule: &mut Molecule,
    cli: &Cli,
    reference_options: &RhfOptions,
    reference: &behemoth::hamiltonian::hartree_fock::RhfResult,
) -> Result<()> {
    let active_space = closed_shell_active_space_from_cli(
        cli,
        reference.molecular_orbitals.ncols(),
        reference.occupied_orbitals,
        "RHF",
    )?;
    let options = casci_options_from_cli(cli);
    match cli.casci_integrals {
        CasciIntegralChoice::Exact => {
            if let Some(ao_eris) = &reference.packed_ao_electron_repulsion_integrals {
                let result =
                    restricted_hartree_fock_casci(reference, ao_eris, &active_space, &options)?;
                print_cli_casci_summary("EXACT", &result, !cli.casci_active_orbitals.is_empty());
            } else {
                let ao_eris = build_packed_eris_for_reference(molecule, reference_options);
                let result =
                    restricted_hartree_fock_casci(reference, &ao_eris, &active_space, &options)?;
                print_cli_casci_summary("EXACT", &result, !cli.casci_active_orbitals.is_empty());
            }
        }
        CasciIntegralChoice::Ri | CasciIntegralChoice::RiJk => {
            let auxiliary = cli
                .casci_auxiliary_basis
                .as_ref()
                .context("RI-CASCI input did not resolve an auxiliary basis")?;
            let ri_options = match cli.casci_integrals {
                CasciIntegralChoice::Ri => RiCasciOptions::correlation(auxiliary),
                CasciIntegralChoice::RiJk => RiCasciOptions::coulomb_exchange(auxiliary),
                CasciIntegralChoice::Exact => unreachable!(),
            };
            let ri_options = RiCasciOptions {
                casci: options,
                ..ri_options
            };
            let result =
                restricted_hartree_fock_ri_casci(molecule, reference, &active_space, &ri_options)?;
            print_cli_casci_summary(
                if cli.casci_integrals == CasciIntegralChoice::Ri {
                    "RI"
                } else {
                    "RI-JK/JKFIT"
                },
                &result.result,
                !cli.casci_active_orbitals.is_empty(),
            );
            println!("CASCI auxiliary basis:     {}", result.auxiliary_basis);
            println!("Auxiliary functions:       {}", result.auxiliary_functions);
            println!("Auxiliary metric rank:     {}", result.metric_rank);
        }
    }
    Ok(())
}

fn run_rks_casci_from_cli(
    molecule: &mut Molecule,
    cli: &Cli,
    reference: &behemoth::correlation::dft::RksResult,
) -> Result<()> {
    let active_space = closed_shell_active_space_from_cli(
        cli,
        reference.molecular_orbitals.ncols(),
        reference.occupied_orbitals,
        "RKS",
    )?;
    let options = casci_options_from_cli(cli);
    let user_selected = !cli.casci_active_orbitals.is_empty();

    let (provider, result, auxiliary_metadata) = match cli.casci_integrals {
        CasciIntegralChoice::Exact => {
            let rebuilt;
            let ao_eris = if let Some(ao_eris) = &reference.packed_ao_electron_repulsion_integrals {
                ao_eris
            } else {
                let integral_options = RhfOptions {
                    scf_direct_minimisation_fallback: !cli.no_scf_fallback,
                    scf_stall: cli.scf_stall.clone(),
                    minus_one_electron_guess: cli.minus_1electron_guess,
                    minus_one_electron_guess_basis: cli
                        .minus_1electron_guess_basis
                        .clone()
                        .unwrap_or_else(|| MINUS_ONE_ELECTRON_GUESS_BASIS.to_string()),
                    basis_representation: reference.basis_representation,
                    eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
                    verbosity: 0,
                    ..RhfOptions::default()
                };
                rebuilt = build_packed_eris_for_reference(molecule, &integral_options);
                &rebuilt
            };
            let solved = restricted_kohn_sham_casci(reference, ao_eris, &active_space, &options)?;
            ("EXACT", solved.result, None)
        }
        CasciIntegralChoice::Ri | CasciIntegralChoice::RiJk => {
            let auxiliary = cli
                .casci_auxiliary_basis
                .as_ref()
                .context("RI-CASCI input did not resolve an auxiliary basis")?;
            let ri_options = match cli.casci_integrals {
                CasciIntegralChoice::Ri => RiCasciOptions::correlation(auxiliary),
                CasciIntegralChoice::RiJk => RiCasciOptions::coulomb_exchange(auxiliary),
                CasciIntegralChoice::Exact => unreachable!(),
            };
            let solved = restricted_kohn_sham_ri_casci(
                molecule,
                reference,
                &active_space,
                &RiCasciOptions {
                    casci: options,
                    ..ri_options
                },
            )?;
            let fitted = solved.result;
            let metadata = Some((
                fitted.auxiliary_basis.clone(),
                fitted.auxiliary_functions,
                fitted.metric_rank,
            ));
            (
                if cli.casci_integrals == CasciIntegralChoice::Ri {
                    "RI"
                } else {
                    "RI-JK/JKFIT"
                },
                fitted.result,
                metadata,
            )
        }
    };

    print_cli_casci_summary(provider, &result, user_selected);
    println!();
    println!("CASCI reference details");
    println!("Orbital reference:          RKS");
    println!(
        "DFT reference energy:       {:>18.12} Hartree",
        reference.total_energy
    );
    println!(
        "CASCI determinant energy:   {:>18.12} Hartree",
        result.reference_energy
    );
    println!(
        "CI lowering:                {:>18.12} Hartree",
        result.correlation_energy
    );
    println!(
        "DFT-to-CASCI difference:  {:>18.12} Hartree",
        result.casci.states[0].energy - reference.total_energy
    );
    println!(
        "DFT molecular correction: {:>18.12} Hartree",
        reference.molecular_corrections.energy
    );
    println!("XC in CASCI Hamiltonian:    no");
    if let Some((basis, functions, rank)) = auxiliary_metadata {
        println!("CASCI auxiliary basis:     {basis}");
        println!("Auxiliary functions:       {functions}");
        println!("Auxiliary metric rank:     {rank}");
    }
    Ok(())
}

fn run_uks_casci_from_cli(
    molecule: &mut Molecule,
    cli: &Cli,
    reference: &behemoth::correlation::dft::UksResult,
) -> Result<()> {
    let active_space = rohf_active_space_from_cli(
        cli,
        reference.alpha_molecular_orbitals.ncols(),
        reference.alpha_electrons,
        reference.beta_electrons,
    )?;
    let options = casci_options_from_cli(cli);
    let (provider, solved, auxiliary_metadata) = match cli.casci_integrals {
        CasciIntegralChoice::Exact => {
            let solved = if let Some(ao_eris) = &reference.packed_ao_electron_repulsion_integrals {
                unrestricted_kohn_sham_casci(reference, ao_eris, &active_space, &options)?
            } else {
                let integral_options = RhfOptions {
                    scf_direct_minimisation_fallback: !cli.no_scf_fallback,
                    scf_stall: cli.scf_stall.clone(),
                    minus_one_electron_guess: cli.minus_1electron_guess,
                    minus_one_electron_guess_basis: cli
                        .minus_1electron_guess_basis
                        .clone()
                        .unwrap_or_else(|| MINUS_ONE_ELECTRON_GUESS_BASIS.to_string()),
                    basis_representation: reference.basis_representation,
                    eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
                    verbosity: 0,
                    ..RhfOptions::default()
                };
                let ao_eris = build_packed_eris_for_reference(molecule, &integral_options);
                unrestricted_kohn_sham_casci(reference, &ao_eris, &active_space, &options)?
            };
            ("EXACT", solved, None)
        }
        CasciIntegralChoice::Ri | CasciIntegralChoice::RiJk => {
            let auxiliary = cli
                .casci_auxiliary_basis
                .as_ref()
                .context("RI-CASCI input did not resolve an auxiliary basis")?;
            let ri_options = match cli.casci_integrals {
                CasciIntegralChoice::Ri => RiCasciOptions::correlation(auxiliary),
                CasciIntegralChoice::RiJk => RiCasciOptions::coulomb_exchange(auxiliary),
                CasciIntegralChoice::Exact => unreachable!(),
            };
            let fitted = unrestricted_kohn_sham_ri_casci(
                molecule,
                reference,
                &active_space,
                &RiCasciOptions {
                    casci: options,
                    ..ri_options
                },
            )?;
            let metadata = Some((
                fitted.auxiliary_basis.clone(),
                fitted.auxiliary_functions,
                fitted.metric_rank,
            ));
            (
                if cli.casci_integrals == CasciIntegralChoice::Ri {
                    "RI"
                } else {
                    "RI-JK/JKFIT"
                },
                fitted.result,
                metadata,
            )
        }
    };
    let spin_diagnostic_full_space = solved.spin_diagnostic_full_space;
    let result = solved.result;
    print_cli_casci_summary(provider, &result, !cli.casci_active_orbitals.is_empty());
    println!();
    println!("CASCI reference details");
    println!("Orbital reference:          UKS (distinct alpha/beta orbitals)");
    println!(
        "Spin diagnostic scope:    {}",
        if spin_diagnostic_full_space {
            "full wavefunction"
        } else {
            "active space only"
        }
    );
    println!(
        "DFT reference energy:       {:>18.12} Hartree",
        reference.total_energy
    );
    println!(
        "CASCI determinant energy:   {:>18.12} Hartree",
        result.reference_energy
    );
    println!(
        "CI lowering:                {:>18.12} Hartree",
        result.correlation_energy
    );
    println!(
        "DFT-to-CASCI difference:  {:>18.12} Hartree",
        result.casci.states[0].energy - reference.total_energy
    );
    println!(
        "DFT molecular correction: {:>18.12} Hartree",
        reference.molecular_corrections.energy
    );
    println!("XC in CASCI Hamiltonian:    no");
    if let Some((basis, functions, rank)) = auxiliary_metadata {
        println!("CASCI auxiliary basis:     {basis}");
        println!("Auxiliary functions:       {functions}");
        println!("Auxiliary metric rank:     {rank}");
    }
    Ok(())
}
fn run_rohf_casci_from_cli(
    molecule: &mut Molecule,
    cli: &Cli,
    reference_options: &RhfOptions,
    reference: &behemoth::hamiltonian::hartree_fock::RohfResult,
) -> Result<()> {
    let active_space = rohf_active_space_from_cli(
        cli,
        reference.molecular_orbitals.ncols(),
        reference.alpha_electrons,
        reference.beta_electrons,
    )?;
    let options = casci_options_from_cli(cli);
    match cli.casci_integrals {
        CasciIntegralChoice::Exact => {
            let ao_eris = build_packed_eris_for_reference(molecule, reference_options);
            let result = restricted_open_shell_hartree_fock_casci(
                reference,
                &ao_eris,
                &active_space,
                &options,
            )?;
            print_cli_casci_summary("EXACT", &result, !cli.casci_active_orbitals.is_empty());
        }
        CasciIntegralChoice::Ri | CasciIntegralChoice::RiJk => {
            let auxiliary = cli
                .casci_auxiliary_basis
                .as_ref()
                .context("RI-CASCI input did not resolve an auxiliary basis")?;
            let ri_options = match cli.casci_integrals {
                CasciIntegralChoice::Ri => RiCasciOptions::correlation(auxiliary),
                CasciIntegralChoice::RiJk => RiCasciOptions::coulomb_exchange(auxiliary),
                CasciIntegralChoice::Exact => unreachable!(),
            };
            let ri_options = RiCasciOptions {
                casci: options,
                ..ri_options
            };
            let result = restricted_open_shell_hartree_fock_ri_casci(
                molecule,
                reference,
                &active_space,
                &ri_options,
            )?;
            print_cli_casci_summary(
                if cli.casci_integrals == CasciIntegralChoice::Ri {
                    "RI"
                } else {
                    "RI-JK/JKFIT"
                },
                &result.result,
                !cli.casci_active_orbitals.is_empty(),
            );
            println!("CASCI auxiliary basis:     {}", result.auxiliary_basis);
            println!("Auxiliary functions:       {}", result.auxiliary_functions);
            println!("Auxiliary metric rank:     {}", result.metric_rank);
        }
    }
    Ok(())
}

fn print_cli_casci_summary(
    provider: &str,
    result: &AbInitioCasciResult,
    user_selected_orbitals: bool,
) {
    records::collect(|out| {
        let energies: Vec<_> = result.casci.states.iter().map(|s| s.energy).collect();
        out.insert("casci".into(), serde_json::json!({
            "provider": provider, "state_energies_hartree": energies,
            "reference_energy_hartree": result.reference_energy,
        }));
    });
    let active_orbitals_display = result
        .active_orbitals
        .iter()
        .map(|orbital| (orbital + 1).to_string())
        .collect::<Vec<_>>()
        .join(", ");

    print_report_heading("CASCI calculation");
    println!("Active-space selection");
    println!("------------------------------------------------------");
    if user_selected_orbitals {
        println!("Orbital selection: user/hand-selected with active_orbitals");
    } else {
        println!("Orbital selection: automatic frontier-centred selection");
        println!("The highest occupied and lowest virtual orbitals are selected;");
        println!("open-shell singly occupied frontier orbitals are retained.");
    }
    println!("Active orbitals (explicit 1-based MO numbering): {active_orbitals_display}");
    println!(
        "Active space: CAS({}e,{}o)",
        result.casci.n_alpha + result.casci.n_beta,
        result.active_orbitals.len()
    );
    println!("Active alpha electrons:      {}", result.casci.n_alpha);
    println!("Active beta electrons:       {}", result.casci.n_beta);
    println!(
        "Frozen-core orbitals:        {}",
        result.core_orbitals.len()
    );
    if provider != "EXACT" {
        println!("CASCI integral approximation: {provider}");
    }
    println!();
    println!("CASCI energies");
    println!(
        "Reference determinant:       {:>18.12} Hartree",
        result.reference_energy
    );
    println!(
        "Correlation energy:          {:>18.12} Hartree",
        result.correlation_energy
    );
    println!("------------------------------------------------------");
    println!(
        "Total CASCI energy:          {:>18.12} Hartree",
        result.casci.states[0].energy
    );
    println!("======================================================");
}

/// Bails clearly for an open-shell reference: neither MP2 nor RI-MP2 in this
/// project support anything but a closed-shell RHF reference yet.
fn require_closed_shell_reference(cli: &Cli, method_name: &str) -> Result<()> {
    if cli.multiplicity != 1 {
        bail!(
            "{method_name} with an open-shell reference (--multi {}) is not yet implemented; \
             only closed-shell (--multi 1) systems are supported",
            cli.multiplicity
        );
    }
    Ok(())
}

/// Runs `method = HF CCSD` or `method = HF CCSD(T)`: closed-shell CCSD on an RHF
/// reference, with the perturbative triples for the latter.
///
/// Frozen core by default (the chemical core, as for every correlation method);
/// `@ccsd frozen_core = none` correlates all electrons. The integrals are exact
/// unless the method is CD-/RI-CCSD (`--ccsd-integrals`). An explicit
/// `HF-RIJK CCSD` rebuilds conventional integrals after the fitted SCF.
/// A bare CLI RI-JK selection retains the historical RI-CCSD default.
fn run_ccsd(mol: &mut Molecule, cli: &Cli) -> Result<()> {
    use cli::CcsdIntegralChoice;
    use behemoth::correlation::ccsd::{closed_shell_ccsd, closed_shell_ccsd_factors, CcsdOptions};
    use behemoth::integrals::cholesky_eri::direct::cholesky_direct;
    use behemoth::integrals::cholesky_eri::from_ri::ri_correlation_factors;
    use behemoth::integrals::cholesky_eri::full_pivoted::cholesky_from_packed;

    require_closed_shell_reference(cli, "ccsd")?;
    let wall = std::time::Instant::now();
    let rhf_options = rhf_options_from_cli(cli);
    let mut rhf = restricted_hartree_fock(mol, &rhf_options)?;

    let frozen = cli.ccsd.frozen_core.frozen_occupied(mol, rhf.occupied_orbitals)?;
    records::scf(rhf.total_energy, rhf.iterations, None);
    records::correlation(frozen, None);
    let defaults = CcsdOptions::default();
    let options = CcsdOptions {
        frozen_occupied_orbitals: frozen,
        max_memory_mb: cli.max_memory_mb.unwrap_or(defaults.max_memory_mb),
        max_iterations: cli.ccsd.max_iterations.unwrap_or(defaults.max_iterations),
        energy_threshold: cli.ccsd.energy_tolerance.unwrap_or(defaults.energy_threshold),
        amplitude_threshold: cli.ccsd.amplitude_tolerance.unwrap_or(defaults.amplitude_threshold),
        verbosity: usize::from(cli.verbosity.max(1)),
        perturbative_triples: cli.method == MethodChoice::CcsdT,
        ladder: cli.ccsd.ladder,
        triples: cli.ccsd.triples,
        ..defaults
    };
    let fitted_scf = matches!(cli.two_electron, TwoElectronChoice::Rijk);
    let integrals = cli.ccsd.integrals.unwrap_or(if fitted_scf {
        CcsdIntegralChoice::Ri
    } else {
        CcsdIntegralChoice::Exact
    });

    println!();
    println!("CCSD settings");
    println!(
        "Frozen core:                {frozen} orbitals ({} electrons, frozen_core = {})",
        2 * frozen, cli.ccsd.frozen_core
    );
    let mut factor_seconds = 0.0;
    let result = match integrals {
        CcsdIntegralChoice::Exact => {
            println!("Two-electron integrals:     exact");
            let mut conventional = options.clone();
            if fitted_scf {
                let (ao, scratch) = behemoth::hamiltonian::hartree_fock::conventional_eris_after_rijk(
                    mol, &rhf_options, rhf.overlap.nrows(),
                )?;
                rhf.packed_ao_electron_repulsion_integrals = Some(ao);
                conventional.max_memory_mb = scratch;
            }
            closed_shell_ccsd(&rhf, &conventional)?
        }
        CcsdIntegralChoice::Cholesky => {
            let threshold = cli.ccsd.cholesky_threshold;
            println!("Two-electron integrals:     Cholesky, threshold {threshold:.1e}");
            let clock = std::time::Instant::now();
            let factors = match rhf.packed_ao_electron_repulsion_integrals.as_ref() {
                Some(eris) => cholesky_from_packed(eris, threshold, options.max_memory_mb)?,
                None => cholesky_direct(mol, &rhf_options, threshold)?,
            };
            factor_seconds = clock.elapsed().as_secs_f64();
            // The four-index AO ERIs are no longer needed once the factors
            // exist; holding them through CCSD put them on top of `memory`.
            rhf.packed_ao_electron_repulsion_integrals = None;
            closed_shell_ccsd_factors(&rhf, &factors, &options)?
        }
        CcsdIntegralChoice::Ri => {
            let auxiliary = match cli.ccsd.auxiliary_basis.as_deref() {
                Some(name) => name.to_string(),
                None => auxiliary_basis_for(cli.basis.as_deref().ok_or_else(|| {
                    anyhow::anyhow!("RI-CCSD needs an auxiliary basis; set `auxbasis` or the orbital basis")
                })?)?,
            };
            records::correlation(frozen, Some(&auxiliary));
            println!("Two-electron integrals:     RI, auxiliary basis {auxiliary}");
            let clock = std::time::Instant::now();
            // RI-CCSD never reads the four-index AO ERIs of the SCF; for
            // H2O2/aug-cc-pVQZ they are 3.9 GB that sat on top of `memory`.
            rhf.packed_ao_electron_repulsion_integrals = None;
            let factors = ri_correlation_factors(mol, &auxiliary, rhf_options.basis_representation)?;
            factor_seconds = clock.elapsed().as_secs_f64();
            closed_shell_ccsd_factors(&rhf, &factors, &options)?
        }
    };
    if !result.converged {
        bail!(
            "CCSD did not converge in {} iterations; raise @ccsd max_iterations",
            result.iterations
        );
    }
    let corrected = cli::energy_ledger::checked_triples(
        options.perturbative_triples,
        result.correlation_energy,
        result.total_energy,
        result.triples_correction,
    )?;
    println!();
    println!("Total CCSD energy:           {:>18.12} Hartree", result.total_energy);
    cli::energy_ledger::record("MP2", result.reference_energy + result.mp2_correlation_energy);
    cli::energy_ledger::record("CCSD", result.total_energy);
    if let Some((triples, _, total)) = corrected {
        cli::energy_ledger::record("CCSD(T)", total);
        println!("(T) correction:              {:>18.12} Hartree", triples);
        println!("Total CCSD(T) energy:        {:>18.12} Hartree", total);
    }
    let t = &result.timings;
    let method = if result.triples_correction.is_some() { "CCSD(T)" } else { "CCSD" };
    println!();
    println!("{method} timing summary");
    println!("  SCF (RHF)                   {:>10.3} s   {} iterations", rhf.wall_time_seconds, rhf.iterations);
    if factor_seconds > 0.0 {
        println!("  Cholesky/RI factors         {:>10.3} s", factor_seconds);
    }
    println!("  Integral transform          {:>10.3} s", t.integral_transform);
    println!("  MP2 (iteration 0)           {:>10.3} s", t.mp2);
    println!(
        "  CCSD iterations             {:>10.3} s   {} iterations, {:.1} ms/iteration",
        t.iteration_seconds(),
        t.iterations,
        1.0e3 * t.seconds_per_iteration()
    );
    if result.triples_correction.is_some() {
        println!("  (T) correction              {:>10.3} s", t.triples);
    }
    println!("  Total wall (SCF to end)     {:>10.3} s", wall.elapsed().as_secs_f64());

    let p_half = &rhf.density * 0.5;
    print_dipole_moment(mol, rhf_options.basis_representation, &p_half, &p_half)?;
    let reference = rhf.to_orbital_reference(mol)?;
    run_reference_population_and_localization(mol, cli, &reference)?;
    Ok(())
}

/// Runs UCCSD (`method = UHF CCSD` or `ROHF CCSD`): unrestricted CCSD on that
/// determinant, T1-dressed, on Cholesky or RI factors.
/// There is no four-index route: plain UCCSD (exact integrals) uses Cholesky
/// vectors at 1e-10, which reproduce exact correlation energies to about
/// 1e-12 Eh.
fn run_uccsd(mol: &mut Molecule, cli: &Cli) -> Result<()> {
    use cli::CcsdIntegralChoice;
    use behemoth::correlation::uccsd::{
        uhf_triples_warning, unrestricted_ccsd, OpenShellReference, UccsdOptions,
    };
    use behemoth::hamiltonian::hartree_fock::restricted_open_shell_hartree_fock;
    use behemoth::integrals::cholesky_eri::direct::cholesky_direct;
    use behemoth::integrals::cholesky_eri::from_ri::ri_correlation_factors;

    let wall = std::time::Instant::now();
    let rhf_options = rhf_options_from_cli(cli);
    let (reference, scf_seconds, scf_iterations) = if cli.ccsd.rohf_reference {
        let rohf = restricted_open_shell_hartree_fock(mol, &rhf_options)?;
        (OpenShellReference::from_rohf(&rohf), rohf.wall_time_seconds, rohf.iterations)
    } else {
        let uhf = unrestricted_hartree_fock(mol, &rhf_options)?;
        if cli.method == MethodChoice::UccsdT && uhf.converged {
            println!("Warning: {}", uhf_triples_warning(&uhf));
        }
        (OpenShellReference::from_uhf(&uhf), uhf.wall_time_seconds, uhf.iterations)
    };
    let name = if cli.method == MethodChoice::UccsdT { "UCCSD(T)" } else { "UCCSD" };
    // One electron (H, He+, ...): there is no pair to correlate, so the
    // correlation energy is exactly zero and the reference is the answer.
    if reference.electrons[0] + reference.electrons[1] < 2 {
        ensure!(reference.converged, "{name} requires a converged {} reference", reference.label);
        println!();
        println!("{name}: one electron, so the correlation energy is exactly zero");
        println!("    E(reference)               {:>18.10} Eh", reference.total_energy);
        println!("    E(MP2) correlation         {:>18.10} Eh", 0.0);
        println!("    E(UCCSD) correlation       {:>18.10} Eh", 0.0);
        println!("    E(UCCSD) total             {:>18.10} Eh", reference.total_energy);
        cli::energy_ledger::record(reference.label, reference.total_energy);
        cli::energy_ledger::record("UCCSD", reference.total_energy);
        if cli.method == MethodChoice::UccsdT {
            println!("    E(T)                       {:>18.10} Eh", 0.0);
            println!("    E(UCCSD(T)) correlation    {:>18.10} Eh", 0.0);
            println!("    E(UCCSD(T)) total          {:>18.10} Eh", reference.total_energy);
            cli::energy_ledger::record("UCCSD(T)", reference.total_energy);
        }
        println!();
        println!("Total {name} energy:{:width$}{:>18.12} Hartree", "", reference.total_energy, width = 15 - name.len());
        println!("  SCF ({})                   {:>10.3} s   {} iterations", reference.label, scf_seconds, scf_iterations);
        return Ok(());
    }
    // Only doubly occupied orbitals can be frozen; a high-spin system without
    // any (beta = 0) has nothing to freeze.
    let doubly_occupied = reference.electrons[0].min(reference.electrons[1]);
    // A fully spin-polarized reference has no paired core. In particular
    // an explicit request to release electrons must still be validated.
    let frozen = if doubly_occupied == 0 {
        use behemoth::correlation::frozen_core::FrozenCorePolicy;
        match cli.ccsd.frozen_core {
            FrozenCorePolicy::UnfreezeElectrons(n) if n != 0 => {
                bail!("cannot unfreeze {n} electrons without a doubly occupied orbital")
            }
            FrozenCorePolicy::LowestOccupied(n) if n != 0 => {
                bail!("cannot freeze {n} pairs without a doubly occupied orbital")
            }
            _ => 0,
        }
    } else {
        cli.ccsd.frozen_core.frozen_occupied(mol, doubly_occupied)?
    };
    let defaults = UccsdOptions::default();
    let options = UccsdOptions {
        frozen_occupied_orbitals: frozen,
        max_memory_mb: cli.max_memory_mb.unwrap_or(defaults.max_memory_mb),
        max_iterations: cli.ccsd.max_iterations.unwrap_or(defaults.max_iterations),
        energy_threshold: cli.ccsd.energy_tolerance.unwrap_or(defaults.energy_threshold),
        amplitude_threshold: cli.ccsd.amplitude_tolerance.unwrap_or(defaults.amplitude_threshold),
        triples: cli.method == MethodChoice::UccsdT,
        verbosity: usize::from(cli.verbosity.max(1)),
        ..defaults
    };
    let fitted_scf = matches!(cli.two_electron, TwoElectronChoice::Rijk);
    let integrals = cli.ccsd.integrals.unwrap_or(if fitted_scf { CcsdIntegralChoice::Ri } else { CcsdIntegralChoice::Exact });
    let name = if options.triples { "UCCSD(T)" } else { "UCCSD" };

    println!();
    println!("{name} settings");
    println!("Reference determinant:      {}", reference.label);
    if options.triples {
        println!("Triples:                    perturbative (T) in semicanonical orbitals (frozen core not rotated)");
    }
    println!(
        "Frozen core:                {frozen} orbitals per spin ({} electrons, frozen_core = {})",
        2 * frozen, cli.ccsd.frozen_core
    );
    let clock = std::time::Instant::now();
    let factors = match integrals {
        CcsdIntegralChoice::Exact | CcsdIntegralChoice::Cholesky => {
            let threshold = if integrals == CcsdIntegralChoice::Exact { 1.0e-10 } else { cli.ccsd.cholesky_threshold };
            println!(
                "Two-electron integrals:     Cholesky, threshold {threshold:.1e}{}",
                if integrals == CcsdIntegralChoice::Exact { " (UCCSD has no four-index route; 1e-10 reproduces exact energies to ~1e-12 Eh)" } else { "" }
            );
            cholesky_direct(mol, &rhf_options, threshold)?
        }
        CcsdIntegralChoice::Ri => {
            let auxiliary = match cli.ccsd.auxiliary_basis.as_deref() {
                Some(name) => name.to_string(),
                None => auxiliary_basis_for(cli.basis.as_deref().ok_or_else(|| {
                    anyhow::anyhow!("RI-UCCSD needs an auxiliary basis; set `auxbasis` or the orbital basis")
                })?)?,
            };
            records::correlation(frozen, Some(&auxiliary));
            println!("Two-electron integrals:     RI, auxiliary basis {auxiliary}");
            ri_correlation_factors(mol, &auxiliary, rhf_options.basis_representation)?
        }
    };
    let factor_seconds = clock.elapsed().as_secs_f64();
    let result = unrestricted_ccsd(&reference, &factors, &options)?;
    if !result.converged {
        bail!("UCCSD did not converge in {} iterations; raise @ccsd max_iterations", result.iterations);
    }
    let corrected = cli::energy_ledger::checked_triples(
        options.triples,
        result.correlation_energy,
        result.total_energy,
        result.triples.as_ref().map(|t| t.energy),
    )?;
    println!();
    println!("    E(reference)               {:>18.10} Eh", result.reference_energy);
    println!("    E(MP2) correlation         {:>18.10} Eh", result.mp2_correlation_energy);
    println!("    E(UCCSD) correlation       {:>18.10} Eh", result.correlation_energy);
    println!("    E(UCCSD) total             {:>18.10} Eh", result.total_energy);
    cli::energy_ledger::record(result.reference_label, result.reference_energy);
    cli::energy_ledger::record("UCCSD", result.total_energy);
    if let Some((triples, correlation, total)) = corrected {
        cli::energy_ledger::record("UCCSD(T)", total);
        println!("    E(T)                       {:>18.10} Eh", triples);
        println!("    E(UCCSD(T)) correlation    {:>18.10} Eh", correlation);
        println!("    E(UCCSD(T)) total          {:>18.10} Eh", total);
        println!();
        println!("Total UCCSD(T) energy:       {:>18.12} Hartree", total);
    } else {
        println!();
        println!("Total UCCSD energy:          {:>18.12} Hartree", result.total_energy);
    }
    let t = &result.timings;
    println!();
    println!("{name} timing summary");
    println!("  SCF ({})                   {:>10.3} s   {} iterations", if result.reference_label == "UHF" { "UHF " } else { "ROHF" }, scf_seconds, scf_iterations);
    println!("  Cholesky/RI factors         {:>10.3} s", factor_seconds);
    println!("  MO factors, fixed blocks    {:>10.3} s", t.setup);
    println!("  MP2 (iteration 0)           {:>10.3} s", t.mp2);
    println!(
        "  UCCSD iterations            {:>10.3} s   {} iterations, {:.1} ms/iteration",
        t.iteration_seconds(),
        t.iterations,
        1.0e3 * t.iteration_seconds() / t.iterations.max(1) as f64
    );
    println!(
        "    dressing {:.3} s, singles+F {:.3} s, hole-hole {:.3} s, ladder {:.3} s, rings {:.3} s, DIIS+energy {:.3} s",
        t.dressing, t.singles_and_fock, t.hole_hole, t.ladder, t.rings, t.diis_and_energy
    );
    if let Some(triples) = &result.triples {
        let count: usize = triples.triples.iter().sum();
        let seconds = triples.setup + triples.same_spin + triples.mixed_spin;
        println!(
            "  (T)                         {:>10.3} s   {} occupied triples, {:.2} ms/triple, {} MB",
            seconds,
            count,
            1.0e3 * (triples.same_spin + triples.mixed_spin) / count.max(1) as f64,
            triples.memory_mb
        );
        println!(
            "    semicanonical {:.3} s, operands {:.3} s, same-spin {:.3} s, mixed-spin {:.3} s (GEMM {:.1} / energy step {:.1} core-s)",
            t.semicanonical, triples.setup, triples.same_spin, triples.mixed_spin, triples.gemm, triples.energy_step
        );
    }
    println!("  Total wall (SCF to end)     {:>10.3} s", wall.elapsed().as_secs_f64());
    Ok(())
}

/// Runs pCCD (`method = HF pCCD`, `--method pccd`): pair coupled-cluster
/// doubles on an RHF reference.
///
/// Orbital-optimised by default, because pCCD without it is **not size
/// consistent** -- the exponential ansatz gives size extensivity, but only
/// optimising the orbitals gives size consistency (Boguslawski 2014a/2014b, and
/// PyBEST's own `doc/user_pccd.rst`). A user who wants the bare method for
/// comparison asks for it with `@pccd orbital_optimisation = false`; making that
/// the default would hand people a method that gets binding energies wrong.
///
/// Frozen core by default too, matching PyBEST, with the count taken from the
/// NWChem table in [`frozen_core`].
fn run_pccd(mol: &mut Molecule, cli: &Cli) -> Result<()> {
    use behemoth::correlation::pccd::{
        closed_shell_oo_pccd, closed_shell_oo_pccd_fitted, closed_shell_pccd,
        closed_shell_pccd_fitted, PccdOptions,
    };
    use behemoth::integrals::ri_jk::InCoreRiJk;

    require_closed_shell_reference(cli, "pccd")?;
    let rhf_options = rhf_options_from_cli(cli);
    let rhf = restricted_hartree_fock(mol, &rhf_options)?;

    let frozen = cli.pccd.frozen_core.frozen_occupied(mol, rhf.occupied_orbitals)?;
    let options = PccdOptions {
        frozen_occupied_orbitals: frozen,
        frozen_virtual_orbitals: cli.pccd.frozen_virtual,
        verbosity: cli.verbosity.max(1),
        max_memory_mb: cli
            .max_memory_mb
            .unwrap_or_else(|| PccdOptions::default().max_memory_mb),
        ..PccdOptions::default()
    };

    println!();
    println!("pCCD settings");
    println!(
        "Orbital optimisation:       {}",
        if cli.pccd.orbital_optimisation {
            "on (size-consistent)"
        } else {
            "off (not size-consistent)"
        }
    );
    println!(
        "Frozen occupied orbitals:   {frozen} ({} electrons, frozen_core = {})",
        2 * frozen, cli.pccd.frozen_core
    );
    println!("Frozen virtual orbitals:    {}", options.frozen_virtual_orbitals);

    // RI follows the same `two_electron` keyword every other method uses,
    // rather than a pCCD-specific switch. Note that fitting buys less here than
    // in MP2: the amplitude equations touch only pair-diagonal integrals, two
    // N x N matrices, so the N^3 tensors of the *orbital gradient* are the only
    // large objects RI actually relieves.
    let fitted = matches!(cli.two_electron, TwoElectronChoice::Rijk);
    let result = if fitted {
        let auxiliary = match cli.pccd_auxiliary_basis.as_deref() {
            Some(name) => name.to_string(),
            None => {
                let orbital_basis = cli.basis.as_deref().ok_or_else(|| {
                    anyhow::anyhow!(
                        "fitted pCCD needs an auxiliary basis; give the orbital basis so that \
                         `<basis>-rifit` can be resolved"
                    )
                })?;
                auxiliary_basis_for(orbital_basis)?
            }
        };
        println!("Two-electron integrals:     RI, auxiliary basis {auxiliary}");
        let provider = InCoreRiJk::with_memory_budget(
            mol,
            &auxiliary,
            rhf_options.basis_representation,
            options.max_memory_mb,
        )?;
        if cli.pccd.orbital_optimisation {
            closed_shell_oo_pccd_fitted(&rhf, &provider, &options)?
        } else {
            closed_shell_pccd_fitted(&rhf, &provider, &options)?
        }
    } else if cli.pccd.orbital_optimisation {
        closed_shell_oo_pccd(&rhf, &options)?
    } else {
        closed_shell_pccd(&rhf, &options)?
    };

    let p_half = &rhf.density * 0.5;
    print_dipole_moment(mol, rhf_options.basis_representation, &p_half, &p_half)?;
    let reference = rhf.to_orbital_reference(mol)?;
    run_reference_population_and_localization(mol, cli, &reference)?;
    cli::energy_ledger::record("pCCD", result.total_energy);
    Ok(())
}

/// Conventional restricted MP2 with a common frozen core for the energy,
/// response derivatives and numerical-gradient control stencil.
fn run_mp2(mol: &mut Molecule, cli: &Cli) -> Result<()> {
    require_closed_shell_reference(cli, "mp2")?;
    let rhf_options = rhf_options_from_cli(cli);
    let mut rhf = restricted_hartree_fock(mol, &rhf_options)?;
    // Freeze orbitals only in the PT2 pair space. All occupied orbitals
    // participate in the SCF solution and its response.
    let frozen = cli.mp2_frozen_core.frozen_occupied(mol, rhf.occupied_orbitals)?;
    records::scf(rhf.total_energy, rhf.iterations, None);
    records::correlation(frozen, None);
    cli::pt2::print_frozen_core("MP2", frozen, cli.mp2_frozen_core);
    if cli.gradient && cli.two_electron == TwoElectronChoice::Rijk {
        return cli::pt2::fitted_reference_gradient(mol, cli, &rhf, &rhf_options, frozen, None);
    }
    // The energy-only fitted path changes the reference but retains the
    // conventional MP2 (ia|jb) numerator and fitted orbital denominators.
    let max_memory_mb = if cli.two_electron == TwoElectronChoice::Rijk {
        let (ao, scratch) = behemoth::hamiltonian::hartree_fock::conventional_eris_after_rijk(
            mol, &rhf_options, rhf.overlap.nrows(),
        )?;
        rhf.packed_ao_electron_repulsion_integrals = Some(ao);
        scratch
    } else {
        rhf_options.max_memory_mb
    };
    let mp2_options = Mp2Options {
        frozen_occupied_orbitals: frozen,
        max_memory_mb,
        ..Mp2Options::default()
    };

    if cli.gradient {
        let gradient_options = Mp2GradientOptions::default();
        let result = closed_shell_mp2_gradient(mol, &rhf, &mp2_options, &gradient_options)?;
        cli::energy_ledger::record("MP2", result.mp2.total_energy);
        if cli.natural_orbitals {
            print_mp2_natural_orbitals(&result.relaxed_density, &rhf.overlap)?;
        }
    } else {
        let result = closed_shell_mp2(&rhf, &mp2_options)?;
        cli::energy_ledger::record("MP2", result.total_energy);
        let p_half = &rhf.density * 0.5;
        print_dipole_moment(mol, rhf_options.basis_representation, &p_half, &p_half)?;
        print_ts_dispersion(mol, rhf_options.basis_representation, &p_half, &p_half)?;
        let reference = rhf.to_orbital_reference(mol)?;
        run_reference_population_and_localization(mol, cli, &reference)?;
        if cli.natural_orbitals {
            let silent_gradient_options = Mp2GradientOptions {
                verbosity: 0,
                ..Mp2GradientOptions::default()
            };
            let gradient_result =
                closed_shell_mp2_gradient(mol, &rhf, &mp2_options, &silent_gradient_options)?;
            print_mp2_natural_orbitals(&gradient_result.relaxed_density, &rhf.overlap)?;
        }
        if cli.hessian || cli.freq {
            let reference_energy = result.total_energy;
            if use_analytical_hf_hessian(mol, cli, &rhf_options) {
                let h = behemoth::correlation::mp2::closed_shell_mp2_hessian(
                    mol, &rhf, &rhf_options, &mp2_options,
                )?;
                return cli::pt2::report(mol, cli, "MP2", reference_energy, h);
            }
            // Numerical IR uses the total relaxed MP2 density, including
            // the response of the frozen and active orbitals.
            let gradient_options = Mp2GradientOptions { verbosity: 0, ..Default::default() };
            let mut quiet = rhf_options.clone();
            quiet.verbosity = 0;
            let response = |m: &mut Molecule| -> Result<behemoth::correlation::mp2::Mp2GradientResult> {
                let scf = restricted_hartree_fock(m, &quiet)?;
                Ok(closed_shell_mp2_gradient(m, &scf, &mp2_options, &gradient_options)?)
            };
            run_numerical_hessian_and_frequencies(
                mol,
                cli,
                reference_energy,
                |m| Ok(response(&mut m.clone())?.gradient),
                |m| {
                    let mut m = m.clone();
                    let p = response(&mut m)?.relaxed_density * 0.5;
                    Ok(ab_initio_dipole_moment(&mut m, quiet.basis_representation, &p, &p)?.mu_total)
                },
            )?;
        }
    }
    Ok(())
}

/// `method = UHF UNOSLGPT2`: geminal PT2 on the natural orbitals of an
/// M_S = 0 UHF determinant.
fn run_unoslgpt2(mol: &mut Molecule, cli: &Cli) -> Result<()> {
    use behemoth::correlation::unoslgpt::{
        unoslgpt, OccupiedOrbitalChoice, UnoslgptIntegrals, UnoslgptOptions, VirtualPartitioning,
    };

    if cli.gradient || cli.hessian || cli.freq {
        bail!("UNOSLGPT2 has no analytic gradient, so gradient, hessian and freq are not supported");
    }
    if mol.multi != 1 {
        bail!(
            "UNOSLGPT2 is built on an M_S = 0 UHF determinant: use multi = 1, and `@unoslgpt state = triplet` \
             for the M_S = 0 component of the triplet"
        );
    }
    let settings = &cli.unoslgpt;
    let lower = |v: &Option<String>| v.as_deref().map(|s| s.trim().to_ascii_lowercase());
    let triplet = match lower(&settings.state).as_deref() {
        None | Some("singlet") => false,
        Some("triplet") => true,
        Some(other) => bail!("@unoslgpt state must be singlet or triplet, not `{other}`"),
    };
    let occupied_orbitals = match lower(&settings.orbitals).as_deref() {
        None | Some("pseudocanonical" | "pseudo-canonical" | "pseudo_canonical" | "canonical") => {
            OccupiedOrbitalChoice::PseudoCanonical
        }
        Some("boys" | "localized" | "localised") => OccupiedOrbitalChoice::Boys,
        Some(other) => bail!("@unoslgpt orbitals must be pseudocanonical or boys, not `{other}`"),
    };
    let (virtual_partitioning, both) = match lower(&settings.virtual_partitioning).as_deref() {
        None | Some("v1") => (VirtualPartitioning::V1, false),
        Some("v2") => (VirtualPartitioning::V2, false),
        Some("both") => (VirtualPartitioning::V1, true),
        Some(other) => bail!("@unoslgpt virtual must be v1, v2 or both, not `{other}`"),
    };
    let integrals = match lower(&settings.integrals).as_deref() {
        None | Some("cholesky" | "cd" | "exact") => {
            UnoslgptIntegrals::Cholesky(settings.cholesky_threshold.unwrap_or(1.0e-9))
        }
        Some("ri") => UnoslgptIntegrals::Ri(
            settings
                .auxiliary_basis
                .clone()
                .unwrap_or_else(|| "def2-universal-jkfit".to_string()),
        ),
        Some(other) => bail!("@unoslgpt integrals must be cholesky or ri, not `{other}`"),
    };
    let mut scf = rhf_options_from_cli(cli);
    // The method needs a broken-symmetry UHF; mix the guess unless the input
    // says otherwise (`@scf guess_mix = false`).
    if cli.ab_initio_scf.uhf_guess_mix.is_none() {
        scf.uhf_guess_mix = true;
    }
    let uhf = unrestricted_hartree_fock(mol, &scf)?;
    if !uhf.converged {
        bail!("the UNOSLGPT2 UHF reference did not converge");
    }
    let options = UnoslgptOptions {
        split_threshold: settings.threshold.unwrap_or(0.02),
        occupied_orbitals,
        virtual_partitioning,
        triplet,
        integrals,
        frozen_core_pairs: match settings.frozen_core {
            Some(policy) => policy.frozen_occupied(mol, uhf.beta_electrons)?,
            None => 0,
        },
        report_both_partitionings: both,
        verbosity: cli.verbosity.max(1),
        ..UnoslgptOptions::default()
    };
    let result = unoslgpt(mol, &uhf, &options)?;
    let total = match virtual_partitioning {
        VirtualPartitioning::V1 => result.total_energy_v1,
        VirtualPartitioning::V2 => result.total_energy_v2,
    }
    .unwrap_or(result.static_energy);
    // Keep both optional partitionings separate. Only the selected total
    // includes the virtual correction requested by this job (energies in Eh).
    records::collect(|out| {
        out.insert("energy_hartree".into(), serde_json::json!(total));
        out.insert("reference_energy_hartree".into(), serde_json::json!(result.uhf_energy));
        out.insert("unoslgpt2".into(), serde_json::json!({
            "spin": if triplet { "triplet" } else { "singlet" },
            "uhf_spin_squared": result.uhf_spin_squared,
            "slg_spin_squared": result.slg_spin_squared,
            "slg_energy_hartree": result.slg_energy,
            "static_energy_hartree": result.static_energy,
            "v1_energy_hartree": result.total_energy_v1,
            "v2_energy_hartree": result.total_energy_v2,
        }));
    });
    println!();
    println!(
        "Total UNOSLGPT2 energy ({}, {}):  {:.10} Eh",
        if triplet { "triplet" } else { "singlet" },
        match virtual_partitioning {
            VirtualPartitioning::V1 => "V1",
            VirtualPartitioning::V2 => "V2",
        },
        total
    );
    mol.energy = total;
    Ok(())
}

/// Correlation-only RI-MP2 on a conventional RHF determinant. The
/// auxiliary basis and frozen selection remain fixed for all derivatives.
fn run_ri_mp2(mol: &mut Molecule, cli: &Cli) -> Result<()> {
    require_closed_shell_reference(cli, "ri-mp2")?;
    let basis = cli
        .basis
        .as_deref()
        .expect("--basis is required for ri-mp2 and was already validated in run()");
    let auxiliary_basis = match &cli.ri_mp2_auxiliary_basis {
        Some(basis) => basis.clone(),
        None => auxiliary_basis_for(basis)?,
    };

    let rhf_options = rhf_options_from_cli(cli);
    let ri_mp2_options = RiMp2Options {
        auxiliary_basis,
        frozen_core: cli.mp2_frozen_core.into(),
        max_memory_mb: rhf_options.max_memory_mb,
        ..RiMp2Options::default()
    };
    print_two_electron_model(cli);

    let rhf = restricted_hartree_fock(mol, &rhf_options)?;
    let frozen = cli.mp2_frozen_core.frozen_occupied(mol, rhf.occupied_orbitals)?;
    records::scf(rhf.total_energy, rhf.iterations, None);
    records::correlation(frozen, Some(&ri_mp2_options.auxiliary_basis));
    cli::pt2::print_frozen_core("RI-MP2", frozen, cli.mp2_frozen_core);

    if cli.gradient && cli.two_electron == TwoElectronChoice::Rijk {
        return cli::pt2::fitted_reference_gradient(
            mol, cli, &rhf, &rhf_options, frozen, Some(&ri_mp2_options),
        );
    }

    if cli.gradient {
        let gradient_options = Mp2GradientOptions::default();
        let result = closed_shell_frozen_core_ri_mp2_gradient(
            mol,
            &rhf,
            &ri_mp2_options,
            &gradient_options,
        )?;
        cli::energy_ledger::record("RI-MP2", result.mp2_gradient.mp2.total_energy);
        if cli.natural_orbitals {
            print_mp2_natural_orbitals(&result.mp2_gradient.relaxed_density, &rhf.overlap)?;
        }
    } else {
        let result = closed_shell_frozen_core_ri_mp2(mol, &rhf, &ri_mp2_options)?;
        cli::energy_ledger::record("RI-MP2", result.mp2.total_energy);
        let p_half = &rhf.density * 0.5;
        print_dipole_moment(mol, rhf_options.basis_representation, &p_half, &p_half)?;
        print_ts_dispersion(mol, rhf_options.basis_representation, &p_half, &p_half)?;
        let reference = rhf.to_orbital_reference(mol)?;
        run_reference_population_and_localization(mol, cli, &reference)?;
        if cli.natural_orbitals {
            let silent_gradient_options = Mp2GradientOptions {
                verbosity: 0,
                ..Mp2GradientOptions::default()
            };
            let gradient_result = closed_shell_frozen_core_ri_mp2_gradient(
                mol,
                &rhf,
                &ri_mp2_options,
                &silent_gradient_options,
            )?;
            print_mp2_natural_orbitals(
                &gradient_result.mp2_gradient.relaxed_density,
                &rhf.overlap,
            )?;
        }
        if cli.hessian || cli.freq {
            let reference_energy = result.mp2.total_energy;
            if use_analytical_hf_hessian(mol, cli, &rhf_options) {
                let h = behemoth::correlation::ri_mp2::closed_shell_frozen_core_ri_mp2_hessian(
                    mol, &rhf, &rhf_options, &ri_mp2_options,
                )?;
                return cli::pt2::report(mol, cli, "RI-MP2", reference_energy, h);
            }
            // Numerical IR uses the total relaxed RI-MP2 density, including
            // the response of the frozen and active orbitals.
            let gradient_options = Mp2GradientOptions { verbosity: 0, ..Default::default() };
            let mut quiet = rhf_options.clone();
            quiet.verbosity = 0;
            let response = |m: &mut Molecule| -> Result<behemoth::correlation::mp2::Mp2GradientResult> {
                let scf = restricted_hartree_fock(m, &quiet)?;
                Ok(closed_shell_frozen_core_ri_mp2_gradient(m, &scf, &ri_mp2_options, &gradient_options)?.mp2_gradient)
            };
            run_numerical_hessian_and_frequencies(
                mol,
                cli,
                reference_energy,
                |m| Ok(response(&mut m.clone())?.gradient),
                |m| {
                    let mut m = m.clone();
                    let p = response(&mut m)?.relaxed_density * 0.5;
                    Ok(ab_initio_dipole_moment(&mut m, quiet.basis_representation, &p, &p)?.mu_total)
                },
            )?;
        }
    }
    Ok(())
}

/// Picks the correlation-fitting auxiliary basis matching an AO basis from
/// the cc-pVXZ or def2-X families by the project's own file-naming
/// convention (`<basis>-rifit`), so RI-MP2 never requires the auxiliary
/// basis to be given explicitly for those families (aug-cc-pVXZ included:
/// its `-rifit` files are Weigend's aug-cc-pVXZ-RI sets).
fn auxiliary_basis_for(basis: &str) -> Result<String> {
    let normalized = basis.to_ascii_lowercase();
    let candidate = format!("{normalized}-rifit");
    if behemoth::basis::data(&candidate, behemoth::basis::Role::Auxiliary).is_ok() {
        Ok(candidate)
    } else {
        bail!(
            "no automatic RI correlation auxiliary basis is known for `{normalized}`; automatic \
             selection currently covers the cc-pVXZ, aug-cc-pVXZ and def2-X basis families \
             (looked for `{candidate}` in the basis directory)"
        );
    }
}

fn run_native_dft(
    mol: &mut Molecule,
    cli: &Cli,
    functional: FunctionalChoice,
    unrestricted: bool,
) -> Result<()> {
    print_two_electron_model(cli);
    if cli.stda || cli.stddft {
        bail!(
            "sTDA/sTDDFT on normal DFT requires a global-hybrid functional; choose for example --functional bhlyp or pbe0"
        );
    }
    let mut options = RksOptions {
        scf_direct_minimisation_fallback: !cli.no_scf_fallback,
        scf_stall: cli.scf_stall.clone(),
        minus_one_electron_guess: cli.minus_1electron_guess,
        minus_one_electron_guess_basis: cli
            .minus_1electron_guess_basis
            .clone()
            .unwrap_or_else(|| MINUS_ONE_ELECTRON_GUESS_BASIS.to_string()),
        max_memory_mb: cli
            .max_memory_mb
            .unwrap_or_else(|| RksOptions::default().max_memory_mb),
        basis_representation: RhfBasisRepresentation::Spherical,
        eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
        two_electron_mode: dft_two_electron_mode_from_cli(cli),
        evaluate_rijk_reference_exchange: false,
        range_cholesky_threshold: cli.dft_cholesky_threshold,
        molecular_corrections: dft_corrections_from_cli(cli, mol)?,
        grid: cli.dft_grid.clone(),
        corrected_grid: cli.corrected_grid,
        nonlocal: behemoth::correlation::dft::vv10_integrator::NonlocalOptions {enabled:true,grid:cli.nlc_grid.clone()},
        grid_response: true,
        verbosity: cli.verbosity.max(1),
        functional: match functional {
            FunctionalChoice::Svwn5 => LdaFunctionalChoice::Svwn5,
            FunctionalChoice::SlaterPw92 => LdaFunctionalChoice::SlaterPw92,
            FunctionalChoice::Svwn5Legacy => LdaFunctionalChoice::Svwn5Legacy,
            FunctionalChoice::SlaterPw92Legacy => LdaFunctionalChoice::SlaterPw92Legacy,
            FunctionalChoice::Pbe => LdaFunctionalChoice::default(),
        },
        ..RksOptions::default()
    };
    cli::direct_scf::apply(cli, &mut options);
    apply_ab_initio_scf_overrides(
        &cli.ab_initio_scf,
        &mut options.max_iterations,
        &mut options.energy_tolerance,
        &mut options.density_tolerance,
        &mut options.orbital_gradient_tolerance,
        &mut options.density_damping,
        &mut options.diis_subspace,
        &mut options.scf_accelerator,
    );
    apply_ab_initio_scf_convergence_overrides(
        &cli.ab_initio_scf,
        &mut options.initial_guess,
        &mut options.level_shift,
    );

    match functional {
        FunctionalChoice::Svwn5
        | FunctionalChoice::SlaterPw92
        | FunctionalChoice::Svwn5Legacy
        | FunctionalChoice::SlaterPw92Legacy => {
            // These aliases enter a separate LDA driver. Its production
            // choices use the same LibXC kernels as the explicit pairs.
            #[cfg(feature = "libxc")]
            let cpks_lda = match options.functional {
                LdaFunctionalChoice::Svwn5 => Some("lda_x+lda_c_vwn"),
                LdaFunctionalChoice::SlaterPw92 => Some("lda_x+lda_c_pw"),
                LdaFunctionalChoice::Svwn5Legacy | LdaFunctionalChoice::SlaterPw92Legacy => None,
            }
            .filter(|spec| {
                (cli.hessian || cli.freq) && use_analytical_ks_hessian(mol, cli, &options, spec)
            });
            if unrestricted {
                if cli.gradient {
                    let _result = mol.density_functional_unrestricted_gradient(&options)?;
                    cli::embedding::finish_gradient(cli, _result.embedding.as_ref())?;
                    cli::embedding::write_engrad(cli, _result.uks.total_energy, &_result.gradient)?;
                } else {
                    let result = mol.density_functional_unrestricted(&options)?;
                    records::scf(result.total_energy, result.iterations, Some(result.grid_points));
                    cli::exact_response::run_uks(mol, cli, &result, &options)?;
                    // One hook, not two: this block carried a duplicate that ran
                    // the whole GW (and therefore BSE) calculation twice on UKS.
                    if cli.gw.any_requested() {
                        cli::gw_runner::run_unrestricted_kohn_sham(mol, cli, &result)?;
                    }
                    if cli.casci {
                        run_uks_casci_from_cli(mol, cli, &result)?;
                    }
                    print_dipole_moment(
                        mol,
                        options.basis_representation,
                        &result.alpha_density,
                        &result.beta_density,
                    )?;
                    print_ts_dispersion(
                        mol,
                        options.basis_representation,
                        &result.alpha_density,
                        &result.beta_density,
                    )?;
                    let reference = result.to_orbital_reference(mol)?;
                    run_reference_population_and_localization(mol, cli, &reference)?;
                    if cli.hessian || cli.freq {
                        #[cfg(feature = "libxc")]
                        if let Some(spec) = cpks_lda {
                            let h = mol.density_functional_unrestricted_libxc_hessian_from_result(
                                &options, spec, &result,
                            )?;
                            return report_scf_hessian(mol, cli, &h, "UKS", "CPKS");
                        }
                        let reference_energy = result.total_energy;
                        run_numerical_hessian_and_frequencies(
                            mol,
                            cli,
                            reference_energy,
                            |d| {
                                let mut d = d.clone();
                                Ok(d.density_functional_unrestricted_gradient(&options)?
                                    .gradient)
                            },
                            |d| {
                                let mut d = d.clone();
                                let r = d.density_functional_unrestricted(&options)?;
                                Ok(ab_initio_dipole_moment(
                                    &mut d,
                                    options.basis_representation,
                                    &r.alpha_density,
                                    &r.beta_density,
                                )?
                                .mu_total)
                            },
                        )?;
                    }
                }
                return Ok(());
            }
            if cli.gradient {
                let _result = mol.density_functional_closed_shell_gradient(&options)?;
                cli::embedding::finish_gradient(cli, _result.embedding.as_ref())?;
                cli::embedding::write_engrad(cli, _result.rks.total_energy, &_result.gradient)?;
            } else {
                let result = mol.density_functional_closed_shell(&options)?;
                records::scf(result.total_energy, result.iterations, Some(result.grid_points));
                cli::exact_response::run_rks(mol, cli, &result, &options)?;
                print_closed_shell_dipole_moment(
                    mol,
                    options.basis_representation,
                    &result.density,
                )?;
                print_closed_shell_ts_dispersion(
                    mol,
                    options.basis_representation,
                    &result.density,
                )?;
                // One hook, not two: this block carried a duplicate that ran
                // the whole GW (and therefore BSE) calculation twice.
                if cli.gw.any_requested() {
                    cli::gw_runner::run_restricted_kohn_sham(mol, cli, &result)?;
                }
                if cli.casci {
                    run_rks_casci_from_cli(mol, cli, &result)?;
                }
                let reference = result.to_orbital_reference(mol)?;
                run_reference_population_and_localization(mol, cli, &reference)?;
                if cli.hessian || cli.freq {
                    #[cfg(feature = "libxc")]
                    if let Some(spec) = cpks_lda {
                        let h = mol.density_functional_closed_shell_libxc_hessian_from_result(
                            &options, spec, &result,
                        )?;
                        return report_scf_hessian(mol, cli, &h, "RKS", "CPKS");
                    }
                    let reference_energy = result.total_energy;
                    run_numerical_hessian_and_frequencies(
                        mol,
                        cli,
                        reference_energy,
                        |d| {
                            let mut d = d.clone();
                            Ok(d.density_functional_closed_shell_gradient(&options)?
                                .gradient)
                        },
                        |d| {
                            let mut d = d.clone();
                            let r = d.density_functional_closed_shell(&options)?;
                            let p_half = &r.density * 0.5;
                            Ok(ab_initio_dipole_moment(
                                &mut d,
                                options.basis_representation,
                                &p_half,
                                &p_half,
                            )?
                            .mu_total)
                        },
                    )?;
                }
            }
        }
        FunctionalChoice::Pbe => {
            if unrestricted {
                if cli.gradient {
                    let _result = mol.density_functional_unrestricted_gga_gradient(
                        &options,
                        Pbe,
                        "PBE-LEGACY",
                    )?;
                    cli::embedding::finish_gradient(cli, _result.embedding.as_ref())?;
                    cli::embedding::write_engrad(cli, _result.uks.total_energy, &_result.gradient)?;
                } else {
                    let result =
                        mol.density_functional_unrestricted_gga(&options, Pbe, "PBE-LEGACY")?;
                    if cli.casci {
                        run_uks_casci_from_cli(mol, cli, &result)?;
                    }
                    print_dipole_moment(
                        mol,
                        options.basis_representation,
                        &result.alpha_density,
                        &result.beta_density,
                    )?;
                    print_ts_dispersion(
                        mol,
                        options.basis_representation,
                        &result.alpha_density,
                        &result.beta_density,
                    )?;
                    let reference = result.to_orbital_reference(mol)?;
                    run_reference_population_and_localization(mol, cli, &reference)?;
                    if cli.hessian || cli.freq {
                        let reference_energy = result.total_energy;
                        run_numerical_hessian_and_frequencies(
                            mol,
                            cli,
                            reference_energy,
                            |d| {
                                let mut d = d.clone();
                                Ok(d.density_functional_unrestricted_gga_gradient(
                                    &options,
                                    Pbe,
                                    "PBE-LEGACY",
                                )?
                                .gradient)
                            },
                            |d| {
                                let mut d = d.clone();
                                let r = d.density_functional_unrestricted_gga(
                                    &options,
                                    Pbe,
                                    "PBE-LEGACY",
                                )?;
                                Ok(ab_initio_dipole_moment(
                                    &mut d,
                                    options.basis_representation,
                                    &r.alpha_density,
                                    &r.beta_density,
                                )?
                                .mu_total)
                            },
                        )?;
                    }
                }
                return Ok(());
            }
            if cli.gradient {
                let _result =
                    mol.density_functional_closed_shell_gga_gradient(&options, Pbe, "PBE-LEGACY")?;
                cli::embedding::finish_gradient(cli, _result.embedding.as_ref())?;
                cli::embedding::write_engrad(cli, _result.rks.total_energy, &_result.gradient)?;
            } else {
                let result = mol.density_functional_closed_shell_pbe(&options)?;
                records::scf(result.total_energy, result.iterations, Some(result.grid_points));
                print_closed_shell_dipole_moment(
                    mol,
                    options.basis_representation,
                    &result.density,
                )?;
                print_closed_shell_ts_dispersion(
                    mol,
                    options.basis_representation,
                    &result.density,
                )?;
                if cli.casci {
                    run_rks_casci_from_cli(mol, cli, &result)?;
                }
                let reference = result.to_orbital_reference(mol)?;
                run_reference_population_and_localization(mol, cli, &reference)?;
                if cli.hessian || cli.freq {
                    let reference_energy = result.total_energy;
                    run_numerical_hessian_and_frequencies(
                        mol,
                        cli,
                        reference_energy,
                        |d| {
                            let mut d = d.clone();
                            Ok(d.density_functional_closed_shell_gga_gradient(
                                &options,
                                Pbe,
                                "PBE-LEGACY",
                            )?
                            .gradient)
                        },
                        |d| {
                            let mut d = d.clone();
                            let r = d.density_functional_closed_shell_pbe(&options)?;
                            let p_half = &r.density * 0.5;
                            Ok(ab_initio_dipole_moment(
                                &mut d,
                                options.basis_representation,
                                &p_half,
                                &p_half,
                            )?
                            .mu_total)
                        },
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn print_two_electron_model(cli: &Cli) {
    match cli.two_electron {
        TwoElectronChoice::Exact => {}
        TwoElectronChoice::Rijk => {
            println!("Two-electron approximation: RI-JK");
            println!("J/K auxiliary basis:        {}", cli.jk_basis);
        }
    }
}

#[cfg(feature = "libxc")]
fn run_rks_simplified_response(
    molecule: &mut Molecule,
    cli: &Cli,
    rks: &RksResult,
    functional_name: &str,
) -> Result<()> {
    if !cli.stda && !cli.stddft {
        return Ok(());
    }
    let options = dft_simplified_response_options(cli, rks.exact_exchange_fraction);

    let response = stddft_spectrum_from_rks(molecule, rks, options, functional_name)?;
    response.print_report();
    let path = match response.response_mode {
        StddftResponseMode::Stda => "stda_spectrum.dat",
        StddftResponseMode::Stddft => "stddft_spectrum.dat",
    };
    write_stddft_spectrum_file(&response, path)
}

#[cfg(feature = "libxc")]
fn run_uks_simplified_response(
    molecule: &mut Molecule,
    cli: &Cli,
    uks: &UksResult,
    functional_name: &str,
) -> Result<()> {
    if !cli.stda && !cli.stddft {
        return Ok(());
    }
    let options = dft_simplified_response_options(cli, uks.exact_exchange_fraction);
    let response = stddft_spectrum_from_uks(molecule, uks, options, functional_name)?;
    response.print_report();
    let path = match response.response_mode {
        StddftResponseMode::Stda => "stda_spectrum.dat",
        StddftResponseMode::Stddft => "stddft_spectrum.dat",
    };
    write_unrestricted_stddft_spectrum_file(&response, path)
}

#[cfg(feature = "libxc")]
fn dft_simplified_response_options(cli: &Cli, exact_exchange: f64) -> StddftOptions {
    let response_mode = if cli.stddft {
        StddftResponseMode::Stddft
    } else {
        StddftResponseMode::Stda
    };
    let mut options = StddftOptions::for_global_hybrid(exact_exchange, response_mode);
    options.number_of_roots = Some(cli.stda_roots);
    options.chemical_labels = cli.stda_chemical_labels;
    if let Some(emax_ev) = cli.stddft_emax_ev {
        options.spectral_range_ev = emax_ev;
    }

    let custom_pair = cli.stddft_y_j.zip(cli.stddft_y_k);
    match cli.stddft_damping {
        None if custom_pair.is_none() => {}
        Some(StddftKernelParameterization::GlobalHybridDft) => {}
        Some(StddftKernelParameterization::StdaXtb) => {
            options.y_j = 4.0;
            options.y_k = 2.0;
            options.kernel_parameterization = StddftKernelParameterization::StdaXtb;
            options.apply_local_correction = true;
        }
        Some(StddftKernelParameterization::Custom) | None => {
            let (y_j, y_k) = custom_pair.expect("custom damping pair is validated by the CLI");
            options.y_j = y_j;
            options.y_k = y_k;
            options.kernel_parameterization = StddftKernelParameterization::Custom;
        }
    }
    options
}

/// Runs a LibXC-assembled method, printing `display_name` as `FUNCTIONAL`
/// rather than the raw `gga_x_*`/`gga_c_*` assembly, so a name resolved from
/// `named_libxc_method` (e.g. `BLYP`) is what a user sees, not the internal
/// spec that produced it.
fn run_dft_libxc_spec_named(
    mol: &mut Molecule,
    cli: &Cli,
    spec: &str,
    display_name: &str,
    unrestricted: bool,
) -> Result<()> {
    print_two_electron_model(cli);
    #[cfg(feature = "libxc")]
    {
        use behemoth::correlation::dft::functionals::libxc_semilocal_family;

        let _family = libxc_semilocal_family(spec)?;
        let mut options = RksOptions {
            scf_direct_minimisation_fallback: !cli.no_scf_fallback,
            scf_stall: cli.scf_stall.clone(),
            minus_one_electron_guess: cli.minus_1electron_guess,
            minus_one_electron_guess_basis: cli
                .minus_1electron_guess_basis
                .clone()
                .unwrap_or_else(|| MINUS_ONE_ELECTRON_GUESS_BASIS.to_string()),
            max_memory_mb: cli
                .max_memory_mb
                .unwrap_or_else(|| RksOptions::default().max_memory_mb),
            basis_representation: RhfBasisRepresentation::Spherical,
            eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
            two_electron_mode: dft_two_electron_mode_from_cli(cli),
            evaluate_rijk_reference_exchange: false,
        range_cholesky_threshold: cli.dft_cholesky_threshold,
            molecular_corrections: dft_corrections_from_cli(cli, mol)?,
            grid: cli.dft_grid.clone(),
            corrected_grid: cli.corrected_grid,
        nonlocal: behemoth::correlation::dft::vv10_integrator::NonlocalOptions {enabled:true,grid:cli.nlc_grid.clone()},
            grid_response: true,
            functional_display_name: Some(display_name.to_string()),
            verbosity: cli.verbosity.max(1),
            ..RksOptions::default()
        };
        cli::direct_scf::apply(cli, &mut options);
        apply_ab_initio_scf_overrides(
            &cli.ab_initio_scf,
            &mut options.max_iterations,
            &mut options.energy_tolerance,
            &mut options.density_tolerance,
            &mut options.orbital_gradient_tolerance,
            &mut options.density_damping,
            &mut options.diis_subspace,
            &mut options.scf_accelerator,
        );
        apply_ab_initio_scf_convergence_overrides(
            &cli.ab_initio_scf,
            &mut options.initial_guess,
            &mut options.level_shift,
        );
        if unrestricted {
            if cli.gradient {
                let _result = mol.density_functional_unrestricted_libxc_gradient(&options, spec)?;
                cli::embedding::finish_gradient(cli, _result.embedding.as_ref())?;
                cli::embedding::write_engrad(cli, _result.uks.total_energy, &_result.gradient)?;
            } else {
                let result = mol.density_functional_unrestricted_libxc(&options, spec)?;
                records::scf(result.total_energy, result.iterations, Some(result.grid_points));
                if cli.casci {
                    run_uks_casci_from_cli(mol, cli, &result)?;
                }
                run_uks_simplified_response(mol, cli, &result, display_name)?;
                cli::exact_response::run_uks(mol, cli, &result, &options)?;
                if cli.gw.any_requested() {
                    cli::gw_runner::run_unrestricted_kohn_sham(mol, cli, &result)?;
                }
                print_dipole_moment(
                    mol,
                    options.basis_representation,
                    &result.alpha_density,
                    &result.beta_density,
                )?;
                print_ts_dispersion(
                    mol,
                    options.basis_representation,
                    &result.alpha_density,
                    &result.beta_density,
                )?;
                let reference = result.to_orbital_reference(mol)?;
                run_reference_population_and_localization(mol, cli, &reference)?;
                if cli.hessian || cli.freq {
                    if use_analytical_ks_hessian(mol, cli, &options, spec) {
                        let h = mol.density_functional_unrestricted_libxc_hessian_from_result(
                            &options, spec, &result,
                        )?;
                        return report_scf_hessian(mol, cli, &h, "UKS", "CPKS");
                    }
                    let reference_energy = result.total_energy;
                    run_numerical_hessian_and_frequencies(
                        mol,
                        cli,
                        reference_energy,
                        |d| {
                            let mut d = d.clone();
                            Ok(
                                d.density_functional_unrestricted_libxc_gradient(&options, spec)?
                                    .gradient,
                            )
                        },
                        |d| {
                            let mut d = d.clone();
                            let r = d.density_functional_unrestricted_libxc(&options, spec)?;
                            Ok(ab_initio_dipole_moment(
                                &mut d,
                                options.basis_representation,
                                &r.alpha_density,
                                &r.beta_density,
                            )?
                            .mu_total)
                        },
                    )?;
                }
            }
            return Ok(());
        }
        if cli.gradient {
            let _result = mol.density_functional_closed_shell_libxc_gradient(&options, spec)?;
            cli::embedding::finish_gradient(cli, _result.embedding.as_ref())?;
            cli::embedding::write_engrad(cli, _result.rks.total_energy, &_result.gradient)?;
        } else {
            let result = mol.density_functional_closed_shell_libxc(&options, spec)?;
            records::scf(result.total_energy, result.iterations, Some(result.grid_points));
            print_closed_shell_dipole_moment(mol, options.basis_representation, &result.density)?;
            print_closed_shell_ts_dispersion(mol, options.basis_representation, &result.density)?;
            if cli.casci {
                run_rks_casci_from_cli(mol, cli, &result)?;
            }
            run_rks_simplified_response(mol, cli, &result, display_name)?;
            cli::exact_response::run_rks(mol, cli, &result, &options)?;
            if cli.gw.any_requested() {
                cli::gw_runner::run_restricted_kohn_sham(mol, cli, &result)?;
            }
            let reference = result.to_orbital_reference(mol)?;
            run_reference_population_and_localization(mol, cli, &reference)?;
            if cli.hessian || cli.freq {
                if use_analytical_ks_hessian(mol, cli, &options, spec) {
                    let h = mol.density_functional_closed_shell_libxc_hessian_from_result(
                        &options, spec, &result,
                    )?;
                    return report_scf_hessian(mol, cli, &h, "RKS", "CPKS");
                }
                let reference_energy = result.total_energy;
                run_numerical_hessian_and_frequencies(
                    mol,
                    cli,
                    reference_energy,
                    |d| {
                        let mut d = d.clone();
                        Ok(
                            d.density_functional_closed_shell_libxc_gradient(&options, spec)?
                                .gradient,
                        )
                    },
                    |d| {
                        let mut d = d.clone();
                        let r = d.density_functional_closed_shell_libxc(&options, spec)?;
                        let p_half = &r.density * 0.5;
                        Ok(ab_initio_dipole_moment(
                            &mut d,
                            options.basis_representation,
                            &p_half,
                            &p_half,
                        )?
                        .mu_total)
                    },
                )?;
            }
        }
        Ok(())
    }
    #[cfg(not(feature = "libxc"))]
    {
        let _ = (mol, cli, spec, display_name, unrestricted);
        bail!(
            "this Behemoth build was compiled without the `libxc` feature; rebuild with the \
             default features (or explicitly `--features libxc`) to use this functional"
        );
    }
}

/// Runs PBEh-3c, exactly mirroring `run_dft_libxc_spec_named`'s SCF/gradient/
/// hessian/dipole/dispersion plumbing, except that the exchange-correlation
/// functional is `Pbeh3cGga` (a hand-reparametrized PBE hybrid) rather than a
/// LibXC spec string, since no LibXC spec expresses PBEh-3c's `kappa`/`mu`/
/// `beta` reparametrization of the inner PBE exchange and correlation pieces.
fn run_pbeh_3c(mol: &mut Molecule, cli: &Cli, unrestricted: bool) -> Result<()> {
    print_two_electron_model(cli);
    #[cfg(feature = "libxc")]
    {
        const DISPLAY_NAME: &str = "PBEh-3c";
        let mut options = RksOptions {
            scf_direct_minimisation_fallback: !cli.no_scf_fallback,
            scf_stall: cli.scf_stall.clone(),
            minus_one_electron_guess: cli.minus_1electron_guess,
            minus_one_electron_guess_basis: cli
                .minus_1electron_guess_basis
                .clone()
                .unwrap_or_else(|| MINUS_ONE_ELECTRON_GUESS_BASIS.to_string()),
            max_memory_mb: cli
                .max_memory_mb
                .unwrap_or_else(|| RksOptions::default().max_memory_mb),
            basis_representation: RhfBasisRepresentation::Spherical,
            eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
            two_electron_mode: dft_two_electron_mode_from_cli(cli),
        range_cholesky_threshold: cli.dft_cholesky_threshold,
            molecular_corrections: dft_corrections_from_cli(cli, mol)?,
            grid: cli.dft_grid.clone(),
            corrected_grid: cli.corrected_grid,
        nonlocal: behemoth::correlation::dft::vv10_integrator::NonlocalOptions {enabled:true,grid:cli.nlc_grid.clone()},
            grid_response: true,
            functional_display_name: Some(DISPLAY_NAME.to_string()),
            verbosity: cli.verbosity.max(1),
            ..RksOptions::default()
        };
        cli::direct_scf::apply(cli, &mut options);
        apply_ab_initio_scf_overrides(
            &cli.ab_initio_scf,
            &mut options.max_iterations,
            &mut options.energy_tolerance,
            &mut options.density_tolerance,
            &mut options.orbital_gradient_tolerance,
            &mut options.density_damping,
            &mut options.diis_subspace,
            &mut options.scf_accelerator,
        );
        apply_ab_initio_scf_convergence_overrides(
            &cli.ab_initio_scf,
            &mut options.initial_guess,
            &mut options.level_shift,
        );
        if unrestricted {
            if cli.gradient {
                let _result = mol.density_functional_unrestricted_pbeh_3c_gradient(&options)?;
                cli::embedding::finish_gradient(cli, _result.embedding.as_ref())?;
                cli::embedding::write_engrad(cli, _result.uks.total_energy, &_result.gradient)?;
            } else {
                let result = mol.density_functional_unrestricted_pbeh_3c(&options)?;
                records::scf(result.total_energy, result.iterations, Some(result.grid_points));
                if cli.casci {
                    run_uks_casci_from_cli(mol, cli, &result)?;
                }
                run_uks_simplified_response(mol, cli, &result, DISPLAY_NAME)?;
                cli::exact_response::run_uks(mol, cli, &result, &options)?;
                if cli.gw.any_requested() {
                    cli::gw_runner::run_unrestricted_kohn_sham(mol, cli, &result)?;
                }
                print_dipole_moment(
                    mol,
                    options.basis_representation,
                    &result.alpha_density,
                    &result.beta_density,
                )?;
                print_ts_dispersion(
                    mol,
                    options.basis_representation,
                    &result.alpha_density,
                    &result.beta_density,
                )?;
                let reference = result.to_orbital_reference(mol)?;
                run_reference_population_and_localization(mol, cli, &reference)?;
                if cli.hessian || cli.freq {
                    if use_analytical_ks_hessian(mol, cli, &options, DISPLAY_NAME) {
                        let h = mol.density_functional_unrestricted_libxc_hessian_from_result(
                            &options, DISPLAY_NAME, &result,
                        )?;
                        return report_scf_hessian(mol, cli, &h, "UKS", "CPKS");
                    }
                    let reference_energy = result.total_energy;
                    run_numerical_hessian_and_frequencies(
                        mol,
                        cli,
                        reference_energy,
                        |d| {
                            let mut d = d.clone();
                            Ok(
                                d.density_functional_unrestricted_pbeh_3c_gradient(&options)?
                                    .gradient,
                            )
                        },
                        |d| {
                            let mut d = d.clone();
                            let r = d.density_functional_unrestricted_pbeh_3c(&options)?;
                            Ok(ab_initio_dipole_moment(
                                &mut d,
                                options.basis_representation,
                                &r.alpha_density,
                                &r.beta_density,
                            )?
                            .mu_total)
                        },
                    )?;
                }
            }
            return Ok(());
        }
        if cli.gradient {
            let _result = mol.density_functional_closed_shell_pbeh_3c_gradient(&options)?;
            cli::embedding::finish_gradient(cli, _result.embedding.as_ref())?;
            cli::embedding::write_engrad(cli, _result.rks.total_energy, &_result.gradient)?;
        } else {
            let result = mol.density_functional_closed_shell_pbeh_3c(&options)?;
            records::scf(result.total_energy, result.iterations, Some(result.grid_points));
            print_closed_shell_dipole_moment(mol, options.basis_representation, &result.density)?;
            print_closed_shell_ts_dispersion(mol, options.basis_representation, &result.density)?;
            if cli.casci {
                run_rks_casci_from_cli(mol, cli, &result)?;
            }
            run_rks_simplified_response(mol, cli, &result, DISPLAY_NAME)?;
            cli::exact_response::run_rks(mol, cli, &result, &options)?;
            if cli.gw.any_requested() {
                cli::gw_runner::run_restricted_kohn_sham(mol, cli, &result)?;
            }
            let reference = result.to_orbital_reference(mol)?;
            run_reference_population_and_localization(mol, cli, &reference)?;
            if cli.hessian || cli.freq {
                if use_analytical_ks_hessian(mol, cli, &options, DISPLAY_NAME) {
                    let h = mol.density_functional_closed_shell_libxc_hessian_from_result(
                        &options, DISPLAY_NAME, &result,
                    )?;
                    return report_scf_hessian(mol, cli, &h, "RKS", "CPKS");
                }
                let reference_energy = result.total_energy;
                run_numerical_hessian_and_frequencies(
                    mol,
                    cli,
                    reference_energy,
                    |d| {
                        let mut d = d.clone();
                        Ok(
                            d.density_functional_closed_shell_pbeh_3c_gradient(&options)?
                                .gradient,
                        )
                    },
                    |d| {
                        let mut d = d.clone();
                        let r = d.density_functional_closed_shell_pbeh_3c(&options)?;
                        let p_half = &r.density * 0.5;
                        Ok(ab_initio_dipole_moment(
                            &mut d,
                            options.basis_representation,
                            &p_half,
                            &p_half,
                        )?
                        .mu_total)
                    },
                )?;
            }
        }
        Ok(())
    }
    #[cfg(not(feature = "libxc"))]
    {
        let _ = (mol, cli, unrestricted);
        bail!(
            "this Behemoth build was compiled without the `libxc` feature; rebuild with the \
             default features (or explicitly `--features libxc`) to use PBEh-3c"
        );
    }
}

/// Resolves `--functional` to one of Behemoth's explicitly selected LDA
/// drivers or legacy native functionals.
fn parse_native_xc(name: &str) -> Option<FunctionalChoice> {
    match name.to_ascii_lowercase().as_str() {
        "svwn5" | "svwn" | "lda" => Some(FunctionalChoice::Svwn5),
        "spw92-lda" | "spw92" | "slater-pw92" => Some(FunctionalChoice::SlaterPw92),
        "svwn5-legacy" | "svwn-legacy" | "native-svwn5" => Some(FunctionalChoice::Svwn5Legacy),
        "spw92-legacy" | "native-spw92" => Some(FunctionalChoice::SlaterPw92Legacy),
        // "pbe" itself now resolves through LibXC (see named_libxc_method);
        // Behemoth's own hand-written PBE is kept available under this
        // explicit legacy name rather than being the default for "pbe".
        "pbe-legacy" | "pbelegacy" | "native-pbe" => Some(FunctionalChoice::Pbe),
        _ => None,
    }
}

fn run_kohn_sham(mol: &mut Molecule, cli: &Cli, unrestricted: bool) -> Result<()> {
    if cli.cdft.is_some() {
        return cli::constrained_dft::run(mol, cli, unrestricted);
    }
    if cli.dft_temperature.is_some() {
        return cli::dft_extensions::run_thermal(mol, cli, unrestricted);
    }
    if cli.dft_tuning.active() {
        return cli::dft_extensions::run_tuning(mol, cli, unrestricted);
    }
    if cli.dft_hf_density {
        return cli::dft_extensions::run_hf_density(mol, cli, unrestricted);
    }
    let requested = cli
        .functional
        .as_deref()
        .expect("RKS/UKS functional presence is validated by Cli::parse");
    if let Some(method) = behemoth::correlation::double_hybrid::DoubleHybridMethod::resolve(requested) {
        return cli::double_hybrid::run(mol, cli, method, unrestricted);
    }
    if cli.exact_response.enabled && (cli.gradient || cli.hessian || cli.freq) {
        if cli.hessian || cli.freq {
            // Retain the requested spectrum and reference analysis. Naked
            // SCF callbacks must never sample this state's force or dipole.
            let mut reference = cli.clone();
            reference.gradient = false;
            reference.hessian = false;
            reference.freq = false;
            run_kohn_sham_reference(mol, &reference, unrestricted, requested)?;
        }
        return cli::excited_state_derivatives::run_excited_state_derivatives(mol, cli);
    }
    run_kohn_sham_reference(mol, cli, unrestricted, requested)
}

/// Dispatch the chosen Kohn-Sham functional for a ground-state calculation
/// or vertical spectrum. Requests for state-specific nuclear derivatives
/// are handled separately by the response gradient driver above.
fn run_kohn_sham_reference(
    mol: &mut Molecule,
    cli: &Cli,
    unrestricted: bool,
    requested: &str,
) -> Result<()> {
    anyhow::ensure!(
        !cli.exact_response.enabled || !(cli.gradient || cli.hessian || cli.freq),
        "TDDFT derivatives require a state-specific gradient and dipole evaluator"
    );
    if let Some(functional) = parse_native_xc(requested) {
        return run_native_dft(mol, cli, functional, unrestricted);
    }
    if is_pbeh_3c_functional(requested) {
        return run_pbeh_3c(mol, cli, unrestricted);
    }
    if let Some(spec) = named_libxc_method(requested) {
        return run_dft_libxc_spec_named(
            mol,
            cli,
            spec,
            &requested.to_ascii_uppercase(),
            unrestricted,
        );
    }
    let spec = requested.strip_prefix("libxc:").unwrap_or(requested);
    run_dft_libxc_spec_named(mol, cli, spec, requested, unrestricted)
}

/// Runs `--method lowspin-roks`: resolves `--functional` to a LibXC GGA or
/// hybrid-GGA functional (the only families validated so far -- see
/// `src/correlation/dft/lowspin_roks/IMPLEMENTATION_AND_VALIDATION_REPORT.md`)
/// and hands off to [`run_lowspin_roks_with_gga_functional`].
fn run_lowspin_roks(mol: &mut Molecule, cli: &Cli) -> Result<()> {
    print_two_electron_model(cli);
    #[cfg(feature = "libxc")]
    {
        use behemoth::correlation::dft::functionals::{
            libxc_semilocal_family, LibxcAssembledGga, LibxcHybridGga, LibxcSemilocalFamily,
        };
        let requested = cli
            .functional
            .as_deref()
            .expect("lowspin-roks functional presence is validated by Cli::parse");
        // Hartree-Fock with the search for the lowest high-spin determinant.
        if cli.method == cli::MethodChoice::Roks && requested.eq_ignore_ascii_case("hf") {
            return run_lowspin_roks_with_gga_functional(
                mol,
                cli,
                behemoth::correlation::dft::functionals::NoSemilocal,
                "HF",
                1.0,
            );
        }
        if parse_native_xc(requested).is_some() {
            bail!(
                "--method {} does not yet support Behemoth's native XC \
                 implementations; use a LibXC functional name instead (e.g. --functional pbe0)",
                cli.method.name()
            );
        }
        if is_pbeh_3c_functional(requested) {
            bail!(
                "--method lowspin-roks does not yet support PBEh-3c; its dispersion/gCP \
                 corrections are not wired into the ROKS energy"
            );
        }
        let spec_string = named_libxc_method(requested)
            .unwrap_or_else(|| requested.strip_prefix("libxc:").unwrap_or(requested));
        let display_name = requested.to_ascii_uppercase();
        match libxc_semilocal_family(spec_string)? {
            LibxcSemilocalFamily::Gga => {
                let functional = LibxcAssembledGga::parse(spec_string)?;
                run_lowspin_roks_with_gga_functional(mol, cli, functional, &display_name, 0.0)
            }
            LibxcSemilocalFamily::HybridGga => {
                let functional = LibxcHybridGga::new(spec_string)?;
                let exact_exchange_fraction = functional.exact_exchange_fraction();
                run_lowspin_roks_with_gga_functional(
                    mol,
                    cli,
                    functional,
                    &display_name,
                    exact_exchange_fraction,
                )
            }
            _ => bail!(
                "--method lowspin-roks currently supports LibXC GGA and hybrid-GGA functionals \
                 only (e.g. pbe, pbe0, b3lyp); `{requested}` resolves to a different functional \
                 family"
            ),
        }
    }
    #[cfg(not(feature = "libxc"))]
    {
        let _ = (mol, cli);
        bail!(
            "this Behemoth build was compiled without the `libxc` feature; rebuild with the \
             default features to use --method lowspin-roks"
        );
    }
}

/// Converges the triplet-like UKS reference (`--multi 3`, validated by
/// `Cli::parse`) to determine the closed/open orbital partition, builds a
/// [`behemoth::correlation::dft::lowspin_roks::RoksContext`] for the same
/// geometry/functional, runs the CLI-selected engine, and prints the result.
#[cfg(feature = "libxc")]
fn run_lowspin_roks_with_gga_functional<F>(
    mol: &mut Molecule,
    cli: &Cli,
    functional: F,
    display_name: &str,
    exact_exchange_fraction: f64,
) -> Result<()>
where
    F: behemoth::correlation::dft::functionals::GgaFunctional + Clone + 'static,
{
    use behemoth::correlation::dft::lowspin_roks::{
        solve as solve_lowspin_roks, RoksContext, RoksSolverOptions, RoksStateSpec,
    };
    use behemoth::correlation::dft::{
        unrestricted_kohn_sham_gga, unrestricted_kohn_sham_hybrid_gga,
    };

    let mut options = RksOptions {
        scf_direct_minimisation_fallback: !cli.no_scf_fallback,
        scf_stall: cli.scf_stall.clone(),
        minus_one_electron_guess: cli.minus_1electron_guess,
        minus_one_electron_guess_basis: cli
            .minus_1electron_guess_basis
            .clone()
            .unwrap_or_else(|| MINUS_ONE_ELECTRON_GUESS_BASIS.to_string()),
        max_memory_mb: cli
            .max_memory_mb
            .unwrap_or_else(|| RksOptions::default().max_memory_mb),
        basis_representation: RhfBasisRepresentation::Spherical,
        eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
        two_electron_mode: dft_two_electron_mode_from_cli(cli),
        range_cholesky_threshold: cli.dft_cholesky_threshold,
        molecular_corrections: MolecularCorrectionOptions::default(),
        grid: cli.dft_grid.clone(),
        nonlocal: behemoth::correlation::dft::vv10_integrator::NonlocalOptions {enabled:true,grid:cli.nlc_grid.clone()},
        grid_response: true,
        functional_display_name: Some(display_name.to_string()),
        verbosity: cli.verbosity.max(1),
        ..RksOptions::default()
    };
    cli::direct_scf::apply(cli, &mut options);
    apply_ab_initio_scf_overrides(
        &cli.ab_initio_scf,
        &mut options.max_iterations,
        &mut options.energy_tolerance,
        &mut options.density_tolerance,
        &mut options.orbital_gradient_tolerance,
        &mut options.density_damping,
        &mut options.diis_subspace,
        &mut options.scf_accelerator,
    );
    apply_ab_initio_scf_convergence_overrides(
        &cli.ab_initio_scf,
        &mut options.initial_guess,
        &mut options.level_shift,
    );

    if cli.method == cli::MethodChoice::Roks {
        use behemoth::correlation::dft::functionals::LibxcHybridGga;
        use behemoth::correlation::dft::highspin_roks::{
            high_spin_roks_with_starts, restricted_open_shell_kohn_sham_gga, StartOrbitals,
        };
        // Hartree-Fock has more stationary determinants of a metal complex
        // than a hybrid functional, so the PBE0 state is one of its starts.
        let mut starts = Vec::new();
        if display_name == "HF" {
            let pbe0 = LibxcHybridGga::new("HYB_GGA_XC_PBEH")?;
            let fraction = pbe0.exact_exchange_fraction();
            let state = restricted_open_shell_kohn_sham_gga(mol, &options, pbe0, "PBE0", fraction)?;
            starts.push(StartOrbitals {
                label: "PBE0 orbitals".to_string(),
                orbitals: state.determinant.molecular_orbitals,
            });
        }
        let result = high_spin_roks_with_starts(
            mol, &options, functional, display_name, exact_exchange_fraction, &starts,
        )?;
    let scf = &result.determinant;
    println!();
    println!("Final high-spin ROKS energy");
    records::collect(|out| {
        out.insert("energy_hartree".into(), serde_json::json!(scf.total_energy));
    });
    println!(
        "  Functional                {} ({:.0}% exact exchange)",
        result.functional,
        100.0 * result.exact_exchange_fraction
    );
    println!(
        "  <S^2>                     {:.4}, one determinant with common orbitals",
        scf.target_spin_squared
    );
    println!("  XC energy:           {:>20.10} Hartree", result.xc_energy);
    println!("  SCF total energy:    {:>20.10} Hartree", scf.total_energy);
    println!(
        "  Iterations, wall time     {}, {:.2} s",
        scf.iterations, scf.wall_time_seconds
    );
        return Ok(());
    }

    // Step 1: converge the triplet reference; its own alpha orbitals already
    // have the closed/open partition the singlet needs, so they become the
    // initial guess with no promotion or transition-orbital construction.
    let reference = if exact_exchange_fraction > 0.0 {
        unrestricted_kohn_sham_hybrid_gga(
            mol,
            &options,
            functional.clone(),
            display_name,
            exact_exchange_fraction,
        )?
    } else {
        unrestricted_kohn_sham_gga(mol, &options, functional.clone(), display_name)?
    };
    if !reference.converged {
        bail!("the lowspin-roks triplet reference did not converge");
    }
    let closed = reference.beta_electrons;
    let open = reference.alpha_electrons - reference.beta_electrons;
    if open != 2 {
        bail!(
            "--method lowspin-roks currently supports exactly two unpaired electrons in the \
             reference state (the requested geometry/charge/multiplicity gives {open}); this is \
             the two-open-orbital singlet case only"
        );
    }
    let spec = RoksStateSpec::two_orbital_singlet(closed)?;
    let initial_orbitals = reference.alpha_molecular_orbitals.clone();

    // Step 2: build the ROKS context for the same geometry/functional/basis.
    let context = RoksContext::new_gga(mol, &options, exact_exchange_fraction, functional)?;
    let overlap = context.overlap().clone();

    // Step 3: run the CLI-selected engine, with any --roks-* overrides applied.
    let mut solver_options = RoksSolverOptions {
        solver: cli.roks_solver,
        // The same switch that governs the direct-minimisation rescue in every
        // other SCF driver. Low-spin ROKS rescues by trying its other engines
        // rather than by changing algorithm, because each of its engines
        // already is a direct minimisation.
        rescue: !cli.no_scf_fallback,
        verbosity: cli.verbosity.max(1),
        ..RoksSolverOptions::default()
    };
    apply_lowspin_roks_overrides(&cli.roks, &mut solver_options);

    let solver_wall_start = Instant::now();
    let solution = solve_lowspin_roks(
        initial_orbitals,
        &overlap,
        &spec,
        &solver_options,
        |orbitals| context.evaluate(orbitals, &spec),
    )?;
    let solver_wall_seconds = solver_wall_start.elapsed().as_secs_f64();

    report_lowspin_solver_result(
        "LOWSPIN-ROKS",
        Some(display_name),
        cli.roks_solver,
        reference.total_energy,
        &solution,
        solver_wall_seconds,
    )
}

/// Runs `--method lowspin-rohf`: the Hartree-Fock analogue of
/// `run_lowspin_roks_with_gga_functional`, converging the UHF triplet
/// reference and running the CLI-selected engine on a
/// [`behemoth::correlation::dft::lowspin_roks::hf_context::RohfContext`]
/// instead of a Kohn-Sham one. No `--functional` is used (validated by
/// `Cli::parse`).
fn run_lowspin_rohf(mol: &mut Molecule, cli: &Cli) -> Result<()> {
    use behemoth::correlation::dft::lowspin_roks::{
        solve as solve_lowspin_roks, RohfContext, RoksSolverOptions, RoksStateSpec,
    };

    let options = rhf_options_from_cli(cli);

    // Step 1: converge the triplet reference; its own alpha orbitals already
    // have the closed/open partition the singlet needs.
    let reference = unrestricted_hartree_fock(mol, &options)?;
    if !reference.converged {
        bail!("the lowspin-rohf triplet reference did not converge");
    }
    let closed = reference.beta_electrons;
    let open = reference.alpha_electrons - reference.beta_electrons;
    if open != 2 {
        bail!(
            "--method lowspin-rohf currently supports exactly two unpaired electrons in the \
             reference state (the requested geometry/charge/multiplicity gives {open}); this is \
             the two-open-orbital singlet case only"
        );
    }
    let spec = RoksStateSpec::two_orbital_singlet(closed)?;
    let initial_orbitals = reference.alpha_molecular_orbitals.clone();

    // Step 2: build the ROHF context for the same geometry/basis.
    let context = RohfContext::new(mol, &options)?;
    let overlap = context.overlap().clone();

    // Step 3: run the CLI-selected engine, with any --roks-* overrides
    // applied -- the same solver options and flags as lowspin-roks, since
    // the solvers are agnostic to the level of theory (see hf_context.rs).
    let mut solver_options = RoksSolverOptions {
        solver: cli.roks_solver,
        ..RoksSolverOptions::default()
    };
    apply_lowspin_roks_overrides(&cli.roks, &mut solver_options);

    let solver_wall_start = Instant::now();
    let solution = solve_lowspin_roks(
        initial_orbitals,
        &overlap,
        &spec,
        &solver_options,
        |orbitals| context.evaluate(orbitals, &spec),
    )?;
    let solver_wall_seconds = solver_wall_start.elapsed().as_secs_f64();

    report_lowspin_solver_result(
        "LOWSPIN-ROHF",
        None,
        cli.roks_solver,
        reference.total_energy,
        &solution,
        solver_wall_seconds,
    )
}

/// Shared result reporting for `run_lowspin_roks_with_gga_functional` and
/// `run_lowspin_rohf`: same engine, same convergence/iteration/gradient
/// diagnostics, differing only in whether a functional label is printed.
fn report_lowspin_solver_result(
    method_label: &str,
    functional_label: Option<&str>,
    roks_solver: RoksSolver,
    reference_total_energy: f64,
    solution: &behemoth::correlation::dft::lowspin_roks::RoksSolverSolution,
    solver_wall_seconds: f64,
) -> Result<()> {
    let engine_label = match roks_solver {
        RoksSolver::Sgm => "SGM",
        RoksSolver::Gfdiis => "GFDIIS",
        RoksSolver::Bfgs => "BFGS",
    };
    let gap_ev = (solution.evaluation.energy - reference_total_energy) * HARTREE_TO_EV;
    records::collect(|out| {
        out.insert("reference_energy_hartree".into(), serde_json::json!(reference_total_energy));
        out.insert("energy_hartree".into(), serde_json::json!(solution.evaluation.energy));
        out.insert("excitation_energy_ev".into(), serde_json::json!(gap_ev));
    });
    print_report_heading(&format!("{method_label} state-specific calculation"));
    println!("Method:                    {method_label}");
    println!("Solver:                    {engine_label}");
    if let Some(functional_label) = functional_label {
        println!("Functional:                {functional_label}");
    }
    println!("Reference triplet energy:  {reference_total_energy:>18.12} Hartree");
    println!("------------------------------------------------------");
    println!(
        "Total energy:              {:>18.12} Hartree",
        solution.evaluation.energy
    );
    println!("======================================================");
    println!("Excitation gap:            {gap_ev:>18.6} eV");
    println!("Converged:                 {}", solution.converged);
    println!("Iterations:                {}", solution.iterations);
    if roks_solver == RoksSolver::Bfgs {
        println!("Collapsed:                 {}", solution.collapsed);
    }
    println!(
        "Maximum absolute gradient: {:.3e}",
        solution.evaluation.max_abs_gradient()
    );
    println!("Solver wall time:          {solver_wall_seconds:.3} s");
    if !solution.converged {
        bail!(
            "the {engine_label} engine did not converge (max|g|={:.3e} after {} iterations)",
            solution.evaluation.max_abs_gradient(),
            solution.iterations
        );
    }
    Ok(())
}

fn functional_name(functional: FunctionalChoice) -> &'static str {
    match functional {
        FunctionalChoice::Svwn5 => "SVWN5-LDA (LibXC)",
        FunctionalChoice::SlaterPw92 => "SPW92-LDA (LibXC)",
        FunctionalChoice::Svwn5Legacy => "SVWN5-LDA-LEGACY",
        FunctionalChoice::SlaterPw92Legacy => "SPW92-LDA-LEGACY",
        FunctionalChoice::Pbe => "PBE-LEGACY",
    }
}

/// Attach the AO basis before building an analytical AO surface for
/// a saddle search or an IRC. A different AO method must never be routed
/// through the semiempirical backend on the strength of the task alone.
fn ao_path_objective(cli: &Cli, mol: Molecule) -> Result<(Molecule, String, GeometryObjective)> {
    let mol = apply_cli_ao_basis(mol, cli)?;
    print_basis_summary(&mol, cli);
    print_two_electron_model(cli);
    let (label, objective) = build_ao_optimizer_objective(mol.clone(), cli)?;
    Ok((mol, label, GeometryObjective::Ao(objective)))
}

/// Follow both mass-weighted downhill paths from a saddle supplied in
/// Angstrom. The IRC engine uses bohr and Eh. Evaluate the central point
/// before constructing the finite-difference Hessian so grid pruning is
/// anchored at the saddle and common to both directions.
fn run_irc_cli(cli: &Cli) -> Result<()> {
    let xyz = cli_xyz_text(cli)?;
    let mol = Molecule::try_new(&xyz)?
        .name(cli_geometry_name(cli))
        .charge(cli.charge)
        .multi(cli.multiplicity);
    let atoms = atom_labels(&mol);
    let q_ts: Vec<f64> = mol.xyz.iter().flatten().copied().collect();
    let _grid = (cli.method != MethodChoice::Xtb).then(behemoth::correlation::dft::TrajectoryGridFreeze::engage);
    let mut options = IrcOptions::default();
    let mut objective = if cli.method == MethodChoice::Xtb {
        let mut xtb = XtbGfn1Objective::new(mol, load_xtb_params(cli)?);
        apply_scf_cli_options_to_objective(&mut xtb, cli);
        xtb.set_max_scf_cycles(1000);
        GeometryObjective::Xtb(xtb)
    } else {
        let (mol, label, mut ao) = ao_path_objective(cli, mol)?;
        options.masses_amu = Some(ao.masses_amu());
        options.connectivity_model = Some(ao.connectivity_model()?);
        options.extra_bonds = extra_bonds_from_cli(cli, atoms.len())?;
        println!("{label} intrinsic reaction coordinate");
        println!("  E(TS input)  : {:.12} Eh", ao.energy(&q_ts)?);
        options.hessian = Some(cli::cartesian::irc_hessian(
            &mol, &mut ao, options.hessian_step, cli.verbosity,
        )?);
        ao
    };

    let result = follow_irc(
        &mut objective,
        atoms,
        q_ts,
        IrcOptions {
            coordinate_mode: match cli.opt_coord {
                OptimizationCoordinateChoice::Cartesian => IrcCoordinateMode::Cartesian,
                OptimizationCoordinateChoice::Internal => IrcCoordinateMode::Internal,
                OptimizationCoordinateChoice::PulayRedundantInternal => {
                    IrcCoordinateMode::PulayRedundant
                }
            },
            step_forward: cli.irc_steps,
            step_backward: cli.irc_steps,
            trajectory_prefix: Some("irc".to_string()),
            trajectory_file: Some("irc_path.xyz".to_string()),
            profile_file: Some("irc_energy_profile.dat".to_string()),
            verbosity: cli.verbosity.max(1),
            ..options
        },
    )?;
    println!();
    println!("IRC result");
    println!(
        "  forward  : {} points, converged {}",
        result.forward.points.len(),
        result.forward.converged
    );
    println!(
        "  backward : {} points, converged {}",
        result.backward.points.len(),
        result.backward.converged
    );
    if let Some(file) = result.trajectory_file {
        println!("  path     : {file}");
    }
    if let Some(file) = result.profile_file {
        println!("  profile  : {file}");
    }
    Ok(())
}

/// Start a single-geometry saddle search. Keep an AO grid guard alive
/// across all Hessian stencils and trial steps, including postprocessing.
fn run_ts_cli(cli: &Cli) -> Result<()> {
    let xyz = cli_xyz_text(cli)?;
    let mol = Molecule::try_new(&xyz)?
        .name(cli_geometry_name(cli))
        .charge(cli.charge)
        .multi(cli.multiplicity);
    let q0: Vec<f64> = mol.xyz.iter().flatten().copied().collect();
    if cli.method == MethodChoice::Xtb {
        let params = load_xtb_params(cli)?;
        let bohr_to_ang = params.bohr_to_ang;
        let mut xtb = xtb_objective_for_cli(mol.clone(), params, cli);
        xtb.set_scf_mixer(cli.scf_mixer).set_max_scf_cycles(1000);
        return refine_ts(cli, &mol, q0, GeometryObjective::Xtb(xtb), "xTB-GFN1", bohr_to_ang);
    }
    let _grid = behemoth::correlation::dft::TrajectoryGridFreeze::engage();
    let (mol, label, objective) = ao_path_objective(cli, mol)?;
    refine_ts(cli, &mol, q0, objective, &label, cli::cartesian::XYZ_BOHR_TO_ANGSTROM)
}

/// Refine a guess in bohr, either the input structure or the full-precision
/// RDA result. All energy, force and Hessian evaluations use one objective.
/// Only the output XYZ is converted to Angstrom. For AO methods, verify the saddle
/// using the final Cartesian Hessian, independently of the coordinates
/// chosen for the search, and reuse that stencil for frequencies.
fn refine_ts(
    cli: &Cli,
    mol: &Molecule,
    q0: Vec<f64>,
    mut objective: GeometryObjective,
    label: &str,
    bohr_to_ang: f64,
) -> Result<()> {
    let atoms = atom_labels(mol);
    let conn = objective.connectivity_model()?;
    let extra_bonds = extra_bonds_from_cli(cli, atoms.len())?;
    let reaction_mode = ts_reaction_mode_from_cli(cli, atoms.len())?;

    println!("Transition-state optimization");
    if cli.method != MethodChoice::Xtb {
        println!("  method       : {label}");
        if cli.opt_ts_with_rda {
            println!("  starting from the RDA TS guess");
        }
    }
    if cli.opt_ts_with_rda {
        println!(
            "  endpoints    : {} and {}",
            cli.xyz_reactant_path.as_ref().context("missing RDA reactant")?.display(),
            cli.xyz_product_path.as_ref().context("missing RDA product")?.display()
        );
    } else {
        println!(
            "  geometry     : {}",
            cli.input_source.as_ref().unwrap_or(&cli.xyz_path).display()
        );
    }
    println!("  opt-coord    : {}", opt_coord_label(cli.opt_coord));
    println!("  index-base   : {}", cli.index_base);

    let opts = TransitionStateOptions {
        max_cycles: cli.ts_max_cycles,
        coordinate_mode: match cli.opt_coord {
            OptimizationCoordinateChoice::Cartesian => TransitionStateCoordinateMode::Cartesian,
            OptimizationCoordinateChoice::Internal => TransitionStateCoordinateMode::Internal,
            OptimizationCoordinateChoice::PulayRedundantInternal => {
                TransitionStateCoordinateMode::PulayRedundant
            }
        },
        reaction_mode,
        extra_bonds,
        masses_amu: if cli.ts_project_eckart {
            Some(objective.masses_amu())
        } else {
            None
        },
        project_eckart: cli.ts_project_eckart,
        ts_initial_hessian: cli.ts_initial_hessian,
        mode_tracking_coordinates: cli.ts_mode_tracking,
        ts_model_negative_curvature: cli.ts_model_negative_curvature,
        hessian_recalc_interval: cli.ts_hessian_recalc_interval,
        trust_radius: cli.ts_trust_radius,
        trust_radius_min: cli.ts_trust_radius_min,
        trust_radius_max: cli.ts_trust_radius_max,
        max_rejected_steps: cli.ts_max_rejected_steps,
        // The generic TS writer lacks element labels. AO jobs write
        // their full trajectory with the actual elements below.
        trajectory_file: (!(cli.method != MethodChoice::Xtb)).then(|| "tsopt_trajectory.xyz".to_string()),
        verbosity: cli.verbosity.max(1),
        ..Default::default()
    };

    let opts = cli.optimization_tolerances.ts(opts);
    let hessian_step = opts.hessian_step;
    let result = optimize_transition_state(q0, Some(conn), &mut objective, opts)?;
    if cli.method != MethodChoice::Xtb {
        write_xyz_trajectory(
            "tsopt_trajectory.xyz",
            &atoms,
            &result.trajectory,
            &result.trajectory_energies,
            bohr_to_ang,
        )?;
    }
    let comment = if cli.method != MethodChoice::Xtb {
        format!("{label} TS search E = {:.12} Eh", result.energy)
    } else {
        "Behemoth optimized transition-state geometry".to_string()
    };
    write_xyz_file(
        "transition_state_optimized.xyz",
        &atoms,
        &result.x,
        bohr_to_ang,
        &comment,
    )?;
    println!();
    println!("Transition-state result");
    println!("  converged : {}", result.converged);
    println!("  cycles    : {}", result.cycles);
    println!("  negative_modes : {}", result.negative_modes.map(|n| n.to_string()).unwrap_or_else(|| "unknown".into()));
    println!("  message   : {}", result.message);
    println!("  E(final)  : {:18.10} Eh", result.energy);
    println!("  geometry  : transition_state_optimized.xyz");
    if let GeometryObjective::Ao(mut ao) = objective {
        anyhow::ensure!(result.converged,
            "TS optimization did not converge. Last geometry saved to transition_state_optimized.xyz");
        let saddle = displaced_molecule(mol, &result.x);
        let hessian = result.hessian.as_ref().context("missing final TS Hessian")?;
        println!("{label} final numerical Hessian from analytical gradients (step {hessian_step:.1e} bohr)");
        cli::cartesian::verify_saddle(&saddle, hessian)?;
        if cli.gradient {
            // The optimizer projects out rigid motions. Export the
            // unprojected analytical derivative at the actual saddle.
            let mut raw = vec![0.0; result.x.len()];
            let energy = ao.energy_gradient(&result.x, &mut raw)?;
            cli::cartesian::print_gradient(cli, energy, &raw)?;
        }
        if cli.hessian || cli.freq {
            // The saddle test always uses the dense Cartesian stencil.
            // Respect a separately requested locality approximation for
            // the reported Hessian without using it to certify the TS.
            match cli.hessian_method {
                HessianMethod::Auto | HessianMethod::Full => {
                    if cli.hessian && cli.ts_project_eckart {
                        println!("TS Hessian includes the requested Eckart projection.");
                    }
                    report_hessian_and_frequencies(&saddle, cli, result.energy, hessian, None)?;
                }
                HessianMethod::Coloured => {
                    cli::cartesian::hessian(&saddle, cli, label, result.energy, &mut ao)?;
                }
            }
        }
    }
    Ok(())
}

/// Construct the RDA or poor-man's NEB path from endpoints with identical
/// atom order. The selected AO objective, grid and unrounded Cartesian
/// guess (bohr) survive an optional transition-state refinement.
fn run_rda_neb_cli(cli: &Cli) -> Result<()> {
    let reactant_path = cli
        .xyz_reactant_path
        .as_ref()
        .expect("validated reactant endpoint path");
    let product_path = cli
        .xyz_product_path
        .as_ref()
        .expect("validated product endpoint path");
    let reactant_xyz = fs::read_to_string(reactant_path)
        .with_context(|| format!("failed to read reactant XYZ {}", reactant_path.display()))?;
    let product_xyz = fs::read_to_string(product_path)
        .with_context(|| format!("failed to read product XYZ {}", product_path.display()))?;

    let _grid = (cli.method != MethodChoice::Xtb).then(behemoth::correlation::dft::TrajectoryGridFreeze::engage);
    if cli.method != MethodChoice::Xtb {
        cli::ghost_atom_checks::refuse_unsupported(cli, &reactant_xyz)?;
        cli::ghost_atom_checks::refuse_unsupported(cli, &product_xyz)?;
    }
    let reactant = Molecule::try_new(&reactant_xyz)?
        .name(
            reactant_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("behemoth_reactant"),
        )
        .charge(cli.charge)
        .multi(cli.multiplicity);
    let product = Molecule::try_new(&product_xyz)?
        .name(
            product_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("behemoth_product"),
        )
        .charge(cli.charge)
        .multi(cli.multiplicity);

    if reactant.natoms != product.natoms {
        bail!(
            "{} requires reactant/product with the same number of atoms ({} vs {})",
            cli.optimizer_task_label(),
            reactant.natoms,
            product.natoms
        );
    }
    let atoms = atom_labels(&reactant);
    let product_atoms = atom_labels(&product);
    if atoms != product_atoms {
        bail!(
            "{} requires identical atom ordering in reactant and product XYZ files",
            cli.optimizer_task_label()
        );
    }

    let reactant = apply_cli_ao_basis(reactant, cli)?;
    if cli.method.requires_ao_basis() {
        print_basis_summary(&reactant, cli);
        print_two_electron_model(cli);
    }
    let (method_label, mut objective) = match cli.method {
        MethodChoice::Xtb => {
            let params = load_xtb_params(cli)?;
            let mut objective = xtb_objective_for_cli(reactant.clone(), params, cli);
            objective.set_max_scf_cycles(1000);
            ("xTB-GFN1".to_string(), GeometryObjective::Xtb(objective))
        }
        MethodChoice::Tasi => {
            bail!("RDA and poor-man's NEB are not wired for TASI")
        }
        _ => {
            let (label, objective) = build_ao_optimizer_objective(reactant.clone(), cli)?;
            (label, GeometryObjective::Ao(objective))
        }
    };
    let connectivity = objective.connectivity_model()?;
    let q_initial: Vec<f64> = reactant
        .xyz
        .iter()
        .flat_map(|c| c.iter().copied())
        .collect();
    let q_final: Vec<f64> = product.xyz.iter().flat_map(|c| c.iter().copied()).collect();
    let nat = atoms.len();
    let mut reactive_bonds = parse_bond_specs(
        &cli.reaction_bond_specs,
        cli.index_base,
        nat,
        "--reaction-bond",
    )?;
    let mut reactive_angles = parse_angle_specs(
        &cli.reaction_angle_specs,
        cli.index_base,
        nat,
        "--reaction-angle",
    )?;
    let mut reactive_dihedrals = parse_dihedral_specs(
        &cli.reaction_dihedral_specs,
        cli.index_base,
        nat,
        "--reaction-dihedral",
    )?;
    let mut reactive_weights = Vec::<f64>::new();
    for coord in reaction_coordinates_from_cli(cli, nat)? {
        reactive_weights.push(coord.weight);
        match coord.kind {
            InternalReferenceKind::Bond => reactive_bonds.push([coord.atoms[0], coord.atoms[1]]),
            InternalReferenceKind::Angle => {
                reactive_angles.push([coord.atoms[0], coord.atoms[1], coord.atoms[2]])
            }
            InternalReferenceKind::Dihedral => reactive_dihedrals.push([
                coord.atoms[0],
                coord.atoms[1],
                coord.atoms[2],
                coord.atoms[3],
            ]),
        }
    }
    if let Some([donor, h, acceptor]) = parse_transfer_spec(cli, nat)? {
        reactive_bonds.push([donor, h]);
        reactive_bonds.push([acceptor, h]);
        reactive_angles.push([donor, h, acceptor]);
    }
    let explicit_reactive =
        !(reactive_bonds.is_empty() && reactive_angles.is_empty() && reactive_dihedrals.is_empty());
    if !explicit_reactive {
        reactive_bonds =
            infer_reactive_bonds(&atoms, &q_initial, &q_final, &connectivity.rcov_disp)?;
    }
    reactive_bonds = dedup_bonds(reactive_bonds);
    let extra_bonds = extra_bonds_from_cli(cli, nat)?;
    let extra_angles =
        parse_angle_specs(&cli.extra_angle_specs, cli.index_base, nat, "--extra-angle")?;
    let extra_dihedrals = parse_dihedral_specs(
        &cli.extra_dihedral_specs,
        cli.index_base,
        nat,
        "--extra-dihedral",
    )?;
    let active_atoms = active_atoms_from_reaction_refs(
        &reactive_bonds,
        &reactive_angles,
        &reactive_dihedrals,
        &extra_bonds,
        &extra_angles,
        &extra_dihedrals,
    );

    println!(
        "{} with {method_label}",
        if cli.opt_poormans_neb {
            "Poor-man's NEB/RDA optimization"
        } else {
            "RDA quasi-TS guess generation"
        }
    );
    println!("  reactant     : {}", reactant_path.display());
    println!("  product      : {}", product_path.display());
    if cli.opt_poormans_neb {
        println!("  images       : {}", cli.opt_neb_images);
    }
    println!("  opt-coord    : {}", opt_coord_label(cli.opt_coord));
    println!("  index-base   : {}", cli.index_base);
    if explicit_reactive {
        println!("  CLI reactive coordinates supplied");
    } else {
        println!("  inferred reactive bonds (1-based):");
    }
    for [i, j] in &reactive_bonds {
        let ri = distance_bohr(&q_initial, *i, *j) * 0.529_177_210_903;
        let rf = distance_bohr(&q_final, *i, *j) * 0.529_177_210_903;
        println!(
            "    bond {}{}-{}{}  R: {:.4} -> {:.4} Angstrom",
            atoms[*i],
            i + 1,
            atoms[*j],
            j + 1,
            ri,
            rf
        );
    }
    for [i, j, k] in &reactive_angles {
        println!(
            "    angle {}-{}-{} (0-based: {i},{j},{k})",
            i + 1,
            j + 1,
            k + 1
        );
    }
    for [i, j, k, l] in &reactive_dihedrals {
        println!(
            "    dihedral {}-{}-{}-{} (0-based: {i},{j},{k},{l})",
            i + 1,
            j + 1,
            k + 1,
            l + 1
        );
    }

    let opts = RdaOptions {
        poormans_neb: cli.opt_poormans_neb,
        poormans_neb_images: cli.opt_neb_images,
        poormans_neb_maxiter: cli.opt_neb_maxiter,
        active_atoms: Some(active_atoms),
        distance_mode: RdaDistanceMode::ReactiveInternal,
        conditional_coordinates: match cli.opt_coord {
            OptimizationCoordinateChoice::Cartesian => RdaConditionalCoordinates::Cartesian,
            OptimizationCoordinateChoice::Internal
            | OptimizationCoordinateChoice::PulayRedundantInternal => {
                RdaConditionalCoordinates::Internal
            }
        },
        reactive_bonds,
        reactive_angles,
        reactive_dihedrals,
        reactive_coordinate_weights: if reactive_weights.is_empty() {
            None
        } else {
            Some(reactive_weights)
        },
        extra_bonds,
        extra_angles,
        extra_dihedrals,
        max_conditional_steps: cli.opt_neb_maxiter,
        rda_trajectory_file: Some("detailed_optimization_steps_of_reaction_path.xyz".to_string()),
        rda_chain_file: Some("rda_quasi_ts_search_chain.xyz".to_string()),
        poormans_neb_file: cli
            .opt_poormans_neb
            .then(|| "final_reaction_path.xyz".to_string()),
        poormans_neb_profile_file: cli
            .opt_poormans_neb
            .then(|| "poormans_neb_profile.dat".to_string()),
        verbosity: cli.verbosity.max(1),
        ..Default::default()
    };

    let result = generate_rda_ts_guess(&mut objective, atoms.clone(), q_initial, q_final, opts)?;
    let guess_file = if cli.opt_poormans_neb {
        "poormans_neb_ts_guess.xyz"
    } else {
        "rda_ts_guess.xyz"
    };
    let bohr_to_ang = if cli.method != MethodChoice::Xtb {
        cli::cartesian::XYZ_BOHR_TO_ANGSTROM
    } else {
        0.529_177_210_903
    };
    write_xyz_file(
        guess_file,
        &atoms,
        &result.q,
        bohr_to_ang,
        if cli.opt_poormans_neb {
            "poor-man NEB/RDA quasi-TS guess"
        } else {
            "RDA quasi-TS guess"
        },
    )?;
    println!();
    println!(
        "{}",
        if cli.opt_poormans_neb {
            "Poor-man's NEB/RDA result"
        } else {
            "RDA result"
        }
    );
    println!("  message     : {}", result.message);
    println!("  direction   : {}", result.direction);
    println!("  bracketed   : {}", result.bracketed);
    println!("  TS guess    : {guess_file}");
    if let Some(file) = &result.poormans_neb_file {
        println!("  final path  : {file}");
    }
    if let Some(file) = &result.rda_trajectory_file {
        println!("  opt steps   : {file}");
    }
    if let Some(file) = &result.rda_chain_file {
        println!("  RDA search  : {file}");
    }
    if let Some(file) = &result.poormans_neb_profile_file {
        println!("  profile     : {file}");
    }
    if cli.opt_ts_with_rda {
        return refine_ts(cli, &reactant, result.q, objective, &method_label, bohr_to_ang);
    }
    Ok(())
}

fn opt_coord_label(coord: OptimizationCoordinateChoice) -> &'static str {
    match coord {
        OptimizationCoordinateChoice::Cartesian => "cartesian",
        OptimizationCoordinateChoice::Internal => "internal",
        OptimizationCoordinateChoice::PulayRedundantInternal => "pulay-redundant-internal",
    }
}

fn xtb_objective_for_cli(mol: Molecule, params: XtbParams, cli: &Cli) -> XtbGfn1Objective {
    let mut objective = match cli.spin {
        SpinPol::Uhf => XtbGfn1Objective::new_uhf(mol, params),
        SpinPol::TotalChargeUhf => XtbGfn1Objective::new_total_charge_uhf(mol, params),
        SpinPol::Rhf | SpinPol::Rohf => XtbGfn1Objective::new(mol, params),
    };
    apply_scf_cli_options_to_objective(&mut objective, cli);
    objective
}

fn parse_atom_tuple_spec(
    spec: &str,
    expected: usize,
    index_base: usize,
    nat: usize,
    label: &str,
) -> Result<Vec<usize>> {
    let cleaned = spec.replace([';', '/'], ",");
    let parts: Vec<&str> = cleaned
        .split(',')
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .collect();
    if parts.len() != expected {
        bail!("{label} expects {expected} comma-separated atom indices, got `{spec}`");
    }
    let mut out = Vec::with_capacity(expected);
    for part in parts {
        let raw: usize = part
            .parse()
            .with_context(|| format!("{label} contains non-integer atom index `{part}`"))?;
        if raw < index_base {
            bail!("{label} atom index {raw} is below --index-base {index_base}");
        }
        let idx = raw - index_base;
        if idx >= nat {
            bail!("{label} atom index {raw} out of range for {nat} atoms with --index-base {index_base}");
        }
        out.push(idx);
    }
    let mut unique = out.clone();
    unique.sort_unstable();
    unique.dedup();
    if unique.len() != out.len() {
        bail!("{label} must not repeat atom indices: `{spec}`");
    }
    Ok(out)
}

fn parse_bond_specs(
    specs: &[String],
    index_base: usize,
    nat: usize,
    label: &str,
) -> Result<Vec<[usize; 2]>> {
    specs
        .iter()
        .map(|spec| {
            let v = parse_atom_tuple_spec(spec, 2, index_base, nat, label)?;
            Ok([v[0], v[1]])
        })
        .collect()
}

fn parse_angle_specs(
    specs: &[String],
    index_base: usize,
    nat: usize,
    label: &str,
) -> Result<Vec<[usize; 3]>> {
    specs
        .iter()
        .map(|spec| {
            let v = parse_atom_tuple_spec(spec, 3, index_base, nat, label)?;
            Ok([v[0], v[1], v[2]])
        })
        .collect()
}

fn parse_dihedral_specs(
    specs: &[String],
    index_base: usize,
    nat: usize,
    label: &str,
) -> Result<Vec<[usize; 4]>> {
    specs
        .iter()
        .map(|spec| {
            let v = parse_atom_tuple_spec(spec, 4, index_base, nat, label)?;
            Ok([v[0], v[1], v[2], v[3]])
        })
        .collect()
}

fn parse_reaction_coordinate_spec(
    spec: &str,
    index_base: usize,
    nat: usize,
) -> Result<WeightedInternalReference> {
    let parts: Vec<&str> = spec.split(':').collect();
    if parts.len() < 2 || parts.len() > 3 {
        bail!("--reaction-coordinate expects kind:atoms[:weight], e.g. bond:1,2:1.0");
    }
    let weight = if parts.len() == 3 {
        parts[2]
            .parse()
            .with_context(|| format!("invalid --reaction-coordinate weight in `{spec}`"))?
    } else {
        1.0
    };
    match parts[0].to_ascii_lowercase().as_str() {
        "b" | "bond" => {
            let v =
                parse_atom_tuple_spec(parts[1], 2, index_base, nat, "--reaction-coordinate bond")?;
            Ok(WeightedInternalReference::bond([v[0], v[1]], weight))
        }
        "a" | "angle" => {
            let v =
                parse_atom_tuple_spec(parts[1], 3, index_base, nat, "--reaction-coordinate angle")?;
            Ok(WeightedInternalReference::angle([v[0], v[1], v[2]], weight))
        }
        "d" | "dihedral" | "torsion" => {
            let v = parse_atom_tuple_spec(
                parts[1],
                4,
                index_base,
                nat,
                "--reaction-coordinate dihedral",
            )?;
            Ok(WeightedInternalReference::dihedral(
                [v[0], v[1], v[2], v[3]],
                weight,
            ))
        }
        other => {
            bail!("unknown --reaction-coordinate kind `{other}`; use bond, angle, or dihedral")
        }
    }
}

fn reaction_coordinates_from_cli(cli: &Cli, nat: usize) -> Result<Vec<WeightedInternalReference>> {
    cli.reaction_coordinate_specs
        .iter()
        .map(|spec| parse_reaction_coordinate_spec(spec, cli.index_base, nat))
        .collect()
}

fn parse_transfer_spec(cli: &Cli, nat: usize) -> Result<Option<[usize; 3]>> {
    cli.reaction_transfer_spec
        .as_ref()
        .map(|spec| {
            let v = parse_atom_tuple_spec(spec, 3, cli.index_base, nat, "--reaction-transfer")?;
            Ok([v[0], v[1], v[2]])
        })
        .transpose()
}

fn extra_bonds_from_cli(cli: &Cli, nat: usize) -> Result<Vec<[usize; 2]>> {
    let mut bonds = parse_bond_specs(&cli.extra_bond_specs, cli.index_base, nat, "--extra-bond")?;
    for angle in parse_angle_specs(&cli.extra_angle_specs, cli.index_base, nat, "--extra-angle")? {
        bonds.push([angle[0], angle[1]]);
        bonds.push([angle[1], angle[2]]);
    }
    for dihedral in parse_dihedral_specs(
        &cli.extra_dihedral_specs,
        cli.index_base,
        nat,
        "--extra-dihedral",
    )? {
        bonds.push([dihedral[0], dihedral[1]]);
        bonds.push([dihedral[1], dihedral[2]]);
        bonds.push([dihedral[2], dihedral[3]]);
    }
    Ok(dedup_bonds(bonds))
}

fn dedup_bonds(mut bonds: Vec<[usize; 2]>) -> Vec<[usize; 2]> {
    for bond in &mut bonds {
        if bond[1] < bond[0] {
            bond.swap(0, 1);
        }
    }
    bonds.sort_unstable();
    bonds.dedup();
    bonds
}

fn ts_reaction_mode_from_cli(cli: &Cli, nat: usize) -> Result<TransitionStateReactionMode> {
    let bonds = parse_bond_specs(
        &cli.reaction_bond_specs,
        cli.index_base,
        nat,
        "--reaction-bond",
    )?;
    let angles = parse_angle_specs(
        &cli.reaction_angle_specs,
        cli.index_base,
        nat,
        "--reaction-angle",
    )?;
    let dihedrals = parse_dihedral_specs(
        &cli.reaction_dihedral_specs,
        cli.index_base,
        nat,
        "--reaction-dihedral",
    )?;
    let coords = reaction_coordinates_from_cli(cli, nat)?;
    let transfer = parse_transfer_spec(cli, nat)?;
    let n_refs = (!bonds.is_empty()) as usize
        + (!angles.is_empty()) as usize
        + (!dihedrals.is_empty()) as usize
        + (!coords.is_empty()) as usize
        + transfer.is_some() as usize;
    if n_refs == 0 {
        return Ok(TransitionStateReactionMode::Lowest);
    }
    if n_refs > 1 {
        bail!("choose only one TS reaction reference style: --reaction-bond, --reaction-angle, --reaction-dihedral, --reaction-coordinate, or --reaction-transfer");
    }
    if !coords.is_empty() {
        return Ok(TransitionStateReactionMode::Coordinates(coords));
    }
    if let Some([donor, h, acceptor]) = transfer {
        if cli.opt_coord == OptimizationCoordinateChoice::Cartesian {
            return Ok(TransitionStateReactionMode::Transfer([donor, h, acceptor]));
        }
        return Ok(TransitionStateReactionMode::Coordinates(vec![
            WeightedInternalReference::bond([donor, h], 1.0),
            WeightedInternalReference::bond([acceptor, h], -1.0),
        ]));
    }
    if bonds.len() == 1 {
        return Ok(TransitionStateReactionMode::Bond(bonds[0]));
    }
    if !bonds.is_empty() {
        return Ok(TransitionStateReactionMode::Coordinates(
            bonds
                .into_iter()
                .map(|b| WeightedInternalReference::bond(b, 1.0))
                .collect(),
        ));
    }
    if angles.len() == 1 {
        return Ok(TransitionStateReactionMode::Angle(angles[0]));
    }
    if !angles.is_empty() {
        return Ok(TransitionStateReactionMode::Coordinates(
            angles
                .into_iter()
                .map(|a| WeightedInternalReference::angle(a, 1.0))
                .collect(),
        ));
    }
    if dihedrals.len() == 1 {
        return Ok(TransitionStateReactionMode::Dihedral(dihedrals[0]));
    }
    Ok(TransitionStateReactionMode::Coordinates(
        dihedrals
            .into_iter()
            .map(|d| WeightedInternalReference::dihedral(d, 1.0))
            .collect(),
    ))
}

fn active_atoms_from_bonds(bonds: &[[usize; 2]]) -> Vec<usize> {
    let mut atoms = Vec::new();
    for [i, j] in bonds {
        atoms.push(*i);
        atoms.push(*j);
    }
    atoms.sort_unstable();
    atoms.dedup();
    atoms
}

fn active_atoms_from_reaction_refs(
    bonds: &[[usize; 2]],
    angles: &[[usize; 3]],
    dihedrals: &[[usize; 4]],
    extra_bonds: &[[usize; 2]],
    extra_angles: &[[usize; 3]],
    extra_dihedrals: &[[usize; 4]],
) -> Vec<usize> {
    let mut atoms = active_atoms_from_bonds(bonds);
    for [i, j, k] in angles.iter().chain(extra_angles.iter()) {
        atoms.extend([*i, *j, *k]);
    }
    for [i, j, k, l] in dihedrals.iter().chain(extra_dihedrals.iter()) {
        atoms.extend([*i, *j, *k, *l]);
    }
    for [i, j] in extra_bonds {
        atoms.extend([*i, *j]);
    }
    atoms.sort_unstable();
    atoms.dedup();
    atoms
}

fn infer_reactive_bonds(
    atoms: &[String],
    q_initial: &[f64],
    q_final: &[f64],
    covalent_radii_bohr: &[f64],
) -> Result<Vec<[usize; 2]>> {
    let nat = atoms.len();
    if covalent_radii_bohr.len() != nat {
        bail!("reactive-bond inference received the wrong number of covalent radii");
    }
    const BOHR_TO_ANGSTROM: f64 = 0.529_177_210_903;
    let mut changed: Vec<([usize; 2], f64, bool, bool)> = Vec::new();
    let mut largest: Option<([usize; 2], f64)> = None;
    for i in 0..nat {
        for j in (i + 1)..nat {
            let ri = distance_bohr(q_initial, i, j) * BOHR_TO_ANGSTROM;
            let rf = distance_bohr(q_final, i, j) * BOHR_TO_ANGSTROM;
            let delta = (rf - ri).abs();
            if largest.map_or(true, |(_, d)| delta > d) {
                largest = Some(([i, j], delta));
            }
            let cutoff =
                1.35 * (covalent_radii_bohr[i] + covalent_radii_bohr[j]) * BOHR_TO_ANGSTROM;
            let bonded_i = ri <= cutoff;
            let bonded_f = rf <= cutoff;
            let bonded_in_endpoint = bonded_i || bonded_f;
            if bonded_in_endpoint && (bonded_i != bonded_f || delta >= 0.20) {
                changed.push(([i, j], delta, bonded_i, bonded_f));
            }
        }
    }

    changed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut bonds = Vec::new();

    // For H-transfer paths, use the changing X-H bond plus all endpoint X-H bonds
    // involving the same hydrogen. This avoids selecting donor-acceptor heavy-atom
    // distance changes as the constrained reaction coordinate.
    let transferring_h = changed.iter().find_map(|([i, j], _, _, _)| {
        if atoms[*i].eq_ignore_ascii_case("H") {
            Some(*i)
        } else if atoms[*j].eq_ignore_ascii_case("H") {
            Some(*j)
        } else {
            None
        }
    });
    if let Some(h) = transferring_h {
        for x in 0..nat {
            if x == h || atoms[x].eq_ignore_ascii_case("H") {
                continue;
            }
            let ri = distance_bohr(q_initial, h, x) * BOHR_TO_ANGSTROM;
            let rf = distance_bohr(q_final, h, x) * BOHR_TO_ANGSTROM;
            let cutoff =
                1.35 * (covalent_radii_bohr[h] + covalent_radii_bohr[x]) * BOHR_TO_ANGSTROM;
            if ri <= cutoff || rf <= cutoff {
                let bond = if h < x { [h, x] } else { [x, h] };
                if !bonds.contains(&bond) {
                    bonds.push(bond);
                }
            }
        }
    }

    if bonds.is_empty() {
        bonds.extend(changed.into_iter().take(4).map(|(b, _, _, _)| b));
    }
    if bonds.is_empty() {
        if let Some((bond, delta)) = largest {
            if delta > 1.0e-6 {
                bonds.push(bond);
            }
        }
    }
    if bonds.is_empty() {
        bail!("could not infer a reactive bond from endpoint geometry changes; reactant/product appear identical");
    }
    bonds.sort_unstable();
    bonds.dedup();
    Ok(bonds)
}

fn apply_scf_cli_options_to_objective(objective: &mut XtbGfn1Objective, cli: &Cli) {
    objective
        .set_scf_mixer(cli.scf_mixer)
        .set_diis_max(cli.scf_diis_max)
        .set_scf_energy_threshold(cli.scf_energy_threshold)
        .set_scf_charge_threshold(cli.scf_charge_threshold)
        .set_scf_damping(cli.scf_damping)
        .set_emergency_scf_damping(cli.scf_emergency_damping)
        .set_level_shift(cli.scf_level_shift)
        .set_elec_temp(cli.elec_temp);
}

fn apply_scf_cli_options(mol: &mut Molecule, cli: &Cli) {
    mol.method.scf_mixer = cli.scf_mixer;
    mol.method.scf_energy_threshold = cli.scf_energy_threshold;
    mol.method.scf_charge_threshold = cli.scf_charge_threshold;
    mol.method.scf_damping = cli.scf_damping;
    mol.method.emergency_scf_damping = cli.scf_emergency_damping;
    mol.method.level_shift = cli.scf_level_shift;
    mol.method.diis_max = cli.scf_diis_max;
    mol.method.elec_temp = cli.elec_temp;
}

fn distance_bohr(q: &[f64], i: usize, j: usize) -> f64 {
    let ki = 3 * i;
    let kj = 3 * j;
    let dx = q[ki] - q[kj];
    let dy = q[ki + 1] - q[kj + 1];
    let dz = q[ki + 2] - q[kj + 2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn run_tasi(mol: &mut Molecule, cli: &Cli) -> Result<()> {
    let params = load_tasi_params(cli)?;
    // A lattice makes this a per-TASI calculation, which is a different driver
    // rather than a flag on this one: the energy comes from a Gamma-point band
    // sum over lattice images, not from a molecular eigensolve.
    if let Some(options) = cli::periodic::periodic_options_from_cli(cli)? {
        return run_periodic_tasi(mol, cli, &params, &options);
    }
    print_report_heading("TASI SEOEM calculation");
    println!("Orbital construction: direct generalized diagonalization");
    println!("Initial guess:         not applicable (non-SCF method)");
    println!("Fermi smearing:        not used");
    let tol = cli.scf_energy_threshold;
    let bohr_to_ang = 0.529_177_210_903_f64;
    let mut tasi_mol = mol.clone().basis("sto-3g");

    if cli.stda {
        println!();
        println!("sTDA orbital model: Behemoth TASI SEOEM");
        println!("Response model:     generic Grimme-style closed-shell sTDA");
        println!("Exact exchange:     a_x = 0.0 (TASI one-electron preset)");
        println!("Excited-state gradients: not implemented");
        let energy = tasi_mol.tasi_eht_energy(&params, tol)?;
        print_tasi_components(&energy);
        let mut options = tasi_stda_default_options();
        options.number_of_roots = Some(cli.stda_roots);
        if let Some(emax_ev) = cli.stddft_emax_ev {
            options.spectral_range_ev = emax_ev;
        }
        let result = stda_spectrum_from_tasi(&mut tasi_mol, &energy, &params, options)?;
        result.print_report();
        write_stddft_spectrum_file(&result, "stda_spectrum.dat")?;
        return Ok(());
    }

    if cli.opt {
        let mut opts = GeomOptOptions::default();
        opts.max_cycles = 100;
        opts.g_rms_tol = 1.0e-4;
        opts.max_step_internal = 0.2;
        opts.verbosity = cli.verbosity.max(1);
        let opts = cli.optimization_tolerances.internal(opts);

        println!("TASI geometry optimization");
        let labels = atom_labels(&tasi_mol);
        let res = tasi_mol
            .method(MethodModel::TasiEht {
                params: params.clone(),
                tol,
            })
            .verbosity(cli.verbosity)
            .run_geomopt(opts)?;
        write_xyz_file(
            "optimized_geoemtry.xyz",
            &labels,
            &res.x,
            bohr_to_ang,
            &format!("E = {:.10} Eh", res.energy),
        )?;
        write_xyz_trajectory(
            "optimization_trajectory.xyz",
            &labels,
            &res.trajectory,
            &res.trajectory_energies,
            bohr_to_ang,
        )?;
        apply_coords_to_cli_molecule(&mut tasi_mol, &res.x);
        println!();
        println!("  converged : {}", res.converged);
        println!("  cycles    : {}", res.cycles);
        println!("  E(final)  : {:>18.10} Eh", res.energy);
        println!("  RMS(g)    : {:>18.10} Eh/bohr", res.grad_rms);
        println!();
        println!("  final coordinates (Angstrom):");
        print_coords(&labels, &res.x, bohr_to_ang);
        println!();
        println!("  wrote optimized geometry: optimized_geoemtry.xyz");
        println!("  wrote optimization trajectory: optimization_trajectory.xyz");
        if !res.converged {
            bail!("TASI geometry optimization did not converge; follow-up frequencies/MD were not started");
        }
    }

    let no_primary_task = !cli.energy && !cli.gradient && !cli.hessian && !cli.freq && !cli.opt;
    if cli.energy || no_primary_task {
        let res = tasi_mol.tasi_eht_energy(&params, tol)?;
        print_tasi_components(&res);
    }

    if cli.gradient {
        let (res, grad) = tasi_mol
            .method(MethodModel::TasiEht {
                params: params.clone(),
                tol,
            })
            .get_tasi_energy_gradient()?;
        print_tasi_components(&res);
        println!();
        println!("Analytical TASI nuclear gradient");
        println!("Units: Hartree/bohr");
        println!("Energy: {:>18.10} Hartree", res.e_tot);
        print_gradient(&grad);
        let qm_gradient: Vec<[f64; 3]> = grad.chunks_exact(3).map(|g| [g[0], g[1], g[2]]).collect();
        cli::embedding::write_engrad(cli, res.e_tot, &qm_gradient)?;
        if let (Some(path), Some(mm)) = (&cli.point_charge_pcgrad, &res.point_charge_gradient) {
            write_external_point_charge_gradient(&path.to_string_lossy(), mm)?;
            println!("Wrote external point-charge gradient: {}", path.display());
        }
    }

    if cli.hessian || cli.freq {
        let hess = tasi_mol
            .method(MethodModel::TasiEht { params, tol })
            .verbosity(cli.verbosity)
            .set_hessian_assembly(hessian_assembly_from_cli(cli))
            .get_hessian()?;
        if cli.hessian {
            hess.clone().print_hessian();
        }
        if cli.freq {
            println!();
            println!(
                "Note: these are numerical frequencies, from a central finite difference of the \
                 analytical Cartesian gradient, not an analytic Hessian."
            );
            hess.normal_modes()?.print_frequencies()?;
        }
    }

    if cli.moldyn.is_some() {
        let (label, result) = run_ao_moldyn(&mut tasi_mol, cli, md_config(cli)?)?;
        records::dynamics(&result);
        println!("{label} molecular dynamics: {} steps; trajectory: {}", result.steps, result.trajectory_path);
    }

    Ok(())
}

/// Periodic TASI (per-TASI) at the Gamma point.
///
/// Reported energies are **per unit cell**. `--energy`, `--gradient` and
/// `--opt` are available; `--opt` relaxes atoms and cell together by default,
/// since optimizing atoms inside a frozen cell is not what a request for a
/// periodic optimization usually means. Use `--relax atoms` for that.
/// Frequencies and MD are not implemented for the periodic path.
fn run_periodic_tasi(
    mol: &mut Molecule,
    cli: &Cli,
    params: &TasiEhtParams,
    options: &PeriodicTasiOptions,
) -> Result<()> {
    use behemoth::hamiltonian::tasi_eht_hamiltonian::periodic::{
        periodic_tasi_energy, periodic_tasi_gradient,
    };

    for (requested, task) in [
        (cli.hessian, "the Hessian"),
        (cli.freq, "frequencies"),
        (cli.moldyn.is_some(), "molecular dynamics"),
        (cli.stda, "sTDA"),
    ] {
        if requested {
            bail!("periodic TASI supports energies and gradients only; {task} is not implemented");
        }
    }

    print_report_heading("Periodic TASI (per-TASI) calculation");
    let bohr_to_ang = 0.529_177_210_903_f64;
    let mesh = behemoth::hamiltonian::tasi_eht_hamiltonian::periodic::energy::mesh_for(options)?;
    if mesh.is_gamma_only() {
        println!("Sampling:              Gamma point only");
    } else {
        println!(
            "Sampling:              {}x{}x{} mesh, {} point(s){}",
            options.kmesh[0],
            options.kmesh[1],
            options.kmesh[2],
            mesh.points.len(),
            if mesh.time_reversal_folded {
                " after time-reversal folding"
            } else {
                ""
            }
        );
    }
    println!("Basis:                 {}", params.basis_kind.name());
    println!(
        "Electronic temperature: {:.1} K{}",
        options.temperature_k,
        if options.temperature_k > 0.0 {
            " (Fermi smearing; energies are free energies)"
        } else {
            " (sharp occupations)"
        }
    );
    println!("Overlap image cutoff:  {:.3} bohr", options.overlap_cutoff);
    println!("Repulsion image cutoff: {:.3} bohr", options.repulsion_cutoff);
    println!(
        "Dispersion cutoff:     {:.3} bohr (plus the analytic R^-3 tail)",
        options.dispersion_cutoff
    );
    println!();
    println!("Lattice vectors (Angstrom):");
    for (index, vector) in options.lattice.iter().enumerate() {
        println!(
            "  a{}  {:>14.8} {:>14.8} {:>14.8}",
            index + 1,
            vector[0] * bohr_to_ang,
            vector[1] * bohr_to_ang,
            vector[2] * bohr_to_ang
        );
    }
    println!();
    if mesh.is_gamma_only() {
        println!();
        println!("Note: Gamma-only sampling opens a gap at k = 0 that is an artifact of");
        println!("      sampling one point. Use a k-point mesh for a metal.");
    }

    let tol = cli.scf_energy_threshold;
    let cell = mol.clone().basis("sto-3g");

    let report = |result: &PeriodicTasiResult| {
        println!();
        println!("Periodic TASI energy components (per unit cell)");
        println!("Lattice images in the overlap sum: {}", result.image_count);
        println!("Electrons per cell:      {:>18.6}", result.nelec);
        println!("Fermi level:             {:>18.10} Hartree", result.fermi_level);
        match result.band_gap() {
            Some(gap) => println!(
                "Band gap:                {:>18.10} Hartree ({:.3} eV)",
                gap,
                gap * 27.211_386_245_988
            ),
            None => println!("Band gap:                             (no gap: all bands filled or empty)"),
        }
        println!("Band energy (Eelec):     {:>18.10} Hartree", result.e_band);
        println!("Repulsion (Erep):        {:>18.10} Hartree", result.e_rep);
        if result.e_disp != 0.0 {
            println!("TS dispersion (Edisp):   {:>18.10} Hartree", result.e_disp);
        }
        if result.e_entropy != 0.0 {
            println!("Entropy term (-TS):      {:>18.10} Hartree", result.e_entropy);
        }
        println!("Total energy:            {:>18.10} Hartree", result.e_tot);
    };

    if cli.opt {
        let settings = cli::periodic::cell_optimization_from_cli(cli);
        let relaxed = behemoth::hamiltonian::tasi_eht_hamiltonian::periodic::optimize_cell(
            &cell, params, options, &settings, tol,
        )?;
        println!();
        println!("Relaxed cell (Angstrom):");
        for (index, vector) in relaxed.lattice.iter().enumerate() {
            println!(
                "  a{}  {:>14.8} {:>14.8} {:>14.8}",
                index + 1,
                vector[0] * bohr_to_ang,
                vector[1] * bohr_to_ang,
                vector[2] * bohr_to_ang
            );
        }
        println!("  Volume: {:.4} bohr^3", relaxed.volume);
        println!();
        println!("Relaxed geometry (Angstrom):");
        for atom in relaxed.molecule.atom.iter() {
            println!(
                "  {:<3} {:>14.8} {:>14.8} {:>14.8}",
                atom.element,
                atom.coord[0] * bohr_to_ang,
                atom.coord[1] * bohr_to_ang,
                atom.coord[2] * bohr_to_ang
            );
        }
        println!();
        println!("Final energy:   {:>18.10} Hartree", relaxed.energy);
        if settings.external_pressure != 0.0 {
            println!("Final enthalpy: {:>18.10} Hartree", relaxed.enthalpy);
        }
        println!(
            "Residual pressure: {:.8} Hartree/bohr^3 ({:.4} GPa)",
            relaxed.pressure,
            relaxed.pressure * 29421.0265
        );
        if !relaxed.converged {
            println!();
            println!("Warning: the relaxation did not meet both convergence criteria.");
        }
        return Ok(());
    }

    let no_primary_task = !cli.energy && !cli.gradient;
    if cli.gradient {
        let result = periodic_tasi_gradient(&cell, params, options, tol)?;
        report(&result.energy);
        println!();
        println!("Analytical per-TASI nuclear gradient (fixed cell)");
        println!("Units: Hartree/bohr");
        print_gradient(&result.gradient);
        println!();
        println!("Stress tensor (Hartree/bohr^3)");
        let stress = behemoth::hamiltonian::tasi_eht_hamiltonian::periodic::stress::stress_from_virial(
            &result.virial,
            &options.lattice,
        );
        for row in stress.iter() {
            println!("  {:>16.10} {:>16.10} {:>16.10}", row[0], row[1], row[2]);
        }
        let pressure = behemoth::hamiltonian::tasi_eht_hamiltonian::periodic::stress::pressure_from_virial(
            &result.virial,
            &options.lattice,
        );
        // 1 Hartree/bohr^3 = 29421.0265 GPa.
        println!("  Pressure: {:.8} Hartree/bohr^3 ({:.4} GPa)", pressure, pressure * 29421.0265);
        let qm_gradient: Vec<[f64; 3]> = result
            .gradient
            .chunks_exact(3)
            .map(|g| [g[0], g[1], g[2]])
            .collect();
        cli::embedding::write_engrad(cli, result.energy.e_tot, &qm_gradient)?;
    } else if cli.energy || no_primary_task {
        let result = periodic_tasi_energy(&cell, params, options, tol)?;
        report(&result);
    }
    Ok(())
}

fn apply_coords_to_cli_molecule(mol: &mut Molecule, x: &[f64]) {
    if x.len() != 3 * mol.natoms {
        return;
    }
    for i in 0..mol.natoms {
        let k = 3 * i;
        let c = [x[k], x[k + 1], x[k + 2]];
        mol.xyz[i] = c;
        mol.atom[i].coord = c;
    }
}

/// Optimize the chosen AO surface, write the trajectory and update the
/// molecule in bohr. Keep the final energy, analytical gradient and DFT
/// grid for each Hessian. Stop on failure before starting follow-ups.
fn run_ao_minimum_optimization(mol: &mut Molecule, cli: &Cli) -> Result<()> {
    let bohr_to_ang = if cli.method != MethodChoice::Xtb {
        cli::cartesian::XYZ_BOHR_TO_ANGSTROM
    } else {
        0.529_177_210_903
    };

    print_two_electron_model(cli);
    // One grid topology for the whole optimisation: geometry-dependent pruning
    // plans (adaptive, AMG) are made at the first geometry and reused, so the
    // energy the optimiser sees is a continuous function of the coordinates.
    let _grid_freeze = behemoth::correlation::dft::TrajectoryGridFreeze::engage();
    let labels = atom_labels(mol);
    let (method_label, mut objective) = build_ao_optimizer_objective(mol.clone(), cli)?;
    let options = GeomOptOptions {
        max_cycles: 100,
        g_rms_tol: 1.0e-4,
        max_step_internal: 0.2,
        verbosity: cli.verbosity.max(1),
        ..GeomOptOptions::default()
    };

    let options = cli.optimization_tolerances.internal(options);
    println!("{method_label} minimum geometry optimization");
    if cli.method != MethodChoice::Xtb {
        println!("  opt-coord   : {}", opt_coord_label(cli.opt_coord));
    }
    let result = cli::minimum_coordinates::minimize(&mut objective, cli.opt_coord, options)?;
    records::collect(|out| {
        out.insert("optimization".into(), serde_json::json!({
            "energy_hartree": result.energy, "converged": result.converged,
            "cycles": result.cycles, "symbols": labels,
            "coordinates_bohr": result.x, "rms_gradient_hartree_per_bohr": result.grad_rms,
        }));
    });
    write_xyz_file(
        "optimized_geometry.xyz",
        &labels,
        &result.x,
        bohr_to_ang,
        &format!("{method_label} E = {:.12} Eh", result.energy),
    )?;
    write_xyz_trajectory(
        "optimization_trajectory.xyz",
        &labels,
        &result.trajectory,
        &result.trajectory_energies,
        bohr_to_ang,
    )?;
    apply_coords_to_cli_molecule(mol, &result.x);
    records::ordinary(|out| {
        out.insert("energy_hartree".into(), serde_json::json!(result.energy));
        out.insert("geometry".into(), serde_json::json!({
            "symbols": labels, "coordinates_bohr": mol.xyz,
        }));
        let frames: Vec<_> = result.trajectory.iter().zip(&result.trajectory_energies)
            .map(|(x, e)| serde_json::json!({
                "energy_hartree": e,
                "geometry": { "symbols": labels, "coordinates_bohr": x.chunks_exact(3).collect::<Vec<_>>() },
                "rms_gradient": null,
            })).collect();
        out.insert("trajectory".into(), serde_json::json!(frames));
    });

    println!();
    println!("Minimum optimization result");
    println!("  method      : {method_label}");
    println!("  converged   : {}", result.converged);
    println!("  cycles      : {}", result.cycles);
    println!("  E(final)    : {:>18.12} Eh", result.energy);
    println!("  RMS(g)      : {:>18.10} Eh/bohr", result.grad_rms);
    println!("  geometry    : optimized_geometry.xyz");
    println!("  trajectory  : optimization_trajectory.xyz");
    println!();
    println!("Final coordinates (Angstrom)");
    print_coords(&labels, &result.x, bohr_to_ang);

    // `Opt Grad` prints the final gradient already returned by the optimizer;
    // it must not launch an additional single-point gradient calculation.
    if cli.gradient {
        let gradient = result
            .gradient
            .chunks_exact(3)
            .map(|atom| [atom[0], atom[1], atom[2]])
            .collect::<Vec<_>>();
        println!();
        print_atomic_gradient("Final nuclear gradient", &gradient);
        if cli.method != MethodChoice::Xtb && result.converged {
            cli::embedding::write_engrad(cli, result.energy, &gradient)?;
        }
    }
    if !result.converged {
        bail!("geometry optimization did not converge; last geometry saved to optimized_geometry.xyz; follow-up frequencies/MD were not started");
    }
    Ok(())
}

fn run_xtb(mol: &mut Molecule, cli: &Cli) -> Result<()> {
    if cli.stda && cli.stda_orbitals == StddftOrbitalSource::OriginalStdaXtb {
        print_report_heading("sTDA calculation");
        println!("Orbital model:  original sTDA-xTB (Grimme-Bannwarth 2016)");
        println!("VTB parameters: parameters/xtb/param_stda1.xtb");
        println!("xTB parameters: parameters/xtb/param_stda2.xtb");
        println!("Citation:       J. Chem. Phys. 145, 054103 (2016); DOI 10.1063/1.4959605");
        let mut generator = OriginalStdaXtbOptions::default();
        if let Some(executable) = &cli.xtb4stda_executable {
            generator.executable = executable.clone();
        }
        let mut options = StddftOptions::default();
        options.number_of_roots = Some(cli.stda_roots);
        if let Some(emax_ev) = cli.stddft_emax_ev {
            options.spectral_range_ev = emax_ev;
        }
        let result = stda_spectrum_from_original_xtb(mol, &generator, options)?;
        result.print_report();
        write_stddft_spectrum_file(&result, "stda_spectrum.dat")?;
        return Ok(());
    }

    let params = load_xtb_params(cli)?;
    apply_scf_cli_options(mol, cli);
    mol.method.xtb_atom_multipoles = (cli.rpa || cli.tda) && cli.rpa_multipole_kernel;
    mol.method.xtb_dipole_matrices = cli.electric_properties || cli.stda;
    print_report_heading("GFN1-xTB calculation");
    println!("Initial guess:  GFN1-xTB H0 generalized diagonalization");
    if cli.elec_temp > 0.0 {
        println!("Fermi smearing: enabled at {:.3} K", cli.elec_temp);
    } else {
        println!("Fermi smearing: disabled (integer occupations)");
    }
    println!("SCF mixer:      {:?}", cli.scf_mixer);
    if let Some(path) = &cli.point_charge_file {
        let path_str = path.to_string_lossy();
        let mut embedding = PointChargeEmbedding::from_external_point_charge_file(&path_str)
            .with_context(|| format!("failed to read point-charge file {}", path.display()))?;
        if let Some(pcgrad_path) = &cli.point_charge_pcgrad {
            embedding = embedding.with_pcgrad_path(pcgrad_path.to_string_lossy().to_string());
        }
        mol.method.point_charge_embedding = Some(embedding);
    }
    let mut energy_result: Option<XtbEnergy> = None;

    if cli.opt {
        let mut opts = GeomOptOptions::default();
        opts.max_cycles = 100;
        opts.g_rms_tol = 1.0e-4;
        opts.max_step_internal = 0.2;
        opts.verbosity = cli.verbosity.max(1);
        let opts = cli.optimization_tolerances.internal(opts);

        println!("Geometry optimization");
        let labels = atom_labels(mol);
        let res = mol
            .method(MethodModel::XtbGfn1(params.clone()))
            .set_spinpol(cli.spin)
            .set_scf_mixer(cli.scf_mixer)
            .verbosity(cli.verbosity)
            .run_geomopt(opts)?;
        write_xyz_file(
            "optimized_geoemtry.xyz",
            &labels,
            &res.x,
            params.bohr_to_ang,
            &format!("E = {:.10} Eh", res.energy),
        )?;
        write_xyz_trajectory(
            "optimization_trajectory.xyz",
            &labels,
            &res.trajectory,
            &res.trajectory_energies,
            params.bohr_to_ang,
        )?;
        apply_coords_to_cli_molecule(mol, &res.x);
        println!();
        println!("  converged : {}", res.converged);
        println!("  cycles    : {}", res.cycles);
        println!("  E(final)  : {:>18.10} Eh", res.energy);
        println!("  RMS(g)    : {:>18.10} Eh/bohr", res.grad_rms);
        println!();
        println!("  final coordinates (Angstrom):");
        print_coords(&labels, &res.x, params.bohr_to_ang);
        println!();
        println!("  wrote optimized geometry: optimized_geoemtry.xyz");
        println!("  wrote optimization trajectory: optimization_trajectory.xyz");
        energy_result = None;
    }

    if cli.moldyn.is_some() {
        let cfg = md_config(cli)?;
        let ensemble_label = match cfg.ensemble {
            MdEnsemble::Nve => "NVE",
            MdEnsemble::Nvt => "NVT",
        };
        println!("Molecular dynamics ({ensemble_label})");
        let result = mol
            .method(MethodModel::XtbGfn1(params.clone()))
            .set_spinpol(cli.spin)
            .set_scf_mixer(cli.scf_mixer)
            .verbosity(cli.verbosity)
            .run_moldyn(cfg)?;
        records::dynamics(&result);
        println!("  steps      : {}", result.steps);
        println!("  trajectory : {}", result.trajectory_path);
        energy_result = None;
    }

    if cli.energy
        || cli.population
        || (!cli.opt
            && !cli.gradient
            && !cli.hessian
            && !cli.freq
            && !cli.population
            && !cli.electric_properties
            && !cli.apsg
            && !cli.rpa
            && !cli.stda
            && cli.moldyn.is_none()
            && cli.localize.is_none()
            && !cli.finite_field_dipole
            && !cli.finite_field_polarizability)
    {
        let e = mol
            .method(MethodModel::XtbGfn1(params.clone()))
            .set_spinpol(cli.spin)
            .set_scf_mixer(cli.scf_mixer)
            .verbosity(cli.verbosity)
            .get_xtb_energy()?;
        print_xtb_components(&e);
        energy_result = Some(e);
    }

    if cli.gradient {
        let (e, grad) = mol
            .method(MethodModel::XtbGfn1(params.clone()))
            .set_spinpol(cli.spin)
            .set_scf_mixer(cli.scf_mixer)
            .verbosity(cli.verbosity)
            .get_xtb_energy_gradient()?;
        println!();
        println!("Analytical GFN1-xTB nuclear gradient");
        println!("Units: Hartree/bohr");
        let gradient_energy = e.total_free_energy_or_internal();
        println!("Energy: {:>18.10} Hartree", gradient_energy);
        if e.thermal.is_some() { println!("Gradient and .engrad energy use the electronic free energy at the selected temperature."); }
        print_gradient(&grad);
        let qm_gradient: Vec<[f64; 3]> = grad.chunks_exact(3).map(|g| [g[0], g[1], g[2]]).collect();
        cli::embedding::write_engrad(cli, gradient_energy, &qm_gradient)?;
        if let Some(pcgrad_path) = &cli.point_charge_pcgrad {
            if let Some(pcgrad) = e.point_charge_gradient.as_deref() {
                write_external_point_charge_gradient(
                    pcgrad_path.to_string_lossy().as_ref(),
                    pcgrad,
                )
                .with_context(|| format!("failed to write pcgrad {}", pcgrad_path.display()))?;
                println!("  wrote point-charge gradient: {}", pcgrad_path.display());
            }
        }
        energy_result = Some(e);
    }

    if cli.hessian || cli.freq {
        let hess = mol
            .method(MethodModel::XtbGfn1(params.clone()))
            .set_spinpol(cli.spin)
            .set_scf_mixer(cli.scf_mixer)
            .verbosity(cli.verbosity)
            .set_hessian_assembly(hessian_assembly_from_cli(cli))
            .get_hessian()?;
        if cli.hessian {
            hess.clone().print_hessian();
        }
        if cli.freq {
            println!();
            println!(
                "Note: these are numerical frequencies, from a central finite difference of the \
                 analytical Cartesian gradient, not an analytic Hessian."
            );
            hess.normal_modes()?.print_frequencies()?;
        }
    }

    {
        let e = ensure_energy(mol, &params, cli, &mut energy_result)?;
        if let Some(scf) = e.scf_data.as_ref() {
            println!();
            print_xtb_ts_dispersion(scf)?;
        }
    }

    if cli.population {
        let e = ensure_energy(mol, &params, cli, &mut energy_result)?;
        println!();
        e.population_analysis()?;
    }

    if cli.electric_properties {
        let e = ensure_energy(mol, &params, cli, &mut energy_result)?;
        let scf = e
            .scf_data
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("SCF data missing for electric property analysis"))?;

        let mu = dipole_from_scf(scf)?;
        let norm = (mu[0] * mu[0] + mu[1] * mu[1] + mu[2] * mu[2]).sqrt();
        let alpha = ts_alpha_from_scf(scf)?;
        let bohr_to_ang = 0.529_177_210_9_f64;

        println!();
        println!("Electric properties");
        println!("  SCF dipole (exact AO if available):");
        println!(
            "    a.u.  [{:>12.6}, {:>12.6}, {:>12.6}] |mu| = {:>12.6}",
            mu[0], mu[1], mu[2], norm
        );
        println!(
            "    D     [{:>12.6}, {:>12.6}, {:>12.6}] |mu| = {:>12.6}",
            mu[0] * AU_TO_DEBYE,
            mu[1] * AU_TO_DEBYE,
            mu[2] * AU_TO_DEBYE,
            norm * AU_TO_DEBYE
        );
        println!("  Tkatchenko-Scheffler polarizability:");
        println!(
            "    alpha = {:>12.6} a0^3  {:>12.6} Ang^3",
            alpha,
            alpha * bohr_to_ang.powi(3)
        );
    }

    if let Some(choice) = cli.localize {
        let e = ensure_energy(mol, &params, cli, &mut energy_result)?;
        match choice {
            LocalizationChoice::PipekMezey => {
                let _ = e.localize_occupied_pipek_mezey_with_options(XtbLocalizationOptions {
                    pm_options: PipekMezeyOptions {
                        threshold: 1.0e-10,
                        ..PipekMezeyOptions::default()
                    },
                    print_analysis: true,
                    ..XtbLocalizationOptions::default()
                })?;
            }
            LocalizationChoice::Boys => {
                let wfn = e
                    .wavefunction
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("xTB wavefunction data missing"))?;
                localize_boys_spin_block(
                    "alpha",
                    wfn,
                    &wfn.c_alpha,
                    &wfn.occ_alpha,
                    &wfn.mo_energies_alpha,
                )?;
                if wfn.occ_beta.iter().any(|&occ| occ > OCC_THRESHOLD)
                    && !same_spin_block(&wfn.occ_alpha, &wfn.occ_beta, &wfn.c_alpha, &wfn.c_beta)
                {
                    localize_boys_spin_block(
                        "beta",
                        wfn,
                        &wfn.c_beta,
                        &wfn.occ_beta,
                        &wfn.mo_energies_beta,
                    )?;
                }
            }
        }
    }

    if cli.apsg {
        let e = ensure_energy(mol, &params, cli, &mut energy_result)?;
        let frozen = frozen_apsg_correction_from_xtb(
            e,
            FrozenApsgOptions {
                localization: frozen_apsg_localization(cli.apsg_localize),
                ..FrozenApsgOptions::default()
            },
        )?;
        let full = rassolov_ssg_correction_from_xtb(
            e,
            RassolovSsgOptions {
                localization: rassolov_apsg_localization(cli.apsg_localize),
                max_migration_sweeps: cli.apsg_max_migration_sweeps,
                max_subspace_size: cli.apsg_max_subspace_size,
                migration_threshold: cli.apsg_migration_threshold,
                ..RassolovSsgOptions::default()
            },
        )?;
        print_apsg_summary(
            e.e_total,
            frozen.correlation_energy,
            frozen.corrected_energy,
            full.correlation_energy,
            full.corrected_energy,
        );
        frozen.print_report();
        full.print_report();
    }

    if cli.rpa {
        let e = ensure_energy(mol, &params, cli, &mut energy_result)?;
        let rpa_options = RpaXtbOptions {
            active_energy_window_ev: cli.rpa_active_energy_window_ev,
            response_kernel_scale: cli.rpa_response_kernel_scale,
            atomic_hardness_source: cli.rpa_atomic_hardness_source,
            kernel_model: cli.rpa_kernel_model,
            rpa_stability_threshold: cli.rpa_stability_threshold,
            use_multipole_kernel: cli.rpa_multipole_kernel,
            multipole_lmax: cli.rpa_multipole_lmax,
            multipole_lambda_dipole: cli.rpa_multipole_lambda_dipole,
            multipole_lambda_quadrupole: cli.rpa_multipole_lambda_quadrupole,
            multipole_exchange_eta: cli.rpa_multipole_exchange_eta,
            multipole_exchange_alpha_inv_angstrom: cli.rpa_multipole_exchange_alpha,
            ..RpaXtbOptions::default()
        };
        match rpa_xtb_correction_from_xtb(e, rpa_options.clone()) {
            Ok(rpa) => {
                rpa.print_report();
                print_rpa_assignments(&rpa);
                write_rpa_spectrum_file(&rpa, "rpa_spectrum.dat")?;
            }
            Err(err) if supports_tda_fallback(&err) => {
                println!();
                println!("RPA unstable; TDA spectrum available.");
                println!("RPA failure reason: {err}");
                let tda = tda_xtb_spectrum_from_xtb(e, rpa_options)?;
                tda.print_report();
                print_tda_assignments(&tda);
                write_tda_spectrum_file(&tda, "tda_spectrum.dat")?;
            }
            Err(err) => return Err(err),
        }
    }

    if cli.tda {
        let e = ensure_energy(mol, &params, cli, &mut energy_result)?;
        let tda_options = RpaXtbOptions {
            active_energy_window_ev: cli.rpa_active_energy_window_ev,
            response_kernel_scale: cli.rpa_response_kernel_scale,
            atomic_hardness_source: cli.rpa_atomic_hardness_source,
            kernel_model: cli.rpa_kernel_model,
            rpa_stability_threshold: cli.rpa_stability_threshold,
            use_multipole_kernel: cli.rpa_multipole_kernel,
            multipole_lmax: cli.rpa_multipole_lmax,
            multipole_lambda_dipole: cli.rpa_multipole_lambda_dipole,
            multipole_lambda_quadrupole: cli.rpa_multipole_lambda_quadrupole,
            multipole_exchange_eta: cli.rpa_multipole_exchange_eta,
            multipole_exchange_alpha_inv_angstrom: cli.rpa_multipole_exchange_alpha,
            ..RpaXtbOptions::default()
        };
        let tda = tda_xtb_spectrum_from_xtb(e, tda_options)?;
        tda.print_report();
        print_tda_assignments(&tda);
        write_tda_spectrum_file(&tda, "tda_spectrum.dat")?;
    }

    if cli.stda {
        println!();
        println!("sTDA orbital model: Behemoth GFN1-xTB (explicit user selection)");
        let e = ensure_energy(mol, &params, cli, &mut energy_result)?;
        let mut options = StddftOptions::default();
        options.number_of_roots = Some(cli.stda_roots);
        if let Some(emax_ev) = cli.stddft_emax_ev {
            options.spectral_range_ev = emax_ev;
        }
        let result = stda_spectrum_from_xtb(e, options)?;
        result.print_report();
        write_stddft_spectrum_file(&result, "stda_spectrum.dat")?;
    }

    if cli.finite_field_dipole {
        let _ = mol
            .method(MethodModel::XtbGfn1(params.clone()))
            .set_spinpol(cli.spin)
            .set_scf_mixer(cli.scf_mixer)
            .verbosity(cli.verbosity)
            .finite_field_dipole(cli.field)?;
    }

    if cli.finite_field_polarizability {
        let _ = mol
            .method(MethodModel::XtbGfn1(params))
            .set_spinpol(cli.spin)
            .set_scf_mixer(cli.scf_mixer)
            .verbosity(cli.verbosity)
            .finite_field_polarizability(cli.field)?;
    }

    Ok(())
}

fn ensure_energy<'a>(
    mol: &mut Molecule,
    params: &XtbParams,
    cli: &Cli,
    slot: &'a mut Option<XtbEnergy>,
) -> Result<&'a XtbEnergy> {
    if slot.is_none() {
        *slot = Some(
            mol.method(MethodModel::XtbGfn1(params.clone()))
                .set_spinpol(cli.spin)
                .set_scf_mixer(cli.scf_mixer)
                .verbosity(cli.verbosity)
                .get_xtb_energy()?,
        );
    }
    Ok(slot.as_ref().expect("energy result must be present"))
}

fn md_config(cli: &Cli) -> Result<MdConfig> {
    let ensemble = cli.moldyn.unwrap_or(MdEnsemble::Nve);
    if cli.timestep_fs <= 0.0 {
        bail!("--timestep_fs must be positive");
    }
    if cli.maxstep == 0 {
        bail!("--maxstep must be greater than zero");
    }
    if ensemble == MdEnsemble::Nvt && cli.nvt_temp <= 0.0 {
        bail!("--NVT_temp must be positive for NVT dynamics");
    }
    if let Some(init_temp) = cli.init_temp {
        if init_temp <= 0.0 {
            bail!("--init_temp must be positive when provided");
        }
    }
    if cli.xtb_md_guess_max_charge_step < 0.0 {
        bail!("--xtb-md-guess-max-charge-step must be non-negative");
    }
    if cli.xtb_md_guess_slow_factor < 1.0 {
        bail!("--xtb-md-guess-slow-factor must be at least 1.0");
    }
    if !(0.0..=1.0).contains(&cli.xtb_md_guess_aux_damping) {
        bail!("--xtb-md-guess-aux-damping must be between 0 and 1");
    }
    if cli.xtb_md_guess_aux_omega_dt < 0.0 {
        bail!("--xtb-md-guess-aux-omega-dt must be non-negative");
    }

    let thermostat = if ensemble == MdEnsemble::Nvt {
        Some(match cli.nvt_thermostat {
            ThermostatChoice::Langevin => MdThermostat::Langevin {
                gamma_fs: cli.nvt_thermostat_parameter,
            },
            ThermostatChoice::Berendsen => MdThermostat::Berendsen {
                tau_fs: cli.nvt_thermostat_parameter,
            },
            ThermostatChoice::Andersen => MdThermostat::Andersen {
                collision_rate: cli.nvt_thermostat_parameter,
            },
            ThermostatChoice::NoseHoover => MdThermostat::NoseHoover {
                chain_length: 3,
                wopt: cli.nvt_thermostat_parameter,
                mts: 2,
            },
            ThermostatChoice::AndersenCollective => MdThermostat::AndersenCollective {
                collision_time_fs: cli.nvt_thermostat_parameter,
            },
            ThermostatChoice::NoseHooverGlobal => MdThermostat::NoseHooverGlobal {
                tau_fs: cli.nvt_thermostat_parameter,
            },
            // Reference file names, as in Smite and the GLE4MD Fortran; the
            // C matrix is optional and defaults to kT.
            ThermostatChoice::Gle => MdThermostat::Gle {
                wopt_fs: cli.nvt_thermostat_parameter,
                a_matrix: "GLE-A".to_string(),
                c_matrix: Some("GLE-C".to_string()),
            },
        })
    } else {
        None
    };

    Ok(MdConfig {
        ensemble,
        steps: cli.maxstep,
        timestep_fs: cli.timestep_fs,
        integrator: cli.integrator,
        trajectory_path: "moldyn_trajectory.xyz".to_string(),
        initial_temperature: cli.init_temp.or(if ensemble == MdEnsemble::Nvt {
            Some(cli.nvt_temp)
        } else {
            None
}),
        target_temperature: if ensemble == MdEnsemble::Nvt {
            Some(cli.nvt_temp)
        } else {
            None
        },
        thermostat,
        random_seed: Some(42),
        print_interval: cli.md_print_interval,
        trajectory_interval: cli.trajectory_interval,
        spectrum_output: None,
        spectrum_max_freq_cm1: None,
        xtb_md_initial_guess: Some(XtbMdInitialGuessOptions {
            strategy: cli.xtb_md_initial_guess.unwrap_or_default(),
            linear_alpha: cli.xtb_md_guess_linear_alpha,
            quadratic_alpha1: cli.xtb_md_guess_quadratic_alpha1,
            quadratic_alpha2: cli.xtb_md_guess_quadratic_alpha2,
            max_charge_step: cli.xtb_md_guess_max_charge_step,
            slow_iteration_factor: cli.xtb_md_guess_slow_factor,
            slow_iteration_margin: cli.xtb_md_guess_slow_margin,
            min_slow_iterations: cli.xtb_md_guess_min_slow_iterations,
            auxiliary_omega_dt: cli.xtb_md_guess_aux_omega_dt,
            auxiliary_damping: cli.xtb_md_guess_aux_damping,
        }),
        xtb_md_scf_diagnostics: cli.xtb_md_scf_diagnostics,
        // Isolated molecule: momentum is conserved, so its centre of mass is
        // not a thermal degree of freedom.
        remove_center_of_mass: true,
        periodic_wrap: None,
        constraints: Vec::new(),
        masses_amu: None,
        initial_velocities: None,
        freeze_grid: cli.md_grid_freeze,
    })
}

fn load_tasi_params(cli: &Cli) -> Result<TasiEhtParams> {
    let mut params=match &cli.tasi_params {
        Some(file)=>{
            let name=file.to_str().context("TASI parameter filename must be UTF-8")?;
            if file.extension().is_some_and(|ext|ext.eq_ignore_ascii_case("json")) {
                TasiEhtParams::from_json_file(name)
            }else{
                TasiEhtParams::from_file(name)
            }.with_context(||format!("failed to parse TASI parameter file {}",file.display()))?
        }
        None=>TasiEhtParams::from_default_json_file()?,
    };
    // `tasi` evaluates the model in exact Slater orbitals; `gtasi` keeps the
    // historical rescaled STO-3G expansion. The parameters are identical.
    params.basis_kind = if cli.tasi_gaussian_basis {
        TasiBasisKind::Gaussian
    } else {
        TasiBasisKind::Slater
    };
    // `tasi1` resolves the short-range repulsion by atomic shell instead of by
    // atom type; everything else about the model is unchanged.
    params.repulsion_kind = if cli.tasi1_shell_repulsion {
        TasiRepulsionKind::ShellResolved
    } else {
        TasiRepulsionKind::AtomResolved
    };
    Ok(params)
}

fn load_xtb_params(cli: &Cli) -> Result<XtbParams> {
    if let Some(path) = &cli.gfn1_json_params {
        return XtbParams::from_gfn1_json_file(path.to_str().expect("valid UTF-8 path"))
            .with_context(|| {
                format!(
                    "failed to parse GFN1 JSON parameter file {}",
                    path.display()
                )
            });
    }

    XtbParams::from_default_gfn1_json_file()
        .context("failed to parse bundled GFN1 parameters")
}

fn print_tasi_components(e: &TasiEhtResult) {
    println!("TASI SEOEM energy");
    println!("Electronic energy:           {:>18.10} Hartree", e.e_elec);
    println!("Pair repulsion:              {:>18.10} Hartree", e.e_rep);
    println!("Embedding core interaction:  {:>18.10} Hartree", e.embedding_core_energy);
    println!("Model energy:                {:>18.10} Hartree", e.e0);
    println!("TS dispersion:               {:>18.10} Hartree", e.e_disp);
    println!("------------------------------------------------------");
    println!("Total energy (all terms):    {:>18.10} Hartree", e.e_tot);
    println!("======================================================");
    println!("Electrons:                   {}", e.nelec);
    println!("Occupied orbitals:           {}", e.nocc);
}

fn print_xtb_components(e: &XtbEnergy) {
    let scf_energy = e.e_total - e.e_disp;
    println!("GFN1-xTB energy");
    println!(
        "Electronic terms (0th/2nd/3rd): {:>14.8} {:>14.8} {:>14.8}",
        e.e1, e.e2, e.e3
    );
    println!("Electronic energy:           {:>18.10} Hartree", e.e_elec);
    println!("Repulsion energy:            {:>18.10} Hartree", e.e_rep);
    println!("SCF energy:                  {:>18.10} Hartree", scf_energy);
    println!("Dispersion:                  {:>18.10} Hartree", e.e_disp);
    println!("------------------------------------------------------");
    println!("Total energy (all terms):    {:>18.10} Hartree", e.e_total);
    println!("======================================================");
    if let Some(thermal) = &e.thermal {
        println!();
        println!(
            "Electronic finite-temperature terms (T = {:.3} K)",
            thermal.temperature_k
        );
        println!(
            "Electronic entropy:          {:>18.10} Hartree/K",
            thermal.entropy_hartree_per_k
        );
        println!(
            "Entropy term (T*S):          {:>18.10} Hartree",
            thermal.entropy_term_hartree
        );
        println!(
            "Electronic free energy:      {:>18.10} Hartree",
            thermal.electronic_free_energy
        );
        println!(
            "Total free energy:           {:>18.10} Hartree",
            thermal.total_free_energy
        );
        println!(
            "Zero-K extrapolated energy:  {:>18.10} Hartree",
            thermal.total_zero_temp_extrapolated
        );
    }
}

fn write_rpa_spectrum_file(rpa: &RpaXtbResult, path: &str) -> Result<()> {
    let mut file = fs::File::create(path)?;
    writeln!(file, "# root energy_eV wavelength_nm oscillator_strength")?;
    for root in 0..rpa.rpa_energies.len() {
        let energy_ev = rpa.rpa_energies[root] * HARTREE_TO_EV;
        let wavelength_nm = if energy_ev > 0.0 {
            EV_NM_PRODUCT / energy_ev
        } else {
            f64::INFINITY
        };
        let osc = rpa
            .rpa_oscillator_strengths
            .as_ref()
            .and_then(|values| values.get(root))
            .copied()
            .unwrap_or(0.0);
        writeln!(
            file,
            "{:<6} {:>16.8} {:>16.8} {:>16.8}",
            root + 1,
            energy_ev,
            wavelength_nm,
            osc
        )?;
    }
    println!("Wrote RPA spectrum to {path}");
    Ok(())
}

fn write_tda_spectrum_file(tda: &TdaXtbResult, path: &str) -> Result<()> {
    let mut file = fs::File::create(path)?;
    writeln!(file, "# root energy_eV wavelength_nm oscillator_strength")?;
    for root in 0..tda.tda_energies.len() {
        let energy_ev = tda.tda_energies[root] * HARTREE_TO_EV;
        let wavelength_nm = if energy_ev > 0.0 {
            EV_NM_PRODUCT / energy_ev
        } else {
            f64::INFINITY
        };
        let osc = tda
            .tda_oscillator_strengths
            .as_ref()
            .and_then(|values| values.get(root))
            .copied()
            .unwrap_or(0.0);
        writeln!(
            file,
            "{:<6} {:>16.8} {:>16.8} {:>16.8}",
            root + 1,
            energy_ev,
            wavelength_nm,
            osc
        )?;
    }
    println!("Wrote TDA spectrum to {path}");
    Ok(())
}

fn write_stddft_spectrum_file(response: &StddftResult, path: &str) -> Result<()> {
    let mut file = fs::File::create(path)?;
    writeln!(
        file,
        "# root  energy_eV  wavelength_nm  oscillator_strength"
    )?;
    let strengths = response.oscillator_strengths.as_deref().unwrap_or(&[]);
    records::spectrum(
        "simplified response", "as requested", &response.excitation_energies,
        response.oscillator_strengths.as_deref(),
    );
    for (root, &energy) in response.excitation_energies.iter().enumerate() {
        let energy_ev = energy * HARTREE_TO_EV;
        let wavelength_nm = if energy_ev > 0.0 {
            EV_NM_PRODUCT / energy_ev
        } else {
            f64::INFINITY
        };
        let strength = strengths.get(root).copied().unwrap_or(f64::NAN);
        writeln!(
            file,
            "{:<6} {:>16.8} {:>16.8} {:>16.8}",
            root + 1,
            energy_ev,
            wavelength_nm,
            strength
        )?;
    }
    println!(
        "Wrote {} spectrum to {path}",
        response.response_mode.as_str()
    );
    Ok(())
}

#[cfg(feature = "libxc")]
fn write_unrestricted_stddft_spectrum_file(
    response: &UnrestrictedStddftResult,
    path: &str,
) -> Result<()> {
    let mut file = fs::File::create(path)?;
    writeln!(
        file,
        "# WARNING: OPEN-SHELL sTDA/sTD-DFT PARAMETERS HAVE NOT BEEN FIT"
    )?;
    writeln!(
        file,
        "# DO NOT TRUST THESE RESULTS QUANTITATIVELY; use them for validation/fitting only"
    )?;
    writeln!(
        file,
        "# root  energy_eV  wavelength_nm  oscillator_strength"
    )?;
    let strengths = response.oscillator_strengths.as_deref().unwrap_or(&[]);
    records::spectrum(
        "simplified response", "as requested", &response.excitation_energies,
        response.oscillator_strengths.as_deref(),
    );
    for (root, &energy) in response.excitation_energies.iter().enumerate() {
        let energy_ev = energy * HARTREE_TO_EV;
        let wavelength_nm = if energy_ev > 0.0 {
            EV_NM_PRODUCT / energy_ev
        } else {
            f64::INFINITY
        };
        let strength = strengths.get(root).copied().unwrap_or(f64::NAN);
        writeln!(
            file,
            "{:<6} {:>16.8} {:>16.8} {:>16.8}",
            root + 1,
            energy_ev,
            wavelength_nm,
            strength
        )?;
    }
    println!(
        "Wrote unrestricted {} spectrum to {path}",
        response.response_mode.as_str()
    );
    Ok(())
}

fn atom_labels(mol: &Molecule) -> Vec<String> {
    mol.atom.iter().map(|a| a.element.clone()).collect()
}

fn print_coords(labels: &[String], x: &[f64], bohr_to_ang: f64) {
    for i in 0..(x.len() / 3) {
        let k = 3 * i;
        println!(
            "  {:>2} {:>13.7} {:>13.7} {:>13.7}",
            labels.get(i).map(|s| s.as_str()).unwrap_or("?"),
            x[k] * bohr_to_ang,
            x[k + 1] * bohr_to_ang,
            x[k + 2] * bohr_to_ang
        );
    }
}

fn write_xyz_file(
    path: &str,
    labels: &[String],
    x: &[f64],
    bohr_to_ang: f64,
    comment: &str,
) -> Result<()> {
    let mut file = fs::File::create(path)?;
    write_xyz_frame(&mut file, labels, x, bohr_to_ang, comment)
}

fn write_xyz_trajectory(
    path: &str,
    labels: &[String],
    frames: &[Vec<f64>],
    energies: &[f64],
    bohr_to_ang: f64,
) -> Result<()> {
    let mut file = fs::File::create(path)?;
    for (i, frame) in frames.iter().enumerate() {
        let comment = match energies.get(i) {
            Some(e) => format!("cycle {} E = {:.10} Eh", i + 1, e),
            None => format!("cycle {}", i + 1),
        };
        write_xyz_frame(&mut file, labels, frame, bohr_to_ang, &comment)?;
    }
    Ok(())
}

fn write_xyz_frame<W: Write>(
    writer: &mut W,
    labels: &[String],
    x: &[f64],
    bohr_to_ang: f64,
    comment: &str,
) -> Result<()> {
    writeln!(writer, "{}", labels.len())?;
    writeln!(writer, "{}", comment)?;
    for i in 0..labels.len() {
        let k = 3 * i;
        writeln!(
            writer,
            "{:>2} {:>15.8} {:>15.8} {:>15.8}",
            labels[i],
            x[k] * bohr_to_ang,
            x[k + 1] * bohr_to_ang,
            x[k + 2] * bohr_to_ang
        )?;
    }
    Ok(())
}

fn print_gradient(grad: &[f64]) {
    for i in 0..(grad.len() / 3) {
        let k = 3 * i;
        println!(
            "  {:>4} {:>14.7} {:>14.7} {:>14.7}",
            i + 1,
            grad[k],
            grad[k + 1],
            grad[k + 2]
        );
    }
}

fn localize_boys_spin_block(
    spin_label: &str,
    wfn: &XtbWavefunction,
    coefficients: &Array2<f64>,
    occupations: &[f64],
    mo_energies: &[f64],
) -> Result<()> {
    localize_boys_spin_block_generic(
        spin_label,
        &wfn.overlap,
        &wfn.ao_to_atom,
        &wfn.atom_coords_bohr,
        &wfn.atom_labels,
        Some(&wfn.ao_kinds),
        coefficients,
        occupations,
        mo_energies,
    )
}

/// Same as [`localize_boys_spin_block`], but generic over the wavefunction
/// source (xTB's own `XtbWavefunction` or an ab-initio SCF result) instead of
/// tied to xTB's type -- `boys_approx_localize` itself only ever needed the
/// overlap, AO-to-atom map, and atom coordinates, never anything xTB-specific
/// (see its own doc comment).
///
/// `ao_kinds` enables one purely cosmetic extra column in the printed
/// orbital-character table (see [`LocalizedOrbitalAnalysisInput::ao_kinds`]);
/// ab-initio callers that have no equivalent bookkeeping yet can pass `None`.
#[allow(clippy::too_many_arguments)]
fn localize_boys_spin_block_generic(
    spin_label: &str,
    overlap: &Array2<f64>,
    ao_to_atom: &[usize],
    atom_coords_bohr: &[[f64; 3]],
    atom_labels: &[String],
    ao_kinds: Option<&[AoAngularKind]>,
    coefficients: &Array2<f64>,
    occupations: &[f64],
    mo_energies: &[f64],
) -> Result<()> {
    let (c_occ, occ_occ, eps_occ) = select_occupied(coefficients, occupations, mo_energies)?;
    let localized = boys_approx_localize(
        overlap,
        &c_occ,
        ao_to_atom,
        atom_coords_bohr,
        BoysApproxOptions {
            threshold: 1.0e-10,
            ..BoysApproxOptions::default()
        },
    )?;
    let orbital_populations = mulliken_orbital_populations(
        overlap,
        &localized.coefficients,
        ao_to_atom,
        atom_labels.len(),
    )?;
    let analysis = analyze_localized_orbitals(
        LocalizedOrbitalAnalysisInput {
            coefficients: &localized.coefficients,
            orbital_populations: &orbital_populations,
            occupations: &occ_occ,
            atom_labels,
            atom_coords_bohr: Some(atom_coords_bohr),
            ao_to_atom,
            ao_kinds,
            localization_rotation: Some(&localized.rotation),
            canonical_energies: Some(&eps_occ),
        },
        LocalizedOrbitalAnalysisOptions::default(),
    )?;
    println!(
        "{}",
        analysis.format_table(&format!(
            "BoysApprox localized occupied orbitals ({spin_label}):"
        ))
    );
    println!(
        "BoysApprox objective ({spin_label}): {:.8} -> {:.8}",
        localized.objective_initial, localized.objective_final
    );
    Ok(())
}

/// Pipek-Mezey analogue of [`localize_boys_spin_block_generic`], shared by
/// xTB (via its own dedicated `--localize pipekmezey` path today, unchanged)
/// and ab-initio methods. `pipek_mezey_localize` is likewise
/// Hamiltonian-independent (see its own doc comment).
#[allow(clippy::too_many_arguments)]
fn localize_pipek_mezey_spin_block_generic(
    spin_label: &str,
    overlap: &Array2<f64>,
    ao_to_atom: &[usize],
    atom_coords_bohr: &[[f64; 3]],
    atom_labels: &[String],
    ao_kinds: Option<&[AoAngularKind]>,
    coefficients: &Array2<f64>,
    occupations: &[f64],
    mo_energies: &[f64],
) -> Result<()> {
    let (c_occ, occ_occ, eps_occ) = select_occupied(coefficients, occupations, mo_energies)?;
    let localized = pipek_mezey_localize(
        overlap,
        &c_occ,
        ao_to_atom,
        atom_labels.len(),
        PipekMezeyOptions {
            threshold: 1.0e-10,
            ..PipekMezeyOptions::default()
        },
    )?;
    let analysis = analyze_localized_orbitals(
        LocalizedOrbitalAnalysisInput {
            coefficients: &localized.coefficients,
            orbital_populations: &localized.orbital_populations,
            occupations: &occ_occ,
            atom_labels,
            atom_coords_bohr: Some(atom_coords_bohr),
            ao_to_atom,
            ao_kinds,
            localization_rotation: Some(&localized.rotation),
            canonical_energies: Some(&eps_occ),
        },
        LocalizedOrbitalAnalysisOptions::default(),
    )?;
    println!(
        "{}",
        analysis.format_table(&format!(
            "Pipek-Mezey localized occupied orbitals ({spin_label}):"
        ))
    );
    println!(
        "Pipek-Mezey objective ({spin_label}): {:.8} -> {:.8} ({} sweep(s), converged={})",
        localized.objective_initial,
        localized.objective_final,
        localized.sweeps,
        localized.converged
    );
    Ok(())
}

/// Runs population analysis and/or Boys/Pipek-Mezey localization
/// (whichever of `cli.population`/`cli.localize` is requested), shared by
/// every ab-initio SCF method (HF/UHF/ROHF/UMP2's UHF reference/RKS/UKS).
/// No-op when neither flag is set.
///
/// `alpha_energies`/`beta_energies` are `None` for methods that do not carry
/// canonical orbital energies in their result type (currently ROHF); the
/// localized-orbital table then reports zero for "canonical energy" rather
/// than a real value, which only affects that one cosmetic column.
#[allow(clippy::too_many_arguments)]
fn run_population_and_localization(
    mol: &mut Molecule,
    cli: &Cli,
    basis: RhfBasisRepresentation,
    overlap: &Array2<f64>,
    alpha_density: &Array2<f64>,
    beta_density: &Array2<f64>,
    alpha_orbitals: &Array2<f64>,
    beta_orbitals: &Array2<f64>,
    alpha_occupied: usize,
    beta_occupied: usize,
    alpha_energies: Option<&[f64]>,
    beta_energies: Option<&[f64]>,
) -> Result<()> {
    if !cli.population && cli.localize.is_none() && !cli.natural_orbitals {
        return Ok(());
    }
    mol.flatten_atom_orbital_info_for_hamiltonian();
    let ao_to_atom = ao_to_atom_mapping(mol, basis);
    let atom_labels: Vec<String> = mol.atom.iter().map(|atom| atom.element.clone()).collect();
    let atom_z: Vec<f64> = mol.atom.iter().map(|atom| atom.nproton as f64).collect();
    let atom_coords_bohr: Vec<[f64; 3]> = mol.atom.iter().map(|atom| atom.coord).collect();
    let restricted = alpha_occupied == beta_occupied && alpha_orbitals == beta_orbitals;

    if cli.population {
        let [dipole_x, dipole_y, dipole_z] = ao_dipole_matrices(mol, basis)?;
        let input = PopulationAnalysisInput {
            overlap: overlap.clone(),
            p_alpha: alpha_density.clone(),
            p_beta: beta_density.clone(),
            ao_to_atom: ao_to_atom.clone(),
            atom_labels: atom_labels.clone(),
            atom_z: atom_z.clone(),
            atom_core_z: mol.has_ecp().then(|| mol.atom.iter()
                .map(|a| a.effective_nuclear_charge() as f64).collect()),
            mo_energies: alpha_energies.map(|energies| energies.to_vec()),
            atom_coords_bohr: atom_coords_bohr.clone(),
            dipole_x: Some(dipole_x),
            dipole_y: Some(dipole_y),
            dipole_z: Some(dipole_z),
        };
        let result = population_analysis(&input)?;
        result.print(&atom_labels, &atom_z);
    }
    if let Some(choice) = cli.localize {
        let alpha_occ = occupation_vector(alpha_orbitals.ncols(), alpha_occupied);
        let alpha_eps = alpha_energies
            .map(|energies| energies.to_vec())
            .unwrap_or_else(|| vec![0.0; alpha_orbitals.ncols()]);
        match choice {
            LocalizationChoice::Boys => {
                localize_boys_spin_block_generic(
                    "alpha",
                    overlap,
                    &ao_to_atom,
                    &atom_coords_bohr,
                    &atom_labels,
                    None,
                    alpha_orbitals,
                    &alpha_occ,
                    &alpha_eps,
                )?;
                if !restricted {
                    let beta_occ = occupation_vector(beta_orbitals.ncols(), beta_occupied);
                    let beta_eps = beta_energies
                        .map(|energies| energies.to_vec())
                        .unwrap_or_else(|| vec![0.0; beta_orbitals.ncols()]);
                    localize_boys_spin_block_generic(
                        "beta",
                        overlap,
                        &ao_to_atom,
                        &atom_coords_bohr,
                        &atom_labels,
                        None,
                        beta_orbitals,
                        &beta_occ,
                        &beta_eps,
                    )?;
                }
            }
            LocalizationChoice::PipekMezey => {
                localize_pipek_mezey_spin_block_generic(
                    "alpha",
                    overlap,
                    &ao_to_atom,
                    &atom_coords_bohr,
                    &atom_labels,
                    None,
                    alpha_orbitals,
                    &alpha_occ,
                    &alpha_eps,
                )?;
                if !restricted {
                    let beta_occ = occupation_vector(beta_orbitals.ncols(), beta_occupied);
                    let beta_eps = beta_energies
                        .map(|energies| energies.to_vec())
                        .unwrap_or_else(|| vec![0.0; beta_orbitals.ncols()]);
                    localize_pipek_mezey_spin_block_generic(
                        "beta",
                        overlap,
                        &ao_to_atom,
                        &atom_coords_bohr,
                        &atom_labels,
                        None,
                        beta_orbitals,
                        &beta_occ,
                        &beta_eps,
                    )?;
                }
            }
        }
    }

    if cli.natural_orbitals {
        let result =
            natural_orbitals_from_density(alpha_density, beta_density, overlap, Backend::Auto)?;
        print_and_write_natural_orbitals("SCF", &result, "natural_orbitals.dat")?;
    }
    Ok(())
}

/// Normalized-reference entry point for generic properties.
///
/// Localization and natural-orbital output still delegate to the established
/// implementation while population analysis consumes the normalized reference
/// directly. More property consumers can migrate without adding solver-specific
/// argument lists.
fn run_reference_population_and_localization(
    mol: &mut Molecule,
    cli: &Cli,
    reference: &OrbitalReference<'_>,
) -> Result<()> {
    // Every SCF reaches this hook once with its converged reference.
    let scf_label = match reference.method {
        ReferenceMethod::Xtb => "xTB",
        ReferenceMethod::Rhf => "RHF",
        ReferenceMethod::Rohf => "ROHF",
        ReferenceMethod::Uhf => "UHF",
        ReferenceMethod::Rks => "RKS",
        ReferenceMethod::Uks => "UKS",
        ReferenceMethod::Mp2Density => "MP2 density fit",
        ReferenceMethod::Casscf => "CASSCF",
    };
    cli::energy_ledger::record(scf_label, reference.total_energy);
    cli::negf_runner::run(mol,cli,reference)?;
    if !cli.population && cli.localize.is_none() && !cli.natural_orbitals && !cli.wf2molden {
        return Ok(());
    }
    let basis = reference.basis_representation.ok_or_else(|| {
        anyhow::anyhow!("AO property analysis requires an explicit AO basis representation")
    })?;
    if cli.population {
        let dipole_matrices = ao_dipole_matrices(mol, basis)?;
        let input = PopulationAnalysisInput::from_orbital_reference(reference)?
            .with_dipole_matrices(dipole_matrices);
        let result = population_analysis(&input)?;
        result.print(&reference.metadata.atom_labels, &reference.metadata.atom_z);
    }
    if cli.wf2molden {
        let written = write_molden_files(mol, reference)?;
        println!(
            "wrote canonical orbitals: {}",
            written.canonical_path.display()
        );
        println!("wrote natural orbitals: {}", written.natural_path.display());
    }
    if cli.localize.is_some() || cli.natural_orbitals {
        let mut remaining = cli.clone();
        remaining.population = false;
        run_population_and_localization(
            mol,
            &remaining,
            basis,
            reference.overlap,
            reference.alpha.density.as_ref(),
            reference.beta.density.as_ref(),
            reference.alpha.coefficients,
            reference.beta.coefficients,
            reference.alpha.occupied_orbitals(1.0e-8),
            reference.beta.occupied_orbitals(1.0e-8),
            reference.alpha.orbital_energies,
            reference.beta.orbital_energies,
        )?;
    }
    Ok(())
}

/// Prints natural-orbital occupation numbers (descending, as
/// [`NaturalOrbitalResult`] already orders them) and writes the full AO
/// coefficient matrix to `file_path` so the orbitals themselves -- not just
/// their occupations -- are retrievable, e.g. for use as an initial guess
/// elsewhere or for visualization. `label` names the density this diagonalized
/// (e.g. "SCF" or "MP2") in both the printed header and the file's own header
/// comment.
fn print_and_write_natural_orbitals(
    label: &str,
    result: &NaturalOrbitalResult,
    file_path: &str,
) -> Result<()> {
    println!();
    println!("--- {label} natural orbitals ---");
    println!("Occupation numbers (descending; ~2 core/bonding, ~0 virtual, fractional values");
    println!("between indicate static correlation / near-degeneracy / spin contamination):");
    for (index, occupation) in result.occupations.iter().enumerate() {
        let fractional = *occupation > 0.02 && *occupation < 1.98;
        println!(
            "  NO {:>4}   occ = {:>10.6}{}",
            index + 1,
            occupation,
            if fractional { "   <- fractional" } else { "" }
        );
    }
    write_natural_orbitals_file(file_path, label, result)?;
    println!("wrote {label} natural orbitals: {file_path}");
    Ok(())
}

/// Writes occupation numbers and the AO natural-orbital coefficient matrix to
/// a plain-text file: one header line naming the source density, one line of
/// occupation numbers (descending), then one line per AO function giving that
/// AO's coefficient in every natural orbital (columns in the same descending
/// occupation order).
fn write_natural_orbitals_file(
    path: &str,
    label: &str,
    result: &NaturalOrbitalResult,
) -> Result<()> {
    use std::io::Write;
    let (number_of_aos, number_of_orbitals) = result.coefficients.dim();
    let mut file = std::fs::File::create(path)
        .with_context(|| format!("failed to create natural-orbital file {path}"))?;
    writeln!(
        file,
        "# {label} natural orbitals: {number_of_aos} AO functions x {number_of_orbitals} orbitals, \
         descending occupation order"
    )?;
    writeln!(file, "# occupations")?;
    for occupation in result.occupations.iter() {
        write!(file, "{occupation:.12} ")?;
    }
    writeln!(file)?;
    writeln!(
        file,
        "# AO coefficients (one row per AO function, one column per natural orbital)"
    )?;
    for ao in 0..number_of_aos {
        for orbital in 0..number_of_orbitals {
            write!(file, "{:.12} ", result.coefficients[(ao, orbital)])?;
        }
        writeln!(file)?;
    }
    Ok(())
}

/// Diagonalizes an MP2 (or RI-MP2) relaxed AO density -- `P_ref +
/// P_unrelaxed_MP2 + P_Z-vector`, spin-summed -- to obtain MP2 natural
/// orbitals and their occupation numbers, then prints and writes them
/// exactly like the SCF-level natural orbitals, under the "MP2" label and a
/// distinct file name so the two don't collide when `--natorb` is
/// combined with a plain MP2/RI-MP2 run (which always also prints the RHF
/// reference's own, trivially-idempotent natural orbitals).
fn print_mp2_natural_orbitals(relaxed_density: &Array2<f64>, overlap: &Array2<f64>) -> Result<()> {
    let result =
        natural_orbitals_from_spin_summed_density(relaxed_density, overlap, Backend::Auto)?;
    print_and_write_natural_orbitals("MP2", &result, "mp2_natural_orbitals.dat")
}

/// Builds a synthetic 1.0/0.0 occupation vector for the first `occupied`
/// columns, matching the convention [`select_occupied`] already filters on.
fn occupation_vector(norb: usize, occupied: usize) -> Vec<f64> {
    (0..norb)
        .map(|i| if i < occupied { 1.0 } else { 0.0 })
        .collect()
}

fn select_occupied(
    coefficients: &Array2<f64>,
    occupations: &[f64],
    mo_energies: &[f64],
) -> Result<(Array2<f64>, Vec<f64>, Vec<f64>)> {
    let (nbf, norb) = coefficients.dim();
    if occupations.len() != norb || mo_energies.len() != norb {
        bail!("MO coefficient, occupation, and energy dimensions are inconsistent");
    }
    let cols = occupations
        .iter()
        .enumerate()
        .filter_map(|(i, &occ)| if occ > OCC_THRESHOLD { Some(i) } else { None })
        .collect::<Vec<_>>();
    if cols.is_empty() {
        bail!("no occupied orbitals selected for BoysApprox localization");
    }

    let mut c_occ = Array2::<f64>::zeros((nbf, cols.len()));
    let mut occ_occ = Vec::with_capacity(cols.len());
    let mut eps_occ = Vec::with_capacity(cols.len());
    for (new_col, &old_col) in cols.iter().enumerate() {
        occ_occ.push(occupations[old_col]);
        eps_occ.push(mo_energies[old_col]);
        for mu in 0..nbf {
            c_occ[(mu, new_col)] = coefficients[(mu, old_col)];
        }
    }
    Ok((c_occ, occ_occ, eps_occ))
}

fn mulliken_orbital_populations(
    overlap: &Array2<f64>,
    coefficients: &Array2<f64>,
    ao_to_atom: &[usize],
    natoms: usize,
) -> Result<Vec<Vec<f64>>> {
    let (nbf, norb) = coefficients.dim();
    if overlap.dim() != (nbf, nbf) || ao_to_atom.len() < nbf {
        bail!("invalid overlap or AO-to-atom dimensions for orbital populations");
    }
    let sc = overlap.dot(coefficients);
    let mut populations = vec![vec![0.0; natoms]; norb];
    for mu in 0..nbf {
        let at = ao_to_atom[mu];
        if at >= natoms {
            bail!("AO-to-atom index exceeds atom count");
        }
        for i in 0..norb {
            populations[i][at] += coefficients[(mu, i)] * sc[(mu, i)];
        }
    }
    Ok(populations)
}

fn same_spin_block(occ_a: &[f64], occ_b: &[f64], c_a: &Array2<f64>, c_b: &Array2<f64>) -> bool {
    if occ_a.len() != occ_b.len() || c_a.dim() != c_b.dim() {
        return false;
    }
    if !occ_a
        .iter()
        .zip(occ_b.iter())
        .all(|(a, b)| (a - b).abs() < 1.0e-12)
    {
        return false;
    }
    for i in 0..c_a.nrows() {
        for j in 0..c_a.ncols() {
            if (c_a[(i, j)] - c_b[(i, j)]).abs() > 1.0e-12 {
                return false;
            }
        }
    }
    true
}

fn frozen_apsg_localization(choice: LocalizationChoice) -> FrozenApsgLocalization {
    match choice {
        LocalizationChoice::Boys => FrozenApsgLocalization::BoysApprox(BoysApproxOptions {
            threshold: 1.0e-10,
            ..BoysApproxOptions::default()
        }),
        LocalizationChoice::PipekMezey => FrozenApsgLocalization::PipekMezey(PipekMezeyOptions {
            threshold: 1.0e-10,
            ..PipekMezeyOptions::default()
        }),
    }
}

fn rassolov_apsg_localization(choice: LocalizationChoice) -> RassolovSsgLocalization {
    match choice {
        LocalizationChoice::Boys => RassolovSsgLocalization::BoysApprox(BoysApproxOptions {
            threshold: 1.0e-10,
            ..BoysApproxOptions::default()
        }),
        LocalizationChoice::PipekMezey => RassolovSsgLocalization::PipekMezey(PipekMezeyOptions {
            threshold: 1.0e-10,
            ..PipekMezeyOptions::default()
        }),
    }
}

fn print_apsg_summary(
    xtb_total: f64,
    frozen_corr: f64,
    frozen_total: f64,
    full_corr: f64,
    full_total: f64,
) {
    println!();
    println!("APSG correlation summary");
    println!(
        "{:<16} {:>20} {:>20} {:>20}",
        "Method", "E_total [Eh]", "E_corr [Eh]", "Delta vs xTB [Eh]"
    );
    println!(
        "{:<16} {:>20.10} {:>20} {:>20.10}",
        "xTB", xtb_total, "-", 0.0
    );
    println!(
        "{:<16} {:>20.10} {:>20.10} {:>20.10}",
        "Frozen APSG",
        frozen_total,
        frozen_corr,
        frozen_total - xtb_total
    );
    println!(
        "{:<16} {:>20.10} {:>20.10} {:>20.10}",
        "Full APSG",
        full_total,
        full_corr,
        full_total - xtb_total
    );
}

fn supports_tda_fallback(err: &anyhow::Error) -> bool {
    let msg = err.to_string();
    msg.contains("A-B eigenvalue") || msg.contains("Casida matrix")
}

fn print_rpa_assignments(rpa: &RpaXtbResult) {
    if rpa.rpa_energies.is_empty() {
        return;
    }
    println!();
    println!("Dominant RPA root decompositions");
    println!(
        "  reporting roots up to {:.3} eV",
        rpa.active_energy_window_ev
    );

    println!("RPA transitions");
    println!(
        "{:<6} {:>14} {:>14} {:>12}",
        "root", "RPA(eV)", "lambda(nm)", "f_RPA"
    );
    for root in 0..rpa.rpa_energies.len() {
        let energy_ev = rpa.rpa_energies[root] * HARTREE_TO_EV;
        if energy_ev > rpa.active_energy_window_ev {
            break;
        }
        let wavelength_nm = if energy_ev > 0.0 {
            EV_NM_PRODUCT / energy_ev
        } else {
            f64::INFINITY
        };
        let osc = rpa
            .rpa_oscillator_strengths
            .as_ref()
            .and_then(|f| f.get(root))
            .copied()
            .unwrap_or(0.0);
        println!(
            "{:<6} {:>14.4} {:>14.2} {:>12.5}",
            root + 1,
            energy_ev,
            wavelength_nm,
            osc
        );
    }
    println!();
    for root in 0..rpa.rpa_energies.len() {
        let energy_ev = rpa.rpa_energies[root] * HARTREE_TO_EV;
        if energy_ev > rpa.active_energy_window_ev {
            break;
        }
        let wavelength_nm = if energy_ev > 0.0 {
            EV_NM_PRODUCT / energy_ev
        } else {
            f64::INFINITY
        };
        let osc = rpa
            .rpa_oscillator_strengths
            .as_ref()
            .and_then(|f| f.get(root))
            .copied()
            .unwrap_or(0.0);
        println!(
            "Root {:<3} RPA = {:>10.4} eV  {:>10.2} nm  f = {:.5}",
            root + 1,
            energy_ev,
            wavelength_nm,
            osc
        );
        let contributions = rpa.dominant_rpa_contributions(root, 3, 0.01);
        if contributions.is_empty() {
            println!("           no assignment above threshold");
        } else {
            for c in contributions {
                println!(
                    "    occ{:<4} {:<18} -> virt{:<4} {:<18} weight {:.4}",
                    c.occupied + 1,
                    rpa.orbital_label(c.occupied),
                    c.virtual_orbital + 1,
                    rpa.orbital_label(c.virtual_orbital),
                    c.normalized_weight
                );
            }
        }
    }
}

fn print_tda_assignments(tda: &TdaXtbResult) {
    if tda.tda_energies.is_empty() {
        return;
    }
    println!();
    println!("Dominant TDA root decompositions");
    println!(
        "  reporting roots up to {:.3} eV",
        tda.active_energy_window_ev
    );

    println!("TDA transitions");
    println!(
        "{:<6} {:>14} {:>14} {:>12}",
        "root", "TDA(eV)", "lambda(nm)", "f_TDA"
    );
    for root in 0..tda.tda_energies.len() {
        let energy_ev = tda.tda_energies[root] * HARTREE_TO_EV;
        if energy_ev > tda.active_energy_window_ev {
            break;
        }
        let wavelength_nm = if energy_ev > 0.0 {
            EV_NM_PRODUCT / energy_ev
        } else {
            f64::INFINITY
        };
        let osc = tda
            .tda_oscillator_strengths
            .as_ref()
            .and_then(|f| f.get(root))
            .copied()
            .unwrap_or(0.0);
        println!(
            "{:<6} {:>14.4} {:>14.2} {:>12.5}",
            root + 1,
            energy_ev,
            wavelength_nm,
            osc
        );
    }
    println!();
    for root in 0..tda.tda_energies.len() {
        let energy_ev = tda.tda_energies[root] * HARTREE_TO_EV;
        if energy_ev > tda.active_energy_window_ev {
            break;
        }
        let wavelength_nm = if energy_ev > 0.0 {
            EV_NM_PRODUCT / energy_ev
        } else {
            f64::INFINITY
        };
        let osc = tda
            .tda_oscillator_strengths
            .as_ref()
            .and_then(|f| f.get(root))
            .copied()
            .unwrap_or(0.0);
        println!(
            "Root {:<3} TDA = {:>10.4} eV  {:>10.2} nm  f = {:.5}",
            root + 1,
            energy_ev,
            wavelength_nm,
            osc
        );
        let contributions = tda.dominant_tda_contributions(root, 3, 0.01);
        for contribution in contributions {
            println!(
                "    occ{:<4} {:<18} -> virt{:<4} {:<18} weight {:.4}",
                contribution.occupied + 1,
                tda.orbital_label(contribution.occupied),
                contribution.virtual_orbital + 1,
                tda.orbital_label(contribution.virtual_orbital),
                contribution.normalized_weight
            );
        }
    }
}
