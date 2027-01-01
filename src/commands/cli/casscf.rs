//! Input-file and command-line settings for CASSCF.
//!
//! The input file is the interface: `method = HF CASSCF[6e,6o]` (or `method = HF CASSCF`
//! with `casscf_electrons` / `casscf_orbitals`) plus optional `casscf_*`
//! keywords. Each keyword is translated into the `--casscf-*` flag of the
//! same name, which is all the flags exist for.
//!
//! ```text
//! method = HF
//! basis = cc-pVDZ
//! method = HF CASSCF[6e,6o]                 # or CASSCF[6el,6orb]
//! nproc = 8
//! memory = 4000                          # MB, also the CASSCF memory limit
//! casscf_orbital_solver = super_ci_qn    # default; see below
//! casscf_stability = restart             # default: leave saddle points (off is 2-3x faster)
//! casscf_frozen_core = none              # default, as PySCF and OpenMolcas
//! casscf_weights = 0.5,0.5               # state averaging
//! casscf_spin_shift = 0.2                # S^2 level shift (PySCF fix_spin_), ON by default (0.2); off disables
//! casscf_ci_basis = csf                  # default: spin-adapted CI (exact spin); determinants = the earlier CI
//! casscf_ci_pspace = 400                 # explicit-Hamiltonian start space for cold CI solves; 0 = unit vectors
//! casscf_root_check = on                 # probe for CI roots the start missed; re-check at the final orbitals
//! casscf_ci_preconditioner = pspace      # CSF Davidson preconditioned with the P-space block (default); diagonal
//! initguess = MP2-natorb                 # start orbitals: rhf (default), MP2-natorb, read_from_file
//! initguess_file = water.mp2nat.orbitals # the file read_from_file reads
//! ```
//!
//! `initguess = MP2-natorb` runs MP2 on the RHF reference, starts CASSCF from
//! the natural orbitals of the unrelaxed MP2 density, and saves them to
//! `<input>.mp2nat.orbitals`; `initguess = read_from_file` reads such a file
//! (by default the one written under the same input name) or the
//! `<input>.casscf.orbitals` every CASSCF run writes, instead of recomputing.
//! Files carry the input's name so runs sharing a directory do not overwrite
//! each other's orbitals.
//!
//! Several multiplicities in one state average, ORCA style (`mult`,
//! `nroots`, `bweight`); roots within a block share its weight equally:
//!
//! ```text
//! casscf_multiplicities = 1,3
//! casscf_roots = 2,1
//! casscf_block_weights = 2,1      # optional, default equal
//! ```
//!
//! Orbital solvers: `super_ci_qn` (default) and `super_ci` (OpenMolcas),
//! `trust_newton` (MRCC AugHessG), `augmented_hessian` (PySCF CIAH),
//! `steihaug_cg`, and the line-search `lbfgs` / `bfgs`. `behemoth --help
//! casscf` and `--help nevpt2` print the user manual for all of this.

use anyhow::{bail, ensure, Context, Result};

use behemoth::correlation::casscf::{CiBasis, HessianProductScheme, OrbitalSolver};
use behemoth::correlation::frozen_core::FrozenCorePolicy;

/// `(input keyword, flag)` pairs; each keyword takes one value.
pub(crate) const INPUT_KEYWORDS: [(&str, &str); 42] = [
    ("active_space", "--casscf-active-orbitals"),
    ("casscf_auto_threshold", "--casscf-auto-threshold"),
    ("casscf_auto_partners", "--casscf-auto-partners"),
    ("casscf_auto_partner_weight", "--casscf-auto-partner-weight"),
    ("casscf_auto_include", "--casscf-auto-include"),
    ("nevpt2_variant", "--nevpt2-variant"),
    ("nevpt2_qd", "--nevpt2-qd"),
    ("casscf_stability_algorithm", "--casscf-stability-algorithm"),
    ("nevpt2_orbital_energies", "--nevpt2-orbital-energies"),
    ("nevpt2_roots", "--nevpt2-roots"),
    ("casscf_stability_products", "--casscf-stability-products"),
    ("nevpt2_auxiliary_basis", "--nevpt2-auxiliary-basis"),
    ("casscf_auxiliary_basis", "--casscf-auxiliary-basis"),
    ("casscf_integrals", "--casscf-integrals"),
    ("casscf_cholesky_threshold", "--casscf-cholesky-threshold"),
    ("nevpt2_densities", "--nevpt2-densities"),
    ("initguess", "--casscf-initguess"),
    ("initguess_file", "--casscf-initguess-file"),
    ("nevpt2_cholesky_threshold", "--nevpt2-cholesky-threshold"),
    ("nevpt2_frozen_core", "--nevpt2-frozen-core"),
    ("casscf_root_tracking", "--casscf-root-tracking"),
    ("casscf_stability", "--casscf-stability"),
    ("casscf_multiplicities", "--casscf-multiplicities"),
    ("casscf_roots", "--casscf-roots"),
    ("casscf_block_weights", "--casscf-block-weights"),
    ("casscf_electrons", "--casscf-electrons"),
    ("casscf_orbitals", "--casscf-orbitals"),
    ("casscf_active_orbitals", "--casscf-active-orbitals"),
    ("casscf_orbital_solver", "--casscf-orbital-solver"),
    ("casscf_frozen_core", "--casscf-frozen-core"),
    ("casscf_spin_shift", "--casscf-spin-shift"),
    ("casscf_ci_basis", "--casscf-ci-basis"),
    ("casscf_ci_pspace", "--casscf-ci-pspace"),
    ("casscf_root_check", "--casscf-root-check"),
    ("casscf_ci_preconditioner", "--casscf-ci-preconditioner"),
    ("casscf_weights", "--casscf-weights"),
    ("casscf_max_iterations", "--casscf-max-iterations"),
    ("casscf_gradient_threshold", "--casscf-gradient-threshold"),
    ("casscf_energy_threshold", "--casscf-energy-threshold"),
    ("casscf_hessian_product", "--casscf-hessian-product"),
    ("casscf_trust_radius", "--casscf-trust-radius"),
    ("casscf_verbosity", "--casscf-verbosity"),
];

/// Geometry tasks requested together with CASSCF.
///
/// CASSCF has no nuclear gradient. Each of these tasks runs on the reference
/// method and returns before CASSCF is ever reached, so `method = HF CASSCF[..]
/// opt` used to optimise the HF geometry and print no CASSCF at all. The run
/// is refused instead (`main.rs`).
pub(crate) fn geometry_tasks_with_casscf(cli: &super::Cli) -> Vec<&'static str> {
    if !cli.casscf.enabled {
        return Vec::new();
    }
    [
        (cli.opt, "opt"),
        (cli.gradient, "gradient"),
        (cli.hessian, "hessian"),
        (cli.freq, "freq"),
        (cli.scan, "scan"),
        (cli.moldyn.is_some(), "mdrun"),
        (cli.opt_ts, "ts"),
        (cli.opt_irc, "irc"),
        (cli.opt_poormans_neb || cli.rda, "neb/rda"),
        (cli.emission, "emission"),
        (cli.opt_meci, "meci"),
        (cli.conformer_search, "conformer_search"),
    ]
    .into_iter()
    .filter(|(requested, _)| *requested)
    .map(|(_, name)| name)
    .collect()
}

pub(crate) fn is_input_keyword(key: &str) -> bool {
    INPUT_KEYWORDS.iter().any(|(keyword, _)| *keyword == key) || super::ac::is_input_keyword(key)
}

/// The two-electron integrals CASSCF (and NEVPT2 after it) runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CasscfIntegralChoice {
    /// The packed four-index AO integrals.
    Exact,
    /// Their pivoted Cholesky vectors, to `casscf_cholesky_threshold`.
    Cholesky,
    /// RI factors in `casscf_auxiliary_basis`; no four-index array at all.
    Ri,
}

/// Where the CASSCF starting orbitals come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CasscfInitialGuess {
    /// The RHF canonical orbitals.
    Rhf,
    /// Natural orbitals of the unrelaxed MP2 density, saved to a file.
    Mp2NaturalOrbitals,
    /// Natural orbitals of the UHF spin-summed density (open shells).
    UhfNaturalOrbitals,
    /// Natural orbitals of the unrelaxed UMP2 spin-summed density (open shells).
    Ump2NaturalOrbitals,
    /// An orbital file written by an earlier run.
    ReadFromFile,
}

/// Suffix of the file `initguess = MP2-natorb` writes (`<input>.mp2nat.orbitals`),
/// which `read_from_file` reads by default.
pub(crate) const MP2_NATURAL_ORBITAL_SUFFIX: &str = "mp2nat.orbitals";
/// Suffixes of the files `UHF-natorb` and `UMP2-natorb` write.
pub(crate) const UHF_NATURAL_ORBITAL_SUFFIX: &str = "uhfnat.orbitals";
pub(crate) const UMP2_NATURAL_ORBITAL_SUFFIX: &str = "ump2nat.orbitals";
/// Suffix of the file `CASSCF[auto]` writes its OO-pCCD start orbitals to,
/// ordered (inactive, active, external).
pub(crate) const PCCD_ORBITAL_SUFFIX: &str = "pccd.orbitals";
/// Suffix of the file every CASSCF run writes its final orbitals to.
pub(crate) const CASSCF_ORBITAL_SUFFIX: &str = "casscf.orbitals";

fn parse_initial_guess(value: &str) -> Result<CasscfInitialGuess> {
    let normalized = value.trim().to_ascii_lowercase().replace(['-', ' '], "_");
    Ok(match normalized.as_str() {
        "rhf" | "hf" | "canonical" | "default" => CasscfInitialGuess::Rhf,
        "mp2_natorb" | "mp2_natorbs" | "mp2natorb" | "mp2_no" | "mp2nat" | "mp2_natural_orbitals" => {
            CasscfInitialGuess::Mp2NaturalOrbitals
        }
        "uhf_natorb" | "uhf_natorbs" | "uhfnatorb" | "uno" | "uhf_natural_orbitals" => CasscfInitialGuess::UhfNaturalOrbitals,
        "ump2_natorb" | "ump2_natorbs" | "ump2natorb" | "ump2_no" | "ump2_natural_orbitals" => CasscfInitialGuess::Ump2NaturalOrbitals,
        "read_from_file" | "read" | "file" | "moread" => CasscfInitialGuess::ReadFromFile,
        _ => bail!("unknown `initguess` `{value}`; use rhf, MP2-natorb, UHF-natorb, UMP2-natorb or read_from_file"),
    })
}

#[derive(Clone, Debug)]
pub(crate) struct CasscfCli {
    pub(crate) enabled: bool,
    pub(crate) electrons: Option<usize>,
    pub(crate) orbitals: Option<usize>,
    /// Zero-based MO indices, parsed from a one-based list.
    pub(crate) active_orbitals: Vec<usize>,
    /// `method = HF CASSCF[auto]`: the active space and start orbitals come from
    /// OO-pCCD (`casscf_auto_*` set the selection).
    pub(crate) auto_active_space: bool,
    pub(crate) auto_selection: behemoth::correlation::pccd::ActiveSpaceSelectionOptions,
    pub(crate) orbital_solver: OrbitalSolver,
    pub(crate) frozen_core: FrozenCorePolicy,
    pub(crate) spin_shift: Option<f64>,
    /// `casscf_spin_shift` given in the input (otherwise the default shift is
    /// on and announced).
    pub(crate) spin_shift_explicit: bool,
    pub(crate) weights: Vec<f64>,
    pub(crate) multiplicities: Vec<usize>,
    pub(crate) roots: Vec<usize>,
    pub(crate) block_weights: Vec<f64>,
    pub(crate) stability: behemoth::correlation::casscf::StabilityAction,
    /// `casscf_stability_products`: analytic CI response or CI re-solves.
    pub(crate) analytic_stability_products: bool,
    /// `casscf_ci_basis`: spin-adapted CSFs (default) or determinants.
    pub(crate) ci_basis: CiBasis,
    /// `casscf_ci_pspace`: P-space size of cold CI starts (0 = unit vectors).
    pub(crate) ci_pspace: usize,
    /// `casscf_root_check`: missed-root probe and final cold check.
    pub(crate) root_check: bool,
    /// `casscf_ci_preconditioner`: P-space block (default) or diagonal.
    pub(crate) pspace_preconditioner: bool,
    /// `casscf_stability_algorithm`: fixed-CI screen + relative confirmation, or the plain Davidson.
    pub(crate) stability_algorithm: behemoth::correlation::casscf::stability::StabilityAlgorithm,
    pub(crate) root_tracking: bool,
    pub(crate) initial_guess: CasscfInitialGuess,
    /// `initguess_file`; `None` means `<input>.`[`MP2_NATURAL_ORBITAL_SUFFIX`].
    pub(crate) initial_guess_file: Option<String>,
    /// SC-NEVPT2 on the converged CASSCF state (`method = HF CASSCF[..] NEVPT2`).
    pub(crate) nevpt2: bool,
    /// `None`: reuse the CASSCF Cholesky vectors if CASSCF ran on them,
    /// otherwise decompose to 1e-6.
    pub(crate) nevpt2_cholesky_threshold: Option<f64>,
    /// `casscf_integrals`: the four-index array, its Cholesky vectors, or RI
    /// factors; NEVPT2 reuses the CASSCF factors.
    pub(crate) integrals: CasscfIntegralChoice,
    pub(crate) cholesky_threshold: f64,
    /// JKFIT basis for `casscf_integrals = ri`.
    pub(crate) auxiliary_basis: String,
    /// RI-C basis for NEVPT2's factors (`cc-pvdz-rifit`, ...).
    pub(crate) nevpt2_auxiliary_basis: Option<String>,
    pub(crate) nevpt2_frozen_core: FrozenCorePolicy,
    pub(crate) nevpt2_densities: behemoth::correlation::nevpt2::DensityAlgorithm,
    /// `nevpt2_roots`: how many of the lowest roots of the state average get
    /// SC-NEVPT2 (default 1; more roots than this may be averaged for stability).
    pub(crate) nevpt2_roots: usize,
    pub(crate) nevpt2_orbital_energies: behemoth::correlation::nevpt2::OrbitalEnergyReference,
    /// `nevpt2_qd`: quasi-degenerate SC-NEVPT2 (Van Vleck) over the `nevpt2_roots` lowest roots.
    pub(crate) nevpt2_qd: bool,
    /// `nevpt2_variant`: strongly (`sc`, default) or partially (`pc`) contracted.
    pub(crate) nevpt2_variant: behemoth::correlation::nevpt2::NevptVariant,
    pub(crate) max_iterations: usize,
    pub(crate) gradient_threshold: f64,
    pub(crate) energy_threshold: f64,
    pub(crate) hessian_product: HessianProductScheme,
    pub(crate) trust_radius: Option<f64>,
    pub(crate) verbosity: u8,
    /// Multireference adiabatic connection after the CASSCF (`method = HF CASSCF[..] AC0 / ACn`).
    pub(crate) ac: super::ac::AcCli,
}

impl Default for CasscfCli {
    fn default() -> Self {
        let defaults = behemoth::correlation::casscf::CasscfOptions::default();
        Self {
            enabled: false,
            electrons: None,
            orbitals: None,
            active_orbitals: Vec::new(),
            auto_active_space: false,
            auto_selection: Default::default(),
            orbital_solver: defaults.orbital_solver,
            // All-electron orbital optimisation, as PySCF (`frozen = None`)
            // and OpenMolcas (`FROZen 0`) do by default.
            frozen_core: FrozenCorePolicy::AllElectron,
            spin_shift: Some(behemoth::correlation::casscf::spin_penalty::DEFAULT_SPIN_SHIFT),
            spin_shift_explicit: false,
            weights: vec![1.0],
            multiplicities: Vec::new(),
            roots: Vec::new(),
            block_weights: Vec::new(),
            stability: defaults.stability,
            analytic_stability_products: defaults.analytic_relaxed_hessian,
            ci_basis: defaults.ci_basis,
            ci_pspace: defaults.ci_pspace,
            root_check: defaults.ci_root_check,
            pspace_preconditioner: defaults.ci_pspace_preconditioner,
            stability_algorithm: defaults.stability_algorithm,
            root_tracking: defaults.root_tracking,
            initial_guess: CasscfInitialGuess::Rhf,
            initial_guess_file: None,
            nevpt2: false,
            nevpt2_cholesky_threshold: None,
            integrals: CasscfIntegralChoice::Exact,
            cholesky_threshold: 1.0e-8,
            auxiliary_basis: "def2-universal-jkfit".to_string(),
            nevpt2_auxiliary_basis: None,
            // The chemical core, as OpenMolcas (non-valence orbitals, like its
            // CASPT2) and ORCA; every correlation method freezes it by default.
            // `nevpt2_frozen_core = none` reproduces PySCF (which cannot freeze).
            nevpt2_frozen_core: FrozenCorePolicy::ChemicalCore,
            nevpt2_densities: behemoth::correlation::nevpt2::DensityAlgorithm::Blocked,
            nevpt2_roots: 1,
            nevpt2_orbital_energies: behemoth::correlation::nevpt2::OrbitalEnergyReference::StateSpecific,
            nevpt2_qd: false,
            nevpt2_variant: behemoth::correlation::nevpt2::NevptVariant::StronglyContracted,
            max_iterations: defaults.max_iterations,
            gradient_threshold: defaults.gradient_threshold,
            energy_threshold: defaults.energy_threshold,
            hessian_product: defaults.hessian_product,
            trust_radius: None,
            verbosity: 1,
            ac: super::ac::AcCli::default(),
        }
    }
}

fn parse_solver(value: &str) -> Result<OrbitalSolver> {
    let normalized = value.trim().to_ascii_lowercase().replace(['-', ' '], "_");
    Ok(match normalized.as_str() {
        "trust_newton" | "trust_region_newton" | "newton" | "aughessg" => OrbitalSolver::TrustRegionNewton,
        "augmented_hessian" | "ah" | "ciah" => OrbitalSolver::AugmentedHessian,
        "steihaug_cg" | "steihaug" | "truncated_cg" | "cg" => OrbitalSolver::SteihaugCg,
        "super_ci" | "superci" | "sx" => OrbitalSolver::SuperCi,
        "super_ci_qn" | "superci_qn" | "sx_qn" | "super_ci_quasi_newton" => OrbitalSolver::SuperCiQuasiNewton,
        "lbfgs" | "l_bfgs" => OrbitalSolver::LimitedMemoryBfgs,
        "bfgs" => OrbitalSolver::Bfgs,
        _ => bail!(
            "unknown CASSCF orbital solver `{value}`; use trust_newton, augmented_hessian, \
             steihaug_cg, super_ci, super_ci_qn, lbfgs or bfgs"
        ),
    })
}

fn parse_weights(value: &str) -> Result<Vec<f64>> {
    let weights = value
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|part| !part.is_empty())
        .map(|part| part.parse::<f64>().with_context(|| format!("bad CASSCF weight `{part}`")))
        .collect::<Result<Vec<_>>>()?;
    ensure!(!weights.is_empty(), "`@casscf weights` is empty");
    ensure!(weights.iter().all(|w| *w >= 0.0), "CASSCF weights must be non-negative");
    let total: f64 = weights.iter().sum();
    ensure!(total > 0.0, "CASSCF weights sum to zero");
    // Normalised here, so `1,1` means equal weights.
    Ok(weights.iter().map(|w| w / total).collect())
}

fn parse_list<T: std::str::FromStr>(value: &str, what: &str) -> Result<Vec<T>> {
    value
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|part| !part.is_empty())
        .map(|part| part.parse::<T>().map_err(|_| anyhow::anyhow!("bad {what} `{part}`")))
        .collect()
}

/// One-based orbital list with ranges, `[10-12, 13-15, 17, 19, 21]` (commas
/// or spaces between items, brackets optional), returned zero-based and
/// sorted; a repeated orbital is refused rather than silently merged.
pub(crate) fn parse_one_based_list(value: &str) -> Result<Vec<usize>> {
    // `10 - 12` and `10-12` alike.
    let mut compact = String::new();
    for part in value.trim().trim_start_matches('[').trim_end_matches(']').split('-') {
        if !compact.is_empty() {
            compact.push('-');
        }
        compact.push_str(part.trim());
    }
    let one_based = |text: &str| -> Result<usize> {
        let index: usize = text.parse().with_context(|| format!("bad orbital index `{text}` in `{value}`"))?;
        ensure!(index > 0, "active orbitals are one-based (as printed); got 0 in `{value}`");
        Ok(index - 1)
    };
    let mut orbitals = Vec::new();
    for item in compact.split(|c: char| c == ',' || c.is_whitespace()).filter(|item| !item.is_empty()) {
        match item.split_once('-').or_else(|| item.split_once(':')) {
            Some((first, last)) => {
                let (first, last) = (one_based(first)?, one_based(last)?);
                ensure!(first <= last, "orbital range `{item}` runs backwards in `{value}`");
                orbitals.extend(first..=last);
            }
            None => orbitals.push(one_based(item)?),
        }
    }
    let mut sorted = orbitals.clone();
    sorted.sort_unstable();
    if let Some(pair) = sorted.windows(2).find(|pair| pair[0] == pair[1]) {
        bail!("orbital {} is listed twice in the active space `{value}`", pair[0] + 1);
    }
    Ok(sorted)
}

/// `CASSCF[4e,4o]` in a `todo` line, the same form as CASCI's.
///
/// Electrons carry `e` or `el`, orbitals `o`, `or` or `orb`; a bare number is
/// refused, so `CASSCF[4,6]` cannot be read the wrong way round. Returns
/// `None` if the task is not a bracketed CASSCF at all.
pub(crate) fn parse_bracket(task: &str) -> Result<Option<(usize, usize)>> {
    let trimmed = task.trim();
    let Some(open) = trimmed.find('[') else {
        return Ok(None);
    };
    if !trimmed[..open].trim().eq_ignore_ascii_case("casscf") {
        return Ok(None);
    }
    ensure!(trimmed.ends_with(']'), "invalid bracketed CASSCF task `{task}`; use CASSCF[4e,4o]");
    let fields: Vec<&str> = trimmed[open + 1..trimmed.len() - 1].split(',').map(str::trim).collect();
    ensure!(fields.len() == 2, "invalid bracketed CASSCF task `{task}`; use CASSCF[4e,4o]");
    let labelled = |field: &str, suffixes: &[&str], what: &str| -> Result<usize> {
        let lower = field.to_ascii_lowercase();
        let number = suffixes
            .iter()
            .find_map(|suffix| lower.strip_suffix(suffix))
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "CASSCF {what} field `{field}` needs its unit ({}); use CASSCF[4e,4o] or CASSCF[4el,4orb]",
                    suffixes.join(", ")
                )
            })?;
        let value: usize = number.trim().parse().with_context(|| format!("bad CASSCF {what} count `{field}`"))?;
        ensure!(value > 0, "CASSCF {what} count must be positive");
        Ok(value)
    };
    // Longest suffix first, so `4orb` is not read as `4or` + `b`.
    let electrons = labelled(fields[0], &["el", "e"], "electron")?;
    let orbitals = labelled(fields[1], &["orb", "or", "o"], "orbital")?;
    ensure!(
        electrons <= 2 * orbitals,
        "CAS({electrons}e,{orbitals}o) contains more electrons than spin orbitals"
    );
    Ok(Some((electrons, orbitals)))
}

impl CasscfCli {
    /// Consume one `--casscf*` flag (and its value). Returns `false` if the
    /// flag is not a CASSCF one.
    pub(crate) fn parse_argument(&mut self, args: &[String], index: &mut usize) -> Result<bool> {
        if self.ac.parse_argument(args, index)? {
            return Ok(true);
        }
        let flag = args[*index].as_str();
        if flag == "--casscf" {
            self.enabled = true;
            return Ok(true);
        }
        if flag == "--casscf-auto" {
            self.enabled = true;
            self.auto_active_space = true;
            return Ok(true);
        }
        if flag == "--nevpt2" {
            self.nevpt2 = true;
            return Ok(true);
        }
        if !flag.starts_with("--casscf-") && !flag.starts_with("--nevpt2-") {
            return Ok(false);
        }
        *index += 1;
        let value = args
            .get(*index)
            .with_context(|| format!("`{flag}` needs a value"))?
            .as_str();
        match flag {
            "--casscf-auto-threshold" => {
                self.auto_selection.threshold = value.parse().with_context(|| format!("bad @casscf auto_threshold `{value}`"))?
            }
            "--casscf-auto-partners" => {
                self.auto_selection.partner_fraction =
                    value.parse().with_context(|| format!("bad @casscf auto_partners `{value}`"))?
            }
            "--casscf-auto-partner-weight" => {
                use behemoth::correlation::pccd::PartnerWeight;
                self.auto_selection.partner_weight = match value.trim().to_ascii_lowercase().replace(['-', ' '], "_").as_str() {
                    "flow" | "occupation_flow" | "lambda_t" => PartnerWeight::Flow,
                    "mutual_information" | "mi" | "entanglement" => PartnerWeight::MutualInformation,
                    _ => bail!("@casscf auto_partner_weight must be flow or mutual_information, got `{value}`"),
                }
            }
            "--casscf-auto-include" => self.auto_selection.include = parse_one_based_list(value)?,
            "--casscf-auto-max-electrons" => self.auto_selection.max_electrons = value.parse()?,
            "--casscf-auto-max-orbitals" => self.auto_selection.max_orbitals = value.parse()?,
            "--casscf-electrons" => self.electrons = Some(value.parse()?),
            "--casscf-orbitals" => self.orbitals = Some(value.parse()?),
            "--casscf-active-orbitals" => self.active_orbitals = parse_one_based_list(value)?,
            "--casscf-orbital-solver" => self.orbital_solver = parse_solver(value)?,
            "--casscf-frozen-core" => self.frozen_core = FrozenCorePolicy::parse(value)?,
            "--casscf-spin-shift" => {
                self.spin_shift_explicit = true;
                self.spin_shift = match value.trim().to_ascii_lowercase().as_str() {
                    "off" | "none" | "no" | "false" | "0" => None,
                    "on" | "yes" | "true" | "auto" => Some(behemoth::correlation::casscf::spin_penalty::DEFAULT_SPIN_SHIFT),
                    other => Some(other.parse().with_context(|| format!("bad spin shift `{value}`"))?),
                }
            }
            "--casscf-weights" => self.weights = parse_weights(value)?,
            "--casscf-multiplicities" => self.multiplicities = parse_list(value, "multiplicity")?,
            "--casscf-roots" => self.roots = parse_list(value, "root count")?,
            "--casscf-block-weights" => self.block_weights = parse_list(value, "block weight")?,
            "--casscf-ci-basis" => {
                self.ci_basis = match value.trim().to_ascii_lowercase().as_str() {
                    "csf" | "csfs" | "spin_adapted" | "spin-adapted" => CiBasis::Csf,
                    "determinants" | "determinant" | "det" | "dets" => CiBasis::Determinants,
                    _ => bail!("`@casscf ci_basis` is determinants or csf, not `{value}`"),
                }
            }
            "--casscf-ci-pspace" => {
                self.ci_pspace = match value.trim().to_ascii_lowercase().as_str() {
                    "off" | "none" | "no" | "diagonal" => 0,
                    other => other.parse().with_context(|| format!("`@casscf ci_pspace` is a size or off, not `{value}`"))?,
                }
            }
            "--casscf-ci-preconditioner" => {
                self.pspace_preconditioner = match value.trim().to_ascii_lowercase().as_str() {
                    "pspace" | "p-space" | "on" => true,
                    "diagonal" | "off" => false,
                    _ => bail!("`@casscf ci_preconditioner` is pspace or diagonal, not `{value}`"),
                }
            }
            "--casscf-root-check" => {
                self.root_check = match value.trim().to_ascii_lowercase().as_str() {
                    "on" | "yes" | "true" => true,
                    "off" | "no" | "false" => false,
                    _ => bail!("`@casscf root_check` is on or off, not `{value}`"),
                }
            }
            "--casscf-max-iterations" => self.max_iterations = value.parse()?,
            "--casscf-root-tracking" => {
                self.root_tracking = match value.trim().to_ascii_lowercase().as_str() {
                    "on" | "yes" | "true" | "overlap" => true,
                    "off" | "no" | "false" | "energy" => false,
                    _ => bail!("`@casscf root_tracking` is on or off, not `{value}`"),
                }
            }
            "--casscf-stability-algorithm" => {
                use behemoth::correlation::casscf::stability::StabilityAlgorithm;
                self.stability_algorithm = match value.trim().to_ascii_lowercase().as_str() {
                    "screened" => StabilityAlgorithm::Screened,
                    "plain" => StabilityAlgorithm::Plain,
                    "relative" | "default" => StabilityAlgorithm::Relative,
                    _ => bail!("`@casscf stability_algorithm` is relative (default), screened or plain, not `{value}`"),
                }
            }
            "--casscf-stability-products" => {
                self.analytic_stability_products = match value.trim().to_ascii_lowercase().replace('-', "_").as_str() {
                    "analytic" | "response" | "linear_response" => true,
                    "finite_difference" | "fd" | "resolve" => false,
                    _ => bail!("`@casscf stability_products` is analytic or finite_difference, not `{value}`"),
                }
            }
            "--casscf-stability" => {
                use behemoth::correlation::casscf::StabilityAction;
                self.stability = match value.trim().to_ascii_lowercase().as_str() {
                    "off" | "none" | "no" | "false" => StabilityAction::Off,
                    "report" | "check" | "on" | "yes" | "true" => StabilityAction::Report,
                    "restart" | "follow" => StabilityAction::Restart,
                    _ => bail!("`@casscf stability` is off, report or restart, not `{value}`"),
                }
            }
            "--casscf-gradient-threshold" => self.gradient_threshold = value.parse()?,
            "--casscf-energy-threshold" => self.energy_threshold = value.parse()?,
            "--casscf-hessian-product" => {
                self.hessian_product = match value.trim().to_ascii_lowercase().as_str() {
                    "forward" => HessianProductScheme::Forward,
                    "central" => HessianProductScheme::Central,
                    "relaxed" | "coupled" => HessianProductScheme::Relaxed,
                    _ => bail!("`@casscf hessian_product` is forward, central or relaxed, not `{value}`"),
                }
            }
            "--casscf-trust-radius" => self.trust_radius = Some(value.parse()?),
            "--casscf-verbosity" => self.verbosity = value.parse()?,
            "--casscf-integrals" => {
                self.integrals = match value.trim().to_ascii_lowercase().as_str() {
                    "exact" | "conventional" | "4index" | "four_index" => CasscfIntegralChoice::Exact,
                    "cholesky" | "cd" => CasscfIntegralChoice::Cholesky,
                    "ri" | "df" | "density_fitting" => CasscfIntegralChoice::Ri,
                    _ => bail!("`@casscf integrals` is exact, cholesky or ri, not `{value}`"),
                }
            }
            "--casscf-auxiliary-basis" => self.auxiliary_basis = value.trim().to_string(),
            "--nevpt2-auxiliary-basis" => self.nevpt2_auxiliary_basis = Some(value.trim().to_string()),
            "--casscf-cholesky-threshold" => {
                self.cholesky_threshold = value.parse()?;
                ensure!(self.cholesky_threshold > 0.0, "`@casscf cholesky_threshold` must be positive");
            }
            "--casscf-initguess" => self.initial_guess = parse_initial_guess(value)?,
            "--casscf-initguess-file" => self.initial_guess_file = Some(value.trim().to_string()),
            "--nevpt2-cholesky-threshold" => {
                let threshold: f64 = value.parse()?;
                ensure!(threshold > 0.0, "`@nevpt2 cholesky_threshold` must be positive");
                self.nevpt2_cholesky_threshold = Some(threshold);
            }
            "--nevpt2-frozen-core" => self.nevpt2_frozen_core = FrozenCorePolicy::parse(value)?,
            "--nevpt2-densities" => {
                use behemoth::correlation::nevpt2::DensityAlgorithm;
                self.nevpt2_densities = match value.trim().to_ascii_lowercase().replace('-', "_").as_str() {
                    "full" => DensityAlgorithm::Full,
                    "blocked" | "low_memory" | "lowmem" => DensityAlgorithm::Blocked,
                    _ => bail!("`@nevpt2 densities` is full or blocked (low_memory), not `{value}`"),
                }
            }
            "--nevpt2-roots" => {
                self.nevpt2_roots = value
                    .trim()
                    .parse()
                    .with_context(|| format!("`@nevpt2 roots` is a number of lowest roots, not `{value}`"))?;
                ensure!(self.nevpt2_roots >= 1, "`@nevpt2 roots` must be at least 1");
            }
            "--nevpt2-qd" => {
                self.nevpt2_qd = match value.trim().to_ascii_lowercase().replace('-', "_").as_str() {
                    "on" | "true" | "yes" | "van_vleck" | "vanvleck" => true,
                    "off" | "false" | "no" => false,
                    _ => bail!("`@nevpt2 qd` is on (Van Vleck) or off, not `{value}`"),
                }
            }
            "--nevpt2-variant" => {
                use behemoth::correlation::nevpt2::NevptVariant;
                self.nevpt2_variant = match value.trim().to_ascii_lowercase().replace(['-', ' '], "_").as_str() {
                    "sc" | "strongly_contracted" | "sc_nevpt2" => NevptVariant::StronglyContracted,
                    "pc" | "partially_contracted" | "pc_nevpt2" | "fic" | "fic_nevpt2" => NevptVariant::PartiallyContracted,
                    _ => bail!("`@nevpt2 variant` is sc (strongly contracted, default) or pc (partially contracted), not `{value}`"),
                }
            }
            "--nevpt2-orbital-energies" => {
                use behemoth::correlation::nevpt2::OrbitalEnergyReference;
                self.nevpt2_orbital_energies = match value.trim().to_ascii_lowercase().replace(['-', ' '], "_").as_str() {
                    "state_specific" | "ss" | "root" | "per_root" => OrbitalEnergyReference::StateSpecific,
                    "state_averaged" | "state_average" | "sa" | "average" => OrbitalEnergyReference::StateAveraged,
                    _ => bail!("`@nevpt2 orbital_energies` is state_specific (default) or state_averaged, not `{value}`"),
                }
            }
            _ => bail!("unknown CASSCF flag `{flag}`"),
        }
        Ok(true)
    }

    /// The multiplicity blocks, if several spins are averaged.
    pub(crate) fn spin_blocks(&self) -> Result<Vec<behemoth::correlation::casscf::SpinBlock>> {
        if self.multiplicities.is_empty() {
            return Ok(Vec::new());
        }
        let n = self.multiplicities.len();
        let roots = if self.roots.is_empty() { vec![1; n] } else { self.roots.clone() };
        let weights = if self.block_weights.is_empty() { vec![1.0; n] } else { self.block_weights.clone() };
        behemoth::correlation::casscf::SpinBlock::from_orca(&self.multiplicities, &roots, &weights)
    }

    /// A requested CASSCF must say which active space.
    pub(crate) fn validate(&self, hartree_fock_reference: bool) -> Result<()> {
        self.ac.validate(self.enabled)?;
        ensure!(
            !self.nevpt2 || self.enabled,
            "NEVPT2 runs on a CASSCF state: use `method = HF CASSCF[4e,4o] NEVPT2`"
        );
        ensure!(
            self.enabled || (self.initial_guess == CasscfInitialGuess::Rhf && self.initial_guess_file.is_none()),
            "`initguess` / `initguess_file` set the CASSCF starting orbitals: add `method = HF CASSCF[4e,4o]`"
        );
        ensure!(
            self.initial_guess_file.is_none() || self.initial_guess == CasscfInitialGuess::ReadFromFile,
            "`initguess_file` is read only with `initguess = read_from_file`"
        );
        if !self.enabled {
            return Ok(());
        }
        ensure!(
            hartree_fock_reference,
            "CASSCF runs on a restricted Hartree-Fock reference: method = HF (RHF, or ROHF for multiplicity > 1) or method = ROHF"
        );
        if self.auto_active_space {
            ensure!(
                self.electrons.is_none() && self.orbitals.is_none() && self.active_orbitals.is_empty(),
                "CASSCF[auto] chooses the active space from OO-pCCD: drop @casscf electrons, @casscf orbitals and \
                 @casscf active_orbitals (or give CASSCF[ne,mo] instead of CASSCF[auto])"
            );
            ensure!(
                self.initial_guess == CasscfInitialGuess::Rhf,
                "CASSCF[auto] starts from the OO-pCCD orbitals it selects with; drop `initguess`"
            );
        } else {
            ensure!(
                (self.electrons.is_some() && self.orbitals.is_some()) || !self.active_orbitals.is_empty(),
                "CASSCF needs an active space: `method = HF CASSCF[4e,4o]`, `method = HF CASSCF[auto]` (chosen by OO-pCCD), \
                 or `method = HF CASSCF` with `active_space = [10-12, 14, 17]` in `@casscf` (one-based orbitals; the electrons follow)"
            );
        }
        if !self.multiplicities.is_empty() {
            ensure!(
                self.weights.len() == 1,
                "use either `@casscf weights` (one spin) or `@casscf multiplicities` (several), not both"
            );
            ensure!(
                self.roots.is_empty() || self.roots.len() == self.multiplicities.len(),
                "`@casscf roots` needs one entry per multiplicity"
            );
            ensure!(
                self.block_weights.is_empty() || self.block_weights.len() == self.multiplicities.len(),
                "`@casscf block_weights` needs one entry per multiplicity"
            );
        } else {
            ensure!(
                self.roots.is_empty() && self.block_weights.is_empty(),
                "`@casscf roots` / `@casscf block_weights` need `@casscf multiplicities`"
            );
        }
        if self.nevpt2 {
            ensure!(
                self.multiplicities.is_empty(),
                "SC-NEVPT2 on a state average over several multiplicities is not implemented"
            );
            ensure!(
                !self.nevpt2_qd || self.nevpt2_roots >= 2,
                "@nevpt2 qd = on couples several roots: set @nevpt2 roots = 2 or more"
            );
            ensure!(
                !(self.nevpt2_qd && self.nevpt2_variant == behemoth::correlation::nevpt2::NevptVariant::PartiallyContracted),
                "@nevpt2 qd = on with @nevpt2 variant = pc is not implemented (ORCA offers QD only with SC too): use @nevpt2 variant = sc for QD-NEVPT2"
            );
            ensure!(
                self.nevpt2_roots <= self.weights.len(),
                "@nevpt2 roots = {} but the state average has {} state(s): add `@casscf weights`",
                self.nevpt2_roots,
                self.weights.len()
            );
        }
        if !self.active_orbitals.is_empty() {
            ensure!(
                self.orbitals.map_or(true, |orbitals| orbitals == self.active_orbitals.len()),
                "`active_space` lists {} orbitals but CASSCF[..] asks for {}",
                self.active_orbitals.len(),
                self.orbitals.unwrap_or(0)
            );
        }
        Ok(())
    }
}
