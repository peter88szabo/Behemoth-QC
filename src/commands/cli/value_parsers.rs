//! String-to-value helpers for individual command-line arguments.
//!
//! One function per argument kind, each converting a single `&str` to the type
//! the [`Cli`] field holds. Nothing here reads more than the one value it is
//! given; anything that needs to look at the whole argument list belongs in
//! [`super::parse`].

use super::*;

/// Parses the `--scf-guess` / `guess =` spelling of an ab initio SCF guess.
/// Applies one `--scf-stall-*` override to the detector settings.
///
/// Kept as a table rather than a field-per-branch so that adding a parameter
/// means adding one line here and one to the input keyword list, and the three
/// spellings -- flag, keyword, struct field -- cannot drift apart.
pub(crate) fn apply_scf_stall_override(
    settings: &mut behemoth::solver::scf_stall_detector::StallDetectorOptions,
    flag: &str,
    raw: &str,
) -> Result<()> {
    fn count(flag: &str, raw: &str) -> Result<usize> {
        let parsed: usize = raw
            .parse()
            .map_err(|_| anyhow::anyhow!("{flag} expects a positive integer, got `{raw}`"))?;
        if parsed == 0 {
            anyhow::bail!("{flag} expects a positive integer, got `{raw}`");
        }
        Ok(parsed)
    }
    fn positive(flag: &str, raw: &str) -> Result<f64> {
        let parsed: f64 = raw
            .parse()
            .map_err(|_| anyhow::anyhow!("{flag} expects a number, got `{raw}`"))?;
        if !parsed.is_finite() || parsed <= 0.0 {
            anyhow::bail!("{flag} expects a positive finite number, got `{raw}`");
        }
        Ok(parsed)
    }
    match flag {
        "--scf-stall-rescue-after" => settings.rescue_after = count(flag, raw)?,
        "--scf-stall-window" => settings.window = count(flag, raw)?,
        "--scf-stall-endgame-window" => settings.endgame_window = count(flag, raw)?,
        "--scf-stall-excursion-minimum" => settings.excursion_minimum = count(flag, raw)?,
        "--scf-stall-divergence-count" => settings.divergence_count = count(flag, raw)?,
        "--scf-stall-progress-ratio" => settings.progress_ratio = positive(flag, raw)?,
        "--scf-stall-endgame-threshold" => settings.endgame_threshold = positive(flag, raw)?,
        "--scf-stall-plateau-energy-gain" => settings.plateau_energy_gain = positive(flag, raw)?,
        "--scf-stall-plateau-density-factor" => {
            settings.plateau_density_factor = positive(flag, raw)?
        }
        "--scf-stall-divergence-swing" => settings.divergence_swing = positive(flag, raw)?,
        other => anyhow::bail!("unknown stall-detector flag {other}"),
    }
    Ok(())
}

pub(crate) fn parse_initial_guess(value: &str) -> Result<RhfInitialGuess> {
    match value.trim().to_ascii_lowercase().as_str() {
        "sad" | "superposition" | "atomic" => Ok(RhfInitialGuess::SuperpositionAtomicDensity),
        "core" | "hcore" | "onee" | "1e" => Ok(RhfInitialGuess::CoreHamiltonian),
        "diagonal" | "diag" | "diag-atomic" => Ok(RhfInitialGuess::DiagonalAtomicDensity),
        "minao" | "minbas" | "minbas-proj" | "projection" => {
            Ok(RhfInitialGuess::MinimalBasisProjection)
        }
        "huckel" | "hueckel" | "eht" => Ok(RhfInitialGuess::Huckel),
        "gfn1" | "gfn1-xtb" | "xtb" => Ok(RhfInitialGuess::Gfn1Xtb),
        other => bail!(
            "unknown SCF initial guess '{other}'; expected sad, core, diagonal, minao, huckel, or gfn1-xtb"
        ),
    }
}

pub(crate) fn parse_ts_initial_hessian(value: &str) -> Result<TransitionStateInitialHessian> {
    match value.to_ascii_lowercase().as_str() {
        "exact" => Ok(TransitionStateInitialHessian::Exact),
        "model" => Ok(TransitionStateInitialHessian::Model),
        _ => bail!("--ts-initial-hessian must be exact or model"),
    }
}

pub(crate) fn parse_ts_mode_tracking(value: &str) -> Result<TransitionStateModeTracking> {
    match value.to_ascii_lowercase().as_str() {
        "internal" => Ok(TransitionStateModeTracking::Internal),
        "cartesian" | "mass-weighted-cartesian" | "mass_weighted_cartesian" => {
            Ok(TransitionStateModeTracking::Cartesian)
        }
        _ => bail!("--ts-mode-tracking must be internal or cartesian"),
    }
}

pub(crate) fn parse_md_ensemble(value: &str) -> Result<MdEnsemble> {
    match value.to_ascii_lowercase().as_str() {
        "nve" => Ok(MdEnsemble::Nve),
        "nvt" => Ok(MdEnsemble::Nvt),
        other => bail!("unsupported MD ensemble `{other}`; use NVE or NVT"),
    }
}

pub(crate) fn parse_scan_coordinate(value: &str) -> Result<ScanCoordinateChoice> {
    match value.to_ascii_lowercase().as_str() {
        "bond" | "distance" => Ok(ScanCoordinateChoice::Bond),
        "angle" => Ok(ScanCoordinateChoice::Angle),
        "dihedral" | "torsion" => Ok(ScanCoordinateChoice::Dihedral),
        other => bail!("unsupported scan coordinate `{other}`; use bond, angle, or dihedral"),
    }
}

pub(crate) fn parse_scan_mode(value: &str) -> Result<ScanModeChoice> {
    match value.to_ascii_lowercase().as_str() {
        "rigid" => Ok(ScanModeChoice::Rigid),
        "relaxed" | "optimized" => Ok(ScanModeChoice::Relaxed),
        other => bail!("unsupported scan mode `{other}`; use rigid or relaxed"),
    }
}

pub(crate) fn parse_md_integrator(value: &str) -> Result<MdIntegrator> {
    match value.to_ascii_lowercase().replace(['-', '_'], "").as_str() {
        "verlet" | "velocityverlet" => Ok(MdIntegrator::VelocityVerlet),
        "rk4" => Ok(MdIntegrator::Rk4),
        "symplectic4" => Ok(MdIntegrator::Symplectic { order: 4 }),
        "symplectic6" => Ok(MdIntegrator::Symplectic { order: 6 }),
        "symplectic8" => Ok(MdIntegrator::Symplectic { order: 8 }),
        "predictorcorrector" | "predictorcorrector4" => {
            Ok(MdIntegrator::PredictorCorrector { order: 4 })
        }
        "predictorcorrector2" => Ok(MdIntegrator::PredictorCorrector { order: 2 }),
        other => bail!("unsupported MD integrator `{other}`; use verlet, rk4, symplectic4/6/8, or predictorcorrector2/4"),
    }
}

pub(crate) fn parse_xtb_md_initial_guess_strategy(value: &str) -> Result<XtbMdInitialGuessStrategy> {
    match value.to_ascii_lowercase().replace(['-', '_'], "").as_str() {
        "auto" => Ok(XtbMdInitialGuessStrategy::Auto),
        "reference" | "ref" => Ok(XtbMdInitialGuessStrategy::Reference),
        "previous" | "previouscharges" => Ok(XtbMdInitialGuessStrategy::PreviousCharges),
        "linear" | "linearchargeextrapolation" => {
            Ok(XtbMdInitialGuessStrategy::LinearChargeExtrapolation)
        }
        "quadratic" | "quadraticchargeextrapolation" => {
            Ok(XtbMdInitialGuessStrategy::QuadraticChargeExtrapolation)
        }
        "density" | "densitymatrix" | "densitymatrixreuse" => {
            Ok(XtbMdInitialGuessStrategy::DensityMatrixReuse)
        }
        "projecteddensity" => Ok(XtbMdInitialGuessStrategy::ProjectedDensity),
        "projectedorbitals" | "projectedmos" | "projectedmo" => {
            Ok(XtbMdInitialGuessStrategy::ProjectedOrbitals)
        }
        "auxiliary" | "auxiliarychargedynamics" | "xlbomd" => {
            Ok(XtbMdInitialGuessStrategy::AuxiliaryChargeDynamics)
        }
        other => bail!(
            "unsupported xTB MD initial guess `{other}`; use auto, reference, previous, linear, quadratic, density, projected-density, projected-orbitals, or auxiliary"
        ),
    }
}

pub(crate) fn parse_md_thermostat(value: &str) -> Result<ThermostatChoice> {
    match value.to_ascii_lowercase().replace(['-', '_'], "").as_str() {
        "langevin" => Ok(ThermostatChoice::Langevin),
        "berendsen" => Ok(ThermostatChoice::Berendsen),
        "andersen" => Ok(ThermostatChoice::Andersen),
        "nosehoover" | "nosehooverchain" => Ok(ThermostatChoice::NoseHoover),
        "andersencollective" | "andersen-collective" | "andersen_collective" => {
            Ok(ThermostatChoice::AndersenCollective)
        }
        "nosehooverglobal" | "nosehoover-global" | "nosehoover_global" => {
            Ok(ThermostatChoice::NoseHooverGlobal)
        }
        "gle" => Ok(ThermostatChoice::Gle),
        other => bail!(
            "unsupported NVT thermostat `{other}`; use langevin, andersen, andersencollective, \
             nosehoover (chain), gle, nosehooverglobal or berendsen"
        ),
    }
}

pub(crate) fn value<'a>(args: &'a [String], index: usize, flag: &str) -> Result<&'a str> {
    args.get(index)
        .map(|s| s.as_str())
        .ok_or_else(|| anyhow::anyhow!("{flag} requires a value"))
}

/// Orbital basis a composite functional implies, when the composite is only
/// defined together with one specific basis set.
///
/// B97-3c is parametrized exclusively in the modified triple-zeta basis
/// def2-mTZVP (J. Chem. Phys. 148, 064104 (2018), Table II and supporting
/// information Table S1), which differs from plain def2-TZVP by removing
/// hydrogen's p polarization function and adding a second d function on
/// oxygen. Running it in any other basis silently yields a different method,
/// so requesting the functional without a basis resolves to this one rather
/// than being rejected.
pub(crate) fn composite_default_basis(functional: &str) -> Option<&'static str> {
    let normalized = functional
        .chars()
        .filter(|character| character.is_ascii_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect::<String>();
    match normalized.as_str() {
        "b973c" => Some("def2-mtzvp-b973c"),
        "r2scan3c" => Some("def2-mtzvpp-r2scan3c"),
        "pbeh3c" => Some("def2-msvp-pbeh3c"),
        "b3lyp3c" => Some("def2-msvp-pbeh3c"),
        "hf3c" => Some("minix"),
        _ => None,
    }
}

pub(crate) fn parse_method(value: &str) -> Result<MethodChoice> {
    if let Some(method) = super::driver_correlation::adc2_method(value) {
        return Ok(method);
    }
    let normalized = value.to_ascii_lowercase();
    match normalized.as_str() {
        "xtb" => Ok(MethodChoice::Xtb),
        "tasi" | "tasi-eht" | "seoem" => Ok(MethodChoice::Tasi),
        // Same model, Gaussian basis; see `Cli::tasi_gaussian_basis`.
        "gtasi" | "g-tasi" | "tasi-gaussian" | "tasi-sto3g" => Ok(MethodChoice::Tasi),
        // Shell-resolved repulsion; see `Cli::tasi1_shell_repulsion`.
        // `gtasi1` combines it with the Gaussian basis: the two choices are
        // independent, because the repulsion is a classical two-body term that
        // never touches the atomic-orbital basis.
        "tasi1" | "tasi-1" | "gtasi1" | "g-tasi1" | "gtasi-1" => Ok(MethodChoice::Tasi),
        "hf" | "rhf" | "hf-3c" | "hf3c" => Ok(MethodChoice::Hf),
        "uhf" => Ok(MethodChoice::Uhf),
        "rohf" => Ok(MethodChoice::Rohf),
        "mp2" => Ok(MethodChoice::Mp2),
        "ump2" | "u-mp2" | "u_mp2" => Ok(MethodChoice::Ump2),
        "cc2" => Ok(MethodChoice::Cc2),
        "eom-ccsd" | "eom_ccsd" | "eomccsd" | "eom-ee-ccsd" | "eomee-ccsd" => Ok(MethodChoice::EomCcsd),
        "ri-eom-ccsd" | "ri_eom_ccsd" | "ri-eom-ee-ccsd" => Ok(MethodChoice::RiEomCcsd),
        "eom-ccsd*" | "eom_ccsd*" | "eomccsd*" | "eom-ee-ccsd*" | "eomee-ccsd*" | "eom-ccsd-star" => Ok(MethodChoice::EomCcsdStar),
        "ri-cc2" | "ricc2" | "ri_cc2" => Ok(MethodChoice::RiCc2),
        "ri-mp2" | "rimp2" | "ri_mp2" => Ok(MethodChoice::RiMp2),
        "ri-ump2" | "riump2" | "ri_ump2" => Ok(MethodChoice::RiUmp2),
        "pccd" | "oo-pccd" | "oopccd" | "ap1rog" => Ok(MethodChoice::Pccd),
        "unoslgpt2" | "unoslgpt" | "uno-slgpt2" => Ok(MethodChoice::Unoslgpt2),
        "ccsd" | "rccsd" => Ok(MethodChoice::Ccsd),
        "ccsd(t)" | "ccsd_t" | "ccsd-t" | "rccsd(t)" => Ok(MethodChoice::CcsdT),
        "uccsd" | "uhf-ccsd" | "rohf-ccsd" => Ok(MethodChoice::Uccsd),
        "uccsd(t)" | "uccsd_t" | "uccsd-t" | "uhf-ccsd(t)" | "rohf-ccsd(t)" => Ok(MethodChoice::UccsdT),
        "rks" => Ok(MethodChoice::Rks),
        "uks" => Ok(MethodChoice::Uks),
        "roks" | "highspin-roks" => Ok(MethodChoice::Roks),
        "lowspin-roks" | "lowspin_roks" | "lowspinroks" => Ok(MethodChoice::LowspinRoks),
        "lowspin-rohf" | "lowspin_rohf" | "lowspinrohf" => Ok(MethodChoice::LowspinRohf),
        other
            if parse_native_xc(other).is_some()
                || named_libxc_method(other).is_some()
                || other.starts_with("libxc:")
                || other.starts_with("lda_")
                || other.starts_with("gga_") =>
        {
            bail!(
                "`{value}` is an exchange-correlation functional, not a method; use \
                 --method rks --functional {value} or --method uks --functional {value}"
            )
        }
        other => bail!(
            "unsupported method `{other}`; currently supported: xtb, tasi, hf, uhf, rohf, mp2, \
             ump2, ri-mp2, ri-ump2, cc2, ri-cc2, adc2 (RI, SCS and SOS variants), eom-ccsd, ri-eom-ccsd, eom-ccsd*, rks, uks, lowspin-roks, and lowspin-rohf; DFT requires a separate \
             --functional <name>"
        ),
    }
}

pub(crate) fn parse_two_electron(value: &str) -> Result<TwoElectronChoice> {
    match value.to_ascii_lowercase().replace(['-', '_'], "").as_str() {
        "exact" | "conventional" | "fourcenter" | "norijk" => Ok(TwoElectronChoice::Exact),
        "rijk" => Ok(TwoElectronChoice::Rijk),
        other => bail!("unsupported two-electron model `{other}`; use exact or rijk"),
    }
}

pub(crate) fn parse_spin(value: &str) -> Result<SpinPol> {
    match value.to_ascii_lowercase().as_str() {
        "rhf" => Ok(SpinPol::Rhf),
        "rohf" => Ok(SpinPol::Rohf),
        "uhf" => Ok(SpinPol::Uhf),
        "total-charge-uhf" => Ok(SpinPol::TotalChargeUhf),
        other => bail!("unsupported spin mode `{other}`; use rhf, rohf, uhf, or total-charge-uhf"),
    }
}

pub(crate) fn parse_scf_mixer(value: &str) -> Result<ScfMixer> {
    match value.to_ascii_lowercase().replace(['-', '_'], "").as_str() {
        "diis" => Ok(ScfMixer::Diis),
        "broyden" => Ok(ScfMixer::Broyden),
        other => bail!("unsupported SCF mixer `{other}`; use diis or broyden"),
    }
}

pub(crate) fn parse_stda_orbital_source(value: &str) -> Result<StddftOrbitalSource> {
    match value.to_ascii_lowercase().replace(['-', '_'], "").as_str() {
        "original" | "stdaxtb" | "published" => Ok(StddftOrbitalSource::OriginalStdaXtb),
        "gfn1" | "gfn1xtb" | "behemoth" => Ok(StddftOrbitalSource::Gfn1Xtb),
        "tasi" | "tasiseoem" | "seoem" => Ok(StddftOrbitalSource::Tasi),
        other => bail!("unsupported sTDA orbital source `{other}`; use original, gfn1, or tasi"),
    }
}

pub(crate) fn parse_stddft_damping(value: &str) -> Result<StddftKernelParameterization> {
    match value.to_ascii_lowercase().replace(['-', '_'], "").as_str() {
        "global" | "globalhybrid" | "dft" | "grimme" | "orca" | "cp2k" => {
            // ORCA and CP2K use the same global-hybrid numerical fit after
            // mapping the implementation labels onto the physical
            // Gamma^J/Gamma^K kernels. Nearby CP2K C/X output labels describe
            // response contributions; they do not rename those kernels.
            Ok(StddftKernelParameterization::GlobalHybridDft)
        }
        "stdaxtb" | "xtb" => Ok(StddftKernelParameterization::StdaXtb),
        "custom" | "user" => Ok(StddftKernelParameterization::Custom),
        other => {
            bail!("unsupported sTDDFT damping `{other}`; use global-hybrid, stda-xtb, or custom")
        }
    }
}

pub(crate) fn parse_rpa_atomic_hardness_source(value: &str) -> Result<RpaAtomicHardnessSource> {
    match value.to_ascii_lowercase().replace(['-', '_'], "").as_str() {
        "specific" => Ok(RpaAtomicHardnessSource::Specific),
        "global" => Ok(RpaAtomicHardnessSource::Global),
        other => bail!("unsupported RPA atomic hardness source `{other}`; use specific or global"),
    }
}

pub(crate) fn parse_rpa_kernel_model(value: &str) -> Result<RpaKernelModel> {
    match value.to_ascii_lowercase().replace(['-', '_'], "").as_str() {
        "lowdinjk" | "jk" | "stda" => Ok(RpaKernelModel::LowdinJK),
        "mullikengamma" | "mulliken" | "gamma" | "dftb" => Ok(RpaKernelModel::MullikenGamma),
        other => bail!("unsupported RPA kernel model `{other}`; use lowdin-jk or mulliken-gamma"),
    }
}

pub(crate) fn parse_optimization_coordinate(value: &str) -> Result<OptimizationCoordinateChoice> {
    match value.to_ascii_lowercase().replace(['-', '_'], "").as_str() {
        "cartesian" => Ok(OptimizationCoordinateChoice::Cartesian),
        "internal" => Ok(OptimizationCoordinateChoice::Internal),
        "pulayredundantinternal" | "pulayredundant" | "pulay" => {
            Ok(OptimizationCoordinateChoice::PulayRedundantInternal)
        }
        other => bail!(
            "unsupported optimization coordinate `{other}`; use cartesian, internal, or pulay-redundant-internal"
        ),
    }
}

pub(crate) fn parse_localization(value: &str) -> Result<LocalizationChoice> {
    match value.to_ascii_lowercase().replace(['-', '_'], "").as_str() {
        "boys" => Ok(LocalizationChoice::Boys),
        "pipekmezey" => Ok(LocalizationChoice::PipekMezey),
        other => bail!("unsupported localization `{other}`; use boys or pipekmezey"),
    }
}

/// Electronic levels "e1 g1 e2 g2 ..." (energies in cm-1 above the ground level, degeneracies; spaces or commas),
/// sorted by energy; the lowest must lie at 0.
pub(crate) fn parse_electronic_levels(value: &str) -> Result<Vec<(f64, f64)>> {
    let numbers = value
        .split(|c: char| c.is_whitespace() || c == ',')
        .filter(|t| !t.is_empty())
        .map(|t| t.parse::<f64>().map_err(|_| anyhow::anyhow!("electronic_levels: '{t}' is not a number")))
        .collect::<Result<Vec<f64>>>()?;
    if numbers.is_empty() || numbers.len() % 2 != 0 {
        bail!("electronic_levels: expected pairs 'energy degeneracy' (cm-1), got '{value}'");
    }
    let mut levels: Vec<(f64, f64)> = numbers.chunks(2).map(|p| (p[0], p[1])).collect();
    if levels.iter().any(|&(_, g)| !(g > 0.0)) {
        bail!("electronic_levels: degeneracies must be positive, got '{value}'");
    }
    levels.sort_by(|a, b| a.0.total_cmp(&b.0));
    if levels[0].0 != 0.0 {
        bail!("electronic_levels: the lowest level must lie at 0 cm-1, got {}", levels[0].0);
    }
    Ok(levels)
}

#[cfg(test)]
mod electronic_level_tests {
    use super::*;

    #[test]
    fn electronic_levels_are_energy_degeneracy_pairs_with_the_lowest_at_zero() {
        assert_eq!(parse_electronic_levels("0 2 139.7 2").unwrap(), vec![(0.0, 2.0), (139.7, 2.0)]);
        assert_eq!(parse_electronic_levels("139.7, 2, 0, 2").unwrap(), vec![(0.0, 2.0), (139.7, 2.0)]);
        for bad in ["0 2 139.7", "50 2 139.7 2", "0 0", "0 2 x 2", ""] {
            assert!(parse_electronic_levels(bad).is_err(), "accepted '{bad}'");
        }
    }
}
