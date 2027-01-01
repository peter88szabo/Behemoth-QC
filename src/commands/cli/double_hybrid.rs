//! Input dispatch for global and fixed-range GGA double-hybrid energies and derivatives. A named double hybrid
//! must never fall through to a generic SCF/gradient/response-only runner.
use super::{Cli, MethodChoice, TwoElectronChoice};
use anyhow::{bail, Result};
use behemoth::correlation::double_hybrid::DoubleHybridMethod;
pub(super) mod response;
pub(crate) use response::ResponseControls;
#[cfg(feature = "libxc")]
use behemoth::{
    correlation::{
        dft::RksOptions,
        double_hybrid::{self, DoubleHybridOptions, DoubleHybridReference, DoubleHybridScf},
        mp2::Pt2Gradient,
    },
    molecule::Molecule,
    reference::OrbitalReferenceAdapter,
};

/// Refuse workflows that would omit PT2 or its orbital response. Keep this
/// before dispatch, including optimizers and transport that bypass main SCF.
pub(crate) fn validate(cli: &Cli) -> Result<()> {
    if cli.double_hybrid_response.state_only() && !cli.exact_response.enabled {
        bail!("@double_hybrid amplitudes, freeze_parent and spin coefficients require TDDFT or TDDFT-TDA");
    }
    let method = cli
        .functional
        .as_deref()
        .and_then(DoubleHybridMethod::resolve);
    if method.is_none() {
        if cli.double_hybrid_frozen_core.is_some() || cli.double_hybrid_response.requested() {
            bail!("@double_hybrid requires functional = B2PLYP, B2GP-PLYP, wB2PLYP, wB2GP-PLYP, B2K-PLYP, B2T-PLYP, B2NC-PLYP, mPW2PLYP, mPW2K-PLYP, mPW2NC-PLYP, PBE0-DH, PBE-QIDH, PBE0-2, SOS1-PBE-QIDH, SOS0-PBE0-2, LS1DH-PBE, B2PI-PLYP, DSD-BLYP-D3(BJ), DSD-PBEP86-D3(BJ), revDSD-PBEP86-D4 and revDOD-PBEP86-D4");
        }
        return Ok(());
    }
    if !matches!(cli.method, MethodChoice::Rks | MethodChoice::Uks) {
        bail!("GGA double hybrids require method = RKS or UKS");
    }
    // Complete DSD recipes own the damping fit and ATM setting. Reject
    // extra switches before the generic DFT correction lookup can run.
    if method.unwrap().dispersion_description().is_some()
        && (cli.dispersion.is_some() || cli.d3_atm || cli.gcp.is_some())
    {
        bail!(
            "{} already defines its dispersion; remove separate dispersion/ATM/gCP requests",
            method.unwrap().name()
        );
    }
    if cli.eri_engine.is_some() || cli.nao.species_dir.is_some() {
        bail!("GGA double hybrids require the default Gaussian integral engine");
    }
    if cli.two_electron == TwoElectronChoice::Rijk
        && (cli.method != MethodChoice::Rks || cli.multiplicity != 1)
    {
        bail!("RI-JK double hybrids require a closed-shell RKS determinant");
    }
    if cli.exact_response.enabled {
        response::validate(cli)?;
    }
    if cli.stda
        || cli.stddft
        || cli.gw.any_requested()

        || cli.casci
        || cli.casscf.enabled
        || cli.rpa
        || cli.tda
        || cli.apsg
        || cli.negf.is_some()

        || cli.lattice.is_some()
    {
        bail!("GGA double hybrids support ground-state jobs or TDDFT and TDDFT-TDA. Other combined response, correlation and transport workflows are unavailable");
    }
    if cli.solvation.enabled || cli.qmmm.task.is_some() {
        bail!("double-hybrid solvent and QM/MM workflows are unavailable");
    }
    // Frozen-core settings have a dedicated block; a misplaced MP2 block must
    // not silently leave the DH core policy at its default.
    if cli.mp2_frozen_core != Default::default() {
        bail!("set double-hybrid frozen_core in @double_hybrid, not @mp2");
    }
    Ok(())
}

/// Choose the perturbative interaction before constructing the optimizer
/// closure or its state-tracking key. Resolve the same orbital basis list
/// as the input file, including mixed-basis geometries. This choice never
/// toggles RI-JK. Print a visible diagnostic if automatic fitting cannot
/// find a complete domain, so a conventional job is never mislabeled RI.
#[cfg(feature = "libxc")]
pub(crate) fn pair_basis(cli: &Cli) -> Result<Option<String>> {
    let choice = cli.double_hybrid_response.aux.as_deref().unwrap_or("auto");
    let resolved = cli.double_hybrid_response.resolved_aux.clone();
    if resolved.is_none() && choice.eq_ignore_ascii_case("auto") {
        println!("  Warning: no complete matching RI auxiliary for PT2. Using conventional pair integrals. Set aux in @double_hybrid to supply a fit.");
    }
    Ok(resolved)
}

/// Use the same grid, core, SCF thresholds and geometry corrections for
/// every point of the analytical surface and any validation stencil.
#[cfg(feature = "libxc")]
fn settings(cli: &Cli, molecule: &Molecule) -> Result<(RksOptions, DoubleHybridOptions)> {
    let mut scf = super::optimization::dft_options_for_cli(cli);
    scf.molecular_corrections = crate::advanced::dft_corrections_from_cli(cli, molecule)?;
    let options = DoubleHybridOptions {
        frozen_core: cli.double_hybrid_frozen_core.unwrap_or_default(),
        ..Default::default()
    };
    Ok((scf, options))
}

/// Evaluate one new geometry with independent SCF and PT2 amplitudes.
#[cfg(feature = "libxc")]
fn displaced(
    m: &mut Molecule,
    method: DoubleHybridMethod,
    scf: &RksOptions,
    pt: &DoubleHybridOptions,
    open: bool,
    aux: Option<&str>,
) -> Result<Pt2Gradient> {
    DoubleHybridReference::new_with_aux(m, method, scf, pt, open, aux)?.gradient(m)
}

/// The derivative driver includes all named or requested molecular
/// corrections. Return the complete energy and force pair directly.
#[cfg(feature = "libxc")]
pub(super) fn evaluator(
    cli: &Cli,
    method: DoubleHybridMethod,
) -> Result<(String, super::optimization::AoEvaluator)> {
    validate(cli)?;
    if cli.exact_response.enabled {
        bail!("Double-hybrid excited states are available only as vertical energies");
    }
    let open = cli.method == MethodChoice::Uks;
    let aux = pair_basis(cli)?;
    if let Some(b) = &aux {
        println!("  RI basis for ground PT2       {b}");
    }
    let cli = cli.clone();
    Ok((
        method.name().to_owned(),
        Box::new(move |m| {
            let (scf, pt) = settings(&cli, m)?;
            let g = displaced(m, method, &scf, &pt, open, aux.as_deref())?;
            anyhow::ensure!(
                g.energy.total.is_finite()
                    && g.gradient.len() == m.atom.len()
                    && g.gradient.iter().flatten().all(|v| v.is_finite()),
                "invalid double-hybrid energy or gradient"
            );
            Ok((g.energy.total, g.gradient))
        }),
    ))
}

/// Run either spin form with the ordinary input grid/SCF controls. Orbital
/// output refers to the reference, IR intensities to the relaxed density.
#[cfg(feature = "libxc")]
pub(crate) fn run(
    molecule: &mut Molecule,
    cli: &Cli,
    method: DoubleHybridMethod,
    unrestricted: bool,
) -> Result<()> {
    validate(cli)?;
    crate::advanced::print_two_electron_model(cli);
    let (mut scf, options) = settings(cli, molecule)?;
    scf.verbosity = cli.verbosity.max(1);
    if cli.exact_response.enabled {
        return response::run(molecule, cli, method, scf, options);
    }
    let name = method.name();
    let resolved = pair_basis(cli)?;
    let aux = resolved.as_deref();
    if let Some(b) = aux {
        println!("  RI basis for ground PT2       {b}");
    } else {
        println!("  Ground PT2 uses conventional pair integrals.");
    }
    let modes = cli.hessian || cli.freq;
    let analytical = modes
        && cli.hessian_method == super::HessianMethod::Auto
        && method.supports_analytical_hessian()?;
    if cli.gradient || analytical {
        let r = DoubleHybridReference::new_with_aux(
            molecule,
            method,
            &scf,
            &options,
            unrestricted,
            aux,
        )?;
        let reference = match r.scf() {
            DoubleHybridScf::Restricted(s) => s.to_orbital_reference(molecule)?,
            DoubleHybridScf::Unrestricted(s) => s.to_orbital_reference(molecule)?,
        };
        crate::advanced::run_reference_population_and_localization(molecule, cli, &reference)?;
        if cli.gradient {
            let g = r.gradient(molecule)?;
            super::energy_ledger::record(name, g.energy.total);
            println!("{name} total energy {:>20.12} Hartree", g.energy.total);
            println!("  Z-vector residual {:12.4e}", g.z_residual);
            crate::advanced::print_atomic_gradient(
                &format!("Analytical {name} nuclear gradient"),
                &g.gradient,
            );
            return super::embedding::write_engrad(cli, g.energy.total, &g.gradient);
        }
        let h = r.hessian(molecule)?;
        super::energy_ledger::record(name, h.energy.total);
        println!(
            "  {name} scaled opposite-spin PT2 {:>20.12} Hartree",
            h.energy.opposite_spin
        );
        println!(
            "  {name} scaled same-spin PT2     {:>20.12} Hartree",
            h.energy.same_spin
        );
        println!(
            "  {name} total energy             {:>20.12} Hartree",
            h.energy.total
        );
        return super::pt2::report(molecule, cli, name, h.energy.total, h);
    }
    let energy = if unrestricted {
        let r = double_hybrid::unrestricted_with_aux(molecule, method, &scf, &options, aux)?;
        crate::advanced::run_reference_population_and_localization(
            molecule,
            cli,
            &r.reference.to_orbital_reference(molecule)?,
        )?;
        r.energy
    } else {
        let r = double_hybrid::restricted_with_aux(molecule, method, &scf, &options, aux)?;
        crate::advanced::run_reference_population_and_localization(
            molecule,
            cli,
            &r.reference.to_orbital_reference(molecule)?,
        )?;
        r.energy
    };
    super::energy_ledger::record(name, energy.total_energy);
    if modes {
        if cli.hessian_method == super::HessianMethod::Auto {
            println!(
                "LibXC third derivatives unavailable for {name}. Using numerical force constants."
            );
        }
        scf.verbosity = 0;
        crate::advanced::run_numerical_hessian_and_frequencies(
            molecule,
            cli,
            energy.total_energy,
            |m| Ok(displaced(&mut m.clone(), method, &scf, &options, unrestricted, aux)?.gradient),
            |m| {
                let mut m = m.clone();
                let g = displaced(&mut m, method, &scf, &options, unrestricted, aux)?;
                let sum = g.relaxed_density.into_iter().reduce(|a, b| a + b).unwrap();
                Ok(crate::advanced::ab_initio_dipole_moment(
                    &mut m,
                    scf.basis_representation,
                    &sum,
                    &ndarray::Array2::zeros(sum.dim()),
                )?
                .mu_total)
            },
        )?;
    }
    Ok(())
}

#[cfg(not(feature = "libxc"))]
pub(crate) fn run(
    _molecule: &mut behemoth::molecule::Molecule,
    _cli: &Cli,
    _method: DoubleHybridMethod,
    _unrestricted: bool,
) -> Result<()> {
    bail!("GGA double hybrids require the libxc feature; rebuild with default features")
}
