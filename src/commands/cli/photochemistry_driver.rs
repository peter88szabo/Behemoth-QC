//! Emission studies and conical-intersection searches from an input file.
//!
//! Both are multi-stage workflows built on the excited-state gradient, and
//! both were library-only until this module: the physics existed and was
//! tested, and nothing ran it.
//!
//! # Emission
//!
//! `todo = emission` optimises the ground state, optimises the chosen excited
//! state, takes frequencies on both surfaces, and assembles the absorption and
//! emission bands together with the four energies -- vertical absorption,
//! vertical emission, adiabatic, and the 0-0 energy experiment reports.
//!
//! Each surface uses analytical force constants if available. A gradient
//! stencil is needed only for unsupported models or an explicit numerical
//! request. Both sets of normal modes enter the bands even when the
//! zero-point contribution is omitted from the reported energy.
//!
//! # Conical intersections
//!
//! `todo = meci` locates the lowest point where two states meet, using the
//! penalty function of Levine, Coe and Martinez, which needs no derivative
//! couplings. The two states are chosen with `meci_lower` and `meci_upper`,
//! counting from one like every other root index here.
//!
//! An intersection involving the **ground state** is refused rather than
//! reported: linear-response TDDFT describes it with the wrong dimensionality,
//! and a geometry produced under that defect looks perfectly ordinary. Only
//! excited-excited intersections are computed.

use anyhow::{bail, ensure, Context, Result};
use behemoth::molecule::Molecule;
use behemoth::optimizer::conical_intersection::{
    optimize_conical_intersection, IntersectionPair, PenaltyOptions,
};
use behemoth::optimizer::minimum_cartesian::CartesianMinimumOptions;
use behemoth::optimizer::{geom_opt::geom_opt_internal_bfgs, AnalyticGradientObjective};
use behemoth::workflows::emission_driver::{
    emission_study_with_hessians, EmissionHessians, EmissionStudyOptions, ExcitedPoint,
    SurfaceEvaluators,
};
use behemoth::workflows::emission_spectrum::{format_spectra, BandOptions};

use super::{Cli, MethodChoice};

const BOHR_TO_ANGSTROM: f64 = 0.529_177_210_903;

#[path = "photochemistry_output.rs"]
pub(super) mod output;

/// Publish both bands together. A failed geometry optimization, imaginary
/// mode or interrupted calculation leaves no successful status.
pub(crate) fn run_emission(mol: &mut Molecule, cli: &Cli) -> Result<()> {
    output::publish(
        std::path::Path::new("."),
        "emission",
        &["absorption_band.dat", "emission_band.dat"],
        |stage| calculate_emission(mol, cli, stage),
    )?;
    println!("  wrote absorption_band.dat and emission_band.dat (energy / eV, intensity)");
    Ok(())
}

/// Optimize both surfaces and validate their modes before printing bands.
fn calculate_emission(mol: &mut Molecule, cli: &Cli, stage: &std::path::Path) -> Result<()> {
    ensure!(
        matches!(cli.method, MethodChoice::Rks | MethodChoice::Uks),
        "an emission study needs a Kohn-Sham reference: use method = rks or method = uks"
    );
    let root = super::excited_state_derivatives::root_index(cli)?;
    let masses = mol.mass.clone();

    println!("Emission study: state {} of {}", root + 1, cli.method);
    super::excited_state_derivatives::print_state_following_warning(
        root + 1,
        cli.exact_response.follow_root,
    );

    // Stage 1: the ground-state minimum.
    println!();
    println!("  [1/3] optimising the ground state");
    let ground_geometry = {
        let mut ground_cli = cli.clone();
        ground_cli.exact_response.enabled = false;
        optimise(mol, &ground_cli, "ground state")?
    };

    // Stage 2: the excited-state minimum, started from the ground geometry.
    println!();
    println!("  [2/3] optimising excited state {}", root + 1);
    // The optimization, the two vertical points and every displacement
    // must use the same electronic reference. The first excited-state
    // calculation at the ground minimum sets it unless a file was read.
    let mut excited_cli = cli.clone();
    excited_cli.exact_response.options.root_following =
        Some(behemoth::hamiltonian::tddft::root_following::RootFollowing::shared());
    let excited_geometry = {
        let mut excited_molecule = mol.clone();
        apply_geometry(&mut excited_molecule, &ground_geometry);
        optimise(&mut excited_molecule, &excited_cli, "excited state")?
    };

    // Stage 3: gradients, frequencies and the assembly.
    println!();
    println!("  [3/3] frequencies and vibronic bands");
    let ground_cli = {
        let mut copy = cli.clone();
        copy.exact_response.enabled = false;
        copy
    };
    let (_, mut ground_evaluator) =
        super::optimization::build_ao_evaluator(&ground_cli, "an emission study")?;
    // A second instance for the excited closure: it needs the ground energy at
    // the same geometry to report an excitation energy, and one evaluator
    // cannot be borrowed mutably by two closures at once. The cost is a cache
    // miss, not a second SCF, because each evaluator caches by geometry.
    let (_, mut ground_for_excitation) =
        super::optimization::build_ao_evaluator(&ground_cli, "an emission study")?;
    let (_, mut excited_evaluator) = super::excited_state_derivatives::excited_state_evaluator(
        &excited_cli,
        "an emission study",
    )?;
    let template = mol.clone();

    let evaluators = SurfaceEvaluators {
        ground: Box::new(|coordinates: &[f64]| {
            let mut displaced = template.clone();
            apply_geometry(&mut displaced, coordinates);
            let (energy, gradient) = ground_evaluator(&mut displaced)?;
            Ok((energy, gradient.into_iter().flatten().collect()))
        }),
        excited: Box::new(|coordinates: &[f64]| {
            let mut displaced = template.clone();
            apply_geometry(&mut displaced, coordinates);
            let (total, gradient) = excited_evaluator(&mut displaced)?;
            // The excitation energy at this geometry is the difference between
            // the two surfaces, and the ground evaluator is the cheaper way to
            // get it than asking the response driver twice.
            let mut ground_copy = template.clone();
            apply_geometry(&mut ground_copy, coordinates);
            let (ground_energy, _) = ground_for_excitation(&mut ground_copy)?;
            Ok(ExcitedPoint {
                total_energy: total,
                gradient: gradient.into_iter().flatten().collect(),
                excitation_energy: total - ground_energy,
            })
        }),
    };

    let options = EmissionStudyOptions {
        hessian_step_bohr: cli.emission_hessian_step,
        skip_zero_point: cli.emission_skip_zero_point,
        conditions: Default::default(),
        bands: BandOptions {
            resolution_cm1: cli.emission_resolution_cm1,
            maximum_quanta: cli.emission_quanta,
        },
        verbosity: cli.verbosity.max(1),
        hessian_assembly: crate::advanced::hessian_assembly_from_cli(cli),
    };
    #[cfg(feature = "libxc")]
    let hessians = emission_force_constants(
        &template,
        &ground_geometry,
        &excited_geometry,
        &ground_cli,
        &excited_cli,
    )?;
    #[cfg(not(feature = "libxc"))]
    let hessians = EmissionHessians::default();
    let study = emission_study_with_hessians(
        ground_geometry,
        excited_geometry,
        &masses,
        evaluators,
        options,
        hessians,
    )?;

    output::require_minima(&study.ground_imaginary, &study.excited_imaginary)?;
    println!();
    print!("{}", format_spectra(&study.spectra));
    write_band(
        &stage.join("absorption_band.dat"),
        &study.spectra.absorption,
    )?;
    write_band(&stage.join("emission_band.dat"), &study.spectra.emission)?;
    Ok(())
}

/// The lower surface may have an analytical Hessian even when a higher
/// XC derivative is unavailable for the upper surface. Decide independently.
/// Both matrices are total electronic curvatures in hartree/bohr².
#[cfg(feature = "libxc")]
fn emission_force_constants(
    template: &Molecule,
    ground_geometry: &[f64],
    excited_geometry: &[f64],
    ground_cli: &Cli,
    excited_cli: &Cli,
) -> Result<EmissionHessians> {
    if ground_cli.hessian_method != super::HessianMethod::Auto {
        println!("Emission study: numerical Hessians requested on both surfaces");
        return Ok(EmissionHessians::default());
    }

    let mut lower = template.clone();
    apply_geometry(&mut lower, ground_geometry);
    let mut options = super::optimization::dft_options_for_cli(ground_cli);
    options.molecular_corrections = crate::advanced::dft_corrections_from_cli(ground_cli, &lower)?;
    let spec = super::optimization::libxc_specification(ground_cli)?;
    let ground = if crate::advanced::use_analytical_ks_hessian(&lower, ground_cli, &options, &spec)
    {
        println!("Emission study: analytical ground-state Hessian (CPKS)");
        let h = if ground_cli.method == MethodChoice::Uks {
            lower.density_functional_unrestricted_libxc_hessian(&options, &spec)?
        } else {
            lower.density_functional_closed_shell_libxc_hessian(&options, &spec)?
        };
        Some(h.hessian)
    } else {
        println!("Emission study: numerical ground-state Hessian");
        None
    };

    let mut upper = template.clone();
    apply_geometry(&mut upper, excited_geometry);
    let excited = super::excited_state_derivatives::emission_hessian(&mut upper, excited_cli)?;
    Ok(EmissionHessians { ground, excited })
}

/// Return an error to the batch driver on any incomplete intersection.
pub(crate) fn run_meci(mol: &mut Molecule, cli: &Cli) -> Result<()> {
    output::publish(
        std::path::Path::new("."),
        "meci",
        &["meci_geometry.xyz"],
        |stage| calculate_meci(mol, cli, stage),
    )?;
    println!("  wrote meci_geometry.xyz");
    Ok(())
}

/// Retain the gap and inner minimizer diagnostics even on failure. Only
/// a converged intersection produces the geometry used by downstream jobs.
fn calculate_meci(mol: &mut Molecule, cli: &Cli, stage: &std::path::Path) -> Result<()> {
    ensure!(
        matches!(cli.method, MethodChoice::Rks | MethodChoice::Uks),
        "a conical-intersection search needs a Kohn-Sham reference: use method = rks or uks"
    );
    let (lower, upper) = (cli.meci_lower, cli.meci_upper);
    ensure!(
        lower >= 1 && upper >= 1,
        "meci_lower and meci_upper count from one"
    );
    ensure!(
        lower != upper,
        "an intersection needs two different states; both are {lower}"
    );
    if lower == 0 || upper == 0 {
        bail!("the ground state cannot take part: linear-response TDDFT describes a ground-state intersection with the wrong dimensionality");
    }

    println!("Conical-intersection search between excited states {lower} and {upper}",);
    println!(
        "  Penalty function of Levine, Coe and Martinez: only energies and gradients are needed, so \
         this locates the seam but not the branching plane."
    );
    // Compare the span as a pair. Independent maximizations could select
    // the same adiabatic root twice, creating a false zero of the gap.
    let pair = behemoth::hamiltonian::tddft::root_following::RootFollowing::intersection(
        lower - 1,
        upper - 1,
        cli.exact_response.follow_root,
    )?;
    println!("  Tracking the two-state subspace of roots {lower} and {upper}");

    let build = |root_one_based: usize| -> Result<AnalyticGradientObjective<_>> {
        let mut state_cli = cli.clone();
        state_cli.exact_response.root = root_one_based;
        state_cli.exact_response.options.root_following = Some(pair.clone());
        let (_, evaluator) = super::excited_state_derivatives::excited_state_evaluator(
            &state_cli,
            "a conical-intersection search",
        )?;
        Ok(AnalyticGradientObjective::new(mol.clone(), evaluator))
    };
    let mut lower_objective = build(lower)?;
    let mut upper_objective = build(upper)?;
    let start = lower_objective.x0();

    let result = optimize_conical_intersection(
        start,
        &mut lower_objective,
        &mut upper_objective,
        IntersectionPair::ExcitedExcited,
        PenaltyOptions {
            gap_tolerance: cli.meci_gap_tolerance,
            ..PenaltyOptions::default()
        },
        CartesianMinimumOptions {
            verbosity: cli.verbosity,
            max_cycles: 120,
            ..CartesianMinimumOptions::default()
        },
    )?;

    let labels = crate::advanced::atom_labels(mol);
    println!();
    println!("Conical-intersection result");
    println!("  converged        : {}", result.converged);
    println!("  macro-iterations : {}", result.macro_iterations.len());
    println!(
        "  final gap        : {:>14.9} Eh   ({:.5} eV)",
        result.gap,
        result.gap_ev()
    );
    println!("  mean energy      : {:>14.9} Eh", result.mean_energy);
    println!("  state pairs      : {}", result.evaluations);
    println!();
    println!("  sigma        gap / Eh        gap / eV     inner converged");
    for step in &result.macro_iterations {
        println!(
            "  {:>8.1}   {:>13.9}   {:>13.6}   {}",
            step.sigma,
            step.gap,
            step.gap_ev(),
            step.inner_converged
        );
    }
    output::require_intersection(&result, cli.meci_gap_tolerance)?;
    crate::advanced::write_xyz_file(
        stage
            .join("meci_geometry.xyz")
            .to_str()
            .context("invalid MECI output path")?,
        &labels,
        &result.coordinates,
        BOHR_TO_ANGSTROM,
        &format!(
            "MECI gap = {:.9} Eh, converged=true, inner_converged=true",
            result.gap
        ),
    )?;
    Ok(())
}

/// Optimises one surface and returns its geometry in bohr.
fn optimise(mol: &mut Molecule, cli: &Cli, label: &str) -> Result<Vec<f64>> {
    let (method_label, mut objective) =
        super::optimization::build_ao_optimizer_objective(mol.clone(), cli)?;
    let x0 = objective.x0();
    let connectivity = objective.connectivity_model();
    let options = behemoth::optimizer::geom_opt::GeomOptOptions {
        max_cycles: 100,
        g_rms_tol: 1.0e-4,
        max_step_internal: 0.2,
        verbosity: cli.verbosity,
        ..Default::default()
    };
    let result = geom_opt_internal_bfgs(x0, connectivity, &mut objective, options)
        .with_context(|| format!("the {label} optimisation failed"))?;
    ensure!(
        result.converged,
        "the {label} optimisation did not converge after {} cycles; a spectrum built on an \
         unconverged geometry describes nothing",
        result.cycles
    );
    println!(
        "        {method_label}: converged in {} cycles, E = {:.9} Eh",
        result.cycles, result.energy
    );
    Ok(result.x)
}

fn apply_geometry(mol: &mut Molecule, coordinates: &[f64]) {
    for (atom, chunk) in mol.xyz.iter_mut().zip(coordinates.chunks_exact(3)) {
        atom.copy_from_slice(chunk);
    }
    for (atom, chunk) in mol.atom.iter_mut().zip(coordinates.chunks_exact(3)) {
        atom.coord.copy_from_slice(chunk);
    }
}

/// Flush the band before publication, propagating errors from the final
/// buffered write as well as those from the individual lines.
fn write_band(
    path: &std::path::Path,
    band: &behemoth::normalmode::vibronic::VibronicBand,
) -> Result<()> {
    use std::io::Write;
    let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(file, "# energy / eV   intensity (normalised)")?;
    for (energy, intensity) in band.profile_ev() {
        writeln!(file, "{energy:.8} {intensity:.10}")?;
    }
    file.flush()?;
    Ok(())
}
