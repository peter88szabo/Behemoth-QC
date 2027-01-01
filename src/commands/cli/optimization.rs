//! AO electronic-structure adapters for geometry workflows.
//!
//! Optimizers consume one method-independent energy/gradient objective.  This
//! module sets up the chosen electronic surface for minima, scans, paths,
//! conformer searches and MD.

#[cfg(feature = "libxc")]
use crate::advanced::{is_pbeh_3c_functional, named_libxc_method};
use anyhow::{bail, ensure, Result};

use super::{Cli, FunctionalChoice, MethodChoice};
use crate::advanced::{
    apply_ab_initio_scf_convergence_overrides, apply_ab_initio_scf_overrides, auxiliary_basis_for,
    dft_corrections_from_cli, dft_two_electron_mode_from_cli, functional_name,
    hf_corrections_from_cli, load_tasi_params,
    parse_native_xc, requested_spin_pol, require_closed_shell_reference, rhf_options_from_cli,
    HfSpinPol,
};

use behemoth::solver::minus_one_electron_guess::DEFAULT_GUESS_BASIS as MINUS_ONE_ELECTRON_GUESS_BASIS;
use behemoth::correlation::dft::functionals::{LdaFunctionalChoice, Pbe};
use behemoth::correlation::dft::RksOptions;
use behemoth::correlation::mp2::{closed_shell_mp2_gradient, Mp2GradientOptions, Mp2Options};
use behemoth::correlation::ri_mp2::{closed_shell_frozen_core_ri_mp2_gradient, RiMp2Options};
use behemoth::dispersion::evaluate_molecular_corrections;
use behemoth::hamiltonian::hartree_fock::{
    restricted_hartree_fock, restricted_hartree_fock_gradient,
    restricted_open_shell_hartree_fock_gradient, unrestricted_hartree_fock_gradient,
    RhfBasisRepresentation, RhfEriAlgorithm,
};
use behemoth::molecule::MethodModel;
use behemoth::molecule::Molecule;
use behemoth::optimizer::AnalyticGradientObjective;

pub(crate) type AoEvaluator =
    Box<dyn FnMut(&mut Molecule) -> Result<(f64, Vec<[f64; 3]>)> + Send>;

/// One evaluation of a state-specific surface. Energies include nuclear
/// repulsion (Eh), and gradients are derivatives in Eh/bohr. Keep the
/// *selected* vertical excitation with its force even after a root crossing.
/// A ground or charged surface has no neutral transition.
pub(super) struct StatePoint {
    pub energy: f64,
    pub gradient: Vec<[f64; 3]>,
    /// Energy-ordered root (zero based) and E_I(R) - E_0(R) in Hartree.
    pub transition: Option<(usize, f64)>,
}

/// The closure retains one root tracker and, for GW, one orbital window
/// for all trial geometries of a single optimization.
pub(super) type StateEvaluator = Box<dyn FnMut(&mut Molecule) -> Result<StatePoint> + Send>;

/// Adapt a state-specific driver to an ordinary geometry objective. This
/// drops metadata only, without an extra energy or response calculation.
pub(super) fn geometry_only((label, mut eval): (String, StateEvaluator)) -> (String, AoEvaluator) {
    (label, Box::new(move |mol| {
        let p = eval(mol)?;
        if let Some((index, gap)) = p.transition {
            anyhow::ensure!(gap.is_finite(), "non-finite excitation on state {}", index+1);
        }
        Ok((p.energy, p.gradient))
    }))
}

#[cfg(test)]
#[path = "optimization_tests.rs"]
mod tests;

/// One concrete objective type shared by every AO method in geometry drivers.
pub(crate) type AoOptimizerObjective = AnalyticGradientObjective<AoEvaluator>;

/// Construct a silent, repeatable analytical energy/gradient objective for an
/// AO method.  The returned label is suitable for optimizer reports.
pub(crate) fn build_ao_optimizer_objective(
    molecule: Molecule,
    cli: &Cli,
) -> Result<(String, AoOptimizerObjective)> {
    let (label, evaluator) = build_ao_evaluator(cli, "geometry workflows")?;
    Ok((label, AnalyticGradientObjective::new(molecule, evaluator)))
}

/// Construct the same per-method energy/gradient evaluator
/// [`build_ao_optimizer_objective`] wraps into an `Objective`, but as the
/// bare closure. Shared by geometry workflows and AO molecular dynamics
/// (`src/utils/cli/ao_moldyn.rs`), which needs the raw `FnMut(&mut Molecule)
/// -> Result<(f64, Vec<[f64; 3]>)>` shape directly rather than an `Objective`
/// built around a flat coordinate vector.
///
/// `task_description` names the caller in "has no analytic nuclear gradient
/// yet" bail messages (e.g. "molecular dynamics").
pub(crate) fn build_ao_evaluator(
    cli: &Cli,
    task_description: &str,
) -> Result<(String, AoEvaluator)> {
    let resolved = cli.resolved_capabilities();
    if let Some(error) = resolved.backend_error {
        bail!("{task_description}: {error}");
    }
    ensure!(
        resolved.capabilities.analytic_gradient,
        "method {} with {} cannot provide analytical gradients for {task_description}",
        cli.method,
        cli.two_electron
    );
    // Resolve the complete correlated surface before the ordinary RKS
    // dispatch. This path also validates programmatic callers (scans,
    // paths, MD and each conformer worker) after any CLI overrides.
    // Double hybrids own both their PT2 correction and any named
    // dispersion. Avoid a second contribution in finish_geometry_point.
    #[cfg(feature = "libxc")]
    if let Some(method) = cli.functional.as_deref()
        .and_then(behemoth::correlation::double_hybrid::DoubleHybridMethod::resolve)
    {
        return super::double_hybrid::evaluator(cli, method);
    }
    // Also guard direct callers constructing an objective from a modified
    // CLI. The solver must never infer an electron number from branch order.
    super::gw_geometry::validate_surface(cli)?;
    let (mut label, mut evaluator) = if super::gw_geometry::requested(cli) {
        super::gw_geometry::evaluator(cli, task_description)?
    } else if cli.exact_response.enabled {
        super::excited_state_derivatives::excited_state_evaluator(cli, task_description)?
    } else {
        build_uncorrected_evaluator(cli, task_description)?
    };
    if cli.two_electron == super::TwoElectronChoice::Rijk {
        label.push_str(" [RI-JK]");
    }
    // The state-specific driver also supplies Hessian and IR samples.
    // It completes the energy and force there so every caller sees exactly
    // one copy of the geometry corrections.
    if cli.exact_response.enabled {
        return Ok((label, evaluator));
    }
    let settings = cli.clone();
    Ok((
        label,
        Box::new(move |molecule| {
            let (energy, gradient) = evaluator(molecule)?;
            finish_geometry_point(&settings, molecule, energy, gradient)
        }),
    ))
}

/// Add the purely geometric terms to a bare electronic energy (Eh) and
/// its Cartesian gradient (Eh/bohr) at this specific trial geometry.
/// A dispersion contribution is common to E_0 and E_I, hence it must be
/// present once in the total and cancels in the vertical excitation energy.
/// Check shapes and finiteness before returning the point to any driver.
pub(super) fn finish_geometry_point(
    settings: &Cli,
    molecule: &Molecule,
    mut energy: f64,
    mut gradient: Vec<[f64; 3]>,
) -> Result<(f64, Vec<[f64; 3]>)> {
    ensure!(
        gradient.len() == molecule.natoms,
        "analytical evaluator returned an inconsistent gradient size"
    );
    let corrections = match settings.method {
        MethodChoice::Rks | MethodChoice::Uks => {
            Some(dft_corrections_from_cli(settings, molecule)?)
        }
        _ if settings.hf3c => Some(hf_corrections_from_cli(settings, molecule)?),
        _ => None,
    };
    if let Some(options) = corrections {
        let correction = evaluate_molecular_corrections(molecule, &options)?;
        ensure!(
            correction.gradient.len() == gradient.len(),
            "molecular correction gradient size mismatch"
        );
        energy += correction.energy;
        for (g, dg) in gradient.iter_mut().zip(&correction.gradient) {
            for axis in 0..3 {
                g[axis] += dg[axis];
            }
        }
    }
    ensure!(
        energy.is_finite() && gradient.iter().flatten().all(|x| x.is_finite()),
        "analytical evaluator returned a non-finite energy or gradient"
    );
    Ok((energy, gradient))
}

fn build_uncorrected_evaluator(cli: &Cli, task_description: &str) -> Result<(String, AoEvaluator)> {
    match cli.method {
        MethodChoice::Hf => Ok(hf_evaluator(cli, requested_spin_pol(cli))),
        MethodChoice::Uhf => Ok(hf_evaluator(cli, HfSpinPol::Uhf)),
        MethodChoice::Rohf => Ok(hf_evaluator(cli, HfSpinPol::Rohf)),
        MethodChoice::Mp2 => mp2_evaluator(cli),
        MethodChoice::Cc2 | MethodChoice::RiCc2 | MethodChoice::Adc2 { .. } => super::cc2::evaluator(cli),
        MethodChoice::EomCcsd | MethodChoice::RiEomCcsd | MethodChoice::EomCcsdStar => super::eom::evaluator(cli),
        MethodChoice::Ump2 | MethodChoice::RiUmp2 => super::pt2::unrestricted_evaluator(cli),
        MethodChoice::Pccd => {
            bail!("pCCD (`method = HF pCCD`) has no analytic nuclear gradient yet, so it cannot drive {task_description}")
        }
        MethodChoice::Unoslgpt2 => {
            bail!("UNOSLGPT2 has no analytic nuclear gradient, so it cannot drive {task_description}")
        }
        MethodChoice::Ccsd | MethodChoice::CcsdT | MethodChoice::Uccsd | MethodChoice::UccsdT => {
            bail!("CCSD has no analytic nuclear gradient yet, so it cannot drive {task_description}")
        }
        MethodChoice::RiMp2 => ri_mp2_evaluator(cli),
        MethodChoice::Rks => dft_evaluator(cli, false),
        MethodChoice::Uks => dft_evaluator(cli, true),
        MethodChoice::Tasi => {
            require_closed_shell_reference(cli, "tasi")?;
            let params = load_tasi_params(cli)?;
            let tol = cli.scf_energy_threshold;
            Ok((
                "TASI".to_string(),
                Box::new(move |molecule| {
                    let (result, gradient) = molecule
                        .clone()
                        .basis("sto-3g")
                        .method(MethodModel::TasiEht {
                            params: params.clone(),
                            tol,
                        })
                        .get_tasi_energy_gradient()?;
                    Ok((
                        result.e_tot,
                        gradient
                            .chunks_exact(3)
                            .map(|g| [g[0], g[1], g[2]])
                            .collect(),
                    ))
                }),
            ))
        }
        MethodChoice::Xtb => {
            bail!(
                "AO energy/gradient evaluator requested for non-AO method {}",
                cli.method.name()
            )
        }
        MethodChoice::Roks | MethodChoice::LowspinRoks | MethodChoice::LowspinRohf => {
            bail!(
                "--method {} has no analytic nuclear gradient yet, so it cannot drive {task_description}",
                cli.method.name()
            )
        }
    }
}

fn hf_evaluator(cli: &Cli, spin: HfSpinPol) -> (String, AoEvaluator) {
    let mut options = rhf_options_from_cli(cli);
    options.verbosity = 0;
    match spin {
        HfSpinPol::Rhf => (
            "RHF".to_string(),
            Box::new(move |molecule| {
                let result = restricted_hartree_fock_gradient(molecule, &options)?;
                Ok((result.rhf.total_energy, result.gradient))
            }),
        ),
        HfSpinPol::Uhf => (
            "UHF".to_string(),
            Box::new(move |molecule| {
                let result = unrestricted_hartree_fock_gradient(molecule, &options)?;
                Ok((result.uhf.total_energy, result.gradient))
            }),
        ),
        HfSpinPol::Rohf => (
            "ROHF".to_string(),
            Box::new(move |molecule| {
                let result = restricted_open_shell_hartree_fock_gradient(molecule, &options)?;
                Ok((result.rohf.total_energy, result.gradient))
            }),
        ),
    }
}

fn mp2_evaluator(cli: &Cli) -> Result<(String, AoEvaluator)> {
    require_closed_shell_reference(cli, "mp2")?;
    let mut rhf_options = rhf_options_from_cli(cli);
    rhf_options.verbosity = 0;
    let mut mp2_options = Mp2Options::default();
    if let Some(memory) = cli.max_memory_mb {
        mp2_options.max_memory_mb = memory;
    }
    mp2_options.verbosity = 0;
    let gradient_options = Mp2GradientOptions {
        verbosity: 0,
        ..Mp2GradientOptions::default()
    };
    // The same core as a single point: these geometry workflows used to run
    // all-electron MP2 while `todo = energy` froze the core.
    let frozen_core = cli.mp2_frozen_core;
    Ok((
        "MP2".to_string(),
        Box::new(move |molecule| {
            let reference = restricted_hartree_fock(molecule, &rhf_options)?;
            let mut mp2_options = mp2_options.clone();
            mp2_options.frozen_occupied_orbitals =
                frozen_core.frozen_occupied(molecule, reference.occupied_orbitals)?;
            let result =
                closed_shell_mp2_gradient(molecule, &reference, &mp2_options, &gradient_options)?;
            Ok((result.mp2.total_energy, result.gradient))
        }),
    ))
}

fn ri_mp2_evaluator(cli: &Cli) -> Result<(String, AoEvaluator)> {
    require_closed_shell_reference(cli, "ri-mp2")?;
    let basis = cli
        .basis
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("RI-MP2 geometry workflows require an orbital basis"))?;
    let auxiliary_basis = match &cli.ri_mp2_auxiliary_basis {
        Some(basis) => basis.clone(),
        None => auxiliary_basis_for(basis)?,
    };
    let mut rhf_options = rhf_options_from_cli(cli);
    rhf_options.verbosity = 0;
    let ri_options = RiMp2Options {
        auxiliary_basis,
        frozen_core: cli.mp2_frozen_core.into(),
        max_memory_mb: cli
            .max_memory_mb
            .unwrap_or_else(|| RiMp2Options::default().max_memory_mb),
        verbosity: 0,
        ..RiMp2Options::default()
    };
    let gradient_options = Mp2GradientOptions {
        verbosity: 0,
        ..Mp2GradientOptions::default()
    };

    Ok((
        "RI-MP2".to_string(),
        Box::new(move |molecule| {
            let reference = restricted_hartree_fock(molecule, &rhf_options)?;
            let result = closed_shell_frozen_core_ri_mp2_gradient(
                molecule,
                &reference,
                &ri_options,
                &gradient_options,
            )?;
            Ok((
                result.mp2_gradient.mp2.total_energy,
                result.mp2_gradient.gradient,
            ))
        }),
    ))
}

/// The Kohn-Sham options a CLI invocation implies, for callers outside this
/// module. The excited-state builder uses it so that grid, convergence and
/// two-electron settings cannot drift between the ground and excited paths.
#[cfg(feature = "libxc")]
pub(crate) fn dft_options_for_cli(cli: &Cli) -> RksOptions {
    dft_options(cli, None)
}

/// The LibXC specification string a CLI invocation implies.
///
/// Shared with the excited-state builder for the same reason: the response
/// gradient must be taken for the functional the reference was converged with,
/// and resolving the name twice invites them to differ.
#[cfg(feature = "libxc")]
pub(crate) fn libxc_specification(cli: &Cli) -> Result<String> {
    let requested = cli
        .functional
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("a DFT functional is required"))?;
    if is_pbeh_3c_functional(requested) {
        bail!("excited-state derivatives are not wired for the PBEh-3c composite");
    }
    // Use the spectrum's canonical LibXC spelling for SVWN5 and Slater-PW92
    // as well as named hybrids. The other native kernels remain unsupported.
    Ok(super::exact_response::functional_specification(cli)?.to_string())
}

fn dft_options(cli: &Cli, native: Option<FunctionalChoice>) -> RksOptions {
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
        grid: cli.dft_grid.clone(),
        corrected_grid: cli.corrected_grid,
        grid_response: true,
        verbosity: 0,
        functional: match native {
            Some(FunctionalChoice::Svwn5) => LdaFunctionalChoice::Svwn5,
            Some(FunctionalChoice::SlaterPw92) => LdaFunctionalChoice::SlaterPw92,
            Some(FunctionalChoice::Svwn5Legacy) => LdaFunctionalChoice::Svwn5Legacy,
            Some(FunctionalChoice::SlaterPw92Legacy) => LdaFunctionalChoice::SlaterPw92Legacy,
            Some(FunctionalChoice::Pbe) | None => LdaFunctionalChoice::default(),
        },
        ..RksOptions::default()
    };
    super::direct_scf::apply(cli, &mut options);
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
    options
}

fn dft_evaluator(cli: &Cli, unrestricted: bool) -> Result<(String, AoEvaluator)> {
    let requested = cli
        .functional
        .as_deref()
        .expect("DFT functional presence is validated by Cli::parse");
    if let Some(functional) = parse_native_xc(requested) {
        let label = format!(
            "{} {}",
            if unrestricted { "UKS" } else { "RKS" },
            functional_name(functional)
        );
        let options = dft_options(cli, Some(functional));
        let evaluator: AoEvaluator = match (functional, unrestricted) {
            (FunctionalChoice::Pbe, true) => Box::new(move |molecule| {
                let result = molecule.density_functional_unrestricted_gga_gradient(
                    &options,
                    Pbe,
                    "PBE-LEGACY",
                )?;
                Ok((result.uks.total_energy, result.gradient))
            }),
            (FunctionalChoice::Pbe, false) => Box::new(move |molecule| {
                let result = molecule.density_functional_closed_shell_gga_gradient(
                    &options,
                    Pbe,
                    "PBE-LEGACY",
                )?;
                Ok((result.rks.total_energy, result.gradient))
            }),
            (_, true) => Box::new(move |molecule| {
                let result = molecule.density_functional_unrestricted_gradient(&options)?;
                Ok((result.uks.total_energy, result.gradient))
            }),
            (_, false) => Box::new(move |molecule| {
                let result = molecule.density_functional_closed_shell_gradient(&options)?;
                Ok((result.rks.total_energy, result.gradient))
            }),
        };
        return Ok((label, evaluator));
    }

    #[cfg(feature = "libxc")]
    {
        use behemoth::correlation::dft::functionals::libxc_semilocal_family;

        if is_pbeh_3c_functional(requested) {
            let options = dft_options(cli, None);
            let evaluator: AoEvaluator = if unrestricted {
                Box::new(move |molecule| {
                    let result =
                        molecule.density_functional_unrestricted_pbeh_3c_gradient(&options)?;
                    Ok((result.uks.total_energy, result.gradient))
                })
            } else {
                Box::new(move |molecule| {
                    let result =
                        molecule.density_functional_closed_shell_pbeh_3c_gradient(&options)?;
                    Ok((result.rks.total_energy, result.gradient))
                })
            };
            return Ok((
                format!("{} PBEh-3c", if unrestricted { "UKS" } else { "RKS" }),
                evaluator,
            ));
        }

        let spec = named_libxc_method(requested)
            .unwrap_or_else(|| requested.strip_prefix("libxc:").unwrap_or(requested))
            .to_string();
        libxc_semilocal_family(&spec)?;
        let label = format!(
            "{} {}",
            if unrestricted { "UKS" } else { "RKS" },
            requested.to_ascii_uppercase()
        );
        let options = dft_options(cli, None);
        let evaluator: AoEvaluator = if unrestricted {
            Box::new(move |molecule| {
                let result =
                    molecule.density_functional_unrestricted_libxc_gradient(&options, &spec)?;
                Ok((result.uks.total_energy, result.gradient))
            })
        } else {
            Box::new(move |molecule| {
                let result =
                    molecule.density_functional_closed_shell_libxc_gradient(&options, &spec)?;
                Ok((result.rks.total_energy, result.gradient))
            })
        };
        Ok((label, evaluator))
    }
    #[cfg(not(feature = "libxc"))]
    {
        let _ = (requested, unrestricted);
        bail!("this Behemoth build was compiled without the `libxc` feature; rebuild with libxc")
    }
}
