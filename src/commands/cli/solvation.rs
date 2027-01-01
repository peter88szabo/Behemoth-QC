//! COSMO and C-PCM options and the ground-state continuum driver.
//!
//! The ground-state driver computes G_0. A requested TDDFT state also
//! needs the induced charges from its transition density. Those jobs go
//! through the equilibrium response driver in excited_state_derivatives.

use anyhow::{bail, ensure, Context, Result};
use ndarray::Array2;

#[cfg(feature = "libxc")]
use behemoth::solver::minus_one_electron_guess::DEFAULT_GUESS_BASIS as MINUS_ONE_ELECTRON_GUESS_BASIS;
use behemoth::hamiltonian::hartree_fock::RhfBasisRepresentation;
use behemoth::molecule::Molecule;
use behemoth::solvation::{
    cpcm::dielectric_constant, ContinuumSolvation, CpcmOptions, Scaling,
};

use super::{Cli, MethodChoice};

const HARTREE_TO_KCAL: f64 = 627.509_474_063_1;

#[derive(Debug, Clone)]
pub(crate) struct SolvationCli {
    pub enabled: bool,
    /// Named solvent, resolved to a dielectric constant.
    pub solvent: Option<String>,
    /// Explicit dielectric constant, overriding the named solvent.
    pub epsilon: Option<f64>,
    pub scaling: Scaling,
    pub points_per_sphere: usize,
    pub radius_scale: f64,
    pub max_iterations: usize,
    /// Outer energy (Eh), surface charge (e), and potential (Eh/e) targets.
    pub energy_tolerance: f64,
    pub charge_tolerance: f64,
    pub potential_tolerance: f64,
}

impl Default for SolvationCli {
    fn default() -> Self {
        Self {
            enabled: false,
            solvent: None,
            epsilon: None,
            scaling: Scaling::CPcm,
            points_per_sphere: 302,
            radius_scale: 1.2,
            max_iterations: 25,
            energy_tolerance: CpcmOptions::default().energy_tolerance,
            charge_tolerance: CpcmOptions::default().charge_tolerance,
            potential_tolerance: CpcmOptions::default().potential_tolerance,
        }
    }
}

impl SolvationCli {
    pub fn parse_argument(&mut self, args: &[String], index: &mut usize) -> Result<bool> {
        let flag = args[*index].as_str();
        match flag {
            "--cpcm" => self.enabled = true,
            "--cosmo" => {
                self.enabled = true;
                self.scaling = Scaling::Cosmo;
            }
            "--solvent" | "--cpcm-epsilon" | "--cpcm-points" | "--cpcm-radius-scale"
            | "--cpcm-max-iterations" | "--cpcm-scaling" | "--cpcm-energy-tolerance"
            | "--cpcm-charge-tolerance" | "--cpcm-potential-tolerance" => {
                *index += 1;
                let value = super::value(args, *index, flag)?;
                self.enabled = true;
                self.apply(&flag.trim_start_matches("--").replace("cpcm-", ""), value)?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    pub fn apply(&mut self, key: &str, value: &str) -> Result<()> {
        let key = key.trim().to_ascii_lowercase().replace('-', "_");
        match key.as_str() {
            "solvent" => {
                // Validate now so a typo fails before any SCF runs.
                dielectric_constant(value)?;
                self.solvent = Some(value.trim().to_string());
                self.enabled = true;
            }
            "epsilon" | "dielectric" => {
                self.epsilon = Some(value.parse()?);
                self.enabled = true;
            }
            "points" | "points_per_sphere" => self.points_per_sphere = value.parse()?,
            "radius_scale" => self.radius_scale = value.parse()?,
            "max_iterations" => self.max_iterations = value.parse()?,
            "energy_tolerance" => self.energy_tolerance = value.parse()?,
            "charge_tolerance" => self.charge_tolerance = value.parse()?,
            "potential_tolerance" => self.potential_tolerance = value.parse()?,
            "scaling" | "model" => {
                self.scaling = match value.trim().to_ascii_lowercase().as_str() {
                    "cpcm" | "c-pcm" => Scaling::CPcm,
                    "cosmo" => Scaling::Cosmo,
                    other => bail!("unknown continuum model `{other}`; use cpcm or cosmo"),
                }
            }
            other => bail!("unknown cpcm setting `{other}`"),
        }
        Ok(())
    }

    /// The dielectric constant this run will use.
    pub fn resolve_epsilon(&self) -> Result<f64> {
        if let Some(eps) = self.epsilon {
            ensure!(eps.is_finite() && eps >= 1.0, "the dielectric constant must be finite and at least one, got {eps}");
            return Ok(eps);
        }
        match &self.solvent {
            Some(name) => dielectric_constant(name),
            None => bail!("continuum solvation needs --solvent NAME or --cpcm-epsilon X"),
        }
    }

    pub fn options(&self) -> Result<CpcmOptions> {
        Ok(CpcmOptions {
            epsilon: self.resolve_epsilon()?,
            scaling: self.scaling,
            points_per_sphere: self.points_per_sphere,
            radius_scale: self.radius_scale,
            max_iterations: self.max_iterations,
            energy_tolerance: self.energy_tolerance,
            charge_tolerance: self.charge_tolerance,
            potential_tolerance: self.potential_tolerance,
            ..CpcmOptions::default()
        })
    }

    /// Validate the complete job before any driver can consume just its
    /// ground-state part. Command-line flags arrive during parsing, while
    /// input files supply the continuum and some other workflows afterwards.
    /// Both forms must have exactly the same method and task boundaries.
    pub fn validate(&self, cli: &Cli) -> Result<()> {
        if !self.enabled {
            return Ok(());
        }
        let epsilon = self.resolve_epsilon()?;
        ensure!([self.energy_tolerance, self.charge_tolerance, self.potential_tolerance]
            .iter().all(|v| v.is_finite() && *v > 0.0),
            "continuum energy, charge and potential tolerances must be finite and positive");
        ensure!(
            self.radius_scale.is_finite() && self.radius_scale > 0.0
                && self.points_per_sphere > 0 && self.max_iterations > 0,
            "continuum solvation requires positive points, radius scale and iteration limit"
        );
        // dS/dR is contracted with q q^T / (2 f). At epsilon = 1 the
        // solvent vanishes and this expression has a removable singularity.
        ensure!(
            epsilon > 1.0 || !(cli.gradient || cli.opt || cli.hessian || cli.freq),
            "continuum gradients require epsilon > 1. Omit the continuum for vacuum."
        );
        ensure!(
            cli.point_charge_file.is_none() && cli.point_charge_pcgrad.is_none()
                && !cli.embedding_requested && cli.qmmm.task.is_none(),
            "continuum solvation and external point charges cannot share the same embedding field"
        );
        ensure!(
            cli.nao.species_dir.is_none() && cli.negf.is_none()
                && cli.lattice.is_none() && cli.counterpoise.is_none(),
            "continuum solvation requires an isolated molecular Gaussian calculation"
        );
        ensure!(
            !cli.gw.any_requested() && !cli.casci && !cli.casscf.enabled
                && !cli.stda && !cli.stddft && !cli.tda && !cli.rpa && !cli.apsg,
            "the continuum driver cannot supply this additional correlation or response method"
        );
        ensure!(
            (cli.exact_response.enabled || (!cli.hessian && !cli.freq)) && !cli.scan && cli.moldyn.is_none()
                && !cli.conformer_search && !cli.has_new_optimizer_task()
                && !cli.emission && !cli.opt_meci,
            "continuum solvation supports ground-state single points and gradients, \
             or equilibrium TDDFT/TDA gradients, Hessians, frequencies and minimum optimizations."
        );
        if cli.exact_response.enabled {
            ensure!(
                matches!(cli.method, MethodChoice::Rks | MethodChoice::Uks)
                    && (cli.gradient || cli.opt || cli.hessian || cli.freq),
                "continuum TDDFT/TDA requires an RKS or UKS equilibrium gradient, Hessian, frequency or minimum optimization. A standalone solvent spectrum is unavailable in this CLI."
            );
        } else {
            ensure!(
                matches!(cli.method, MethodChoice::Rks | MethodChoice::Hf) && !cli.opt,
                "ground-state continuum solvation supports RKS and RHF single points and gradients"
            );
        }
        Ok(())
    }

    /// The two section names are aliases for one dielectric environment.
    /// Refuse conflicting specifications even when one appears first.
    pub fn apply_section(input: &behemoth::input_file::BehemothInput, cli: &mut Cli) -> Result<()> {
        ensure!(
            input.section("cpcm").is_none() || input.section("solvation").is_none(),
            "specify a single continuum section, either @cpcm or @solvation"
        );
        let Some(section) = input.section("cpcm").or_else(|| input.section("solvation")) else {
            return Ok(());
        };
        for (key, value) in &section.entries {
            cli.solvation.apply(key, value)?;
        }
        cli.solvation.enabled = true;
        Ok(())
    }
}

/// Compare the vacuum and solution energies of a ground-state reference.
/// This driver has no transition density or response operator. Reject an
/// accidental excited-state call before running an SCF or writing engrad.
pub(crate) fn run(cli: &Cli, molecule: &mut Molecule) -> Result<()> {
    ensure!(
        !cli.exact_response.enabled,
        "the ground-state continuum driver cannot provide a TDDFT state"
    );
    let options = cli.solvation.options()?;
    let model = match options.scaling {
        Scaling::CPcm => "C-PCM",
        Scaling::Cosmo => "COSMO",
    };
    let continuum_model = model;
    let solvation = ContinuumSolvation::new(molecule, CpcmOptions { verbosity: cli.verbosity.max(1), ..options.clone() })?;
    println!("\nContinuum solvation");
    println!("  model             : {model}, f(eps) = {:.6}", options.scaling.factor(options.epsilon));
    println!(
        "  solvent           : {} (eps = {})",
        cli.solvation.solvent.as_deref().unwrap_or("explicit epsilon"),
        options.epsilon
    );
    println!(
        "  cavity            : {} tesserae, {:.3} bohr^2, Bondi radii x {:.2}, {} Lebedev points per sphere",
        solvation.cavity().len(),
        solvation.cavity().surface_area(),
        options.radius_scale,
        options.points_per_sphere
    );

    let representation = RhfBasisRepresentation::Spherical;
    let mut gas_energy = None;
    let result = solvation.solve(molecule, representation, |mol, environment| {
        behemoth::solvation::install(
            mol,
            environment,
            behemoth::solvation::PolarizableContinuum {
                model: continuum_model,
                epsilon: options.epsilon,
            },
        );
        let (energy, density) = run_scf(cli, mol)?;
        if environment.is_none() {
            gas_energy = Some(energy);
        }
        Ok((energy, density))
    })?;
    molecule.method.coulomb_embedding = None;
    molecule.method.polarizable_continuum = None;
    result.ensure_converged()?;

    let gas = gas_energy.context("the vacuum reference did not run")?;
    let solvation_energy = result.free_energy - gas;
    crate::advanced::records::ordinary(|out| {
        out.insert("energy_hartree".into(), serde_json::json!(result.free_energy));
        out.insert("reference_energy_hartree".into(), serde_json::json!(gas));
    });
    println!("\n  vacuum total energy   : {gas:>20.10} Eh");
    println!("  solution free energy  : {:>20.10} Eh", result.free_energy);
    println!(
        "  polarization energy    {:>20.10} Eh",
        result.polarization_energy
    );
    println!(
        "  Final surface residuals  {:.3e} e and {:.3e} Eh/e",
        result.charge_residual, result.potential_residual
    );
    println!(
        "  solvation energy      : {:>20.10} Eh = {:>10.4} kcal/mol",
        solvation_energy,
        solvation_energy * HARTREE_TO_KCAL
    );
    println!(
        "  total surface charge  : {:>20.10} e   ({} outer iterations, converged: {})",
        result.total_surface_charge, result.outer_iterations, result.converged
    );
    if cli.gradient {
        report_gradient(cli, molecule, &solvation, &result, representation)?;
    }

    println!("\n  Electrostatics only: no cavitation or dispersion term is included,");
    println!("  so this is not a complete solvation free energy.");
    Ok(())
}

/// The nuclear gradient of the free energy in solution.
///
/// Two pieces, added: the ordinary SCF gradient evaluated with the converged
/// surface charges in place -- which already carries the Pulay terms and the
/// force the charges exert on the nuclei -- and the solvation-specific terms,
/// which are the force on each tessera handed back to the atom carrying it
/// and the deformation of the conductor matrix.
///
/// Neither `drho/dR` nor `dq/dR` appears, because the free energy is
/// stationary in both; see [`behemoth::solvation::gradient`].
fn report_gradient(
    cli: &Cli,
    molecule: &mut Molecule,
    solvation: &ContinuumSolvation,
    result: &behemoth::solvation::ContinuumResult,
    representation: RhfBasisRepresentation,
) -> Result<()> {
    // Keep trial charges local even on an early gradient error. Use the
    // density returned by the gradient SCF for its own tessera forces.
    let mut work = molecule.clone();
    let molecule = &mut work;
    molecule.method.coulomb_embedding = Some(solvation.environment(&result.charges)?);
    let (scf_gradient, density, energy) = match cli.method {
        MethodChoice::Hf => {
            let mut options = crate::advanced::rhf_options_from_cli(cli);
            options.verbosity = 0;
            let calculated = behemoth::hamiltonian::hartree_fock::restricted_hartree_fock_gradient(
                molecule, &options,
            )?;
            ensure!(
                calculated.rhf.converged,
                "the gradient RHF reference did not converge"
            );
            (
                calculated.gradient,
                calculated.rhf.density,
                calculated.rhf.total_energy,
            )
        }
        #[cfg(feature = "libxc")]
        MethodChoice::Rks => {
            let spec = super::exact_response::functional_specification(cli)?.to_string();
            let options = behemoth::correlation::dft::RksOptions {
                scf_direct_minimisation_fallback: !cli.no_scf_fallback,
                scf_stall: cli.scf_stall.clone(),
                minus_one_electron_guess: cli.minus_1electron_guess,
                minus_one_electron_guess_basis: cli
                    .minus_1electron_guess_basis
                    .clone()
                    .unwrap_or_else(|| MINUS_ONE_ELECTRON_GUESS_BASIS.to_string()),
                max_memory_mb: cli.max_memory_mb.unwrap_or_else(|| {
                    behemoth::correlation::dft::RksOptions::default().max_memory_mb
                }),
                basis_representation: representation,
                two_electron_mode: crate::advanced::dft_two_electron_mode_from_cli(cli),
                grid: cli.dft_grid.clone(),
                verbosity: 0,
                ..behemoth::correlation::dft::RksOptions::default()
            };
            let calculated =
                molecule.density_functional_closed_shell_libxc_gradient(&options, &spec)?;
            ensure!(
                calculated.rks.converged,
                "the gradient RKS reference did not converge"
            );
            (
                calculated.gradient,
                calculated.rks.density,
                calculated.rks.total_energy,
            )
        }
        other => bail!("a solvation gradient is not wired for {other:?}"),
    };
    solvation.check_field_energy(result, energy)?;
    let solvation_terms =
        solvation.gradient(molecule, representation, &density, &result.charges)?;
    ensure!(
        scf_gradient.len() == solvation_terms.len(),
        "continuum gradient atom count mismatch"
    );

    println!("\n  Nuclear gradient of the free energy in solution, Eh/bohr");
    println!("  {:<8} {:>16} {:>16} {:>16}", "atom", "d/dx", "d/dy", "d/dz");
    let mut total = Vec::with_capacity(scf_gradient.len());
    for (index, (scf, solv)) in scf_gradient.iter().zip(&solvation_terms).enumerate() {
        let g = [scf[0] + solv[0], scf[1] + solv[1], scf[2] + solv[2]];
        println!(
            "  {:<8} {:>16.10} {:>16.10} {:>16.10}",
            format!("{} {}", index + 1, molecule.atom[index].element),
            g[0],
            g[1],
            g[2]
        );
        total.push(g);
    }
    crate::advanced::records::ordinary(|out| {
        out.insert("gradient_hartree_per_bohr".into(), serde_json::json!(total));
    });
    let net: Vec<f64> = (0..3)
        .map(|axis| total.iter().map(|g| g[axis]).sum::<f64>())
        .collect();
    println!(
        "  net force (should vanish): {:>12.2e} {:>12.2e} {:>12.2e}",
        net[0], net[1], net[2]
    );
    if cli.engrad {
        crate::advanced::cli::embedding::write_engrad(cli, result.free_energy, &total)?;
    }
    Ok(())
}

/// One SCF in whatever field the molecule currently carries.
fn run_scf(cli: &Cli, molecule: &mut Molecule) -> Result<(f64, Array2<f64>)> {
    match cli.method {
        MethodChoice::Hf => {
            let mut options = crate::advanced::rhf_options_from_cli(cli);
            // Each outer pass is a complete SCF; only the last one's report is
            // interesting, so the inner runs stay quiet.
            options.verbosity = 0;
            let result = behemoth::hamiltonian::hartree_fock::restricted_hartree_fock(molecule, &options)?;
            ensure!(result.converged, "the RHF reference did not converge");
            Ok((result.total_energy, result.density))
        }
        #[cfg(feature = "libxc")]
        MethodChoice::Rks => {
            let spec = super::exact_response::functional_specification(cli)?.to_string();
            let options = behemoth::correlation::dft::RksOptions {
                scf_direct_minimisation_fallback: !cli.no_scf_fallback,
                scf_stall: cli.scf_stall.clone(),
                minus_one_electron_guess: cli.minus_1electron_guess,
                minus_one_electron_guess_basis: cli
                    .minus_1electron_guess_basis
                    .clone()
                    .unwrap_or_else(|| MINUS_ONE_ELECTRON_GUESS_BASIS.to_string()),
                max_memory_mb: cli
                    .max_memory_mb
                    .unwrap_or_else(|| behemoth::correlation::dft::RksOptions::default().max_memory_mb),
                basis_representation: RhfBasisRepresentation::Spherical,
                two_electron_mode: crate::advanced::dft_two_electron_mode_from_cli(cli),
                grid: cli.dft_grid.clone(),
                verbosity: 0,
                ..behemoth::correlation::dft::RksOptions::default()
            };
            let result = molecule.density_functional_closed_shell_libxc(&options, &spec)?;
            ensure!(result.converged, "the RKS reference did not converge");
            Ok((result.total_energy, result.density))
        }
        other => bail!("continuum solvation is not wired for {other:?}"),
    }
}

#[cfg(all(test, feature = "libxc"))]
#[path = "solvation_tests.rs"]
mod tests;
