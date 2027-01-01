//! NAO energy and opt-in FFT/PBE single-point gradient frontend.
//! External recipes remain at user-supplied paths;
//! no foreign basis files, recipe parameters, or radial dumps are vendored.
use super::{Cli, MethodChoice, SpinPol, TwoElectronChoice};
use anyhow::{bail, ensure, Result};
use std::path::PathBuf;
use behemoth::driver::CalculationTask;
use behemoth::hamiltonian::hartree_fock::RhfInitialGuess;

#[derive(Debug, Clone)]
pub(crate) struct NaoCliOptions {
    pub species_dir: Option<PathBuf>,
    radial: usize,
    angular: usize,
    batch: usize,
    auxiliary_cut: f64,
    auxiliary_extra: Vec<usize>,
    auxiliary_z: f64,
    fft: bool,
    ri_exchange: bool,
    fft_spacing: f64,
    fft_padding: f64,
    fft_centroid_origin: bool,
    fft_hermite_assignment: bool,
    local_ri: bool,
    sbt_metric: bool,
    explicit: bool,
}

impl Default for NaoCliOptions {
    fn default() -> Self {
        Self {
            species_dir: None,
            radial: 75,
            angular: 29,
            batch: 128,
            auxiliary_cut: 1e-6,
            auxiliary_extra: Vec::new(),
            auxiliary_z: 1.0,
            local_ri: false,
            sbt_metric: false,
            fft: false,
            ri_exchange: false,
            fft_spacing: 0.4,
            fft_padding: 1.05,
            fft_centroid_origin: false,
            fft_hermite_assignment: false,
            explicit: false,
        }
    }
}

impl NaoCliOptions {
    pub(super) fn set(&mut self, flag: &str, value: &str) -> Result<()> {
        self.explicit = true;
        match flag {
            "--nao-species-dir" => self.species_dir = Some(value.into()),
            "--nao-radial" => self.radial = value.parse()?,
            "--nao-angular" => self.angular = value.parse()?,
            "--nao-batch" => self.batch = value.parse()?,
            "--nao-aux-cut" => self.auxiliary_cut = value.parse()?,
            "--nao-aux-extra" => {
                self.auxiliary_extra = match value {
                    "none" => vec![],
                    "f" => vec![3],
                    "g" => vec![4],
                    "fg" => vec![3, 4],
                    "spdfg" => vec![0, 1, 2, 3, 4],
                    _ => bail!("--nao-aux-extra must be none, f, g, fg, or spdfg"),
                }
            }
            "--nao-aux-z" => self.auxiliary_z = value.parse()?,
            "--nao-hartree" => {
                self.fft = match value {
                    "ri" => false,
                    "fft" => true,
                    _ => bail!("--nao-hartree must be ri or fft"),
                }
            }
            "--nao-exchange" => {
                self.ri_exchange = match value {
                    "none" => false,
                    "ri-v" => true,
                    _ => bail!("--nao-exchange must be none or ri-v (FFT-J + RI-K, energy only)"),
                };
            }
            "--nao-fft-spacing" => self.fft_spacing = value.parse()?,
            "--nao-fft-assignment" => {
                self.fft_hermite_assignment = match value {
                    "lagrange" => false,
                    "hermite" => true,
                    _ => bail!("--nao-fft-assignment must be lagrange or hermite"),
                }
            }
            "--nao-fft-padding" => self.fft_padding = value.parse()?,
            "--nao-fft-origin" => {
                self.fft_centroid_origin = match value {
                    "bbox" => false,
                    "centroid" => true,
                    _ => bail!("--nao-fft-origin must be bbox or centroid"),
                }
            }
            "--nao-ri" => {
                self.sbt_metric = value == "global-sbt";
                self.local_ri = match value {
                    "global" | "global-sbt" => false,
                    "local" => true,
                    _ => bail!("--nao-ri must be global, global-sbt, or local"),
                }
            }
            _ => bail!("unknown NAO option {flag}"),
        }
        Ok(())
    }
}

pub(super) fn validate(cli: &Cli) -> Result<()> {
    let n = &cli.nao;
    if !n.explicit {
        return Ok(());
    }
    let pbe0 = cli.functional.as_deref().is_some_and(|f| f.eq_ignore_ascii_case("pbe0"));
    ensure!(!n.ri_exchange || (n.fft && pbe0),
        "--nao-exchange ri-v requires --nao-hartree fft --xc pbe0 (FFT-J + RI-K)");
    ensure!(!pbe0 || (n.fft && n.ri_exchange),
        "NAO PBE0 requires explicit --nao-hartree fft --nao-exchange ri-v; this is fitted exact exchange, not FFT K");
    ensure!(!pbe0 || !cli.calculation_request().requests(CalculationTask::Gradient),
        "FFT-J + RI-K PBE0 gradients are not implemented; use --energy only");
    ensure!(
        n.species_dir.is_some(),
        "NAO options require --nao-species-dir"
    );
    ensure!(
        n.radial > 0 && n.angular > 0 && n.batch > 0,
        "NAO grid sizes must be positive"
    );
    ensure!(
        n.auxiliary_z.is_finite() && n.auxiliary_z > 0.0,
        "--nao-aux-z must be finite and positive"
    );
    ensure!(
        n.fft_spacing.is_finite()
            && n.fft_spacing > 0.0
            && n.fft_padding.is_finite()
            && n.fft_padding >= 1.0,
        "invalid FFT spacing/padding"
    );
    ensure!(
        !n.fft || (!n.local_ri && !n.sbt_metric && n.auxiliary_extra.is_empty()),
        "FFT and local-RI/OBS+ options cannot be combined"
    );
    ensure!(
        !n.fft_centroid_origin || n.fft,
        "--nao-fft-origin centroid requires --nao-hartree fft"
    );
    ensure!(
        !n.fft_hermite_assignment || n.fft,
        "--nao-fft-assignment hermite requires --nao-hartree fft"
    );
    ensure!(
        !n.fft || cli.ab_initio_scf.initial_guess != Some(RhfInitialGuess::CoreHamiltonian),
        "FFT currently requires native atomic occupations; use --scf-guess sad"
    );
    #[cfg(not(all(feature = "nao-fftw", target_os = "linux")))]
    ensure!(!n.fft, "FFT Hartree requires a Linux build with --features nao-fftw and an installed FFTW3 runtime");
    ensure!(
        n.auxiliary_cut.is_finite() && n.auxiliary_cut > 0.0 && n.auxiliary_cut < 1.0,
        "--nao-aux-cut must be finite and between zero and one"
    );
    ensure!(cli.method == MethodChoice::Rks
        && (cli.functional.as_deref().is_some_and(|f| f.eq_ignore_ascii_case("pbe")) || pbe0)
        && cli.multiplicity == 1 && cli.spin == SpinPol::Rhf
        && cli.two_electron == TwoElectronChoice::Exact
        && cli.eri_engine.is_none() && cli.basis.is_none() && cli.basis_by_atom.is_none()
        && cli.calculation_request().tasks.iter().all(|t| *t == CalculationTask::Energy
            || (n.fft && *t == CalculationTask::Gradient))
        && !cli.casci && !cli.stda && !cli.stddft && !cli.exact_response.enabled
        && cli.dispersion.is_none() && cli.gcp.is_none() && cli.point_charge_file.is_none()
        && !cli.grid_explicit,
        "NAO CLI supports closed-shell PBE energy/FFT gradients and opt-in PBE0 FFT-J + RI-K energy; no Gaussian --basis/--grid, optimization/MD/Hessian, response, corrections, or embedding");
    if let Some(guess) = cli.ab_initio_scf.initial_guess {
        ensure!(
            matches!(
                guess,
                RhfInitialGuess::CoreHamiltonian | RhfInitialGuess::SuperpositionAtomicDensity
            ),
            "NAO supports only --scf-guess sad or core"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn parse(extra: &[&str]) -> Result<Cli> {
        let mut args = vec![
            "--xyz",
            "molecule.xyz",
            "--method",
            "rks",
            "--xc",
            "pbe",
            "--nao-species-dir",
            "/private/species",
            "--energy",
        ];
        args.extend_from_slice(extra);
        Cli::parse(args.into_iter().map(str::to_owned).collect())
    }
    #[test]
    fn nao_cli_accepts_pbe_and_both_ri_modes() {
        assert!(!parse(&[]).unwrap().nao.local_ri);
        assert!(parse(&["--nao-ri", "local"]).unwrap().nao.local_ri);
        assert!(parse(&["--nao-ri", "global-sbt"]).unwrap().nao.sbt_metric);
    }
    #[test]
    fn nao_cli_rejects_unsupported_or_ambiguous_requests() {
        for args in [
            vec!["--gradient"],
            vec!["--basis", "def2-svp"],
            vec!["--xc", "pbe0"],
            vec!["--two-electron", "rijk"],
            vec!["--nao-ri", "bogus"],
            vec!["--nao-aux-cut", "NaN"],
            vec!["--nao-radial", "0"],
            vec!["--scf-guess", "minao"],
            vec!["--nao-hartree", "fft", "--nao-ri", "local"],
            vec!["--nao-hartree", "fft", "--nao-aux-extra", "g"],
            vec!["--nao-fft-spacing", "NaN"],
            vec!["--nao-fft-padding", "0.9"],
            vec!["--nao-fft-origin", "unknown"],
            vec!["--nao-fft-origin", "centroid"],
            vec!["--nao-fft-assignment", "unknown"],
            vec!["--nao-fft-assignment", "hermite"],
        ] {
            assert!(parse(&args).is_err(), "accepted {args:?}");
        }
    }
    #[test]
    fn nao_cli_fft_availability_matches_build_feature() {
        assert_eq!(
            parse(&[
                "--nao-hartree",
                "fft",
                "--nao-fft-origin",
                "centroid",
                "--nao-fft-assignment",
                "hermite",
                "--gradient"
            ])
            .is_ok(),
            cfg!(all(feature = "nao-fftw", target_os = "linux"))
        );
        assert_eq!(
            parse(&["--nao-hartree", "fft"]).is_ok(),
            cfg!(all(feature = "nao-fftw", target_os = "linux"))
        );
        assert_eq!(
            parse(&["--nao-hartree", "fft", "--gradient"]).is_ok(),
            cfg!(all(feature = "nao-fftw", target_os = "linux"))
        );
        assert_eq!(
            parse(&[
                "--nao-hartree",
                "fft",
                "--nao-fft-origin",
                "centroid",
                "--gradient"
            ])
            .is_ok(),
            cfg!(all(feature = "nao-fftw", target_os = "linux"))
        );
        for task in ["--opt", "--hessian", "--freq"] {
            assert!(parse(&["--nao-hartree", "fft", task]).is_err());
        }
    }

    #[test]
    fn nao_cli_pbe0_requires_explicit_fft_ri_exchange_and_rejects_gradients() {
        let flags = ["--xc", "pbe0", "--nao-hartree", "fft", "--nao-exchange", "ri-v"];
        assert_eq!(parse(&flags).is_ok(), cfg!(all(feature = "nao-fftw", target_os = "linux")));
        let mut gradient = flags.to_vec();
        gradient.push("--gradient");
        assert!(parse(&gradient).is_err());
        assert!(parse(&["--nao-hartree", "fft", "--nao-exchange", "ri-v"]).is_err());
        assert!(parse(&["--xc", "pbe0", "--nao-exchange", "ri-v"]).is_err());
        assert!(parse(&["--xc", "pbe0", "--nao-hartree", "fft"]).is_err());
    }
}

#[cfg(not(feature = "libxc"))]
pub(crate) fn run(_cli: &Cli) -> Result<()> {
    bail!("NAO CLI PBE requires the libxc feature, as does the Gaussian PBE reference")
}

#[cfg(feature = "libxc")]
pub(crate) fn run(cli: &Cli) -> Result<()> {
    use std::{collections::BTreeMap, sync::Arc, time::Instant};
    use anyhow::Context;
    use rayon::prelude::*;
    use behemoth::integrals::nao_engine::auxiliary::{generate_species_auxiliary, AuxiliaryOptions};
    use behemoth::integrals::nao_engine::auxiliary_basis::MolecularAuxiliary;
    use behemoth::integrals::nao_engine::generation::{
        confinement::Confinement, minimal_basis::GenerationOptions, species_recipe::read_species_file,
        tier_basis::tier_species_basis,
    };
    use behemoth::integrals::nao_engine::grid::molecular_grid::NaoGridOptions;
    use behemoth::integrals::nao_engine::scf::{AtomicOccupations, NaoInitialGuess, NaoRhfOptions};
    use behemoth::integrals::nao_engine::scf_dft::restricted_kohn_sham_nao_with_ri;
    use behemoth::integrals::nao_engine::xc::GgaModel;
    use behemoth::integrals::nao_engine::{NaoBasis, NaoGrid, NaoTolerances};
    use behemoth::molecule::Molecule;
    use behemoth::correlation::dft::functionals::{LibxcGgaPair, LibxcHybridGga};
    use behemoth::integrals::nao_engine::xc::NaoXcModel;
    let cfg = &cli.nao;
    let need_gradient = cli
        .calculation_request()
        .requests(CalculationTask::Gradient);
    let dir = cfg
        .species_dir
        .as_ref()
        .context("missing species directory")?;
    let molecule = Molecule::try_new(&crate::advanced::cli_xyz_text(cli)?)?
        .charge(cli.charge)
        .multi(1);
    let centers: Vec<_> = molecule.atom.iter().map(|a| a.coord).collect();
    let numbers: Vec<_> = molecule.atom.iter().map(|a| u32::from(a.nproton)).collect();
    let nuclei: Vec<_> = molecule
        .atom
        .iter()
        .map(|a| (a.coord, f64::from(a.nproton)))
        .collect();
    let electrons = numbers.iter().sum::<u32>() as isize - cli.charge;
    ensure!(
        electrons > 0 && electrons % 2 == 0,
        "NAO RKS requires a positive even electron count"
    );
    println!("NAO {}: private species recipes with Behemoth-generated radials (not identical FHI-aims orbitals)", if cfg.ri_exchange { "PBE0" } else { "PBE" });
    if cfg.ri_exchange {
        println!("NAO exchange backend: FFT-J + RI-K (global RI-V fitted exact exchange, 25%; energy only; K is NOT FFT pair exchange)");
    }
    println!(
        "NAO Coulomb backend: {}",
        if cfg.fft {
            "isolated FFT Poisson"
        } else if cfg.local_ri {
            "RI-LVL"
        } else if cfg.sbt_metric {
            "global RI-V with two-centre metric"
        } else {
            "global RI-V"
        }
    );
    let mut orbital_species = Vec::new();
    let mut auxiliary_species = Vec::new();
    let mut occupations = Vec::new();
    let mut species_files = BTreeMap::new();
    for atom in &molecule.atom {
        let z = u32::from(atom.nproton);
        species_files
            .entry(z)
            .or_insert_with(|| dir.join(format!("{z:02}_{}_default", atom.element)));
    }
    let species_files: Vec<_> = species_files.into_iter().collect();
    let generate = |(z, path): &(u32, PathBuf)| -> Result<_> {
        // Each element owns its atomic SCF, radial tables and recipe data.
        let mut recipes = read_species_file(path)?;
        ensure!(
            recipes.len() == 1 && recipes[0].atomic_number == *z,
            "expected exactly one matching species in {}",
            path.display()
        );
        let recipe = recipes.remove(0);
        let (inner_radius, cutoff_radius) = recipe
            .confinement_radii()
            .context("recipe has no cut_pot")?;
        let mut options = GenerationOptions {
            confinement: Confinement::SmoothWall {
                inner_radius,
                cutoff_radius,
                strength: 20.0,
            },
            ..GenerationOptions::for_element(*z)
        };
        // Preserve other NAO/RI routes. Nested independent shell solves can
        // fill workers freed by shorter element-generation jobs in FFT runs.
        options.scf.parallel_shells = cfg.fft;
        let generated = tier_species_basis(*z, &options, &recipe.hydrogenic)?;
        ensure!(
            generated.converged,
            "atomic basis generation did not converge for Z={z}"
        );
        Ok((*z, path.clone(), options, generated))
    };
    let start = Instant::now();
    let generated_species = if cfg.fft && rayon::current_num_threads() > 1 {
        // Cap BLAS once on the caller, never from competing atomic workers.
        let _blas = behemoth::numeric::blas_threads::SingleThreadedBlas::acquire();
        species_files
            .par_iter()
            .map(generate)
            .collect::<Result<Vec<_>>>()?
    } else {
        species_files
            .iter()
            .map(generate)
            .collect::<Result<Vec<_>>>()?
    };
    // This is elapsed wall time, not a sum of concurrent atomic timings.
    let generation_seconds = start.elapsed().as_secs_f64();
    let mut auxiliary_seconds = 0.0;
    let mut cache = BTreeMap::new();
    for (z, path, options, generated) in generated_species {
        let start = Instant::now();
        let generator = if cfg.auxiliary_extra.is_empty() {
            None
        } else {
            Some(behemoth::integrals::nao_engine::generation::auxiliary_enrichment::enriched_auxiliary_generator(
                    &generated.basis, &options, &cfg.auxiliary_extra, cfg.auxiliary_z)?)
        };
        let aux = Arc::new(generate_species_auxiliary(
            generator.as_ref().unwrap_or(&generated.basis),
            &AuxiliaryOptions {
                local_relative_cut: cfg.auxiliary_cut,
                ..Default::default()
            },
        )?);
        auxiliary_seconds += start.elapsed().as_secs_f64();
        println!(
            "NAO species Z={z}: {} AOs, {} auxiliaries; recipe {}",
            generated.basis.orbital_count(),
            aux.function_count(),
            path.display()
        );
        cache.insert(z, (generated, aux));
    }
    // Parallel completion order never changes molecular AO/occupation order.
    for atom in &molecule.atom {
        let z = u32::from(atom.nproton);
        let (generated, aux) = &cache[&z];
        occupations.extend(generated.occupations());
        orbital_species.push(Arc::clone(&generated.basis));
        auxiliary_species.push(Arc::clone(aux));
    }
    println!("NAO basis generation: {generation_seconds:.6}s");
    println!("NAO auxiliary generation: {auxiliary_seconds:.6}s");
    println!(
        "NAO auxiliary-only enrichment: {:?}, z={}",
        cfg.auxiliary_extra, cfg.auxiliary_z
    );
    let basis = NaoBasis::new(&centers, &orbital_species)?;
    let auxiliary = MolecularAuxiliary::new(&centers, &auxiliary_species)?;
    let start = Instant::now();
    let build_grid = if cfg.fft {
        NaoGrid::build_parallel_principal
    } else {
        NaoGrid::build
    };
    let grid = build_grid(
        &centers,
        &numbers,
        &NaoGridOptions {
            radial_shells: cfg.radial,
            angular_exactness: cfg.angular,
            batch_size: cfg.batch,
            tolerances: NaoTolerances::TIGHT,
            ..Default::default()
        }
        .covering(
            basis
                .shells()
                .iter()
                .map(|s| s.r_cut())
                .chain(auxiliary.placed().iter().map(|p| p.channel.r_cut())),
        ),
    )?;
    println!("NAO grid generation: {:.6}s", start.elapsed().as_secs_f64());
    if cfg.fft && std::env::var_os("BEHEMOTH_NAO_BATCH_AUDIT").is_some() {
        // Diagnostic-only CLI run: no SCF or acceptance timing. Use exactly
        // the generated species, support, quadrature and screening above.
        let audit = |name: &str, grid: &NaoGrid| {
            use behemoth::integrals::nao_engine::eval::evaluate_batch;
            let rows: Vec<_> = grid
                .batches()
                .par_iter()
                .map(|batch| {
                    let values = evaluate_batch(
                        &basis,
                        &grid.points()[batch.start..batch.end],
                        batch,
                        NaoTolerances::TIGHT.orbital_value,
                        true,
                    );
                    let packed = (0..values.orbital_count())
                        .filter(|&row| {
                            values.column(row).iter().any(|&v| v != 0.0)
                                || (0..3).any(|a| {
                                    values.gradient_column(a, row).iter().any(|&v| v != 0.0)
                                })
                        })
                        .count();
                    (batch.len(), values.orbital_count(), packed)
                })
                .collect();
            let screened_work: usize = rows.iter().map(|&(p, n, _)| p * n * n).sum();
            let packed_work: usize = rows.iter().map(|&(p, _, n)| p * n * n).sum();
            let packing: usize = rows.iter().map(|&(_, _, n)| n * n).sum();
            let doubles: usize = rows.iter().map(|&(p, _, n)| 4 * p * n).sum();
            let jobs: Vec<usize> = rows
                .chunks(64)
                .map(|chunk| chunk.iter().map(|&(p, _, n)| p * n * n).sum())
                .collect();
            let max_job = jobs.iter().copied().max().unwrap_or(0);
            println!("NAO batch audit {name}: screened_work {screened_work} packed_work {packed_work} packing {packing} doubles {doubles} jobs {} max_job {max_job}", jobs.len());
        };
        let ordinary = NaoGrid::build_parallel(
            &centers,
            &numbers,
            &NaoGridOptions {
                radial_shells: cfg.radial,
                angular_exactness: cfg.angular,
                batch_size: cfg.batch,
                tolerances: NaoTolerances::TIGHT,
                ..Default::default()
            }
            .covering(
                basis
                    .shells()
                    .iter()
                    .map(|s| s.r_cut())
                    .chain(auxiliary.placed().iter().map(|p| p.channel.r_cut())),
            ),
        )?;
        audit("cartesian", &ordinary);
        audit("principal", &grid);
        return Ok(());
    }
    println!(
        "NAO dimensions: {} AOs, {} auxiliaries, {} points, {} batches",
        basis.orbital_count(),
        auxiliary.function_count(),
        grid.points().len(),
        grid.batches().len()
    );
    println!("NAO controls: radial {} angular {} batch {} aux-cut {:.3e}; value/pair 1e-12, grid 1e-15, metric abs 1e-12 rel 1e-9",
        cfg.radial, cfg.angular, cfg.batch, cfg.auxiliary_cut);
    let mut options = NaoRhfOptions {
        atomic_occupations: Some(AtomicOccupations(occupations)),
        ..Default::default()
    };
    let scf = &mut options.scf;
    // Energy and gradient calls share SCF controls. For finite-difference
    // verification, pass identical explicit tolerances to both calls.
    crate::advanced::apply_ab_initio_scf_overrides(
        &cli.ab_initio_scf,
        &mut scf.max_iterations,
        &mut scf.energy_tolerance,
        &mut scf.density_tolerance,
        &mut scf.orbital_gradient_tolerance,
        &mut scf.density_damping,
        &mut scf.diis_subspace,
        &mut scf.accelerator,
    );
    if let Some(shift) = cli.ab_initio_scf.level_shift {
        scf.level_shift = shift;
    }
    if cli.ab_initio_scf.initial_guess == Some(RhfInitialGuess::CoreHamiltonian) {
        options.initial_guess = NaoInitialGuess::CoreHamiltonian;
        options.atomic_occupations = None;
    }
    // Use the same LibXC PBE pair as the Gaussian CLI, not the legacy native PBE.
    let model: Box<dyn NaoXcModel> = if cfg.ri_exchange {
        let functional = LibxcHybridGga::new("hyb_gga_xc_pbeh")?;
        let exchange_fraction = functional.exact_exchange_fraction();
        ensure!((exchange_fraction - 0.25).abs() < 1e-14, "Unexpected PBE0 exact-exchange fraction");
        Box::new(GgaModel { functional, exchange_fraction })
    } else {
        Box::new(GgaModel::pure(LibxcGgaPair::new("gga_x_pbe", "gga_c_pbe")?))
    };
    let result = if cfg.fft {
        #[cfg(all(feature = "nao-fftw", target_os = "linux"))]
        {
            use behemoth::integrals::nao_engine::{
                hartree::fft_hartree::{FftAssignment, FftHartreeOptions, FftMeshOrigin},
                scf_dft::{restricted_kohn_sham_nao_with_coulomb, NaoCoulombMethod},
            };
            restricted_kohn_sham_nao_with_coulomb(
                &basis,
                &auxiliary,
                &grid,
                &nuclei,
                electrons as usize,
                model.as_ref(),
                &options,
                {
                    let fft_options = FftHartreeOptions {
                        spacing: cfg.fft_spacing,
                        padding: cfg.fft_padding,
                        max_memory_mb: cli.max_memory_mb.unwrap_or(1024),
                        origin: if cfg.fft_centroid_origin {
                            FftMeshOrigin::Centroid
                        } else {
                            FftMeshOrigin::BoundingBox
                        },
                        assignment: if cfg.fft_hermite_assignment {
                            FftAssignment::Hermite
                        } else {
                            FftAssignment::Lagrange
                        },
                    };
                    if cfg.ri_exchange {
                        NaoCoulombMethod::FftWithRiExchange(fft_options)
                    } else if need_gradient {
                        NaoCoulombMethod::FftWithGradient(fft_options)
                    } else {
                        NaoCoulombMethod::Fft(fft_options)
                    }
                },
            )?
        }
        #[cfg(not(all(feature = "nao-fftw", target_os = "linux")))]
        {
            bail!("FFT Hartree requires a Linux build with --features nao-fftw and an installed FFTW3 runtime");
        }
    } else if cfg.sbt_metric {
        use behemoth::integrals::nao_engine::scf_dft::{
            restricted_kohn_sham_nao_with_coulomb, NaoCoulombMethod,
        };
        restricted_kohn_sham_nao_with_coulomb(
            &basis,
            &auxiliary,
            &grid,
            &nuclei,
            electrons as usize,
            model.as_ref(),
            &options,
            NaoCoulombMethod::GlobalRiSbtMetric,
        )?
    } else {
        restricted_kohn_sham_nao_with_ri(
            &basis,
            &auxiliary,
            &grid,
            &nuclei,
            electrons as usize,
            model.as_ref(),
            &options,
            cfg.local_ri,
        )?
    };
    println!("NAO final energy: {:.12} Eh", result.total_energy);
    println!("NAO SCF iterations: {}", result.iterations);
    println!("NAO retained auxiliary rank: {}", result.auxiliary_rank);
    println!(
        "NAO integrated electrons: {:.12} (target {electrons})",
        result.integrated_electrons
    );
    if need_gradient {
        use behemoth::integrals::nao_engine::rks_gradient::restricted_kohn_sham_gradient_nao;
        let start = Instant::now();
        let gradient = restricted_kohn_sham_gradient_nao(
            &basis, &auxiliary, &grid, &centers, &nuclei, &result, model.as_ref(), &options,
        )?;
        println!(
            "NAO gradient assembly: {:.6}s",
            start.elapsed().as_secs_f64()
        );
        println!("NAO FFT-Poisson nuclear gradient (dE/dR; forces are -dE/dR)");
        println!("Units: Hartree/bohr");
        for (atom, row) in gradient.rows().into_iter().enumerate() {
            println!(
                "  atom {:>4}   {:>18.12}  {:>18.12}  {:>18.12}",
                atom + 1,
                row[0],
                row[1],
                row[2]
            );
        }
        println!("NAO gradient limitation: piecewise analytic on the current FFT mesh; mesh-size and interpolation-cell changes need displaced-energy checks. Optimization/MD are not enabled.");
    }
    Ok(())
}
