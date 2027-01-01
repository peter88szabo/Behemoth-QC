//! High-spin single-configuration restricted open-shell Hartree--Fock.
//!
//! The SCF density retains one common spatial-orbital set partitioned into
//! closed, open, and virtual spaces. The effective Fock has Roothaan's
//! stationary off-diagonal blocks and uses the charge-spin average on the
//! nonunique diagonal blocks. This produces a spin-pure high-spin determinant.

use std::time::Instant;

use anyhow::{bail, Context, Result};
use ndarray::Array2;

use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::lowdin_gendiag::{diag_in_orthonormal_basis_with_linalg, lowdin_orthogonalizer};
use crate::molecule::Molecule;
use crate::numeric::linalg::{orthonormal_commutator_error_array2, Backend, LinAlg};
use crate::solver::restricted_scf::{vector_rms, ScfConvergenceAccelerator};
use crate::utils::calculation_output::{
    print_major_section, print_molecular_integral_timings, print_scf_converged_banner,
    MolecularIntegralTimings,
};

use super::super::matrices::nuclear_repulsion_energy;
use crate::solver::direct_minimisation::{
    RESCUE_HANDBACK,
    minimise_over_coupled_rotations, print_fallback_banner, print_fallback_outcome,
    restricted_open_shell_blocks, DirectMinimisationOptions,
};
use super::super::options::{
    HartreeFockTwoElectronMode, RhfBasisRepresentation, RhfInitialGuess, RhfOptions,
};
use super::super::result::RhfResult;
use crate::solver::fock_build_report::RijkInDirect;
use super::direct_scf_start::{fock_build, print_rijk_start, rijk_start_basis, rijk_start_options};
use super::open_shell_eri_storage::{OpenShellEriStorage, UhfOrbitalsForExchange};
use super::scf_initialization::{
    build_spin_resolved_initial_density, natural_orbitals, restart_from_common_orbitals,
    restart_from_spin_orbitals, split_total_density, SpinResolvedRestart,
};
use super::uhf::{
    one_spin_density, open_shell_occupations, spin_squared, uhf_electronic_energy, UhfResult,
};
/// One high-spin ROHF SCF update.
#[derive(Debug, Clone)]
pub struct RohfIteration {
    pub iteration: usize,
    pub electronic_energy: f64,
    pub total_energy: f64,
    pub energy_change: f64,
    pub density_rms: f64,
    pub commutator_rms: f64,
}

/// Converged high-spin ROHF determinant.
///
/// The returned orbitals are common alpha/beta spatial orbitals. The alpha
/// occupation contains the closed and open spaces, while beta occupies only
/// the closed space.
#[derive(Debug, Clone)]
pub struct RohfResult {
    /// External operator snapshot used during SCF; its electronic energy is
    /// already in `electronic_energy`, and its nuclear energy in `nuclear_repulsion_energy`.
    pub embedding: Option<crate::embedding::PreparedGaussianEmbedding>,
    pub basis_representation: RhfBasisRepresentation,
    pub two_electron_mode: HartreeFockTwoElectronMode,
    pub converged: bool,
    pub total_energy: f64,
    pub electronic_energy: f64,
    pub nuclear_repulsion_energy: f64,
    pub closed_orbitals: usize,
    pub open_orbitals: usize,
    pub alpha_electrons: usize,
    pub beta_electrons: usize,
    pub molecular_orbitals: Array2<f64>,
    pub alpha_density: Array2<f64>,
    pub beta_density: Array2<f64>,
    pub density: Array2<f64>,
    pub alpha_fock: Array2<f64>,
    pub beta_fock: Array2<f64>,
    pub effective_fock: Array2<f64>,
    pub core_hamiltonian: Array2<f64>,
    pub overlap: Array2<f64>,
    pub spin_squared: f64,
    pub target_spin_squared: f64,
    pub iterations: usize,
    pub one_electron_integral_seconds: f64,
    pub ao_eri_build_seconds: f64,
    pub scf_seconds: f64,
    pub fock_build_seconds: f64,
    pub wall_time_seconds: f64,
    pub history: Vec<RohfIteration>,
}

pub fn restricted_open_shell_hartree_fock(
    molecule: &mut Molecule,
    options: &RhfOptions,
) -> Result<RohfResult> {
    restricted_open_shell_hartree_fock_with_restart(molecule, options, None)
}

/// Internal ROHF entry point accepting spin-resolved restart data.
fn restricted_open_shell_hartree_fock_with_restart(
    molecule: &mut Molecule,
    options: &RhfOptions,
    restart: Option<SpinResolvedRestart>,
) -> Result<RohfResult> {
    let started = Instant::now();
    options.validate()?;
    if options.kalman_diis.is_some() {
        bail!("Kalman DIIS currently supports closed-shell RHF, not ROHF");
    }
    let electrons = molecule.electron_count()?;
    let (alpha_electrons, beta_electrons) = open_shell_occupations(electrons, molecule.multi)?;
    let closed_orbitals = beta_electrons;
    let open_orbitals = alpha_electrons - beta_electrons;
    if open_orbitals == 0 {
        bail!("ROHF requires an open-shell multiplicity; use closed-shell RHF for singlets");
    }

    molecule.flatten_atom_orbital_info_for_hamiltonian();
    let cartesian_aos = molecule.ao_data_flat.len();
    if cartesian_aos == 0 {
        bail!("ROHF requires a molecular basis, but the molecule has no atomic orbitals");
    }
    let spherical_basis = matches!(
        options.basis_representation,
        RhfBasisRepresentation::Spherical
    )
    .then(|| MolecularSphericalBasis::new(molecule));
    let number_of_aos = spherical_basis
        .as_ref()
        .map(MolecularSphericalBasis::spherical_count)
        .unwrap_or(cartesian_aos);
    if alpha_electrons > number_of_aos {
        bail!("ROHF occupation exceeds the number of molecular basis functions");
    }

    let one_start = Instant::now();
    let overlap_start = Instant::now();
    let cartesian_overlap = molecule.build_overlap_matrix();
    let overlap_seconds = overlap_start.elapsed().as_secs_f64();
    let kinetic_start = Instant::now();
    let cartesian_kinetic = molecule.build_kinetic_matrix();
    let kinetic_seconds = kinetic_start.elapsed().as_secs_f64();
    let nuclear_attraction_start = Instant::now();
    let cartesian_nuclear_attraction = molecule.build_nuclear_attraction_matrix();
    let nuclear_attraction_seconds = nuclear_attraction_start.elapsed().as_secs_f64();
    let cartesian_h = &cartesian_kinetic + &cartesian_nuclear_attraction;
    let basis_transformation_start = Instant::now();
    let (overlap, mut core_hamiltonian) = if let Some(basis) = &spherical_basis {
        (
            basis.transform_operator(&cartesian_overlap)?,
            basis.transform_operator(&cartesian_h)?,
        )
    } else {
        (cartesian_overlap.clone(), cartesian_h.clone())
    };
    let embedding = crate::embedding::prepare_scf(
        molecule,
        options.basis_representation,
        &mut core_hamiltonian,
    )?;
    let basis_transformation_seconds = basis_transformation_start.elapsed().as_secs_f64();
    let one_electron_integral_seconds = one_start.elapsed().as_secs_f64();

    let eri_start = Instant::now();
    let mut eri_storage =
        OpenShellEriStorage::prepare(molecule, options, spherical_basis.as_ref(), number_of_aos)?;
    let ao_eri_build_seconds = eri_start.elapsed().as_secs_f64();
    if options.verbosity > 0 {
        let eri_label = match options.two_electron_mode {
            HartreeFockTwoElectronMode::Exact => "Two-electron AO integral setup",
            HartreeFockTwoElectronMode::Rijk(_) => "RI-JK provider setup",
        };
        print_molecular_integral_timings(MolecularIntegralTimings {
            overlap_seconds,
            kinetic_seconds,
            nuclear_attraction_seconds,
            basis_transformation_seconds,
            eri_label,
            eri_seconds: ao_eri_build_seconds,
        });
    }

    let linalg = LinAlg::new(Backend::Auto)
        .context("failed to initialize the linear algebra backend for ROHF")?;
    let orthogonalizer = lowdin_orthogonalizer(&overlap, options.overlap_eigenvalue_floor)
        .context("failed to construct the ROHF Lowdin orthogonalizer")?;
    // A direct run starts from the converged RI-JK density (see
    // `direct_scf_start`), which leaves only a few expensive direct builds.
    let mut restart_label = "spin-resolved restart".to_string();
    let mut rijk_role = RijkInDirect::Off;
    let restart = match rijk_start_options(molecule, options, number_of_aos, restart.is_some()) {
        Some(start_options) => {
            let started = Instant::now();
            match restricted_open_shell_hartree_fock_with_restart(molecule, &start_options, None) {
                Ok(start) => {
                    rijk_role = RijkInDirect::InitialDensity;
                    print_rijk_start(
                        options,
                        &start_options,
                        started,
                        Ok((start.iterations, start.total_energy)),
                    );
                    restart_label = format!(
                        "converged RI-JK density ({})",
                        rijk_start_basis(&start_options)
                    );
                    Some(restart_from_common_orbitals(
                        options.basis_representation,
                        &start.molecular_orbitals,
                        alpha_electrons,
                        beta_electrons,
                    )?)
                }
                Err(error) => {
                    print_rijk_start(options, &start_options, started, Err(&error));
                    None
                }
            }
        }
        None => restart,
    };
    let (mut orbitals, guess_label) = if let Some(restart) = restart {
        restart.validate_for(
            options.basis_representation,
            &overlap,
            alpha_electrons,
            beta_electrons,
        )?;
        let total = &restart.alpha_density + &restart.beta_density;
        (
            natural_orbitals(&linalg, &total, &overlap, &orthogonalizer)?,
            restart_label,
        )
    } else {
        let (natural, label, densities) = rohf_initial_orbitals(
            molecule,
            options,
            RohfGuessFrame {
                linalg: &linalg,
                cartesian_overlap: &cartesian_overlap,
                cartesian_h: &cartesian_h,
                overlap: &overlap,
                core_hamiltonian: &core_hamiltonian,
                orthogonalizer: &orthogonalizer,
                spherical_basis: spherical_basis.as_ref(),
                alpha_electrons,
                beta_electrons,
            },
        )?;
        match densities {
            // A guess density starts like RHF: one Fock build from it, and
            // the eigenvectors of the charge-spin-averaged Fock in energy
            // order. The natural orbitals of a SAD density order degenerate
            // shells (OH's two pi) arbitrarily, and the converged state then
            // flips between nearby geometries; the Fock spectrum, which holds
            // any field or embedding, does not.
            Some((alpha_guess, beta_guess)) => {
                let (alpha_fock, beta_fock) = eri_storage.build_focks(
                    molecule,
                    &core_hamiltonian,
                    &cartesian_h,
                    spherical_basis.as_ref(),
                    &alpha_guess,
                    &beta_guess,
                    Some(UhfOrbitalsForExchange {
                        alpha: &natural,
                        beta: &natural,
                        alpha_electrons,
                        beta_electrons,
                    }),
                )?;
                let average = (&alpha_fock + &beta_fock) * 0.5;
                let (_, orbitals) =
                    diag_in_orthonormal_basis_with_linalg(&linalg, &average, &orthogonalizer, 1)?;
                (orbitals, format!("{label} (first Fock)"))
            }
            None => (natural, label),
        }
    };
    let nuclear_repulsion = nuclear_repulsion_energy(molecule)?
        + embedding.as_ref().map_or(0.0, |field| field.nuclear_energy());
    let mut previous = None;
    let mut history = Vec::with_capacity(options.max_iterations);
    let mut fock_build_seconds = 0.0;
    let mut carried_focks: Option<(Array2<f64>, Array2<f64>)> = None;
    let shared_scf_options = options.restricted_scf_options();
    let mut accelerator = ScfConvergenceAccelerator::new(number_of_aos, &shared_scf_options)?;

    if options.verbosity > 0 {
        print_major_section("ROHF self-consistent-field calculation");
        println!("Closed orbitals:         {closed_orbitals}");
        println!("Open orbitals:           {open_orbitals}");
        println!("AO functions:            {number_of_aos}");
        println!("Fock matrix dimension:   {number_of_aos} x {number_of_aos}");
        fock_build(options, eri_storage.direct_build_counts().is_some(), rijk_role).print();
        println!("Initial guess:           {guess_label}");
        println!("Fermi smearing:          disabled (integer occupations)");
        println!(
            "Convergence tolerance:   {:.3e} Eh, {:.3e} RMS density",
            options.energy_tolerance, options.density_tolerance
        );
        println!("------------------------------------------------------------------------------------------------------------");
        println!(
            " Iter     Total Energy (Eh)      Delta E (Eh)       RMS Delta P      RMS Commutator"
        );
        println!("------------------------------------------------------------------------------------------------------------");
    }

    for iteration in 1..=options.max_iterations {
        let alpha_density = one_spin_density(&orbitals, alpha_electrons)?;
        let beta_density = one_spin_density(&orbitals, beta_electrons)?;
        // The Focks built for the previous output density are exactly the
        // input Focks required by this cycle. Carrying them forward removes
        // one complete open-shell contraction from every iteration after one.
        let (alpha_fock, beta_fock) = if let Some(focks) = carried_focks.take() {
            focks
        } else {
            let fock_start = Instant::now();
            let focks = eri_storage.build_focks(
                molecule,
                &core_hamiltonian,
                &cartesian_h,
                spherical_basis.as_ref(),
                &alpha_density,
                &beta_density,
                Some(UhfOrbitalsForExchange {
                    alpha: &orbitals,
                    beta: &orbitals,
                    alpha_electrons,
                    beta_electrons,
                }),
            )?;
            fock_build_seconds += fock_start.elapsed().as_secs_f64();
            focks
        };
        let raw_effective = build_roothaan_effective_fock(
            &orbitals,
            &overlap,
            &alpha_fock,
            &beta_fock,
            closed_orbitals,
            open_orbitals,
        )?;
        // Effective-Fock DIIS uses the spin-summed density commutator. Its
        // closed-open, closed-virtual, and open-virtual blocks are precisely
        // the independent ROHF orbital-stationarity conditions. Keeping the
        // history in the fixed AO basis also avoids any dependence on rotations
        // among degenerate orbitals inside an occupied subspace.
        let total_density = &alpha_density + &beta_density;
        let commutator = orthonormal_commutator_error_array2(
            &linalg,
            &raw_effective,
            &total_density,
            &overlap,
            &orthogonalizer,
        )?;
        let diagonal_fock = accelerator.matrix_for_diagonalization(
            iteration,
            &raw_effective,
            commutator,
            &shared_scf_options,
        )?;
        let residual =
            rohf_stationarity_error(&orbitals, &alpha_fock, &beta_fock, closed_orbitals, open_orbitals);
        let diagonal_fock = if options.level_shift > 0.0
            && vector_rms(&residual) > options.level_shift_removal_threshold
        {
            diagonal_fock
                + rohf_level_shift(
                    &orbitals,
                    &overlap,
                    closed_orbitals,
                    open_orbitals,
                    options.level_shift,
                )
        } else {
            diagonal_fock
        };
        let (roothaan_energies, raw_next_orbitals) =
            diag_in_orthonormal_basis_with_linalg(&linalg, &diagonal_fock, &orthogonalizer, 1)
                .with_context(|| {
                    format!("failed to diagonalize ROHF Fock at iteration {iteration}")
                })?;
        let next_orbitals = if options.use_open_shell_root_following {
            occupy_rohf_orbitals(
                &orbitals,
                &raw_next_orbitals,
                roothaan_energies
                    .as_slice()
                    .context("ROHF eigenvalue array is not contiguous")?,
                &alpha_fock,
                &overlap,
                closed_orbitals,
                open_orbitals,
            )?
        } else {
            raw_next_orbitals
        };
        let next_alpha = one_spin_density(&next_orbitals, alpha_electrons)?;
        let next_beta = one_spin_density(&next_orbitals, beta_electrons)?;
        let previous_density = &alpha_density + &beta_density;
        let updated_density = &next_alpha + &next_beta;
        let density_rms = density_rms(&previous_density, &updated_density);
        // An incremental direct build that meets the thresholds is repeated
        // as one complete build, so the converged energy and Focks never hold
        // accumulated increments; the thresholds are then tested again.
        let mut incremental_energy = None;
        let (
            next_alpha_fock,
            next_beta_fock,
            electronic,
            total,
            energy_change,
            next_effective,
            commutator_rms,
        ) = loop {
            let fock_start = Instant::now();
            let (next_alpha_fock, next_beta_fock) = eri_storage.build_focks(
                molecule,
                &core_hamiltonian,
                &cartesian_h,
                spherical_basis.as_ref(),
                &next_alpha,
                &next_beta,
                Some(UhfOrbitalsForExchange {
                    alpha: &next_orbitals,
                    beta: &next_orbitals,
                    alpha_electrons,
                    beta_electrons,
                }),
            )?;
            fock_build_seconds += fock_start.elapsed().as_secs_f64();
            let electronic = uhf_electronic_energy(
                &next_alpha,
                &next_beta,
                &core_hamiltonian,
                &next_alpha_fock,
                &next_beta_fock,
            )?;
            let total = electronic + nuclear_repulsion;
            let energy_change = previous
                .map(|value: f64| (total - value).abs())
                .unwrap_or(f64::INFINITY);
            let next_effective = build_roothaan_effective_fock(
                &next_orbitals,
                &overlap,
                &next_alpha_fock,
                &next_beta_fock,
                closed_orbitals,
                open_orbitals,
            )?;
            let residual = rohf_stationarity_error(
                &next_orbitals,
                &next_alpha_fock,
                &next_beta_fock,
                closed_orbitals,
                open_orbitals,
            );
            let commutator_rms = vector_rms(&residual);
            let converged = previous.is_some()
                && energy_change < options.energy_tolerance
                && (density_rms < options.density_tolerance
                    || commutator_rms < options.orbital_gradient_tolerance);
            if converged && eri_storage.last_build_was_incremental() {
                incremental_energy = Some(total);
                eri_storage.force_full_rebuild();
                continue;
            }
            if let (Some(incremental), true) = (incremental_energy, options.verbosity > 0) {
                super::print_complete_rebuild_check(total - incremental, converged);
            }
            break (
                next_alpha_fock,
                next_beta_fock,
                electronic,
                total,
                energy_change,
                next_effective,
                commutator_rms,
            );
        };
        let current = RohfIteration {
            iteration,
            electronic_energy: electronic,
            total_energy: total,
            energy_change,
            density_rms,
            commutator_rms,
        };
        if options.verbosity > 0 {
            let delta = if iteration == 1 {
                "-".to_string()
            } else {
                format!("{:.6e}", energy_change)
            };
            println!(
                "{:5}  {:>20.12}  {:>16}  {:>16.6e}  {:>19.6e}",
                iteration, total, delta, density_rms, commutator_rms
            );
        }
        history.push(current);
        let stationary = density_rms < options.density_tolerance
            || commutator_rms < options.orbital_gradient_tolerance;
        if previous.is_some() && energy_change < options.energy_tolerance && stationary {
            let spin_squared = spin_squared(
                &next_orbitals,
                alpha_electrons,
                &next_orbitals,
                beta_electrons,
                &overlap,
            )?;
            // Root following keeps each orbital's identity from the guess, so
            // inside a space the order is the guess's, not the energies'.
            // Diagonalizing the effective Fock within the closed, open and
            // virtual blocks leaves density and energy unchanged and puts the
            // core first, which frozen-core correlation methods rely on.
            let next_orbitals = canonicalize_within_rohf_spaces(
                &linalg,
                &next_orbitals,
                &next_effective,
                closed_orbitals,
                open_orbitals,
            )?;
            let wall_time_seconds = started.elapsed().as_secs_f64();
            let total_density = &next_alpha + &next_beta;
            let result = RohfResult {
                embedding,
                basis_representation: options.basis_representation,
                two_electron_mode: options.two_electron_mode.clone(),
                converged: true,
                total_energy: total,
                electronic_energy: electronic,
                nuclear_repulsion_energy: nuclear_repulsion,
                closed_orbitals,
                open_orbitals,
                alpha_electrons,
                beta_electrons,
                molecular_orbitals: next_orbitals,
                alpha_density: next_alpha,
                beta_density: next_beta,
                density: total_density,
                alpha_fock: next_alpha_fock,
                beta_fock: next_beta_fock,
                effective_fock: next_effective,
                core_hamiltonian,
                overlap,
                spin_squared,
                target_spin_squared: 0.25
                    * (molecule.multi - 1) as f64
                    * (molecule.multi + 1) as f64,
                iterations: iteration,
                one_electron_integral_seconds,
                ao_eri_build_seconds,
                scf_seconds: wall_time_seconds
                    - one_electron_integral_seconds
                    - ao_eri_build_seconds,
                fock_build_seconds,
                wall_time_seconds,
                history,
            };
            molecule.energy = total;
            if options.verbosity > 0 {
                print_rohf_final(&result);
                if let Some(state) = eri_storage.direct_build_counts() {
                    super::print_direct_build_counts(state);
                }
            }
            return Ok(result);
        }
        carried_focks = Some((next_alpha_fock, next_beta_fock));
        orbitals = next_orbitals;
        previous = Some(total);
    }
    let last = history.last().expect("ROHF SCF history is nonempty");
    let failure = format!(
        "ROHF did not converge in {} iterations: last delta E={:.6e}, RMS delta P={:.6e}",
        options.max_iterations, last.energy_change, last.density_rms
    );

    // DIIS gave up. Fall back to direct energy minimisation, starting from the
    // orbitals it reached.
    //
    // Restricted open shell is the *coupled* case of the same engine: one set
    // of spatial orbitals, so one rotation, but two spin populations with
    // different occupations and different Fock matrices, so two blocks. Their
    // gradients add, which reproduces the shell structure -- closed-virtual
    // gets -2(Fa + Fb), closed-open -2 Fb, open-virtual -2 Fa -- without any
    // shell case analysis being written down anywhere.
    //
    // The minimised orbitals are handed back as a restart guess rather than
    // used to assemble a result here, so exactly one place knows how a
    // RohfResult is put together. The retry runs with the fallback disabled,
    // which is what makes the recursion terminate.
    if options.scf_direct_minimisation_fallback {
        if options.verbosity > 0 {
            print_fallback_banner(&failure, 2);
        }
        let orbital_count = orbitals.ncols();
        let blocks =
            restricted_open_shell_blocks(orbital_count, closed_orbitals, open_orbitals);


        // At most two passes: an early handback, because DIIS finishes faster
        // than this does once the oscillation is behind it, and -- only if DIIS
        // still cannot -- a resumption from exactly where that stopped, run to
        // convergence so the retry after it has nothing left to fail at.
        let mut start = vec![orbitals.clone()];
        let mut handback = RESCUE_HANDBACK;
        loop {
            // The evaluator borrows the molecule; the SCF retry below needs it
            // mutably. Scoping it to the minimisation is what lets the two live
            // in one loop rather than in two copies of this block.
            let solution = {
            let mut evaluate = |coefficients: &[Array2<f64>]| -> Result<(f64, Vec<Array2<f64>>)> {
                let common = &coefficients[0];
                let alpha = one_spin_density(common, alpha_electrons)?;
                let beta = one_spin_density(common, beta_electrons)?;
                let (alpha_fock, beta_fock) = eri_storage.build_focks(
                    molecule,
                    &core_hamiltonian,
                    &cartesian_h,
                    spherical_basis.as_ref(),
                    &alpha,
                    &beta,
                    Some(UhfOrbitalsForExchange {
                        alpha: common,
                        beta: common,
                        alpha_electrons,
                        beta_electrons,
                    }),
                )?;
                let electronic = uhf_electronic_energy(
                    &alpha,
                    &beta,
                    &core_hamiltonian,
                    &alpha_fock,
                    &beta_fock,
                )?;
                Ok((electronic + nuclear_repulsion, vec![alpha_fock, beta_fock]))
            };
                minimise_over_coupled_rotations(
                    start,
                    &blocks,
                    &DirectMinimisationOptions {
                        verbosity: options.verbosity,
                        handback_threshold: handback,
                        ..DirectMinimisationOptions::default()
                    },
                    &mut evaluate,
                )?
            };
            if !solution.converged {
                bail!(
                    "{failure}; direct minimisation also failed: largest orbital gradient \
                     {:.3e} after {} iterations and {} energy evaluations",
                    solution.gradient_norm,
                    solution.iterations,
                    solution.energy_evaluations
                );
            }
            if options.verbosity > 0 {
                print_fallback_outcome(
                    solution.energy,
                    solution.gradient_norm,
                    solution.iterations,
                    solution.energy_evaluations,
                    solution.handed_back,
                );
            }
            let restart = restart_from_common_orbitals(
                options.basis_representation,
                &solution.orbitals[0],
                alpha_electrons,
                beta_electrons,
            )?;
            let mut retry = options.clone();
            retry.scf_direct_minimisation_fallback = false;
            // The guess is already the minimum, so the retry only has to polish
            // it onto the thresholds. It must not inherit a budget the original
            // run exhausted.
            retry.max_iterations = options.max_iterations.max(50);
            match restricted_open_shell_hartree_fock_with_restart(
                molecule,
                &retry,
                Some(restart),
            ) {
                Ok(result) => return Ok(result),
                Err(error) if solution.handed_back => {
                    if options.verbosity > 0 {
                        println!(
                            "   DIIS did not finish from the handed-back orbitals; \
                             resuming the minimisation to convergence"
                        );
                    }
                    let _ = error;
                    start = solution.orbitals;
                    handback = None;
                }
                Err(error) => return Err(error),
            }
        }
    }

    bail!("{failure}")
}

/// Prints the converged ROHF energy, spin diagnostic, residuals, and timings.
fn print_rohf_final(result: &RohfResult) {
    let final_iteration = result
        .history
        .last()
        .expect("a converged ROHF calculation has an iteration record");
    let spin_difference = result.spin_squared - result.target_spin_squared;
    let remaining_scf_seconds = (result.scf_seconds - result.fock_build_seconds).max(0.0);

    println!("------------------------------------------------------------------------------------------------------------");
    print_scf_converged_banner("ROHF", result.iterations);
    println!(
        "Final energy change:       {:12.5e} Hartree",
        final_iteration.energy_change
    );
    println!(
        "Final density RMS change:  {:12.5e}",
        final_iteration.density_rms
    );
    println!(
        "Final commutator RMS:      {:12.5e}",
        final_iteration.commutator_rms
    );
    println!();
    println!("Final ROHF energy");
    println!("--------------------------------------------------------------------------------");
    println!(
        "Electronic energy:   {:>20.10} Hartree",
        result.electronic_energy
    );
    println!(
        "Nuclear repulsion:   {:>20.10} Hartree",
        result.nuclear_repulsion_energy
    );
    println!("------------------------------------------------------");
    println!("SCF total energy:   {:>20.10} Hartree", result.total_energy);
    println!("======================================================");
    println!();
    println!("Spin diagnostics");
    println!("Actual <S^2>:       {:>20.10}", result.spin_squared);
    println!("Optimal <S^2>:      {:>20.10}", result.target_spin_squared);
    println!("Difference:         {:>+20.10}", spin_difference);
    println!("--------------------------------------------------------------------------------");
    println!();
    println!("Timings");
    println!("--------------------------------------------------------------------------------");
    println!(
        "One-electron integrals:       {:>10.3} s",
        result.one_electron_integral_seconds
    );
    println!(
        "AO ERI build:                 {:>10.3} s",
        result.ao_eri_build_seconds
    );
    println!(
        "Fock construction:            {:>10.3} s",
        result.fock_build_seconds
    );
    println!(
        "Remaining SCF work:           {:>10.3} s",
        remaining_scf_seconds
    );
    println!(
        "Complete SCF phase:           {:>10.3} s",
        result.scf_seconds
    );
    println!(
        "Whole ROHF:                   {:>10.3} s",
        result.wall_time_seconds
    );
    println!("--------------------------------------------------------------------------------");
    println!();
}

impl Molecule {
    /// Convenience method for the high-spin ROHF driver.
    pub fn hartree_fock_restricted_open_shell(
        &mut self,
        options: &RhfOptions,
    ) -> Result<RohfResult> {
        restricted_open_shell_hartree_fock(self, options)
    }

    /// Starts ROHF from spatial orbitals of a converged RHF calculation.
    pub fn hartree_fock_restricted_open_shell_from_rhf(
        &mut self,
        options: &RhfOptions,
        source: &RhfResult,
    ) -> Result<RohfResult> {
        let (alpha, beta) = open_shell_occupations(self.electron_count()?, self.multi)?;
        let restart = restart_from_common_orbitals(
            source.basis_representation,
            &source.molecular_orbitals,
            alpha,
            beta,
        )?;
        restricted_open_shell_hartree_fock_with_restart(self, options, Some(restart))
    }

    /// Restarts ROHF from common orbitals of a preceding ROHF calculation.
    pub fn hartree_fock_restricted_open_shell_from_rohf(
        &mut self,
        options: &RhfOptions,
        source: &RohfResult,
    ) -> Result<RohfResult> {
        let (alpha, beta) = open_shell_occupations(self.electron_count()?, self.multi)?;
        let restart = restart_from_common_orbitals(
            source.basis_representation,
            &source.molecular_orbitals,
            alpha,
            beta,
        )?;
        restricted_open_shell_hartree_fock_with_restart(self, options, Some(restart))
    }

    /// Starts ROHF from independent orbitals of a converged UHF calculation.
    pub fn hartree_fock_restricted_open_shell_from_uhf(
        &mut self,
        options: &RhfOptions,
        source: &UhfResult,
    ) -> Result<RohfResult> {
        let (alpha, beta) = open_shell_occupations(self.electron_count()?, self.multi)?;
        let restart = restart_from_spin_orbitals(
            source.basis_representation,
            &source.alpha_molecular_orbitals,
            &source.beta_molecular_orbitals,
            alpha,
            beta,
        )?;
        restricted_open_shell_hartree_fock_with_restart(self, options, Some(restart))
    }
}

/// Canonical ROHF orbitals: the effective Fock diagonalized separately in the
/// closed, open and virtual spaces, each space in ascending order.
///
/// Rotations inside a space change neither the density nor the energy, so this
/// is the conventional canonicalization (PySCF's, with the charge-spin average
/// on the diagonal blocks), not a change of the solution.
pub(crate) fn canonicalize_within_rohf_spaces(
    linalg: &LinAlg,
    orbitals: &Array2<f64>,
    effective_fock_ao: &Array2<f64>,
    closed: usize,
    open: usize,
) -> Result<Array2<f64>> {
    let n = orbitals.ncols();
    // The AO effective Fock is S C F_mo C^T S, so C^T F_ao C = F_mo for
    // S-orthonormal orbitals.
    let fock_mo = orbitals.t().dot(effective_fock_ao).dot(orbitals);
    let mut canonical = orbitals.clone();
    for range in [0..closed, closed..closed + open, closed + open..n] {
        if range.len() < 2 {
            continue;
        }
        let block = fock_mo.slice(ndarray::s![range.clone(), range.clone()]);
        let block = (&block + &block.t()) * 0.5;
        let (_, vectors) = linalg
            .eigh(&block)
            .context("failed to diagonalize an ROHF effective-Fock block")?;
        let rotated = orbitals.slice(ndarray::s![.., range.clone()]).dot(&vectors);
        canonical.slice_mut(ndarray::s![.., range]).assign(&rotated);
    }
    Ok(canonical)
}

/// Matrices of the target calculation that the ROHF guess is built against.
struct RohfGuessFrame<'a> {
    linalg: &'a LinAlg,
    cartesian_overlap: &'a Array2<f64>,
    cartesian_h: &'a Array2<f64>,
    overlap: &'a Array2<f64>,
    core_hamiltonian: &'a Array2<f64>,
    orthogonalizer: &'a Array2<f64>,
    spherical_basis: Option<&'a MolecularSphericalBasis>,
    alpha_electrons: usize,
    beta_electrons: usize,
}

/// Starting common orbitals of a standalone ROHF run, and the guess name.
///
/// Every guess except the core Hamiltonian is a pair of spin densities: the
/// supplied ones, the projected orbitals of the minus-one-electron cation, or
/// the atomic guess `options.initial_guess` (SAD, MINAO, Huckel, ...) built as
/// for UHF. The caller builds one Fock matrix from them and starts from its
/// eigenvectors; the natural orbitals returned here only supply the occupied
/// orbitals an RI exchange build needs for that first Fock.
///
/// Until 2026-11 ROHF ignored every guess and always started from the core
/// Hamiltonian; for HO2/aug-cc-pVQZ that converged to the 2A' state, 8 kcal/mol
/// above the 2A'' ground state.
/// Returns the starting orbitals (natural orbitals of the guess density, or
/// the core-Hamiltonian eigenvectors), the guess name, and the guess spin
/// densities when there are any.
#[allow(clippy::type_complexity)]
fn rohf_initial_orbitals(
    molecule: &mut Molecule,
    options: &RhfOptions,
    frame: RohfGuessFrame<'_>,
) -> Result<(Array2<f64>, String, Option<(Array2<f64>, Array2<f64>)>)> {
    let RohfGuessFrame {
        linalg,
        cartesian_overlap,
        cartesian_h,
        overlap,
        core_hamiltonian,
        orthogonalizer,
        spherical_basis,
        alpha_electrons,
        beta_electrons,
    } = frame;
    let n = overlap.nrows();
    let (alpha, beta, label) = if let (Some(alpha), Some(beta)) =
        (options.initial_alpha_density.as_ref(), options.initial_beta_density.as_ref())
    {
        if alpha.dim() != (n, n) || beta.dim() != (n, n) {
            bail!(
                "the supplied ROHF spin densities are {:?} and {:?} but the basis has {n} functions",
                alpha.dim(),
                beta.dim()
            );
        }
        (alpha.clone(), beta.clone(), "supplied spin densities".to_string())
    } else if let Some(total) = options.initial_density.as_ref() {
        if total.dim() != (n, n) {
            bail!("the supplied ROHF density is {:?} but the basis has {n} functions", total.dim());
        }
        let (alpha, beta) = split_total_density(total, overlap, alpha_electrons, beta_electrons)?;
        (alpha, beta, "supplied density".to_string())
    } else if options.minus_one_electron_guess {
        let (alpha, beta) = rohf_minus_one_electron_seed(molecule, options, overlap, spherical_basis, alpha_electrons, beta_electrons)?;
        (
            alpha,
            beta,
            format!("minus-one-electron cation ({}), projected", options.minus_one_electron_guess_basis),
        )
    } else if options.initial_guess == RhfInitialGuess::CoreHamiltonian {
        let (_, core_orbitals) =
            diag_in_orthonormal_basis_with_linalg(linalg, core_hamiltonian, orthogonalizer, 1)?;
        return Ok((core_orbitals, "core Hamiltonian (common orbitals)".to_string(), None));
    } else if let Some(basis) = spherical_basis {
        let cartesian_orthogonalizer =
            lowdin_orthogonalizer(cartesian_overlap, options.overlap_eigenvalue_floor)
                .context("failed to construct the Cartesian ROHF guess orthogonalizer")?;
        let (cartesian_alpha, cartesian_beta) = build_spin_resolved_initial_density(
            molecule,
            cartesian_overlap,
            cartesian_h,
            &cartesian_orthogonalizer,
            alpha_electrons,
            beta_electrons,
            options,
        )?;
        let projected = basis.project_initial_density(
            &(&cartesian_alpha + &cartesian_beta),
            overlap,
            alpha_electrons + beta_electrons,
        )?;
        let (alpha, beta) = split_total_density(&projected, overlap, alpha_electrons, beta_electrons)?;
        (alpha, beta, options.initial_guess.name().to_string())
    } else {
        let (alpha, beta) = build_spin_resolved_initial_density(
            molecule,
            overlap,
            core_hamiltonian,
            orthogonalizer,
            alpha_electrons,
            beta_electrons,
            options,
        )?;
        (alpha, beta, options.initial_guess.name().to_string())
    };
    let orbitals = natural_orbitals(linalg, &(&alpha + &beta), overlap, orthogonalizer)?;
    Ok((orbitals, label, Some((alpha, beta))))
}

/// Spin densities from the minus-one-electron cation, projected into the
/// target basis (see [`crate::solver::minus_one_electron_guess`]).
///
/// The cation of a doublet is a closed-shell singlet and runs as RHF; its LUMO
/// becomes the singly occupied orbital. A higher multiplicity gives an
/// open-shell cation, which runs as ROHF with the default atomic guess.
fn rohf_minus_one_electron_seed(
    molecule: &mut Molecule,
    options: &RhfOptions,
    overlap: &Array2<f64>,
    spherical_basis: Option<&MolecularSphericalBasis>,
    alpha_electrons: usize,
    beta_electrons: usize,
) -> Result<(Array2<f64>, Array2<f64>)> {
    use crate::solver::minus_one_electron_guess::{
        one_electron_removed, project_into_target_basis, spin_density, RemovedElectronOrbitals,
    };
    let mut cation = one_electron_removed(molecule, &options.minus_one_electron_guess_basis)?;
    let mut guess_options = options.clone();
    guess_options.minus_one_electron_guess = false;
    guess_options.initial_alpha_density = None;
    guess_options.initial_beta_density = None;
    guess_options.initial_density = None;
    guess_options.verbosity = options.verbosity.saturating_sub(1);
    guess_options.energy_tolerance = options.energy_tolerance.max(1.0e-8);
    guess_options.density_tolerance = options.density_tolerance.max(1.0e-6);
    if options.verbosity > 0 {
        println!(
            "Minus-1-electron guess:  {} on the cation (charge {}, multiplicity {}), basis {}",
            if cation.multi == 1 { "RHF" } else { "ROHF" },
            cation.charge,
            cation.multi,
            options.minus_one_electron_guess_basis
        );
    }
    let (alpha, beta, converged) = if cation.multi == 1 {
        let rhf = crate::hamiltonian::hartree_fock::restricted_hartree_fock(&mut cation, &guess_options)
            .context("the minus-one-electron guess calculation failed")?;
        (rhf.molecular_orbitals.clone(), rhf.molecular_orbitals, rhf.converged)
    } else {
        let rohf = restricted_open_shell_hartree_fock(&mut cation, &guess_options)
            .context("the minus-one-electron guess calculation failed")?;
        (rohf.molecular_orbitals.clone(), rohf.molecular_orbitals, rohf.converged)
    };
    if !converged {
        bail!(
            "the minus-one-electron guess calculation did not converge, so it cannot seed ROHF; \
             switch minus_1electron_guess off or choose another minus_1electron_guess_basis"
        );
    }
    let source = RemovedElectronOrbitals { molecule: cation, alpha, beta };
    let (alpha, beta) = project_into_target_basis(
        &source,
        molecule,
        overlap,
        spherical_basis,
        alpha_electrons,
        beta_electrons,
        options.overlap_eigenvalue_floor,
    )?;
    Ok((spin_density(&alpha), spin_density(&beta)))
}

/// Creates the Hermitian high-spin ROHF effective Fock in the AO basis.
///
/// Its c-o block is beta Fock, o-v block is alpha Fock, and c-v block is the
/// charge-spin average. These are precisely the Roothaan stationary blocks;
/// the same average is used inside c, o, and v where the effective Fock is
/// not unique.
pub(crate) fn build_roothaan_effective_fock(
    orbitals: &Array2<f64>,
    overlap: &Array2<f64>,
    alpha_fock: &Array2<f64>,
    beta_fock: &Array2<f64>,
    closed: usize,
    open: usize,
) -> Result<Array2<f64>> {
    let n = orbitals.ncols();
    if closed + open > n
        || alpha_fock.dim() != (n, n)
        || beta_fock.dim() != (n, n)
        || overlap.dim() != (n, n)
    {
        bail!("ROHF effective Fock matrices have inconsistent dimensions");
    }
    let alpha_mo = orbitals.t().dot(alpha_fock).dot(orbitals);
    let beta_mo = orbitals.t().dot(beta_fock).dot(orbitals);
    let average = (&alpha_mo + &beta_mo) * 0.5;
    let mut effective_mo = average.clone();
    for p in 0..n {
        for q in 0..n {
            let p_closed = p < closed;
            let q_closed = q < closed;
            let p_open = p >= closed && p < closed + open;
            let q_open = q >= closed && q < closed + open;
            effective_mo[(p, q)] = if (p_closed && q_open) || (p_open && q_closed) {
                beta_mo[(p, q)]
            } else if (p_open && q >= closed + open) || (p >= closed + open && q_open) {
                alpha_mo[(p, q)]
            } else {
                average[(p, q)]
            };
        }
    }
    Ok(overlap
        .dot(orbitals)
        .dot(&effective_mo)
        .dot(&orbitals.t())
        .dot(overlap))
}

/// Starting point of a common-orbital SCF run by another driver (ROKS): guess
/// orbitals, spin densities of the guess if it has any, its name, and a result
/// that holds the one-electron matrices and no SCF data yet.
#[allow(clippy::type_complexity)]
pub(crate) fn common_orbital_start(
    molecule: &mut Molecule,
    options: &RhfOptions,
) -> Result<(RohfResult, Option<[Array2<f64>; 2]>, String)> {
    let electrons = molecule.electron_count()?;
    let (alpha_electrons, beta_electrons) = open_shell_occupations(electrons, molecule.multi)?;
    if alpha_electrons == beta_electrons {
        bail!("a high-spin open-shell reference requires unpaired electrons");
    }
    molecule.flatten_atom_orbital_info_for_hamiltonian();
    let spherical_basis = (options.basis_representation == RhfBasisRepresentation::Spherical)
        .then(|| MolecularSphericalBasis::new(molecule));
    let cartesian_overlap = molecule.build_overlap_matrix();
    let cartesian_h = &molecule.build_kinetic_matrix() + &molecule.build_nuclear_attraction_matrix();
    let (overlap, mut core_hamiltonian) = match &spherical_basis {
        Some(basis) => (
            basis.transform_operator(&cartesian_overlap)?,
            basis.transform_operator(&cartesian_h)?,
        ),
        None => (cartesian_overlap.clone(), cartesian_h.clone()),
    };
    let embedding = crate::embedding::prepare_scf(
        molecule,
        options.basis_representation,
        &mut core_hamiltonian,
    )?;
    let linalg = LinAlg::new(Backend::Auto)?;
    let orthogonalizer = lowdin_orthogonalizer(&overlap, options.overlap_eigenvalue_floor)?;
    let (orbitals, label, densities) = rohf_initial_orbitals(
        molecule,
        options,
        RohfGuessFrame {
            linalg: &linalg,
            cartesian_overlap: &cartesian_overlap,
            cartesian_h: &cartesian_h,
            overlap: &overlap,
            core_hamiltonian: &core_hamiltonian,
            orthogonalizer: &orthogonalizer,
            spherical_basis: spherical_basis.as_ref(),
            alpha_electrons,
            beta_electrons,
        },
    )?;
    let open_orbitals = alpha_electrons - beta_electrons;
    let spin = 0.5 * open_orbitals as f64;
    let empty = Array2::<f64>::zeros((0, 0));
    let result = RohfResult {
        embedding,
        basis_representation: options.basis_representation,
        two_electron_mode: options.two_electron_mode.clone(),
        converged: false,
        total_energy: f64::NAN,
        electronic_energy: f64::NAN,
        nuclear_repulsion_energy: nuclear_repulsion_energy(molecule)?,
        closed_orbitals: beta_electrons,
        open_orbitals,
        alpha_electrons,
        beta_electrons,
        molecular_orbitals: orbitals,
        alpha_density: empty.clone(),
        beta_density: empty.clone(),
        density: empty.clone(),
        alpha_fock: empty.clone(),
        beta_fock: empty.clone(),
        effective_fock: empty,
        core_hamiltonian,
        overlap,
        spin_squared: spin * (spin + 1.0),
        target_spin_squared: spin * (spin + 1.0),
        iterations: 0,
        one_electron_integral_seconds: 0.0,
        ao_eri_build_seconds: 0.0,
        scf_seconds: 0.0,
        fock_build_seconds: 0.0,
        wall_time_seconds: 0.0,
        history: Vec::new(),
    };
    Ok((result, densities.map(|(alpha, beta)| [alpha, beta]), label))
}

/// Level shift of the effective Fock matrix: the vacant orbitals move up by
/// `shift`, the open ones by half of it, so that all three gaps open.
pub(crate) fn rohf_level_shift(
    orbitals: &Array2<f64>,
    overlap: &Array2<f64>,
    closed: usize,
    open: usize,
    shift: f64,
) -> Array2<f64> {
    let projector = |from: usize, to: usize| {
        let block = overlap.dot(&orbitals.slice(ndarray::s![.., from..to]));
        block.dot(&block.t())
    };
    (overlap - &projector(0, closed) - &(projector(closed, closed + open) * 0.5)) * shift
}

/// Selects the occupied ROHF spaces and aligns orbitals within each space.
///
/// The lowest effective-Fock roots form the closed space. The open orbitals are
/// then selected from the remaining roots by their alpha Fock energies. This is
/// the high-spin occupation rule used by established ROHF implementations. It
/// is essential for systems such as triplet oxygen, where blindly retaining
/// every initial orbital identity traps the iteration in an excited occupation.
///
/// Once the three spaces have been selected, maximum-overlap matching is
/// applied only inside each space. Degenerate orbitals may therefore rotate or
/// exchange freely without allowing an accidental closed-open-virtual swap.
pub(crate) fn occupy_rohf_orbitals(
    previous: &Array2<f64>,
    candidate: &Array2<f64>,
    roothaan_energies: &[f64],
    alpha_fock: &Array2<f64>,
    overlap: &Array2<f64>,
    closed: usize,
    open: usize,
) -> Result<Array2<f64>> {
    let n = previous.ncols();
    if previous.dim() != candidate.dim()
        || overlap.dim() != (previous.nrows(), previous.nrows())
        || alpha_fock.dim() != (previous.nrows(), previous.nrows())
        || roothaan_energies.len() != n
        || closed + open > n
    {
        bail!("ROHF occupation-selection matrices have inconsistent dimensions");
    }

    // The generalized eigensolver returns the effective-Fock roots in
    // ascending order. Keep the lowest roots doubly occupied.
    let closed_indices = (0..closed).collect::<Vec<_>>();

    // The alpha Fock eigenvalue decides which remaining roots are singly
    // occupied. This avoids assigning open shells solely from the nonunique
    // diagonal blocks of the Roothaan effective Fock.
    let alpha_mo = candidate.t().dot(alpha_fock).dot(candidate);
    let mut remaining = (closed..n).collect::<Vec<_>>();
    remaining.sort_by(|&left, &right| {
        alpha_mo[(left, left)]
            .total_cmp(&alpha_mo[(right, right)])
            .then_with(|| roothaan_energies[left].total_cmp(&roothaan_energies[right]))
    });
    let mut open_indices = remaining[..open].to_vec();
    let mut virtual_indices = remaining[open..].to_vec();
    open_indices
        .sort_by(|&left, &right| alpha_mo[(left, left)].total_cmp(&alpha_mo[(right, right)]));
    virtual_indices
        .sort_by(|&left, &right| roothaan_energies[left].total_cmp(&roothaan_energies[right]));

    let mut selected = Vec::with_capacity(n);
    selected.extend(closed_indices);
    selected.extend(open_indices);
    selected.extend(virtual_indices);

    let metric_overlap = previous.t().dot(overlap).dot(candidate);
    let mut aligned = Array2::<f64>::zeros(candidate.dim());
    align_rohf_subspace(
        candidate,
        &metric_overlap,
        &selected[..closed],
        0,
        &mut aligned,
    );
    align_rohf_subspace(
        candidate,
        &metric_overlap,
        &selected[closed..closed + open],
        closed,
        &mut aligned,
    );
    align_rohf_subspace(
        candidate,
        &metric_overlap,
        &selected[closed + open..],
        closed + open,
        &mut aligned,
    );
    Ok(aligned)
}

/// Performs maximum-overlap assignment for one already selected ROHF space.
fn align_rohf_subspace(
    candidate: &Array2<f64>,
    metric_overlap: &Array2<f64>,
    candidate_indices: &[usize],
    destination_start: usize,
    aligned: &mut Array2<f64>,
) {
    let mut used = vec![false; candidate_indices.len()];
    for offset in 0..candidate_indices.len() {
        let old = destination_start + offset;
        let mut best = None;
        for (position, &new) in candidate_indices.iter().enumerate() {
            if !used[position] {
                let value = metric_overlap[(old, new)].abs();
                if best
                    .map(|(_, _, best_value)| value > best_value)
                    .unwrap_or(true)
                {
                    best = Some((position, new, value));
                }
            }
        }
        let (position, new, _) = best.expect("one unmatched orbital remains in the ROHF space");
        used[position] = true;
        let sign = if metric_overlap[(old, new)] < 0.0 {
            -1.0
        } else {
            1.0
        };
        aligned
            .column_mut(old)
            .assign(&(&candidate.column(new) * sign));
    }
}

/// Returns the normed c-o, c-v, and o-v stationarity residual.
pub(crate) fn rohf_stationarity_error(
    orbitals: &Array2<f64>,
    alpha_fock: &Array2<f64>,
    beta_fock: &Array2<f64>,
    closed: usize,
    open: usize,
) -> Vec<f64> {
    let n = orbitals.ncols();
    let alpha_mo = orbitals.t().dot(alpha_fock).dot(orbitals);
    let beta_mo = orbitals.t().dot(beta_fock).dot(orbitals);
    let average = (&alpha_mo + &beta_mo) * 0.5;
    let virtual_start = closed + open;
    let mut error = Vec::with_capacity(n * n);
    for c in 0..closed {
        for o in closed..virtual_start {
            error.push(beta_mo[(c, o)]);
            error.push(beta_mo[(o, c)]);
        }
        for v in virtual_start..n {
            error.push(average[(c, v)]);
            error.push(average[(v, c)]);
        }
    }
    for o in closed..virtual_start {
        for v in virtual_start..n {
            error.push(alpha_mo[(o, v)]);
            error.push(alpha_mo[(v, o)]);
        }
    }
    error
}

fn density_rms(old: &Array2<f64>, new: &Array2<f64>) -> f64 {
    let sum = old
        .iter()
        .zip(new.iter())
        .map(|(&a, &b)| (a - b).powi(2))
        .sum::<f64>();
    (sum / old.len() as f64).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rohf_oh_doublet_sto3g_matches_reference() {
        let mut hydroxyl = Molecule::new(
            "2
OH doublet
O 0.0 0.0 0.0
H 0.0 0.0 0.9697
",
        )
        .charge(0)
        .multi(2)
        .basis("sto-3g");
        let result = restricted_open_shell_hartree_fock(
            &mut hydroxyl,
            &RhfOptions {
                verbosity: 0,
                ..RhfOptions::default()
            },
        )
        .unwrap();
        assert!((result.total_energy - (-74.361_530_726_138_11)).abs() < 5.0e-8);
        assert!((result.spin_squared - 0.75).abs() < 1.0e-10);
    }

    #[test]
    fn rohf_o2_triplet_sto3g_matches_reference() {
        // Fixed ROHF reference at 1.210 Angstrom:
        // E = -147.632274661317865 Eh.
        let mut oxygen = Molecule::new(
            "2
O2 triplet
O 0.0 0.0 -0.605
O 0.0 0.0 0.605
",
        )
        .charge(0)
        .multi(3)
        .basis("sto-3g");
        let result = restricted_open_shell_hartree_fock(
            &mut oxygen,
            &RhfOptions {
                verbosity: 0,
                ..RhfOptions::default()
            },
        )
        .unwrap();
        assert!((result.total_energy - (-147.632_274_661_317_86)).abs() < 8.0e-8);
        assert!(
            result.iterations <= 10,
            "O2 ROHF convergence regressed to {} iterations",
            result.iterations
        );
        assert!((result.spin_squared - 2.0).abs() < 1.0e-10);
    }

    #[test]
    fn direct_open_shell_fock_matches_packed_rohf() {
        use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfEriAlgorithm};

        let geometry = "2
OH doublet
O 0.0 0.0 0.0
H 0.0 0.0 0.9697
";
        for basis_representation in [
            RhfBasisRepresentation::Cartesian,
            RhfBasisRepresentation::Spherical,
        ] {
            let common = RhfOptions {
                basis_representation,
                eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
                eri_screening_tolerance: 0.0,
                verbosity: 0,
                ..RhfOptions::default()
            };
            let mut packed_molecule = Molecule::new(geometry).charge(0).multi(2).basis("cc-pvdz");
            let packed = restricted_open_shell_hartree_fock(&mut packed_molecule, &common).unwrap();
            let mut direct_molecule = Molecule::new(geometry).charge(0).multi(2).basis("cc-pvdz");
            let direct = restricted_open_shell_hartree_fock(
                &mut direct_molecule,
                &RhfOptions {
                    use_integral_direct_fock: true,
                    ..common
                },
            )
            .unwrap();
            assert!((direct.total_energy - packed.total_energy).abs() < 1.0e-9);
        }
    }
}
