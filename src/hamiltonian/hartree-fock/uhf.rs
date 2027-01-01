//! Pople--Nesbet unrestricted Hartree--Fock for single-determinant states.
//!
//! Alpha and beta electrons retain independent spatial orbitals. The ERI
//! representation itself remains spin blind: every iteration forms one Coulomb
//! contraction from the total density and separate exchange contractions for
//! the two one-spin densities.

use std::time::Instant;

use anyhow::{bail, Context, Result};
use ndarray::Array2;

use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::lowdin_gendiag::{diag_in_orthonormal_basis_with_linalg, lowdin_orthogonalizer};
use crate::molecule::Molecule;
use crate::numeric::linalg::{orthonormal_commutator_error_array2, Backend, LinAlg};
use crate::utils::calculation_output::{
    print_major_section, print_molecular_integral_timings, print_scf_converged_banner,
    MolecularIntegralTimings,
};

use super::super::matrices::nuclear_repulsion_energy;
use super::super::options::{HartreeFockTwoElectronMode, RhfBasisRepresentation, RhfOptions};
use super::super::result::RhfResult;
use super::open_shell_accelerator::OpenShellAccelerator;
use crate::solver::fock_build_report::FockBuild;
use crate::solver::fock_build_report::RijkInDirect;
use super::direct_scf_start::{fock_build, print_rijk_start, rijk_start_options};
use super::open_shell_eri_storage::{OpenShellEriStorage, UhfOrbitalsForExchange};
pub(super) use super::open_shell_fock::build_open_shell_focks as build_uhf_focks;
pub(crate) use super::open_shell_fock::build_open_shell_focks_with_exact_exchange_fraction;
use super::rohf::RohfResult;
use super::scf_initialization::{
    build_spin_resolved_initial_density, follow_occupied_subspace_with_order, natural_orbitals,
    restart_from_common_orbitals, restart_from_spin_orbitals, split_total_density,
    SpinResolvedRestart,
};
use super::uhf_stability::search_uhf_instability;
/// Iteration budget given to the SCF restarted from a rescued minimum.
///
/// Generous on purpose: these cycles start from converged orbitals and are the
/// cheapest in the whole calculation.
const RESCUE_RETRY_ITERATIONS: usize = 50;

use crate::solver::direct_minimisation::{
    RESCUE_HANDBACK,
    minimise_over_orbital_rotations, print_fallback_banner, print_fallback_outcome,
    unrestricted_occupations, DirectMinimisationOptions,
};
use crate::solver::restricted_scf::{apply_spin_level_shift, vector_rms};

/// One SCF update in an unrestricted calculation.
#[derive(Debug, Clone)]
pub struct UhfIteration {
    /// One-based SCF iteration number.
    pub iteration: usize,
    /// Electronic UHF energy in Hartree.
    pub electronic_energy: f64,
    /// Total electronic plus nuclear-repulsion energy in Hartree.
    pub total_energy: f64,
    /// Absolute total-energy change from the previous update.
    pub energy_change: f64,
    /// RMS change across both one-spin AO densities.
    pub density_rms: f64,
    /// RMS norm of the concatenated alpha and beta commutator residual.
    pub commutator_rms: f64,
}

/// Converged Pople--Nesbet UHF determinant and SCF diagnostics.
///
/// Every AO density is a one-spin density. The total density is their sum.
#[derive(Debug, Clone)]
pub struct UhfResult {
    /// External operator snapshot used during SCF; its electronic energy is
    /// already in `electronic_energy`, and its nuclear energy in `nuclear_repulsion_energy`.
    pub embedding: Option<crate::embedding::PreparedGaussianEmbedding>,
    pub basis_representation: RhfBasisRepresentation,
    pub two_electron_mode: HartreeFockTwoElectronMode,
    pub converged: bool,
    pub total_energy: f64,
    pub electronic_energy: f64,
    pub nuclear_repulsion_energy: f64,
    pub alpha_electrons: usize,
    pub beta_electrons: usize,
    pub alpha_orbital_energies: Vec<f64>,
    pub beta_orbital_energies: Vec<f64>,
    pub alpha_molecular_orbitals: Array2<f64>,
    pub beta_molecular_orbitals: Array2<f64>,
    pub alpha_density: Array2<f64>,
    pub beta_density: Array2<f64>,
    pub density: Array2<f64>,
    pub alpha_fock: Array2<f64>,
    pub beta_fock: Array2<f64>,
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
    pub history: Vec<UhfIteration>,
}

/// The equations implemented here are those of Pople and Nesbet, Journal of
pub fn unrestricted_hartree_fock(
    molecule: &mut Molecule,
    options: &RhfOptions,
) -> Result<UhfResult> {
    let result = unrestricted_hartree_fock_with_restart(molecule, options, None)?;
    record_for_dynamics(molecule, &result);
    Ok(result)
}

/// Hands a converged open-shell step to the molecule's guess history.
///
/// A no-op outside molecular dynamics.
pub(crate) fn record_for_dynamics(molecule: &mut Molecule, result: &UhfResult) {
    crate::moldyn::scf_guess::hook::record_unrestricted(
        molecule,
        &result.alpha_density,
        &result.beta_density,
        &result.alpha_fock,
        &result.beta_fock,
        &result.alpha_molecular_orbitals,
        &result.beta_molecular_orbitals,
        &result.overlap,
        result.alpha_electrons,
        result.beta_electrons,
    );
}

/// Internal UHF entry point accepting a validated spin-resolved restart.
fn unrestricted_hartree_fock_with_restart(
    molecule: &mut Molecule,
    options: &RhfOptions,
    restart: Option<SpinResolvedRestart>,
) -> Result<UhfResult> {
    let calculation_start = Instant::now();
    options.validate()?;
    if options.kalman_diis.is_some() {
        bail!("Kalman DIIS currently supports closed-shell RHF, not UHF");
    }
    let electron_count = molecule.electron_count()?;
    let (alpha_electrons, beta_electrons) = open_shell_occupations(electron_count, molecule.multi)?;

    molecule.flatten_atom_orbital_info_for_hamiltonian();
    let cartesian_aos = molecule.ao_data_flat.len();
    if cartesian_aos == 0 {
        bail!("UHF requires a molecular basis, but the molecule has no atomic orbitals");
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
    if alpha_electrons > number_of_aos || beta_electrons > number_of_aos {
        bail!("UHF occupation exceeds the number of molecular basis functions");
    }

    let one_electron_start = Instant::now();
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
    crate::hamiltonian::hartree_fock::uniform_field::add_uniform_field(molecule, spherical_basis.as_ref(), &mut core_hamiltonian)?;
    let embedding = crate::embedding::prepare_scf(
        molecule,
        options.basis_representation,
        &mut core_hamiltonian,
    )?;
    let basis_transformation_seconds = basis_transformation_start.elapsed().as_secs_f64();
    let one_electron_integral_seconds = one_electron_start.elapsed().as_secs_f64();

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
        .context("failed to initialize the linear algebra backend for UHF")?;
    let orthogonalizer = lowdin_orthogonalizer(&overlap, options.overlap_eigenvalue_floor)
        .context("failed to construct the UHF Lowdin orthogonalizer")?;
    // During dynamics the previous steps beat anything built from atoms, and
    // this is the only place that knows the new geometry's overlap. Alpha and
    // beta are extrapolated independently, which for a radical is the whole
    // point: the spin density is the part that matters and the part that
    // moves.
    // A direct run starts from the converged RI-JK density (see
    // `direct_scf_start`), which leaves only a few expensive direct builds.
    let mut rijk_role = RijkInDirect::Off;
    let restart = match rijk_start_options(molecule, options, number_of_aos, restart.is_some()) {
        Some(start_options) => {
            let started = Instant::now();
            match unrestricted_hartree_fock_with_restart(molecule, &start_options, None) {
                Ok(start) => {
                    rijk_role = RijkInDirect::InitialDensity;
                    print_rijk_start(
                        options,
                        &start_options,
                        started,
                        Ok((start.iterations, start.total_energy)),
                    );
                    Some(restart_from_spin_orbitals(
                        options.basis_representation,
                        &start.alpha_molecular_orbitals,
                        &start.beta_molecular_orbitals,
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
    let extrapolated = crate::moldyn::scf_guess::hook::predict_unrestricted(
        molecule,
        &overlap,
        &orthogonalizer,
        alpha_electrons,
        beta_electrons,
    )?;
    let fresh_guess = extrapolated.is_none() && restart.is_none();
    let (mut alpha_density, mut beta_density) = if let Some(densities) = extrapolated {
        densities
    } else if let Some(restart) = restart {
        restart.validate_for(
            options.basis_representation,
            &overlap,
            alpha_electrons,
            beta_electrons,
        )?;
        (restart.alpha_density, restart.beta_density)
    } else if let (Some(alpha), Some(beta)) = (
        options.initial_alpha_density.as_ref(),
        options.initial_beta_density.as_ref(),
    ) {
        // Supplied spin densities, as the minus-one-electron guess produces.
        // Taken as given rather than split from a total: the difference between
        // the two channels is the whole content of an open-shell guess.
        let expected = (number_of_aos, number_of_aos);
        if alpha.dim() != expected || beta.dim() != expected {
            bail!(
                "the supplied UHF spin densities are {:?} and {:?} but the basis has \
                 {number_of_aos} functions; a density from another basis cannot be reused",
                alpha.dim(),
                beta.dim()
            );
        }
        (alpha.clone(), beta.clone())
    } else if let Some(basis) = &spherical_basis {
        let cartesian_orthogonalizer =
            lowdin_orthogonalizer(&cartesian_overlap, options.overlap_eigenvalue_floor)
                .context("failed to construct the Cartesian UHF guess orthogonalizer")?;
        let (cartesian_alpha, cartesian_beta) = build_spin_resolved_initial_density(
            molecule,
            &cartesian_overlap,
            &cartesian_h,
            &cartesian_orthogonalizer,
            alpha_electrons,
            beta_electrons,
            options,
        )?;
        let cartesian_total = &cartesian_alpha + &cartesian_beta;
        let projected_total =
            basis.project_initial_density(&cartesian_total, &overlap, electron_count)?;
        split_total_density(&projected_total, &overlap, alpha_electrons, beta_electrons)?
    } else {
        build_spin_resolved_initial_density(
            molecule,
            &overlap,
            &core_hamiltonian,
            &orthogonalizer,
            alpha_electrons,
            beta_electrons,
            options,
        )?
    };
    let mix_guess = options.uhf_guess_mix
        && fresh_guess
        && alpha_electrons == beta_electrons
        && alpha_electrons > 0
        && alpha_electrons < number_of_aos;
    if mix_guess {
        let (alpha_fock, beta_fock) = eri_storage.build_focks(
            molecule,
            &core_hamiltonian,
            &cartesian_h,
            spherical_basis.as_ref(),
            &alpha_density,
            &beta_density,
            None,
        )?;
        let average = (&alpha_fock + &beta_fock) * 0.5;
        let (_, orbitals) =
            diag_in_orthonormal_basis_with_linalg(&linalg, &average, &orthogonalizer, 1)?;
        let (alpha_orbitals, beta_orbitals) = mix_homo_lumo(&orbitals, alpha_electrons);
        alpha_density = one_spin_density(&alpha_orbitals, alpha_electrons)?;
        beta_density = one_spin_density(&beta_orbitals, beta_electrons)?;
        if options.verbosity > 0 {
            println!(
                "Guess mixing:           HOMO and LUMO of the first Fock matrix mixed by +45 deg (alpha) and -45 deg (beta)"
            );
        }
    }
    let mut previous_alpha_orbitals =
        natural_orbitals(&linalg, &alpha_density, &overlap, &orthogonalizer)?;
    let mut previous_beta_orbitals =
        natural_orbitals(&linalg, &beta_density, &overlap, &orthogonalizer)?;
    let nuclear_repulsion = nuclear_repulsion_energy(molecule)?
        + crate::hamiltonian::hartree_fock::uniform_field::nuclear_uniform_field_energy(molecule)
        + embedding.as_ref().map_or(0.0, |field| field.nuclear_energy());
    let mut previous_total_energy: Option<f64> = None;
    let mut history = Vec::with_capacity(options.max_iterations);
    // Handover state for the rescue: the lowest determinant seen, and the stall
    // verdict if the tests conclude DIIS has failed.
    let mut best_determinant: Option<(f64, Array2<f64>, Array2<f64>)> = None;
    let mut stall: Option<crate::solver::scf_stall_detector::StallVerdict> = None;
    let stall_options = crate::solver::scf_stall_detector::StallDetectorOptions {
        // The plateau test scales with whatever convergence the caller asked
        // for, so the SCF's own threshold wins over any carried value.
        density_tolerance: options.density_tolerance,
        ..options.scf_stall.clone()
    };
    let mut accelerator = OpenShellAccelerator::new(options);
    let mut fock_build_seconds = 0.0;
    let mut carried_focks: Option<(Array2<f64>, Array2<f64>)> = None;
    let mut stability_restarts = 0usize;

    if options.verbosity > 0 {
        print_uhf_header(
            electron_count,
            alpha_electrons,
            beta_electrons,
            number_of_aos,
            options,
            &fock_build(options, eri_storage.direct_build_counts().is_some(), rijk_role),
        );
    }

    for iteration in 1..=options.max_iterations {
        // The Fock matrices evaluated for the preceding output densities are
        // exactly the raw input Focks needed by this cycle. Carrying them over
        // eliminates one complete open-shell contraction after the first
        // iteration without changing any UHF equation or convergence test.
        let (raw_alpha_fock, raw_beta_fock) = if let Some(focks) = carried_focks.take() {
            focks
        } else {
            let fock_start = Instant::now();
            // Natural orbitals of the initial guess density approximate real
            // occupied orbitals well enough for one Fock build: passing them
            // (rather than skipping exchange entirely) matters for RI-JK,
            // whose only alternative is a zero-exchange bootstrap that can
            // otherwise steer root-following onto the wrong near-degenerate
            // open-shell solution from the very first iteration (see the
            // regression this replaced: a 0.94 Hartree-off OH-radical
            // convergence with exchange skipped here).
            let focks = eri_storage.build_focks(
                molecule,
                &core_hamiltonian,
                &cartesian_h,
                spherical_basis.as_ref(),
                &alpha_density,
                &beta_density,
                Some(UhfOrbitalsForExchange {
                    alpha: &previous_alpha_orbitals,
                    beta: &previous_beta_orbitals,
                    alpha_electrons,
                    beta_electrons,
                }),
            )?;
            fock_build_seconds += fock_start.elapsed().as_secs_f64();
            focks
        };

        let alpha_error = orthonormal_commutator_error_array2(
            &linalg,
            &raw_alpha_fock,
            &alpha_density,
            &overlap,
            &orthogonalizer,
        )?;
        let beta_error = orthonormal_commutator_error_array2(
            &linalg,
            &raw_beta_fock,
            &beta_density,
            &overlap,
            &orthogonalizer,
        )?;
        let input_residual = {
            let mut joined = alpha_error.clone();
            joined.extend(beta_error.iter().copied());
            vector_rms(&joined)
        };
        let (mut diagonal_alpha_fock, mut diagonal_beta_fock) = accelerator
            .focks_for_diagonalization(
                iteration,
                &alpha_density,
                &beta_density,
                &core_hamiltonian,
                &raw_alpha_fock,
                &raw_beta_fock,
                alpha_error,
                beta_error,
                options,
            )?;
        if options.level_shift > 0.0 && input_residual > options.level_shift_removal_threshold {
            apply_spin_level_shift(
                &linalg,
                &mut diagonal_alpha_fock,
                &alpha_density,
                &overlap,
                options.level_shift,
            );
            apply_spin_level_shift(
                &linalg,
                &mut diagonal_beta_fock,
                &beta_density,
                &overlap,
                options.level_shift,
            );
        }

        let (raw_alpha_energies, raw_alpha_orbitals) = diag_in_orthonormal_basis_with_linalg(
            &linalg,
            &diagonal_alpha_fock,
            &orthogonalizer,
            1,
        )
        .with_context(|| {
            format!("failed to diagonalize alpha UHF Fock matrix at iteration {iteration}")
        })?;
        let (raw_beta_energies, raw_beta_orbitals) =
            diag_in_orthonormal_basis_with_linalg(&linalg, &diagonal_beta_fock, &orthogonalizer, 1)
                .with_context(|| {
                    format!("failed to diagonalize beta UHF Fock matrix at iteration {iteration}")
                })?;
        let (alpha_orbitals, alpha_order) =
            if options.use_open_shell_root_following && iteration > 1 {
                follow_occupied_subspace_with_order(
                    &previous_alpha_orbitals,
                    &raw_alpha_orbitals,
                    &overlap,
                    alpha_electrons,
                )?
            } else {
                (raw_alpha_orbitals, (0..number_of_aos).collect::<Vec<_>>())
            };
        let (beta_orbitals, beta_order) = if options.use_open_shell_root_following && iteration > 1
        {
            follow_occupied_subspace_with_order(
                &previous_beta_orbitals,
                &raw_beta_orbitals,
                &overlap,
                beta_electrons,
            )?
        } else {
            (raw_beta_orbitals, (0..number_of_aos).collect::<Vec<_>>())
        };
        let alpha_energies = alpha_order
            .iter()
            .map(|&index| raw_alpha_energies[index])
            .collect::<Vec<_>>();
        let beta_energies = beta_order
            .iter()
            .map(|&index| raw_beta_energies[index])
            .collect::<Vec<_>>();
        let alpha_roothaan = one_spin_density(&alpha_orbitals, alpha_electrons)?;
        let beta_roothaan = one_spin_density(&beta_orbitals, beta_electrons)?;
        let new_alpha_density =
            damp_one_spin_density(&alpha_density, &alpha_roothaan, options.density_damping)?;
        let new_beta_density =
            damp_one_spin_density(&beta_density, &beta_roothaan, options.density_damping)?;

        let orbitals_reproduce_density = options.density_damping == 0.0;
        let density_rms = spin_density_rms(
            &alpha_density,
            &new_alpha_density,
            &beta_density,
            &new_beta_density,
        )?;
        // An incremental direct build that meets the thresholds is repeated
        // as one complete build, so the converged energy and Focks never hold
        // accumulated increments; the thresholds are then tested again.
        let mut incremental_energy = None;
        let (alpha_fock, beta_fock, electronic, total, energy_change, commutator_rms) = loop {
            let fock_start = Instant::now();
            let (alpha_fock, beta_fock) = eri_storage.build_focks(
                molecule,
                &core_hamiltonian,
                &cartesian_h,
                spherical_basis.as_ref(),
                &new_alpha_density,
                &new_beta_density,
                orbitals_reproduce_density.then_some(UhfOrbitalsForExchange {
                    alpha: &alpha_orbitals,
                    beta: &beta_orbitals,
                    alpha_electrons,
                    beta_electrons,
                }),
            )?;
            fock_build_seconds += fock_start.elapsed().as_secs_f64();
            let electronic = uhf_electronic_energy(
                &new_alpha_density,
                &new_beta_density,
                &core_hamiltonian,
                &alpha_fock,
                &beta_fock,
            )?;
            let total = electronic + nuclear_repulsion;
            let energy_change = previous_total_energy
                .map(|previous| (total - previous).abs())
                .unwrap_or(f64::INFINITY);
            let output_alpha_error = orthonormal_commutator_error_array2(
                &linalg,
                &alpha_fock,
                &new_alpha_density,
                &overlap,
                &orthogonalizer,
            )?;
            let output_beta_error = orthonormal_commutator_error_array2(
                &linalg,
                &beta_fock,
                &new_beta_density,
                &overlap,
                &orthogonalizer,
            )?;
            let mut combined_error = output_alpha_error;
            combined_error.extend(output_beta_error);
            let commutator_rms = vector_rms(&combined_error);
            let converged = previous_total_energy.is_some()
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
            break (alpha_fock, beta_fock, electronic, total, energy_change, commutator_rms);
        };
        let current = UhfIteration {
            iteration,
            electronic_energy: electronic,
            total_energy: total,
            energy_change,
            density_rms,
            commutator_rms,
        };
        if options.verbosity > 0 {
            print_uhf_iteration(&current);
        }
        history.push(current);

        let stationary = density_rms < options.density_tolerance
            || commutator_rms < options.orbital_gradient_tolerance;
        let converged = previous_total_energy.is_some()
            && energy_change < options.energy_tolerance
            && stationary;
        if converged {
            if options.uhf_stability_analysis
                && eri_storage.packed().is_some()
                && stability_restarts < options.uhf_stability_max_restarts
            {
                let search = search_uhf_instability(
                    &alpha_orbitals,
                    &beta_orbitals,
                    alpha_electrons,
                    beta_electrons,
                    &core_hamiltonian,
                    eri_storage
                        .packed()
                        .expect("stability analysis requires packed AO ERIs"),
                    electronic,
                    options,
                )?;
                fock_build_seconds += search.fock_seconds;
                if let Some(candidate) = search.candidate {
                    if options.verbosity > 0 {
                        println!(
                            "  UHF stability restart: trial lowers electronic energy by {:.6e} Hartree",
                            electronic - candidate.electronic_energy
                        );
                    }
                    alpha_density = candidate.alpha_density;
                    beta_density = candidate.beta_density;
                    previous_alpha_orbitals = candidate.alpha_orbitals;
                    previous_beta_orbitals = candidate.beta_orbitals;
                    carried_focks = Some((candidate.alpha_fock, candidate.beta_fock));
                    previous_total_energy = None;
                    accelerator = OpenShellAccelerator::new(options);
                    stability_restarts += 1;
                    continue;
                }
            }
            let density = &new_alpha_density + &new_beta_density;
            let spin_squared = spin_squared(
                &alpha_orbitals,
                alpha_electrons,
                &beta_orbitals,
                beta_electrons,
                &overlap,
            )?;
            let scf_seconds = calculation_start.elapsed().as_secs_f64()
                - one_electron_integral_seconds
                - ao_eri_build_seconds;
            let wall_time_seconds = calculation_start.elapsed().as_secs_f64();
            let result = UhfResult {
                embedding,
                basis_representation: options.basis_representation,
                two_electron_mode: options.two_electron_mode.clone(),
                converged: true,
                total_energy: total,
                electronic_energy: electronic,
                nuclear_repulsion_energy: nuclear_repulsion,
                alpha_electrons,
                beta_electrons,
                alpha_orbital_energies: alpha_energies.to_vec(),
                beta_orbital_energies: beta_energies.to_vec(),
                alpha_molecular_orbitals: alpha_orbitals,
                beta_molecular_orbitals: beta_orbitals,
                alpha_density: new_alpha_density,
                beta_density: new_beta_density,
                density,
                alpha_fock,
                beta_fock,
                core_hamiltonian,
                overlap,
                spin_squared,
                target_spin_squared: 0.25
                    * (molecule.multi - 1) as f64
                    * (molecule.multi + 1) as f64,
                iterations: iteration,
                one_electron_integral_seconds,
                ao_eri_build_seconds,
                scf_seconds,
                fock_build_seconds,
                wall_time_seconds,
                history,
            };
            molecule.energy = total;
            if options.verbosity > 0 {
                print_uhf_final(&result);
                if let Some(state) = eri_storage.direct_build_counts() {
                    super::print_direct_build_counts(state);
                }
            }
            return Ok(result);
        }
        if best_determinant
            .as_ref()
            .is_none_or(|(energy, _, _)| total < *energy)
        {
            // Stored in standard layout: these come back as restart orbitals and
            // the energy accumulators index their densities as flat slices.
            best_determinant = Some((
                total,
                alpha_orbitals.as_standard_layout().into_owned(),
                beta_orbitals.as_standard_layout().into_owned(),
            ));
        }
        if options.scf_direct_minimisation_fallback && options.scf_stall.enabled {
            let progress: Vec<crate::solver::scf_stall_detector::ScfProgress> = history
                .iter()
                .map(|step| crate::solver::scf_stall_detector::ScfProgress {
                    total_energy: step.total_energy,
                    density_rms: step.density_rms,
                    commutator_rms: step.commutator_rms,
                })
                .collect();
            if let Some(verdict) =
                crate::solver::scf_stall_detector::detect(&progress, &stall_options)
            {
                stall = Some(verdict);
                previous_alpha_orbitals = alpha_orbitals;
                previous_beta_orbitals = beta_orbitals;
                alpha_density = new_alpha_density;
                beta_density = new_beta_density;
                previous_total_energy = Some(total);
                break;
            }
        }
        carried_focks = Some((alpha_fock, beta_fock));
        previous_alpha_orbitals = alpha_orbitals;
        previous_beta_orbitals = beta_orbitals;
        alpha_density = new_alpha_density;
        beta_density = new_beta_density;
        previous_total_energy = Some(total);
    }

    let last = history.last().expect("UHF SCF history is nonempty");
    let failure = match &stall {
        Some(verdict) => format!(
            "UHF stalled at iteration {} ({}): {}",
            verdict.iteration, verdict.trigger, verdict.evidence
        ),
        None => format!(
            "UHF did not converge in {} iterations: last delta E={:.6e}, RMS delta P={:.6e}, RMS commutator={:.6e}",
            options.max_iterations, last.energy_change, last.density_rms, last.commutator_rms
        ),
    };
    // Begin the descent from the lowest determinant DIIS produced.
    if let Some((energy, alpha, beta)) = best_determinant.take() {
        if energy < last.total_energy {
            previous_alpha_orbitals = alpha;
            previous_beta_orbitals = beta;
        }
    }

    // DIIS gave up. Fall back to direct energy minimisation over orbital
    // rotations, two spin channels, starting from the orbitals it reached.
    //
    // The minimised orbitals are then handed back as a restart guess rather
    // than used to assemble a result here. The SCF converges from them in a
    // couple of iterations and builds its own result, so there is exactly one
    // place that knows how a UhfResult is put together -- reconstructing a
    // thirty-field struct at a second site is how those two copies drift.
    //
    // The retry runs with the fallback disabled, which is what makes the
    // recursion terminate.
    if options.scf_direct_minimisation_fallback {
        if options.verbosity > 0 {
            print_fallback_banner(&failure, 2);
        }
        let orbital_count = previous_alpha_orbitals.ncols();
        let occupations =
            unrestricted_occupations(orbital_count, alpha_electrons, beta_electrons);


        // At most two passes. The first stops early -- once the oscillation is
        // behind it, DIIS reaches the thresholds in a handful of iterations
        // where the minimiser would spend dozens buying microhartrees. If DIIS
        // still cannot finish from those orbitals, the second pass resumes from
        // exactly where the first stopped and runs to convergence, so nothing
        // is repeated and the retry after it has nothing left to fail at.
        let mut start = vec![
            previous_alpha_orbitals.clone(),
            previous_beta_orbitals.clone(),
        ];
        let mut handback = RESCUE_HANDBACK;
        loop {
            // The evaluator borrows the molecule; the SCF retry below needs it
            // mutably. Scoping it to the minimisation is what lets the two live
            // in one loop rather than in two copies of this block.
            let solution = {
            let mut evaluate = |coefficients: &[Array2<f64>]| -> Result<(f64, Vec<Array2<f64>>)> {
                let spin_density = |channel: &Array2<f64>, occupied: usize| {
                    let block = channel.slice(ndarray::s![.., ..occupied]).to_owned();
                    block.dot(&block.t())
                };
                let alpha = spin_density(&coefficients[0], alpha_electrons);
                let beta = spin_density(&coefficients[1], beta_electrons);
                let (alpha_fock, beta_fock) = eri_storage.build_focks(
                    molecule,
                    &core_hamiltonian,
                    &cartesian_h,
                    spherical_basis.as_ref(),
                    &alpha,
                    &beta,
                    Some(UhfOrbitalsForExchange {
                        alpha: &coefficients[0],
                        beta: &coefficients[1],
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
                minimise_over_orbital_rotations(
                    start,
                    &occupations,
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
            let restart = restart_from_spin_orbitals(
                options.basis_representation,
                &solution.orbitals[0],
                &solution.orbitals[1],
                alpha_electrons,
                beta_electrons,
            )?;
            let mut retry = options.clone();
            retry.scf_direct_minimisation_fallback = false;
            // The guess is already the minimum, so the retry only has to
            // polish it onto the convergence thresholds. It must not inherit an
            // iteration budget that the original run exhausted, or the rescue
            // would be thrown away for want of two more cheap cycles.
            retry.max_iterations = options.max_iterations.max(RESCUE_RETRY_ITERATIONS);
            match unrestricted_hartree_fock_with_restart(molecule, &retry, Some(restart)) {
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

impl Molecule {
    /// Convenience method for the unrestricted Hartree--Fock driver.
    pub fn hartree_fock_unrestricted(&mut self, options: &RhfOptions) -> Result<UhfResult> {
        unrestricted_hartree_fock(self, options)
    }

    /// Starts UHF from the spatial orbitals of a converged RHF calculation.
    pub fn hartree_fock_unrestricted_from_rhf(
        &mut self,
        options: &RhfOptions,
        source: &RhfResult,
    ) -> Result<UhfResult> {
        let (alpha, beta) = open_shell_occupations(self.electron_count()?, self.multi)?;
        let restart = restart_from_common_orbitals(
            source.basis_representation,
            &source.molecular_orbitals,
            alpha,
            beta,
        )?;
        unrestricted_hartree_fock_with_restart(self, options, Some(restart))
    }

    /// Starts UHF from the common orbitals of a converged ROHF calculation.
    pub fn hartree_fock_unrestricted_from_rohf(
        &mut self,
        options: &RhfOptions,
        source: &RohfResult,
    ) -> Result<UhfResult> {
        let (alpha, beta) = open_shell_occupations(self.electron_count()?, self.multi)?;
        let restart = restart_from_common_orbitals(
            source.basis_representation,
            &source.molecular_orbitals,
            alpha,
            beta,
        )?;
        unrestricted_hartree_fock_with_restart(self, options, Some(restart))
    }

    /// Restarts UHF from independent orbitals of a preceding UHF calculation.
    pub fn hartree_fock_unrestricted_from_uhf(
        &mut self,
        options: &RhfOptions,
        source: &UhfResult,
    ) -> Result<UhfResult> {
        let (alpha, beta) = open_shell_occupations(self.electron_count()?, self.multi)?;
        let restart = restart_from_spin_orbitals(
            source.basis_representation,
            &source.alpha_molecular_orbitals,
            &source.beta_molecular_orbitals,
            alpha,
            beta,
        )?;
        unrestricted_hartree_fock_with_restart(self, options, Some(restart))
    }
}

pub(crate) fn open_shell_occupations(
    electrons: usize,
    multiplicity: usize,
) -> Result<(usize, usize)> {
    if multiplicity == 0 {
        bail!("UHF multiplicity must be positive");
    }
    let excess_alpha = multiplicity - 1;
    if excess_alpha > electrons || (electrons - excess_alpha) % 2 != 0 {
        bail!(
            "electron count {electrons} and multiplicity {multiplicity} cannot define an alpha-major UHF determinant"
        );
    }
    Ok((
        (electrons + excess_alpha) / 2,
        (electrons - excess_alpha) / 2,
    ))
}

/// HOMO-LUMO mixed orbitals for a symmetry-breaking guess: in the alpha set
/// HOMO -> (HOMO + LUMO)/sqrt2 and LUMO -> (LUMO - HOMO)/sqrt2, in the beta set
/// the opposite rotation. The determinant then has unequal alpha and beta
/// spatial orbitals while staying normalized and orthogonal.
fn mix_homo_lumo(orbitals: &Array2<f64>, occupied: usize) -> (Array2<f64>, Array2<f64>) {
    let homo = orbitals.column(occupied - 1).to_owned();
    let lumo = orbitals.column(occupied).to_owned();
    let half = std::f64::consts::FRAC_1_SQRT_2;
    let mut alpha = orbitals.clone();
    let mut beta = orbitals.clone();
    alpha.column_mut(occupied - 1).assign(&((&homo + &lumo) * half));
    alpha.column_mut(occupied).assign(&((&lumo - &homo) * half));
    beta.column_mut(occupied - 1).assign(&((&homo - &lumo) * half));
    beta.column_mut(occupied).assign(&((&lumo + &homo) * half));
    (alpha, beta)
}

pub(crate) fn one_spin_density(coefficients: &Array2<f64>, occupied: usize) -> Result<Array2<f64>> {
    if occupied > coefficients.ncols() {
        bail!("UHF occupation exceeds the number of molecular orbitals");
    }
    let n = coefficients.nrows();
    let mut density = Array2::<f64>::zeros((n, n));
    for mu in 0..n {
        for nu in 0..=mu {
            let value = (0..occupied)
                .map(|orbital| coefficients[(mu, orbital)] * coefficients[(nu, orbital)])
                .sum();
            density[(mu, nu)] = value;
            density[(nu, mu)] = value;
        }
    }
    Ok(density)
}

pub(super) fn uhf_electronic_energy(
    alpha: &Array2<f64>,
    beta: &Array2<f64>,
    core: &Array2<f64>,
    alpha_fock: &Array2<f64>,
    beta_fock: &Array2<f64>,
) -> Result<f64> {
    if alpha.dim() != beta.dim()
        || alpha.dim() != core.dim()
        || alpha.dim() != alpha_fock.dim()
        || alpha.dim() != beta_fock.dim()
    {
        bail!("UHF energy matrices have inconsistent dimensions");
    }
    // Iterated rather than indexed through `as_slice`. Every matrix here is
    // symmetric so the element order does not matter, but the layouts do not
    // all come from the same place: the direct-minimisation rescue supplies
    // orbitals it rotated itself, and a spherical-basis Fock arrives from a
    // transposed matmul. Demanding contiguity of all five made this function
    // panic the first time an SCF was rescued on a spherical basis.
    let mut energy = 0.0;
    for ((((&a, &b), &h), &fa), &fb) in alpha
        .iter()
        .zip(beta.iter())
        .zip(core.iter())
        .zip(alpha_fock.iter())
        .zip(beta_fock.iter())
    {
        energy += 0.5 * (a * (h + fa) + b * (h + fb));
    }
    Ok(energy)
}

pub(crate) fn spin_squared(
    alpha_orbitals: &Array2<f64>,
    alpha_occupied: usize,
    beta_orbitals: &Array2<f64>,
    beta_occupied: usize,
    overlap: &Array2<f64>,
) -> Result<f64> {
    if alpha_orbitals.nrows() != overlap.nrows()
        || beta_orbitals.nrows() != overlap.nrows()
        || overlap.nrows() != overlap.ncols()
    {
        bail!("UHF spin-squared matrices have inconsistent dimensions");
    }
    let spin_z = 0.5 * (alpha_occupied as f64 - beta_occupied as f64);
    let mut overlap_sum = 0.0;
    for alpha_mo in 0..alpha_occupied {
        for beta_mo in 0..beta_occupied {
            let mut value = 0.0;
            for mu in 0..overlap.nrows() {
                for nu in 0..overlap.ncols() {
                    value += alpha_orbitals[(mu, alpha_mo)]
                        * overlap[(mu, nu)]
                        * beta_orbitals[(nu, beta_mo)];
                }
            }
            overlap_sum += value * value;
        }
    }
    Ok(spin_z * (spin_z + 1.0) + beta_occupied as f64 - overlap_sum)
}

pub(crate) fn spin_density_rms(
    old_alpha: &Array2<f64>,
    new_alpha: &Array2<f64>,
    old_beta: &Array2<f64>,
    new_beta: &Array2<f64>,
) -> Result<f64> {
    if old_alpha.dim() != new_alpha.dim()
        || old_alpha.dim() != old_beta.dim()
        || old_alpha.dim() != new_beta.dim()
    {
        bail!("UHF density matrices have inconsistent dimensions");
    }
    let sum = old_alpha
        .iter()
        .zip(new_alpha.iter())
        .chain(old_beta.iter().zip(new_beta.iter()))
        .map(|(&old, &new)| (new - old).powi(2))
        .sum::<f64>();
    Ok((sum / (2 * old_alpha.len()) as f64).sqrt())
}

pub(crate) fn damp_one_spin_density(
    old: &Array2<f64>,
    output: &Array2<f64>,
    damping: f64,
) -> Result<Array2<f64>> {
    if old.dim() != output.dim() {
        bail!("UHF density matrices have inconsistent dimensions");
    }
    Ok(output * (1.0 - damping) + old * damping)
}

fn print_uhf_header(
    electrons: usize,
    alpha: usize,
    beta: usize,
    aos: usize,
    options: &RhfOptions,
    fock_build: &FockBuild<'_>,
) {
    print_major_section("UHF self-consistent-field calculation");
    println!(
        "Basis representation: {}",
        options.basis_representation.name()
    );
    println!("ERI algorithm:         {}", options.eri_algorithm.name());
    fock_build.print();
    println!("Electrons:              {electrons}");
    println!("Alpha electrons:        {alpha}");
    println!("Beta electrons:         {beta}");
    println!("AO functions:           {aos}");
    println!("Alpha/beta Fock size:   {aos} x {aos} each");
    println!(
        "Initial guess:          spin-resolved {}",
        options.initial_guess.name()
    );
    println!("Fermi smearing:         disabled (integer occupations)");
    println!(
        "SCF accelerator:       {}",
        if options.use_adaptive_energy_diis && options.use_diis {
            "adaptive EDIIS / ADIIS / CDIIS"
        } else {
            options.scf_accelerator.name()
        }
    );
    println!(
        "Occupied root following: {}",
        if options.use_open_shell_root_following {
            "enabled"
        } else {
            "disabled"
        }
    );
    println!(
        "UHF stability analysis:  {}",
        if options.uhf_stability_analysis {
            "enabled"
        } else {
            "disabled"
        }
    );
    println!(
        "Convergence tolerance:  {:.3e} Eh, {:.3e} RMS density",
        options.energy_tolerance, options.density_tolerance
    );
    println!();
    println!("------------------------------------------------------------------------------------------------------------");
    println!(" Iter     Total Energy (Eh)      Delta E (Eh)       RMS Delta P      RMS Commutator");
    println!("------------------------------------------------------------------------------------------------------------");
}

fn print_uhf_final(result: &UhfResult) {
    let spin_difference = result.spin_squared - result.target_spin_squared;
    let remaining_scf_seconds = (result.scf_seconds - result.fock_build_seconds).max(0.0);
    println!();
    println!("------------------------------------------------------------------------------------------------------------");
    print_scf_converged_banner("UHF", result.iterations);
    println!("Final UHF energy");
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
    println!(
        "SCF total energy:    {:>20.10} Hartree",
        result.total_energy
    );
    println!("======================================================");
    println!("SCF iterations:      {:>20}", result.iterations);
    println!();
    println!("Spin diagnostics");
    println!("Actual <S^2>:        {:>20.10}", result.spin_squared);
    println!("Optimal <S^2>:       {:>20.10}", result.target_spin_squared);
    println!("Difference:          {:>+20.10}", spin_difference);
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
        "Whole UHF:                    {:>10.3} s",
        result.wall_time_seconds
    );
    println!("--------------------------------------------------------------------------------");
    println!();
}

fn print_uhf_iteration(iteration: &UhfIteration) {
    let delta = if iteration.iteration == 1 {
        "-".to_string()
    } else {
        format!("{:.6e}", iteration.energy_change)
    };
    println!(
        "{:5}  {:>20.12}  {:>16}  {:>16.6e}  {:>19.6e}",
        iteration.iteration,
        iteration.total_energy,
        delta,
        iteration.density_rms,
        iteration.commutator_rms,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hamiltonian::hartree_fock::RhfEriAlgorithm;

    #[test]
    fn uhf_hydrogen_sto3g_has_the_doublet_spin_and_reference_energy() {
        let mut hydrogen = Molecule::new(
            "1
H
H 0.0 0.0 0.0
",
        )
        .charge(0)
        .multi(2)
        .basis("sto-3g");
        let result = unrestricted_hartree_fock(
            &mut hydrogen,
            &RhfOptions {
                verbosity: 0,
                ..RhfOptions::default()
            },
        )
        .unwrap();
        assert!(result.converged);
        assert_eq!((result.alpha_electrons, result.beta_electrons), (1, 0));
        assert!((result.total_energy - (-0.466_581_849_6)).abs() < 2.0e-8);
        assert!((result.spin_squared - 0.75).abs() < 1.0e-12);
    }

    #[test]
    fn uhf_singlet_limit_matches_rhf_h2() {
        let geometry = "2
H2
H 0.0 0.0 0.0
H 0.0 0.0 0.740848
";
        let mut uhf_molecule = Molecule::new(geometry).multi(1).basis("sto-3g");
        let mut rhf_molecule = Molecule::new(geometry).multi(1).basis("sto-3g");
        let uhf = unrestricted_hartree_fock(
            &mut uhf_molecule,
            &RhfOptions {
                verbosity: 0,
                ..RhfOptions::default()
            },
        )
        .unwrap();
        let rhf = super::super::restricted_hartree_fock(
            &mut rhf_molecule,
            &RhfOptions {
                verbosity: 0,
                ..RhfOptions::default()
            },
        )
        .unwrap();
        assert!((uhf.total_energy - rhf.total_energy).abs() < 1.0e-10);
        assert!((uhf.spin_squared - 0.0).abs() < 1.0e-10);
    }

    #[test]
    fn uhf_oh_doublet_sto3g_matches_reference() {
        // Fixed UHF reference at the same 0.9697 Angstrom geometry:
        // E = -74.362637518666034 Eh and spin squared = 0.753255844314680.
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
        let result = unrestricted_hartree_fock(
            &mut hydroxyl,
            &RhfOptions {
                verbosity: 0,
                ..RhfOptions::default()
            },
        )
        .unwrap();
        assert_eq!((result.alpha_electrons, result.beta_electrons), (5, 4));
        assert!((result.total_energy - (-74.362_637_518_666_03)).abs() < 5.0e-8);
        assert!((result.spin_squared - 0.753_255_844_314_680).abs() < 5.0e-9);
    }

    #[test]
    fn spherical_uhf_mcmurchie_fallback_matches_hybrid_os_for_oh_def2_svp() {
        let geometry = "2
OH doublet
O 0.0 0.0 0.0
H 0.0 0.0 0.9697
";
        let run = |algorithm| {
            let mut molecule = Molecule::new(geometry).charge(0).multi(2).basis("def2-svp");
            unrestricted_hartree_fock(
                &mut molecule,
                &RhfOptions {
                    basis_representation: RhfBasisRepresentation::Spherical,
                    eri_algorithm: algorithm,
                    energy_tolerance: 1.0e-10,
                    density_tolerance: 1.0e-8,
                    verbosity: 0,
                    ..RhfOptions::default()
                },
            )
            .unwrap()
        };
        let mcmurchie = run(RhfEriAlgorithm::McMurchieDavidson);
        let hybrid = run(RhfEriAlgorithm::HybridObaraSaika);
        assert_eq!(mcmurchie.density.dim(), (19, 19));
        assert!((mcmurchie.total_energy - hybrid.total_energy).abs() < 1.0e-10);
    }

    #[test]
    fn spin_resolved_sad_minao_and_huckel_guesses_converge_oh() {
        use crate::hamiltonian::hartree_fock::RhfInitialGuess;

        for initial_guess in [
            RhfInitialGuess::SuperpositionAtomicDensity,
            RhfInitialGuess::MinimalBasisProjection,
            RhfInitialGuess::Huckel,
        ] {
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
            let result = unrestricted_hartree_fock(
                &mut hydroxyl,
                &RhfOptions {
                    initial_guess,
                    verbosity: 0,
                    ..RhfOptions::default()
                },
            )
            .unwrap();
            assert!(result.converged);
            assert_eq!((result.alpha_electrons, result.beta_electrons), (5, 4));
            assert!((result.total_energy - (-74.362_637_518_666_03)).abs() < 5.0e-8);
        }
    }

    #[test]
    fn stability_search_breaks_an_unstable_stretched_h2_rhf_solution() {
        let geometry = "2
stretched H2
H 0.0 0.0 0.0
H 0.0 0.0 3.0
";
        let settings = RhfOptions {
            verbosity: 0,
            ..RhfOptions::default()
        };
        let rhf = Molecule::new(geometry)
            .multi(1)
            .basis("sto-3g")
            .hartree_fock_closed_shell(&settings)
            .unwrap();
        let mut uhf_molecule = Molecule::new(geometry).multi(1).basis("sto-3g");
        let uhf = uhf_molecule
            .hartree_fock_unrestricted_from_rhf(
                &RhfOptions {
                    uhf_stability_analysis: true,
                    uhf_stability_occupied_window: 1,
                    uhf_stability_virtual_window: 1,
                    uhf_stability_rotation: 0.10,
                    uhf_stability_max_restarts: 2,
                    verbosity: 0,
                    ..RhfOptions::default()
                },
                &rhf,
            )
            .unwrap();
        assert!(uhf.total_energy < rhf.total_energy - 1.0e-3);
    }

    #[test]
    fn direct_open_shell_fock_matches_packed_uhf() {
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
                uhf_stability_analysis: false,
                verbosity: 0,
                ..RhfOptions::default()
            };
            let mut packed_molecule = Molecule::new(geometry).charge(0).multi(2).basis("cc-pvdz");
            let packed = unrestricted_hartree_fock(&mut packed_molecule, &common).unwrap();
            let mut direct_molecule = Molecule::new(geometry).charge(0).multi(2).basis("cc-pvdz");
            let direct = unrestricted_hartree_fock(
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
