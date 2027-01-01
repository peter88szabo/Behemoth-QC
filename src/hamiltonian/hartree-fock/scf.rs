use std::time::Instant;

use anyhow::{bail, Context, Result};
use ndarray::{Array2, Array4};

use crate::correlation::rijk::{RiJkOptions, RiJkProvider};
use crate::integrals::eri_z_transform::OsZVariant;
use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::integrals::ri_jk::GaussianBasisIdentity;
use crate::lowdin_gendiag::lowdin_orthogonalizer;
use crate::molecule::Molecule;
use crate::molecule_integrals::{PackedAoEri, PreparedMolecularOsIntegrals};
use crate::numeric::linalg::{orthonormal_commutator_error_array2, Backend, LinAlg};
use crate::numeric::memory::{array_bytes, packed_eri_bytes, MemoryBudget};
use crate::solver::fitted_correction::{print_summary, run_with_fitted_correction};
use crate::solver::restricted_scf::{
    physical_orbitals, rescue_restricted_scf, run_restricted_scf_with_kalman,
    vector_rms, RestrictedScfBuild, RestrictedScfIteration,
};
use crate::utils::calculation_output::{
    print_molecular_integral_timings, MolecularIntegralTimings,
};

use super::initial_guess::build_initial_density;
use super::matrices::{build_fock_matrix, electronic_energy, nuclear_repulsion_energy};
use super::options::{
    HartreeFockTwoElectronMode, RhfBasisRepresentation, RhfEriAlgorithm, RhfOptions,
};
use super::output::{
    print_calculation_header, print_converged, print_final_result, print_iteration,
    print_iteration_header, print_not_converged,
};

// UHF is kept in its own driver file. Declaring it here preserves the existing
// public Hartree-Fock module layout while keeping the open-shell SCF machinery
// independent from the closed-shell implementation below.
#[path = "direct_scf_start.rs"]
mod direct_scf_start;
#[path = "incremental_fock.rs"]
pub(crate) mod incremental_fock;
#[path = "open_shell_accelerator.rs"]
pub(crate) mod open_shell_accelerator;
#[path = "open_shell_eri_storage.rs"]
mod open_shell_eri_storage;
#[path = "open_shell_fock.rs"]
pub(crate) mod open_shell_fock;
#[path = "scf_initialization.rs"]
pub(crate) mod scf_initialization;
#[path = "uhf.rs"]
pub(crate) mod uhf;
#[path = "uhf_stability.rs"]
mod uhf_stability;
use super::result::{RhfIteration, RhfResult};
#[path = "rohf.rs"]
mod rohf;
pub use rohf::{restricted_open_shell_hartree_fock, RohfIteration, RohfResult};
pub(crate) use rohf::{
    build_roothaan_effective_fock, canonicalize_within_rohf_spaces, occupy_rohf_orbitals,
    common_orbital_start, rohf_level_shift, rohf_stationarity_error,
};
use scf_initialization::{
    restart_from_common_orbitals, restart_from_spin_orbitals, SpinResolvedRestart,
};
use crate::solver::fock_build_report::RijkInDirect;
use direct_scf_start::{fock_build, print_rijk_start, rijk_start_options};
use incremental_fock::IncrementalFock;
pub use uhf::{unrestricted_hartree_fock, UhfIteration, UhfResult};

/// Runs a restricted closed-shell Hartree-Fock calculation.
///
/// The molecule must already carry a molecular basis, for example through the
/// Molecule basis builder. Coordinates and all returned quantities use atomic
/// units. McMurchie-Davidson uses the complete AO ERI tensor. Obara-Saika can
/// instead evaluate screened shell quartets directly during each Fock build.
pub fn restricted_hartree_fock(molecule: &mut Molecule, options: &RhfOptions) -> Result<RhfResult> {
    let (result, _) = restricted_hartree_fock_with_prepared_integrals(molecule, options, false)?;
    record_for_dynamics(molecule, &result);
    Ok(result)
}

/// Hands the converged step to the molecule's guess history, if it has one.
///
/// A no-op outside molecular dynamics.
pub(crate) fn record_for_dynamics(molecule: &mut Molecule, result: &RhfResult) {
    crate::moldyn::scf_guess::hook::record(
        molecule,
        &result.density,
        &result.fock,
        &result.molecular_orbitals,
        &result.overlap,
        result.occupied_orbitals,
    );
}

/// Experimental energy-only RHF using the analytical OS coefficient inverse.
/// This separate entry prevents gradient/restart/other method drivers from
/// silently mixing the experimental energy kernel with production derivatives.
pub fn restricted_hartree_fock_os_z(
    molecule: &mut Molecule,
    options: &RhfOptions,
    variant: OsZVariant,
) -> Result<RhfResult> {
    if options.basis_representation != RhfBasisRepresentation::Spherical
        || !matches!(options.two_electron_mode, HartreeFockTwoElectronMode::Exact)
        || options.eri_algorithm != RhfEriAlgorithm::ObaraSaika
        || options.use_integral_direct_fock
    {
        bail!("OS-Z requires spherical closed-shell RHF, exact retained ERIs, and the pure OS setup algorithm");
    }
    let (result, _) = restricted_hartree_fock_with_prepared_integrals_and_restart(
        molecule,
        options,
        false,
        None,
        Some(variant),
    )?;
    Ok(result)
}

/// Runs RHF and retains the prepared direct-integral context for a following
/// analytical-gradient calculation.
///
/// The context contains the Schwarz bounds, shell-pair metadata, and reusable
/// Obara-Saika work buffers already built for SCF. Retaining it avoids building
pub(crate) enum PreparedRhfGradient {
    Exact(PreparedMolecularOsIntegrals),
    Rijk(RiJkProvider),
}

pub(crate) fn restricted_hartree_fock_with_prepared_integrals(
    molecule: &mut Molecule,
    options: &RhfOptions,
    retain_prepared_integrals: bool,
) -> Result<(RhfResult, Option<PreparedRhfGradient>)> {
    restricted_hartree_fock_with_prepared_integrals_and_restart(
        molecule,
        options,
        retain_prepared_integrals,
        None,
        None,
    )
}

/// Shared RHF implementation with an optional cross-method restart density.
fn restricted_hartree_fock_with_prepared_integrals_and_restart(
    molecule: &mut Molecule,
    options: &RhfOptions,
    retain_prepared_integrals: bool,
    restart: Option<SpinResolvedRestart>,
    z_variant: Option<OsZVariant>,
) -> Result<(RhfResult, Option<PreparedRhfGradient>)> {
    let calculation_start = Instant::now();
    options.validate()?;
    validate_closed_shell_system(molecule)?;

    // Flattening is performed once here so an absent basis is diagnosed before
    // the relatively expensive integral construction starts. The individual
    // integral builders repeat the operation to preserve their standalone API.
    molecule.flatten_atom_orbital_info_for_hamiltonian();
    let cartesian_number_of_aos = molecule.ao_data_flat.len();
    if cartesian_number_of_aos == 0 {
        bail!("RHF requires a molecular basis, but the molecule has no atomic orbitals");
    }
    let spherical_basis = matches!(
        options.basis_representation,
        RhfBasisRepresentation::Spherical
    )
    .then(|| MolecularSphericalBasis::new(molecule));
    let number_of_aos = spherical_basis
        .as_ref()
        .map(MolecularSphericalBasis::spherical_count)
        .unwrap_or(cartesian_number_of_aos);

    let electron_count = molecule.electron_count()?;
    let occupied_orbitals = electron_count / 2;
    if occupied_orbitals > number_of_aos {
        bail!(
            "RHF needs {occupied_orbitals} occupied orbitals but the basis has only {number_of_aos} functions"
        );
    }

    let exact_two_electron = matches!(options.two_electron_mode, HartreeFockTwoElectronMode::Exact);
    let memory_budget = MemoryBudget::from_megabytes(options.max_memory_mb)?;
    let packed_eri_storage = if exact_two_electron {
        packed_eri_bytes(number_of_aos)
            .ok_or_else(|| anyhow::anyhow!("RHF packed ERI storage size overflow"))?
    } else {
        0
    };
    let dense_eri_storage = if options.retain_ao_eri_tensor {
        let dense_elements = number_of_aos
            .checked_pow(4)
            .ok_or_else(|| anyhow::anyhow!("RHF dense ERI storage size overflow"))?;
        array_bytes::<f64>(dense_elements)
            .ok_or_else(|| anyhow::anyhow!("RHF dense ERI byte count overflow"))?
    } else {
        0
    };
    let retained_eri_storage = packed_eri_storage
        .checked_add(dense_eri_storage)
        .ok_or_else(|| anyhow::anyhow!("RHF retained ERI byte count overflow"))?;
    // Spherical bases run direct too: the Fock is built on the Cartesian
    // shells and transformed (`build_iteration_fock`). The OS z-variant only
    // changes the packed spherical transform, so it keeps the stored route.
    let direct_fock_supported = exact_two_electron
        && matches!(
            options.eri_algorithm,
            RhfEriAlgorithm::ObaraSaika | RhfEriAlgorithm::HybridObaraSaika
        )
        && z_variant.is_none()
        && !options.retain_ao_eri_tensor;
    let explicitly_direct = exact_two_electron
        && matches!(
            options.eri_algorithm,
            RhfEriAlgorithm::ObaraSaika | RhfEriAlgorithm::HybridObaraSaika
        )
        && options.use_integral_direct_fock;
    if explicitly_direct && z_variant.is_some() {
        bail!("the OS z-variant spherical transform requires retained packed ERIs; disable integral-direct Fock");
    }
    let automatically_direct = retained_eri_storage > memory_budget.max_bytes()
        && direct_fock_supported
        && !explicitly_direct;
    let use_integral_direct_fock = explicitly_direct || automatically_direct;
    if retained_eri_storage > memory_budget.max_bytes() && !use_integral_direct_fock {
        bail!(
            "RHF retained ERIs require {} MiB but max_memory_mb is {}; use Cartesian Obara-Saika direct Fock or increase the memory budget",
            retained_eri_storage.div_ceil(1024 * 1024),
            options.max_memory_mb
        );
    }

    if options.verbosity > 0 {
        print_calculation_header(
            electron_count,
            occupied_orbitals,
            number_of_aos,
            use_integral_direct_fock,
            options,
            z_variant.map(OsZVariant::name),
        );
    }

    let one_electron_integral_start = Instant::now();
    let overlap_start = Instant::now();
    let cartesian_overlap = molecule.build_overlap_matrix();
    let overlap_seconds = overlap_start.elapsed().as_secs_f64();
    let kinetic_start = Instant::now();
    let cartesian_kinetic = molecule.build_kinetic_matrix();
    let kinetic_seconds = kinetic_start.elapsed().as_secs_f64();
    let nuclear_attraction_start = Instant::now();
    let cartesian_nuclear_attraction = molecule.build_nuclear_attraction_matrix();
    let nuclear_attraction_seconds = nuclear_attraction_start.elapsed().as_secs_f64();
    let cartesian_core_hamiltonian = &cartesian_kinetic + &cartesian_nuclear_attraction;
    let basis_transformation_start = Instant::now();
    let (overlap, mut core_hamiltonian) = if let Some(basis) = &spherical_basis {
        (
            basis.transform_operator(&cartesian_overlap)?,
            basis.transform_operator(&cartesian_core_hamiltonian)?,
        )
    } else {
        (
            cartesian_overlap.clone(),
            cartesian_core_hamiltonian.clone(),
        )
    };
    crate::hamiltonian::hartree_fock::uniform_field::add_uniform_field(molecule, spherical_basis.as_ref(), &mut core_hamiltonian)?;
    let embedding = crate::embedding::prepare_scf(
        molecule,
        options.basis_representation,
        &mut core_hamiltonian,
    )?;
    let basis_transformation_seconds = basis_transformation_start.elapsed().as_secs_f64();
    let one_electron_integral_seconds = one_electron_integral_start.elapsed().as_secs_f64();
    let ao_eri_build_start = Instant::now();
    let rijk_provider = match &options.two_electron_mode {
        HartreeFockTwoElectronMode::Rijk(provider_options) => Some(
            RiJkProvider::prepare_with_memory_budget(
                molecule,
                options.basis_representation,
                provider_options,
                options.max_memory_mb,
            )
            .context("failed to prepare the RHF RI-JK provider")?,
        ),
        HartreeFockTwoElectronMode::Exact => None,
    };
    if retain_prepared_integrals {
        if let Some(provider) = &rijk_provider {
            provider.validate_gradient_metric()?;
        }
    }
    // The prepared OS context owns shell-pair data, Schwarz bounds, cached HRR
    // matrices, and its reusable work buffers throughout the complete SCF run.
    let mut direct_os_integrals = if exact_two_electron {
        match options.eri_algorithm {
            RhfEriAlgorithm::McMurchieDavidson if spherical_basis.is_some() => {
                // McMurchie-Davidson supplies Cartesian ERIs only. Reuse the
                // validated hybrid OS spherical transformation rather than
                // retaining a dimensionally invalid Cartesian packed tensor.
                Some(molecule.prepare_hybrid_obara_saika_integrals(
                    options.eri_screening_tolerance,
                    options.eri_shell_screening,
                ))
            }
            RhfEriAlgorithm::McMurchieDavidson => None,
            RhfEriAlgorithm::ObaraSaika => Some(molecule.prepare_obara_saika_integrals(
                options.eri_screening_tolerance,
                options.eri_shell_screening,
            )),
            RhfEriAlgorithm::HybridObaraSaika => {
                Some(molecule.prepare_hybrid_obara_saika_integrals(
                    options.eri_screening_tolerance,
                    options.eri_shell_screening,
                ))
            }
        }
    } else {
        None
    };

    // Packed canonical ERIs are the normal retained representation. A dense
    // Array4 is produced only when explicitly requested for compatibility.
    let packed_electron_repulsion_integrals = if exact_two_electron {
        match options.eri_algorithm {
            RhfEriAlgorithm::McMurchieDavidson if spherical_basis.is_some() => Some(
                direct_os_integrals
                    .as_mut()
                    .expect("spherical RHF fallback integrals were prepared")
                    .build_packed_eri_spherical(),
            ),
            RhfEriAlgorithm::McMurchieDavidson => Some(molecule.build_packed_eri()),
            RhfEriAlgorithm::ObaraSaika | RhfEriAlgorithm::HybridObaraSaika
                if !use_integral_direct_fock || options.retain_ao_eri_tensor =>
            {
                let engine = direct_os_integrals
                    .as_mut()
                    .expect("OS-family molecular integrals were prepared");
                Some(if spherical_basis.is_some() {
                    if let Some(variant) = z_variant {
                        engine.build_packed_eri_spherical_z(variant)
                    } else {
                        engine.build_packed_eri_spherical()
                    }
                } else {
                    engine.build_packed_eri()
                })
            }
            RhfEriAlgorithm::ObaraSaika | RhfEriAlgorithm::HybridObaraSaika => None,
        }
    } else {
        None
    };
    let electron_repulsion_integrals = if options.retain_ao_eri_tensor {
        packed_electron_repulsion_integrals
            .as_ref()
            .expect("dense ERI export requires retained packed ERIs")
            .to_tensor()
    } else {
        Array4::zeros((0, 0, 0, 0))
    };
    // Once packed ERIs are available, standalone tensor-contraction RHF does
    // not need this sizable context. Direct Fock and the combined gradient
    // entry retain it for their shell-pair and Schwarz data.
    if !use_integral_direct_fock && !retain_prepared_integrals {
        direct_os_integrals = None;
    }
    validate_integral_dimensions(
        number_of_aos,
        &overlap,
        &core_hamiltonian,
        &packed_electron_repulsion_integrals,
        &electron_repulsion_integrals,
        use_integral_direct_fock,
        rijk_provider.is_some(),
    )?;
    let ao_eri_build_seconds = ao_eri_build_start.elapsed().as_secs_f64();
    if options.verbosity > 0 {
        let eri_label = match options.two_electron_mode {
            HartreeFockTwoElectronMode::Rijk(_) => "RI-JK provider setup",
            HartreeFockTwoElectronMode::Exact if use_integral_direct_fock => {
                "Direct ERI engine setup"
            }
            HartreeFockTwoElectronMode::Exact => "Four-center AO ERI build",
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

    let scf_start = Instant::now();

    let nuclear_repulsion = nuclear_repulsion_energy(molecule)?
        + crate::hamiltonian::hartree_fock::uniform_field::nuclear_uniform_field_energy(molecule)
        + embedding.as_ref().map_or(0.0, |field| field.nuclear_energy());
    let linear_algebra = LinAlg::new(Backend::Auto)
        .context("failed to initialize the linear algebra backend for RHF")?;
    let orthogonalizer = lowdin_orthogonalizer(&overlap, options.overlap_eigenvalue_floor)
        .context("failed to construct the RHF Löwdin orthogonalizer")?;

    let initial_guess_start = Instant::now();
    // Direct builds are expensive. When the start conditions hold, RI-JK
    // iterations with an exact correction matrix replace most of them.
    let drive = match (z_variant, rijk_start_options(molecule, options, number_of_aos, restart.is_some())) {
        (None, Some(start_options)) => {
            let started = Instant::now();
            let provider = RiJkProvider::prepare_with_memory_budget(
                molecule,
                options.basis_representation,
                &RiJkOptions::default(),
                options.max_memory_mb,
            );
            match provider {
                Ok(provider) => Some((provider, started)),
                Err(error) => {
                    print_rijk_start(options, &start_options, started, Err(&error));
                    None
                }
            }
        }
        _ => None,
    };
    if options.verbosity > 0 {
        let role = if drive.is_some() { RijkInDirect::Driven } else { RijkInDirect::Off };
        fock_build(options, use_integral_direct_fock, role).print();
    }
    // During dynamics the previous steps are a far better starting point than
    // anything built from atoms, and this is the only place that knows the
    // new geometry's overlap, which the prediction needs. Outside dynamics
    // the molecule carries no history and this costs one `is_none`.
    let extrapolated = crate::moldyn::scf_guess::hook::predict(
        molecule,
        &overlap,
        &orthogonalizer,
        occupied_orbitals,
    )?;
    let mut density = (|| -> Result<Array2<f64>> {
        let density = if let Some(extrapolated) = extrapolated {
            extrapolated
        } else if let Some(restart) = restart {
            restart.validate_for(
                options.basis_representation,
                &overlap,
                occupied_orbitals,
                occupied_orbitals,
            )?;
            &restart.alpha_density + &restart.beta_density
        } else if let Some(basis) = &spherical_basis {
            let cartesian_orthogonalizer =
                lowdin_orthogonalizer(&cartesian_overlap, options.overlap_eigenvalue_floor)
                    .context("failed to construct the Cartesian initial-guess orthogonalizer")?;
            let cartesian_density = build_initial_density(
                molecule,
                &cartesian_overlap,
                &cartesian_core_hamiltonian,
                &cartesian_orthogonalizer,
                electron_count,
                options,
            )?;
            basis.project_initial_density(&cartesian_density, &overlap, electron_count)?
        } else {
            build_initial_density(
                molecule,
                &overlap,
                &core_hamiltonian,
                &orthogonalizer,
                electron_count,
                options,
            )?
        };
        Ok(density)
    })()
    .with_context(|| {
        format!(
            "failed to construct the {} RHF initial guess",
            options.initial_guess.name()
        )
    })?;
    let initial_guess_seconds = initial_guess_start.elapsed().as_secs_f64();

    let mut history = Vec::with_capacity(options.max_iterations);
    let mut fock_build_seconds = 0.0_f64;
    // Keep continuous numbering across an incremental restart or rescue.
    let record_step = |step: &RestrictedScfIteration, history: &mut Vec<RhfIteration>| {
        let record = RhfIteration {
            iteration: history.len() + 1,
            electronic_energy: step.electronic_energy,
            total_energy: step.total_energy,
            energy_change: step.energy_change,
            density_rms: step.density_rms,
            commutator_rms: step.commutator_rms,
        };
        if options.verbosity > 0 {
            print_iteration(&record);
        }
        history.push(record);
    };

    if options.verbosity > 0 {
        print_iteration_header();
    }

    let shared_options = options.restricted_scf_options();
    // Direct builds are incremental (see `incremental_fock`). The converged
    // point is confirmed with one complete build, so the final energy and Fock
    // never contain accumulated increments.
    let mut incremental = use_integral_direct_fock.then(IncrementalFock::new);
    let mut start_density = density;
    let mut check_rejected = false;
    let mut driven = None;
    if let Some((provider, started)) = drive {
        let outcome = run_with_fitted_correction(
            &linear_algebra,
            &overlap,
            &orthogonalizer,
            occupied_orbitals,
            start_density,
            nuclear_repulsion,
            &shared_options,
            (
                options.energy_tolerance.max(1.0e-7),
                options.density_tolerance.max(1.0e-6),
                options.orbital_gradient_tolerance.max(1.0e-6),
            ),
            |input, fitted| {
                let fock_build_start = Instant::now();
                let fock = build_iteration_fock(
                    &core_hamiltonian,
                    input.density,
                    &packed_electron_repulsion_integrals,
                    &mut direct_os_integrals,
                    use_integral_direct_fock,
                    fitted.then_some(&provider),
                    input.molecular_orbitals,
                    input.occupied_orbitals,
                    spherical_basis.as_ref(),
                    incremental.as_mut(),
                )?;
                fock_build_seconds += fock_build_start.elapsed().as_secs_f64();
                Ok(RestrictedScfBuild {
                    effective_matrix: fock.clone(),
                    electronic_energy: electronic_energy(input.density, &core_hamiltonian, &fock)?,
                    method_data: fock,
                })
            },
            |iteration, _| record_step(iteration, &mut history),
        )?;
        if options.verbosity > 0 {
            print_summary(
                outcome.fitted_iterations,
                outcome.exact_builds,
                outcome.solution.is_some(),
                started,
            );
        }
        driven = outcome.solution;
        start_density = outcome.density;
    }
    let scf = if let Some(solution) = driven { solution } else { loop {
        let scf = run_restricted_scf_with_kalman(
            &linear_algebra,
            &overlap,
            &orthogonalizer,
            occupied_orbitals,
            start_density.clone(),
            nuclear_repulsion,
            &shared_options,
            options.kalman_diis.as_ref(),
            |input| {
                let trial_density = input.density;
                let fock_build_start = Instant::now();
                let fock = build_iteration_fock(
                    &core_hamiltonian,
                    trial_density,
                    &packed_electron_repulsion_integrals,
                    &mut direct_os_integrals,
                    use_integral_direct_fock,
                    rijk_provider.as_ref(),
                    input.molecular_orbitals,
                    input.occupied_orbitals,
                    spherical_basis.as_ref(),
                    incremental.as_mut(),
                )?;
                fock_build_seconds += fock_build_start.elapsed().as_secs_f64();
                let electronic = electronic_energy(trial_density, &core_hamiltonian, &fock)?;
                Ok(RestrictedScfBuild {
                    effective_matrix: fock.clone(),
                    electronic_energy: electronic,
                    method_data: fock,
                })
            },
            |iteration, _| record_step(iteration, &mut history),
        );
        let mut scf = match scf {
            Ok(result) => result,
            Err(error) => {
                if options.verbosity > 0 {
                    if let Some(last) = history.last() {
                        print_not_converged(last, calculation_start.elapsed().as_secs_f64());
                    }
                }
                return Err(error);
            }
        };
        let Some(state) = incremental
            .as_mut()
            .filter(|state| scf.failure.is_none() && state.last_was_incremental())
        else {
            break scf;
        };
        state.force_full_rebuild();
        let fock_build_start = Instant::now();
        let fock = build_iteration_fock(
            &core_hamiltonian,
            &scf.density,
            &packed_electron_repulsion_integrals,
            &mut direct_os_integrals,
            use_integral_direct_fock,
            None,
            None,
            occupied_orbitals,
            spherical_basis.as_ref(),
            Some(state),
        )?;
        fock_build_seconds += fock_build_start.elapsed().as_secs_f64();
        let electronic = electronic_energy(&scf.density, &core_hamiltonian, &fock)?;
        let shift = electronic - scf.electronic_energy;
        scf.electronic_energy = electronic;
        scf.total_energy = electronic + nuclear_repulsion;
        scf.final_build = RestrictedScfBuild {
            effective_matrix: fock.clone(),
            electronic_energy: electronic,
            method_data: fock,
        };
        // A small scalar energy correction alone can hide a rotation or
        // occupation change. Recheck the *complete* Fock before publishing
        // the reference, including its canonical orbital energies in Hartree.
        let start = Instant::now();
        let commutator_rms = vector_rms(&orthonormal_commutator_error_array2(
            &linear_algebra, &scf.final_build.effective_matrix, &scf.density,
            &overlap, &orthogonalizer,
        )?);
        scf.residual_seconds += start.elapsed().as_secs_f64();
        let delta = history.iter().rev().nth(1)
            .map_or(f64::INFINITY, |previous| (scf.total_energy - previous.total_energy).abs());
        if let Some(last) = history.last_mut() {
            last.electronic_energy = electronic;
            last.total_energy = scf.total_energy;
            last.energy_change = delta;
            last.commutator_rms = commutator_rms;
        }
        let start = Instant::now();
        let verified = if shift.abs() <= options.energy_tolerance
            && delta < options.energy_tolerance
            && commutator_rms < options.orbital_gradient_tolerance
        {
            physical_orbitals(
                &linear_algebra, &scf.final_build.effective_matrix, &scf.molecular_orbitals,
                occupied_orbitals, options.density_tolerance,
            )?
        } else {
            None
        };
        scf.diagonalization_seconds += start.elapsed().as_secs_f64();
        let accepted = verified.is_some();
        if options.verbosity > 0 {
            print_complete_rebuild_check(shift, accepted);
        }
        if let Some((energies, orbitals)) = verified {
            scf.orbital_energies = energies;
            scf.molecular_orbitals = orbitals;
            break scf;
        }
        // The complete matrix is the new reference: later increments start from
        // the converged density and are tiny. Fall back to complete builds
        // only if a second check fails.
        if std::mem::replace(&mut check_rejected, true) {
            incremental = None;
        }
        start_density = scf.density;
    } };
    if options.verbosity > 0 {
        if let Some(state) = &incremental {
            print_direct_build_counts(state);
        }
    }
    // Rescue and verification both use complete builds. Otherwise a final
    // energy or denominator could retain drift from incremental updates.
    let scf = if let Some(message) = &scf.failure {
        if options.verbosity > 0 {
            if let Some(last) = history.last() {
                print_not_converged(last, calculation_start.elapsed().as_secs_f64());
            }
        }
        if !options.scf_direct_minimisation_fallback {
            bail!("{message}");
        }
        rescue_restricted_scf(
            &linear_algebra,
            &overlap,
            &orthogonalizer,
            occupied_orbitals,
            nuclear_repulsion,
            &shared_options,
            options.verbosity,
            scf,
            |input| {
                let start = Instant::now();
                let fock = build_iteration_fock(
                    &core_hamiltonian,
                    input.density,
                    &packed_electron_repulsion_integrals,
                    &mut direct_os_integrals,
                    use_integral_direct_fock,
                    rijk_provider.as_ref(),
                    input.molecular_orbitals,
                    occupied_orbitals,
                    spherical_basis.as_ref(),
                    None,
                )?;
                fock_build_seconds += start.elapsed().as_secs_f64();
                Ok(RestrictedScfBuild {
                    electronic_energy: electronic_energy(input.density, &core_hamiltonian, &fock)?,
                    effective_matrix: fock.clone(),
                    method_data: fock,
                })
            },
            |step, _| record_step(step, &mut history),
        )?
    } else {
        scf
    };
    store_wavefunction_on_molecule(
        molecule,
        scf.total_energy,
        occupied_orbitals,
        &scf.orbital_energies,
        &scf.molecular_orbitals,
    );
    let scf_seconds = scf_start.elapsed().as_secs_f64();
    let scf_solver_seconds = (scf_seconds - fock_build_seconds).max(0.0);
    let wall_time_seconds = calculation_start.elapsed().as_secs_f64();
    let result = RhfResult {
        embedding,
        basis_representation: options.basis_representation,
        two_electron_mode: options.two_electron_mode.clone(),
        reference_identity: GaussianBasisIdentity::for_scf(molecule, options.basis_representation),
        converged: true,
        total_energy: scf.total_energy,
        electronic_energy: scf.electronic_energy,
        nuclear_repulsion_energy: nuclear_repulsion,
        occupied_orbitals,
        orbital_energies: scf.orbital_energies,
        molecular_orbitals: scf.molecular_orbitals,
        density: scf.density,
        fock: scf.final_build.method_data,
        core_hamiltonian,
        overlap,
        ao_electron_repulsion_integrals: electron_repulsion_integrals,
        packed_ao_electron_repulsion_integrals: packed_electron_repulsion_integrals,
        iterations: history.len(),
        one_electron_integral_seconds,
        ao_eri_build_seconds,
        initial_guess_seconds,
        scf_seconds,
        fock_build_seconds,
        fock_diagonalization_seconds: scf.diagonalization_seconds,
        scf_solver_seconds,
        wall_time_seconds,
        history,
    };
    if options.verbosity > 0 {
        let final_iteration = result
            .history
            .last()
            .expect("RHF converged without history");
        print_converged(final_iteration, wall_time_seconds);
        print_final_result(&result);
    }
    let prepared = if retain_prepared_integrals {
        match rijk_provider {
            Some(provider) => Some(PreparedRhfGradient::Rijk(provider)),
            None => direct_os_integrals.map(PreparedRhfGradient::Exact),
        }
    } else {
        None
    };
    Ok((result, prepared))
}

impl Molecule {
    /// Convenience method for running the public closed-shell RHF driver.
    pub fn hartree_fock_closed_shell(&mut self, options: &RhfOptions) -> Result<RhfResult> {
        restricted_hartree_fock(self, options)
    }

    /// Restarts RHF from spatial orbitals of a preceding RHF calculation.
    pub fn hartree_fock_closed_shell_from_rhf(
        &mut self,
        options: &RhfOptions,
        source: &RhfResult,
    ) -> Result<RhfResult> {
        let occupied = self.electron_count()? / 2;
        let restart = restart_from_common_orbitals(
            source.basis_representation,
            &source.molecular_orbitals,
            occupied,
            occupied,
        )?;
        let (result, _) = restricted_hartree_fock_with_prepared_integrals_and_restart(
            self,
            options,
            false,
            Some(restart),
            None,
        )?;
        Ok(result)
    }

    /// Starts RHF from common orbitals of a converged ROHF calculation.
    pub fn hartree_fock_closed_shell_from_rohf(
        &mut self,
        options: &RhfOptions,
        source: &RohfResult,
    ) -> Result<RhfResult> {
        let occupied = self.electron_count()? / 2;
        let restart = restart_from_common_orbitals(
            source.basis_representation,
            &source.molecular_orbitals,
            occupied,
            occupied,
        )?;
        let (result, _) = restricted_hartree_fock_with_prepared_integrals_and_restart(
            self,
            options,
            false,
            Some(restart),
            None,
        )?;
        Ok(result)
    }

    /// Starts RHF from independent orbitals of a converged UHF calculation.
    pub fn hartree_fock_closed_shell_from_uhf(
        &mut self,
        options: &RhfOptions,
        source: &UhfResult,
    ) -> Result<RhfResult> {
        let occupied = self.electron_count()? / 2;
        let restart = restart_from_spin_orbitals(
            source.basis_representation,
            &source.alpha_molecular_orbitals,
            &source.beta_molecular_orbitals,
            occupied,
            occupied,
        )?;
        let (result, _) = restricted_hartree_fock_with_prepared_integrals_and_restart(
            self,
            options,
            false,
            Some(restart),
            None,
        )?;
        Ok(result)
    }
}

/// Enforces the electron and spin restrictions of a spatial-orbital RHF wavefunction.
fn validate_closed_shell_system(molecule: &Molecule) -> Result<()> {
    if molecule.multi != 1 {
        bail!(
            "closed-shell RHF requires multiplicity 1, but the molecule has multiplicity {}",
            molecule.multi
        );
    }
    let electron_count = molecule.electron_count()?;
    if electron_count % 2 != 0 {
        bail!("closed-shell RHF requires an even electron count, but found {electron_count}");
    }
    Ok(())
}

/// Checks dimensions and the availability of the selected ERI representation.
fn validate_integral_dimensions(
    number_of_aos: usize,
    overlap: &Array2<f64>,
    core_hamiltonian: &Array2<f64>,
    packed_eris: &Option<PackedAoEri>,
    dense_eris: &Array4<f64>,
    use_integral_direct_fock: bool,
    use_rijk: bool,
) -> Result<()> {
    if overlap.dim() != (number_of_aos, number_of_aos) {
        bail!("RHF overlap matrix has an unexpected dimension");
    }
    if core_hamiltonian.dim() != (number_of_aos, number_of_aos) {
        bail!("RHF core Hamiltonian has an unexpected dimension");
    }
    if !use_integral_direct_fock
        && !use_rijk
        && packed_eris
            .as_ref()
            .map(|eris| eris.number_of_aos() != number_of_aos)
            .unwrap_or(true)
    {
        bail!("tensor-driven RHF requires packed AO ERIs");
    }
    if !dense_eris.is_empty()
        && dense_eris.dim() != (number_of_aos, number_of_aos, number_of_aos, number_of_aos)
    {
        bail!("RHF dense ERI export has an unexpected dimension");
    }
    Ok(())
}

/// Selects packed canonical contraction or screened integral-direct OS Fock.
#[allow(clippy::too_many_arguments)]
fn build_iteration_fock(
    core_hamiltonian: &Array2<f64>,
    density: &Array2<f64>,
    packed_eris: &Option<PackedAoEri>,
    direct_os_integrals: &mut Option<PreparedMolecularOsIntegrals>,
    use_integral_direct_fock: bool,
    rijk_provider: Option<&RiJkProvider>,
    molecular_orbitals: Option<&Array2<f64>>,
    occupied_orbitals: usize,
    spherical_basis: Option<&MolecularSphericalBasis>,
    incremental: Option<&mut IncrementalFock>,
) -> Result<Array2<f64>> {
    if let Some(provider) = rijk_provider {
        // The very first SCF Fock build (before any orbitals exist) has no
        // occupied-orbital coefficients to fit exchange from; it is used
        // only to diagonalize into a first set of orbitals, so a
        // Coulomb-only bootstrap build is correct and harmless here -- every
        // later iteration has real orbitals (`RhfOptions::validate` rejects
        // damping/Broyden settings that would prevent that).
        let build = match molecular_orbitals {
            Some(orbitals) => {
                let occupied_columns = (0..occupied_orbitals).collect::<Vec<_>>();
                provider.build_restricted(density, orbitals, &occupied_columns, 1.0)?
            }
            None => provider.build_restricted(density, density, &[], 0.0)?,
        };
        return Ok(core_hamiltonian + &build.matrix);
    }
    if use_integral_direct_fock {
        let engine = direct_os_integrals
            .as_mut()
            .context("integral-direct OS data were not prepared")?;
        let mut two_electron = |densities: &[Array2<f64>]| -> Result<Vec<Array2<f64>>> {
            Ok(vec![direct_two_electron_matrix(
                engine,
                &densities[0],
                spherical_basis,
            )?])
        };
        let g = match incremental {
            Some(state) => state.build(&[density], &mut two_electron)?,
            None => two_electron(std::slice::from_ref(density))?,
        };
        return Ok(core_hamiltonian + &g[0]);
    }

    build_fock_matrix(
        core_hamiltonian,
        density,
        packed_eris
            .as_ref()
            .context("packed AO ERIs were not retained for tensor-driven RHF")?,
    )
}

/// Reports the complete rebuild that confirms an incrementally converged SCF.
pub(crate) fn print_complete_rebuild_check(shift: f64, accepted: bool) {
    if accepted {
        println!(
            "Complete direct rebuild at convergence: energy changes by {shift:.3e} Eh (accepted)"
        );
    } else {
        println!(
            "Complete direct rebuild at convergence: energy changes by {shift:.3e} Eh; \
             the SCF continues from the complete matrix"
        );
    }
}

/// Reports how many direct Fock builds were complete and how many incremental.
pub(crate) fn print_direct_build_counts(state: &IncrementalFock) {
    println!(
        "Direct Fock builds:      {} complete, {} incremental (complete rebuild every {})",
        state.full_builds,
        state.incremental_builds,
        incremental_fock::FULL_REBUILD_EVERY
    );
}

/// Two-electron matrix G[P] = J[P] - K[P]/2 from the direct shell-quartet engine.
///
/// The engine works on Cartesian shells. For pure spherical functions the
/// density is back-transformed, G is built there and transformed back, so a
/// density difference goes through exactly the same linear map.
fn direct_two_electron_matrix(
    engine: &mut PreparedMolecularOsIntegrals,
    density: &Array2<f64>,
    spherical_basis: Option<&MolecularSphericalBasis>,
) -> Result<Array2<f64>> {
    if let Some(basis) = spherical_basis {
        let cartesian_density = basis.back_transform_density(density)?;
        let zero = Array2::<f64>::zeros(cartesian_density.dim());
        let cartesian_g = engine.build_direct_fock(&zero, &cartesian_density)?;
        return basis.transform_operator(&cartesian_g);
    }
    let zero = Array2::<f64>::zeros(density.dim());
    engine.build_direct_fock(&zero, density)
}

/// Mirrors a converged wavefunction into the molecule's established result fields.
fn store_wavefunction_on_molecule(
    molecule: &mut Molecule,
    total_energy: f64,
    occupied_orbitals: usize,
    orbital_energies: &[f64],
    molecular_orbitals: &Array2<f64>,
) {
    molecule.energy = total_energy;
    molecule.moenergy = orbital_energies.to_vec();
    molecule.moocc = (0..orbital_energies.len())
        .map(|orbital| if orbital < occupied_orbitals { 2 } else { 0 })
        .collect();
    molecule.mocoeff = molecular_orbitals.iter().copied().collect();
}

#[cfg(test)]
mod restart_tests {
    use super::*;

    const H2: &str = "2
H2
H 0.0 0.0 0.0
H 0.0 0.0 0.740848
";

    fn molecule(multiplicity: usize) -> Molecule {
        Molecule::new(H2)
            .charge(0)
            .multi(multiplicity)
            .basis("sto-3g")
    }

    fn options() -> RhfOptions {
        RhfOptions {
            verbosity: 0,
            ..RhfOptions::default()
        }
    }

    #[test]
    fn every_hf_driver_accepts_every_hf_result_as_a_restart() {
        let settings = options();
        let rhf = molecule(1)
            .hartree_fock_closed_shell(&settings)
            .expect("source RHF converges");
        let rohf = molecule(3)
            .hartree_fock_restricted_open_shell(&settings)
            .expect("source ROHF converges");
        let uhf = molecule(3)
            .hartree_fock_unrestricted(&settings)
            .expect("source UHF converges");

        assert!(
            molecule(1)
                .hartree_fock_closed_shell_from_rhf(&settings, &rhf)
                .unwrap()
                .converged
        );
        assert!(
            molecule(1)
                .hartree_fock_closed_shell_from_rohf(&settings, &rohf)
                .unwrap()
                .converged
        );
        assert!(
            molecule(1)
                .hartree_fock_closed_shell_from_uhf(&settings, &uhf)
                .unwrap()
                .converged
        );

        assert!(
            molecule(3)
                .hartree_fock_restricted_open_shell_from_rhf(&settings, &rhf)
                .unwrap()
                .converged
        );
        assert!(
            molecule(3)
                .hartree_fock_restricted_open_shell_from_rohf(&settings, &rohf)
                .unwrap()
                .converged
        );
        assert!(
            molecule(3)
                .hartree_fock_restricted_open_shell_from_uhf(&settings, &uhf)
                .unwrap()
                .converged
        );

        assert!(
            molecule(3)
                .hartree_fock_unrestricted_from_rhf(&settings, &rhf)
                .unwrap()
                .converged
        );
        assert!(
            molecule(3)
                .hartree_fock_unrestricted_from_rohf(&settings, &rohf)
                .unwrap()
                .converged
        );
        assert!(
            molecule(3)
                .hartree_fock_unrestricted_from_uhf(&settings, &uhf)
                .unwrap()
                .converged
        );
    }
}
