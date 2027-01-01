use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};

use crate::hamiltonian::hartree_fock::{UhfIteration, UhfResult};
use crate::integrals::ao_to_mo::transform_ao_eri_pairs_with_memory;
use crate::molecule_integrals::PackedAoEri;
use crate::numeric::memory::{array_bytes, packed_eri_bytes, MemoryBudget};

use super::energy::{evaluate_unrestricted_mp2, SpinBlock};
use super::options::UmpOptions;
use super::output::print_ump2_result;
use super::result::UmpResult;

/// Computes the canonical UHF-reference (unrestricted) MP2 correlation
/// correction.
///
/// Unlike [`crate::correlation::mp2::closed_shell_mp2`], `UhfResult` does not
/// retain packed AO ERIs (UHF has no reason to keep them once converged), so
/// the caller supplies `ao_eris` explicitly -- built in the same AO
/// representation as `reference.alpha_molecular_orbitals`/
/// `beta_molecular_orbitals` (e.g. via `molecule.build_packed_eri()`).
///
/// The three spin sectors are transformed, contracted and released in turn.
/// For `m_s = n_occ,s n_virt,s` the largest retained output has
/// `max(m_alpha², m_beta², m_alpha m_beta)` elements. Each transform charges
/// the live UHF arrays and packed AO integrals against the same byte budget
/// before sizing the half transformation, tiles and worker scratch.
pub fn unrestricted_mp2(
    reference: &UhfResult,
    ao_eris: &PackedAoEri,
    options: &UmpOptions,
) -> Result<UmpResult> {
    validate_reference(reference, ao_eris, options)?;
    let calculation_start = Instant::now();

    let budget = MemoryBudget::from_megabytes(options.max_memory_mb)?;
    let resident =
        resident_bytes(reference, ao_eris).context("UMP2 resident storage size overflow")?;
    if resident >= budget.max_bytes() {
        bail!(
            "UMP2 packed AO integrals and UHF arrays already require {resident} bytes, leaving no transform space within max_memory_mb = {} MiB",
            budget.max_memory_mb()
        );
    }
    let number_of_alpha_mos = reference.alpha_molecular_orbitals.ncols();
    let number_of_beta_mos = reference.beta_molecular_orbitals.ncols();
    let alpha = (
        &reference.alpha_molecular_orbitals,
        options.frozen_alpha_occupied_orbitals..reference.alpha_electrons,
        reference.alpha_electrons..number_of_alpha_mos,
    );
    let beta = (
        &reference.beta_molecular_orbitals,
        options.frozen_beta_occupied_orbitals..reference.beta_electrons,
        reference.beta_electrons..number_of_beta_mos,
    );
    let start = Instant::now();
    let mut transformations = Duration::ZERO;
    let components = evaluate_unrestricted_mp2(
        |spin| {
            let (left, right) = match spin {
                SpinBlock::AlphaAlpha => (&alpha, &alpha),
                SpinBlock::BetaBeta => (&beta, &beta),
                SpinBlock::AlphaBeta => (&alpha, &beta),
            };
            let before = Instant::now();
            let eris = transform_ao_eri_pairs_with_memory(
                ao_eris,
                left.clone(),
                right.clone(),
                budget,
                resident,
            )
            .with_context(|| {
                format!("UMP2 {spin:?} transformation with {resident} resident bytes")
            })?;
            transformations += before.elapsed();
            Ok(eris)
        },
        &reference.alpha_orbital_energies,
        &reference.beta_orbital_energies,
        reference.alpha_electrons,
        options.frozen_alpha_occupied_orbitals,
        reference.beta_electrons,
        options.frozen_beta_occupied_orbitals,
        options.denominator_tolerance,
    )?;
    let energy_evaluation_seconds = start
        .elapsed()
        .saturating_sub(transformations)
        .as_secs_f64();
    let integral_transformation_seconds = transformations.as_secs_f64();

    let wall_time_seconds = calculation_start.elapsed().as_secs_f64();
    let correlation_energy = components.alpha_alpha + components.beta_beta + components.alpha_beta;
    let result = UmpResult {
        reference_energy: reference.total_energy,
        alpha_alpha_correlation_energy: components.alpha_alpha,
        beta_beta_correlation_energy: components.beta_beta,
        alpha_beta_correlation_energy: components.alpha_beta,
        correlation_energy,
        total_energy: reference.total_energy + correlation_energy,
        frozen_alpha_occupied_orbitals: options.frozen_alpha_occupied_orbitals,
        frozen_beta_occupied_orbitals: options.frozen_beta_occupied_orbitals,
        correlated_alpha_occupied_orbitals: reference.alpha_electrons
            - options.frozen_alpha_occupied_orbitals,
        correlated_beta_occupied_orbitals: reference.beta_electrons
            - options.frozen_beta_occupied_orbitals,
        alpha_virtual_orbitals: number_of_alpha_mos - reference.alpha_electrons,
        beta_virtual_orbitals: number_of_beta_mos - reference.beta_electrons,
        smallest_denominator: components.smallest_denominator,
        integral_transformation_seconds,
        energy_evaluation_seconds,
        wall_time_seconds,
    };

    if options.verbosity > 0 {
        print_ump2_result(&result);
    }
    Ok(result)
}

/// Bytes occupied by the input numerical arrays throughout UMP2. Include
/// both spin channels, shared UHF matrices, the embedding snapshot if present
/// and the SCF history. The ERI count uses eightfold permutation symmetry.
/// All additions and multiplications are checked. As in other numerical
/// kernels the budget does not model allocator overhead, BLAS internals,
/// the caller's separate molecule or unrelated process allocations.
pub(super) fn resident_bytes(reference: &UhfResult, ao_eris: &PackedAoEri) -> Option<usize> {
    let elements = [
        reference.alpha_molecular_orbitals.len(),
        reference.beta_molecular_orbitals.len(),
        reference.alpha_orbital_energies.capacity(),
        reference.beta_orbital_energies.capacity(),
        reference.alpha_density.len(),
        reference.beta_density.len(),
        reference.density.len(),
        reference.alpha_fock.len(),
        reference.beta_fock.len(),
        reference.core_hamiltonian.len(),
        reference.overlap.len(),
    ]
    .into_iter()
    .try_fold(0usize, usize::checked_add)?;
    let embedding_bytes = match &reference.embedding {
        Some(field) => field.resident_bytes()?,
        None => 0,
    };
    packed_eri_bytes(ao_eris.number_of_aos())?
        .checked_add(array_bytes::<f64>(elements)?)?
        .checked_add(embedding_bytes)?
        .checked_add(array_bytes::<UhfIteration>(reference.history.capacity())?)
}

fn validate_reference(
    reference: &UhfResult,
    ao_eris: &PackedAoEri,
    options: &UmpOptions,
) -> Result<()> {
    validate_occupations(reference, options)?;
    if ao_eris.number_of_aos() != reference.alpha_molecular_orbitals.nrows() {
        bail!("UMP2 AO ERIs and molecular-orbital coefficients do not match");
    }
    Ok(())
}

/// All energy and derivative routes use the same two unrestricted
/// orbital partitions. Check counts before indexing gaps or allocating
/// a list of frozen orbitals. This check is independent of the ERI model.
pub(crate) fn validate_occupations(reference: &UhfResult, options: &UmpOptions) -> Result<()> {
    options.validate()?;
    if !reference.converged {
        bail!("UMP2 requires a converged UHF reference");
    }
    let (number_of_aos, number_of_alpha_mos) = reference.alpha_molecular_orbitals.dim();
    let (beta_aos, number_of_beta_mos) = reference.beta_molecular_orbitals.dim();
    if number_of_aos == 0 || number_of_alpha_mos == 0 || number_of_beta_mos == 0 {
        bail!("UMP2 requires nonempty alpha and beta molecular-orbital coefficients");
    }
    if beta_aos != number_of_aos {
        bail!("UMP2 alpha and beta molecular orbitals do not share an AO basis");
    }
    if reference.alpha_orbital_energies.len() != number_of_alpha_mos
        || reference.beta_orbital_energies.len() != number_of_beta_mos
    {
        bail!("UMP2 orbital energies and molecular-orbital coefficients do not match");
    }
    if reference
        .alpha_orbital_energies
        .iter()
        .chain(reference.beta_orbital_energies.iter())
        .any(|energy| !energy.is_finite())
    {
        bail!("UMP2 orbital energies must all be finite");
    }
    if reference.alpha_electrons == 0 || reference.beta_electrons == 0 {
        bail!("UMP2 requires at least one occupied alpha and beta orbital");
    }
    if reference.alpha_electrons >= number_of_alpha_mos
        || reference.beta_electrons >= number_of_beta_mos
    {
        bail!("UMP2 requires at least one virtual alpha and beta orbital");
    }
    if options.frozen_alpha_occupied_orbitals >= reference.alpha_electrons
        || options.frozen_beta_occupied_orbitals >= reference.beta_electrons
    {
        bail!("UMP2 frozen occupied counts must be smaller than the occupied electron counts");
    }
    let alpha_gap = reference.alpha_orbital_energies[reference.alpha_electrons]
        - reference.alpha_orbital_energies[reference.alpha_electrons - 1];
    let beta_gap = reference.beta_orbital_energies[reference.beta_electrons]
        - reference.beta_orbital_energies[reference.beta_electrons - 1];
    if alpha_gap <= options.denominator_tolerance || beta_gap <= options.denominator_tolerance {
        bail!("UMP2 requires a positive occupied-virtual energy gap larger than the denominator tolerance");
    }
    Ok(())
}
