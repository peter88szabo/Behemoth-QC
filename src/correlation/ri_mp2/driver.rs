//! Frozen-core RI-MP2 on converged conventional or fitted RHF orbitals.

use std::time::Instant;

use anyhow::{bail, Result};

use crate::correlation::mp2::frozen_core::FrozenCoreOrbitalSpaces;
use crate::correlation::mp2::Mp2Result;
use crate::hamiltonian::hartree_fock::{RhfOptions, RhfResult};
use crate::integrals::ri_auxiliary_basis::RiAuxiliaryBasis;
use crate::integrals::ri_three_center::build_ri_coulomb_integrals;
use crate::molecule::Molecule;

use super::energy::evaluate_ri_mp2_energy;
use super::factors::build_active_ov_factors;
use super::metric::CoulombMetricFactor;
use super::options::RiMp2Options;
use super::output::print_ri_mp2_result;
use super::result::{RiMp2Result, RiMp2Timings};

/// Evaluates a frozen-core RI-MP2 correction on a converged RHF reference.
///
/// By default only the MP2 correlation integrals are fitted, as described
/// by Hattig, Hellweg, and Kohn, Phys. Chem. Chem. Phys. 8, 1159 (2006),
/// DOI 10.1039/B515355G, and by DiStasio et al., Journal of Computational
/// Chemistry 28, 839 (2007), DOI 10.1002/jcc.20604. For the energy-only
/// HF-RIJK RI-MP2 option, the RHF energy, orbitals and eigenvalues come
/// from the SCF fit. The correlation metric and (ia|Q) transform still use
/// their own auxiliary basis. Derivatives require a conventional reference.
pub fn closed_shell_frozen_core_ri_mp2(
    molecule: &Molecule,
    reference: &RhfResult,
    options: &RiMp2Options,
) -> Result<RiMp2Result> {
    options.validate()?;
    validate_reference(reference)?;
    let calculation_start = Instant::now();
    let selection = options.resolved_selection(molecule)?;
    let orbital_spaces = FrozenCoreOrbitalSpaces::from_selection(
        &selection,
        reference.occupied_orbitals,
        reference.molecular_orbitals.ncols(),
    )?;

    let auxiliary_basis = RiAuxiliaryBasis::load_correlation(
        molecule,
        &options.auxiliary_basis,
        reference.basis_representation,
    )?;
    let integral_start = Instant::now();
    let integrals =
        build_ri_coulomb_integrals(molecule, &auxiliary_basis, reference.basis_representation)?;
    let three_center_and_metric_seconds = integral_start.elapsed().as_secs_f64();
    if integrals.three_center.number_of_aos() != reference.molecular_orbitals.nrows() {
        bail!("RI integral AO dimension does not match the RHF reference");
    }

    let metric_start = Instant::now();
    let metric = CoulombMetricFactor::factor(&integrals.metric)?;
    let metric_factorization_seconds = metric_start.elapsed().as_secs_f64();

    let transformation_start = Instant::now();
    let factors = build_active_ov_factors(
        &integrals.three_center,
        &reference.molecular_orbitals,
        orbital_spaces.active_occupied(),
        orbital_spaces.active_virtual(),
        &metric,
        options.max_memory_mb,
    )?;
    let ao_to_mo_and_whitening_seconds = transformation_start.elapsed().as_secs_f64();

    let energy_start = Instant::now();
    let components = evaluate_ri_mp2_energy(
        &factors.whitened,
        &reference.orbital_energies,
        &orbital_spaces,
        options.denominator_tolerance,
    )?;
    let pair_energy_seconds = energy_start.elapsed().as_secs_f64();
    let correlation_energy = components.opposite_spin + components.same_spin;
    let wall_time_seconds = calculation_start.elapsed().as_secs_f64();
    let mp2 = Mp2Result {
        reference_energy: reference.total_energy,
        opposite_spin_correlation_energy: components.opposite_spin,
        same_spin_correlation_energy: components.same_spin,
        correlation_energy,
        total_energy: reference.total_energy + correlation_energy,
        frozen_occupied_orbitals: orbital_spaces.frozen_occupied().len(),
        correlated_occupied_orbitals: orbital_spaces.active_occupied().len(),
        virtual_orbitals: orbital_spaces.active_virtual().len(),
        excitation_terms: components.excitation_terms,
        smallest_denominator: components.smallest_denominator,
        integral_transformation_seconds: ao_to_mo_and_whitening_seconds,
        energy_evaluation_seconds: pair_energy_seconds,
        wall_time_seconds,
    };
    let result = RiMp2Result {
        mp2,
        auxiliary_basis: auxiliary_basis.name().to_string(),
        auxiliary_functions: auxiliary_basis.number_of_functions(),
        selection,
        orbital_spaces,
        timings: RiMp2Timings {
            three_center_and_metric_seconds,
            metric_factorization_seconds,
            ao_to_mo_and_whitening_seconds,
            pair_energy_seconds,
            wall_time_seconds,
        },
    };
    print_ri_mp2_result(&result, options);
    Ok(result)
}

impl RhfResult {
    /// Applies frozen-core correlation-only RI-MP2 to this conventional RHF reference.
    pub fn closed_shell_frozen_core_ri_mp2(
        &self,
        molecule: &Molecule,
        options: &RiMp2Options,
    ) -> Result<RiMp2Result> {
        closed_shell_frozen_core_ri_mp2(molecule, self, options)
    }
}

fn validate_reference(reference: &RhfResult) -> Result<()> {
    if !reference.converged {
        bail!("RI-MP2 requires a converged RHF reference");
    }
    let (nao, nmo) = reference.molecular_orbitals.dim();
    if nao == 0 || nmo == 0 || reference.orbital_energies.len() != nmo {
        bail!("RI-MP2 RHF orbital data are empty or inconsistent");
    }
    if reference.occupied_orbitals == 0 || reference.occupied_orbitals >= nmo {
        bail!("RI-MP2 requires occupied and virtual RHF orbitals");
    }
    Ok(())
}
