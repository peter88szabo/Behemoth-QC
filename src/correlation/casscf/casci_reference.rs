//! CASCI at the reference orbitals, in the same record a CASSCF produces.
//!
//! No orbital optimisation: the CI is solved once at the RHF orbitals and the
//! result is canonicalised (canonical inactive/virtual, natural active) like a
//! converged CASSCF. It is what NEVPT2 on a CASCI reference needs, and it is
//! the reference PySCF's CASCI-based NEVPT2 numbers are computed on.

use anyhow::Result;

use super::driver::{ci_options_for, densities_for, solve_for};
use super::generalised_fock::{orbital_gradient, OrbitalGradientInput};
use super::options::{CasscfOptions, CasscfTimings};
use super::result::CasscfResult;
use crate::hamiltonian::hartree_fock::RhfResult;
use super::integral_source::CasscfIntegralSource;
use crate::molecule_integrals::PackedAoEri;

pub fn casci_at_reference_orbitals(
    reference: &RhfResult,
    ao_eris: &dyn CasscfIntegralSource,
    options: &CasscfOptions,
) -> Result<CasscfResult> {
    let ci_options = ci_options_for(options);
    let orbitals = reference.molecular_orbitals.clone();
    let solved = solve_for(&orbitals, reference, ao_eris, options, &ci_options, None)?;
    let (rdms, energy, state_energies) = densities_for(&solved, options)?;
    let analytic = orbital_gradient(
        &OrbitalGradientInput {
            molecular_orbitals: &orbitals,
            core_hamiltonian: &reference.core_hamiltonian,
            ao_eris,
            inactive: &solved.inactive,
            active: &solved.active,
        },
        &rdms.one_particle,
        &rdms.two_particle,
    )?;
    let max_gradient = analytic.max_abs();
    let result = CasscfResult {
        energy,
        state_spin_squared: solved.spin_squared.iter().take(state_energies.len()).copied().collect(),
        state_energies,
        molecular_orbitals: orbitals,
        rdms,
        inactive_orbitals: solved.inactive.clone(),
        active_orbitals: solved.active.clone(),
        iterations: 0,
        converged: true,
        max_gradient,
        timings: CasscfTimings::default(),
        ci_vectors: solved.ci_vectors,
        determinants: solved.determinants,
        ci_blocks: solved.blocks,
        orbital_energies: Vec::new(),
        orbital_occupations: Vec::new(),
        stability: None,
    };
    if options.canonicalise {
        super::canonicalise::canonicalise(reference, ao_eris, options, result)
    } else {
        Ok(result)
    }
}
