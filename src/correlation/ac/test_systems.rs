//! Molecules and references shared by the AC tests.

use anyhow::Result;

use super::reference::AcReference;
use crate::correlation::casci::AbInitioCasciActiveSpace;
use crate::correlation::casscf::stability::StabilityAction;
use crate::correlation::casscf::{restricted_casscf, CasscfOptions, CasscfResult};
use crate::correlation::xtb_correlation_methods::casci::CasciOptions;
use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfBasisRepresentation, RhfOptions, RhfResult};
use crate::integrals::cholesky_eri::two_step::cholesky_two_step;
use crate::integrals::cholesky_eri::CholeskyFactors;
use crate::molecule::Molecule;

pub(super) const WATER: &str = "3
H2O
O 0.000000 0.000000 0.000000
H 0.000000 0.757000 0.587000
H 0.000000 -0.757000 0.587000
";
/// GammCor `pyscf-tests/test-ac0`: R = 2.075 bohr.
pub(super) const N2: &str = "2
N2
N 0.000000 0.000000 0.000000
N 0.000000 0.000000 1.098042712
";
/// N2 at R = 2.08 bohr (JPCL 2024 SI Tables S1, S2: ph/pp/ff AC0 by class).
pub(super) const N2_208: &str = "2
N2 R = 2.08 bohr
N 0.000000 0.000000 0.000000
N 0.000000 0.000000 1.100688599
";

pub(super) struct System {
    pub rhf: RhfResult,
    pub factors: CholeskyFactors,
    pub casscf: Option<CasscfResult>,
}

/// RHF (spherical basis), Cholesky factors to 1e-10, and optionally a tight
/// single-state CASSCF over `active` (stability off, adaptive CI off so the
/// canonicalised natural orbitals are exact).
pub(super) fn system(xyz: &str, basis: &str, active: Option<Vec<usize>>) -> Result<System> {
    let mut molecule = Molecule::new(xyz).charge(0).multi(1).basis(basis);
    let rhf = restricted_hartree_fock(
        &mut molecule,
        &RhfOptions { verbosity: 0, basis_representation: RhfBasisRepresentation::Spherical, ..RhfOptions::default() },
    )?;
    let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let factors = cholesky_two_step(eris, 1.0e-10)?;
    let casscf = match active {
        Some(active) => {
            let mut ci = CasciOptions { build_dense_hamiltonian: false, ..CasciOptions::default() };
            ci.davidson.tolerance = 1.0e-10;
            Some(restricted_casscf(
                &rhf,
                eris,
                &CasscfOptions {
                    active_space: AbInitioCasciActiveSpace::new(active),
                    ci,
                    verbosity: 0,
                    stability: StabilityAction::Off,
                    adaptive_ci_tolerance: false,
                    ..CasscfOptions::default()
                },
            )?)
        }
        None => None,
    };
    Ok(System { rhf, factors, casscf })
}

pub(super) fn reference_of(system: &System) -> Result<AcReference> {
    match &system.casscf {
        Some(casscf) => AcReference::from_casscf(casscf, &system.rhf.core_hamiltonian, &system.factors),
        None => AcReference::from_rhf(&system.rhf, &system.factors),
    }
}
