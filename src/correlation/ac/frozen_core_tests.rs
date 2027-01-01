//! Frozen core in the AC (GammCor `IFlCore = 0` with `NCORE = N`): every ERPA
//! pair touching one of the `N` lowest inactive orbitals is skipped; the core
//! stays in the reference.
//!
//! The exact checks are the single-determinant limits, where AC0 is MP2 and
//! the frozen-core AC0 must be the frozen-core MP2 that Behemoth computes
//! independently (conventional MP2 on the exact integrals, UMP2):
//!
//! * RHF water/cc-pVDZ, O 1s frozen: AC0 = frozen-core MP2;
//! * UHF NH2/cc-pVDZ (spin orbitals), N 1s frozen in both spins: AC0 =
//!   frozen-core UMP2;
//! * CASSCF N2 CAS(6,6): no pair touches a frozen orbital, the frozen set is
//!   the lowest inactive orbitals, and AC0/ffAC0 run.

use anyhow::Result;

use super::driver::{ac_from_reference, restricted_ac, rhf_ac};
use super::options::AcOptions;
use super::pair_space::{PairScreening, PairSpace};
use super::reference::AcReference;
use super::test_systems::{reference_of, system, N2, WATER};
use crate::correlation::mp2::{closed_shell_mp2, Mp2Options};
use crate::correlation::ump2::{unrestricted_mp2, UmpOptions};
use crate::hamiltonian::hartree_fock::{
    build_packed_eris_for_reference, unrestricted_hartree_fock, RhfBasisRepresentation, RhfOptions,
};
use crate::integrals::cholesky_eri::two_step::cholesky_two_step;
use crate::molecule::Molecule;

const NH2: &str = "3
NH2
N 0.000000 0.000000 0.000000
H 0.000000 0.801900 0.636600
H 0.000000 -0.801900 0.636600
";

fn ac0_only(frozen_core: usize) -> AcOptions {
    AcOptions { screening: PairScreening::metric(1.0e-10), acn: None, verbosity: 0, frozen_core, ..AcOptions::default() }
}

#[test]
fn frozen_core_ac0_is_frozen_core_mp2_on_rhf_water() -> Result<()> {
    let water = system(WATER, "cc-pvdz", None)?;
    println!("  {:>8} {:>18} {:>18} {:>10}", "frozen", "AC0", "MP2", "diff");
    let mut previous = f64::NEG_INFINITY;
    for frozen in [0, 1] {
        let ac0 = rhf_ac(&water.rhf, &water.factors, &ac0_only(frozen))?.ac0.unwrap();
        let mp2 = closed_shell_mp2(&water.rhf, &Mp2Options { frozen_occupied_orbitals: frozen, ..Mp2Options::default() })?.correlation_energy;
        println!("  {frozen:>8} {ac0:>18.12} {mp2:>18.12} {:>10.1e}", ac0 - mp2);
        assert!((ac0 - mp2).abs() < 1.0e-8, "frozen {frozen}: AC0 {ac0} vs MP2 {mp2}");
        assert!(ac0 > previous, "freezing must raise the correlation energy");
        previous = ac0;
    }
    Ok(())
}

#[test]
fn frozen_core_spin_orbital_ac0_is_frozen_core_ump2_on_uhf_nh2() -> Result<()> {
    let mut molecule = Molecule::new(NH2).charge(0).multi(2).basis("cc-pvdz");
    let options = RhfOptions { verbosity: 0, basis_representation: RhfBasisRepresentation::Spherical, ..RhfOptions::default() };
    let uhf = unrestricted_hartree_fock(&mut molecule, &options)?;
    let eris = build_packed_eris_for_reference(&mut molecule, &options);
    let factors = cholesky_two_step(&eris, 1.0e-10)?;
    println!("  {:>8} {:>18} {:>18} {:>10}", "frozen", "AC0", "UMP2", "diff");
    for frozen in [0, 1] {
        let ac0 = ac_from_reference(AcReference::from_uhf(&uhf)?, &factors, &ac0_only(frozen))?.ac0.unwrap();
        let ump2 = unrestricted_mp2(
            &uhf,
            &eris,
            &UmpOptions { frozen_alpha_occupied_orbitals: frozen, frozen_beta_occupied_orbitals: frozen, ..UmpOptions::default() },
        )?
        .correlation_energy;
        println!("  {frozen:>8} {ac0:>18.12} {ump2:>18.12} {:>10.1e}", ac0 - ump2);
        assert!((ac0 - ump2).abs() < 1.0e-8, "frozen {frozen}: AC0 {ac0} vs UMP2 {ump2}");
    }
    Ok(())
}

#[test]
fn frozen_core_casscf_pairs_skip_the_core() -> Result<()> {
    let n2 = system(N2, "cc-pvdz", Some(vec![4, 5, 6, 7, 8, 9]))?;
    let casscf = n2.casscf.as_ref().unwrap();
    let reference = reference_of(&n2)?;
    let all_electron = PairSpace::build_screened(&reference, PairScreening::metric(1.0e-6))?;
    let frozen = PairSpace::build_frozen(&reference, PairScreening::metric(1.0e-6), 2)?;
    // the two lowest inactive orbitals (N 1s): the lowest Fock diagonals
    let mut inactive = reference.inactive.clone();
    inactive.sort_by(|&a, &b| reference.fock[(a, a)].total_cmp(&reference.fock[(b, b)]));
    assert_eq!(frozen.frozen, { let mut c = inactive[..2].to_vec(); c.sort(); c });
    assert!(frozen.pairs.iter().all(|p| !frozen.frozen.contains(&p.p) && !frozen.frozen.contains(&p.q)));
    let removed = all_electron.len() - frozen.len();
    let expected: usize = all_electron.pairs.iter().filter(|p| frozen.frozen.contains(&p.p) || frozen.frozen.contains(&p.q)).count();
    assert_eq!(removed, expected);
    let options = |frozen_core| AcOptions { screening: PairScreening::metric(1.0e-6), acn: None, ffac0: true, verbosity: 0, frozen_core, ..AcOptions::default() };
    let full = restricted_ac(&n2.rhf, casscf, &n2.factors, &options(0))?;
    let core = restricted_ac(&n2.rhf, casscf, &n2.factors, &options(2))?;
    println!(
        "  N2 CAS(6,6): pairs {} -> {} (removed {removed}); AC0 {:.10} -> {:.10}; ffAC0 {:.10} -> {:.10}",
        all_electron.len(),
        frozen.len(),
        full.ac0.unwrap(),
        core.ac0.unwrap(),
        full.ffac0.as_ref().unwrap().correlation,
        core.ffac0.as_ref().unwrap().correlation
    );
    assert!(core.ac0.unwrap() > full.ac0.unwrap());
    assert!(core.ffac0.as_ref().unwrap().correlation > full.ffac0.as_ref().unwrap().correlation);
    Ok(())
}
