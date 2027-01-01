//! CASSCF and SC-NEVPT2 for open-shell states, against PySCF 2.12.1.
//!
//! External references:
//! `pyscf_open_shell_refs.py` (ROHF, then `mcscf.CASSCF(mf, ncas, (n_alpha,
//! n_beta))` with `fix_spin_`) for the CASSCF energies, and
//! `pyscf_open_shell_casci_refs.py` (CASCI at the ROHF orbitals + `NEVPT(mc)`)
//! for SC-NEVPT2 class by class. cc-pVDZ, spherical, non-linear molecules (no
//! degenerate external orbitals). The NEVPT2 comparison uses CASCI because
//! PySCF's CASSCF stalls at |g| 1.5e-7 (NH2 doublet) to 8.4e-7 (quartet),
//! where E(2) still moves by 1e-6 along a soft orbital mode; at fixed orbitals
//! the references are deterministic.

use anyhow::Result;

use super::casci_reference::casci_at_reference_orbitals;
use super::driver::restricted_casscf;
use super::open_shell::reference_from_rohf;
use super::options::CasscfOptions;
use super::spin_penalty::SpinPenalty;
use super::stability::StabilityAction;
use crate::correlation::casci::AbInitioCasciActiveSpace;
use crate::correlation::nevpt2::{sc_nevpt2_roots, FactorSource, NevptOptions};
use crate::correlation::xtb_correlation_methods::casci::CasciOptions;
use crate::hamiltonian::hartree_fock::{
    build_packed_eris_for_reference, restricted_open_shell_hartree_fock, RhfBasisRepresentation, RhfOptions, RhfResult,
};
use crate::integrals::cholesky_eri::two_step::cholesky_two_step;
use crate::molecule::Molecule;

pub(super) const CH2: &str = "3
CH2
C 0.000000 0.000000 0.000000
H 0.000000 0.992800 0.464300
H 0.000000 -0.992800 0.464300
";
pub(super) const NH2: &str = "3
NH2
N 0.000000 0.000000 0.000000
H 0.000000 0.801900 0.636600
H 0.000000 -0.801900 0.636600
";

/// ROHF and the CASSCF view of it; returns the reference, the open-shell
/// active space and the ROHF energy.
pub(super) fn reference(xyz: &str, multiplicity: usize, active: Vec<usize>, spin_sector: Option<(usize, usize)>) -> Result<(RhfResult, AbInitioCasciActiveSpace, f64)> {
    let mut molecule = Molecule::new(xyz).charge(0).multi(multiplicity).basis("cc-pvdz");
    let options = RhfOptions { verbosity: 0, basis_representation: RhfBasisRepresentation::Spherical, ..RhfOptions::default() };
    let rohf = restricted_open_shell_hartree_fock(&mut molecule, &options)?;
    let eris = build_packed_eris_for_reference(&mut molecule, &options);
    let mut space = AbInitioCasciActiveSpace::new(active).with_open_shell_occupations(rohf.alpha_electrons, rohf.beta_electrons);
    if let Some((a, b)) = spin_sector {
        space = space.with_spin_sector(a, b);
    }
    Ok((reference_from_rohf(&molecule, &rohf, Some(eris))?, space, rohf.total_energy))
}

pub(super) fn options(space: AbInitioCasciActiveSpace, stability: StabilityAction) -> CasscfOptions {
    let mut ci = CasciOptions { build_dense_hamiltonian: false, ..CasciOptions::default() };
    ci.davidson.tolerance = 1.0e-10;
    CasscfOptions {
        active_space: space,
        ci,
        spin_penalty: Some(SpinPenalty::default()),
        stability,
        gradient_threshold: 1.0e-6,
        energy_threshold: 1.0e-12,
        verbosity: 0,
        ..CasscfOptions::default()
    }
}

/// CASSCF from the ROHF orbitals reaches PySCF's state (with the stability
/// restart where the first stationary point is a saddle).
fn check_casscf(
    label: &str,
    xyz: &str,
    multiplicity: usize,
    active: Vec<usize>,
    spin_sector: Option<(usize, usize)>,
    stability: StabilityAction,
    expected: (f64, f64, f64),
) -> Result<()> {
    let (rhf, space, rohf_energy) = reference(xyz, multiplicity, active, spin_sector)?;
    let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let result = restricted_casscf(&rhf, eris, &options(space, stability))?;
    let (rohf, casscf, spin_squared) = expected;
    println!(
        "  {label}: ROHF {rohf_energy:.10} (PySCF {rohf:.10})  CASSCF {:.10} (PySCF {casscf:.10}, diff {:+.1e})  <S^2> {:.6}",
        result.energy,
        result.energy - casscf,
        result.state_spin_squared[0]
    );
    assert!((rohf_energy - rohf).abs() < 1.0e-7, "{label}: ROHF");
    assert!((result.energy - casscf).abs() < 1.0e-7, "{label}: CASSCF energy");
    assert!((result.state_spin_squared[0] - spin_squared).abs() < 1.0e-6, "{label}: <S^2>");
    Ok(())
}

#[test]
fn open_shell_casscf_matches_pyscf_for_a_triplet_a_doublet_and_a_quartet() -> Result<()> {
    check_casscf("CH2 3B1 CAS(6,6)", CH2, 3, (1..7).collect(), None, StabilityAction::Off, (-38.921499211534, -38.960510806337, 2.0))?;
    // From the ROHF orbitals both doublet and quartet first stop on saddles
    // (+6.7 mEh, +64 mEh); the restart reaches PySCF's states.
    check_casscf("NH2 2B1 CAS(5,4)", NH2, 2, (2..6).collect(), None, StabilityAction::Restart, (-55.562849776709, -55.584137921927, 0.75))?;
    check_casscf("NH2 quartet CAS(5,4)", NH2, 2, (2..6).collect(), Some((4, 1)), StabilityAction::Restart, (-55.562849776709, -55.297077890178, 3.75))
}

/// SC-NEVPT2 on CASCI at the ROHF orbitals, class by class (PySCF order Sr,
/// Si, Sijrs, Sijr, Srsi, Srs, Sij, Sir).
fn check_nevpt2(label: &str, xyz: &str, multiplicity: usize, active: Vec<usize>, spin_sector: Option<(usize, usize)>, casci: f64, classes: [f64; 8]) -> Result<()> {
    let (rhf, space, _) = reference(xyz, multiplicity, active, spin_sector)?;
    let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let reference = casci_at_reference_orbitals(&rhf, eris, &options(space, StabilityAction::Off))?;
    let cholesky = cholesky_two_step(eris, 1.0e-10)?;
    let result = &sc_nevpt2_roots(
        &rhf,
        &reference,
        &cholesky,
        &NevptOptions { factors: FactorSource::Cholesky { threshold: 1.0e-10 }, verbosity: 0, ..NevptOptions::default() },
    )?[0];
    println!("  {label}: CASCI {:.10} (PySCF {casci:.10}, diff {:+.1e})", reference.energy, reference.energy - casci);
    let mut worst = 0.0_f64;
    for (class, value) in result.classes.iter().zip(classes) {
        let diff = class.energy - value;
        println!("     {:<6} {:<6} {:16.10}  PySCF {:16.10}  diff {diff:+.2e}", class.label, class.class, class.energy, value);
        worst = worst.max(diff.abs());
    }
    let total: f64 = classes.iter().sum();
    println!("     E2            {:16.10}  PySCF {total:16.10}  diff {:+.2e}", result.correlation_energy, result.correlation_energy - total);
    assert!((reference.energy - casci).abs() < 5.0e-8, "{label}: CASCI energy");
    assert!(worst < 5.0e-8, "{label}: a class differs from PySCF by {worst:.2e}");
    Ok(())
}

#[test]
fn open_shell_sc_nevpt2_matches_pyscf_for_a_triplet() -> Result<()> {
    check_nevpt2(
        "CH2 3B1 CASCI(6,6)",
        CH2,
        3,
        (1..7).collect(),
        None,
        -38.928334057956,
        [-0.034246490681, -0.000022872786, -0.000424354023, -0.000139602312, -0.001009636746, -0.050958203723, -0.000006347053, -0.000436535376],
    )
}

#[test]
fn open_shell_sc_nevpt2_matches_pyscf_for_a_doublet() -> Result<()> {
    check_nevpt2(
        "NH2 2B1 CASCI(5,4)",
        NH2,
        2,
        (2..6).collect(),
        None,
        -55.563365147151,
        [-0.006092730609, -0.000961141652, -0.007729614894, -0.001997978301, -0.030451858807, -0.071022720842, -0.000369469407, -0.021772494938],
    )
}

/// A quartet in the doublet's ROHF orbitals: the state's multiplicity comes
/// from the active spin sector, not from the reference.
#[test]
fn open_shell_sc_nevpt2_matches_pyscf_for_a_quartet() -> Result<()> {
    check_nevpt2(
        "NH2 quartet CASCI(5,4)",
        NH2,
        2,
        (2..6).collect(),
        Some((4, 1)),
        -55.233695774489,
        [-0.065172647485, -0.001388685007, -0.007706855001, -0.001841207544, -0.026748277104, -0.050176221112, -0.000000043259, -0.035018582276],
    )
}

/// UHF and unrelaxed-UMP2 natural orbitals, the open-shell CASSCF starting
/// guesses, against PySCF `mcscf.addons.make_natural_orbitals` (UHF and
/// `mp.UMP2`, all electrons): the ten largest occupations and the UMP2
/// correlation energy.
#[test]
fn uhf_and_ump2_natural_orbitals_match_pyscf() -> Result<()> {
    use crate::correlation::mp2::unrestricted_natural_orbitals::{uhf_natural_orbitals, ump2_natural_orbitals_from_factors};
    use crate::hamiltonian::hartree_fock::unrestricted_hartree_fock;
    let cases: [(&str, &str, usize, f64, [f64; 10], [f64; 10]); 2] = [
        (
            "NH2 doublet",
            NH2,
            2,
            -0.145671013487,
            [1.9999997034, 1.9996491028, 1.9989704179, 1.9974657637, 1.0000000000, 0.0025342363, 0.0010295821, 0.0003508972, 0.0000002966, 0.0],
            [1.9998853935, 1.9815062494, 1.9713804489, 1.9694906014, 0.9926106213, 0.0207680418, 0.0182884466, 0.0105558664, 0.0066821921, 0.0058734769],
        ),
        (
            "CH2 triplet",
            CH2,
            3,
            -0.095177161518,
            [1.9999989784, 1.9979572736, 1.9944448667, 1.0000000000, 1.0000000000, 0.0055551333, 0.0020427264, 0.0000010216, 0.0, 0.0],
            [1.9998567404, 1.9745677968, 1.9716061470, 0.9939397138, 0.9931136557, 0.0171789367, 0.0142937447, 0.0057723287, 0.0050446420, 0.0048756416],
        ),
    ];
    for (label, xyz, multiplicity, correlation, uhf_occupations, ump2_occupations) in cases {
        let mut molecule = Molecule::new(xyz).charge(0).multi(multiplicity).basis("cc-pvdz");
        let options = RhfOptions { verbosity: 0, basis_representation: RhfBasisRepresentation::Spherical, ..RhfOptions::default() };
        let uhf = unrestricted_hartree_fock(&mut molecule, &options)?;
        let eris = build_packed_eris_for_reference(&mut molecule, &options);
        let factors = cholesky_two_step(&eris, 1.0e-10)?;
        let from_uhf = uhf_natural_orbitals(&uhf)?;
        let from_ump2 = ump2_natural_orbitals_from_factors(&uhf, &factors)?;
        let worst = |ours: &ndarray::Array1<f64>, theirs: &[f64; 10]| ours.iter().zip(theirs).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        let (d_uhf, d_ump2) = (worst(&from_uhf.occupations, &uhf_occupations), worst(&from_ump2.occupations, &ump2_occupations));
        println!(
            "  {label}: UMP2 Ecorr {:.10} (PySCF {correlation:.10}, diff {:+.1e})  occupations: UHF worst {d_uhf:.1e}, UMP2 worst {d_ump2:.1e}  sums {:.8} {:.8}",
            from_ump2.correlation_energy,
            from_ump2.correlation_energy - correlation,
            from_uhf.occupations.sum(),
            from_ump2.occupations.sum()
        );
        assert!((from_ump2.correlation_energy - correlation).abs() < 1.0e-7, "{label}: UMP2 energy");
        assert!(d_uhf < 1.0e-6 && d_ump2 < 1.0e-6, "{label}: natural occupations differ from PySCF");
    }
    Ok(())
}

/// CASSCF on the NH2 doublet from the UHF and the UMP2 natural orbitals
/// reaches the same minimum as from the ROHF orbitals (PySCF -55.5841379219).
#[test]
fn open_shell_casscf_from_uhf_and_ump2_natural_orbitals_reaches_the_minimum() -> Result<()> {
    use super::initial_guess::reference_with_orbitals;
    use crate::correlation::mp2::unrestricted_natural_orbitals::{uhf_natural_orbitals, ump2_natural_orbitals_from_factors};
    use crate::hamiltonian::hartree_fock::unrestricted_hartree_fock;
    let (rhf, space, _) = reference(NH2, 2, (2..6).collect(), None)?;
    let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let mut molecule = Molecule::new(NH2).charge(0).multi(2).basis("cc-pvdz");
    let uhf = unrestricted_hartree_fock(
        &mut molecule,
        &RhfOptions { verbosity: 0, basis_representation: RhfBasisRepresentation::Spherical, ..RhfOptions::default() },
    )?;
    let factors = cholesky_two_step(eris, 1.0e-10)?;
    for (label, natural) in [("UHF", uhf_natural_orbitals(&uhf)?), ("UMP2", ump2_natural_orbitals_from_factors(&uhf, &factors)?)] {
        let start = reference_with_orbitals(&rhf, natural.coefficients, natural.orbital_energies)?;
        let result = restricted_casscf(&start, eris, &options(space.clone(), StabilityAction::Restart))?;
        println!("  from {label} natural orbitals: CASSCF {:.10}  ({} iterations)  diff {:+.1e}", result.energy, result.iterations, result.energy + 55.5841379219);
        assert!((result.energy - (-55.5841379219)).abs() < 1.0e-7, "{label} start: {:.10}", result.energy);
    }
    Ok(())
}

/// Several open-shell roots: a three-root doublet CASCI(5,4) of NH2 at the
/// ROHF orbitals, each root with its own canonical orbitals, against PySCF
/// `NEVPT(mc, root=i)` (`pyscf_open_shell_multiroot_refs.py`).
#[test]
fn open_shell_sc_nevpt2_matches_pyscf_for_every_root_of_a_doublet_average() -> Result<()> {
    let (rhf, space, _) = reference(NH2, 2, (2..6).collect(), None)?;
    let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let mut casci_options = options(space, StabilityAction::Off);
    casci_options.state_weights = vec![1.0 / 3.0; 3];
    let reference = casci_at_reference_orbitals(&rhf, eris, &casci_options)?;
    let cholesky = cholesky_two_step(eris, 1.0e-10)?;
    let results = sc_nevpt2_roots(
        &rhf,
        &reference,
        &cholesky,
        &NevptOptions { factors: FactorSource::Cholesky { threshold: 1.0e-10 }, roots: 3, verbosity: 0, ..NevptOptions::default() },
    )?;
    let pyscf = [(-55.563365147151, -0.140398009450), (-55.471775606559, -0.148678172760), (-55.292583515449, -0.159544192196)];
    for (result, (cas, e2)) in results.iter().zip(pyscf) {
        println!(
            "  root {}: E_CAS {:.10} (PySCF {cas:.10}, diff {:+.1e})  E2 {:.10} (PySCF {e2:.10}, diff {:+.1e})  <S^2> {:.4}",
            result.root,
            result.reference_energy,
            result.reference_energy - cas,
            result.correlation_energy,
            result.correlation_energy - e2,
            reference.state_spin_squared[result.root]
        );
        assert!((result.reference_energy - cas).abs() < 5.0e-8);
        assert!((result.correlation_energy - e2).abs() < 5.0e-8);
    }
    Ok(())
}
