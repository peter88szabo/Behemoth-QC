//! PC-NEVPT2 against ORCA 6.1.1 FIC-NEVPT2 (= Angeli's PC), class by class,
//! and its matrices against the SC classes they come from.
//!
//! References: CASCI at
//! the RHF (ROHF) orbitals, `PTMethod FIC_NEVPT2`, `D3TPre`/`D4TPre` 1e-14,
//! cc-pVDZ, no frozen core. ORCA prints each class to 1e-12 Eh.

use anyhow::Result;

use super::context::NevptContext;
use super::driver::{root_tensors, OrbitalSpaces};
use super::occupied_factors::OccupiedFactors;
use super::options::{FactorSource, NevptOptions, NevptVariant};
use super::pc_space::ContractedSpace;
use super::quasi_degenerate_tests::{casci, FORMALDEHYDE};
use super::result::NevptTimings;
use super::root_orbitals::RootCanonicaliser;
use super::state_specific::sc_nevpt2_roots;
use super::{class_ij, class_ijr, class_ir, class_rs, class_rsi, class_single_external};
use super::{pc_class_ij, pc_class_ijr, pc_class_ir, pc_class_rs, pc_class_rsi, pc_class_single_external, pc_class_single_external_vectors};
use crate::correlation::casci::AbInitioCasciActiveSpace;
use crate::correlation::casscf::casci_reference::casci_at_reference_orbitals;
use crate::correlation::casscf::open_shell::reference_from_rohf;
use crate::correlation::casscf::{CasscfOptions, CasscfResult, SpinPenalty};
use crate::correlation::xtb_correlation_methods::casci::CasciOptions;
use crate::hamiltonian::hartree_fock::{
    build_packed_eris_for_reference, restricted_open_shell_hartree_fock, RhfBasisRepresentation, RhfOptions, RhfResult,
};
use crate::integrals::cholesky_eri::two_step::cholesky_two_step;
use crate::integrals::cholesky_eri::CholeskyFactors;
use crate::molecule::Molecule;

const N2: &str = "2
N2
N 0.000000 0.000000 0.000000
N 0.000000 0.000000 1.100000
";
const NH2: &str = "3
NH2
N 0.000000 0.000000 0.000000
H 0.000000 0.801900 0.636600
H 0.000000 -0.801900 0.636600
";

fn pc_options(roots: usize) -> NevptOptions {
    NevptOptions {
        factors: FactorSource::Cholesky { threshold: 1.0e-10 },
        roots,
        variant: NevptVariant::PartiallyContracted,
        verbosity: 2,
        ..NevptOptions::default()
    }
}

/// Exact and roundoff null directions must not be inversely square-rooted.
/// A finite positive eigenvalue at the requested cutoff remains in the
/// metric when it is also above the numerical floor.
#[test]
fn pc_metric_rejects_bad_inputs_and_reports_the_independent_space() -> Result<()> {
    use ndarray::{array, Array2};
    let m = Array2::eye(2);
    for cutoff in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(ContractedSpace::new(&m, &m, cutoff).is_err());
    }
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let bad = Array2::from_diag(&array![1.0, value]);
        assert!(ContractedSpace::new(&bad, &m, 1.0e-6).is_err());
        assert!(ContractedSpace::new(&m, &bad, 1.0e-6).is_err());
    }
    let negative = Array2::from_diag(&array![1.0, -1.0e-7]);
    assert!(ContractedSpace::new(&negative, &m, 1.0e-6).is_err());
    for tiny in [-1.0e-16, 0.0, 1.0e-18] {
        let singular = Array2::from_diag(&array![1.0, tiny]);
        let space = ContractedSpace::new(&singular, &m, 1.0e-25)?;
        assert_eq!((space.functions, space.dropped), (2, 1));
        assert!((space.energy(&[2.0, 7.0], 1.0)? + 2.0).abs() < 1.0e-12);
    }
    let at_cut = Array2::from_diag(&array![1.0, 1.0e-6]);
    assert_eq!(ContractedSpace::new(&at_cut, &m, 1.0e-6)?.dropped, 0);
    let empty = ContractedSpace::new(&Array2::zeros((2, 2)), &m, 1.0e-6)?;
    assert_eq!(empty.dropped, 2);
    assert_eq!(empty.energy(&[1.0, 1.0], 0.0)?, 0.0);
    assert_eq!(empty.spin_coupled_energy(&[1.0, 0.0], &[0.0, 1.0], 0.0)?, 0.0);
    Ok(())
}

/// A one-mode metric gives exact SC and PC checks. Exercise cancellation
/// both on the molecular scale and between large terms. A resolved small
/// gap must retain the original value and sign, with no energy shift.
#[test]
fn pc_denominators_are_checked_before_both_spin_contractions() -> Result<()> {
    use ndarray::array;
    let space = ContractedSpace::new(&array![[1.0]], &array![[2.0]], 1.0e-6)?;
    for delta in [-2.0, -2.0 + 1.0e-13, -2.0 - 1.0e-13, f64::NAN, f64::INFINITY] {
        assert!(space.energy(&[1.0], delta).is_err());
        assert!(space.sc_energy(&[1.0], delta).is_err());
        assert!(space.spin_coupled_energy(&[1.0], &[2.0], delta).is_err());
        assert!(space.spin_coupled_sc_energy(&[1.0], &[2.0], delta).is_err());
    }
    let scaled = ContractedSpace::new(&array![[1.0]], &array![[1.0e8]], 1.0e-6)?;
    assert!(scaled.energy(&[1.0], -1.0e8 + 1.0e-7).is_err());
    assert!(space.energy_of(&array![f64::MAX], 1.0).is_err());
    assert!(space.energy_of(&array![1.0, 2.0], 1.0).is_err());
    assert!(space.energy(&[f64::NAN], 1.0).is_err());
    assert!(space.energy(&[], 1.0).is_err());
    assert_eq!(space.sc_energy(&[0.0], -2.0)?, 0.0);
    for delta in [-2.0 + 1.0e-8, -2.0 - 1.0e-8, 1.0] {
        assert_eq!(space.energy(&[1.0], delta)?, -1.0 / (delta + 2.0));
        assert_eq!(space.spin_coupled_energy(&[1.0], &[2.0], delta)?, -6.0 / (delta + 2.0));
    }
    Ok(())
}

/// Inject an orbital pole into a small CASCI reference. The orbital-only
/// class must return a labeled error through the public driver. The other
/// seven classes carry a metric rank in an ordinary successful calculation.
#[test]
fn pc_driver_checks_cutoff_and_propagates_the_orbital_class_pole() -> Result<()> {
    use super::driver::sc_nevpt2_with_factors;
    let (rhf, mut reference, cholesky) = casci(FORMALDEHYDE, vec![6, 7, 8], 1)?;
    let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let mut options = pc_options(1);
    options.linear_dependency = 0.0;
    assert!(sc_nevpt2_roots(&rhf, &reference, &cholesky, &options).unwrap_err().to_string().contains("linear_dependency"));
    assert!(sc_nevpt2_with_factors(&rhf, &reference, eris, &cholesky, &options).is_err());
    options.linear_dependency = 1.0e-6;
    let spaces = OrbitalSpaces::of(&reference, 0)?;
    reference.orbital_energies[spaces.virtuals[0]] = reference.orbital_energies[spaces.core[0]];
    let error = sc_nevpt2_with_factors(&rhf, &reference, eris, &cholesky, &options).unwrap_err();
    let message = format!("{error:#}");
    assert!(message.contains("Sijrs") && message.contains("denominator"), "{message}");
    Ok(())
}

/// NH2 doublet CASCI(5,4) at the ROHF orbitals.
fn doublet(n_roots: usize) -> Result<(RhfResult, CasscfResult, CholeskyFactors)> {
    let mut molecule = Molecule::new(NH2).charge(0).multi(2).basis("cc-pvdz");
    let scf = RhfOptions { verbosity: 0, basis_representation: RhfBasisRepresentation::Spherical, ..RhfOptions::default() };
    let rohf = restricted_open_shell_hartree_fock(&mut molecule, &scf)?;
    let eris = build_packed_eris_for_reference(&mut molecule, &scf);
    let space = AbInitioCasciActiveSpace::new((2..6).collect()).with_open_shell_occupations(rohf.alpha_electrons, rohf.beta_electrons);
    let rhf = reference_from_rohf(&molecule, &rohf, Some(eris))?;
    let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let mut ci = CasciOptions { build_dense_hamiltonian: false, ..CasciOptions::default() };
    ci.davidson.tolerance = 1.0e-10;
    let options = CasscfOptions {
        active_space: space,
        ci,
        state_weights: vec![1.0 / n_roots as f64; n_roots],
        spin_penalty: Some(SpinPenalty::default()),
        verbosity: 0,
        ..CasscfOptions::default()
    };
    let reference = casci_at_reference_orbitals(&rhf, eris, &options)?;
    let cholesky = cholesky_two_step(eris, 1.0e-10)?;
    Ok((rhf, reference, cholesky))
}

/// ORCA's classes in Behemoth's order: Sr Si Sijrs Sijr Srsi Srs Sij Sir
/// (ORCA Vm1_a V1_i V0_ijab V1_ija Vm1_iab Vm2_ab V2_ij V0_ia).
fn check(label: &str, rhf: &RhfResult, reference: &CasscfResult, cholesky: &CholeskyFactors, orca: &[[f64; 8]], tolerance: f64) -> Result<()> {
    let results = sc_nevpt2_roots(rhf, reference, cholesky, &pc_options(orca.len()))?;
    for (result, expected) in results.iter().zip(orca) {
        assert_eq!(result.classes.iter().filter(|class| class.pc_metric.is_some()).count(), 7);
        let mut worst = 0.0_f64;
        for (class, value) in result.classes.iter().zip(expected) {
            if let Some(rank) = class.pc_metric {
                assert!(rank.functions > 0 && rank.retained <= rank.functions);
            } else {
                assert_eq!(class.label, "Sijrs");
            }
            let diff = class.energy - value;
            println!("  {label} root {} {:<6} {:<6} {:16.12}  ORCA {:16.12}  diff {diff:+.1e}", result.root, class.label, class.class, class.energy, value);
            worst = worst.max(diff.abs());
        }
        let total: f64 = expected.iter().sum();
        println!("  {label} root {} E(2) {:.12}  ORCA {total:.12}  diff {:+.1e}", result.root, result.correlation_energy, result.correlation_energy - total);
        assert!(worst < tolerance, "{label} root {}: a class differs from ORCA by {worst:.2e}", result.root);
    }
    Ok(())
}

/// Each PC class's own `M`, `K` and coefficients, contracted as SC-NEVPT2,
/// give the SC class's energy; and PC is below SC in every class.
#[test]
fn pc_matrices_reproduce_the_sc_classes() -> Result<()> {
    for (label, (rhf, reference, cholesky)) in [
        ("H2CO CAS(4,3)", casci(FORMALDEHYDE, vec![6, 7, 8], 1)?),
        ("N2 CAS(6,6)", casci(N2, (4..10).collect(), 1)?),
        ("NH2 doublet CAS(5,4)", doublet(1)?),
    ] {
        let options = pc_options(1);
        let spaces = OrbitalSpaces::of(&reference, 0)?;
        let canonicaliser =
            RootCanonicaliser::new(&rhf, &cholesky, &reference.molecular_orbitals, &spaces.inactive, &spaces.active, &spaces.virtuals, 0, true)?;
        let mut timings = NevptTimings::default();
        let tensors = root_tensors(&reference, 0, &spaces, &options, &mut timings)?;
        let n = spaces.active.len();
        let canonical = canonicaliser.canonicalise(&ndarray::Array2::from_shape_vec((n, n), tensors.gamma.clone())?)?;
        let factors = OccupiedFactors::from_cholesky(&cholesky, &canonical.orbitals, &spaces.occupied)?;
        let ctx = NevptContext::new(
            spaces.core.clone(),
            &spaces.inactive,
            spaces.active.clone(),
            spaces.virtuals.clone(),
            canonical.energies,
            canonical.inactive_fock,
            factors,
            tensors,
            options.zero_norm,
        );
        let threshold = options.linear_dependency;
        let psi = reference.ci_vectors.column(0).to_vec();
        let first = &reference.determinants[0];
        let (n_alpha, n_beta) = (first.alpha_bits.count_ones() as usize, first.beta_bits.count_ones() as usize);
        let single = pc_class_single_external::energies(&ctx, &psi, n_alpha, n_beta, threshold)?;
        let (sc_r, sc_i) = class_single_external::energies(&ctx, &psi, n_alpha, n_beta, false)?;
        let vectors = pc_class_single_external_vectors::energies(&ctx, &psi, n_alpha, n_beta, threshold, 16000)?;
        for (class, pc, explicit) in [("Sr", single.virtual_energy.pc, vectors.virtual_energy), ("Si", single.core_energy.pc, vectors.core_energy)] {
            println!("  {label} {class:<5} PC {pc:16.12}  from (N-+1) vectors {explicit:16.12}  diff {:+.1e}", pc - explicit);
            assert!((pc - explicit).abs() < 1.0e-10, "{label} {class}: N-electron and (N-+1)-vector PC differ");
        }
        let pairs = [
            ("Sr", single.virtual_energy, sc_r),
            ("Si", single.core_energy, sc_i),
            ("Sijr", pc_class_ijr::energy(&ctx, threshold)?, class_ijr::energy(&ctx)),
            ("Srsi", pc_class_rsi::energy(&ctx, threshold)?, class_rsi::energy(&ctx)),
            ("Srs", pc_class_rs::energy(&ctx, threshold)?, class_rs::energy(&ctx)),
            ("Sij", pc_class_ij::energy(&ctx, threshold)?, class_ij::energy(&ctx)),
            ("Sir", pc_class_ir::energy(&ctx, threshold)?, class_ir::energy(&ctx)),
        ];
        for (class, pair, sc) in pairs {
            println!("  {label} {class:<5} SC {sc:16.12}  SC from the PC matrices {:16.12} (diff {:+.1e})  PC {:16.12}", pair.sc, pair.sc - sc, pair.pc);
            assert!((pair.sc - sc).abs() < 1.0e-11 * sc.abs().max(1.0e-3), "{label} {class}: PC matrices do not reproduce SC");
            assert!(pair.pc <= sc + 1.0e-12, "{label} {class}: PC above SC");
        }
    }
    Ok(())
}

#[test]
fn pc_nevpt2_matches_orca_fic_on_formaldehyde_three_roots() -> Result<()> {
    let (rhf, reference, cholesky) = casci(FORMALDEHYDE, vec![6, 7, 8], 3)?;
    let orca = [
        [-0.018414665544, -0.000020627110, -0.101168754873, -0.007826974718, -0.105113809156, -0.029877227528, -0.001309543730, -0.035542120975],
        [-0.017441456846, -0.014598134358, -0.101717682648, -0.025769457611, -0.101739600813, -0.026448058402, -0.000000000000, -0.052631847053],
        [-0.033188845361, -0.000170818589, -0.101486287861, -0.009039931994, -0.108804634677, -0.039965641414, -0.002995284640, -0.071571424693],
    ];
    check("H2CO", &rhf, &reference, &cholesky, &orca, 5.0e-8)
}

#[test]
fn pc_nevpt2_matches_orca_fic_on_n2() -> Result<()> {
    let (rhf, reference, cholesky) = casci(N2, (4..10).collect(), 1)?;
    let orca = [[
        -0.039434272653, -0.005328312032, -0.017069555897, -0.006724054015, -0.049185659371, -0.055414499871, -0.003406919580, -0.054361115220,
    ]];
    check("N2", &rhf, &reference, &cholesky, &orca, 5.0e-8)
}

/// ORCA's excited open-shell roots differ from PySCF's (and Behemoth's) SC
/// values by up to 5.4e-7 Eh; the root itself differs there, not the PC step.
/// So beyond the ground root the test is the difference of differences: each
/// class's PC deviation from ORCA equals its SC deviation from ORCA's SC run
/// on the same CASCI (`orca_qd_nevpt2_doublet/`).
#[test]
fn pc_nevpt2_matches_orca_fic_on_a_doublet() -> Result<()> {
    let (rhf, reference, cholesky) = doublet(3)?;
    let orca_pc = [
        [-0.006180418355, -0.000974411506, -0.007729614831, -0.001997983229, -0.030452272839, -0.071050775480, -0.000369469519, -0.021803944511],
        [-0.012167035896, -0.000682337673, -0.007765689379, -0.002065950567, -0.030682688226, -0.071118217859, -0.000448921692, -0.024041807338],
        [-0.019259106915, -0.000651670637, -0.007786440132, -0.002686260424, -0.028470472558, -0.069515520998, -0.000409827275, -0.031359132928],
    ];
    let orca_sc = [
        [-0.006092719321, -0.000961137037, -0.007729614831, -0.001997980832, -0.030451862657, -0.071022747813, -0.000369469519, -0.021772478113],
        [-0.011972600696, -0.000661210870, -0.007765689379, -0.002065614709, -0.030682574642, -0.071098259541, -0.000448918434, -0.023983138550],
        [-0.018851294502, -0.000649109070, -0.007786440132, -0.002686253567, -0.028469719783, -0.069482237619, -0.000409827275, -0.031208766378],
    ];
    check("NH2", &rhf, &reference, &cholesky, &orca_pc[..1], 5.0e-8)?;
    let pc = sc_nevpt2_roots(&rhf, &reference, &cholesky, &pc_options(3))?;
    let sc = sc_nevpt2_roots(&rhf, &reference, &cholesky, &NevptOptions { variant: NevptVariant::StronglyContracted, verbosity: 0, ..pc_options(3) })?;
    for root in 0..3 {
        let mut worst = 0.0_f64;
        for k in 0..8 {
            let pc_off = pc[root].classes[k].energy - orca_pc[root][k];
            let sc_off = sc[root].classes[k].energy - orca_sc[root][k];
            println!(
                "  NH2 root {root} {:<6} PC - ORCA {pc_off:+.2e}   SC - ORCA SC {sc_off:+.2e}   difference {:+.1e}",
                pc[root].classes[k].label,
                pc_off - sc_off
            );
            worst = worst.max((pc_off - sc_off).abs());
        }
        assert!(worst < 5.0e-8, "NH2 root {root}: PC deviates from ORCA by {worst:.2e} more than SC does");
    }
    Ok(())
}
