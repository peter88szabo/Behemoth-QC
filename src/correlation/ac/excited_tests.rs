//! Excited-state (state-specific) AC on singlet CASSCF roots.
//!
//! * the per-root reference path reproduces the ground-state path (root 0 of a
//!   one-state CASSCF: AC0, ffAC0, ACn identical);
//! * on the excited roots of a state average: ACn(1) = AC0 (the projected,
//!   kept-mode response is internally consistent) and the production pp class
//!   IIIa equals the dense spin-orbital one (va/oa sectors), which tests the
//!   ffAC0 Fock term where `f_ia != 0`; SC-NEVPT2 on the same roots for
//!   comparison;
//! * ethene 1^1B1u from state-specific CASSCF(2,2) against JCTC 2026 SI Table S3.

use anyhow::Result;

use super::acn::AcnOptions;
use super::driver::{print_excitation_table, restricted_ac, restricted_ac_root};
use super::ffac0::pp_class_iiia;
use super::integral_classes::IntegralClass;
use super::mo_factors::MoFactors;
use super::options::AcOptions;
use super::pair_space::{PairScreening, PairSpace};
use super::pp_dense::{dense_pp_problem, dense_ppac0, PpPairSpace, PpSector};
use super::reference::AcReference;
use super::test_systems::{system, N2};
use super::zero_coupling::ZeroCoupling;
use crate::correlation::casci::AbInitioCasciActiveSpace;
use crate::correlation::casscf::spin_penalty::SpinPenalty;
use crate::correlation::casscf::stability::StabilityAction;
use crate::correlation::casscf::{restricted_casscf, CasscfOptions, CasscfResult};
use crate::correlation::nevpt2::{sc_nevpt2_roots, NevptOptions};
use crate::correlation::xtb_correlation_methods::casci::CasciOptions;
use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfBasisRepresentation, RhfOptions, RhfResult};
use crate::integrals::cholesky_eri::two_step::cholesky_two_step;
use crate::integrals::cholesky_eri::CholeskyFactors;
use crate::molecule::Molecule;

const HARTREE_TO_EV: f64 = 27.211_386_245_988;

const FORMALDEHYDE: &str = "4
formaldehyde
C 0.000000 0.000000 0.000000
O 0.000000 0.000000 1.208000
H 0.000000 0.943000 -0.587000
H 0.000000 -0.943000 -0.587000
";

/// Ethene, MP2/6-31G*-type geometry (C=C 1.336, C-H 1.085 A, HCC 121.2 deg),
/// molecular plane yz -- close to, not identical with, the Schreiber et al.
/// geometry of the JCTC 2026 benchmark.
const ETHENE: &str = "6
ethene
C 0.000000 0.000000 0.668000
C 0.000000 0.000000 -0.668000
H 0.000000 0.928100 1.230000
H 0.000000 -0.928100 1.230000
H 0.000000 0.928100 -1.230000
H 0.000000 -0.928100 -1.230000
";

/// RHF, Cholesky 1e-10 and a singlet CASSCF with the given root weights
/// (state average, or one-hot with root tracking for a state-specific root).
fn casscf(xyz: &str, basis: &str, active: Vec<usize>, weights: Vec<f64>) -> Result<(RhfResult, CasscfResult, CholeskyFactors)> {
    let mut molecule = Molecule::new(xyz).charge(0).multi(1).basis(basis);
    let rhf = restricted_hartree_fock(
        &mut molecule,
        &RhfOptions { verbosity: 0, basis_representation: RhfBasisRepresentation::Spherical, ..RhfOptions::default() },
    )?;
    let factors = cholesky_two_step(rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap(), 1.0e-10)?;
    let mut ci = CasciOptions { build_dense_hamiltonian: false, ..CasciOptions::default() };
    ci.davidson.tolerance = 1.0e-10;
    let one_hot = weights.iter().filter(|w| **w > 0.0).count() == 1 && weights.len() > 1;
    let result = restricted_casscf(
        &rhf,
        &factors,
        &CasscfOptions {
            active_space: AbInitioCasciActiveSpace::new(active),
            ci,
            state_weights: weights,
            spin_penalty: Some(SpinPenalty::default()),
            root_tracking: one_hot,
            verbosity: 0,
            stability: StabilityAction::Off,
            adaptive_ci_tolerance: false,
            ..CasscfOptions::default()
        },
    )?;
    Ok((rhf, result, factors))
}

fn ac_options() -> AcOptions {
    AcOptions {
        screening: PairScreening::metric(1.0e-6),
        ffac0: true,
        acn: Some(AcnOptions { max_order: 10, frequency_points: 48, frequency_scale: 1.0 }),
        verbosity: 0,
        ..AcOptions::default()
    }
}

#[test]
fn root_path_reproduces_the_ground_state_path() -> Result<()> {
    let n2 = system(N2, "cc-pvdz", Some(vec![4, 5, 6, 7, 8, 9]))?;
    let casscf = n2.casscf.as_ref().unwrap();
    let options = ac_options();
    let ground = restricted_ac(&n2.rhf, casscf, &n2.factors, &options)?;
    let root = restricted_ac_root(&n2.rhf, casscf, 0, &n2.factors, &options, 0)?;
    let pairs = [
        ("AC0", ground.ac0.unwrap(), root.ac0.unwrap()),
        ("ffAC0", ground.ffac0.unwrap().correlation, root.ffac0.unwrap().correlation),
        ("ACn(10)", ground.acn.as_ref().unwrap().correlation(), root.acn.as_ref().unwrap().correlation()),
    ];
    println!("  N2 CAS(6,6)/cc-pVDZ, one-state CASSCF: ground-state path vs root path (root 0)");
    let mut worst = 0.0_f64;
    for (label, a, b) in pairs {
        println!("  {label:<8} {a:+.12} {b:+.12} {:+.1e}", b - a);
        worst = worst.max((a - b).abs());
    }
    assert!(worst < 1.0e-8, "the root path differs from the ground-state path by {worst:e}");
    assert_eq!(root.discarded_active_modes.total(), 0);
    Ok(())
}

#[test]
fn excited_roots_of_a_state_average_are_internally_consistent() -> Result<()> {
    let (rhf, sa, factors) = casscf(FORMALDEHYDE, "cc-pvdz", vec![6, 7, 8], vec![1.0 / 3.0; 3])?;
    // metric 1e-2: with the near-null pairs of the 1.9995-occupied active
    // orbital kept, ACn diverges on root 0 (diagnose_acn_series_on_formaldehyde_roots)
    let options = AcOptions { screening: PairScreening::metric(1.0e-2), ..ac_options() };
    let roots = 3;
    let mut results = Vec::new();
    println!("  formaldehyde SA(3)-CASSCF(4,3)/cc-pVDZ");
    println!("  {:>4} {:>10} {:>18} {:>18} {:>9} {:>18} {:>18} {:>9} {:>6}", "root", "max|f_ia|", "AC0", "ACn(1)", "diff", "pp IIIa dense", "pp IIIa prod.", "diff", "disc.");
    for root in 0..roots {
        let reference = AcReference::from_casscf_root(&rhf, &sa, root, &factors, 0)?;
        let result = restricted_ac_root(&rhf, &sa, root, &factors, &options, 0)?;
        let ac0 = result.ac0.unwrap();
        let acn1 = result.acn.as_ref().unwrap().acn[0];

        let all: Vec<usize> = (0..reference.number_of_orbitals()).collect();
        let mo = MoFactors::transform(&factors, &reference.orbitals, &all, &all)?;
        let pp_pairs = PpPairSpace::build_sectors(&reference, 1.0e-2, &[PpSector::Va, PpSector::Ao]);
        let problem = dense_pp_problem(&reference, &pp_pairs, &mo.dense_four_index())?;
        let dense = dense_ppac0(&pp_pairs, &problem)?.classes.get(&IntegralClass::IIIa).copied().unwrap_or(0.0);
        let pairs = PairSpace::build_screened(&reference, options.screening)?;
        let active = MoFactors::transform(&factors, &reference.orbitals, &reference.active, &reference.active)?.dense_four_index();
        let zero = ZeroCoupling::build(&reference, &pairs, &active)?;
        let production = pp_class_iiia(&reference, &pairs, &zero, &mo)?.pp_iiia;
        println!(
            "  {root:>4} {:>10.1e} {ac0:>18.12} {acn1:>18.12} {:>+9.1e} {dense:>18.12} {production:>18.12} {:>+9.1e} {:>6}",
            reference.inactive_virtual_coupling,
            acn1 - ac0,
            production - dense,
            result.discarded_active_modes.total()
        );
        let traces = &result.acn.as_ref().unwrap().order_traces;
        println!("       ACn order traces: {}", traces.iter().map(|t| format!("{t:+.2e}")).collect::<Vec<_>>().join(" "));
        assert!((acn1 - ac0).abs() < 1.0e-9, "root {root}: ACn(1) differs from AC0");
        // Roots 0 and 1 converge geometrically (trace ratios ~0.6-0.8). Root 2
        // diverges: its traces grow 1.53, 1.049, 1.26 per order at n = 8-10
        // (geometric mean 1.26). The earlier per-ratio test let it through on
        // the 1.049 and this assertion encoded that miss (2026-10-03).
        let status = result.acn_status.unwrap();
        if root < 2 {
            assert!(
                !matches!(status, super::AcnStatus::Diverging { .. }),
                "root {root}: {status:?}"
            );
        } else {
            assert!(
                matches!(status, super::AcnStatus::Diverging { .. }),
                "root 2: {status:?}"
            );
        }
        assert_eq!(result.total_acn().is_some(), status.usable());
        assert!((production - dense).abs() < 1.0e-9, "root {root}: production pp IIIa differs from the dense path");
        results.push(result);
    }
    print_excitation_table(&results);
    let nevpt2 = sc_nevpt2_roots(&rhf, &sa, &factors, &NevptOptions { roots, verbosity: 0, ..NevptOptions::default() })?;
    print!("  SC-NEVPT2 (same roots, state-specific orbital energies), excitation energies/eV:");
    for r in &nevpt2[1..] {
        print!(" {:.4}", (r.total_energy - nevpt2[0].total_energy) * HARTREE_TO_EV);
    }
    println!();
    Ok(())
}

/// JCTC 2026, 22, 912, SI Table S3, ethene 1^1B1u (SS-CAS, TZVP), eV.
const PAPER_FFAC0: f64 = 8.49;
const PAPER_PHAC0: f64 = 9.51;
const PAPER_PPAC0: f64 = 8.88;
const PAPER_NEVPT2: f64 = 8.49;
const CC3: f64 = 8.37;

#[test]
fn ethene_v_state_against_the_jctc_2026_table() -> Result<()> {
    // Ground state and 1^1B1u, each from its own state-specific CASSCF(2,2).
    let (rhf, ground, factors) = casscf(ETHENE, "def2-tzvp", vec![7, 8], vec![1.0])?;
    let (_, excited, _) = casscf(ETHENE, "def2-tzvp", vec![7, 8], vec![0.0, 1.0])?;
    let options = AcOptions { acn: None, ..ac_options() };
    let g = restricted_ac_root(&rhf, &ground, 0, &factors, &options, 0)?;
    let e = restricted_ac_root(&rhf, &excited, 1, &factors, &options, 0)?;
    let ng = sc_nevpt2_roots(&rhf, &ground, &factors, &NevptOptions { roots: 1, verbosity: 0, ..NevptOptions::default() })?;
    let ne = sc_nevpt2_roots(&rhf, &excited, &factors, &NevptOptions { roots: 2, verbosity: 0, ..NevptOptions::default() })?;
    let ev = |a: f64, b: f64| (a - b) * HARTREE_TO_EV;
    let cas = ev(excited.state_energies[1], ground.state_energies[0]);
    let ac0 = ev(e.total_ac0().unwrap(), g.total_ac0().unwrap());
    let ffac0 = ev(e.total_ffac0().unwrap(), g.total_ffac0().unwrap());
    let nevpt2 = ev(ne[1].total_energy, ng[0].total_energy);
    println!("  ethene 1^1B1u, SS-CASSCF(2,2) (<S^2> root 1 = {:.2e}), Behemoth def2-TZVP vs JCTC 2026 SI Table S3 (TZVP)", excited.state_spin_squared[1]);
    println!("  {:<10} {:>10} {:>10} {:>10}", "method", "Behemoth", "paper", "diff");
    println!("  {:<10} {:>10.3} {:>10} {:>10}", "CASSCF", cas, "-", "-");
    for (label, ours, paper) in [("SS-NEVPT2", nevpt2, PAPER_NEVPT2), ("phAC0", ac0, PAPER_PHAC0), ("ffAC0", ffac0, PAPER_FFAC0)] {
        println!("  {label:<10} {ours:>10.3} {paper:>10.2} {:>+10.3}", ours - paper);
    }
    println!("  (paper ppAC0 {PAPER_PPAC0:.2}, CC3 {CC3:.2}; discarded active modes: ground {}, excited {})", g.discarded_active_modes.total(), e.discarded_active_modes.total());
    // the published pattern: phAC0 well above ffAC0, ffAC0 close to NEVPT2
    assert!(ac0 - ffac0 > 0.5, "phAC0 should overestimate the V state relative to ffAC0");
    assert!((ffac0 - nevpt2).abs() < 0.3);
    Ok(())
}

/// Diagnostic (ignored): where the ACn series diverges on excited/SA roots --
/// pair screening vs state-averaged vs state-specific orbitals.
#[test]
#[ignore]
fn diagnose_acn_series_on_formaldehyde_roots() -> Result<()> {
    let (rhf, sa, factors) = casscf(FORMALDEHYDE, "cc-pvdz", vec![6, 7, 8], vec![1.0 / 3.0; 3])?;
    let (_, ss0, _) = casscf(FORMALDEHYDE, "cc-pvdz", vec![6, 7, 8], vec![1.0])?;
    let (_, ss1, _) = casscf(FORMALDEHYDE, "cc-pvdz", vec![6, 7, 8], vec![0.0, 1.0])?;
    let screens = [
        ("metric 1e-6", PairScreening::metric(1.0e-6)),
        ("gammcor 1e-8/1e-4/1e-7", PairScreening::gammcor(1.0e-8, 1.0e-4, 1.0e-7)),
        ("metric 1e-2", PairScreening::metric(1.0e-2)),
    ];
    for (label, cas, root) in [("SA root 0", &sa, 0), ("SA root 1", &sa, 1), ("SS root 0", &ss0, 0), ("SS root 1", &ss1, 1)] {
        let reference = AcReference::from_casscf_root(&rhf, cas, root, &factors, 0)?;
        let occ: Vec<String> = reference.active.iter().map(|&t| format!("{:.5}", 2.0 * reference.occupations[t])).collect();
        println!("  {label}: active occupations [{}], max|f_ia| {:.1e}", occ.join(", "), reference.inactive_virtual_coupling);
        for (screen_label, screening) in screens {
            let options = AcOptions { screening, acn: Some(AcnOptions { max_order: 12, frequency_points: 48, frequency_scale: 1.0 }), verbosity: 0, ..AcOptions::default() };
            let r = restricted_ac_root(&rhf, cas, root, &factors, &options, 0)?;
            let acn = r.acn.as_ref().unwrap();
            println!(
                "    {screen_label:<24} pairs {:>4} AC0 {:+.8} ACn(12) {:+.8}  traces {}",
                r.pairs,
                r.ac0.unwrap(),
                acn.correlation(),
                acn.order_traces.iter().map(|t| format!("{t:+.1e}")).collect::<Vec<_>>().join(" ")
            );
        }
    }
    Ok(())
}
