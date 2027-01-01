//! Every orbital strategy against the same PySCF references.
//!
//! The regular tests check that each trust-region strategy lands on the PySCF
//! energy for the two STO-3G cases, which is cheap. The ignored comparison at
//! cc-pVDZ is the benchmark the strategies exist for: it prints one row per
//! solver with the macro-iteration count, the Hessian products and energy
//! evaluations spent, and the wall time, so the iteration count cannot be
//! read without its cost beside it.
//!
//! PySCF references (2.12.1, `cart=True` for cc-pVDZ): water CAS(4,3)/STO-3G
//! -74.9749894210, propenal CAS(6,6)/STO-3G -188.4154394517, propenal
//! CAS(6,6)/cc-pVDZ -190.8755053848. For the last, PySCF's own drivers with
//! `max_cycle_macro = 200`: mc1step 45 macro-iterations to a *different*,
//! higher stationary point (-190.8511392) at default thresholds and 155 to
//! -190.8755053848 at tight ones; `newton()` 17 at default thresholds.

use std::time::Instant;

use anyhow::Result;

use super::driver::restricted_casscf;
use super::options::{CasscfOptions, CiBackend, HessianProductScheme, OrbitalSolver};
use super::result::CasscfResult;
use crate::correlation::casci::AbInitioCasciActiveSpace;
use crate::correlation::xtb_correlation_methods::casci::CasciOptions;
use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfOptions, RhfResult};
use crate::molecule::Molecule;

const PROPENAL: &str = "8
propenal
C     0.000000     0.000000     0.000000
C     0.000000     0.000000     1.335000
H     0.943102     0.000000    -0.544500
H     0.943102     0.000000     1.879500
H    -0.943102     0.000000     1.879500
C    -1.299038     0.000000    -0.750000
O    -1.299038     0.000000    -1.970000
H    -2.242140     0.000000    -0.205500
";
const WATER: &str = "3
H2O
O 0.000000 0.000000 0.000000
H 0.000000 0.757000 0.587000
H 0.000000 -0.757000 0.587000
";

const TRUST_REGION_SOLVERS: [OrbitalSolver; 5] = [
    OrbitalSolver::TrustRegionNewton,
    OrbitalSolver::AugmentedHessian,
    OrbitalSolver::SteihaugCg,
    OrbitalSolver::SuperCi,
    OrbitalSolver::SuperCiQuasiNewton,
];
fn rhf_for(xyz: &str, basis: &str) -> Result<RhfResult> {
    let mut molecule = Molecule::new(xyz).charge(0).multi(1).basis(basis);
    restricted_hartree_fock(
        &mut molecule,
        &RhfOptions {
            verbosity: 0,
            ..RhfOptions::default()
        },
    )
}

fn options(active: Vec<usize>, solver: OrbitalSolver, verbosity: u8) -> CasscfOptions {
    CasscfOptions {
        active_space: AbInitioCasciActiveSpace::new(active),
        ci: CasciOptions {
            build_dense_hamiltonian: false,
            ..CasciOptions::default()
        },
        backend: CiBackend::Davidson,
        orbital_solver: solver,
        verbosity,
        // These tests check that the optimiser reproduces a reference
        // stationary point; the default stability restart would (correctly)
        // leave a saddle for the minimum below it.
        stability: super::stability::StabilityAction::Off,
        ..CasscfOptions::default()
    }
}

fn row(label: &str, solver: OrbitalSolver, reference: f64, result: &CasscfResult, wall: f64) {
    let t = &result.timings;
    println!(
        "  {label:<10} {:<22} {:>5} {:>6} {:>6} {:>8.2} {:>7.2} {:>9.3e} {:>10.3e}",
        format!("{solver:?}"),
        result.iterations,
        t.hessian_products,
        t.energy_evaluations,
        wall,
        t.ci_seconds,
        result.energy - reference,
        result.max_gradient
    );
}

fn header() {
    println!(
        "  {:<10} {:<22} {:>5} {:>6} {:>6} {:>8} {:>7} {:>9} {:>10}",
        "case", "solver", "iter", "Hx", "E-eval", "wall/s", "CI/s", "E-E_ref", "max|g|"
    );
}

#[test]
fn every_trust_region_strategy_reaches_the_sto3g_references() -> Result<()> {
    let cases = [
        ("water", WATER, vec![3, 4, 5], -74.974_989_421_0),
        ("propenal", PROPENAL, vec![12, 13, 14, 15, 16, 17], -188.415_439_451_7),
    ];
    header();
    let mut worst = 0.0_f64;
    for (label, xyz, active, reference) in cases {
        let rhf = rhf_for(xyz, "sto-3g")?;
        let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
        for solver in TRUST_REGION_SOLVERS {
            let start = Instant::now();
            let result = restricted_casscf(&rhf, eris, &options(active.clone(), solver, 0))?;
            row(label, solver, reference, &result, start.elapsed().as_secs_f64());
            assert!(result.converged, "{solver:?} did not converge on {label}");
            worst = worst.max((result.energy - reference).abs());
        }
    }
    assert!(worst < 1.0e-6, "a strategy missed the PySCF energy by {worst:.3e}");
    Ok(())
}

/// The benchmark: propenal CAS(6,6)/cc-pVDZ, 1188 rotations, every solver.
#[test]
#[ignore = "benchmark, prints the iteration/cost table; slow at cc-pVDZ"]
fn strategy_comparison_propenal_cc_pvdz() -> Result<()> {
    // `CASSCF_BASIS=sto-3g` reruns the same table on the small basis, for
    // debugging a strategy with its per-cycle trace (`CASSCF_SOLVER=<name>`).
    let basis = std::env::var("CASSCF_BASIS").unwrap_or_else(|_| "cc-pvdz".to_string());
    let reference = if basis == "cc-pvdz" { -190.875_505_384_8 } else { -188.415_439_451_7 };
    let rhf = rhf_for(PROPENAL, &basis)?;
    let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let only = std::env::var("CASSCF_SOLVER").ok();
    let verbosity = if only.is_some() { 1 } else { 0 };
    let solvers = [
        OrbitalSolver::LimitedMemoryBfgs,
        OrbitalSolver::TrustRegionNewton,
        OrbitalSolver::AugmentedHessian,
        OrbitalSolver::SteihaugCg,
        OrbitalSolver::SuperCi,
        OrbitalSolver::SuperCiQuasiNewton,
    ];
    // The options default (forward) unless `CASSCF_HX=central` asks otherwise.
    let scheme = match std::env::var("CASSCF_HX").as_deref() {
        Ok("central") => HessianProductScheme::Central,
        _ => HessianProductScheme::Forward,
    };
    header();
    for solver in solvers {
        if let Some(name) = &only {
            if !format!("{solver:?}").eq_ignore_ascii_case(name) {
                continue;
            }
        }
        // `CASSCF_CAS88=1`: CAS(8,8) on MOs 12-19 (one-based) instead of CAS(6,6).
        let active: Vec<usize> = if std::env::var("CASSCF_CAS88").is_ok() {
            (11..19).collect()
        } else {
            vec![12, 13, 14, 15, 16, 17]
        };
        let mut settings = options(active, solver, verbosity);
        settings.fused_integrals = std::env::var("CASSCF_FUSED").as_deref() != Ok("off");
        settings.hessian_product = scheme;
        settings.ci_warm_start = std::env::var("CASSCF_CI_WARM").as_deref() != Ok("off");
        let start = Instant::now();
        match restricted_casscf(&rhf, eris, &settings) {
            Ok(result) => row("propenal", solver, reference, &result, start.elapsed().as_secs_f64()),
            Err(error) => println!("  propenal   {:<22} FAILED: {error}", format!("{solver:?}")),
        }
    }
    Ok(())
}

/// Frozen core against PySCF's `mc.frozen`, for both drivers.
///
/// PySCF 2.12.1: water CAS(4,3)/STO-3G `frozen = 1` -74.9749873933, propenal
/// CAS(6,6)/STO-3G `frozen = 4` -188.4154357618 (stable to 1e-10 between
/// `conv_tol_grad` 1e-5 and 1e-7). Freezing the core raises the energy by the
/// core relaxation it forbids, 2.0e-6 and 3.7e-6 Eh here.
#[test]
fn frozen_core_matches_pyscf() -> Result<()> {
    let cases = [
        ("water", WATER, vec![3, 4, 5], 1usize, -74.974_987_393_3),
        ("propenal", PROPENAL, vec![12, 13, 14, 15, 16, 17], 4, -188.415_435_761_8),
    ];
    header();
    for (label, xyz, active, frozen, reference) in cases {
        let rhf = rhf_for(xyz, "sto-3g")?;
        let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
        for solver in [OrbitalSolver::LimitedMemoryBfgs, OrbitalSolver::TrustRegionNewton] {
            let mut settings = options(active.clone(), solver, 0);
            settings.frozen_core = frozen;
            let start = Instant::now();
            let result = restricted_casscf(&rhf, eris, &settings)?;
            row(label, solver, reference, &result, start.elapsed().as_secs_f64());
            assert!(
                (result.energy - reference).abs() < 1.0e-7,
                "{solver:?} frozen-core {label}: {:.10} vs PySCF {reference:.10}",
                result.energy
            );
        }
    }
    Ok(())
}

/// Water CAS(4,4)/STO-3G has several CASSCF and SA-CASSCF solutions.
///
/// Diagnostic, recorded because it looked like a state-averaging bug and is
/// not one. With no virtual orbitals only inactive-active rotations exist and
/// the active space can hold different mixtures of the O 2s and lone pairs.
///
/// Single state, from the RHF orbitals: trust-region Newton, the augmented
/// Hessian, Steihaug CG, super-CI + QN, L-BFGS and BFGS all reach
/// -74.9761711881; pure super-CI reaches -75.0086371846, which is PySCF's
/// -75.0086371775.
///
/// SA (0.5, 0.5): every Behemoth strategy from the RHF start reaches
/// -74.7755564799 (-74.7414699483 with the S^2 penalty); PySCF reaches
/// -74.7882181941 (-74.7546449635 with `fix_spin_`). Started from the lower
/// single-state orbitals, Behemoth reaches a third SA solution, -74.7506709.
/// The state-averaged gradient is exact
/// (`the_state_averaged_gradient_matches_finite_differences`, 4.8e-9), so each
/// of these is a genuine stationary point; which one is reached depends on
/// the path. Matching PySCF's SA point needs its starting orbitals, which is
/// not a comparison this test can make.
#[test]
#[ignore = "diagnostic: prints the multiple SA-CASSCF solutions of water CAS(4,4)"]
fn water_cas_4_4_has_several_state_averaged_solutions() -> Result<()> {
    use super::spin_penalty::SpinPenalty;
    let rhf = rhf_for(WATER, "sto-3g")?;
    let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let active = vec![3, 4, 5, 6];
    let single = restricted_casscf(&rhf, eris, &options(active.clone(), OrbitalSolver::SuperCi, 0))?;
    println!("  single-state super-CI: {:.10} (PySCF -75.0086371775)", single.energy);
    let mut lower_basin = rhf.clone();
    lower_basin.molecular_orbitals = single.molecular_orbitals.clone();
    for (label, start) in [("RHF start", &rhf), ("lower basin", &lower_basin)] {
        for penalty in [None, Some(SpinPenalty::default())] {
            let mut settings = options(active.clone(), OrbitalSolver::TrustRegionNewton, 0);
            settings.state_weights = vec![0.5, 0.5];
            settings.spin_penalty = penalty;
            let result = restricted_casscf(start, eris, &settings)?;
            println!(
                "  {label:<12} penalty {:<9} E_avg {:.10}  states {:?}  <S^2> {:?}",
                format!("{:?}", penalty.map(|p| p.shift)),
                result.energy,
                result.state_energies,
                result.state_spin_squared
            );
            assert!(result.converged);
        }
    }
    Ok(())
}

/// State averaging over a singlet and a triplet block (ORCA `mult 1,3`).
///
/// A single singlet block must reproduce the plain single-state calculation
/// exactly. The two mixed-spin cases are water CAS(4,3)/STO-3G:
///
/// | case | ORCA 6.1.1 (CSF CI) | PySCF 2.12.1 `state_average_mix_` |
/// |---|---|---|
/// | (i) mult 1,3; nroots 1,1; bweight 1,1 | -74.7722090251 | -74.7722454678 |
/// | (ii) mult 1,3; nroots 2,1; bweight 2,1 | -74.684014005 | -74.6840621164 |
///
/// ORCA and PySCF are both converged (ORCA ||g|| 4.5e-8) and disagree by
/// 3.6e-5 / 4.8e-5 Eh with state energies 1.3 mEh apart: two different
/// stationary points of the same averaged energy. The assertion is therefore
/// that Behemoth lands on one of the two to 1e-7, and the table prints which.
#[test]
fn singlet_and_triplet_blocks_average_like_orca_and_pyscf() -> Result<()> {
    use super::spin_blocks::SpinBlock;
    let rhf = rhf_for(WATER, "sto-3g")?;
    let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let active = vec![3, 4, 5];

    let mut single = options(active.clone(), OrbitalSolver::TrustRegionNewton, 0);
    single.spin_blocks = SpinBlock::from_orca(&[1], &[1], &[1.0])?;
    let one_block = restricted_casscf(&rhf, eris, &single)?;
    println!("  one singlet block: {:.10} (plain single state -74.9749894339)", one_block.energy);
    assert!((one_block.energy - (-74.974_989_433_9)).abs() < 1.0e-8);

    let cases = [
        ("(i) 1,3 / 1,1", vec![1usize, 1], vec![1.0, 1.0], -74.772_209_025_1, -74.772_245_467_8),
        ("(ii) 1,3 / 2,1", vec![2, 1], vec![2.0, 1.0], -74.684_014_005_0, -74.684_062_116_4),
    ];
    for (label, roots, block_weights, orca, pyscf) in cases {
        for solver in [OrbitalSolver::TrustRegionNewton, OrbitalSolver::SuperCiQuasiNewton] {
            let mut settings = options(active.clone(), solver, 0);
            settings.spin_blocks = SpinBlock::from_orca(&[1, 3], &roots, &block_weights)?;
            let result = restricted_casscf(&rhf, eris, &settings)?;
            let (d_orca, d_pyscf) = (result.energy - orca, result.energy - pyscf);
            println!(
                "  {label:<15} {:<20} E_avg {:.10}  vs ORCA {d_orca:+.2e}  vs PySCF {d_pyscf:+.2e}  iter {}",
                format!("{solver:?}"),
                result.energy,
                result.iterations
            );
            println!("      states {:?}", result.state_energies);
            println!("      <S^2>  {:?}", result.state_spin_squared);
            assert!(
                d_orca.abs() < 1.0e-7 || d_pyscf.abs() < 1.0e-7,
                "{label} {solver:?}: {:.10} matches neither ORCA nor PySCF",
                result.energy
            );
        }
    }
    Ok(())
}

/// The post-convergence stability check on the solutions the strategies stop
/// at: prints the lowest CI-relaxed orbital-Hessian eigenvalue, its cost, and
/// where a restart off a saddle lands.
#[test]
#[ignore = "diagnostic: stability analysis of the known CASSCF solutions; slow at cc-pVDZ"]
fn stability_of_the_known_solutions() -> Result<()> {
    use super::stability::StabilityAction;
    let run = |label: &str, rhf: &RhfResult, active: Vec<usize>, solver: OrbitalSolver, action: StabilityAction| -> Result<()> {
        let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
        let mut settings = options(active, solver, 0);
        settings.stability = action;
        let start = Instant::now();
        let result = restricted_casscf(rhf, eris, &settings)?;
        let report = result.stability.as_ref().expect("a check was requested");
        println!(
            "  {label:<9} {:<20} {:<8} E {:.10}  lowest eig {:+.4e} ({})  products {:>3}  check {:.2}s  total {:.2}s  iter {}",
            format!("{solver:?}"),
            format!("{action:?}"),
            result.energy,
            report.lowest_eigenvalue,
            format!("{:?}", report.outcome()),
            report.hessian_products,
            report.seconds,
            start.elapsed().as_secs_f64(),
            result.iterations
        );
        Ok(())
    };
    let water = rhf_for(WATER, "sto-3g")?;
    for solver in [OrbitalSolver::TrustRegionNewton, OrbitalSolver::SuperCi] {
        run("water44", &water, vec![3, 4, 5, 6], solver, StabilityAction::Report)?;
    }
    run("water44", &water, vec![3, 4, 5, 6], OrbitalSolver::TrustRegionNewton, StabilityAction::Restart)?;
    let propenal = rhf_for(PROPENAL, "cc-pvdz")?;
    let active = vec![12, 13, 14, 15, 16, 17];
    for solver in [OrbitalSolver::AugmentedHessian, OrbitalSolver::TrustRegionNewton, OrbitalSolver::SuperCiQuasiNewton] {
        run("propenal", &propenal, active.clone(), solver, StabilityAction::Report)?;
    }
    for solver in [OrbitalSolver::AugmentedHessian, OrbitalSolver::TrustRegionNewton] {
        run("propenal", &propenal, active.clone(), solver, StabilityAction::Restart)?;
    }
    Ok(())
}

/// The stability check must flag the water CAS(4,4) saddle and leave it.
///
/// From the RHF orbitals trust-region Newton stops at -74.9761711881, where
/// the lowest CI-relaxed orbital-Hessian eigenvalue is -6.0e-2: a saddle.
/// Restarting off it reaches -75.0086371846, PySCF's -75.0086371775, where
/// the lowest eigenvalue is +4.9e-2.
#[test]
fn the_stability_check_leaves_the_water_cas_4_4_saddle() -> Result<()> {
    use super::stability::StabilityAction;
    let rhf = rhf_for(WATER, "sto-3g")?;
    let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let mut settings = options(vec![3, 4, 5, 6], OrbitalSolver::TrustRegionNewton, 0);
    settings.stability = StabilityAction::Report;
    let saddle = restricted_casscf(&rhf, eris, &settings)?;
    let report = saddle.stability.as_ref().unwrap();
    println!("  report:  {:.10}  lowest {:+.4e}", saddle.energy, report.lowest_eigenvalue);
    assert_eq!(report.outcome(), super::StabilityOutcome::Saddle);
    settings.stability = StabilityAction::Restart;
    let minimum = restart_check(&rhf, eris, &settings)?;
    Ok(minimum)
}

fn restart_check(rhf: &RhfResult, eris: &crate::molecule_integrals::PackedAoEri, settings: &CasscfOptions) -> Result<()> {
    let result = restricted_casscf(rhf, eris, settings)?;
    let report = result.stability.as_ref().unwrap();
    println!("  restart: {:.10}  lowest {:+.4e}", result.energy, report.lowest_eigenvalue);
    assert!(report.stable, "the restart did not end on a minimum");
    assert!((result.energy - (-75.008_637_177_5)).abs() < 1.0e-7, "restart ended at {:.10}", result.energy);
    Ok(())
}
