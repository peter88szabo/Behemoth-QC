//! CASSCF against PySCF.
//!
//! The internal identities in `tests.rs` catch a wrong contraction or a wrong
//! phase without any external code. These catch the things an internal check
//! cannot: a convention shared by every part of this module, or an orbital
//! optimisation that converges to a stationary point that is not the one
//! everyone else finds.
//!
//! Reference values are PySCF 2.12.1, `mcscf.CASSCF`, same geometry and basis.

use std::time::Instant;

use anyhow::Result;

use super::stability::StabilityAction;
use super::driver::restricted_casscf;
use super::options::{CasscfOptions, CiBackend, OrbitalSolver};
use crate::correlation::casci::AbInitioCasciActiveSpace;
use crate::correlation::xtb_correlation_methods::casci::CasciOptions;
use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfOptions, RhfResult};
use crate::molecule::Molecule;

fn quiet_rhf() -> RhfOptions {
    RhfOptions {
        verbosity: 0,
        ..RhfOptions::default()
    }
}

fn options_for(active: Vec<usize>, backend: CiBackend) -> CasscfOptions {
    CasscfOptions {
        active_space: AbInitioCasciActiveSpace::new(active),
        ci: CasciOptions {
            // The dense Hamiltonian is rebuilt at every set of orbitals, so it
            // is not something a macro-iteration should ask for: at CAS(6,6)
            // that is a 400x400 matrix of Slater-Condon evaluations per cycle,
            // and it dominated the cost before this was switched off.
            build_dense_hamiltonian: false,
            ..CasciOptions::default()
        },
        backend,
        verbosity: 0,
        // These tests check that the optimiser reproduces a reference
        // stationary point; the default stability restart would (correctly)
        // leave a saddle for the minimum below it.
        stability: StabilityAction::Off,
        ..CasscfOptions::default()
    }
}

/// One line per case, in the same columns for every case, so the three tests
/// together read as a cost table rather than three unrelated messages. The
/// RHF time is included because the reference is part of what a user pays
/// for, and because the comparison codes report it the same way.
fn report(
    label: &str,
    rhf: &RhfResult,
    rhf_seconds: f64,
    result: &super::result::CasscfResult,
) {
    let t = result.timings;
    println!(
        "  {label}: nao {}, RHF {:.10} in {rhf_seconds:.3}s, CASSCF {:.10} \
in {} cycles ({})",
        rhf.molecular_orbitals.nrows(),
        rhf.total_energy,
        result.energy,
        result.iterations,
        if result.converged { "converged" } else { "NOT converged" }
    );
    println!(
        "  {label}: transform {:.3}s  ci {:.3}s  density {:.3}s  gradient {:.3}s  \
casscf {:.3}s  total {:.3}s",
        t.transformation_seconds,
        t.ci_seconds,
        t.density_seconds,
        t.gradient_seconds,
        t.wall_seconds,
        rhf_seconds + t.wall_seconds
    );
}

/// Water, CAS(4,3): the orbitals must lower the energy below CASCI.
///
/// PySCF 2.12.1: RHF -74.9630631297, CASCI -74.9674663839,
/// CASSCF -74.9749894206.
#[test]
fn water_cas_4_3_matches_pyscf() -> Result<()> {
    let mut molecule = Molecule::new(
        "3
H2O
O 0.000000 0.000000 0.000000
H 0.000000 0.757000 0.587000
H 0.000000 -0.757000 0.587000
",
    )
    .charge(0)
    .multi(1)
    .basis("sto-3g");
    let rhf_start = Instant::now();
    let rhf = restricted_hartree_fock(&mut molecule, &quiet_rhf())?;
    let rhf_seconds = rhf_start.elapsed().as_secs_f64();
    let eris = rhf
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .expect("RHF retains packed AO ERIs");
    let result = restricted_casscf(&rhf, eris, &options_for(vec![3, 4, 5], CiBackend::Dense))?;

    report("water    CAS(4,3)", &rhf, rhf_seconds, &result);
    assert!(result.converged, "CASSCF did not converge");
    assert!(
        (result.energy - (-74.974_989_420_6)).abs() < 1.0e-7,
        "CASSCF energy {:.10} differs from PySCF -74.9749894206",
        result.energy
    );
    // The orbital optimisation must actually have done something.
    assert!(
        result.energy < -74.967_466_383_9 - 1.0e-6,
        "CASSCF {:.10} is not below the CASCI energy -74.9674663839",
        result.energy
    );
    Ok(())
}

/// Nitrogen, CAS(6,6): a harder case with six active orbitals.
///
/// N2/STO-3G has 10 orbitals and 7 doubly occupied, so CAS(6,6) is orbitals
/// 4-9 with 0-3 inactive. Choosing 2-7 instead leaves only two inactive
/// orbitals and so ten active electrons -- a CAS(10,6), which converges
/// perfectly well to a different and higher energy. The active space is part
/// of the method specification, not a hint.
///
/// PySCF 2.12.1: RHF -107.4999879992, CASCI -107.6323155097,
/// CASSCF -107.6477707968.
#[test]
fn nitrogen_cas_6_6_matches_pyscf() -> Result<()> {
    let mut molecule = Molecule::new(
        "2
N2
N 0.000000 0.000000 0.000000
N 0.000000 0.000000 1.120000
",
    )
    .charge(0)
    .multi(1)
    .basis("sto-3g");
    let rhf_start = Instant::now();
    let rhf = restricted_hartree_fock(&mut molecule, &quiet_rhf())?;
    let rhf_seconds = rhf_start.elapsed().as_secs_f64();
    let eris = rhf
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .expect("RHF retains packed AO ERIs");
    let result = restricted_casscf(
        &rhf,
        eris,
        &options_for(vec![4, 5, 6, 7, 8, 9], CiBackend::Dense),
    )?;

    report("N2       CAS(6,6)", &rhf, rhf_seconds, &result);
    assert!(result.converged, "CASSCF did not converge");
    assert!(
        (result.energy - (-107.647_770_796_8)).abs() < 1.0e-6,
        "CASSCF energy {:.10} differs from PySCF -107.6477707968",
        result.energy
    );
    Ok(())
}

/// Propenal, CAS(6,6) in STO-3G: 24 orbitals, a real-sized transformation.
///
/// Water and N2 exercise correctness; this exercises cost. With 24 orbitals
/// the integral work per macro-iteration stops being free, so it is the case
/// that shows whether a change to the sigma build actually helps.
///
/// PySCF 2.12.1: RHF -188.2994012657, CASCI(6,6) -188.3958725737,
/// CASSCF(6,6) -188.4154394449, ncore = 12.
#[test]
fn propenal_cas_6_6_matches_pyscf() -> Result<()> {
    let mut molecule = Molecule::new(
        "8
propenal
C     0.000000     0.000000     0.000000
C     0.000000     0.000000     1.335000
H     0.943102     0.000000    -0.544500
H     0.943102     0.000000     1.879500
H    -0.943102     0.000000     1.879500
C    -1.299038     0.000000    -0.750000
O    -1.299038     0.000000    -1.970000
H    -2.242140     0.000000    -0.205500
",
    )
    .charge(0)
    .multi(1)
    .basis("sto-3g");
    let rhf_start = Instant::now();
    let rhf = restricted_hartree_fock(&mut molecule, &quiet_rhf())?;
    let rhf_seconds = rhf_start.elapsed().as_secs_f64();
    let eris = rhf
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .expect("RHF retains packed AO ERIs");
    let result = restricted_casscf(
        &rhf,
        eris,
        &options_for(vec![12, 13, 14, 15, 16, 17], CiBackend::Davidson),
    )?;
    report("propenal CAS(6,6)", &rhf, rhf_seconds, &result);
    assert!(result.converged, "CASSCF did not converge");
    assert!(
        (result.energy - (-188.415_439_444_9)).abs() < 1.0e-6,
        "CASSCF energy {:.10} differs from PySCF -188.4154394449",
        result.energy
    );
    Ok(())
}
/// Prints propenal's full convergence history: energy, `dE`, `max|g|`, the
/// accepted step, backtracks and whether `max_rotation` bound.
///
/// Ignored because it asserts nothing, but kept because it is how the orbital
/// optimiser is diagnosed. Reading this table is what showed that the 69-cycle
/// version was failing on its *metric* rather than its line search -- the
/// gradient rose to five times its starting value over the first fifteen
/// cycles while the line search backtracked exactly once -- and so that the
/// fix was the analytic Hessian diagonal and not an Armijo condition or a
/// smaller step cap. Guesses about an optimiser are cheap and usually wrong;
/// this is the measurement that replaces them.
#[test]
#[ignore = "diagnostic, prints the convergence history and asserts nothing"]
fn debug_propenal_convergence_history() -> Result<()> {
    let mut molecule = Molecule::new(
        "8
propenal
C     0.000000     0.000000     0.000000
C     0.000000     0.000000     1.335000
H     0.943102     0.000000    -0.544500
H     0.943102     0.000000     1.879500
H    -0.943102     0.000000     1.879500
C    -1.299038     0.000000    -0.750000
O    -1.299038     0.000000    -1.970000
H    -2.242140     0.000000    -0.205500
",
    )
    .charge(0)
    .multi(1)
    .basis("sto-3g");
    let rhf = restricted_hartree_fock(&mut molecule, &quiet_rhf())?;
    let eris = rhf
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .expect("RHF retains packed AO ERIs");
    let mut options = options_for(vec![12, 13, 14, 15, 16, 17], CiBackend::Davidson);
    options.verbosity = 1;
    let result = restricted_casscf(&rhf, eris, &options)?;
    println!("  converged {} in {} cycles", result.converged, result.iterations);
    Ok(())
}

/// Propenal, CAS(6,6) in cc-pVDZ: 76 orbitals, the first case at a real basis.
///
/// STO-3G exercises correctness and propenal/STO-3G exercises cost at 24
/// orbitals; this is what the integral work actually looks like. Going from 24
/// to 76 atomic orbitals takes the unique electron-repulsion integrals from
/// 45 150 to 4 282 201 -- ninety-five times as many -- so every stage that
/// scales with the integral count is being asked a different question here
/// than in the minimal basis.
///
/// The active space is the same orbital range as in STO-3G, 12 through 17,
/// because it is fixed by the occupation: propenal has 30 electrons, so 15
/// doubly occupied orbitals, and CAS(6,6) is the top three occupied plus the
/// bottom three virtual. PySCF independently reports `ncore = 12`.
///
/// # The reference must be Cartesian
///
/// This is the first test in the suite with a `d` shell, and therefore the
/// first that can see the Cartesian/spherical convention at all. cc-pVDZ puts
/// one `d` shell on each heavy atom; Cartesian `d` is six functions and
/// spherical `d` is five, so with three carbons and one oxygen this basis is
/// **80 functions here and 76 in a spherical code**. Those are different basis
/// sets and they give different energies -- the extra four functions lower RHF
/// by 6.2e-4 Eh -- so a spherical reference disagrees for reasons that have
/// nothing to do with CASSCF.
///
/// The numbers below are therefore PySCF with `cart=True`, which reports
/// `nao = 80` and agrees with this RHF to 1.5e-8 Eh. Every earlier test in
/// this file is STO-3G, which has no `d` functions on C, O or H, and so could
/// not have caught a convention mismatch either way.
///
/// PySCF 2.12.1, `cart=True`: RHF -190.7759140564, CASCI(6,6) -190.7906470593.
///
/// # Which CASSCF solution
///
/// This CAS(6,6) has at least nine stationary solutions. From the default
/// active orbitals PySCF reaches -190.8755053848 (`newton()`, or mc1step at
/// tight thresholds) or -190.8511391955 (mc1step at default thresholds); a
/// scan of starting active spaces with `newton()` finds -190.8836666668 from
/// active MOs [10,12,13,15,16,17], the lowest of the nine. The default solver
/// (OpenMolcas-style super-CI + QN) walks to that lowest one from the RHF
/// orbitals, and CASSCF being variational, it is the one asserted. The
/// Hessian-based strategies reach -190.8755053848 and are compared there in
/// `orbital_strategy_tests.rs`.
#[test]
fn propenal_cc_pvdz_cas_6_6_matches_pyscf() -> Result<()> {
    let mut molecule = Molecule::new(
        "8
propenal
C     0.000000     0.000000     0.000000
C     0.000000     0.000000     1.335000
H     0.943102     0.000000    -0.544500
H     0.943102     0.000000     1.879500
H    -0.943102     0.000000     1.879500
C    -1.299038     0.000000    -0.750000
O    -1.299038     0.000000    -1.970000
H    -2.242140     0.000000    -0.205500
",
    )
    .charge(0)
    .multi(1)
    .basis("cc-pvdz");
    let rhf_start = Instant::now();
    let rhf = restricted_hartree_fock(&mut molecule, &quiet_rhf())?;
    let rhf_seconds = rhf_start.elapsed().as_secs_f64();
    let eris = rhf
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .expect("RHF retains packed AO ERIs");
    let result = restricted_casscf(
        &rhf,
        eris,
        &options_for(vec![12, 13, 14, 15, 16, 17], CiBackend::Davidson),
    )?;
    report("propenal/cc-pVDZ CAS(6,6)", &rhf, rhf_seconds, &result);
    assert!(result.converged, "CASSCF did not converge");
    assert!(
        (rhf.total_energy - (-190.775_914_056_4)).abs() < 1.0e-7,
        "RHF energy {:.10} differs from Cartesian PySCF -190.7759140564",
        rhf.total_energy
    );
    // The orbital optimisation has to lower the energy below CASCI at the same
    // active space, which is the only claim that does not need the CASSCF
    // reference value to state.
    assert!(
        result.energy < -190.790_647_059_3 - 1.0e-6,
        "CASSCF {:.10} is not below the CASCI energy -190.7906470593",
        result.energy
    );
    assert!(
        (result.energy - (-190.883_666_666_8)).abs() < 1.0e-6,
        "CASSCF energy {:.10} differs from the lowest Cartesian PySCF solution -190.8836666668",
        result.energy
    );
    Ok(())
}

/// The same diagnostic as `debug_propenal_convergence_history`, at cc-pVDZ.
///
/// Ignored, prints, asserts nothing. This is the case that shows what the
/// orbital optimiser does when the parameter space is no longer small: STO-3G
/// has 180 independent rotations, cc-pVDZ has 1188.
#[test]
#[ignore = "diagnostic, prints the convergence history and asserts nothing"]
fn debug_propenal_cc_pvdz_convergence_history() -> Result<()> {
    let mut molecule = Molecule::new(
        "8
propenal
C     0.000000     0.000000     0.000000
C     0.000000     0.000000     1.335000
H     0.943102     0.000000    -0.544500
H     0.943102     0.000000     1.879500
H    -0.943102     0.000000     1.879500
C    -1.299038     0.000000    -0.750000
O    -1.299038     0.000000    -1.970000
H    -2.242140     0.000000    -0.205500
",
    )
    .charge(0)
    .multi(1)
    .basis("cc-pvdz");
    let rhf = restricted_hartree_fock(&mut molecule, &quiet_rhf())?;
    let eris = rhf
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .expect("RHF retains packed AO ERIs");
    let mut options = options_for(vec![12, 13, 14, 15, 16, 17], CiBackend::Davidson);
    options.verbosity = 1;
    let result = restricted_casscf(&rhf, eris, &options)?;
    println!("  converged {} in {} cycles", result.converged, result.iterations);
    Ok(())
}

/// Every orbital solver reaches the same CASSCF solution, on the case where
/// they differ most.
///
/// Propenal in cc-pVDZ has 1188 independent rotations, which is where the
/// choice of solver stops being cosmetic: a dense quasi-Newton update has to
/// learn a 1188x1188 inverse from rank-two updates, while a limited-memory one
/// re-anchors on the analytic Hessian diagonal every cycle and never forms it.
///
/// The assertion is that they agree on the energy, not that they agree on the
/// path. The iteration counts printed here are the actual reason to prefer one
/// over another, and they are reported rather than asserted because they are a
/// property of the system as much as of the method.
#[test]
#[ignore = "solver comparison, prints iteration counts; slow at cc-pVDZ"]
fn every_orbital_solver_finds_the_same_cc_pvdz_solution() -> Result<()> {
    let mut molecule = Molecule::new(
        "8
propenal
C     0.000000     0.000000     0.000000
C     0.000000     0.000000     1.335000
H     0.943102     0.000000    -0.544500
H     0.943102     0.000000     1.879500
H    -0.943102     0.000000     1.879500
C    -1.299038     0.000000    -0.750000
O    -1.299038     0.000000    -1.970000
H    -2.242140     0.000000    -0.205500
",
    )
    .charge(0)
    .multi(1)
    .basis("cc-pvdz");
    let rhf = restricted_hartree_fock(&mut molecule, &quiet_rhf())?;
    let eris = rhf
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .expect("RHF retains packed AO ERIs");

    println!("  propenal/cc-pVDZ CAS(6,6), PySCF -190.8755053848 in 50 macro-iterations");
    // `Diis` is deliberately absent: it does not converge here, and the
    // reason is recorded on the variant itself. Listing it would turn a known,
    // documented limitation into a failing test that says nothing new.
    for solver in [OrbitalSolver::LimitedMemoryBfgs, OrbitalSolver::Bfgs] {
        let mut options = options_for(vec![12, 13, 14, 15, 16, 17], CiBackend::Davidson);
        options.orbital_solver = solver;
        let start = Instant::now();
        let result = restricted_casscf(&rhf, eris, &options)?;
        let seconds = start.elapsed().as_secs_f64();
        println!(
            "  {:<22} {:.10}  {:>3} cycles  {:7.3}s  ({})",
            format!("{solver:?}"),
            result.energy,
            result.iterations,
            seconds,
            if result.converged { "converged" } else { "NOT converged" }
        );
        assert!(
            (result.energy - (-190.875_505_384_8)).abs() < 1.0e-6,
            "{solver:?} gave {:.10}, not the PySCF solution -190.8755053848",
            result.energy
        );
    }
    Ok(())
}
