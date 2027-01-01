//! The threaded sigma kernel against the serial one.

use anyhow::Result;
use ndarray::{Array1, Array2, Array4};

use super::ci::DirectCasHamiltonian;
use crate::correlation::xtb_correlation_methods::casci::ActiveSpaceIntegrals;
use crate::numeric::davidson::DavidsonOperator;

/// Deterministic integrals with the 8-fold symmetry: `(pq|rs) = sum_L B^L_pq B^L_rs`.
fn integrals(n: usize, n_alpha: usize, n_beta: usize) -> Result<ActiveSpaceIntegrals> {
    let value = |k: usize| ((k as f64 * 0.61803).sin() * 0.5 + (k as f64 * 1.37).cos() * 0.25);
    let one_body = Array2::from_shape_fn((n, n), |(p, q)| value(7 * p.min(q) + 13 * p.max(q)) - if p == q { 2.0 } else { 0.0 });
    let rank = n + 3;
    let factors: Vec<Array2<f64>> = (0..rank)
        .map(|l| Array2::from_shape_fn((n, n), |(p, q)| value(101 * l + 11 * p.min(q) + 3 * p.max(q)) * 0.3))
        .collect();
    let two_body = Array4::from_shape_fn((n, n, n, n), |(p, q, r, s)| factors.iter().map(|b| b[(p, q)] * b[(r, s)]).sum());
    ActiveSpaceIntegrals::new(n, n_alpha, n_beta, -3.5, one_body, two_body)
}

#[test]
fn threaded_sigma_matches_the_serial_kernel() -> Result<()> {
    for (n, n_alpha, n_beta) in [(6, 3, 3), (6, 4, 2), (8, 4, 4), (9, 5, 3)] {
        let serial = DirectCasHamiltonian::new(&integrals(n, n_alpha, n_beta)?)?.with_serial_sigma();
        let threaded = DirectCasHamiltonian::new(&integrals(n, n_alpha, n_beta)?)?;
        let dimension = serial.dimension();
        let vector = Array1::from_shape_fn(dimension, |i| (i as f64 * 0.7318).sin() + 0.1 * (i as f64 * 1.913).cos());
        let a = serial.apply(&vector)?;
        let b = threaded.apply(&vector)?;
        let scale = a.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let difference = (&a - &b).iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        println!("  CAS({n}, {n_alpha}a {n_beta}b) {dimension} dets: max |sigma| {scale:.3e}, max |d sigma| {difference:.2e}");
        assert!(difference < 1.0e-11 * scale.max(1.0), "threaded sigma differs by {difference:.2e}");
    }
    Ok(())
}

/// Serial against threaded sigma at CAS(12,12). Run with
/// `cargo test --release --lib time_sigma_kernels_cas12 -- --ignored --nocapture`.
#[test]
#[ignore]
fn time_sigma_kernels_cas12() -> Result<()> {
    let serial = DirectCasHamiltonian::new(&integrals(12, 6, 6)?)?.with_serial_sigma();
    let threaded = DirectCasHamiltonian::new(&integrals(12, 6, 6)?)?;
    let vector = Array1::from_shape_fn(serial.dimension(), |i| (i as f64 * 0.7318).sin());
    for _ in 0..2 {
        let t = std::time::Instant::now();
        let a = serial.apply(&vector)?;
        let serial_seconds = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let b = threaded.apply(&vector)?;
        let threaded_seconds = t.elapsed().as_secs_f64();
        let difference = (&a - &b).iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        println!(
            "  CAS(12,12) {} dets, {} threads: serial {serial_seconds:.3} s, threaded {threaded_seconds:.3} s ({:.1}x), max |d sigma| {difference:.2e}",
            serial.dimension(),
            rayon::current_num_threads(),
            serial_seconds / threaded_seconds
        );
    }
    Ok(())
}

/// Davidson iterations per CI solve inside a real CASSCF: N2 CAS(10,10)/cc-pVDZ
/// from MP2 natural orbitals. Run with
/// `cargo test --release --lib davidson_iterations_in_casscf -- --ignored --nocapture | grep -c "Davidson    1:"`.
#[test]
#[ignore]
fn davidson_iterations_in_casscf() -> Result<()> {
    use crate::correlation::casci::AbInitioCasciActiveSpace;
    use crate::correlation::casscf::initial_guess::reference_with_orbitals;
    use crate::correlation::casscf::{restricted_casscf, CasscfOptions};
    use crate::correlation::mp2::natural_orbitals::closed_shell_mp2_natural_orbitals;
    use crate::correlation::xtb_correlation_methods::casci::CasciOptions;
    use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfBasisRepresentation, RhfOptions};
    use crate::molecule::Molecule;
    let mut molecule = Molecule::new("2
N2
N 0.0 0.0 0.0
N 0.0 0.0 1.098
").charge(0).multi(1).basis("cc-pvdz");
    let rhf = restricted_hartree_fock(
        &mut molecule,
        &RhfOptions { verbosity: 0, basis_representation: RhfBasisRepresentation::Spherical, ..RhfOptions::default() },
    )?;
    let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let natural = closed_shell_mp2_natural_orbitals(&rhf, eris, 4000)?;
    let start = reference_with_orbitals(&rhf, natural.coefficients, natural.orbital_energies)?;
    let mut ci = CasciOptions { build_dense_hamiltonian: false, ..CasciOptions::default() };
    ci.davidson.verbose = true;
    let first = rhf.occupied_orbitals - 5;
    let result = restricted_casscf(
        &start,
        eris,
        &CasscfOptions {
            active_space: AbInitioCasciActiveSpace::new((first..first + 10).collect()),
            ci,
            verbosity: 1,
            ..CasscfOptions::default()
        },
    )?;
    println!("  E = {:.10}  timings: CI {:.3} s, energy evaluations {}", result.energy, result.timings.ci_seconds, result.timings.energy_evaluations);
    Ok(())
}
