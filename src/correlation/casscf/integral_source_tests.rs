//! CASSCF on Cholesky factors against the exact four-index integrals.

use anyhow::Result;
use ndarray::Array2;

use super::integral_source::CasscfIntegralSource;
use crate::correlation::casci::AbInitioCasciActiveSpace;
use crate::correlation::casscf::{restricted_casscf, CasscfOptions};
use crate::correlation::xtb_correlation_methods::casci::CasciOptions;
use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfBasisRepresentation, RhfOptions, RhfResult};
use crate::integrals::cholesky_eri::two_step::cholesky_two_step;
use crate::molecule::Molecule;

fn water() -> Result<RhfResult> {
    let mut molecule = Molecule::new(
        "3
H2O
O 0.000000 0.000000 0.117300
H 0.000000 0.757200 -0.469200
H 0.000000 -0.757200 -0.469200
",
    )
    .charge(0)
    .multi(1)
    .basis("cc-pvdz");
    restricted_hartree_fock(
        &mut molecule,
        &RhfOptions { verbosity: 0, basis_representation: RhfBasisRepresentation::Spherical, ..RhfOptions::default() },
    )
}

#[test]
fn factor_fock_and_coulomb_match_the_exact_integrals() -> Result<()> {
    let rhf = water()?;
    let exact = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let n = exact.number_of_aos();
    // A symmetric, indefinite "density": exercises both signs in K.
    let density = Array2::from_shape_fn((n, n), |(m, v)| ((m * 7 + v * 7 + m * v) as f64 * 0.37).sin() * 0.2);
    let h = Array2::<f64>::zeros((n, n));
    for threshold in [1.0e-6, 1.0e-10] {
        let factors = cholesky_two_step(exact, threshold)?;
        let f_exact = exact.fock(&h, &density)?;
        let f_factor = factors.fock(&h, &density)?;
        let j_exact = exact.coulomb_batch(std::slice::from_ref(&density))?.remove(0);
        let j_factor = factors.coulomb_batch(std::slice::from_ref(&density))?.remove(0);
        let largest = |a: &Array2<f64>, b: &Array2<f64>| (a - b).iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let (df, dj) = (largest(&f_exact, &f_factor), largest(&j_exact, &j_factor));
        let budget = threshold * density.iter().map(|x| x.abs()).sum::<f64>();
        println!("  tau {threshold:.0e} (rank {}): max |dF| {df:.2e}, max |dJ| {dj:.2e}, bound {budget:.2e}", factors.rank());
        assert!(df <= budget && dj <= budget, "factor Fock/J outside the threshold bound");
    }
    Ok(())
}

#[test]
fn casscf_on_cholesky_factors_matches_exact_integrals() -> Result<()> {
    let rhf = water()?;
    let exact = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let options = CasscfOptions {
        active_space: AbInitioCasciActiveSpace::new(vec![2, 3, 4, 5]),
        ci: CasciOptions { build_dense_hamiltonian: false, ..CasciOptions::default() },
        verbosity: 0,
        // Exact against factor integrals at the same stationary point.
        stability: crate::correlation::casscf::StabilityAction::Off,
        ..CasscfOptions::default()
    };
    let start = std::time::Instant::now();
    let reference = restricted_casscf(&rhf, exact, &options)?;
    println!("  exact: E = {:.10} ({} it, {:.2} s)", reference.energy, reference.iterations, start.elapsed().as_secs_f64());
    for threshold in [1.0e-6, 1.0e-8, 1.0e-10] {
        let factors = cholesky_two_step(exact, threshold)?;
        let start = std::time::Instant::now();
        let result = restricted_casscf(&rhf, &factors, &options)?;
        let error = result.energy - reference.energy;
        println!(
            "  Cholesky tau {threshold:.0e} (rank {}): E = {:.10}, error {error:+.2e} ({} it, {:.2} s)",
            factors.rank(),
            result.energy,
            result.iterations,
            start.elapsed().as_secs_f64()
        );
        assert!(error.abs() < 20.0 * threshold, "tau {threshold:.0e}: CASSCF energy off by {error:.2e}");
    }
    Ok(())
}
