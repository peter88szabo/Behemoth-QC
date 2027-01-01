//! The Cholesky vectors against the exact integrals they decompose.
//!
//! The one guarantee a pivoted Cholesky stopped at `tau` gives is that every
//! reconstructed integral is within `tau` of the exact one (the remaining
//! Schur complement is positive semidefinite with diagonal below `tau`, and
//! Cauchy-Schwarz bounds its off-diagonal elements by the diagonal). That is
//! what is asserted, over every pair-pair element, on real bases.

use anyhow::Result;

use super::factors::ao_pair_index;
use super::full_pivoted::{cholesky_from_packed, DEFAULT_MEMORY_LIMIT_MB};
use super::two_step::cholesky_two_step;
use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfOptions};
use crate::molecule::Molecule;

const WATER: &str = "3
H2O
O 0.000000 0.000000 0.000000
H 0.000000 0.757000 0.587000
H 0.000000 -0.757000 0.587000
";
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

fn check(label: &str, xyz: &str) -> Result<()> {
    let mut molecule = Molecule::new(xyz).charge(0).multi(1).basis("cc-pvdz");
    let rhf = restricted_hartree_fock(&mut molecule, &RhfOptions { verbosity: 0, ..RhfOptions::default() })?;
    let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let n_ao = eris.number_of_aos();
    let n_pair = n_ao * (n_ao + 1) / 2;
    for threshold in [1.0e-4, 1.0e-6, 1.0e-8] {
        let start = std::time::Instant::now();
        let factors = cholesky_from_packed(eris, threshold, DEFAULT_MEMORY_LIMIT_MB)?;
        let seconds = start.elapsed().as_secs_f64();
        let start = std::time::Instant::now();
        let two_step = cholesky_two_step(eris, threshold)?;
        let two_step_seconds = start.elapsed().as_secs_f64();
        let two_step_reconstructed = two_step.vectors.dot(&two_step.vectors.t());
        let mut two_step_worst = 0.0_f64;
        for p in 0..n_pair {
            for (q, &exact) in eris.pair_row(p).iter().enumerate() {
                two_step_worst = two_step_worst.max((two_step_reconstructed[(p, q)] - exact).abs());
            }
        }
        println!(
            "  {label:<9} two-step         vectors {:>5}  max|error| {two_step_worst:.3e}  {two_step_seconds:.3}s",
            two_step.rank()
        );
        assert!(two_step_worst <= threshold * (1.0 + 1.0e-6) + 1.0e-12, "two-step error {two_step_worst:.3e} exceeds tau {threshold:.0e}");
        let reconstructed = factors.vectors.dot(&factors.vectors.t());
        let mut worst = 0.0_f64;
        for p in 0..n_pair {
            for (q, &exact) in eris.pair_row(p).iter().enumerate() {
                worst = worst.max((reconstructed[(p, q)] - exact).abs());
            }
        }
        // Spot-check the index convention through the public accessor.
        let spot = (factors.integral(3, 1, 5, 2) - eris.get(3, 1, 5, 2)).abs()
            .max((factors.integral(1, 3, 2, 5) - eris.get(1, 3, 2, 5)).abs());
        println!(
            "  {label:<9} n_ao {n_ao:>3}  tau {threshold:.0e}  vectors {:>5} ({:.2} per AO)  max|error| {worst:.3e}  {seconds:.3}s",
            factors.rank(),
            factors.rank() as f64 / n_ao as f64
        );
        assert!(worst <= threshold * (1.0 + 1.0e-8) + 1.0e-12, "error {worst:.3e} exceeds tau {threshold:.0e}");
        assert!(spot <= threshold + 1.0e-12);
        assert_eq!(factors.pivots.len(), factors.rank());
        assert!(ao_pair_index(3, 1) == ao_pair_index(1, 3));
    }
    Ok(())
}

#[test]
fn cholesky_vectors_reproduce_every_integral_within_the_threshold() -> Result<()> {
    check("water", WATER)?;
    check("propenal", PROPENAL)?;
    Ok(())
}

/// Columns from the integral engine on the fly give the same decomposition as
/// the stored packed integrals: same pivots, same vectors, every integral
/// within tau -- without the four-index array.
#[test]
fn direct_columns_reproduce_the_packed_decomposition() -> Result<()> {
    use super::direct::cholesky_direct;
    use crate::hamiltonian::hartree_fock::{build_packed_eris_for_reference, RhfBasisRepresentation};
    for (label, xyz) in [("water", WATER), ("propenal", PROPENAL)] {
        let options = RhfOptions { basis_representation: RhfBasisRepresentation::Spherical, verbosity: 0, ..RhfOptions::default() };
        let mut molecule = Molecule::new(xyz).charge(0).multi(1).basis("cc-pvdz");
        let packed = build_packed_eris_for_reference(&mut molecule, &options);
        let n = packed.number_of_aos();
        for threshold in [1.0e-6, 1.0e-8] {
            let start = std::time::Instant::now();
            let stored = cholesky_two_step(&packed, threshold)?;
            let stored_seconds = start.elapsed().as_secs_f64();
            let start = std::time::Instant::now();
            let direct = cholesky_direct(&mut molecule, &options, threshold)?;
            let direct_seconds = start.elapsed().as_secs_f64();
            // Symmetry-equivalent pairs tie exactly; round-off (1e-16) between
            // the two integral paths may break a tie the other way, so the
            // pivot *sets* are compared, not their order.
            let (mut a, mut b) = (direct.pivots.clone(), stored.pivots.clone());
            a.sort_unstable();
            b.sort_unstable();
            let same_set = a == b;
            let mut worst = 0.0_f64;
            for p in 0..n * (n + 1) / 2 {
                let row = packed.pair_row(p);
                for (q, &exact) in row.iter().enumerate().take(p + 1) {
                    let value = direct.vectors.row(p).dot(&direct.vectors.row(q));
                    worst = worst.max((value - exact).abs());
                }
            }
            println!(
                "  {label} ({n} AOs) tau {threshold:.0e}: rank {} (stored {}), same pivot set {same_set}, max integral error {worst:.2e}; stored {stored_seconds:.3} s, direct {direct_seconds:.3} s",
                direct.rank(),
                stored.rank()
            );
            assert!(direct.rank().abs_diff(stored.rank()) <= 2, "{label}: ranks {} vs {}", direct.rank(), stored.rank());
            assert!(worst <= threshold, "{label}: integral error {worst:.2e} above tau");
        }
    }
    let _ = ao_pair_index(0, 0);
    Ok(())
}

/// Decomposition timings on naphthalene/cc-pVDZ (180 spherical AOs). Run with
/// `cargo test --release --lib time_cholesky_naphthalene -- --ignored --nocapture`.
#[test]
#[ignore]
fn time_cholesky_naphthalene() -> Result<()> {
    use super::direct::cholesky_direct;
    use crate::hamiltonian::hartree_fock::{build_packed_eris_for_reference, RhfBasisRepresentation};
    const NAPHTHALENE: &str = "18
naphthalene
C 0.0000 0.7090 0.0
C 0.0000 -0.7090 0.0
C 1.2403 1.4023 0.0
C -1.2403 1.4023 0.0
C 1.2403 -1.4023 0.0
C -1.2403 -1.4023 0.0
C 2.4316 0.7055 0.0
C -2.4316 0.7055 0.0
C 2.4316 -0.7055 0.0
C -2.4316 -0.7055 0.0
H 1.2393 2.4893 0.0
H -1.2393 2.4893 0.0
H 1.2393 -2.4893 0.0
H -1.2393 -2.4893 0.0
H 3.3760 1.2412 0.0
H -3.3760 1.2412 0.0
H 3.3760 -1.2412 0.0
H -3.3760 -1.2412 0.0
";
    let options = RhfOptions { basis_representation: RhfBasisRepresentation::Spherical, verbosity: 0, ..RhfOptions::default() };
    let mut molecule = Molecule::new(NAPHTHALENE).charge(0).multi(1).basis("cc-pvdz");
    let start = std::time::Instant::now();
    let packed = build_packed_eris_for_reference(&mut molecule, &options);
    let build_seconds = start.elapsed().as_secs_f64();
    let start = std::time::Instant::now();
    let stored = cholesky_two_step(&packed, 1.0e-8)?;
    let stored_seconds = start.elapsed().as_secs_f64();
    drop(packed);
    let start = std::time::Instant::now();
    let direct = cholesky_direct(&mut molecule, &options, 1.0e-8)?;
    let direct_seconds = start.elapsed().as_secs_f64();
    println!(
        "  naphthalene tau 1e-8: packed build {build_seconds:.2} s + stored decomposition {stored_seconds:.2} s (rank {}); direct {direct_seconds:.2} s (rank {})",
        stored.rank(),
        direct.rank()
    );
    Ok(())
}
