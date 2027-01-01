//! Independent checks of the shell recurrence, packing and K contraction.
//! The reference computes each AO pair by the original Hermite expansion.

use super::*;
use crate::numeric::boys::BoysEvaluator;
use rayon::ThreadPoolBuilder;
use std::time::Instant;

const BUDGET: usize = 512 << 20;
const WATER: &str = "3
asymmetric
O 0.1 0.2 -0.3
H 0.2 1.1 -0.1
H 0.7 -0.2 0.5
";

/// Construct an erfc/erf-weighted operator with omega in inverse bohr.
fn separated(omega: f64, short_range: f64, long_range: f64) -> CoulombKernel {
    CoulombKernel::Separated {
        omega,
        short_range,
        long_range,
    }
}

/// Check the dimensionless radial input independently of angular recurrences.
/// Include the scalar ssss shortcut and all orders needed through i shells.
/// Tiny short-range remnants have no subtraction in the direct-interval path.
#[test]
fn shell_moments_match_original_intervals() {
    let evaluator = BoysEvaluator::new();
    for n in [0, 1, 3, 5, 8, 12, 4 * MAX_L] {
        let mut reference = vec![0.0; n + 1];
        let mut value = reference.clone();
        for rho in [0.003, 0.78, 20.0, 2.0e4] {
            for t in [0.0, 1e-12, 0.18, 3.04, 34.0, 59.95, 190.0, 2600.0] {
                for kernel in [
                    CoulombKernel::Full,
                    separated(0.0, 0.2, 1.0),
                    separated(1e-10, 0.0, 1.0),
                    separated(0.33, 0.19, 0.65),
                    separated(0.3, 0.157706, 1.0),
                    separated(0.11, 0.25, 0.0),
                    separated(1e8, 1.0, 0.0),
                    separated(1e8, 0.19, 0.65),
                    separated(0.2, 0.0, 1.0),
                    separated(0.3, 0.31, 0.31),
                ] {
                    kernel.boys_moments(rho, t, &mut reference);
                    value.fill(f64::NAN);
                    kernel.shell_moments(evaluator, rho, t, &mut value);
                    for (m, (&v, &r)) in value.iter().zip(&reference).enumerate() {
                        assert!(
                            (v - r).abs() <= 5e-14 * r.abs().max(0.01),
                            "{kernel:?} rho={rho} T={t} n={n} m={m} {v:e} vs {r:e}"
                        );
                    }
                }
            }
        }
    }
}

/// Compare all symmetry-unique integrals (hartree), including diagonal,
/// repeated-center and general mixed angular momentum quartets.
fn compare_packed(x: &PackedAoEri, y: &PackedAoEri) -> f64 {
    let n = x.number_of_aos();
    assert_eq!(n, y.number_of_aos());
    let mut max_error = 0.0_f64;
    for ab in 0..n * (n + 1) / 2 {
        for (cd, (&a, &b)) in x.pair_row(ab).iter().zip(y.pair_row(ab)).enumerate() {
            let error = (a - b).abs();
            assert!(error < 2e-12, "pairs {ab},{cd} |{a:e} - {b:e}|={error:e}");
            max_error = max_error.max(error);
        }
    }
    max_error
}

/// Compare both packed writer implementations at the exact preflight budget.
/// Changing the worker count affects scheduling alone. Include a short-range
/// hybrid, a pure long-range interaction and two mixed kernels.
#[test]
fn shell_integrals_match_hermite_in_both_bases_and_pools() {
    let mut molecule = Molecule::new(WATER).basis("cc-pvdz");
    for (spherical, kernel) in [
        (true, separated(0.3, 0.157706, 1.0)),
        (false, separated(0.33, 0.19, 0.65)),
        (true, separated(0.11, 0.25, 0.0)),
        (false, separated(0.2, 0.0, 1.0)),
    ] {
        let reference = build_hermite(&mut molecule, spherical, kernel, BUDGET).unwrap();
        for workers in [1, 4] {
            let pool = ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            let calculated = pool.install(|| {
                let bytes = shell_storage(&molecule, spherical).unwrap();
                assert!(bytes < BUDGET);
                build(&mut molecule, spherical, kernel, bytes).unwrap()
            });
            let delta = compare_packed(&calculated, &reference);
            eprintln!("shell ERIs spherical={spherical} threads={workers} {kernel:?} max |d|={delta:e} Eh");
        }
    }
}

/// Check contracted high angular momenta using a small subset of a triple-zeta
/// basis. The f shell exercises the general vertical/HRR recurrence and the
/// nontrivial solid-harmonic transform without a large reference tensor.
#[test]
fn high_angular_momentum_and_scrambled_cartesian_layout() {
    let mut m = Molecule::new(
        "2
CH
C .2 -.1 .3
H .7 .8 -.2
",
    )
    .basis("cc-pvtz");
    m.atom[0]
        .basis
        .shells
        .retain(|shell| shell.lshells.len() == 10);
    assert!(!m.atom[0].basis.shells.is_empty());
    m.atom[1]
        .basis
        .shells
        .retain(|shell| shell.lshells.len() <= 3);
    let kernel = separated(0.33, 0.19, 0.65);
    for spherical in [false, true] {
        assert!(shell_storage(&m, spherical).unwrap() <= BUDGET);
        let reference = build_hermite(&mut m, spherical, kernel, BUDGET).unwrap();
        let calculated = build(&mut m, spherical, kernel, BUDGET).unwrap();
        compare_packed(&calculated, &reference);
    }
    // A user-specified Cartesian ordering cannot be silently reordered.
    m.atom[0].basis.shells[0].lshells.swap(0, 1);
    assert!(shell_storage(&m, false).is_none());
    let a = build_hermite(&mut m, false, kernel, BUDGET).unwrap();
    let b = build(&mut m, false, kernel, BUDGET).unwrap();
    assert_eq!(compare_packed(&a, &b), 0.0);
}

/// Explicit ordered O(n^4) contraction. This reference accepts a general
/// real AO density and applies neither spin factors nor an exchange sign.
fn ordered_exchange(p: &Array2<f64>, eris: &PackedAoEri) -> Array2<f64> {
    let n = p.nrows();
    let mut matrix = Array2::zeros((n, n));
    matrix
        .axis_iter_mut(ndarray::Axis(0))
        .into_par_iter()
        .enumerate()
        .for_each(|(mu, mut row)| {
            for nu in 0..n {
                let mut value = 0.0;
                for la in 0..n {
                    for si in 0..n {
                        value += p[(la, si)] * eris.get(mu, la, nu, si);
                    }
                }
                row[nu] = value;
            }
        });
    matrix
}

/// Isolate the K contraction from recurrence and basis errors. Distinct signed
/// ERIs and off-diagonal densities expose missing or doubled permutations.
#[test]
fn packed_exchange_matches_ordered_for_symmetric_and_general_densities() {
    for n in 1..=12 {
        let mut eri = PackedAoEri::zeros(n);
        for (k, element) in eri.values_mut().iter_mut().enumerate() {
            *element = ((k as f64 + 0.2) * 0.123).sin();
        }
        let p = Array2::from_shape_fn((n, n), |(i, j)| {
            (i as f64 * 0.2 - j as f64 * 0.33 + 0.8).cos()
        });
        let mut tiny = &p + &p.t();
        if n > 1 {
            tiny[(0, 1)] += 1e-13;
        }
        for density in [&p + &p.t(), &p - &p.t(), p.clone(), p.reversed_axes(), tiny] {
            let expected = ordered_exchange(&density, &eri);
            let actual = exchange_matrix(&density, &eri).unwrap();
            for ((i, j), &v) in actual.indexed_iter() {
                let delta = (v - expected[(i, j)]).abs();
                assert!(delta < 6e-14, "n={n} K[{i},{j}] error {delta:e}");
            }
        }
        assert!(exchange_matrix(&Array2::zeros((n, n + 1)), &eri).is_err());
    }
}

/// Optional in-process timing with the same molecule, exact kernels, density
/// and Rayon pool. All pair and output allocations are included. Run in an
/// isolated calculation directory with BEHEMOTH_RANGE_TIMING_XYZ set.
#[test]
#[ignore = "explicit comparison of the Hermite and shell routes"]
fn compare_separated_algorithms() {
    use std::hint::black_box;
    let path = std::env::var("BEHEMOTH_RANGE_TIMING_XYZ").unwrap();
    let xyz = std::fs::read_to_string(path).unwrap();
    let mut mol = Molecule::new(&xyz).basis("cc-pvdz");
    let bytes = 2 << 30;
    assert!(shell_storage(&mol, true).unwrap() < bytes);
    for (label, kernel) in [
        ("mixed", separated(0.3, 0.157706, 1.0)),
        ("CAM", separated(0.33, 0.19, 0.65)),
        ("LR", separated(0.3, 0.0, 1.0)),
        ("SR", separated(0.11, 0.25, 0.0)),
    ] {
        let start = Instant::now();
        let reference = build_hermite(&mut mol, true, kernel, bytes).unwrap();
        let old_s = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let fast = build(&mut mol, true, kernel, bytes).unwrap();
        let new_s = start.elapsed().as_secs_f64();
        let error = compare_packed(&fast, &reference);
        let n = fast.number_of_aos();
        eprintln!("RANGE_ERI {label} {n} {old_s:.9} {new_s:.9} {error:e}");
        if label == "mixed" {
            let p = Array2::from_shape_fn((n, n), |(i, j)| ((i + j) as f64 * 1.3).cos());
            for trial in 0..3 {
                let start = Instant::now();
                let a = black_box(ordered_exchange(&p, &fast));
                let old_s = start.elapsed().as_secs_f64();
                let start = Instant::now();
                let b = black_box(exchange_matrix(&p, &fast).unwrap());
                let new_s = start.elapsed().as_secs_f64();
                let error = (&a - &b).mapv(f64::abs).fold(0.0_f64, |x, &y| x.max(y));
                assert!(error < 1e-10);
                eprintln!("RANGE_K {trial} {n} {old_s:.9} {new_s:.9} {error:e}");
            }
        }
    }
}
