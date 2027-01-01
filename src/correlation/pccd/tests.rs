//! Stage 1 pCCD tests.
//!
//! The single-pair case is checked against a closed-form root rather than a
//! stored number. Collapsing the residual to one occupied and one virtual
//! orbital leaves an exact quadratic, so the solver can be tested without any
//! electronic structure at all and without trusting a reference implementation.

use ndarray::{array, Array2};

use super::amplitudes::{correlation_energy, solve_amplitudes, t_residual};
use super::integrals::PccdSlices;
use super::options::PccdOptions;

/// A one-occupied, one-virtual problem with chosen integrals.
///
/// `ovvo` equals `oovv` because they are the same integral for real orbitals,
/// so the fixture is a physically reachable set of slices rather than five
/// independent numbers.
fn single_pair_slices() -> PccdSlices {
    PccdSlices {
        oooo: array![[0.7]],
        oovv: array![[0.3]],
        ovov: array![[0.2]],
        ovvo: array![[0.3]],
        vvvv: array![[0.5]],
    }
}

/// For `O = V = 1` the residual collapses to an exact quadratic
/// `r(t) = v + B t - v t^2`, with
/// `B = 2 D - 4 J + 2 v + <ii|ii> + <aa|aa>`,
/// where `v = <ii|aa>`, `J = <ia|ia>` and `<ia|ai> = v`. The root reached from
/// `t = 0` is the one with the minus sign.
fn single_pair_reference_amplitude(denominator: f64) -> f64 {
    let v = 0.3;
    let j = 0.2;
    let b = 2.0 * denominator - 4.0 * j + 2.0 * v + 0.7 + 0.5;
    (b - (b * b + 4.0 * v * v).sqrt()) / (2.0 * v)
}

fn quiet_options() -> PccdOptions {
    PccdOptions {
        verbosity: 0,
        amplitude_threshold: 1.0e-13,
        ..PccdOptions::default()
    }
}

#[test]
fn residual_at_zero_amplitudes_is_the_coulomb_pair_slice() {
    // Every term of the residual carries at least one amplitude except the
    // leading (ii|aa), so a zero guess must return that slice exactly. This is
    // what makes the first Jacobi step an MP2-like estimate.
    let slices = single_pair_slices();
    let denominators = array![[1.0]];
    let amplitudes = Array2::<f64>::zeros((1, 1));

    let residual = t_residual(&slices, &denominators, &amplitudes);

    assert!((residual[(0, 0)] - slices.oovv[(0, 0)]).abs() < 1.0e-15);
}

#[test]
fn single_pair_amplitude_matches_the_closed_form_root() {
    let slices = single_pair_slices();
    let denominator = 1.0;
    let denominators = array![[denominator]];

    let solution = solve_amplitudes(&slices, &denominators, &quiet_options())
        .expect("the single-pair amplitude equation converges");

    assert!(solution.converged);
    let expected = single_pair_reference_amplitude(denominator);
    assert!(
        (solution.amplitudes[(0, 0)] - expected).abs() < 1.0e-10,
        "amplitude {} against closed form {expected}",
        solution.amplitudes[(0, 0)]
    );
    assert!(
        (solution.correlation_energy - 0.3 * expected).abs() < 1.0e-10,
        "Ec = sum (ii|aa) t must reproduce the closed-form product"
    );
}

#[test]
fn a_larger_denominator_gives_a_smaller_amplitude() {
    // The weak-correlation limit: as the gap grows the pair amplitude must fall
    // off like -(ii|aa) / 2D, so a wider gap is a smaller amplitude.
    let slices = single_pair_slices();
    let options = quiet_options();

    let tight = solve_amplitudes(&slices, &array![[1.0]], &options).expect("converges");
    let wide = solve_amplitudes(&slices, &array![[4.0]], &options).expect("converges");

    assert!(tight.amplitudes[(0, 0)] < 0.0 && wide.amplitudes[(0, 0)] < 0.0);
    assert!(
        wide.amplitudes[(0, 0)].abs() < tight.amplitudes[(0, 0)].abs(),
        "a wider gap must give a smaller pair amplitude"
    );
}

#[test]
fn converged_amplitudes_annihilate_the_residual() {
    let slices = single_pair_slices();
    let denominators = array![[1.0]];
    let options = quiet_options();

    let solution = solve_amplitudes(&slices, &denominators, &options).expect("converges");
    let residual = t_residual(&slices, &denominators, &solution.amplitudes);

    assert!(residual[(0, 0)].abs() < options.amplitude_threshold);
}

#[test]
fn correlation_energy_contracts_the_coulomb_slice() {
    let slices = single_pair_slices();
    let amplitudes = array![[-0.25]];
    assert!((correlation_energy(&slices, &amplitudes) - 0.3 * -0.25).abs() < 1.0e-15);
}

#[test]
fn pair_symmetry_error_detects_a_broken_integral_convention() {
    let mut slices = single_pair_slices();
    assert!(slices.pair_symmetry_error() < 1.0e-15);

    slices.ovvo[(0, 0)] = 0.45;
    assert!((slices.pair_symmetry_error() - 0.15).abs() < 1.0e-15);
}

#[test]
fn a_vanishing_gap_is_refused_rather_than_divided_by() {
    let slices = single_pair_slices();
    let denominators = array![[1.0e-15]];

    let error = solve_amplitudes(&slices, &denominators, &quiet_options())
        .expect_err("a vanishing pair denominator must be refused");
    assert!(error.to_string().contains("vanishing gap"));
}

#[test]
fn a_two_pair_problem_converges_and_is_stationary() {
    // Two occupied and three virtual orbitals with asymmetric integrals, so the
    // non-symmetric index orders in the residual are actually exercised: a
    // transposed OOOO or VVVV would change the answer here but not in the
    // single-pair case.
    let slices = PccdSlices {
        oooo: array![[0.90, 0.31], [0.27, 0.80]],
        oovv: array![[0.21, 0.14, 0.09], [0.17, 0.12, 0.07]],
        ovov: array![[0.18, 0.11, 0.06], [0.15, 0.10, 0.05]],
        ovvo: array![[0.21, 0.14, 0.09], [0.17, 0.12, 0.07]],
        vvvv: array![
            [0.60, 0.22, 0.13],
            [0.19, 0.55, 0.16],
            [0.11, 0.14, 0.50]
        ],
    };
    let denominators = array![[1.1, 1.7, 2.3], [0.9, 1.5, 2.1]];
    let options = quiet_options();

    let solution = solve_amplitudes(&slices, &denominators, &options).expect("converges");

    assert!(solution.converged);
    let residual = t_residual(&slices, &denominators, &solution.amplitudes);
    let largest = residual.iter().fold(0.0f64, |acc, r| acc.max(r.abs()));
    assert!(
        largest < options.amplitude_threshold,
        "the returned amplitudes must annihilate the residual, got {largest:.3e}"
    );
    assert!(
        solution.correlation_energy < 0.0,
        "a positive-definite pair problem must lower the energy"
    );
}

// ---------------------------------------------------------------------------
// Integral assembly
// ---------------------------------------------------------------------------

use std::cell::Cell;
use std::ops::Range;

use ndarray::Array4;

use super::integral_assembly::{assemble_gradient_integrals, assemble_pair_matrices};

/// A block source whose value encodes its four absolute orbital indices, so any
/// transposition or off-by-one in the assembler changes the answer.
fn probe(p: usize, q: usize, r: usize, s: usize) -> f64 {
    1.0 + p as f64 + 10.0 * q as f64 + 100.0 * r as f64 + 1000.0 * s as f64
}

fn probe_block(
    first: Range<usize>,
    second: Range<usize>,
    third: Range<usize>,
    fourth: Range<usize>,
) -> anyhow::Result<Array4<f64>> {
    let shape = (first.len(), second.len(), third.len(), fourth.len());
    let mut tensor = Array4::<f64>::zeros(shape);
    for (a, p) in first.clone().enumerate() {
        for (b, q) in second.clone().enumerate() {
            for (c, r) in third.clone().enumerate() {
                for (d, s) in fourth.clone().enumerate() {
                    tensor[(a, b, c, d)] = probe(p, q, r, s);
                }
            }
        }
    }
    Ok(tensor)
}

#[test]
fn assembled_pair_matrices_pick_the_physicist_elements() {
    // The probe returns chemists' blocks, so the expected values are the
    // chemists' images of the physicist objects: <pq|rs> = (pr|qs).
    let active = 1..7; // absolute MO indices, with a frozen core below
    let one_electron = Array2::<f64>::zeros((6, 6));

    let set = assemble_pair_matrices(active.clone(), 2, one_electron, 2, probe_block)
        .expect("the probe block source never fails");

    for (i, p) in active.clone().enumerate() {
        for (j, q) in active.clone().enumerate() {
            assert_eq!(set.gppqq[(i, j)], probe(p, q, p, q), "<pp|qq> = (pq|pq)");
            assert_eq!(set.gpqpq[(i, j)], probe(p, p, q, q), "<pq|pq> = (pp|qq)");
        }
    }
}

#[test]
fn the_chunk_width_changes_cost_but_not_the_answer() {
    let active = 0..9; // nine orbitals, not a multiple of the chunk widths
    let one_electron = Array2::<f64>::zeros((9, 9));

    let reference =
        assemble_pair_matrices(active.clone(), 3, one_electron.clone(), 9, probe_block)
            .expect("assembles");

    for chunk in [1usize, 2, 4, 16] {
        let calls = Cell::new(0usize);
        let set = assemble_pair_matrices(
            active.clone(),
            3,
            one_electron.clone(),
            chunk,
            |a, b, c, d| {
                calls.set(calls.get() + 1);
                probe_block(a, b, c, d)
            },
        )
        .expect("assembles");

        assert_eq!(set.gppqq, reference.gppqq, "chunk {chunk} changed <pp|qq>");
        assert_eq!(set.gpqpq, reference.gpqpq, "chunk {chunk} changed <pq|pq>");

        // Two blocks per tile pair.
        let tiles = 9usize.div_ceil(chunk.min(9));
        assert_eq!(calls.get(), 2 * tiles * tiles, "chunk {chunk} call count");
    }
}

#[test]
fn the_derived_slices_are_blocks_of_the_pair_matrices() {
    // The five slices the residual consumes are sub-blocks of gppqq and gpqpq,
    // and <ia|ai> is the same array as <ii|aa> rather than a second transform.
    let active = 0..5;
    let occupied = 2usize;
    let set = assemble_pair_matrices(
        active.clone(),
        occupied,
        Array2::<f64>::zeros((5, 5)),
        3,
        probe_block,
    )
    .expect("assembles");
    let slices = set.slices();

    for i in 0..occupied {
        for j in 0..occupied {
            assert_eq!(slices.oooo[(i, j)], set.gppqq[(i, j)]);
        }
        for a in 0..3 {
            assert_eq!(slices.oovv[(i, a)], set.gppqq[(i, occupied + a)]);
            assert_eq!(slices.ovov[(i, a)], set.gpqpq[(i, occupied + a)]);
        }
    }
    assert_eq!(slices.ovvo, slices.oovv);
    assert!(slices.pair_symmetry_error() < 1.0e-15);
}

#[test]
fn the_gradient_integrals_pick_the_right_three_index_elements() {
    let active = 0..4;
    let integrals =
        assemble_gradient_integrals(active.clone(), 2, probe_block).expect("assembles");

    for u in 0..4 {
        for t in 0..4 {
            for p in 0..4 {
                // pair_hop(u,t,p) = <up|tp> = (ut|pp)
                assert_eq!(integrals.pair_hop[(u, t, p)], probe(u, t, p, p));
                // pair_open(u,t,p) = <ut|pp> = (up|tp)
                assert_eq!(integrals.pair_open[(u, t, p)], probe(u, p, t, p));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// End-to-end: a real reference, real integrals
// ---------------------------------------------------------------------------

use crate::hamiltonian::hartree_fock::RhfOptions;
use crate::molecule::Molecule;

use super::driver::{closed_shell_oo_pccd, closed_shell_pccd};

const H2_GEOMETRY: &str = "2
h2
H 0.00000 0.00000 0.00000
H 0.00000 0.00000 0.74000
";
const WATER_GEOMETRY: &str = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";

/// Runs RHF then pCCD and returns the result.
fn run(geometry: &str, basis: &str) -> super::result::PccdResult {
    let mut molecule = Molecule::new(geometry).charge(0).multi(1).basis(basis);
    let reference = molecule
        .hartree_fock_closed_shell(&RhfOptions {
            verbosity: 0,
            ..RhfOptions::default()
        })
        .expect("the reference converges");
    closed_shell_pccd(
        &reference,
        &PccdOptions {
            verbosity: 0,
            ..PccdOptions::default()
        },
    )
    .expect("pCCD converges")
}

/// Cross-code reference values from **PyBEST 2.2.0** `RpCCD`, all-electron
/// (`ncore=0`), on the same geometries and basis sets.
///
/// Generated with `pybest.geminals.RpCCD` after `pybest.wrappers.RHF`; see
/// the corresponding reference energy.
///
/// The tolerance is set above the measured agreement rather than at it. The
/// largest observed deviation is 3.8e-9 Eh in the correlation energy, which is
/// *smaller* than the 1.4e-8 Eh difference in the underlying RHF energies --
/// the two codes converge their references to slightly different points, and
/// the pCCD treatment on top agrees to better than that.
const PYBEST_REFERENCE: &[(&str, &str, f64, f64)] = &[
    // geometry name, basis, E_RHF, Ec(pCCD)
    ("h2", "sto-3g", -1.116_759_307_395, -0.020_524_527_093),
    ("h2", "6-31g", -1.126_755_317_197, -0.016_678_956_692),
    ("water", "sto-3g", -74.958_482_591_692, -0.024_402_910_706),
    ("water", "6-31g", -75.980_555_239_522, -0.036_037_572_060),
];

/// Tolerance on the correlation energy against PyBEST, in Hartree.
const PYBEST_TOLERANCE: f64 = 5.0e-8;

#[test]
fn correlation_energy_matches_pybest() {
    for &(name, basis, reference_energy, correlation_energy) in PYBEST_REFERENCE {
        let geometry = match name {
            "h2" => H2_GEOMETRY,
            "water" => WATER_GEOMETRY,
            other => panic!("unknown geometry {other}"),
        };
        let result = run(geometry, basis);

        assert!(result.converged);
        assert!(!result.orbital_optimised);

        let reference_difference = (result.reference_energy - reference_energy).abs();
        assert!(
            reference_difference < PYBEST_TOLERANCE,
            "{name}/{basis}: E_RHF {} against PyBEST {reference_energy}, difference {reference_difference:.3e}",
            result.reference_energy
        );

        let correlation_difference = (result.correlation_energy - correlation_energy).abs();
        assert!(
            correlation_difference < PYBEST_TOLERANCE,
            "{name}/{basis}: Ec {} against PyBEST {correlation_energy}, difference {correlation_difference:.3e}",
            result.correlation_energy
        );
    }
}

#[test]
fn h2_sto3g_pccd_is_full_ci() {
    // With two electrons the seniority-zero space is the whole singlet space
    // that mixes with the ground state, so pCCD is exact here. This is an
    // independent check on the integral slices and the residual that does not
    // route through any other code: the STO-3G H2 full-CI energy at 0.74 A is
    // -1.1372838 Eh.
    let result = run(H2_GEOMETRY, "sto-3g");
    assert!(
        (result.total_energy - -1.137_283_8).abs() < 1.0e-6,
        "H2/STO-3G pCCD must reproduce full CI, got {}",
        result.total_energy
    );
}

// ---------------------------------------------------------------------------
// Stage 2 and 3: Lambda, densities, orbital gradient, orbital optimisation
// ---------------------------------------------------------------------------

use super::driver::gradient_against_finite_differences;

#[test]
fn orbital_gradient_matches_finite_differences() {
    // The single decisive test for Stage 2 and 3. It differentiates the
    // converged pCCD energy, so it exercises the Lambda equations, the response
    // density matrices and the gradient contraction at once -- any one of them
    // wrong and this fails.
    for (geometry, basis) in [(H2_GEOMETRY, "6-31g"), (WATER_GEOMETRY, "sto-3g")] {
        let mut molecule = Molecule::new(geometry).charge(0).multi(1).basis(basis);
        let reference = molecule
            .hartree_fock_closed_shell(&RhfOptions {
                verbosity: 0,
                ..RhfOptions::default()
            })
            .expect("the reference converges");
        let options = PccdOptions {
            verbosity: 0,
            amplitude_threshold: 1.0e-12,
            ..PccdOptions::default()
        };

        let (analytic, numerical) =
            gradient_against_finite_differences(&reference, &options, 1.0e-4)
                .expect("both gradients are available");

        let largest = numerical.iter().fold(0.0f64, |acc, v| acc.max(v.abs()));
        let error = analytic
            .iter()
            .zip(numerical.iter())
            .map(|(a, n)| (a - n).abs())
            .fold(0.0f64, f64::max);
        assert!(
            error < 1.0e-6,
            "{basis}: analytic vs finite-difference orbital gradient differs by {error:.3e} \
             (largest element {largest:.3e})"
        );
    }
}

fn run_optimised(geometry: &str, basis: &str) -> super::result::PccdResult {
    let mut molecule = Molecule::new(geometry).charge(0).multi(1).basis(basis);
    let reference = molecule
        .hartree_fock_closed_shell(&RhfOptions {
            verbosity: 0,
            ..RhfOptions::default()
        })
        .expect("the reference converges");
    super::driver::closed_shell_oo_pccd(
        &reference,
        &PccdOptions {
            verbosity: 0,
            ..PccdOptions::default()
        },
    )
    .expect("orbital-optimised pCCD converges")
}

/// Cross-code reference values from **PyBEST 2.2.0** `ROOpCCD`, all-electron,
/// on the same geometries and basis sets.
///
/// Compared on the **total** energy rather than the correlation energy. After
/// the orbitals rotate, "reference energy" and "correlation energy" are a
/// split of one number that the two codes need not make identically; the total
/// is the physical quantity and is what an orbital optimisation minimises.
const PYBEST_OO_REFERENCE: &[(&str, &str, f64)] = &[
    ("h2", "sto-3g", -1.137_283_834_488),
    ("h2", "6-31g", -1.151_672_544_911),
    ("water", "sto-3g", -74.986_619_195_081),
    ("water", "6-31g", -76.032_899_419_598),
];

#[test]
fn orbital_optimised_energy_matches_pybest() {
    for &(name, basis, expected) in PYBEST_OO_REFERENCE {
        let geometry = match name {
            "h2" => H2_GEOMETRY,
            "water" => WATER_GEOMETRY,
            other => panic!("unknown geometry {other}"),
        };
        let result = run_optimised(geometry, basis);

        assert!(result.orbital_optimised);
        assert!(
            result.orbital_gradient_norm < 1.0e-6,
            "{name}/{basis}: orbital gradient {:.3e} is not converged",
            result.orbital_gradient_norm
        );

        let difference = (result.total_energy - expected).abs();
        assert!(
            difference < 1.0e-7,
            "{name}/{basis}: OO-pCCD total {} against PyBEST {expected}, difference {difference:.3e}",
            result.total_energy
        );
    }
}

/// Runs pCCD with a frozen core, optionally orbital-optimised.
fn run_frozen_core(
    geometry: &str,
    basis: &str,
    frozen: usize,
    optimise: bool,
) -> super::result::PccdResult {
    let mut molecule = Molecule::new(geometry).charge(0).multi(1).basis(basis);
    let reference = molecule
        .hartree_fock_closed_shell(&RhfOptions {
            verbosity: 0,
            ..RhfOptions::default()
        })
        .expect("the reference converges");
    let options = PccdOptions {
        frozen_occupied_orbitals: frozen,
        verbosity: 0,
        ..PccdOptions::default()
    };
    if optimise {
        closed_shell_oo_pccd(&reference, &options).expect("OO-pCCD converges")
    } else {
        closed_shell_pccd(&reference, &options).expect("pCCD converges")
    }
}

#[test]
fn a_frozen_core_matches_pybest_with_and_without_orbital_optimisation() {
    // Cross-code reference values from **PyBEST 2.2.0** on water/6-31G with
    // `AufbauOccModel(..., ncore=1)`, which is PyBEST's own default for this
    // molecule. Both classes were run: `RpCCD` and `ROOpCCD`.
    //
    // This test exists because its absence hid a real defect. Before the
    // inactive Fock was built (see `super::inactive_fock`), a frozen-core pCCD
    // used the *bare* one-electron Hamiltonian over the active window, so the
    // active orbitals moved in the field of a molecule stripped of its core
    // electrons. Nothing failed: the amplitudes converged and the correlation
    // energy looked entirely reasonable. Only a cross-code number catches that.
    const PYBEST_FROZEN: f64 = -76.016395029278;
    const PYBEST_FROZEN_OPTIMISED: f64 = -76.032658001167;

    for (optimise, expected, label) in [
        (false, PYBEST_FROZEN, "pCCD"),
        (true, PYBEST_FROZEN_OPTIMISED, "OO-pCCD"),
    ] {
        let result = run_frozen_core(WATER_GEOMETRY, "6-31g", 1, optimise);
        assert_eq!(result.frozen_occupied, 1);
        let difference = (result.total_energy - expected).abs();
        assert!(
            difference < 1.0e-7,
            "{label} with a frozen core: {} against PyBEST {expected}, difference {difference:.3e}",
            result.total_energy
        );
    }
}

#[test]
fn freezing_the_core_raises_the_energy_but_keeps_the_orbital_optimisation_working() {
    // Freezing removes correlation, so the energy must rise; and orbital
    // optimisation must still lower it from wherever the frozen calculation
    // starts. Together these say the frozen core narrows the active space
    // without breaking the rotation machinery -- which is the thing that used
    // to be refused outright rather than implemented.
    let frozen = run_frozen_core(WATER_GEOMETRY, "6-31g", 1, false);
    let frozen_optimised = run_frozen_core(WATER_GEOMETRY, "6-31g", 1, true);
    let all_electron = run_frozen_core(WATER_GEOMETRY, "6-31g", 0, false);

    assert!(
        frozen.total_energy > all_electron.total_energy,
        "freezing the core must remove correlation, not add it: {} against {}",
        frozen.total_energy,
        all_electron.total_energy
    );
    assert!(
        frozen_optimised.total_energy < frozen.total_energy,
        "orbital optimisation must still lower the energy with a frozen core: {} against {}",
        frozen_optimised.total_energy,
        frozen.total_energy
    );
    assert!(
        frozen_optimised.orbital_gradient_norm < 1.0e-6,
        "frozen-core orbital gradient {:.3e} is not converged",
        frozen_optimised.orbital_gradient_norm
    );
}

#[test]
fn orbital_optimisation_lowers_the_energy_it_starts_from() {
    // The defining property: optimising the orbitals for pCCD cannot raise the
    // energy, and for anything past a single pair it strictly lowers it. H2 in
    // STO-3G is the exception -- one occupied and one virtual orbital leave
    // pCCD already exact, so there is nothing for a rotation to recover.
    let frozen = run(WATER_GEOMETRY, "6-31g");
    let optimised = run_optimised(WATER_GEOMETRY, "6-31g");
    assert!(
        optimised.total_energy < frozen.total_energy,
        "orbital optimisation must lower the energy: {} against {}",
        optimised.total_energy,
        frozen.total_energy
    );
    assert!(!frozen.orbital_optimised && optimised.orbital_optimised);
}

#[test]
fn optimised_orbitals_stay_orthonormal() {
    // exp(kappa) is orthogonal for antisymmetric kappa, so the rotated
    // orbitals satisfy C^T S C = 1 without any reorthogonalisation. If the
    // rotation machinery drifted, the energy would still look plausible.
    let mut molecule = Molecule::new(WATER_GEOMETRY)
        .charge(0)
        .multi(1)
        .basis("sto-3g");
    let reference = molecule
        .hartree_fock_closed_shell(&RhfOptions {
            verbosity: 0,
            ..RhfOptions::default()
        })
        .expect("the reference converges");
    let result = super::driver::closed_shell_oo_pccd(
        &reference,
        &PccdOptions {
            verbosity: 0,
            ..PccdOptions::default()
        },
    )
    .expect("converges");

    let overlap = result.orbitals.t().dot(&reference.overlap.dot(&result.orbitals));
    let orbitals = overlap.nrows();
    let error = (0..orbitals)
        .flat_map(|i| (0..orbitals).map(move |j| (i, j)))
        .map(|(i, j)| {
            let expected = if i == j { 1.0 } else { 0.0 };
            (overlap[(i, j)] - expected).abs()
        })
        .fold(0.0f64, f64::max);
    assert!(error < 1.0e-12, "orthonormality error {error:.3e}");
}

#[test]
fn the_fitted_backend_reproduces_the_exact_one() {
    // Ladder step 8: quantify the density-fitting error in the correlation
    // energy rather than assume it is small. The two backends run on the same
    // orbitals, so the only difference is where the integrals came from.
    let mut molecule = Molecule::new(WATER_GEOMETRY)
        .charge(0)
        .multi(1)
        .basis("cc-pvdz");
    let reference = molecule
        .hartree_fock_closed_shell(&RhfOptions {
            verbosity: 0,
            ..RhfOptions::default()
        })
        .expect("the reference converges");
    let options = PccdOptions {
        verbosity: 0,
        ..PccdOptions::default()
    };

    let exact = super::driver::closed_shell_pccd(&reference, &options).expect("exact converges");

    let provider = crate::integrals::ri_jk::InCoreRiJk::new(
        &molecule,
        "cc-pvdz-rifit",
        reference.basis_representation,
    )
    .expect("the correlation-fitting domain builds");
    let fitted = super::driver::closed_shell_pccd_fitted(&reference, &provider, &options)
        .expect("fitted converges");

    assert_eq!(fitted.auxiliary_basis.as_deref(), Some("cc-pvdz-rifit"));
    assert!(exact.auxiliary_basis.is_none());

    let difference = (fitted.correlation_energy - exact.correlation_energy).abs();
    println!(
        "RI-vs-exact water/cc-pVDZ: exact Ec = {:.12}, fitted Ec = {:.12}, difference = {difference:.3e}",
        exact.correlation_energy, fitted.correlation_energy
    );
    // The fitting error on a correlation energy with a matched -rifit basis is
    // a fraction of a millihartree; this guards the convention and the
    // plumbing, not the auxiliary basis quality.
    assert!(
        difference < 1.0e-3,
        "density fitting moved the pCCD correlation energy by {difference:.3e} Eh"
    );
}

#[test]
fn the_reported_energies_are_internally_consistent() {
    // reference + correlation must equal total for both paths. They are built
    // from different quantities once the orbitals rotate -- the determinant
    // energy of the optimised orbitals, not the SCF energy -- so this is worth
    // asserting rather than assuming.
    for optimised in [false, true] {
        let result = if optimised {
            run_optimised(WATER_GEOMETRY, "sto-3g")
        } else {
            run(WATER_GEOMETRY, "sto-3g")
        };
        let residual =
            (result.reference_energy + result.correlation_energy - result.total_energy).abs();
        assert!(
            residual < 1.0e-12,
            "optimised={optimised}: reference + correlation - total = {residual:.3e}"
        );
        if !optimised {
            // Without rotation the reference orbitals are the SCF ones.
            assert!((result.reference_energy - result.scf_energy).abs() < 1.0e-9);
        } else {
            // Rotation lowers the total but need not lower the determinant
            // energy on its own; only the sum is variational here.
            assert!(result.total_energy < result.scf_energy);
        }
    }
}

#[test]
#[ignore = "timing probe, not a regression gate"]
fn oo_timing_breakdown() {
    for (geometry, basis) in [(WATER_GEOMETRY, "sto-3g"), (WATER_GEOMETRY, "6-31g")] {
        let mut molecule = Molecule::new(geometry).charge(0).multi(1).basis(basis);
        let reference = molecule
            .hartree_fock_closed_shell(&RhfOptions { verbosity: 0, ..RhfOptions::default() })
            .expect("converges");
        let result = super::driver::closed_shell_oo_pccd(
            &reference,
            &PccdOptions { verbosity: 0, ..PccdOptions::default() },
        )
        .expect("converges");
        let t = result.timings;
        println!(
            "TIMING {basis:<8} macro={:<3} total={:.3}s  integrals={:.3}s ({:.0}%)  amplitudes={:.3}s ({:.0}%)  lambda={:.3}s ({:.0}%)  gradient={:.3}s ({:.0}%)",
            result.orbital_iterations,
            t.total,
            t.integral_transform, 100.0 * t.integral_transform / t.total,
            t.amplitudes, 100.0 * t.amplitudes / t.total,
            t.multipliers, 100.0 * t.multipliers / t.total,
            t.orbital_gradient, 100.0 * t.orbital_gradient / t.total,
        );
    }
}
