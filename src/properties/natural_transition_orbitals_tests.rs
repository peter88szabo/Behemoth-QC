//! The natural transition orbital decomposition, against closed forms.
//!
//! Every test here builds an amplitude matrix whose decomposition is known by
//! construction, so the assertions are exact statements rather than
//! regressions against a previous run.

use ndarray::{array, Array2};

use super::natural_transition_orbitals::{
    natural_transition_orbitals, transition_orbital_diagnostic,
};

/// The number of AOs the test orbitals are expressed in. Real occupied and
/// virtual blocks are both `(n_ao, n_orbital)` and therefore share their row
/// count; the helper below preserves that, since the decomposition checks it.
const AOS: usize = 8;

/// A block of `n` orthonormal "orbitals" starting at AO `offset`: columns of
/// the identity, so contracting with a coefficient vector reproduces that
/// vector, shifted into its own slice of the AO space.
fn orbitals(offset: usize, n: usize) -> Array2<f64> {
    Array2::from_shape_fn(
        (AOS, n),
        |(ao, orbital)| {
            if ao == offset + orbital {
                1.0
            } else {
                0.0
            }
        },
    )
}

/// Occupied orbitals occupy the first AOs, virtuals the ones after them, so
/// the two blocks are distinguishable in the AO vectors they produce.
fn occupied(n: usize) -> Array2<f64> {
    orbitals(0, n)
}

fn virtuals(n_occupied: usize, n: usize) -> Array2<f64> {
    orbitals(n_occupied, n)
}

/// A rank-one amplitude matrix is one clean promotion, and the decomposition
/// must say exactly that: one pair carrying everything.
///
/// `T = u v^T` for unit vectors `u` and `v` has a single nonzero singular
/// value, so there is one pair with weight one and a participation ratio of
/// one. Anything else -- a second pair above the cutoff, a weight short of
/// one -- means the eigenvalue filtering or the normalisation is wrong.
#[test]
fn a_rank_one_excitation_is_a_single_pair() {
    let u = array![0.6, 0.8];
    let v = array![0.0, 1.0, 0.0];
    let amplitudes = Array2::from_shape_fn((2, 3), |(i, a)| u[i] * v[a]);

    let nto = natural_transition_orbitals(&amplitudes, &occupied(2), &virtuals(2, 3)).unwrap();

    assert_eq!(nto.pairs.len(), 1, "a rank-one matrix has one pair");
    assert!(
        (nto.pairs[0].weight - 1.0).abs() < 1e-12,
        "the only pair must carry the whole excitation, got {}",
        nto.pairs[0].weight
    );
    assert!(
        (nto.participation_ratio - 1.0).abs() < 1e-12,
        "one pair means a participation ratio of one, got {}",
        nto.participation_ratio
    );
    // u and v are fixed only up to a common sign, so compare their outer
    // product, which is not.
    let pair = &nto.pairs[0];
    for i in 0..2 {
        for a in 0..3 {
            let reconstructed =
                nto.total_weight.sqrt() * pair.hole_in_occupied[i] * pair.particle_in_virtual[a];
            assert!(
                (reconstructed - amplitudes[(i, a)]).abs() < 1e-12,
                "hole x particle must rebuild T at ({i},{a}): {reconstructed} vs {}",
                amplitudes[(i, a)]
            );
        }
    }
}

/// Two promotions with known weights come back in the right proportion and in
/// descending order.
///
/// `T = diag(3, 1)` padded to 2x3 has singular values 3 and 1, so weights
/// 9/10 and 1/10, and a participation ratio of `1 / (0.9^2 + 0.1^2) = 1.2195`.
#[test]
fn two_promotions_split_by_the_square_of_their_amplitudes() {
    let amplitudes = array![[3.0, 0.0, 0.0], [0.0, 1.0, 0.0]];

    let nto = natural_transition_orbitals(&amplitudes, &occupied(2), &virtuals(2, 3)).unwrap();

    assert_eq!(nto.pairs.len(), 2);
    assert!(
        nto.pairs[0].weight > nto.pairs[1].weight,
        "pairs must be sorted by descending weight"
    );
    assert!(
        (nto.pairs[0].weight - 0.9).abs() < 1e-12,
        "{}",
        nto.pairs[0].weight
    );
    assert!(
        (nto.pairs[1].weight - 0.1).abs() < 1e-12,
        "{}",
        nto.pairs[1].weight
    );
    assert!(
        (nto.total_weight - 10.0).abs() < 1e-12,
        "the raw weights sum to |T|^2 = 10, got {}",
        nto.total_weight
    );
    let expected_participation = 1.0 / (0.9 * 0.9 + 0.1 * 0.1);
    assert!(
        (nto.participation_ratio - expected_participation).abs() < 1e-12,
        "{} vs {expected_participation}",
        nto.participation_ratio
    );
}

/// The whole decomposition must rebuild the amplitude matrix.
///
/// This is the one test that would catch a wrong pairing between holes and
/// particles: independent eigensolves of `T T^T` and `T^T T` give correct
/// weights and correct individual vectors but arbitrary relative signs, so
/// they pass every test above and fail this one.
#[test]
fn the_pairs_reconstruct_the_amplitudes() {
    let amplitudes = array![
        [0.30, -0.11, 0.05, 0.02],
        [0.07, 0.42, -0.19, 0.13],
        [-0.02, 0.08, 0.31, -0.24],
    ];

    let nto = natural_transition_orbitals(&amplitudes, &occupied(3), &virtuals(3, 4)).unwrap();

    let mut rebuilt = Array2::<f64>::zeros((3, 4));
    for pair in &nto.pairs {
        let sigma = (pair.weight * nto.total_weight).sqrt();
        for i in 0..3 {
            for a in 0..4 {
                rebuilt[(i, a)] += sigma * pair.hole_in_occupied[i] * pair.particle_in_virtual[a];
            }
        }
    }
    for i in 0..3 {
        for a in 0..4 {
            assert!(
                (rebuilt[(i, a)] - amplitudes[(i, a)]).abs() < 1e-11,
                "({i},{a}): rebuilt {} vs original {}",
                rebuilt[(i, a)],
                amplitudes[(i, a)]
            );
        }
    }
}

/// The hole and particle in the AO basis are the orbital coefficients
/// contracted with the decomposition's vectors, so a non-trivial orbital
/// matrix must actually be applied.
#[test]
fn the_ao_vectors_are_the_orbitals_contracted_with_the_pair() {
    let amplitudes = array![[1.0, 0.0], [0.0, 0.5]];
    // Deliberately not orthogonal and not square: only the contraction is
    // being checked, not any orbital property.
    let occupied_block = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
    let virtual_block = array![[0.5, -1.0], [1.5, 2.0], [-0.5, 0.25]];

    let nto = natural_transition_orbitals(&amplitudes, &occupied_block, &virtual_block).unwrap();

    for pair in &nto.pairs {
        let hole = occupied_block.dot(&pair.hole_in_occupied);
        let particle = virtual_block.dot(&pair.particle_in_virtual);
        for row in 0..3 {
            assert!((pair.hole[row] - hole[row]).abs() < 1e-12);
            assert!((pair.particle[row] - particle[row]).abs() < 1e-12);
        }
    }
}

/// The leading-orbital helpers count from the frontier orbitals, which is how
/// a spectrum is read: HOMO and LUMO are zero, not the raw array indices.
#[test]
fn the_leading_orbitals_are_counted_from_the_frontier() {
    // Four occupieds, three virtuals; the excitation is purely
    // `occupied 2 -> virtual 1`, which is HOMO-1 -> LUMO+1.
    let mut amplitudes = Array2::<f64>::zeros((4, 3));
    amplitudes[(2, 1)] = 1.0;

    let nto = natural_transition_orbitals(&amplitudes, &occupied(4), &virtuals(4, 3)).unwrap();

    let (hole, hole_weight) = nto.leading_hole_from_homo().unwrap();
    let (particle, particle_weight) = nto.leading_particle_from_lumo().unwrap();
    assert_eq!(hole, 1, "occupied index 2 of 4 is HOMO-1");
    assert_eq!(particle, 1, "virtual index 1 is LUMO+1");
    assert!((hole_weight - 1.0).abs() < 1e-12);
    assert!((particle_weight - 1.0).abs() < 1e-12);
}

/// An excitation confined to one spin has no NTO pair in the other.
/// Two mixed promotions have singular weights 2 and 1/2 before the
/// common scale factor. The relative spectrum must survive when the
/// entire spin block falls below the Jacobi solver's absolute tolerance.
#[test]
fn tiny_spin_preserves_the_relative_spectrum_of_mixed_promotions() {
    use super::natural_transition_orbitals::diagnostic_with_backend;
    use crate::numeric::linalg::Backend;

    for backend in [Backend::Auto, Backend::Pure] {
        for scale in [1.0, 1e-10, 1e-110] {
            let amplitude = array![[1.0, 0.5], [1.0, -0.5]] * scale;
            let result =
                diagnostic_with_backend(&amplitude, &occupied(2), &virtuals(2, 2), backend)
                    .unwrap();
            assert!(result.unavailable_reason.is_none());
            assert_eq!(result.pairs.len(), 2);
            assert!((result.total_weight / (scale * scale) - 2.5).abs() < 1e-12);
            for (pair, expected) in result.pairs.iter().zip([0.8, 0.2]) {
                assert!((pair.weight - expected).abs() < 1e-10);
                assert!((pair.particle.dot(&pair.particle) - 1.0).abs() < 1e-10);
            }
        }
    }
}

/// Keeping raw weights prevents a tiny spin from looking equally important.
#[test]
fn the_gradient_preserves_empty_and_tiny_spin_weights() {
    let block = |x: f64| transition_orbital_diagnostic(&array![[x]], &occupied(1), &virtuals(1, 1));
    let active = block(1.0).unwrap();
    let tiny = block(1e-10).unwrap();
    assert_eq!(active.total_weight, 1.0);
    assert!((tiny.total_weight - 1e-20).abs() < 1e-32);
    assert!((tiny.dominant().unwrap().weight - 1.0).abs() < 1e-12);
    assert!(active.unavailable_reason.is_none());
    for absent in [
        block(0.0).unwrap(),
        transition_orbital_diagnostic(&Array2::zeros((0, 1)), &occupied(0), &virtuals(0, 1))
            .unwrap(),
    ] {
        assert_eq!(absent.total_weight, 0.0);
        assert!(absent.dominant().is_none());
        assert_eq!(absent.participation_ratio, 0.0);
        assert!(absent.unavailable_reason.unwrap().contains("zero"));
    }
    assert!(block(f64::NAN).is_err());
    assert!(transition_orbital_diagnostic(&array![[0.0]], &occupied(2), &virtuals(2, 1)).is_err());
}

/// A zero amplitude block has nothing to decompose and must say so rather than
/// dividing by its own zero norm.
#[test]
fn a_zero_amplitude_block_is_refused() {
    let amplitudes = Array2::<f64>::zeros((2, 3));
    let error = natural_transition_orbitals(&amplitudes, &occupied(2), &virtuals(2, 3))
        .expect_err("a zero block has no decomposition");
    assert!(
        error.to_string().contains("zero"),
        "the message should say the amplitudes are zero: {error}"
    );
}

/// Mismatched orbital blocks are a caller error worth catching, since the
/// arithmetic would otherwise succeed on the wrong orbitals.
#[test]
fn mismatched_orbital_blocks_are_refused() {
    let amplitudes = Array2::<f64>::zeros((2, 3));
    assert!(natural_transition_orbitals(&amplitudes, &occupied(3), &virtuals(3, 3)).is_err());
    assert!(natural_transition_orbitals(&amplitudes, &occupied(2), &virtuals(2, 2)).is_err());
}
