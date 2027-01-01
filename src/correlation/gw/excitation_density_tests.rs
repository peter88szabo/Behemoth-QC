//! The contraction is one `dgemm`, so the tests check it against the loops it
//! replaces -- and against two structural properties the loops could not
//! accidentally satisfy.

use ndarray::{Array2, Array3};

use super::excitation_density::{excitation_density, excitation_density_in_chunks};
use super::orbital_windows::GwOrbitalWindows;
use super::integrals::GwIntegrals;
use super::integrals_four_centre::FourCentreGwIntegrals;
use super::orbital_window::OrbitalWindow;
use super::screening::{direct_rpa_screening, pair_index, ScreeningOptions};
use super::test_fixtures::{
    all_electron_window, orbital_energies, packed_eris_scaled, reference, AOS, OCCUPIED,
};

const WEAK: f64 = 0.02;

/// The explicit form of the contraction, written the slow way on purpose.
fn density_by_loops(
    block: &ndarray::Array4<f64>,
    x_plus_y: &Array2<f64>,
    window: &OrbitalWindow,
) -> Array3<f64> {
    let orbitals = window.active_orbital_count();
    let states = x_plus_y.nrows();
    let mut rho = Array3::<f64>::zeros((orbitals, orbitals, states));
    for p in 0..orbitals {
        for q in 0..orbitals {
            for m in 0..states {
                let mut sum = 0.0;
                for j in 0..window.active_occupied_count() {
                    for b in 0..window.active_virtual_count() {
                        sum += block[(p, q, j, b)] * x_plus_y[(m, pair_index(window, j, b))];
                    }
                }
                rho[(p, q, m)] = sum;
            }
        }
    }
    rho
}

#[test]
fn the_matrix_product_reproduces_the_explicit_contraction() {
    let eris = packed_eris_scaled(WEAK);
    let reference = reference();
    let window = all_electron_window();
    let integrals =
        FourCentreGwIntegrals::new(&eris, &reference, [window.clone(), window.clone()]).unwrap();
    let screening = direct_rpa_screening(
        &integrals,
        &orbital_energies(),
        &window,
        0,
        &ScreeningOptions::default(),
    )
    .unwrap();

    let rho = excitation_density(&integrals, &window, &screening.x_plus_y, 0).unwrap();
    let block = integrals.orbital_pair_occupied_virtual(0, 0).unwrap();
    let expected = density_by_loops(&block, &screening.x_plus_y, &window);

    assert_eq!(rho.dim(), expected.dim());
    for (found, wanted) in rho.iter().zip(expected.iter()) {
        assert!(
            (found - wanted).abs() < 1.0e-12,
            "the contraction gave {found} where the explicit sum gives {wanted}"
        );
    }
}

/// With unit transition vectors the density *is* the integral block.
///
/// This pins down the composite-index convention: if `rho` and the screening
/// disagreed about whether `ia` runs occupied-fastest or virtual-fastest, the
/// two would differ by a permutation and this test would fail.
#[test]
fn identity_transition_vectors_return_the_integral_block_unchanged() {
    let eris = packed_eris_scaled(WEAK);
    let reference = reference();
    let window = all_electron_window();
    let integrals =
        FourCentreGwIntegrals::new(&eris, &reference, [window.clone(), window.clone()]).unwrap();
    let dimension = window.particle_hole_dimension();
    let identity = Array2::<f64>::eye(dimension);

    let rho = excitation_density(&integrals, &window, &identity, 0).unwrap();
    let block = integrals.orbital_pair_occupied_virtual(0, 0).unwrap();

    for p in 0..window.active_orbital_count() {
        for q in 0..window.active_orbital_count() {
            for j in 0..window.active_occupied_count() {
                for b in 0..window.active_virtual_count() {
                    let found = rho[(p, q, pair_index(&window, j, b))];
                    let wanted = block[(p, q, j, b)];
                    assert!(
                        (found - wanted).abs() < 1.0e-12,
                        "rho({p},{q},{j}{b}) is {found} but the block holds {wanted}"
                    );
                }
            }
        }
    }
}

/// `(pq|jb)` is symmetric under exchanging `p` and `q`, so `rho` must be too.
///
/// The self-energy reads `rho(p,i,m)` and `rho(p,a,m)` with `p` first; if the
/// orbital indices were transposed somewhere this symmetry would hide it, but
/// its *absence* would prove a deeper error, so it is worth asserting.
#[test]
fn the_density_is_symmetric_in_its_two_orbital_indices() {
    let eris = packed_eris_scaled(WEAK);
    let reference = reference();
    let window = all_electron_window();
    let integrals =
        FourCentreGwIntegrals::new(&eris, &reference, [window.clone(), window.clone()]).unwrap();
    let screening = direct_rpa_screening(
        &integrals,
        &orbital_energies(),
        &window,
        0,
        &ScreeningOptions::default(),
    )
    .unwrap();
    let rho = excitation_density(&integrals, &window, &screening.x_plus_y, 0).unwrap();

    let orbitals = window.active_orbital_count();
    for p in 0..orbitals {
        for q in 0..orbitals {
            for m in 0..screening.excitations.len() {
                assert!(
                    (rho[(p, q, m)] - rho[(q, p, m)]).abs() < 1.0e-12,
                    "rho is not symmetric at ({p},{q},{m})"
                );
            }
        }
    }
}

#[test]
fn a_frozen_window_shrinks_every_dimension_of_the_density() {
    let eris = packed_eris_scaled(WEAK);
    let reference = reference();
    let window = OrbitalWindow::new(1, 1, OCCUPIED, AOS).unwrap();
    let integrals =
        FourCentreGwIntegrals::new(&eris, &reference, [window.clone(), window.clone()]).unwrap();
    let screening = direct_rpa_screening(
        &integrals,
        &orbital_energies(),
        &window,
        0,
        &ScreeningOptions::default(),
    )
    .unwrap();
    let rho = excitation_density(&integrals, &window, &screening.x_plus_y, 0).unwrap();
    assert_eq!(
        rho.dim(),
        (
            window.active_orbital_count(),
            window.active_orbital_count(),
            window.particle_hole_dimension()
        )
    );
    assert_eq!(rho.dim(), (4, 4, 3));
    assert!(AOS > 0);
}

#[test]
fn transition_vectors_of_the_wrong_length_are_refused() {
    let eris = packed_eris_scaled(WEAK);
    let reference = reference();
    let window = all_electron_window();
    let integrals =
        FourCentreGwIntegrals::new(&eris, &reference, [window.clone(), window.clone()]).unwrap();
    let wrong = Array2::<f64>::eye(window.particle_hole_dimension() + 1);
    let message = excitation_density(&integrals, &window, &wrong, 0)
        .err()
        .expect("a transition-vector matrix of the wrong width must be refused")
        .to_string();
    assert!(
        message.contains("particle-hole") || message.contains("pair"),
        "the refusal should say which dimension disagrees, got: {message}"
    );
}

/// Blocking over `p` exists to cut the transform's half-transformed
/// intermediate, which is `n_p * n_orbitals * n_ao_pairs` and on a real system
/// is three times the size of the block it produces. It is a memory
/// optimisation, so the one thing that must not move is the answer.
///
/// A chunk of one is the extreme case: every row of `p` transformed alone.
#[test]
fn blocking_over_p_does_not_change_the_density() {
    let eris = packed_eris_scaled(WEAK);
    let reference = reference();
    let window = all_electron_window();
    let integrals =
        FourCentreGwIntegrals::new(&eris, &reference, [window.clone(), window.clone()]).unwrap();
    let screening = direct_rpa_screening(
        &integrals,
        &orbital_energies(),
        &window,
        0,
        &ScreeningOptions::default(),
    )
    .unwrap();

    let orbitals = window.active_orbital_count();
    let whole =
        excitation_density_in_chunks(
            &integrals,
            &GwOrbitalWindows::shared(window),
            &screening.x_plus_y,
            0,
            orbitals,
        )
            .unwrap();

    for chunk in 1..=orbitals {
        let blocked =
            excitation_density_in_chunks(
                &integrals,
                &GwOrbitalWindows::shared(window),
                &screening.x_plus_y,
                0,
                chunk,
            )
                .unwrap();
        assert_eq!(blocked.dim(), whole.dim());
        for (found, wanted) in blocked.iter().zip(whole.iter()) {
            assert!(
                (found - wanted).abs() < 1.0e-13,
                "a chunk of {chunk} rows gave {found} where the whole transform gives {wanted}"
            );
        }
    }
}

/// A row block is a slice of the whole block, and nothing more.
#[test]
fn a_row_block_is_the_corresponding_slice_of_the_whole_block() {
    let eris = packed_eris_scaled(WEAK);
    let reference = reference();
    let window = all_electron_window();
    let integrals =
        FourCentreGwIntegrals::new(&eris, &reference, [window.clone(), window.clone()]).unwrap();

    let whole = integrals.orbital_pair_occupied_virtual(0, 0).unwrap();
    let orbitals = window.active_orbital_count();

    for start in 0..orbitals {
        let end = (start + 2).min(orbitals);
        let rows = integrals
            .orbital_pair_occupied_virtual_rows(0, 0, start..end)
            .unwrap();
        assert_eq!(rows.dim().0, end - start);
        for p in start..end {
            for q in 0..orbitals {
                for j in 0..window.active_occupied_count() {
                    for b in 0..window.active_virtual_count() {
                        let found = rows[(p - start, q, j, b)];
                        let wanted = whole[(p, q, j, b)];
                        assert!(
                            (found - wanted).abs() < 1.0e-13,
                            "row block [{start},{end}) at p={p} gave {found}, block has {wanted}"
                        );
                    }
                }
            }
        }
    }
}

/// A zero-length or out-of-range row request is a caller error, not a silently
/// empty result: it would otherwise produce a `rho` with missing rows that the
/// self-energy would read as exact zeros.
#[test]
fn an_out_of_range_row_block_is_rejected() {
    let eris = packed_eris_scaled(WEAK);
    let reference = reference();
    let window = all_electron_window();
    let integrals =
        FourCentreGwIntegrals::new(&eris, &reference, [window.clone(), window.clone()]).unwrap();
    let orbitals = window.active_orbital_count();

    assert!(integrals
        .orbital_pair_occupied_virtual_rows(0, 0, 0..orbitals + 1)
        .is_err());
    assert!(
        excitation_density_in_chunks(
            &integrals,
            &GwOrbitalWindows::shared(window),
            &Array2::<f64>::eye(window.particle_hole_dimension()),
            0,
            0
        )
        .is_err(),
        "a chunk of zero rows would loop forever"
    );
}
