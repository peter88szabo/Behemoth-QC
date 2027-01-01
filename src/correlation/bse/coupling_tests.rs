//! `B`'s exchange integral is `(ib|ja)`, with the virtual indices crossed
//! relative to `A`'s `(ij|ab)`. That crossing is invisible to every dimension
//! check, so it gets its own test.

use ndarray::{Array2, Array3, Array4};

use super::coupling::{bse_coupling_matrix, unrestricted_bse_coupling_matrix};
use super::tda::BseSpin;
use crate::correlation::gw::{GwIntegrals, OrbitalWindow};

fn window() -> OrbitalWindow {
    OrbitalWindow::new(0, 0, 2, 5).unwrap()
}

/// `(ia|jb)` filled so that every index combination is distinguishable.
struct DistinctIntegrals {
    window: OrbitalWindow,
}

impl DistinctIntegrals {
    fn coulomb_value(i: usize, a: usize, j: usize, b: usize) -> f64 {
        1.0 + i as f64 + 10.0 * a as f64 + 100.0 * j as f64 + 1000.0 * b as f64
    }
}

impl GwIntegrals for DistinctIntegrals {
    fn occupied_virtual_pairs(&self, _bra: usize, _ket: usize) -> anyhow::Result<Array4<f64>> {
        let o = self.window.active_occupied_count();
        let v = self.window.active_virtual_count();
        Ok(Array4::from_shape_fn((o, v, o, v), |(i, a, j, b)| {
            Self::coulomb_value(i, a, j, b)
        }))
    }

    fn orbital_pair_occupied_virtual(
        &self,
        bra: usize,
        ket: usize,
    ) -> anyhow::Result<Array4<f64>> {
        let n = self.window.active_orbital_count();
        self.orbital_pair_occupied_virtual_rows(bra, ket, 0..n)
    }

    fn orbital_pair_occupied_virtual_rows(
        &self,
        _bra: usize,
        _ket: usize,
        rows: std::ops::Range<usize>,
    ) -> anyhow::Result<Array4<f64>> {
        let n = self.window.active_orbital_count();
        let o = self.window.active_occupied_count();
        let v = self.window.active_virtual_count();
        Ok(Array4::zeros((rows.end - rows.start, n, o, v)))
    }

    fn occupied_occupied_virtual_virtual(
        &self,
        _bra: usize,
        _ket: usize,
    ) -> anyhow::Result<Array4<f64>> {
        let o = self.window.active_occupied_count();
        let v = self.window.active_virtual_count();
        Ok(Array4::zeros((o, o, v, v)))
    }

    fn intermediate_bytes_per_orbital_row(&self, _bra: usize) -> usize {
        0
    }

    fn backend_name(&self) -> &'static str {
        "distinct"
    }
}

fn no_screening(states: usize) -> Array3<f64> {
    Array3::zeros((5, 5, states))
}

/// The exchange term reads `(ib|ja)`, not `(ia|jb)`.
#[test]
fn the_exchange_term_crosses_the_virtual_indices() {
    let window = window();
    let integrals = DistinctIntegrals { window };
    let excitations = vec![0.5, 0.9];
    let b = bse_coupling_matrix(
        &integrals,
        &window,
        &no_screening(excitations.len()),
        &excitations,
        0.0,
        BseSpin::Triplet, // no Coulomb term, so only exchange survives
    )
    .unwrap();

    let virtuals = 3;
    for i in 0..2 {
        for a in 0..virtuals {
            for j in 0..2 {
                for bb in 0..virtuals {
                    let expected = -DistinctIntegrals::coulomb_value(i, bb, j, a);
                    let found = b[(i * virtuals + a, j * virtuals + bb)];
                    assert!(
                        (found - expected).abs() < 1.0e-10,
                        "B({i}{a},{j}{bb}) is {found} but -(ib|ja) is {expected}"
                    );
                }
            }
        }
    }
}

/// Singlet and triplet differ by `2(ia|jb)`, as in `A`.
#[test]
fn singlet_and_triplet_differ_by_twice_the_coulomb_block() {
    let window = window();
    let integrals = DistinctIntegrals { window };
    let excitations = vec![0.5];
    let rho = no_screening(1);
    let singlet =
        bse_coupling_matrix(&integrals, &window, &rho, &excitations, 0.0, BseSpin::Singlet)
            .unwrap();
    let triplet =
        bse_coupling_matrix(&integrals, &window, &rho, &excitations, 0.0, BseSpin::Triplet)
            .unwrap();

    let virtuals = 3;
    for i in 0..2 {
        for a in 0..virtuals {
            for j in 0..2 {
                for bb in 0..virtuals {
                    let ia = i * virtuals + a;
                    let jb = j * virtuals + bb;
                    let difference = singlet[(ia, jb)] - triplet[(ia, jb)];
                    let expected = 2.0 * DistinctIntegrals::coulomb_value(i, a, j, bb);
                    assert!((difference - expected).abs() < 1.0e-10);
                }
            }
        }
    }
}

/// `B`'s screening kernel reads the occupied-virtual corner of `rho`, which
/// `A`'s kernel never touches.
#[test]
fn the_screening_kernel_reads_the_mixed_block_of_rho() {
    let window = window();
    let integrals = DistinctIntegrals { window };
    let excitations = vec![0.5];

    // Only rho(occupied, virtual) non-zero: A's kernel would see nothing.
    let mut rho = Array3::<f64>::zeros((5, 5, 1));
    for i in 0..2 {
        for a in 2..5 {
            rho[(i, a, 0)] = 0.3;
            rho[(a, i, 0)] = 0.3;
        }
    }
    let with = bse_coupling_matrix(&integrals, &window, &rho, &excitations, 0.0, BseSpin::Triplet)
        .unwrap();
    let without = bse_coupling_matrix(
        &integrals,
        &window,
        &no_screening(1),
        &excitations,
        0.0,
        BseSpin::Triplet,
    )
    .unwrap();

    // 4 * rho * rho / Om = 4 * 0.09 / 0.5.
    let expected = 4.0 * 0.09 / 0.5;
    assert!(
        (with[(0, 0)] - without[(0, 0)] - expected).abs() < 1.0e-10,
        "the kernel contributed {} instead of {expected}",
        with[(0, 0)] - without[(0, 0)]
    );
}

/// The open-shell kernel carries two, not four.
#[test]
fn the_open_shell_kernel_halves_the_factor() {
    let alpha = OrbitalWindow::new(0, 0, 2, 5).unwrap();
    let beta = OrbitalWindow::new(0, 0, 2, 5).unwrap();
    let integrals = DistinctIntegrals { window: alpha };
    let excitations = vec![0.5];

    let mut rho = Array3::<f64>::zeros((5, 5, 1));
    for i in 0..2 {
        for a in 2..5 {
            rho[(i, a, 0)] = 0.3;
            rho[(a, i, 0)] = 0.3;
        }
    }
    let densities = [rho.clone(), rho];
    let zero = [Array3::<f64>::zeros((5, 5, 1)), Array3::zeros((5, 5, 1))];

    let with =
        unrestricted_bse_coupling_matrix(&integrals, [&alpha, &beta], &densities, &excitations, 0.0)
            .unwrap();
    let without =
        unrestricted_bse_coupling_matrix(&integrals, [&alpha, &beta], &zero, &excitations, 0.0)
            .unwrap();

    let expected = 2.0 * 0.09 / 0.5;
    assert!(
        (with[(0, 0)] - without[(0, 0)] - expected).abs() < 1.0e-10,
        "the open-shell kernel contributed {} instead of {expected}",
        with[(0, 0)] - without[(0, 0)]
    );
}

#[test]
fn a_mismatched_density_is_rejected() {
    let window = window();
    let integrals = DistinctIntegrals { window };
    assert!(bse_coupling_matrix(
        &integrals,
        &window,
        &Array3::zeros((4, 4, 1)),
        &[0.5],
        0.0,
        BseSpin::Singlet
    )
    .is_err());
    assert!(bse_coupling_matrix(
        &integrals,
        &window,
        &no_screening(1),
        &[0.5],
        -1.0,
        BseSpin::Singlet
    )
    .is_err());
    let _ = Array2::<f64>::zeros((1, 1));
}
