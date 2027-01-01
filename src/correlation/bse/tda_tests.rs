//! The `A` matrix is a sum of four terms, so each test isolates one by
//! zeroing the others.

use ndarray::{Array2, Array4};

use super::tda::{bse_tda_matrix, solve_bse_tda, BseSpin};
use crate::correlation::gw::{GwIntegrals, OrbitalWindow};

fn window() -> OrbitalWindow {
    OrbitalWindow::new(0, 0, 2, 5).unwrap()
}

/// Integrals of a chosen constant, so every block is known by hand.
struct ConstantIntegrals {
    window: OrbitalWindow,
    coulomb: f64,
    exchange: f64,
}

impl GwIntegrals for ConstantIntegrals {
    fn occupied_virtual_pairs(&self, _bra: usize, _ket: usize) -> anyhow::Result<Array4<f64>> {
        let o = self.window.active_occupied_count();
        let v = self.window.active_virtual_count();
        Ok(Array4::from_elem((o, v, o, v), self.coulomb))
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
        Ok(Array4::from_elem((o, o, v, v), self.exchange))
    }

    fn intermediate_bytes_per_orbital_row(&self, _bra: usize) -> usize {
        0
    }

    fn backend_name(&self) -> &'static str {
        "constant"
    }
}

fn integrals(coulomb: f64, exchange: f64) -> ConstantIntegrals {
    ConstantIntegrals {
        window: window(),
        coulomb,
        exchange,
    }
}

/// Orbital energies chosen so every `e_a - e_i` differs.
fn quasiparticle_energies() -> Vec<f64> {
    vec![-0.9, -0.5, 0.2, 0.6, 1.3]
}

fn zero_kernel() -> Array2<f64> {
    Array2::zeros((6, 6))
}

/// With no integrals and no screening, BSE is the independent-particle
/// picture and its roots are exactly the quasiparticle gaps.
#[test]
fn a_bare_matrix_has_the_quasiparticle_gaps_on_its_diagonal() {
    let window = window();
    let energies = quasiparticle_energies();
    let matrix = bse_tda_matrix(
        &integrals(0.0, 0.0),
        &energies,
        &window,
        &zero_kernel(),
        BseSpin::Singlet,
    )
    .unwrap();

    let solution = solve_bse_tda(&matrix, BseSpin::Singlet).unwrap();
    let mut expected: Vec<f64> = (0..2)
        .flat_map(|i| (0..3).map(move |a| (i, a)))
        .map(|(i, a)| energies[2 + a] - energies[i])
        .collect();
    expected.sort_by(f64::total_cmp);

    for (found, wanted) in solution.excitations.iter().zip(expected.iter()) {
        assert!(
            (found - wanted).abs() < 1.0e-12,
            "got {found}, expected the gap {wanted}"
        );
    }
}

/// The *only* difference between the two channels is `2(ia|jb)`. If a future
/// change moves the exchange term into the spin branch instead, this fails.
#[test]
fn singlet_and_triplet_differ_by_twice_the_coulomb_block() {
    let window = window();
    let energies = quasiparticle_energies();
    let kernel = zero_kernel();
    let singlet =
        bse_tda_matrix(&integrals(0.35, 0.2), &energies, &window, &kernel, BseSpin::Singlet)
            .unwrap();
    let triplet =
        bse_tda_matrix(&integrals(0.35, 0.2), &energies, &window, &kernel, BseSpin::Triplet)
            .unwrap();

    for ia in 0..6 {
        for jb in 0..6 {
            let difference = singlet[(ia, jb)] - triplet[(ia, jb)];
            assert!(
                (difference - 2.0 * 0.35).abs() < 1.0e-13,
                "({ia},{jb}) differs by {difference}, expected 2 x 0.35"
            );
        }
    }
}

/// The exchange integral is present in both channels: a triplet calculation
/// that dropped it would return a shifted singlet spectrum.
#[test]
fn the_exchange_integral_is_present_in_both_channels() {
    let window = window();
    let energies = quasiparticle_energies();
    for spin in [BseSpin::Singlet, BseSpin::Triplet] {
        let without =
            bse_tda_matrix(&integrals(0.0, 0.0), &energies, &window, &zero_kernel(), spin).unwrap();
        let with =
            bse_tda_matrix(&integrals(0.0, 0.4), &energies, &window, &zero_kernel(), spin).unwrap();
        assert!(
            (without[(0, 1)] - with[(0, 1)] - 0.4).abs() < 1.0e-13,
            "the {} channel did not subtract (ij|ab)",
            spin.label()
        );
    }
}

/// Quasiparticle energies, not mean-field ones: shifting the input shifts
/// every root by the same amount.
#[test]
fn the_diagonal_follows_the_energies_it_is_given() {
    let window = window();
    let kernel = zero_kernel();
    let base = bse_tda_matrix(
        &integrals(0.0, 0.0),
        &quasiparticle_energies(),
        &window,
        &kernel,
        BseSpin::Singlet,
    )
    .unwrap();

    // Raise every virtual by 0.1: each gap, and so each root, rises by 0.1.
    let mut raised = quasiparticle_energies();
    for energy in raised.iter_mut().skip(2) {
        *energy += 0.1;
    }
    let shifted =
        bse_tda_matrix(&integrals(0.0, 0.0), &raised, &window, &kernel, BseSpin::Singlet).unwrap();

    let before = solve_bse_tda(&base, BseSpin::Singlet).unwrap();
    let after = solve_bse_tda(&shifted, BseSpin::Singlet).unwrap();
    for (low, high) in before.excitations.iter().zip(after.excitations.iter()) {
        assert!((high - low - 0.1).abs() < 1.0e-12);
    }
}

#[test]
fn the_matrix_is_symmetric() {
    let window = window();
    let matrix = bse_tda_matrix(
        &integrals(0.35, 0.2),
        &quasiparticle_energies(),
        &window,
        &zero_kernel(),
        BseSpin::Singlet,
    )
    .unwrap();
    for ia in 0..6 {
        for jb in 0..6 {
            assert!((matrix[(ia, jb)] - matrix[(jb, ia)]).abs() < 1.0e-13);
        }
    }
}

/// An unstable reference produces a negative root, which is not an excitation
/// energy and must not be reported as one.
#[test]
fn a_negative_root_is_reported_rather_than_returned() {
    let mut matrix = Array2::<f64>::zeros((2, 2));
    matrix[(0, 0)] = -0.05;
    matrix[(1, 1)] = 0.3;
    let error = solve_bse_tda(&matrix, BseSpin::Triplet).unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("unstable") && message.contains("triplet"),
        "the error should name the instability and the channel, got: {message}"
    );
}

#[test]
fn mismatched_dimensions_are_rejected() {
    let window = window();
    assert!(bse_tda_matrix(
        &integrals(0.0, 0.0),
        &[0.1, 0.2],
        &window,
        &zero_kernel(),
        BseSpin::Singlet
    )
    .is_err());
    assert!(bse_tda_matrix(
        &integrals(0.0, 0.0),
        &quasiparticle_energies(),
        &window,
        &Array2::zeros((4, 4)),
        BseSpin::Singlet
    )
    .is_err());
}
