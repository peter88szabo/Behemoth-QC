//! The open-shell matrix differs from the closed-shell one in exactly two
//! ways -- the Coulomb factor and which blocks exchange reaches -- so the
//! tests isolate those.

use ndarray::{Array2, Array4};

use super::tda_unrestricted::{solve_unrestricted_bse_tda, unrestricted_bse_tda_matrix};
use crate::correlation::gw::{GwIntegrals, OrbitalWindow};

/// Two occupied alpha, one occupied beta, three and four virtuals.
fn windows() -> [OrbitalWindow; 2] {
    [
        OrbitalWindow::new(0, 0, 2, 5).unwrap(),
        OrbitalWindow::new(0, 0, 1, 5).unwrap(),
    ]
}

/// Integrals that report a different constant per spin combination, so each
/// block of the matrix can be identified by its value.
struct LabelledIntegrals {
    windows: [OrbitalWindow; 2],
    coulomb: [[f64; 2]; 2],
    exchange: [f64; 2],
}

impl GwIntegrals for LabelledIntegrals {
    fn occupied_virtual_pairs(&self, bra: usize, ket: usize) -> anyhow::Result<Array4<f64>> {
        Ok(Array4::from_elem(
            (
                self.windows[bra].active_occupied_count(),
                self.windows[bra].active_virtual_count(),
                self.windows[ket].active_occupied_count(),
                self.windows[ket].active_virtual_count(),
            ),
            self.coulomb[bra][ket],
        ))
    }

    fn orbital_pair_occupied_virtual(
        &self,
        bra: usize,
        ket: usize,
    ) -> anyhow::Result<Array4<f64>> {
        let n = self.windows[bra].active_orbital_count();
        self.orbital_pair_occupied_virtual_rows(bra, ket, 0..n)
    }

    fn orbital_pair_occupied_virtual_rows(
        &self,
        bra: usize,
        ket: usize,
        rows: std::ops::Range<usize>,
    ) -> anyhow::Result<Array4<f64>> {
        Ok(Array4::zeros((
            rows.end - rows.start,
            self.windows[bra].active_orbital_count(),
            self.windows[ket].active_occupied_count(),
            self.windows[ket].active_virtual_count(),
        )))
    }

    fn occupied_occupied_virtual_virtual(
        &self,
        bra: usize,
        _ket: usize,
    ) -> anyhow::Result<Array4<f64>> {
        let o = self.windows[bra].active_occupied_count();
        let v = self.windows[bra].active_virtual_count();
        Ok(Array4::from_elem((o, o, v, v), self.exchange[bra]))
    }

    fn intermediate_bytes_per_orbital_row(&self, _bra: usize) -> usize {
        0
    }

    fn backend_name(&self) -> &'static str {
        "labelled"
    }
}

fn integrals(coulomb: [[f64; 2]; 2], exchange: [f64; 2]) -> LabelledIntegrals {
    LabelledIntegrals {
        windows: windows(),
        coulomb,
        exchange,
    }
}

fn energies() -> [Vec<f64>; 2] {
    [
        vec![-0.9, -0.5, 0.2, 0.6, 1.3],
        vec![-0.8, -0.4, 0.3, 0.7, 1.4],
    ]
}

fn zero_kernel() -> Array2<f64> {
    // alpha 2*3 = 6 pairs, beta 1*4 = 4 pairs.
    Array2::zeros((10, 10))
}

/// With no integrals, the roots are the two channels' orbital-energy gaps.
#[test]
fn a_bare_matrix_has_both_channels_gaps() {
    let w = windows();
    let e = energies();
    let matrix = unrestricted_bse_tda_matrix(
        &integrals([[0.0; 2]; 2], [0.0; 2]),
        [&e[0], &e[1]],
        [&w[0], &w[1]],
        &zero_kernel(),
    )
    .unwrap();
    let solution = solve_unrestricted_bse_tda(&matrix, 6).unwrap();

    let mut expected: Vec<f64> = Vec::new();
    for i in 0..2 {
        for a in 0..3 {
            expected.push(e[0][2 + a] - e[0][i]);
        }
    }
    for a in 0..4 {
        expected.push(e[1][1 + a] - e[1][0]);
    }
    expected.sort_by(f64::total_cmp);

    for (found, wanted) in solution.excitations.iter().zip(expected.iter()) {
        assert!((found - wanted).abs() < 1.0e-12, "got {found}, wanted {wanted}");
    }
}

/// Coulomb reaches every spin block; exchange only the diagonal ones. A
/// matrix that applied exchange across spins would break this.
#[test]
fn coulomb_couples_the_spin_blocks_and_exchange_does_not() {
    let w = windows();
    let e = energies();
    let matrix = unrestricted_bse_tda_matrix(
        &integrals([[0.0, 0.7], [0.7, 0.0]], [0.3, 0.3]),
        [&e[0], &e[1]],
        [&w[0], &w[1]],
        &zero_kernel(),
    )
    .unwrap();

    // Off-diagonal (alpha, beta) corner: Coulomb only.
    assert!(
        (matrix[(0, 6)] - 0.7).abs() < 1.0e-13,
        "the alpha-beta corner is {} but should carry only the Coulomb term",
        matrix[(0, 6)]
    );
    // Diagonal alpha block, off the energy diagonal: exchange only here.
    assert!(
        (matrix[(0, 1)] + 0.3).abs() < 1.0e-13,
        "the alpha-alpha block is {} but should carry only -exchange",
        matrix[(0, 1)]
    );
}

/// There is no factor of two: the closed-shell singlet's `2(ia|jb)` is the
/// sum over the partner spin, performed here explicitly instead.
#[test]
fn the_coulomb_term_has_no_spin_factor() {
    let w = windows();
    let e = energies();
    let matrix = unrestricted_bse_tda_matrix(
        &integrals([[0.5, 0.0], [0.0, 0.0]], [0.0; 2]),
        [&e[0], &e[1]],
        [&w[0], &w[1]],
        &zero_kernel(),
    )
    .unwrap();
    assert!(
        (matrix[(0, 1)] - 0.5).abs() < 1.0e-13,
        "expected the bare (ia|jb), got {}",
        matrix[(0, 1)]
    );
}

#[test]
fn the_matrix_is_symmetric() {
    let w = windows();
    let e = energies();
    let matrix = unrestricted_bse_tda_matrix(
        &integrals([[0.4, 0.7], [0.7, 0.2]], [0.3, 0.25]),
        [&e[0], &e[1]],
        [&w[0], &w[1]],
        &zero_kernel(),
    )
    .unwrap();
    for ia in 0..10 {
        for jb in 0..10 {
            assert!(
                (matrix[(ia, jb)] - matrix[(jb, ia)]).abs() < 1.0e-13,
                "({ia},{jb}) breaks symmetry"
            );
        }
    }
}

/// A state confined to one channel has an alpha weight of one or zero.
#[test]
fn the_alpha_weight_separates_the_channels() {
    let mut matrix = Array2::<f64>::zeros((10, 10));
    for pair in 0..10 {
        matrix[(pair, pair)] = 0.1 * (pair as f64 + 1.0);
    }
    let solution = solve_unrestricted_bse_tda(&matrix, 6).unwrap();
    // Root 0 is pair 0, an alpha pair; root 9 is pair 9, a beta pair.
    assert!((solution.alpha_weight(0).unwrap() - 1.0).abs() < 1.0e-12);
    assert!(solution.alpha_weight(9).unwrap().abs() < 1.0e-12);
    assert!(solution.alpha_weight(99).is_none());
}

#[test]
fn mismatched_dimensions_are_rejected() {
    let w = windows();
    let e = energies();
    assert!(unrestricted_bse_tda_matrix(
        &integrals([[0.0; 2]; 2], [0.0; 2]),
        [&e[0], &e[1]],
        [&w[0], &w[1]],
        &Array2::zeros((4, 4))
    )
    .is_err());
    assert!(unrestricted_bse_tda_matrix(
        &integrals([[0.0; 2]; 2], [0.0; 2]),
        [&[0.1, 0.2], &e[1]],
        [&w[0], &w[1]],
        &zero_kernel()
    )
    .is_err());
}
