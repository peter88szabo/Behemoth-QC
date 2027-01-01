//! What the screening must satisfy, checked without re-deriving it.
//!
//! The dangerous failure here is a plausible-looking `A` or `B`: a wrong
//! factor of two, a transposed Coulomb block, or an exchange term that should
//! not be present. None of those crash, and all of them produce a spectrum
//! that looks like excitation energies. So the assertions below are structural
//! and physical rather than numerical comparisons to a hand-computed answer:
//!
//! * `A - B` must come out *exactly* diagonal -- true only if both blocks
//!   carry the same coupling with the same sign and factor;
//! * removing the coupling entirely must give back the orbital-energy
//!   differences and a vanishing correlation energy;
//! * the transition vectors must satisfy the RPA normalisation, which involves
//!   `A - B` and so fails if the two blocks disagree.

use anyhow::Result;
use ndarray::{Array2, Array4};

use super::integrals::GwIntegrals;
use super::integrals_four_centre::FourCentreGwIntegrals;
use super::orbital_window::OrbitalWindow;
use super::screening::{ResponseKernel,
    direct_rpa_matrices, direct_rpa_screening, pair_index, particle_hole_energies,
    ScreeningOptions,
};
use super::test_fixtures::{
    all_electron_window, coefficients, full_mo_tensor_scaled, orbital_energies,
    packed_eris_scaled, reference, AOS, OCCUPIED,
};

/// Weak enough that the RPA problem stays comfortably positive definite.
const WEAK: f64 = 0.02;

/// A reference with no electron repulsion at all.
///
/// Not a mock: a complete, honest implementation of the trait whose integrals
/// happen to vanish. It turns the RPA into a problem with a known closed-form
/// answer, which is the only way to check the solve without re-implementing
/// it in the test.
struct NonInteracting {
    window: OrbitalWindow,
}

impl GwIntegrals for NonInteracting {
    fn occupied_virtual_pairs(&self, _bra: usize, _ket: usize) -> Result<Array4<f64>> {
        let o = self.window.active_occupied_count();
        let v = self.window.active_virtual_count();
        Ok(Array4::zeros((o, v, o, v)))
    }

    fn orbital_pair_occupied_virtual(&self, bra: usize, ket: usize) -> Result<Array4<f64>> {
        let n = self.window.active_orbital_count();
        self.orbital_pair_occupied_virtual_rows(bra, ket, 0..n)
    }

    fn orbital_pair_occupied_virtual_rows(
        &self,
        _bra: usize,
        _ket: usize,
        rows: std::ops::Range<usize>,
    ) -> Result<Array4<f64>> {
        let n = self.window.active_orbital_count();
        let o = self.window.active_occupied_count();
        let v = self.window.active_virtual_count();
        anyhow::ensure!(
            rows.start < rows.end && rows.end <= n,
            "the row block {}..{} does not lie inside the {n} active orbitals",
            rows.start,
            rows.end
        );
        Ok(Array4::zeros((rows.end - rows.start, n, o, v)))
    }

    fn occupied_occupied_virtual_virtual(&self, _bra: usize, _ket: usize) -> Result<Array4<f64>> {
        let o = self.window.active_occupied_count();
        let v = self.window.active_virtual_count();
        Ok(Array4::zeros((o, o, v, v)))
    }

    /// No integrals means no intermediates to budget for.
    fn intermediate_bytes_per_orbital_row(&self, _bra: usize) -> usize {
        0
    }

    fn backend_name(&self) -> &'static str {
        "non-interacting"
    }
}

#[test]
fn the_particle_hole_gaps_follow_the_composite_index() {
    let window = all_electron_window();
    let energies = orbital_energies();
    let gaps = particle_hole_energies(&energies, &window).unwrap();
    assert_eq!(gaps.len(), window.particle_hole_dimension());
    for i in 0..window.active_occupied_count() {
        for a in 0..window.active_virtual_count() {
            let expected = energies[OCCUPIED + a] - energies[i];
            assert!((gaps[pair_index(&window, i, a)] - expected).abs() < 1.0e-14);
        }
    }
}

#[test]
fn an_occupied_orbital_above_a_virtual_one_is_refused_rather_than_square_rooted() {
    let window = all_electron_window();
    let mut energies = orbital_energies();
    energies[OCCUPIED] = energies[0] - 0.1;
    let message = particle_hole_energies(&energies, &window)
        .err()
        .expect("an inverted particle-hole gap must be refused")
        .to_string();
    assert!(
        message.contains("unstable") || message.contains("unconverged"),
        "the refusal should say what is wrong with the reference, got: {message}"
    );
}

/// The one identity that pins down both blocks at once.
///
/// `A` and `B` carry the same `2 (ia|jb)` coupling, so it cancels exactly and
/// what remains is the diagonal of orbital-energy differences. A wrong factor,
/// a wrong sign or a transposed block in either one breaks this.
#[test]
fn a_minus_b_is_exactly_the_particle_hole_gaps_on_the_diagonal() {
    let eris = packed_eris_scaled(WEAK);
    let reference = reference();
    let window = all_electron_window();
    let integrals =
        FourCentreGwIntegrals::new(&eris, &reference, [window.clone(), window.clone()]).unwrap();
    let (a, b) = direct_rpa_matrices(&integrals, &orbital_energies(), &window, 0).unwrap();
    let gaps = particle_hole_energies(&orbital_energies(), &window).unwrap();

    let dimension = window.particle_hole_dimension();
    assert_eq!(a.dim(), (dimension, dimension));
    assert_eq!(b.dim(), (dimension, dimension));
    for row in 0..dimension {
        for column in 0..dimension {
            let expected = if row == column { gaps[row] } else { 0.0 };
            let difference = a[(row, column)] - b[(row, column)];
            assert!(
                (difference - expected).abs() < 1.0e-12,
                "(A-B) at ({row},{column}) is {difference}, expected {expected}"
            );
        }
    }
}

/// Both blocks are twice the Coulomb block `(ia|jb)`, and nothing else.
///
/// Checked against the full MO tensor rather than against a second build, so
/// an exchange term sneaking in would show up rather than cancel.
#[test]
fn both_blocks_carry_twice_the_coulomb_integral_and_no_exchange() {
    let eris = packed_eris_scaled(WEAK);
    let reference = reference();
    let window = all_electron_window();
    let integrals =
        FourCentreGwIntegrals::new(&eris, &reference, [window.clone(), window.clone()]).unwrap();
    let (a, b) = direct_rpa_matrices(&integrals, &orbital_energies(), &window, 0).unwrap();
    let full = full_mo_tensor_scaled(WEAK);
    let gaps = particle_hole_energies(&orbital_energies(), &window).unwrap();

    for i in 0..window.active_occupied_count() {
        for va in 0..window.active_virtual_count() {
            let ia = pair_index(&window, i, va);
            for j in 0..window.active_occupied_count() {
                for vb in 0..window.active_virtual_count() {
                    let jb = pair_index(&window, j, vb);
                    let coulomb = full[(i, OCCUPIED + va, j, OCCUPIED + vb)];
                    let diagonal = if ia == jb { gaps[ia] } else { 0.0 };
                    assert!(
                        (a[(ia, jb)] - (diagonal + 2.0 * coulomb)).abs() < 1.0e-12,
                        "A at ({ia},{jb}) is {} but gap+2(ia|jb) is {}",
                        a[(ia, jb)],
                        diagonal + 2.0 * coulomb
                    );
                    assert!(
                        (b[(ia, jb)] - 2.0 * coulomb).abs() < 1.0e-12,
                        "B at ({ia},{jb}) is {} but 2(ia|jb) is {}",
                        b[(ia, jb)],
                        2.0 * coulomb
                    );
                }
            }
        }
    }
}

#[test]
fn without_coulomb_coupling_the_excitations_are_the_orbital_energy_gaps() {
    let window = all_electron_window();
    let integrals = NonInteracting {
        window: window.clone(),
    };
    let gaps = particle_hole_energies(&orbital_energies(), &window).unwrap();
    let mut sorted = gaps.clone();
    sorted.sort_by(|left, right| left.partial_cmp(right).unwrap());

    for tamm_dancoff in [false, true] {
        let options = ScreeningOptions {
            tamm_dancoff,
            kernel: ResponseKernel::Direct,
        };
        let screening =
            direct_rpa_screening(&integrals, &orbital_energies(), &window, 0, &options).unwrap();
        for (found, expected) in screening.excitations.iter().zip(&sorted) {
            assert!(
                (found - expected).abs() < 1.0e-10,
                "a non-interacting excitation came out at {found}, expected {expected} \
                 (tamm_dancoff = {tamm_dancoff})"
            );
        }
        assert!(
            screening.correlation_energy.abs() < 1.0e-10,
            "a non-interacting system has no correlation energy, got {} \
             (tamm_dancoff = {tamm_dancoff})",
            screening.correlation_energy
        );
    }
}

/// Coupling the excitations to the de-excitations pushes the spectrum down.
///
/// A standard property of direct RPA and the cheapest way to catch a sign
/// error in `B`: with the sign flipped, every excitation would rise instead.
#[test]
fn the_random_phase_approximation_lowers_the_spectrum_relative_to_tamm_dancoff() {
    let eris = packed_eris_scaled(WEAK);
    let reference = reference();
    let window = all_electron_window();
    let integrals =
        FourCentreGwIntegrals::new(&eris, &reference, [window.clone(), window]).unwrap();
    let window = all_electron_window();

    let full = direct_rpa_screening(
        &integrals,
        &orbital_energies(),
        &window,
        0,
        &ScreeningOptions {
            tamm_dancoff: false,
            kernel: ResponseKernel::Direct,
        },
    )
    .unwrap();
    let tda = direct_rpa_screening(
        &integrals,
        &orbital_energies(),
        &window,
        0,
        &ScreeningOptions {
            tamm_dancoff: true,
            kernel: ResponseKernel::Direct,
        },
    )
    .unwrap();

    for (index, (low, high)) in full.excitations.iter().zip(&tda.excitations).enumerate() {
        assert!(
            low <= &(high + 1.0e-12),
            "RPA excitation {index} at {low} is above the Tamm-Dancoff one at {high}"
        );
    }
    assert!(
        full.correlation_energy < 0.0,
        "the RPA correlation energy should be negative, got {}",
        full.correlation_energy
    );
}

/// `(X+Y) (A-B)^-1 (X+Y)^T = diag(1/Om)`.
///
/// The RPA normalisation condition. It involves `A - B` explicitly, so it is
/// sensitive to the relative scaling of the two blocks in a way that an
/// orthonormality check on the eigenvectors alone would not be.
#[test]
fn the_transition_vectors_satisfy_the_random_phase_normalisation() {
    let eris = packed_eris_scaled(WEAK);
    let reference = reference();
    let window = all_electron_window();
    let integrals =
        FourCentreGwIntegrals::new(&eris, &reference, [window.clone(), window]).unwrap();
    let window = all_electron_window();
    let screening = direct_rpa_screening(
        &integrals,
        &orbital_energies(),
        &window,
        0,
        &ScreeningOptions {
            tamm_dancoff: false,
            kernel: ResponseKernel::Direct,
        },
    )
    .unwrap();

    let gaps = particle_hole_energies(&orbital_energies(), &window).unwrap();
    let dimension = gaps.len();
    let mut product = Array2::<f64>::zeros((dimension, dimension));
    for m in 0..dimension {
        for n in 0..dimension {
            let mut sum = 0.0;
            for ia in 0..dimension {
                sum += screening.x_plus_y[(m, ia)] * screening.x_plus_y[(n, ia)] / gaps[ia];
            }
            product[(m, n)] = sum;
        }
    }
    for m in 0..dimension {
        for n in 0..dimension {
            let expected = if m == n {
                1.0 / screening.excitations[m]
            } else {
                0.0
            };
            assert!(
                (product[(m, n)] - expected).abs() < 1.0e-8,
                "the RPA normalisation at ({m},{n}) is {} but should be {expected}",
                product[(m, n)]
            );
        }
    }
}

#[test]
fn tamm_dancoff_transition_vectors_are_orthonormal() {
    let eris = packed_eris_scaled(WEAK);
    let reference = reference();
    let window = all_electron_window();
    let integrals =
        FourCentreGwIntegrals::new(&eris, &reference, [window.clone(), window]).unwrap();
    let window = all_electron_window();
    let screening = direct_rpa_screening(
        &integrals,
        &orbital_energies(),
        &window,
        0,
        &ScreeningOptions {
            tamm_dancoff: true,
            kernel: ResponseKernel::Direct,
        },
    )
    .unwrap();

    let dimension = window.particle_hole_dimension();
    for m in 0..dimension {
        for n in 0..dimension {
            let overlap: f64 = (0..dimension)
                .map(|ia| screening.x_plus_y[(m, ia)] * screening.x_plus_y[(n, ia)])
                .sum();
            let expected = if m == n { 1.0 } else { 0.0 };
            assert!(
                (overlap - expected).abs() < 1.0e-10,
                "Tamm-Dancoff vectors {m} and {n} overlap by {overlap}, expected {expected}"
            );
        }
    }
}

/// A frozen window must shrink the problem, not merely mask it.
#[test]
fn a_frozen_window_shrinks_the_screening_problem() {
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
    assert_eq!(screening.excitations.len(), window.particle_hole_dimension());
    assert_eq!(
        screening.x_plus_y.dim(),
        (
            window.particle_hole_dimension(),
            window.particle_hole_dimension()
        )
    );
    // 1 active occupied x 3 active virtuals, against 2 x 4 unfrozen.
    assert_eq!(window.particle_hole_dimension(), 3);
    let _ = coefficients();
}
