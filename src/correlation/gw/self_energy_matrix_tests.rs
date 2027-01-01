//! The off-diagonal self-energy must agree with the diagonal one on the
//! diagonal.
//!
//! That is the whole contract: `qsGW` differs from `evGW` only by the
//! off-diagonal elements, so if the diagonals disagree the two methods are
//! solving different problems and every comparison between them is
//! meaningless. The diagonal path is the validated one, so it is the
//! reference here.

use super::excitation_density::excitation_density;
use super::orbital_window::OrbitalWindow;
use super::screening::{direct_rpa_screening, ScreeningOptions};
use super::self_energy::{SpectralSelfEnergy, DEFAULT_BROADENING};
use super::self_energy_matrix::{correlation_matrix, symmetrised};
use super::test_fixtures::{all_electron_window, packed_eris_scaled, reference};
use super::integrals_four_centre::FourCentreGwIntegrals;

const WEAK: f64 = 0.02;

/// Builds the screening and excitation density the two paths share.
fn ingredients() -> (Vec<f64>, ndarray::Array3<f64>, OrbitalWindow, Vec<f64>) {
    let eris = packed_eris_scaled(WEAK);
    let reference = reference();
    let window = all_electron_window();
    let integrals =
        FourCentreGwIntegrals::new(&eris, &reference, [window, window]).expect("integrals");
    let screening = direct_rpa_screening(
        &integrals,
        &reference.orbital_energies[0],
        &window,
        0,
        &ScreeningOptions::default(),
    )
    .expect("screening");
    let density =
        excitation_density(&integrals, &window, &screening.x_plus_y, 0).expect("density");
    (
        reference.orbital_energies[0].clone(),
        density,
        window,
        screening.excitations,
    )
}

#[test]
fn the_matrix_diagonal_reproduces_the_diagonal_self_energy() {
    let (energies, density, window, excitations) = ingredients();

    let spectral = SpectralSelfEnergy::new(
        &energies,
        &window,
        &excitations,
        &density,
        DEFAULT_BROADENING,
    )
    .expect("spectral self-energy");
    let diagonal = spectral.diagonal().expect("diagonal");

    let matrix = correlation_matrix(
        &energies,
        &window,
        &excitations,
        &density,
        DEFAULT_BROADENING,
        2.0,
    )
    .expect("matrix");

    for (orbital, expected) in diagonal.correlation.iter().enumerate() {
        let found = matrix[(orbital, orbital)];
        assert!(
            (found - expected).abs() < 1.0e-10,
            "orbital {orbital}: matrix diagonal {found:.12} against diagonal path {expected:.12}"
        );
    }
}

/// Symmetrising must not move the diagonal, only the off-diagonal elements.
#[test]
fn symmetrising_leaves_the_diagonal_alone() {
    let (energies, density, window, excitations) = ingredients();
    let matrix = correlation_matrix(
        &energies,
        &window,
        &excitations,
        &density,
        DEFAULT_BROADENING,
        2.0,
    )
    .expect("matrix");
    let symmetric = symmetrised(&matrix);

    for orbital in 0..matrix.nrows() {
        assert!(
            (symmetric[(orbital, orbital)] - matrix[(orbital, orbital)]).abs() < 1.0e-14,
            "symmetrising moved the diagonal at orbital {orbital}"
        );
    }
    for p in 0..matrix.nrows() {
        for q in 0..matrix.ncols() {
            assert!(
                (symmetric[(p, q)] - symmetric[(q, p)]).abs() < 1.0e-14,
                "the symmetrised matrix is not symmetric at ({p}, {q})"
            );
        }
    }
}

/// The unsymmetrised matrix is genuinely asymmetric.
///
/// If it came out symmetric the frequency argument would be wrong: every
/// element would have been evaluated at the same `w`, which is not what the
/// expression says.
#[test]
fn the_raw_matrix_is_not_symmetric() {
    let (energies, density, window, excitations) = ingredients();
    let matrix = correlation_matrix(
        &energies,
        &window,
        &excitations,
        &density,
        DEFAULT_BROADENING,
        2.0,
    )
    .expect("matrix");

    let worst = (0..matrix.nrows())
        .flat_map(|p| (0..matrix.ncols()).map(move |q| (p, q)))
        .map(|(p, q)| (matrix[(p, q)] - matrix[(q, p)]).abs())
        .fold(0.0f64, f64::max);
    assert!(
        worst > 1.0e-8,
        "the raw self-energy matrix came out symmetric (worst asymmetry {worst:.3e}), which \
         means every element was evaluated at the same frequency"
    );
}

/// The SRG-regularised `qsGW` matrix (QuAcK `RGW_SRG_self_energy`):
/// symmetric by construction; for a flow so large that every exponential has
/// vanished its diagonal is the unregularised one and every element is
/// `f sum_rm rho_prm rho_qrm (D_p + D_q)/(D_p^2 + D_q^2)` (checked here by an
/// independent loop); a small flow removes weight (only near poles).
#[test]
fn the_srg_matrix_is_symmetric_and_has_the_srg_limit() {
    use super::self_energy_matrix::correlation_matrix_srg;
    let (energies, density, window, excitations) = ingredients();
    let plain = correlation_matrix(&energies, &window, &excitations, &density, 0.0, 2.0).expect("matrix");
    let large = correlation_matrix_srg(&energies, &window, &excitations, &density, 1.0e12, 2.0).expect("srg");
    let n = plain.nrows();
    let occupied = window.active_occupied_count();
    let start = window.active_orbitals().start;
    let e = |p: usize| energies[start + p];
    let gap = |p: usize, r: usize, m: usize| e(p) - e(r) + if r < occupied { excitations[m] } else { -excitations[m] };
    let (mut asymmetry, mut diagonal, mut kernel) = (0.0_f64, 0.0_f64, 0.0_f64);
    for p in 0..n {
        diagonal = diagonal.max((large[(p, p)] - plain[(p, p)]).abs());
        for q in 0..n {
            asymmetry = asymmetry.max((large[(p, q)] - large[(q, p)]).abs());
            let mut reference = 0.0;
            for r in 0..n {
                for m in 0..excitations.len() {
                    let (dp, dq) = (gap(p, r, m), gap(q, r, m));
                    reference += 2.0 * density[(p, r, m)] * density[(q, r, m)] * (dp + dq) / (dp * dp + dq * dq);
                }
            }
            kernel = kernel.max((large[(p, q)] - reference).abs());
        }
    }
    println!("  s = 1e12: asymmetry {asymmetry:.1e}, |diag - unregularised diag| {diagonal:.1e}, |Sig - (Dp+Dq)/(Dp^2+Dq^2) form| {kernel:.1e}");
    assert!(asymmetry < 1.0e-14);
    assert!(diagonal < 1.0e-12);
    assert!(kernel < 1.0e-12);
    let small = correlation_matrix_srg(&energies, &window, &excitations, &density, 1.0e-2, 2.0).expect("srg");
    let norm = |m: &ndarray::Array2<f64>| m.iter().map(|v| v * v).sum::<f64>().sqrt();
    println!("  |Sig| s = 1e12 {:.6e}, s = 1e-2 {:.6e}", norm(&large), norm(&small));
    assert!(norm(&small) < norm(&large));
}
