//! Noncollinear XC must be an energy derivative and a spin scalar.
use super::functionals::LibxcAssembledLda;
use super::{noncollinear_lda, GridPruning, MolecularGrid, PreparedXcIntegrator, RksOptions};
use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfEriAlgorithm};
use crate::molecule::Molecule;
use crate::numeric::complex_linalg::Complex;
use ndarray::Array2;

/// A full-rank trial density avoids the fully polarized endpoint. Rotating
/// it by a complex SU(2) transformation exercises mx,my,mz simultaneously.
/// Check E[UPU†]=E[P], V[UPU†]=UV[P]U†, and an independent density finite
/// difference dE=Tr(V dP), which catches conjugation/factor-of-two mistakes.
#[test]
fn noncollinear_lda_rotation_and_variation() {
    let m = Molecule::new(
        "\
H 0 0 0
H .2 .3 .74",
    )
    .basis("sto-3g");
    let mut o = RksOptions::default();
    o.grid.radial_points = 35;
    o.grid.angular_points = 110;
    o.grid.pruning = GridPruning::None;
    let xc = PreparedXcIntegrator::new(
        &m,
        RhfBasisRepresentation::Spherical,
        MolecularGrid::build(&m, &o.grid).unwrap(),
        LibxcAssembledLda::parse("lda_x+lda_c_vwn").unwrap(),
        64,
    )
    .unwrap();
    let da = Array2::from_shape_vec((2, 2), vec![0.7, 0.1, 0.1, 0.4]).unwrap();
    let db = Array2::from_shape_vec((2, 2), vec![0.2, -0.03, -0.03, 0.3]).unwrap();
    let p = Array2::from_shape_fn((4, 4), |(i, j)| {
        Complex::new(
            if i < 2 && j < 2 {
                da[(i, j)]
            } else if i >= 2 && j >= 2 {
                db[(i - 2, j - 2)]
            } else {
                0.0
            },
            0.0,
        )
    });
    let (e, v) = noncollinear_lda::integrate(&xc, &p).unwrap();
    let collinear = xc.integrate_unrestricted(&da, &db).unwrap();
    assert!((e - collinear.xc_energy).abs() < 1e-12);
    for i in 0..2 {
        for j in 0..2 {
            assert!((v[(i, j)].re - collinear.alpha_xc_matrix[(i, j)]).abs() < 1e-11);
            assert!((v[(2 + i, 2 + j)].re - collinear.beta_xc_matrix[(i, j)]).abs() < 1e-11);
        }
    }
    let theta: f64 = 0.71;
    let phase = Complex::from_polar(1.0, 0.43);
    let u = Array2::from_shape_fn((4, 4), |(i, j)| {
        if i % 2 != j % 2 {
            Complex::new(0.0, 0.0)
        } else {
            match (i / 2, j / 2) {
                (0, 0) | (1, 1) => Complex::new(theta.cos(), 0.0),
                (0, 1) => -phase.conj() * theta.sin(),
                _ => phase * theta.sin(),
            }
        }
    });
    let adj = u.t().mapv(|z| z.conj());
    let rotated = u.dot(&p).dot(&adj);
    let (er, vr) = noncollinear_lda::integrate(&xc, &rotated).unwrap();
    assert!((er - e).abs() < 1e-12);
    assert!((&vr - u.dot(&v).dot(&adj)).iter().all(|z| z.norm() < 1e-11));
    let direction = Array2::from_shape_fn((4, 4), |(i, j)| {
        Complex::new(
            ((i + j + 1) as f64).sin() * 0.1,
            (i as f64 - j as f64) * 0.03,
        )
    });
    let step = 1e-5;
    let ep = noncollinear_lda::integrate(&xc, &(&rotated + direction.mapv(|z| z * step)))
        .unwrap()
        .0;
    let em = noncollinear_lda::integrate(&xc, &(&rotated - direction.mapv(|z| z * step)))
        .unwrap()
        .0;
    let expected: f64 = direction
        .indexed_iter()
        .map(|((i, j), z)| (*z * vr[(j, i)]).re)
        .sum();
    assert!(((ep - em) / (2.0 * step) - expected).abs() < 2e-8);
}

/// A closed-shell molecule recovers restricted LDA. The full
/// complex density still has unit occupations and Tr(PS)=N, not 2N.
#[test]
fn spinor_lda_scalar_limit() {
    let m = Molecule::new(
        "\
H 0 0 0
H 0 0 .74",
    )
    .basis("sto-3g");
    let mut o = RksOptions {
        basis_representation: RhfBasisRepresentation::Spherical,
        eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
        verbosity: 0,
        max_memory_mb: 256,
        energy_tolerance: 1e-12,
        density_tolerance: 1e-10,
        orbital_gradient_tolerance: 1e-10,
        ..Default::default()
    };
    o.grid.radial_points = 50;
    o.grid.angular_points = 194;
    o.grid.pruning = GridPruning::None;
    let scalar = m
        .clone()
        .density_functional_closed_shell_libxc(&o, "lda_x+lda_c_vwn")
        .unwrap();
    let spinor = super::noncollinear_lda_energy(&mut m.clone(), &o, "lda_x+lda_c_vwn").unwrap();
    assert!((scalar.total_energy - spinor.total_energy).abs() < 1e-9);
    let ps = spinor.density.dot(&spinor.overlap);
    assert!((ps.diag().iter().map(|z| z.re).sum::<f64>() - 2.0).abs() < 1e-10);
    assert!((ps.dot(&spinor.density) - spinor.density)
        .iter()
        .all(|z| z.norm() < 1e-10));
}
