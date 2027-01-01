//! The LDA third-derivative contraction must differentiate the LDA kernel.

use ndarray::Array2;

use super::functionals::LibxcLdaPair;
use super::molecular_grid::{MolecularGrid, MolecularGridOptions};
use super::xc_integrator::PreparedXcIntegrator;
use crate::hamiltonian::hartree_fock::{
    restricted_hartree_fock, unrestricted_hartree_fock, RhfOptions,
};
use crate::molecule::Molecule;

const WATER: &str = "\
O 0.0000 0.0000 0.1173
H 0.0000 0.7572 -0.4692
H 0.0000 -0.7572 -0.4692";
const AMINO: &str = "\
N 0.0000 0.0000 0.1400
H 0.0000 0.8100 -0.4800
H 0.0000 -0.8100 -0.4800";

/// A symmetrised occupied-virtual transition density, which is the shape
/// Eq. (32) actually supplies.
fn transition(orbitals: &Array2<f64>, occupied: usize, from: usize, to: usize, scale: f64) -> Array2<f64> {
    let left = orbitals.slice(ndarray::s![.., from..from + 1]).to_owned();
    let right = orbitals
        .slice(ndarray::s![.., occupied + to..occupied + to + 1])
        .to_owned();
    let raw = left.dot(&right.t());
    (&raw + &raw.t()) * scale
}

/// `g^xc` contracted twice with a direction is the derivative of the kernel
/// along that direction, for a restricted LDA.
///
/// The identity defines the object, so it is the right test. It also pins the
/// closed-shell reduction a second time, now inside the grid contraction
/// rather than at a single point.
#[test]
fn the_lda_third_derivative_differentiates_the_restricted_kernel() {
    let mut molecule = Molecule::new(WATER)
        .name("lda_kxc")
        .charge(0)
        .multi(1)
        .basis("def2-svp");
    let rhf = restricted_hartree_fock(&mut molecule, &RhfOptions::default()).unwrap();
    let direction = transition(&rhf.molecular_orbitals, rhf.occupied_orbitals, 0, 0, 0.35);

    let functional = LibxcLdaPair::new("lda_x", "lda_c_vwn").unwrap();
    let grid = MolecularGrid::build(&molecule, &MolecularGridOptions::default()).unwrap();
    let integrator = PreparedXcIntegrator::new(
        &molecule,
        rhf.basis_representation,
        grid,
        functional,
        2048,
    )
    .unwrap();

    let analytic = integrator
        .apply_restricted_third_derivative(&rhf.density, &direction)
        .unwrap();
    let lambda = 1.0e-4;
    let shifted = |sign: f64| -> Array2<f64> {
        let perturbed = &rhf.density + &(&direction * (sign * lambda));
        integrator
            .apply_restricted_kernel(&perturbed, &direction)
            .unwrap()
    };
    let numeric = (shifted(1.0) - shifted(-1.0)) / (2.0 * lambda);

    let scale = analytic
        .iter()
        .chain(numeric.iter())
        .fold(0.0f64, |a, v| a.max(v.abs()));
    let deviation = analytic
        .iter()
        .zip(numeric.iter())
        .fold(0.0f64, |a, (x, y)| a.max((x - y).abs()));
    assert!(scale > 1.0e-6, "the comparison is vacuous, both sides are zero");
    assert!(
        deviation < 2.0e-6 * scale,
        "the restricted LDA third derivative does not differentiate the kernel; \
         max deviation {deviation:.3e} on a scale of {scale:.3e}"
    );
}

/// The same identity for the polarized LDA, with **different** alpha and beta
/// directions so that a transposed spin index cannot hide.
#[test]
fn the_lda_third_derivative_differentiates_the_unrestricted_kernel() {
    let mut molecule = Molecule::new(AMINO)
        .name("lda_spin_kxc")
        .charge(0)
        .multi(2)
        .basis("def2-svp");
    let uhf = unrestricted_hartree_fock(&mut molecule, &RhfOptions::default()).unwrap();
    assert!(uhf.converged, "the unrestricted reference must converge");
    let alpha_direction = transition(
        &uhf.alpha_molecular_orbitals,
        uhf.alpha_electrons,
        uhf.alpha_electrons - 1,
        0,
        0.35,
    );
    let beta_direction = transition(
        &uhf.beta_molecular_orbitals,
        uhf.beta_electrons,
        uhf.beta_electrons - 2,
        1,
        -0.22,
    );

    let functional = LibxcLdaPair::new("lda_x", "lda_c_vwn").unwrap();
    let grid = MolecularGrid::build(&molecule, &MolecularGridOptions::default()).unwrap();
    let integrator = PreparedXcIntegrator::new(
        &molecule,
        uhf.basis_representation,
        grid,
        functional,
        2048,
    )
    .unwrap();

    let (alpha_analytic, beta_analytic) = integrator
        .apply_unrestricted_third_derivative(
            &uhf.alpha_density,
            &uhf.beta_density,
            &alpha_direction,
            &beta_direction,
        )
        .unwrap();
    let lambda = 1.0e-4;
    let shifted = |sign: f64| -> (Array2<f64>, Array2<f64>) {
        let alpha = &uhf.alpha_density + &(&alpha_direction * (sign * lambda));
        let beta = &uhf.beta_density + &(&beta_direction * (sign * lambda));
        integrator
            .apply_unrestricted_kernel(&alpha, &beta, &alpha_direction, &beta_direction)
            .unwrap()
    };
    let (alpha_plus, beta_plus) = shifted(1.0);
    let (alpha_minus, beta_minus) = shifted(-1.0);
    let alpha_numeric = (alpha_plus - alpha_minus) / (2.0 * lambda);
    let beta_numeric = (beta_plus - beta_minus) / (2.0 * lambda);

    for (spin, analytic, numeric) in [
        ("alpha", &alpha_analytic, &alpha_numeric),
        ("beta", &beta_analytic, &beta_numeric),
    ] {
        let scale = analytic
            .iter()
            .chain(numeric.iter())
            .fold(0.0f64, |a, v| a.max(v.abs()));
        let deviation = analytic
            .iter()
            .zip(numeric.iter())
            .fold(0.0f64, |a, (x, y)| a.max((x - y).abs()));
        assert!(scale > 1.0e-6, "{spin}: the comparison is vacuous");
        assert!(
            deviation < 2.0e-6 * scale,
            "the polarized LDA third derivative does not differentiate the kernel for {spin}; \
             max deviation {deviation:.3e} on a scale of {scale:.3e}"
        );
    }
}
