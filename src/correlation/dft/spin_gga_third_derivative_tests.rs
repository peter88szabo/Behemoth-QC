//! The polarized third-derivative contraction must differentiate the polarized
//! kernel it is built from.

use ndarray::Array2;

use super::functionals::LibxcGga;
use super::gga_xc_integrator::PreparedGgaXcIntegrator;
use super::molecular_grid::{MolecularGrid, MolecularGridOptions};
use crate::hamiltonian::hartree_fock::{unrestricted_hartree_fock, RhfOptions};
use crate::molecule::Molecule;

/// An amino radical: a genuine doublet, so the two spin blocks differ.
const AMINO: &str = "\
N 0.0000 0.0000 0.1400
H 0.0000 0.8100 -0.4800
H 0.0000 -0.8100 -0.4800";

/// Polarized `g^xc` contracted twice with a direction is the lambda derivative
/// of the polarized kernel along that direction.
///
/// That identity defines the object, so it is the right test: it exercises all
/// thirty-five third-derivative components together with the two pieces that
/// come from differentiating the ground-state gradient rather than a
/// coefficient, and it does so through the same AO contraction the production
/// path uses.
///
/// The alpha and beta directions are deliberately *different*. With one shared
/// direction every spin index would be summed symmetrically and a transposed
/// pair would be invisible -- which is the failure mode the whole
/// accessor-plus-contraction split exists to catch.
#[test]
fn the_polarized_gga_third_derivative_differentiates_the_unrestricted_kernel() {
    let mut molecule = Molecule::new(AMINO)
        .name("spin_kxc")
        .charge(0)
        .multi(2)
        .basis("def2-svp");
    let uhf = unrestricted_hartree_fock(&mut molecule, &RhfOptions::default()).unwrap();
    assert!(uhf.converged, "the unrestricted reference must converge");
    let representation = uhf.basis_representation;

    // Physically shaped directions: a symmetrised occupied-virtual transition
    // density per spin, from different orbital pairs and with different
    // amplitudes so the two blocks cannot be confused.
    let block = |orbitals: &Array2<f64>, occupied: usize, from: usize, to: usize, scale: f64| {
        let left = orbitals.slice(ndarray::s![.., from..from + 1]).to_owned();
        let right = orbitals
            .slice(ndarray::s![.., occupied + to..occupied + to + 1])
            .to_owned();
        let raw = left.dot(&right.t());
        (&raw + &raw.t()) * scale
    };
    let alpha_direction = block(
        &uhf.alpha_molecular_orbitals,
        uhf.alpha_electrons,
        uhf.alpha_electrons - 1,
        0,
        0.35,
    );
    let beta_direction = block(
        &uhf.beta_molecular_orbitals,
        uhf.beta_electrons,
        uhf.beta_electrons - 2,
        1,
        -0.22,
    );

    for name in ["gga_x_pbe", "gga_c_pbe"] {
        let functional = LibxcGga::new(name).unwrap();
        let grid = MolecularGrid::build(&molecule, &MolecularGridOptions::default()).unwrap();
        let integrator =
            PreparedGgaXcIntegrator::new(&molecule, representation, grid, functional, 2048)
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
            assert!(
                scale > 1.0e-6,
                "{name} {spin}: the comparison is vacuous, both sides are zero"
            );
            assert!(
                deviation < 2.0e-6 * scale,
                "{name} {spin}: the polarized third derivative does not differentiate the \
                 kernel; max deviation {deviation:.3e} on a scale of {scale:.3e}"
            );
        }
    }
}
