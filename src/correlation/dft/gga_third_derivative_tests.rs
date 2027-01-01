//! The third-derivative contraction must differentiate the kernel it is built
//! from.

use ndarray::Array2;

use super::functionals::LibxcGga;
use super::gga_xc_integrator::PreparedGgaXcIntegrator;
use super::molecular_grid::{MolecularGrid, MolecularGridOptions};
use crate::hamiltonian::hartree_fock::{
    restricted_hartree_fock, RhfBasisRepresentation, RhfOptions,
};
use crate::molecule::Molecule;

const WATER: &str = "\
O 0.0000 0.0000 0.1173
H 0.0000 0.7572 -0.4692
H 0.0000 -0.7572 -0.4692";

/// `g^xc` contracted twice with a direction is the derivative of the kernel
/// along that direction.
///
/// That identity is the definition of the object, so it is the right test:
/// it exercises every one of the coefficients `A`, `B` and `C`, including the
/// sigma pieces that vanish in the local-density limit and that a check
/// against a simplified form would therefore miss entirely.
///
/// The comparison is against `apply_restricted_kernel`, which is separately
/// validated, so this inherits that validation rather than restating it.
#[test]
fn the_gga_third_derivative_differentiates_the_restricted_kernel() {
    let mut molecule = Molecule::new(WATER)
        .name("kxc")
        .charge(0)
        .multi(1)
        .basis("def2-svp");
    let rhf = restricted_hartree_fock(&mut molecule, &RhfOptions::default()).unwrap();
    let representation = rhf.basis_representation;
    let nao = rhf.density.nrows();

    // A physically shaped direction: an occupied-virtual transition density,
    // symmetrised, which is what Eq. (32) actually supplies.
    let occupied = rhf.molecular_orbitals.slice(ndarray::s![.., 0..1]).to_owned();
    let virtuals = rhf
        .molecular_orbitals
        .slice(ndarray::s![.., rhf.occupied_orbitals..rhf.occupied_orbitals + 1])
        .to_owned();
    let raw = occupied.dot(&virtuals.t());
    let direction = (&raw + &raw.t()) * 0.35;

    for name in ["gga_x_pbe", "gga_c_pbe"] {
        let functional = LibxcGga::new(name).unwrap();
        let grid = MolecularGrid::build(&molecule, &MolecularGridOptions::default()).unwrap();
        let integrator =
            PreparedGgaXcIntegrator::new(&molecule, representation, grid, functional, 2048)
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
        assert!(
            deviation < 2.0e-6 * scale.max(1.0e-6),
            "{name}: the third derivative does not differentiate the kernel; \
             max deviation {deviation:.3e} on a scale of {scale:.3e}"
        );
        assert!(scale > 1.0e-6, "{name}: the comparison is vacuous, both sides are zero");
        let _ = nao;
    }
}
