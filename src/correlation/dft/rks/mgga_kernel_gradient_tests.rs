//! The restricted meta-GGA kernel and potential geometric gradients against
//! finite differences of the quantities they differentiate.

use super::super::functionals::LibxcMgga;
use super::super::mgga_xc_integrator::PreparedMggaXcIntegrator;
use super::super::molecular_grid::{MolecularGrid, MolecularGridOptions};
use super::super::partition::BeckePartition;
use super::mgga_kernel_gradient::{
    restricted_mgga_kernel_geometric_gradient, restricted_mgga_potential_geometric_gradient,
};
use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfOptions};
use crate::molecule::Molecule;

/// Deliberately distorted to C1. A symmetric geometry sends whole families of
/// gradient components to zero on both sides at once, which would let a wrong
/// index or a transposed Hessian component pass unnoticed.
const WATER: &str = "\
O 0.0113 -0.0207 0.1173
H 0.0412 0.7572 -0.4692
H -0.0931 -0.6934 -0.5231";

/// Both restricted meta-GGA exchange-correlation gradient terms against finite
/// differences.
///
/// The oracles are the restricted meta-GGA potential and kernel themselves,
/// rebuilt on a displaced grid with the density matrices held fixed. This is
/// the test that decides whether the closed-shell collapse of the polarized
/// algebra is right: a wrong factor in the `sigma` variation, in the tau row's
/// undoubled contraction, or in the `f_sigma s` term that only the kernel
/// integrand carries, all move the analytic side and not the numerical one.
///
/// The quadrature-weight derivative is active (`Some(&partition)`), which is
/// what makes the `f_sigma s` term observable at all.
///
/// TPSS rather than SCAN, for the reason the third-derivative tests record:
/// SCAN's kernel is not smooth enough for a finite difference to resolve
/// better than about `2e-5`.
#[test]
#[ignore = "rebuilds the grid and the restricted meta-GGA at twelve displaced geometries"]
fn the_restricted_mgga_geometric_gradients_match_finite_differences() {
    let mut molecule = Molecule::new(WATER)
        .name("rks_mgga_xc_grad")
        .charge(0)
        .multi(1)
        .basis("def2-svp");
    let rhf = restricted_hartree_fock(&mut molecule, &RhfOptions::default()).unwrap();
    assert!(rhf.converged, "the restricted reference must converge");
    let representation = rhf.basis_representation;
    let density = rhf.density.clone();

    let occupied = rhf.occupied_orbitals;
    let left = rhf
        .molecular_orbitals
        .slice(ndarray::s![.., occupied - 1..occupied])
        .to_owned();
    let right = rhf
        .molecular_orbitals
        .slice(ndarray::s![.., occupied..occupied + 1])
        .to_owned();
    let raw = left.dot(&right.t());
    let direction = (&raw + &raw.t()) * 0.30;

    let grid_options = MolecularGridOptions::default();
    let functional = LibxcMgga::new("mgga_x_tpss").unwrap();
    let partition = BeckePartition::new(
        &molecule.atom.iter().map(|a| a.coord).collect::<Vec<_>>(),
        &molecule.atom.iter().map(|a| a.nproton).collect::<Vec<_>>(),
        grid_options.radius_adjustment,
    )
    .unwrap();
    let grid = MolecularGrid::build(&molecule, &grid_options).unwrap();
    let atoms = molecule.atom.len();

    let potential_analytic = restricted_mgga_potential_geometric_gradient(
        &molecule,
        representation,
        &grid,
        &functional,
        &density,
        &direction,
        atoms,
        Some(&partition),
    )
    .unwrap();
    let kernel_analytic = restricted_mgga_kernel_geometric_gradient(
        &molecule,
        representation,
        &grid,
        &functional,
        &density,
        &direction,
        atoms,
        Some(&partition),
    )
    .unwrap();

    let integrator_at = |atom: usize, axis: usize, offset: f64| {
        let mut displaced = molecule.clone();
        displaced.atom[atom].coord[axis] += offset;
        let grid = MolecularGrid::build(&displaced, &grid_options).unwrap();
        PreparedMggaXcIntegrator::new(&displaced, representation, grid, functional.clone(), 2048)
            .unwrap()
    };
    let trace = |atom: usize, axis: usize, offset: f64| -> f64 {
        let integrator = integrator_at(atom, axis, offset);
        let result = integrator.integrate(&density).unwrap();
        (&direction * &result.xc_matrix).sum()
    };
    let energy = |atom: usize, axis: usize, offset: f64| -> f64 {
        let integrator = integrator_at(atom, axis, offset);
        let matrix = integrator
            .apply_restricted_kernel(&density, &direction)
            .unwrap();
        (&direction * &matrix).sum()
    };

    // 1e-5, and the choice is not arbitrary. A step study over 1e-3, 1e-4 and
    // 1e-5 on this geometry gives, for the potential term:
    //
    // | component | 1e-3 | 1e-4 | 1e-5 |
    // |---|---|---|---|
    // | 0/0 | 3.0e-6 | 1.1e-10 | 6.2e-13 |
    // | 0/1 | 1.3e-6 | 2.97e-5 | 4.0e-13 |
    // | 1/1 | 7.3e-6 | 1.3e-12 | 7.8e-13 |
    //
    // The 1e-4 column is worse than 1e-3 for some components and better for
    // others, and the three that degrade all degrade by the *same* 2.97e-5.
    // That is a discrete event, not a truncation error: displacing by 1e-4
    // flips the Becke owner of some grid points, so the two displaced grids
    // are not the same quadrature. At 1e-5 no point changes owner and every
    // component agrees to machine precision.
    let step = 1.0e-5;
    for atom in 0..2 {
        for axis in 0..3 {
            for (label, analytic, high, low) in [
                (
                    "potential",
                    potential_analytic[atom][axis],
                    trace(atom, axis, step),
                    trace(atom, axis, -step),
                ),
                (
                    "kernel",
                    kernel_analytic[atom][axis],
                    energy(atom, axis, step),
                    energy(atom, axis, -step),
                ),
            ] {
                let numeric = (high - low) / (2.0 * step);
                let scale = numeric.abs().max(analytic.abs()).max(1.0e-5);
                println!("RMGGA {label:<10} {atom} {axis} {analytic:>14.8} {numeric:>14.8}");
                assert!(
                    (analytic - numeric).abs() < 1.0e-5 * scale,
                    "restricted meta-GGA {label} gradient {atom}/{axis}: analytic={analytic} \
                     finite difference={numeric}"
                );
            }
        }
    }
}
