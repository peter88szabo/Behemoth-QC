//! The unrestricted meta-GGA kernel and potential geometric gradients against
//! finite differences of the quantities they differentiate.

use ndarray::Array2;

use super::super::functionals::LibxcMgga;
use super::super::mgga_xc_integrator::PreparedMggaXcIntegrator;
use super::super::molecular_grid::{MolecularGrid, MolecularGridOptions};
use super::super::partition::BeckePartition;
use super::mgga_kernel_gradient::{
    unrestricted_mgga_kernel_geometric_gradient, unrestricted_mgga_potential_geometric_gradient,
};
use crate::hamiltonian::hartree_fock::{unrestricted_hartree_fock, RhfOptions};
use crate::molecule::Molecule;

const AMINO: &str = "\
N 0.0000 0.0000 0.1400
H 0.0000 0.8100 -0.4800
H 0.0000 -0.8100 -0.4800";

/// Both meta-GGA exchange-correlation gradient terms against finite
/// differences.
///
/// The oracles are the polarized meta-GGA potential and kernel themselves,
/// rebuilt on a displaced grid with the density matrices held fixed. Beyond
/// what the GGA version of this test covers, it exercises the tau row: the
/// response density's tau, the tau blocks of the second and third derivatives,
/// and the Hessian-against-gradient contraction that is unique to this rung.
///
/// TPSS rather than SCAN, for the reason the third-derivative test records:
/// SCAN's kernel is not smooth enough for a finite difference to resolve to
/// better than about `2e-5`, which would dominate the comparison.
#[test]
#[ignore = "rebuilds the grid and the polarized meta-GGA at twelve displaced geometries"]
fn the_unrestricted_mgga_geometric_gradients_match_finite_differences() {
    let mut molecule = Molecule::new(AMINO)
        .name("uks_mgga_xc_grad")
        .charge(0)
        .multi(2)
        .basis("def2-svp");
    let uhf = unrestricted_hartree_fock(&mut molecule, &RhfOptions::default()).unwrap();
    assert!(uhf.converged, "the unrestricted reference must converge");
    let representation = uhf.basis_representation;
    let density = [uhf.alpha_density.clone(), uhf.beta_density.clone()];

    let block = |orbitals: &Array2<f64>, occupied: usize, from: usize, to: usize, scale: f64| {
        let left = orbitals.slice(ndarray::s![.., from..from + 1]).to_owned();
        let right = orbitals
            .slice(ndarray::s![.., occupied + to..occupied + to + 1])
            .to_owned();
        let raw = left.dot(&right.t());
        (&raw + &raw.t()) * scale
    };
    let direction = [
        block(
            &uhf.alpha_molecular_orbitals,
            uhf.alpha_electrons,
            uhf.alpha_electrons - 1,
            0,
            0.30,
        ),
        block(
            &uhf.beta_molecular_orbitals,
            uhf.beta_electrons,
            uhf.beta_electrons - 2,
            1,
            -0.18,
        ),
    ];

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

    let potential_analytic = unrestricted_mgga_potential_geometric_gradient(
        &molecule,
        representation,
        &grid,
        &functional,
        [&density[0], &density[1]],
        [&direction[0], &direction[1]],
        atoms,
        Some(&partition),
    )
    .unwrap();
    let kernel_analytic = unrestricted_mgga_kernel_geometric_gradient(
        &molecule,
        representation,
        &grid,
        &functional,
        [&density[0], &density[1]],
        [&direction[0], &direction[1]],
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
        let result = integrator
            .integrate_unrestricted(&density[0], &density[1])
            .unwrap();
        (&direction[0] * &result.alpha_xc_matrix).sum()
            + (&direction[1] * &result.beta_xc_matrix).sum()
    };
    let energy = |atom: usize, axis: usize, offset: f64| -> f64 {
        let integrator = integrator_at(atom, axis, offset);
        let (alpha, beta) = integrator
            .apply_unrestricted_kernel(&density[0], &density[1], &direction[0], &direction[1])
            .unwrap();
        (&direction[0] * &alpha).sum() + (&direction[1] * &beta).sum()
    };

    let step = 5.0e-4;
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
                println!("UMGGA {label:<10} {atom} {axis} {analytic:>14.8} {numeric:>14.8}");
                assert!(
                    (analytic - numeric).abs() < 1.0e-5 * scale,
                    "unrestricted meta-GGA {label} gradient {atom}/{axis}: analytic={analytic} \
                     finite difference={numeric}"
                );
            }
        }
    }
}
