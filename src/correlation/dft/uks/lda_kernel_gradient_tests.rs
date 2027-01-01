//! The unrestricted LDA kernel and potential geometric gradients against
//! finite differences of the quantities they differentiate.

use ndarray::Array2;

use super::super::functionals::LibxcLdaPair;
use super::super::molecular_grid::{MolecularGrid, MolecularGridOptions};
use super::super::partition::BeckePartition;
use super::super::xc_integrator::PreparedXcIntegrator;
use super::lda_kernel_gradient::{
    unrestricted_lda_kernel_geometric_gradient, unrestricted_lda_potential_geometric_gradient,
};
use crate::hamiltonian::hartree_fock::{unrestricted_hartree_fock, RhfOptions};
use crate::molecule::Molecule;

const AMINO: &str = "\
N 0.0000 0.0000 0.1400
H 0.0000 0.8100 -0.4800
H 0.0000 -0.8100 -0.4800";

/// A converged doublet plus two deliberately unequal spin-resolved directions.
#[allow(clippy::type_complexity)]
fn reference() -> (
    Molecule,
    [Array2<f64>; 2],
    [Array2<f64>; 2],
    crate::hamiltonian::hartree_fock::RhfBasisRepresentation,
) {
    let mut molecule = Molecule::new(AMINO)
        .name("uks_lda_xc_grad")
        .charge(0)
        .multi(2)
        .basis("def2-svp");
    let uhf = unrestricted_hartree_fock(&mut molecule, &RhfOptions::default()).unwrap();
    assert!(uhf.converged, "the unrestricted reference must converge");
    let block = |orbitals: &Array2<f64>, occupied: usize, from: usize, to: usize, scale: f64| {
        let left = orbitals.slice(ndarray::s![.., from..from + 1]).to_owned();
        let right = orbitals
            .slice(ndarray::s![.., occupied + to..occupied + to + 1])
            .to_owned();
        let raw = left.dot(&right.t());
        (&raw + &raw.t()) * scale
    };
    let directions = [
        block(
            &uhf.alpha_molecular_orbitals,
            uhf.alpha_electrons,
            uhf.alpha_electrons - 1,
            0,
            0.40,
        ),
        block(
            &uhf.beta_molecular_orbitals,
            uhf.beta_electrons,
            uhf.beta_electrons - 2,
            1,
            -0.25,
        ),
    ];
    let representation = uhf.basis_representation;
    (
        molecule,
        [uhf.alpha_density.clone(), uhf.beta_density.clone()],
        directions,
        representation,
    )
}

fn partition_for(molecule: &Molecule, options: &MolecularGridOptions) -> BeckePartition {
    BeckePartition::new(
        &molecule.atom.iter().map(|a| a.coord).collect::<Vec<_>>(),
        &molecule.atom.iter().map(|a| a.nproton).collect::<Vec<_>>(),
        options.radius_adjustment,
    )
    .unwrap()
}

/// Both LDA exchange-correlation gradient terms against finite differences.
///
/// The oracles are the polarized LDA potential and kernel themselves, rebuilt
/// on a displaced grid with the density matrices held fixed. That covers every
/// path the analytic terms claim: the AO values through `n`, the AO gradients
/// through `rho` (which move the functional's arguments and so bring in the
/// third derivatives for the kernel term), and the quadrature weights.
#[test]
#[ignore = "rebuilds the grid and the polarized LDA at twelve displaced geometries"]
fn the_unrestricted_lda_geometric_gradients_match_finite_differences() {
    let (molecule, density, direction, representation) = reference();
    let grid_options = MolecularGridOptions::default();
    let functional = LibxcLdaPair::new("lda_x", "lda_c_vwn").unwrap();
    let partition = partition_for(&molecule, &grid_options);
    let grid = MolecularGrid::build(&molecule, &grid_options).unwrap();
    let atoms = molecule.atom.len();

    let potential_analytic = unrestricted_lda_potential_geometric_gradient(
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
    let kernel_analytic = unrestricted_lda_kernel_geometric_gradient(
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
        PreparedXcIntegrator::new(&displaced, representation, grid, functional.clone(), 2048)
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
                println!("ULDA {label:<10} {atom} {axis} {analytic:>14.8} {numeric:>14.8}");
                assert!(
                    (analytic - numeric).abs() < 1.0e-5 * scale,
                    "unrestricted LDA {label} gradient {atom}/{axis}: analytic={analytic} \
                     finite difference={numeric}"
                );
            }
        }
    }
}
