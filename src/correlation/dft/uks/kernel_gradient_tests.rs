//! The unrestricted kernel and potential geometric gradients against finite
//! differences of the quantities they differentiate.

use ndarray::Array2;

use super::super::functionals::LibxcGga;
use super::super::molecular_grid::{MolecularGrid, MolecularGridOptions};
use super::super::partition::BeckePartition;
use super::super::PreparedGgaXcIntegrator;
use super::kernel_gradient::{
    unrestricted_kernel_geometric_gradient, unrestricted_potential_geometric_gradient,
};
use crate::hamiltonian::hartree_fock::{unrestricted_hartree_fock, RhfOptions};
use crate::molecule::Molecule;

/// An amino radical, so the two spin blocks genuinely differ.
const AMINO: &str = "\
N 0.0000 0.0000 0.1400
H 0.0000 0.8100 -0.4800
H 0.0000 -0.8100 -0.4800";

/// A converged doublet plus two unequal spin-resolved directions.
///
/// The directions differ between spins on purpose: a shared direction would
/// symmetrise every spin index and hide a transposed one.
#[allow(clippy::type_complexity)]
fn reference() -> (Molecule, [Array2<f64>; 2], [Array2<f64>; 2], crate::hamiltonian::hartree_fock::RhfBasisRepresentation)
{
    let mut molecule = Molecule::new(AMINO)
        .name("uks_xc_grad")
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

/// `d/dxi <n|K[rho]|n>` on an unrestricted reference, both matrices fixed.
///
/// The oracle is `apply_unrestricted_kernel` itself on a rebuilt grid at
/// displaced geometries, contracted against the same two transition blocks.
/// That exercises everything the analytic term claims: the AO values and
/// gradients through `n`, the AO gradients and Hessians through `rho` (which
/// move the functional's arguments and so bring in all four third-derivative
/// families), and the quadrature weights.
#[test]
#[ignore = "rebuilds the grid and the polarized kernel at twelve displaced geometries"]
fn the_unrestricted_kernel_geometric_gradient_matches_a_finite_difference() {
    let (molecule, density, transition, representation) = reference();
    let grid_options = MolecularGridOptions::default();
    let functional = LibxcGga::new("gga_x_pbe").unwrap();
    let partition = partition_for(&molecule, &grid_options);
    let grid = MolecularGrid::build(&molecule, &grid_options).unwrap();

    let analytic = unrestricted_kernel_geometric_gradient(
        &molecule,
        representation,
        &grid,
        &functional,
        [&density[0], &density[1]],
        [&transition[0], &transition[1]],
        molecule.atom.len(),
        Some(&partition),
    )
    .unwrap();

    let energy = |atom: usize, axis: usize, offset: f64| -> f64 {
        let mut displaced = molecule.clone();
        displaced.atom[atom].coord[axis] += offset;
        let grid = MolecularGrid::build(&displaced, &grid_options).unwrap();
        let integrator = PreparedGgaXcIntegrator::new(
            &displaced,
            representation,
            grid,
            functional.clone(),
            2048,
        )
        .unwrap();
        let (alpha, beta) = integrator
            .apply_unrestricted_kernel(&density[0], &density[1], &transition[0], &transition[1])
            .unwrap();
        (&transition[0] * &alpha).sum() + (&transition[1] * &beta).sum()
    };

    let step = 5.0e-4;
    for atom in 0..2 {
        for axis in 0..3 {
            let numeric = (energy(atom, axis, step) - energy(atom, axis, -step)) / (2.0 * step);
            let scale = numeric.abs().max(analytic[atom][axis].abs()).max(1.0e-5);
            println!(
                "UXCK {atom} {axis} {:>14.8} {numeric:>14.8}",
                analytic[atom][axis]
            );
            assert!(
                (analytic[atom][axis] - numeric).abs() < 1.0e-5 * scale,
                "unrestricted kernel gradient {atom}/{axis}: analytic={} finite \
                 difference={numeric}",
                analytic[atom][axis]
            );
        }
    }
}

/// `d/dxi sum_s trace(P_s V_xc,s[D])` on an unrestricted reference.
///
/// The full derivative at fixed density, for the same reason as the restricted
/// case: `P` multiplies the Kohn-Sham matrix, so the functional's arguments
/// move too and Eq. (31)'s first-derivative form is not enough.
#[test]
#[ignore = "rebuilds the grid and the polarized potential at twelve displaced geometries"]
fn the_unrestricted_potential_geometric_gradient_matches_a_finite_difference() {
    let (molecule, density, difference, representation) = reference();
    let grid_options = MolecularGridOptions::default();
    let functional = LibxcGga::new("gga_x_pbe").unwrap();
    let partition = partition_for(&molecule, &grid_options);
    let grid = MolecularGrid::build(&molecule, &grid_options).unwrap();

    let analytic = unrestricted_potential_geometric_gradient(
        &molecule,
        representation,
        &grid,
        &functional,
        [&density[0], &density[1]],
        [&difference[0], &difference[1]],
        molecule.atom.len(),
        Some(&partition),
    )
    .unwrap();

    let trace = |atom: usize, axis: usize, offset: f64| -> f64 {
        let mut displaced = molecule.clone();
        displaced.atom[atom].coord[axis] += offset;
        let grid = MolecularGrid::build(&displaced, &grid_options).unwrap();
        let integrator = PreparedGgaXcIntegrator::new(
            &displaced,
            representation,
            grid,
            functional.clone(),
            2048,
        )
        .unwrap();
        let result = integrator
            .integrate_unrestricted(&density[0], &density[1])
            .unwrap();
        (&difference[0] * &result.alpha_xc_matrix).sum()
            + (&difference[1] * &result.beta_xc_matrix).sum()
    };

    let step = 5.0e-4;
    for atom in 0..2 {
        for axis in 0..3 {
            let numeric = (trace(atom, axis, step) - trace(atom, axis, -step)) / (2.0 * step);
            let scale = numeric.abs().max(analytic[atom][axis].abs()).max(1.0e-5);
            println!(
                "UXCV {atom} {axis} {:>14.8} {numeric:>14.8}",
                analytic[atom][axis]
            );
            assert!(
                (analytic[atom][axis] - numeric).abs() < 1.0e-5 * scale,
                "unrestricted potential gradient {atom}/{axis}: analytic={} finite \
                 difference={numeric}",
                analytic[atom][axis]
            );
        }
    }
}
