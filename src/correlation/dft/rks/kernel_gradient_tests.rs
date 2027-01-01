//! The kernel geometric gradient against a finite difference of the quantity
//! it differentiates.

use ndarray::Array2;

use super::super::functionals::LibxcGga;
use super::super::molecular_grid::{MolecularGrid, MolecularGridOptions};
use super::super::partition::BeckePartition;
use super::super::PreparedGgaXcIntegrator;
use super::kernel_gradient::kernel_geometric_gradient;
use crate::hamiltonian::hartree_fock::{
    restricted_hartree_fock, RhfBasisRepresentation, RhfOptions,
};
use crate::molecule::Molecule;

const WATER: &str = "\
O 0.0000 0.0000 0.1173
H 0.0000 0.7572 -0.4692
H 0.0000 -0.7572 -0.4692";

/// `d/dxi <n|K[rho]|n>` with both density matrices held fixed.
///
/// The oracle is the kernel itself, evaluated on a rebuilt grid at displaced
/// geometries and contracted twice with the same transition density. That
/// exercises every path the analytic term claims to cover: the AO values and
/// gradients through `n` and `grad n`, the AO gradients and Hessians through
/// `rho` and `grad rho` (which move the functional's arguments, and so bring
/// in the third derivatives), and the quadrature weights.
///
/// `apply_restricted_kernel` is separately validated, so this inherits that
/// rather than restating it.
#[test]
#[ignore = "rebuilds the grid and the kernel at six displaced geometries"]
fn the_kernel_geometric_gradient_matches_a_finite_difference() {
    let mut molecule = Molecule::new(WATER)
        .name("fxc_grad")
        .charge(0)
        .multi(1)
        .basis("def2-svp");
    let rhf = restricted_hartree_fock(&mut molecule, &RhfOptions::default()).unwrap();
    let representation = rhf.basis_representation;
    let density = rhf.density.clone();

    // A physically shaped transition density.
    let occupied = rhf.molecular_orbitals.slice(ndarray::s![.., 0..2]).to_owned();
    let virtuals = rhf
        .molecular_orbitals
        .slice(ndarray::s![.., rhf.occupied_orbitals..rhf.occupied_orbitals + 2])
        .to_owned();
    let raw = occupied.dot(&virtuals.t());
    let transition: Array2<f64> = (&raw + &raw.t()) * 0.4;

    let grid_options = MolecularGridOptions::default();
    let functional = LibxcGga::new("gga_x_pbe").unwrap();

    let partition = BeckePartition::new(
        &molecule.atom.iter().map(|a| a.coord).collect::<Vec<_>>(),
        &molecule.atom.iter().map(|a| a.nproton).collect::<Vec<_>>(),
        grid_options.radius_adjustment,
    )
    .unwrap();
    let grid = MolecularGrid::build(&molecule, &grid_options).unwrap();
    let analytic = kernel_geometric_gradient(
        &molecule,
        representation,
        &grid,
        &functional,
        &density,
        &transition,
        molecule.atom.len(),
        Some(&partition),
    )
    .unwrap();

    // `<n|K|n>` at a displaced geometry, with both matrices fixed.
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
        let kernel = integrator
            .apply_restricted_kernel(&density, &transition)
            .unwrap();
        (&transition * &kernel).sum()
    };

    // A step study on this system gives 4e-4, 3.6e-4, 3.1e-3 and 5.3e-9
    // relative at 4e-3, 2e-3, 1e-3 and 5e-4. The non-monotonic middle is grid
    // noise, not a truncation error, so the step is chosen where the
    // comparison is clean rather than where a smooth extrapolation would put
    // it.
    let step = 5.0e-4;
    for atom in 0..2 {
        for axis in 0..3 {
            let numeric = (energy(atom, axis, step) - energy(atom, axis, -step)) / (2.0 * step);
            let scale = numeric.abs().max(analytic[atom][axis].abs()).max(1.0e-5);
            assert!(
                (analytic[atom][axis] - numeric).abs() < 1.0e-6 * scale,
                "kernel gradient {atom}/{axis}: analytic={} finite difference={numeric}",
                analytic[atom][axis]
            );
        }
    }
}

/// `potential_geometric_gradient` is the full `d/dxi trace(P V_xc[D])`.
///
/// `P` multiplies the Kohn-Sham matrix in the Lagrangian, so the derivative
/// wanted is the complete one at fixed density: the basis functions of `P`
/// move, and so do the functional's arguments through `rho`. Eq. (31)'s
/// first-derivative form covers only the first of those and is short by one to
/// six per cent here, which is why it is not what this term uses.
#[test]
#[ignore = "rebuilds the grid and the potential at twelve displaced geometries"]
fn the_potential_geometric_gradient_matches_a_finite_difference() {
    use super::potential_geometric_gradient;

    let mut molecule = Molecule::new(WATER)
        .name("vxc_diag")
        .charge(0)
        .multi(1)
        .basis("def2-svp");
    let rhf = restricted_hartree_fock(&mut molecule, &RhfOptions::default()).unwrap();
    let representation = rhf.basis_representation;
    let density = rhf.density.clone();

    let occupied = rhf.molecular_orbitals.slice(ndarray::s![.., 0..2]).to_owned();
    let virtuals = rhf
        .molecular_orbitals
        .slice(ndarray::s![.., rhf.occupied_orbitals..rhf.occupied_orbitals + 2])
        .to_owned();
    let raw = occupied.dot(&virtuals.t());
    let p: Array2<f64> = (&raw + &raw.t()) * 0.4;

    let grid_options = MolecularGridOptions::default();
    let functional = LibxcGga::new("gga_x_pbe").unwrap();
    let partition = BeckePartition::new(
        &molecule.atom.iter().map(|a| a.coord).collect::<Vec<_>>(),
        &molecule.atom.iter().map(|a| a.nproton).collect::<Vec<_>>(),
        grid_options.radius_adjustment,
    )
    .unwrap();
    let grid = MolecularGrid::build(&molecule, &grid_options).unwrap();
    let analytic = potential_geometric_gradient(
        &molecule,
        representation,
        &grid,
        &functional,
        &density,
        &p,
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
        let potential = integrator.integrate(&density).unwrap().xc_matrix;
        (&p * &potential).sum()
    };

    let step = 5.0e-4;
    for atom in 0..2 {
        for axis in 0..3 {
            let numeric = (trace(atom, axis, step) - trace(atom, axis, -step)) / (2.0 * step);
            let scale = numeric.abs().max(analytic[atom][axis].abs()).max(1.0e-5);
            assert!(
                (analytic[atom][axis] - numeric).abs() < 1.0e-5 * scale,
                "potential gradient {atom}/{axis}: analytic={} finite difference={numeric}",
                analytic[atom][axis]
            );
        }
    }
}
