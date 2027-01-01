use anyhow::Result;

use crate::correlation::mp2::Mp2GradientOptions;
use crate::hamiltonian::hartree_fock::{
    RhfBasisRepresentation, RhfEriAlgorithm, RhfOptions, RhfResult,
};
use crate::molecule::Molecule;

use super::RiMp2Options;

const ANGSTROM_PER_BOHR: f64 = 0.529_177_210_903;
const WATER: [[f64; 3]; 3] = [
    [0.00000, 0.00000, 0.12008],
    [0.00000, 0.71604, -0.48061],
    [0.00000, -0.71604, -0.48061],
];

#[test]
#[ignore = "release-mode end-to-end RI-MP2 reference test"]
fn water_frozen_core_ri_energy_and_gradient_match_references() -> Result<()> {
    configure_one_core();
    let mut molecule = water(WATER);
    let reference = rhf(&mut molecule)?;
    let options = RiMp2Options {
        verbosity: 0,
        ..RiMp2Options::default()
    };
    let energy = reference.closed_shell_frozen_core_ri_mp2(&molecule, &options)?;
    assert!((energy.mp2.correlation_energy + 0.200_495_791_651).abs() < 2.0e-10);

    let analytic = reference.closed_shell_frozen_core_ri_mp2_gradient(
        &mut molecule,
        &options,
        &Mp2GradientOptions {
            verbosity: 0,
            ..Mp2GradientOptions::default()
        },
    )?;
    let step = 1.0e-4;
    let mut plus = WATER;
    let mut minus = WATER;
    plus[0][2] += step * ANGSTROM_PER_BOHR;
    minus[0][2] -= step * ANGSTROM_PER_BOHR;
    let finite_difference =
        (total_energy(plus, &options)? - total_energy(minus, &options)?) / (2.0 * step);
    let error = analytic.mp2_gradient.gradient[0][2] - finite_difference;
    assert!(
        error.abs() < 5.0e-8,
        "water RI-MP2 O-z gradient error is {error:.6e} Hartree/bohr"
    );
    Ok(())
}

fn total_energy(coordinates: [[f64; 3]; 3], options: &RiMp2Options) -> Result<f64> {
    let mut molecule = water(coordinates);
    let reference = rhf(&mut molecule)?;
    Ok(reference
        .closed_shell_frozen_core_ri_mp2(&molecule, options)?
        .mp2
        .total_energy)
}

fn water(coordinates: [[f64; 3]; 3]) -> Molecule {
    let xyz = format!(
        "3
water
O {:.12} {:.12} {:.12}
H {:.12} {:.12} {:.12}
H {:.12} {:.12} {:.12}
",
        coordinates[0][0],
        coordinates[0][1],
        coordinates[0][2],
        coordinates[1][0],
        coordinates[1][1],
        coordinates[1][2],
        coordinates[2][0],
        coordinates[2][1],
        coordinates[2][2]
    );
    Molecule::new(&xyz)
        .name("ri_mp2_water_reference_test")
        .charge(0)
        .multi(1)
        .basis("cc-pvdz")
}

fn rhf(molecule: &mut Molecule) -> Result<RhfResult> {
    molecule.hartree_fock_closed_shell(&RhfOptions {
        basis_representation: RhfBasisRepresentation::Spherical,
        eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
        energy_tolerance: 1.0e-12,
        density_tolerance: 1.0e-10,
        verbosity: 0,
        ..RhfOptions::default()
    })
}

fn configure_one_core() {
    for variable in [
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ] {
        std::env::set_var(variable, "1");
    }
}
