use super::{closed_shell_frozen_core_mp2_gradient, FrozenCoreMp2Options, FrozenCoreSelection};
use crate::correlation::mp2::Mp2GradientOptions;
use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfEriAlgorithm, RhfOptions};
use crate::molecule::Molecule;

/// Independent conventional frozen-core reference.
///
/// Run explicitly in release mode because cc-pVDZ derivative ERIs are too
/// expensive for the ordinary debug test suite.
#[test]
#[ignore = "cc-pVDZ frozen-core external-reference regression; run in release mode"]
fn water_cc_pvdz_spherical_gradient_matches_reference() {
    let geometry = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";
    let expected_energy = -76.226_538_269_862_02_f64;
    let expected_gradient = [
        [0.0, 0.0, -0.037_204_688_031_650_78],
        [0.0, -0.030_925_067_302_403_52, 0.018_602_344_015_824_06],
        [0.0, 0.030_925_067_302_403_52, 0.018_602_344_015_825_83],
    ];

    let mut molecule = Molecule::new(geometry).basis("cc-pvdz");
    let reference = molecule
        .hartree_fock_closed_shell(&RhfOptions {
            basis_representation: RhfBasisRepresentation::Spherical,
            eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
            energy_tolerance: 1.0e-12,
            density_tolerance: 1.0e-10,
            verbosity: 0,
            ..RhfOptions::default()
        })
        .unwrap();
    let result = closed_shell_frozen_core_mp2_gradient(
        &mut molecule,
        &reference,
        &FrozenCoreMp2Options {
            selection: FrozenCoreSelection::LowestOccupied(1),
            verbosity: 0,
            ..FrozenCoreMp2Options::default()
        },
        &Mp2GradientOptions {
            verbosity: 0,
            ..Mp2GradientOptions::default()
        },
    )
    .unwrap();

    assert!((result.mp2_gradient.mp2.total_energy - expected_energy).abs() < 2.0e-8);
    for atom in 0..3 {
        for axis in 0..3 {
            let error = result.mp2_gradient.gradient[atom][axis] - expected_gradient[atom][axis];
            assert!(
                error.abs() < 3.0e-7,
                "atom {atom} axis {axis}: error {error:.12e} Hartree/bohr"
            );
        }
    }
}
