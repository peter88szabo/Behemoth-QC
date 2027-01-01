use crate::molecule_integrals::PackedAoEri;
use ndarray::{Array2, Array4};

use super::energy::evaluate_closed_shell_mp2;
use super::{closed_shell_mp2, closed_shell_mp2_gradient, Mp2GradientOptions, Mp2Options};
use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfEriAlgorithm, RhfOptions};
use crate::integrals::ao_to_mo::transform_ao_eri_block;
use crate::molecule::Molecule;
use rayon::ThreadPoolBuilder;

#[test]
fn staged_occupied_virtual_transform_matches_direct_contraction() {
    let number_of_aos = 3usize;
    let coefficients =
        Array2::from_shape_vec((3, 3), vec![0.8, 0.6, 0.0, -0.6, 0.8, 0.0, 0.0, 0.0, 1.0]).unwrap();
    let mut ao_eris = Array4::<f64>::zeros((3, 3, 3, 3));
    for mu in 0..3 {
        for nu in 0..3 {
            for lambda in 0..3 {
                for sigma in 0..3 {
                    ao_eris[(mu, nu, lambda, sigma)] =
                        (1 + mu + 2 * nu + 3 * lambda + 5 * sigma) as f64 / 37.0;
                }
            }
        }
    }
    let packed_eris = PackedAoEri::from_tensor(&ao_eris);
    let ao_eris = packed_eris.to_tensor();
    let transformed =
        transform_ao_eri_block(&packed_eris, &coefficients, 0..1, 1..3, 0..1, 1..3).unwrap();
    for a_local in 0..2 {
        let a_mo = 1 + a_local;
        for b_local in 0..2 {
            let b_mo = 1 + b_local;
            let mut direct = 0.0;
            for mu in 0..number_of_aos {
                for nu in 0..number_of_aos {
                    for lambda in 0..number_of_aos {
                        for sigma in 0..number_of_aos {
                            direct += coefficients[(mu, 0)]
                                * coefficients[(nu, a_mo)]
                                * coefficients[(lambda, 0)]
                                * coefficients[(sigma, b_mo)]
                                * ao_eris[(mu, nu, lambda, sigma)];
                        }
                    }
                }
            }
            assert!((transformed[(0, a_local, 0, b_local)] - direct).abs() < 1.0e-13);
        }
    }
}

#[test]
fn parallel_ao_to_mo_matches_the_unchanged_one_worker_path_bitwise() {
    // Twenty-four AOs place this test above the production parallel-work
    // threshold without making the unit test memory-intensive.
    let number_of_aos = 24usize;
    let coefficients = Array2::from_shape_fn((number_of_aos, number_of_aos), |(ao, mo)| {
        let integer = (17 * ao + 11 * mo + 3) % 29;
        (integer as f64 - 14.0) / 17.0
    });
    let ao_eris = Array4::from_shape_fn(
        (number_of_aos, number_of_aos, number_of_aos, number_of_aos),
        |(mu, nu, lambda, sigma)| (1 + 3 * mu + 5 * nu + 7 * lambda + 11 * sigma) as f64 / 97.0,
    );
    let packed_eris = PackedAoEri::from_tensor(&ao_eris);

    let one_worker = ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("one-worker test pool must be constructible");
    let four_workers = ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("four-worker test pool must be constructible");

    let serial = one_worker
        .install(|| {
            transform_ao_eri_block(&packed_eris, &coefficients, 0..12, 12..24, 0..12, 12..24)
        })
        .unwrap();
    let parallel = four_workers
        .install(|| {
            transform_ao_eri_block(&packed_eris, &coefficients, 0..12, 12..24, 0..12, 12..24)
        })
        .unwrap();

    assert_eq!(serial.as_slice(), parallel.as_slice());
}

#[test]
fn one_occupied_one_virtual_case_has_only_opposite_spin_energy() {
    let occupied_virtual = Array4::from_elem((1, 1, 1, 1), 0.3);
    let components =
        evaluate_closed_shell_mp2(&occupied_virtual, &[-1.0, 0.5], 1, 0, 1.0e-12).unwrap();

    assert!((components.opposite_spin - (-0.03)).abs() < 1.0e-14);
    assert!(components.same_spin.abs() < 1.0e-14);
    assert!((components.smallest_denominator - 3.0).abs() < 1.0e-14);
    assert_eq!(components.excitation_terms, 1);
}

#[test]
fn water_sto3g_mp2_matches_reference() {
    // The geometry is shared with the existing Behemoth water examples. The
    // The fixed reference uses Behemoth's exact internal bohr geometry, so
    // this comparison does not include an Angstrom conversion difference.
    let xyz_water = "3

O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";
    let mut water = Molecule::new(xyz_water).charge(0).multi(1).basis("sto-3g");
    let rhf = water
        .hartree_fock_closed_shell(&RhfOptions::default())
        .unwrap();
    let result = closed_shell_mp2(&rhf, &Mp2Options::default()).unwrap();

    let reference_correlation = -0.034_357_439_773_511_f64;
    let reference_same_spin = -0.002_036_622_503_289_f64;
    let reference_opposite_spin = -0.032_320_817_270_222_f64;
    let reference_total = -74.992_840_012_266_754_f64;
    assert!((result.correlation_energy - reference_correlation).abs() < 2.0e-9);
    assert!((result.same_spin_correlation_energy - reference_same_spin).abs() < 2.0e-9);
    assert!((result.opposite_spin_correlation_energy - reference_opposite_spin).abs() < 2.0e-9);

    // The looser total-energy threshold includes the already measured small RHF
    // difference, while the MP2 correction itself is tested at nanohartree scale.
    assert!((result.total_energy - reference_total).abs() < 5.0e-8);
}

#[test]
fn water_sto3g_gradient_matches_total_energy_finite_difference() {
    const BOHR_TO_ANGSTROM: f64 = 0.529_177_210_903;
    const STEP_BOHR: f64 = 1.0e-4;
    const OXYGEN_Z_ANGSTROM: f64 = 0.120_08;

    fn geometry(oxygen_z: f64) -> String {
        format!(
            "3
water
O 0.00000 0.00000 {oxygen_z:.12}
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
"
        )
    }

    fn options() -> RhfOptions {
        RhfOptions {
            energy_tolerance: 1.0e-12,
            density_tolerance: 1.0e-10,
            verbosity: 0,
            ..RhfOptions::default()
        }
    }

    fn total_energy(oxygen_z: f64) -> f64 {
        let mut molecule = Molecule::new(&geometry(oxygen_z))
            .charge(0)
            .multi(1)
            .basis("sto-3g");
        let reference = molecule.hartree_fock_closed_shell(&options()).unwrap();
        closed_shell_mp2(
            &reference,
            &Mp2Options {
                verbosity: 0,
                ..Mp2Options::default()
            },
        )
        .unwrap()
        .total_energy
    }

    let mut molecule = Molecule::new(&geometry(OXYGEN_Z_ANGSTROM))
        .charge(0)
        .multi(1)
        .basis("sto-3g");
    let reference = molecule.hartree_fock_closed_shell(&options()).unwrap();
    let analytical = closed_shell_mp2_gradient(
        &mut molecule,
        &reference,
        &Mp2Options {
            verbosity: 0,
            ..Mp2Options::default()
        },
        &Mp2GradientOptions {
            verbosity: 0,
            ..Mp2GradientOptions::default()
        },
    )
    .unwrap()
    .gradient[0][2];

    let step_angstrom = STEP_BOHR * BOHR_TO_ANGSTROM;
    let numerical = (total_energy(OXYGEN_Z_ANGSTROM + step_angstrom)
        - total_energy(OXYGEN_Z_ANGSTROM - step_angstrom))
        / (2.0 * STEP_BOHR);
    assert!(
        (analytical - numerical).abs() < 2.0e-5,
        "analytical {analytical:.12e}, finite difference {numerical:.12e}"
    );
}

/// A frozen core is routed to the frozen-core gradient, not refused: the
/// refusal broke every CLI MP2 gradient once MP2 froze the core by default.
#[test]
fn analytical_gradient_with_a_frozen_core_is_the_frozen_core_gradient() {
    let geometry = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";
    let mut molecule = Molecule::new(geometry).basis("sto-3g");
    let reference = molecule
        .hartree_fock_closed_shell(&RhfOptions {
            verbosity: 0,
            ..RhfOptions::default()
        })
        .unwrap();
    let gradient_options = Mp2GradientOptions {
        verbosity: 0,
        ..Mp2GradientOptions::default()
    };
    let routed = closed_shell_mp2_gradient(
        &mut molecule,
        &reference,
        &Mp2Options {
            frozen_occupied_orbitals: 1,
            verbosity: 0,
            ..Mp2Options::default()
        },
        &gradient_options,
    )
    .unwrap();
    let direct = crate::correlation::mp2::frozen_core::closed_shell_frozen_core_mp2_gradient(
        &mut molecule,
        &reference,
        &crate::correlation::mp2::frozen_core::FrozenCoreMp2Options {
            selection: crate::correlation::mp2::frozen_core::FrozenCoreSelection::LowestOccupied(1),
            verbosity: 0,
            ..Default::default()
        },
        &gradient_options,
    )
    .unwrap()
    .mp2_gradient;
    assert_eq!(routed.mp2.total_energy, direct.mp2.total_energy);
    let difference = routed
        .gradient
        .iter()
        .zip(&direct.gradient)
        .flat_map(|(a, b)| (0..3).map(move |k| (a[k] - b[k]).abs()))
        .fold(0.0_f64, f64::max);
    assert!(difference < 1e-12, "routed and direct frozen-core gradients differ by {difference}");
}

#[test]
#[ignore = "cc-pVDZ external-reference regression; run this test in release mode"]
fn water_cc_pvdz_gradient_matches_conventional_all_electron_reference() {
    let geometry = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";
    let references = [
        (
            RhfBasisRepresentation::Cartesian,
            -76.232_910_909_616_89_f64,
            [
                [0.0, 0.0, -0.036_262_975_426_988_31],
                [0.0, -0.029_846_527_928_143_46, 0.018_131_487_713_492_82],
                [0.0, 0.029_846_527_928_143_02, 0.018_131_487_713_494_60],
            ],
        ),
        (
            RhfBasisRepresentation::Spherical,
            -76.228_924_880_198_42_f64,
            [
                [0.0, 0.0, -0.036_419_309_422_845_55],
                [0.0, -0.030_473_889_933_953_83, 0.018_209_654_711_425_44],
                [0.0, 0.030_473_889_933_953_83, 0.018_209_654_711_422_77],
            ],
        ),
    ];

    for (representation, expected_energy, expected_gradient) in references {
        let mut molecule = Molecule::new(geometry).basis("cc-pvdz");
        let rhf_options = RhfOptions {
            basis_representation: representation,
            eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
            energy_tolerance: 1.0e-12,
            density_tolerance: 1.0e-10,
            verbosity: 0,
            ..RhfOptions::default()
        };
        let reference = molecule.hartree_fock_closed_shell(&rhf_options).unwrap();
        let result = closed_shell_mp2_gradient(
            &mut molecule,
            &reference,
            &Mp2Options {
                verbosity: 0,
                ..Mp2Options::default()
            },
            &Mp2GradientOptions {
                verbosity: 0,
                ..Mp2GradientOptions::default()
            },
        )
        .unwrap();

        assert!((result.mp2.total_energy - expected_energy).abs() < 2.0e-8);
        for atom in 0..3 {
            for axis in 0..3 {
                assert!(
                    (result.gradient[atom][axis] - expected_gradient[atom][axis]).abs() < 3.0e-7,
                    "{representation:?} atom {atom} axis {axis}: got {:.12e}, expected {:.12e}",
                    result.gradient[atom][axis],
                    expected_gradient[atom][axis]
                );
            }
        }
    }
}
