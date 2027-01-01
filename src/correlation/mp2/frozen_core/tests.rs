use ndarray::{Array2, Array4};

use super::energy::evaluate_frozen_core_mp2;
use super::{FrozenCoreMp2Options, FrozenCoreOrbitalSpaces, FrozenCoreSelection};
use crate::correlation::mp2::{closed_shell_mp2, Mp2Options};
use crate::hamiltonian::hartree_fock::RhfOptions;
use crate::integrals::ao_to_mo::transform_ao_eri_block;
use crate::molecule::Molecule;
use crate::molecule_integrals::PackedAoEri;

#[test]
fn explicit_orbital_indices_use_the_correct_absolute_energy_labels() {
    let spaces = FrozenCoreOrbitalSpaces::from_selection(
        &FrozenCoreSelection::OccupiedMoIndices(vec![1]),
        3,
        5,
    )
    .unwrap();
    let eris = Array4::from_shape_fn((2, 2, 2, 2), |(i, a, j, b)| {
        (3 + 5 * i + 7 * a + 11 * j + 13 * b) as f64 / 97.0
    });
    let energies = [-1.7, -1.1, -0.6, 0.2, 0.9];
    let result = evaluate_frozen_core_mp2(&eris, &energies, &spaces, 1.0e-12).unwrap();

    let mut opposite_spin = 0.0;
    let mut same_spin = 0.0;
    for (i_local, &i) in spaces.active_occupied().iter().enumerate() {
        for (j_local, &j) in spaces.active_occupied().iter().enumerate() {
            for (a_local, &a) in spaces.active_virtual().iter().enumerate() {
                for (b_local, &b) in spaces.active_virtual().iter().enumerate() {
                    let denominator = energies[i] + energies[j] - energies[a] - energies[b];
                    let coulomb = eris[(i_local, a_local, j_local, b_local)];
                    let exchange = eris[(i_local, b_local, j_local, a_local)];
                    opposite_spin += coulomb * coulomb / denominator;
                    same_spin += coulomb * (coulomb - exchange) / denominator;
                }
            }
        }
    }
    assert!((result.opposite_spin - opposite_spin).abs() < 1.0e-14);
    assert!((result.same_spin - same_spin).abs() < 1.0e-14);
    assert_eq!(result.excitation_terms, 16);
}

#[test]
fn compact_noncontiguous_coefficients_reproduce_a_direct_selected_block() {
    let coefficients =
        Array2::from_shape_fn((4, 5), |(ao, mo)| (1 + 3 * ao + 7 * mo) as f64 / 29.0);
    let ao_eris = Array4::from_shape_fn((4, 4, 4, 4), |(mu, nu, la, si)| {
        (1 + 2 * mu + 3 * nu + 5 * la + 7 * si) as f64 / 101.0
    });
    let packed = PackedAoEri::from_tensor(&ao_eris);
    let spaces =
        FrozenCoreOrbitalSpaces::from_selection(&FrozenCoreSelection::LowestOccupied(1), 3, 5)
            .unwrap();
    let direct = transform_ao_eri_block(&packed, &coefficients, 1..3, 3..5, 1..3, 3..5).unwrap();
    let compact = spaces.compact_active_coefficients(&coefficients).unwrap();
    let transformed = transform_ao_eri_block(&packed, &compact, 0..2, 2..4, 0..2, 2..4).unwrap();
    assert_eq!(direct.as_slice(), transformed.as_slice());
}

#[test]
fn empty_frozen_selection_delegates_to_the_legacy_all_electron_path() {
    let geometry = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";
    let mut water = Molecule::new(geometry).basis("sto-3g");
    let rhf = water
        .hartree_fock_closed_shell(&RhfOptions {
            verbosity: 0,
            ..RhfOptions::default()
        })
        .unwrap();
    let legacy = closed_shell_mp2(
        &rhf,
        &Mp2Options {
            verbosity: 0,
            ..Mp2Options::default()
        },
    )
    .unwrap();
    let frozen = rhf
        .closed_shell_frozen_core_mp2(&FrozenCoreMp2Options {
            verbosity: 0,
            ..FrozenCoreMp2Options::default()
        })
        .unwrap();
    assert_eq!(frozen.mp2.correlation_energy, legacy.correlation_energy);
    assert_eq!(frozen.mp2.total_energy, legacy.total_energy);
    assert!(frozen.orbital_spaces.is_all_electron());
}

#[test]
fn conventional_lowest_core_and_explicit_core_selection_agree() {
    let geometry = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";
    let mut water = Molecule::new(geometry).basis("sto-3g");
    let rhf = water
        .hartree_fock_closed_shell(&RhfOptions {
            verbosity: 0,
            ..RhfOptions::default()
        })
        .unwrap();
    let lowest = rhf
        .closed_shell_frozen_core_mp2(&FrozenCoreMp2Options {
            selection: FrozenCoreSelection::LowestOccupied(1),
            verbosity: 0,
            ..FrozenCoreMp2Options::default()
        })
        .unwrap();
    let explicit = rhf
        .closed_shell_frozen_core_mp2(&FrozenCoreMp2Options {
            selection: FrozenCoreSelection::OccupiedMoIndices(vec![0]),
            verbosity: 0,
            ..FrozenCoreMp2Options::default()
        })
        .unwrap();
    assert_eq!(
        lowest.mp2.correlation_energy,
        explicit.mp2.correlation_energy
    );
    assert_eq!(lowest.mp2.total_energy, explicit.mp2.total_energy);
    assert_eq!(lowest.orbital_spaces.frozen_occupied(), &[0]);
}

#[test]
fn explicit_noncontiguous_core_selection_uses_the_compact_transform_path() {
    let geometry = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";
    let mut water = Molecule::new(geometry).basis("sto-3g");
    let rhf = water
        .hartree_fock_closed_shell(&RhfOptions {
            verbosity: 0,
            ..RhfOptions::default()
        })
        .unwrap();
    let result = rhf
        .closed_shell_frozen_core_mp2(&FrozenCoreMp2Options {
            selection: FrozenCoreSelection::OccupiedMoIndices(vec![0, 2]),
            verbosity: 0,
            ..FrozenCoreMp2Options::default()
        })
        .unwrap();
    assert_eq!(result.orbital_spaces.frozen_occupied(), &[0, 2]);
    assert_eq!(result.orbital_spaces.active_occupied(), &[1, 3, 4]);
    assert_eq!(result.mp2.frozen_occupied_orbitals, 2);
    assert_eq!(result.mp2.correlated_occupied_orbitals, 3);
    assert!(result.mp2.correlation_energy.is_finite());
}
