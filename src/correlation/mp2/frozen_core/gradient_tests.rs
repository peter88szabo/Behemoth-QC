use super::{closed_shell_frozen_core_mp2_gradient, FrozenCoreMp2Options, FrozenCoreSelection};
use crate::correlation::mp2::{closed_shell_mp2_gradient, Mp2GradientOptions, Mp2Options};
use crate::hamiltonian::hartree_fock::RhfOptions;
use crate::molecule::Molecule;

const WATER: &str = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";

fn tight_rhf_options() -> RhfOptions {
    RhfOptions {
        energy_tolerance: 1.0e-12,
        density_tolerance: 1.0e-10,
        verbosity: 0,
        ..RhfOptions::default()
    }
}

fn one_frozen_core() -> FrozenCoreMp2Options {
    FrozenCoreMp2Options {
        selection: FrozenCoreSelection::LowestOccupied(1),
        verbosity: 0,
        ..FrozenCoreMp2Options::default()
    }
}

#[test]
fn empty_selection_is_the_exact_all_electron_gradient_fallback() {
    let mut molecule = Molecule::new(WATER).basis("sto-3g");
    let reference = molecule
        .hartree_fock_closed_shell(&tight_rhf_options())
        .unwrap();
    let gradient_options = Mp2GradientOptions {
        verbosity: 0,
        ..Mp2GradientOptions::default()
    };
    let legacy = closed_shell_mp2_gradient(
        &mut molecule,
        &reference,
        &Mp2Options {
            verbosity: 0,
            ..Mp2Options::default()
        },
        &gradient_options,
    )
    .unwrap();
    let fallback = closed_shell_frozen_core_mp2_gradient(
        &mut molecule,
        &reference,
        &FrozenCoreMp2Options {
            verbosity: 0,
            ..FrozenCoreMp2Options::default()
        },
        &gradient_options,
    )
    .unwrap();

    assert_eq!(
        fallback.mp2_gradient.mp2.total_energy,
        legacy.mp2.total_energy
    );
    assert_eq!(fallback.mp2_gradient.gradient, legacy.gradient);
    assert_eq!(fallback.core_active_density_norm, 0.0);
}

#[test]
fn water_sto3g_frozen_core_gradient_matches_its_energy_finite_difference() {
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

    fn total_energy(oxygen_z: f64) -> f64 {
        let mut molecule = Molecule::new(&geometry(oxygen_z)).basis("sto-3g");
        let reference = molecule
            .hartree_fock_closed_shell(&tight_rhf_options())
            .unwrap();
        reference
            .closed_shell_frozen_core_mp2(&one_frozen_core())
            .unwrap()
            .mp2
            .total_energy
    }

    let mut molecule = Molecule::new(&geometry(OXYGEN_Z_ANGSTROM)).basis("sto-3g");
    let reference = molecule
        .hartree_fock_closed_shell(&tight_rhf_options())
        .unwrap();
    let analytical = closed_shell_frozen_core_mp2_gradient(
        &mut molecule,
        &reference,
        &one_frozen_core(),
        &Mp2GradientOptions {
            verbosity: 0,
            ..Mp2GradientOptions::default()
        },
    )
    .unwrap();

    let step_angstrom = STEP_BOHR * BOHR_TO_ANGSTROM;
    let numerical = (total_energy(OXYGEN_Z_ANGSTROM + step_angstrom)
        - total_energy(OXYGEN_Z_ANGSTROM - step_angstrom))
        / (2.0 * STEP_BOHR);
    let gradient = analytical.mp2_gradient.gradient[0][2];
    assert!(
        (gradient - numerical).abs() < 2.0e-5,
        "frozen-core analytical {gradient:.12e}, finite difference {numerical:.12e}"
    );
    assert!(
        analytical.core_active_density_norm > 1.0e-10,
        "the required core-active density block must not vanish"
    );
}
