//! The response environment guard must refuse a continuum and allow static
//! charges.

use crate::embedding::{LengthUnit, PointCharge, PointChargeEnvironment};
use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfOptions};
use crate::hamiltonian::tddft::types::{
    ExactResponseMode, ExactResponseOptions, ExactSpinChannel,
};
use crate::molecule::Molecule;
use crate::solvation::PolarizableContinuum;

const WATER: &str = "\
O 0.0000 0.0000 0.1173
H 0.0000 0.7572 -0.4692
H 0.0000 -0.7572 -0.4692";

fn response_options() -> ExactResponseOptions {
    ExactResponseOptions {
        response_mode: ExactResponseMode::Tda,
        spin_channel: ExactSpinChannel::Singlet,
        number_of_roots: Some(1),
        ..ExactResponseOptions::default()
    }
}

/// A response calculation refuses a polarizable continuum, and says why.
///
/// The refusal is the whole point: with the reaction field present but no
/// solvent term in the kernel, the calculation would succeed and return
/// solvent-relaxed orbitals with a vacuum response. That is the failure two of
/// the four codes surveyed actually ship, so it is checked rather than
/// trusted.
#[test]
fn a_response_calculation_refuses_a_polarizable_continuum() {
    let mut molecule = Molecule::new(WATER)
        .name("continuum_guard")
        .charge(0)
        .multi(1)
        .basis("sto-3g");
    let rhf = restricted_hartree_fock(&mut molecule, &RhfOptions::default()).unwrap();

    // A reaction field, installed the way the solvation driver installs one.
    let environment = PointChargeEnvironment::new(vec![
        PointCharge::new(-0.01, [3.0, 0.0, 0.0], LengthUnit::Bohr).unwrap(),
        PointCharge::new(-0.01, [-3.0, 0.0, 0.0], LengthUnit::Bohr).unwrap(),
    ]);
    crate::solvation::install(
        &mut molecule,
        Some(&environment),
        PolarizableContinuum {
            model: "C-PCM",
            epsilon: 78.3553,
        },
    );

    let error = crate::hamiltonian::tddft::tdhf_from_rhf(
        &mut molecule,
        &rhf,
        response_options(),
    )
    .expect_err("a response calculation in a continuum must be refused");
    let message = format!("{error:#}");
    for expected in ["C-PCM", "frozen-solvent", "response kernel"] {
        assert!(
            message.contains(expected),
            "the refusal does not mention `{expected}`: {message}"
        );
    }
}

/// Static external point charges are **not** refused.
///
/// They polarize the ground-state orbitals and then stay put, so a response
/// calculation built on those orbitals needs no extra term and is correct as
/// it stands. A guard that refused these too would break QM/MM and
/// embedded-spectrum work for no reason, so the distinction is asserted rather
/// than assumed.
#[test]
fn a_response_calculation_accepts_static_point_charges() {
    let mut molecule = Molecule::new(WATER)
        .name("static_charges_allowed")
        .charge(0)
        .multi(1)
        .basis("sto-3g");
    molecule.method.coulomb_embedding = Some(PointChargeEnvironment::new(vec![
        PointCharge::new(0.2, [6.0, 0.0, 0.0], LengthUnit::Bohr).unwrap(),
        PointCharge::new(-0.2, [-6.0, 0.0, 0.0], LengthUnit::Bohr).unwrap(),
    ]));
    // Deliberately no `polarizable_continuum` marker: these are ordinary
    // external charges.
    let rhf = restricted_hartree_fock(&mut molecule, &RhfOptions::default()).unwrap();
    assert!(rhf.converged, "the embedded reference must converge");

    let result =
        crate::hamiltonian::tddft::tdhf_from_rhf(&mut molecule, &rhf, response_options())
            .expect("static point charges must not be refused");
    assert!(
        result.excitation_energies[0] > 0.0,
        "the embedded response should produce a positive excitation energy"
    );
}
