//! Direct-RPA total energies.
//!
//! # The test that validates the assembly
//!
//! For a Hartree-Fock reference the exchange-only reference energy *is* the
//! SCF total energy. Every factor in
//! [`super::total_energy`] --- the halves on the Coulomb and exchange traces,
//! the quarter hidden in `-K/2`, the spin handling --- has to be right for
//! that identity to hold, and none of them can compensate for another. It is
//! a complete check of the assembly, and it is cheap.
//!
//! The Kohn-Sham case has no such identity, which is exactly why it is the one
//! that goes wrong: the tests below pin down that `E_EXX` is *deliberately*
//! different from the Kohn-Sham total energy, and by how much.

use super::drpa::{
    restricted_hartree_fock_drpa, restricted_kohn_sham_drpa, unrestricted_hartree_fock_drpa,
    DirectRpaIntegrals, DirectRpaOptions,
};
use super::total_energy::{
    check_hartree_fock_consistency, restricted_kohn_sham_reference_energy, DirectRpaRoute,
};
use crate::correlation::dft::functionals::LibxcGgaPair;
use crate::correlation::dft::{
    restricted_kohn_sham_gga, DftTwoElectronMode, RksOptions, RksResult,
};
use crate::hamiltonian::hartree_fock::{
    unrestricted_hartree_fock, RhfBasisRepresentation, RhfOptions, RhfResult, UhfResult,
};
use crate::integrals::ri_jk::InCoreRiJk;
use crate::molecule::Molecule;
use crate::molecule_integrals::PackedAoEri;

fn scf_options() -> RhfOptions {
    RhfOptions {
        energy_tolerance: 1.0e-12,
        density_tolerance: 1.0e-10,
        verbosity: 0,
        ..RhfOptions::default()
    }
}

fn water(basis: &str, charge: isize, multiplicity: usize) -> Molecule {
    Molecule::new(
        "3

O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
",
    )
    .charge(charge)
    .multi(multiplicity)
    .basis(basis)
}

fn rhf(basis: &str) -> (Molecule, RhfResult) {
    let mut molecule = water(basis, 0, 1);
    let result = molecule
        .hartree_fock_closed_shell(&scf_options())
        .expect("water Hartree-Fock must converge");
    (molecule, result)
}

/// The identity that validates every factor in the assembly.
#[test]
fn the_exchange_only_reference_energy_reproduces_the_hartree_fock_total_energy() {
    for basis in ["sto-3g", "cc-pvdz"] {
        let (_, result) = rhf(basis);
        let reference =
            super::total_energy::restricted_hartree_fock_reference_energy(&result).unwrap();
        check_hartree_fock_consistency(&reference, result.total_energy, 1.0e-9).unwrap_or_else(
            |error| panic!("{basis}: {error}"),
        );
        // And the breakdown is individually sensible, so that two errors
        // cannot cancel into a correct total.
        assert!(reference.one_electron < 0.0, "{basis}: one-electron energy");
        assert!(reference.coulomb > 0.0, "{basis}: Coulomb energy");
        assert!(reference.exchange < 0.0, "{basis}: exchange energy");
        assert!(reference.nuclear_repulsion > 0.0, "{basis}: nuclear repulsion");
    }
}

/// The same for an open shell, where the exchange factor differs.
#[test]
fn the_unrestricted_reference_energy_reproduces_the_unrestricted_scf_energy() {
    let mut molecule = water("sto-3g", 1, 2);
    let result: UhfResult =
        unrestricted_hartree_fock(&mut molecule, &scf_options()).expect("UHF must converge");
    let eris: PackedAoEri = molecule.build_packed_eri();
    let reference =
        super::total_energy::unrestricted_hartree_fock_reference_energy(&result, &eris).unwrap();
    check_hartree_fock_consistency(&reference, result.total_energy, 1.0e-9).unwrap();
}

/// A Kohn-Sham exchange-only reference is **not** the Kohn-Sham total energy.
///
/// This is the trap the whole module exists to avoid, so it is asserted rather
/// than left to a comment: the two differ by
/// `E_x^exact - E_xc^DFA`, which is hundreds of millihartree.
#[test]
fn the_kohn_sham_reference_energy_is_deliberately_not_the_kohn_sham_total_energy() {
    let mut molecule = water("sto-3g", 0, 1);
    let options = RksOptions {
        two_electron_mode: DftTwoElectronMode::Exact,
        energy_tolerance: 1.0e-11,
        density_tolerance: 1.0e-9,
        verbosity: 0,
        ..RksOptions::default()
    };
    let result: RksResult = restricted_kohn_sham_gga(
        &mut molecule,
        &options,
        LibxcGgaPair::new("GGA_X_PBE", "GGA_C_PBE").unwrap(),
        "PBE",
    )
    .expect("water PBE must converge");

    let reference = restricted_kohn_sham_reference_energy(&result).unwrap();
    let difference = reference.total() - result.total_energy;
    assert!(
        difference.abs() > 0.05,
        "the exchange-only reference is {:.9} Eh and the Kohn-Sham total energy {:.9} Eh; a \
         difference of only {difference:.9} Eh suggests exact exchange was not substituted",
        reference.total(),
        result.total_energy
    );
    // Exact exchange is less negative than PBE's exchange-correlation, so the
    // exchange-only reference sits above the Kohn-Sham energy.
    assert!(
        difference > 0.0,
        "the exchange-only reference should lie above the Kohn-Sham total energy, got \
         {difference:.9} Eh"
    );
}

/// The two routes to the correlation energy give the same total energy.
#[test]
fn the_plasmon_and_adiabatic_connection_routes_agree() {
    let (molecule, result) = rhf("cc-pvdz");
    let provider = InCoreRiJk::new(
        &molecule,
        "cc-pvdz-rifit",
        RhfBasisRepresentation::default(),
    )
    .expect("the correlation-fitting basis must be available");

    let plasmon = restricted_hartree_fock_drpa(
        &result,
        DirectRpaIntegrals::Fitted(&provider),
        &DirectRpaOptions {
            route: DirectRpaRoute::Plasmon,
            ..DirectRpaOptions::default()
        },
    )
    .unwrap();
    let acfd = restricted_hartree_fock_drpa(
        &result,
        DirectRpaIntegrals::Fitted(&provider),
        &DirectRpaOptions {
            route: DirectRpaRoute::AdiabaticConnection,
            quadrature: super::imaginary_quadrature::ImaginaryQuadratureOptions {
                points: 128,
                scale: 1.0,
            },
            ..DirectRpaOptions::default()
        },
    )
    .unwrap();

    assert!(
        (plasmon.correlation - acfd.correlation).abs() < 1.0e-4,
        "the plasmon formula gives {:.9} Eh and the adiabatic connection {:.9} Eh",
        plasmon.correlation,
        acfd.correlation
    );
    assert!(
        (plasmon.total() - acfd.total()).abs() < 1.0e-4,
        "the total energies differ: {:.9} against {:.9}",
        plasmon.total(),
        acfd.total()
    );
    // Both must actually correlate.
    assert!(plasmon.correlation < -0.1, "dRPA correlation is too small");
    // For a Hartree-Fock reference no exchange substitution happens.
    assert!(plasmon.exchange_substitution().abs() < 1.0e-9);
}

/// Exact and fitted integrals agree on the plasmon route.
#[test]
fn exact_and_fitted_integrals_give_the_same_total_energy_to_the_fitting_error() {
    let (molecule, result) = rhf("cc-pvdz");
    let provider = InCoreRiJk::new(
        &molecule,
        "cc-pvdz-rifit",
        RhfBasisRepresentation::default(),
    )
    .unwrap();
    let options = DirectRpaOptions {
        route: DirectRpaRoute::Plasmon,
        ..DirectRpaOptions::default()
    };
    let eris = result
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .unwrap();

    let exact =
        restricted_hartree_fock_drpa(&result, DirectRpaIntegrals::Exact(eris), &options).unwrap();
    let fitted =
        restricted_hartree_fock_drpa(&result, DirectRpaIntegrals::Fitted(&provider), &options)
            .unwrap();

    let difference = (exact.correlation - fitted.correlation).abs();
    assert!(
        difference < 5.0e-4,
        "the fitting error in the dRPA correlation energy is {difference:.3e} Eh"
    );
    assert!(
        difference > 1.0e-8,
        "exact and fitted agree to {difference:.3e} Eh, so the fitted path is probably not \
         being exercised"
    );
}

/// The adiabatic-connection route refuses exact integrals rather than
/// silently falling back.
#[test]
fn the_adiabatic_connection_route_refuses_four_centre_integrals() {
    let (_, result) = rhf("sto-3g");
    let eris = result
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .unwrap();
    let message = restricted_hartree_fock_drpa(
        &result,
        DirectRpaIntegrals::Exact(eris),
        &DirectRpaOptions {
            route: DirectRpaRoute::AdiabaticConnection,
            ..DirectRpaOptions::default()
        },
    )
    .err()
    .expect("ACFD needs the three-index tensor")
    .to_string();
    assert!(
        message.contains("three-index"),
        "the refusal should say what is missing, got: {message}"
    );
}

/// A Kohn-Sham reference produces a total energy built on exact exchange.
#[test]
fn a_kohn_sham_reference_gives_a_total_energy_built_on_exact_exchange() {
    let mut molecule = water("cc-pvdz", 0, 1);
    let options = RksOptions {
        two_electron_mode: DftTwoElectronMode::Exact,
        energy_tolerance: 1.0e-11,
        density_tolerance: 1.0e-9,
        verbosity: 0,
        ..RksOptions::default()
    };
    let result = restricted_kohn_sham_gga(
        &mut molecule,
        &options,
        LibxcGgaPair::new("GGA_X_PBE", "GGA_C_PBE").unwrap(),
        "PBE",
    )
    .unwrap();
    // The fitting domain must be built in the *reference's* AO representation.
    // Kohn-Sham defaults to spherical harmonics and Hartree-Fock to Cartesian,
    // so water/cc-pVDZ has 24 basis functions in one and 25 in the other;
    // taking the default here instead of `result.basis_representation` gives a
    // provider that does not match the orbitals it will be contracted with.
    let provider = InCoreRiJk::new(&molecule, "cc-pvdz-rifit", result.basis_representation)
        .unwrap();

    let energy = restricted_kohn_sham_drpa(
        &result,
        DirectRpaIntegrals::Fitted(&provider),
        &DirectRpaOptions::default(),
    )
    .unwrap();

    assert!(
        energy.exchange_substitution().abs() > 0.05,
        "no exchange substitution happened: {:.9} Eh",
        energy.exchange_substitution()
    );
    assert!(energy.correlation < -0.1);
    // RPA@PBE should lie below the Hartree-Fock energy of the same system.
    let (_, hartree_fock) = rhf("cc-pvdz");
    assert!(
        energy.total() < hartree_fock.total_energy,
        "RPA@PBE gives {:.9} Eh, which is not below the Hartree-Fock {:.9} Eh",
        energy.total(),
        hartree_fock.total_energy
    );
}
