//! phRPAx on water/cc-pVDZ using the QuAcK reference geometry,
//! spherical basis, all electrons (QuAcK runs 2026-10-03).
//!
//! * phRPAx@RHF singlets 9.143917 10.905571 11.757733 13.517893 14.988564 eV,
//!   triplets 8.139765 10.143634 10.240133 11.740846 13.545513 eV.
//! * Antisymmetrized RPAx-ACFD: the closed shell on a UHF reference must give
//!   the RHF energy, -0.277587733 Eh. The unrestricted route missed the
//!   spin-flip manifold and gave -0.155546710 Eh.

use super::coupling_constant_acfd::{coupling_constant_integral, AcfdKernel};
use super::drpa::{
    restricted_hartree_fock_drpa, unrestricted_hartree_fock_drpa, DirectRpaIntegrals,
    DirectRpaOptions,
};
use super::restricted_driver::GwOptions;
use super::rpa_spectrum::RpaSpectrumOptions;
use super::rpa_spectrum_drivers::restricted_hartree_fock_rpa_spectrum;
use super::screening::{ResponseKernel, ScreeningOptions};
use super::total_energy::DirectRpaRoute;
use crate::hamiltonian::hartree_fock::{
    restricted_hartree_fock, unrestricted_hartree_fock, RhfBasisRepresentation, RhfOptions,
};
use crate::molecule::Molecule;
use ndarray::array;

const HARTREE_TO_EV: f64 = 27.211_386_245_988;
const QUACK_SINGLETS: [f64; 5] = [9.143917, 10.905571, 11.757733, 13.517893, 14.988564];
const QUACK_TRIPLETS: [f64; 5] = [8.139765, 10.143634, 10.240133, 11.740846, 13.545513];
const ANTISYMMETRIZED_ACFD: f64 = -0.277587733;

fn water() -> Molecule {
    Molecule::new(
        "3
water (QuAcK reference geometry)
O 0.00000000 0.00000000 -0.06990256
H 0.00000000 0.75753241 0.51843495
H 0.00000000 -0.75753241 0.51843495
",
    )
    .charge(0)
    .multi(1)
    .basis("cc-pvdz")
}

fn scf() -> RhfOptions {
    RhfOptions {
        verbosity: 0,
        basis_representation: RhfBasisRepresentation::Spherical,
        energy_tolerance: 1.0e-12,
        density_tolerance: 1.0e-10,
        ..RhfOptions::default()
    }
}

fn all_electron() -> GwOptions {
    GwOptions {
        frozen_core: 0,
        frozen_virtual: 0,
        screening_frozen_core: None,
        screening_frozen_virtual: None,
        virtual_cutoff: None,
        screening_virtual_cutoff: None,
        g0w0: Default::default(),
    }
}

#[test]
fn the_rpax_spectrum_matches_quack() {
    let mut molecule = water();
    let rhf = restricted_hartree_fock(&mut molecule, &scf()).expect("RHF");
    let eris = rhf
        .packed_ao_electron_repulsion_integrals
        .clone()
        .expect("packed ERIs");
    let result = restricted_hartree_fock_rpa_spectrum(
        &mut molecule,
        &rhf,
        DirectRpaIntegrals::Exact(&eris),
        &all_electron(),
        &RpaSpectrumOptions {
            exchange: true,
            tamm_dancoff: false,
            singlet: true,
            triplet: true,
        },
    )
    .expect("RPAx spectrum");
    for (symbol, reference) in [('S', QUACK_SINGLETS), ('T', QUACK_TRIPLETS)] {
        let manifold = result
            .spectrum
            .manifolds
            .iter()
            .find(|manifold| manifold.symbol == symbol)
            .unwrap_or_else(|| panic!("manifold {symbol}"));
        for root in 0..5 {
            let energy = manifold.excitations[root] * HARTREE_TO_EV;
            println!(
                "  {symbol}{}: {energy:.6} (QuAcK {})",
                root + 1,
                reference[root]
            );
            assert!(
                (energy - reference[root]).abs() < 2.0e-5,
                "{symbol}{}",
                root + 1
            );
        }
    }
}

#[test]
fn antisymmetrized_rpax_acfd_on_a_closed_shell_uhf_equals_rhf() {
    let options = DirectRpaOptions {
        frozen_core: 0,
        frozen_virtual: 0,
        route: DirectRpaRoute::AdiabaticConnection,
        screening: ScreeningOptions {
            tamm_dancoff: false,
            kernel: ResponseKernel::Exchange,
        },
        acfd_kernel: AcfdKernel::Antisymmetrized,
        ..DirectRpaOptions::default()
    };
    let mut molecule = water();
    let rhf = restricted_hartree_fock(&mut molecule, &scf()).expect("RHF");
    let restricted = restricted_hartree_fock_drpa(
        &rhf,
        DirectRpaIntegrals::Exact(
            rhf.packed_ao_electron_repulsion_integrals
                .as_ref()
                .expect("ERIs"),
        ),
        &options,
    )
    .expect("RHF RPAx-ACFD");

    let mut molecule = water();
    let uhf = unrestricted_hartree_fock(&mut molecule, &scf()).expect("UHF");
    // Spherical, like the UHF itself (build_packed_eri is Cartesian).
    let eris = crate::hamiltonian::hartree_fock::build_packed_eris_for_representation(
        &mut molecule,
        RhfBasisRepresentation::Spherical,
    );
    let unrestricted =
        unrestricted_hartree_fock_drpa(&uhf, &eris, DirectRpaIntegrals::Exact(&eris), &options)
            .expect("UHF RPAx-ACFD");

    println!(
        "  RHF {:.9}, UHF {:.9} Eh (manifolds {:?})",
        restricted.correlation,
        unrestricted.correlation,
        unrestricted
            .channels
            .iter()
            .map(|channel| (channel.name, channel.correlation))
            .collect::<Vec<_>>()
    );
    assert!((restricted.correlation - ANTISYMMETRIZED_ACFD).abs() < 1.0e-8);
    assert!((unrestricted.correlation - restricted.correlation).abs() < 1.0e-8);
    assert!(unrestricted
        .channels
        .iter()
        .any(|channel| channel.name == "spin-flip"));
}

/// For a single pair, the integral of the antisymmetrized trace is
/// (sqrt(A²-B²) - A)/2 before spin weights. This checks both weights
/// independently of a molecular integral transformation.
#[test]
fn one_pair_trace_has_the_correct_spin_weights() {
    let a = array![[1.3_f64]];
    let b = array![[0.1_f64]];
    let gaps = [1.1];
    let trace = 0.5 * ((1.3_f64.powi(2) - 0.1_f64.powi(2)).sqrt() - 1.3);
    for (channel, weight) in [
        (ResponseKernel::Exchange, 0.5),
        (ResponseKernel::ExchangeTriplet, 1.5),
    ] {
        let integral = coupling_constant_integral(
            &a,
            &b,
            &gaps,
            channel,
            None,
            AcfdKernel::Antisymmetrized,
            12,
            false,
        )
        .unwrap();
        assert!(integral.is_stable());
        assert!((integral.correlation - weight * trace).abs() < 1e-12);
    }
}

/// A single Gauss point at λ = 1/2 is stable, while A+B at λ = 1 is
/// negative. The Coulomb triplet has no energy weight but must still
/// disclose this instability. No pole should be normalised in this case.
#[test]
fn a_zero_weight_triplet_reports_an_unstable_endpoint() {
    let integral = coupling_constant_integral(
        &array![[0.4]],
        &array![[-0.5]],
        &[1.0],
        ResponseKernel::ExchangeTriplet,
        None,
        AcfdKernel::Coulomb,
        1,
        false,
    )
    .unwrap();
    assert!(integral.points[0].is_stable());
    assert_eq!(integral.first_unstable_coupling(), Some(1.0));
    assert_eq!(integral.correlation, 0.0);
    assert!(!integral.is_stable());
}

#[test]
fn coulomb_exchange_response_requires_the_matching_direct_block() {
    let a = array![[1.3]];
    let b = array![[0.1]];
    let wrong = array![[0.2, 0.3]];
    for direct in [None, Some(&wrong)] {
        assert!(coupling_constant_integral(
            &a,
            &b,
            &[1.1],
            ResponseKernel::Exchange,
            direct,
            AcfdKernel::Coulomb,
            5,
            false,
        )
        .is_err());
    }
}
