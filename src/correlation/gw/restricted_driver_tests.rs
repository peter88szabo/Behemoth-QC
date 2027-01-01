//! End-to-end G0W0 on a real molecule, against QuAcK.
//!
//! # The reference
//!
//! Water, STO-3G, G0W0@RHF, exact four-centre integrals, `eta = 0`, Newton
//! (graphical) quasiparticle solve, no frozen orbitals. Produced by QuAcK
//! using the independent QuAcK program with
//!
//! ```text
//! PyDuck.py --working_dir <dir> -b sto-3g -x water --bohr -c 0 -m 1
//! ```
//!
//! The geometry given to QuAcK is Behemoth's own internal **bohr**
//! coordinates, printed from the `Molecule` this test builds, so the
//! comparison carries no Angstrom-conversion difference. The basis file is
//! PySCF's `sto-3g.dat`, which is in the NWChem format QuAcK parses. QuAcK's
//! options were left at their defaults -- `lin = F`, `eta = 0.0`,
//! `TDA_W = F` -- except for tightening the HF threshold to `1e-10`.
//!
//! # What agreement means here
//!
//! Same algorithm, same integrals, same starting orbitals: there is nothing to
//! excuse a discrepancy, so the acceptance criterion is QuAcK's full printed
//! precision rather than a chemical tolerance. The residual is set by the two
//! codes' SCF thresholds (QuAcK `1e-10`, Behemoth `1e-12`), which leaves the
//! reference energies differing by `2.4e-8` Eh and the highest quasiparticle
//! energy by `2.3e-6` eV.
//!
//! # The two RPA correlation energies
//!
//! QuAcK prints `phRPA@G0W0@RHF correlation energy` **after** re-solving the
//! RPA on the quasiparticle energies (`RG0W0.f90`, the second `phRLR` call).
//! That is not the screening the self-energy was built from. Both are checked
//! below, because confusing them looks exactly like an error in `W`.

use super::g0w0::G0W0Options;
use super::integrals_four_centre::FourCentreGwIntegrals;
use super::quasiparticle::{QuasiparticleOptions, QuasiparticleSolver};
use super::restricted_driver::{
    closed_shell_g0w0, reference_from_restricted_hartree_fock, window_for, GwOptions,
};
use super::screening::direct_rpa_screening;
use crate::hamiltonian::hartree_fock::{RhfOptions, RhfResult};
use crate::molecule::Molecule;

const HARTREE_TO_EV: f64 = 27.211_386_245_988;

/// QuAcK's `e_GW (eV)` column, all seven orbitals.
const QUACK_QUASIPARTICLE_EV: [f64; 7] = [
    -545.374533,
    -32.849859,
    -16.872158,
    -11.714139,
    -9.180849,
    17.376962,
    20.701717,
];

/// QuAcK's `Z` column.
const QUACK_RENORMALISATION: [f64; 7] = [
    0.913777, 0.883059, 0.981013, 0.969621, 0.968877, 0.983240, 0.979871,
];

/// QuAcK's `GM@G0W0@RHF correlation energy`.
const QUACK_GALITSKII_MIGDAL: f64 = -0.091426;

/// QuAcK's `phRPA@G0W0@RHF correlation energy`, which is evaluated on the
/// quasiparticle energies rather than on the Hartree-Fock ones.
const QUACK_RPA_AT_QUASIPARTICLE: f64 = -0.051524;

fn water_reference() -> RhfResult {
    let mut molecule = Molecule::new(
        "3

O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
",
    )
    .charge(0)
    .multi(1)
    .basis("sto-3g");
    molecule
        .hartree_fock_closed_shell(&RhfOptions {
            energy_tolerance: 1.0e-12,
            density_tolerance: 1.0e-10,
            verbosity: 0,
            ..RhfOptions::default()
        })
        .expect("water/STO-3G Hartree-Fock must converge")
}

fn all_electron_options() -> GwOptions {
    GwOptions {
        frozen_core: 0,
        frozen_virtual: 0,
        screening_frozen_core: None,
        screening_frozen_virtual: None,
        virtual_cutoff: None,
        screening_virtual_cutoff: None,
        g0w0: G0W0Options {
            retain_excitation_densities: false,
            quasiparticle: QuasiparticleOptions {
                solver: QuasiparticleSolver::Newton,
                ..QuasiparticleOptions::default()
            },
            ..G0W0Options::default()
        },
    }
}

#[test]
fn water_sto3g_g0w0_quasiparticle_energies_match_quack() {
    let rhf = water_reference();
    let gw = closed_shell_g0w0(&rhf, &all_electron_options()).unwrap();

    assert!(
        gw.quasiparticle.converged.iter().all(|converged| *converged),
        "every orbital should converge on this system; unconverged: {:?}",
        gw.quasiparticle.unconverged()
    );

    for (orbital, expected) in QUACK_QUASIPARTICLE_EV.iter().enumerate() {
        let found = gw.quasiparticle.energies[orbital] * HARTREE_TO_EV;
        assert!(
            (found - expected).abs() < 1.0e-5,
            "orbital {}: Behemoth gives {found:.6} eV, QuAcK {expected:.6} eV",
            orbital + 1
        );
    }
    for (orbital, expected) in QUACK_RENORMALISATION.iter().enumerate() {
        let found = gw.quasiparticle.renormalisation[orbital];
        assert!(
            (found - expected).abs() < 1.0e-6,
            "orbital {}: Behemoth gives Z = {found:.6}, QuAcK {expected:.6}",
            orbital + 1
        );
    }

    assert!(
        (gw.homo() * HARTREE_TO_EV - (-9.180849)).abs() < 1.0e-5,
        "the HOMO is {} eV",
        gw.homo() * HARTREE_TO_EV
    );
    assert!(
        (gw.lumo() * HARTREE_TO_EV - 17.376962).abs() < 1.0e-5,
        "the LUMO is {} eV",
        gw.lumo() * HARTREE_TO_EV
    );
    assert!(
        (gw.gap() * HARTREE_TO_EV - 26.557811).abs() < 2.0e-5,
        "the gap is {} eV",
        gw.gap() * HARTREE_TO_EV
    );
}

#[test]
fn water_sto3g_g0w0_correlation_energies_match_quack() {
    let rhf = water_reference();
    let options = all_electron_options();
    let gw = closed_shell_g0w0(&rhf, &options).unwrap();

    assert!(
        (gw.galitskii_migdal_energy - QUACK_GALITSKII_MIGDAL).abs() < 1.0e-6,
        "the Galitskii-Migdal correlation energy is {:.9}, QuAcK reports {QUACK_GALITSKII_MIGDAL}",
        gw.galitskii_migdal_energy
    );

    // The screening that actually built the self-energy, on the Hartree-Fock
    // orbital energies. QuAcK never prints this one.
    assert!(
        (gw.rpa_correlation_energy - (-0.050_752_789_116)).abs() < 1.0e-9,
        "the RPA correlation energy of the screening is {:.12}",
        gw.rpa_correlation_energy
    );

    // The one QuAcK does print: the RPA re-solved on the quasiparticle
    // energies. Reproducing it is what proves the difference above is a
    // difference of definition rather than an error in `W`.
    let reference = reference_from_restricted_hartree_fock(&rhf).unwrap();
    let window = window_for(&rhf, &options).unwrap();
    let eris = rhf
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .expect("the conventional SCF retains packed AO integrals");
    let integrals =
        FourCentreGwIntegrals::new(eris, &reference, [window.clone(), window.clone()]).unwrap();
    let rescreened = direct_rpa_screening(
        &integrals,
        &gw.quasiparticle.energies,
        &window,
        0,
        &options.g0w0.screening,
    )
    .unwrap();
    assert!(
        (rescreened.correlation_energy - QUACK_RPA_AT_QUASIPARTICLE).abs() < 1.0e-6,
        "re-solved on the quasiparticle energies the RPA correlation energy is {:.12}, QuAcK \
         reports {QUACK_RPA_AT_QUASIPARTICLE}",
        rescreened.correlation_energy
    );
}

/// Full-precision regression on Behemoth's own numbers.
///
/// The QuAcK comparison above is limited to the six digits QuAcK prints. This
/// one pins the remaining digits, so a change that shifts the answer by a
/// micro-electronvolt is still caught.
#[test]
fn water_sto3g_g0w0_reproduces_its_own_full_precision_values() {
    let rhf = water_reference();
    // Regression reference at a fixed Newton residual (Ha). This is
    // independent of the production tolerance, which can accept a QP
    // iterate several micro-eV before the root. The test above retains
    // the external QuAcK comparison at its published print precision.
    let mut options = all_electron_options();
    options.g0w0.quasiparticle.tolerance = 1.0e-12;
    let gw = closed_shell_g0w0(&rhf, &options).unwrap();
    const EXPECTED_EV: [f64; 7] = [
        -545.374_527_543_325_3,
        -32.849_859_358_927_16,
        -16.872_158_388_598_97,
        -11.714_139_766_780_896,
        -9.180_849_759_264_586,
          17.376_962_084_742_79,
          20.701_717_057_355_875,
    ];
    for (orbital, expected) in EXPECTED_EV.iter().enumerate() {
        let found = gw.quasiparticle.energies[orbital] * HARTREE_TO_EV;
        assert!(
            (found - expected).abs() < 1.0e-9,
            "orbital {}: {found:.12} against {expected:.12}",
            orbital + 1
        );
    }
    assert!((gw.galitskii_migdal_energy - (-0.091_426_485_803)).abs() < 1.0e-10);
}

/// Freezing the oxygen core must change the answer, and must not crash.
///
/// A window that silently did nothing would pass every structural test in this
/// module, so the frozen path is exercised end to end at least once.
#[test]
fn freezing_the_core_changes_the_quasiparticle_spectrum() {
    let rhf = water_reference();
    let all_electron = closed_shell_g0w0(&rhf, &all_electron_options()).unwrap();

    let mut frozen_options = all_electron_options();
    frozen_options.frozen_core = 1;
    let frozen = closed_shell_g0w0(&rhf, &frozen_options).unwrap();

    assert_eq!(frozen.window.active_occupied_count(), 4);
    assert_eq!(
        frozen.quasiparticle.energies.len(),
        all_electron.quasiparticle.energies.len() - 1
    );
    // The HOMO is the fourth active orbital now rather than the fifth, but it
    // is the same physical orbital -- and freezing the oxygen 1s removes its
    // (small) contribution to the screening, so the energy must move.
    let moved = (frozen.homo() - all_electron.homo()).abs() * HARTREE_TO_EV;
    assert!(
        moved > 1.0e-4,
        "freezing the core left the HOMO unchanged to {moved} eV, so the window did nothing"
    );
}

// ---------------------------------------------------------------------------
// The density-fitted backend, against the exact one.
//
// Fitting enters a quasiparticle energy twice -- once through the screening,
// which shifts every `Om`, and once through `rho` -- and the two do not
// cancel. So the error has to be measured rather than bounded by argument.
// These tests measure it, and would fail if it ever grew by an order of
// magnitude, which is what a wrong auxiliary basis or a mis-indexed
// three-centre block would look like.
// ---------------------------------------------------------------------------

use super::integrals_ri::FittedGwIntegrals;
use super::restricted_driver::closed_shell_g0w0_fitted;
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::integrals::ri_jk::InCoreRiJk;

fn water_cc_pvdz() -> (Molecule, RhfResult) {
    let mut molecule = Molecule::new(
        "3

O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
",
    )
    .charge(0)
    .multi(1)
    .basis("cc-pvdz");
    let rhf = molecule
        .hartree_fock_closed_shell(&RhfOptions {
            energy_tolerance: 1.0e-12,
            density_tolerance: 1.0e-10,
            verbosity: 0,
            ..RhfOptions::default()
        })
        .expect("water/cc-pVDZ Hartree-Fock must converge");
    (molecule, rhf)
}

/// Compare the auxiliary-space projection with the explicit four-index
/// route for independently truncated G and W and a non-square mode matrix.
/// Both paths must contract the same real RI matrix elements (Hartree).
#[test]
fn fitted_pole_density_matches_chunked_transform_with_split_windows() {
    use super::integrals::GwIntegrals;
    use super::orbital_window::OrbitalWindow;
    use super::orbital_windows::GwOrbitalWindows;
    let (molecule, rhf) = water_cc_pvdz();
    let reference = reference_from_restricted_hartree_fock(&rhf).unwrap();
    let green = window_for(&rhf, &all_electron_options()).unwrap();
    let w = OrbitalWindow::new(1, 1, green.occupied_orbitals(), green.total_orbitals()).unwrap();
    let windows = GwOrbitalWindows::new(green, w).unwrap();
    let provider = InCoreRiJk::new(&molecule, "cc-pvdz-rifit", RhfBasisRepresentation::default()).unwrap();
    let fitted = FittedGwIntegrals::with_split_windows(
        &provider, &reference, [windows.clone(), windows.clone()], 1024,
    ).unwrap();
    let modes = ndarray::Array2::from_shape_fn((7, w.particle_hole_dimension()), |(m, k)| {
        ((7*m + 11*k) as f64).sin()
    });
    let projected = fitted.projected_density(&windows, &modes, 0).unwrap().unwrap();
    let explicit = super::excitation_density::excitation_density_in_chunks(
        &fitted, &windows, &modes, 0, 3,
    ).unwrap();
    assert_eq!(projected.dim(), explicit.dim());
    assert!((&projected - &explicit).iter().all(|d| d.abs() < 1e-12));
}

#[test]
fn the_fitted_backend_reproduces_the_exact_one_to_below_a_millielectronvolt() {
    let (molecule, rhf) = water_cc_pvdz();
    let options = all_electron_options();

    let exact = closed_shell_g0w0(&rhf, &options).unwrap();
    let provider = InCoreRiJk::new(
        &molecule,
        "cc-pvdz-rifit",
        RhfBasisRepresentation::default(),
    )
    .expect("the cc-pVDZ correlation-fitting basis must be available");
    let fitted = closed_shell_g0w0_fitted(&rhf, &provider, &options).unwrap();

    let homo_error = (fitted.homo() - exact.homo()).abs() * HARTREE_TO_EV;
    let lumo_error = (fitted.lumo() - exact.lumo()).abs() * HARTREE_TO_EV;
    assert!(
        homo_error < 5.0e-3,
        "the fitted HOMO differs by {homo_error:.6} eV, which is too large for a correlation \
         fitting basis"
    );
    assert!(
        lumo_error < 5.0e-3,
        "the fitted LUMO differs by {lumo_error:.6} eV"
    );
    // But it is not exact, or this test would be comparing two identical
    // calculations and proving nothing about the fitted path.
    assert!(
        homo_error > 1.0e-6,
        "the fitted and exact HOMO agree to {homo_error:.3e} eV, which means the fitted backend \
         is probably not being exercised"
    );

    assert!(
        (fitted.rpa_correlation_energy - exact.rpa_correlation_energy).abs() < 1.0e-3,
        "the fitted RPA correlation energy is {:.9} against {:.9}",
        fitted.rpa_correlation_energy,
        exact.rpa_correlation_energy
    );
    assert!(
        (fitted.galitskii_migdal_energy - exact.galitskii_migdal_energy).abs() < 1.0e-3,
        "the fitted Galitskii-Migdal energy is {:.9} against {:.9}",
        fitted.galitskii_migdal_energy,
        exact.galitskii_migdal_energy
    );
}

/// The fitted integral blocks have the shapes the exact ones do.
///
/// Cheap, and it catches a spin-offset error in the fitted backend that the
/// energy comparison above would only show as a wrong number.
#[test]
fn the_fitted_backend_returns_the_same_block_shapes_as_the_exact_one() {
    use super::integrals::GwIntegrals;
    use super::integrals_four_centre::FourCentreGwIntegrals;

    let (molecule, rhf) = water_cc_pvdz();
    let options = all_electron_options();
    let reference = reference_from_restricted_hartree_fock(&rhf).unwrap();
    let window = window_for(&rhf, &options).unwrap();
    let provider = InCoreRiJk::new(
        &molecule,
        "cc-pvdz-rifit",
        RhfBasisRepresentation::default(),
    )
    .unwrap();

    let exact = FourCentreGwIntegrals::new(
        rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap(),
        &reference,
        [window.clone(), window.clone()],
    )
    .unwrap();
    let fitted =
        FittedGwIntegrals::new(&provider, &reference, [window.clone(), window.clone()]).unwrap();

    assert_eq!(exact.backend_name(), "four-centre");
    assert_eq!(fitted.backend_name(), "density-fitted");
    assert_eq!(
        exact.occupied_virtual_pairs(0, 0).unwrap().dim(),
        fitted.occupied_virtual_pairs(0, 0).unwrap().dim()
    );
    assert_eq!(
        exact.orbital_pair_occupied_virtual(0, 0).unwrap().dim(),
        fitted.orbital_pair_occupied_virtual(0, 0).unwrap().dim()
    );
}
