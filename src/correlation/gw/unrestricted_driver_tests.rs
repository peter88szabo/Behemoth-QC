//! End-to-end open-shell GW, against QuAcK's `UG0W0`.
//!
//! # The reference
//!
//! H2O+ (charge +1, doublet), STO-3G, G0W0@UHF, exact four-centre integrals,
//! `eta = 0`, Newton solve, no frozen orbitals. QuAcK run as
//!
//! ```text
//! PyDuck.py --working_dir <dir> -b sto-3g -x water --bohr -c 1 -m 2
//! ```
//!
//! with `UHF = T` and `G0W0 = T` in `input/methods`, the HF threshold
//! tightened to `1e-10`, and the geometry given as Behemoth's own internal
//! bohr coordinates so no unit conversion enters the comparison.
//!
//! # Orbitals are matched by energy, not by index
//!
//! Behemoth's unrestricted Hartree-Fock returns the alpha orbital energies
//! **not in ascending order** for this system: the fourth and fifth are
//! swapped relative to QuAcK's. Both codes find the same set of eigenvalues
//! and the same determinant -- all five are occupied, so the swap changes
//! nothing physical, and the GW machinery is indifferent to ordering within
//! the occupied block.
//!
//! The tests therefore compare sorted spectra. Comparing index by index would
//! fail on a difference that is not an error, and asserting Behemoth's current
//! order would freeze an incidental property of its SCF into a GW test.

use super::g0w0::G0W0Options;
use super::quasiparticle::{QuasiparticleOptions, QuasiparticleSolver};
use super::restricted_driver::GwOptions;
use super::unrestricted_driver::open_shell_g0w0;
use crate::hamiltonian::hartree_fock::{unrestricted_hartree_fock, RhfOptions, UhfResult};
use crate::molecule::Molecule;
use crate::molecule_integrals::PackedAoEri;

const HARTREE_TO_EV: f64 = 27.211_386_245_988;

/// QuAcK's `e_GW (eV)` column, spin up, ascending.
const QUACK_ALPHA_EV: [f64; 7] = [
    -567.394019,
    -50.588126,
    -32.631270,
    -28.866362,
    -28.382859,
    2.971483,
    5.841001,
];

/// QuAcK's `e_GW (eV)` column, spin down, ascending.
const QUACK_BETA_EV: [f64; 7] = [
    -566.574320,
    -47.477589,
    -31.658982,
    -26.868646,
    -7.678806,
    3.781618,
    6.351379,
];

/// QuAcK's `Z` columns, ordered to match the sorted energies above.
const QUACK_ALPHA_Z: [f64; 7] = [
    0.916972, 0.836314, 0.978293, 0.965300, 0.968487, 0.987061, 0.984184,
];
const QUACK_BETA_Z: [f64; 7] = [
    0.917406, 0.955442, 0.980823, 0.969667, 0.968739, 0.984215, 0.981727,
];

const QUACK_GALITSKII_MIGDAL: f64 = -0.082574;

fn water_cation_reference() -> (UhfResult, PackedAoEri) {
    let mut molecule = Molecule::new(
        "3

O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
",
    )
    .charge(1)
    .multi(2)
    .basis("sto-3g");
    let uhf = unrestricted_hartree_fock(
        &mut molecule,
        &RhfOptions {
            energy_tolerance: 1.0e-12,
            density_tolerance: 1.0e-10,
            verbosity: 0,
            ..RhfOptions::default()
        },
    )
    .expect("H2O+ /STO-3G unrestricted Hartree-Fock must converge");
    let eris = molecule.build_packed_eri();
    (uhf, eris)
}

fn options() -> GwOptions {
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

/// Sorted quasiparticle energies in electronvolts, with their weights carried
/// along so the two stay paired.
fn sorted_spectrum(
    energies: &[f64],
    weights: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let mut paired: Vec<(f64, f64)> = energies
        .iter()
        .zip(weights)
        .map(|(energy, weight)| (energy * HARTREE_TO_EV, *weight))
        .collect();
    paired.sort_by(|left, right| left.0.partial_cmp(&right.0).unwrap());
    (
        paired.iter().map(|pair| pair.0).collect(),
        paired.iter().map(|pair| pair.1).collect(),
    )
}

#[test]
fn water_cation_sto3g_open_shell_g0w0_matches_quack() {
    let (uhf, eris) = water_cation_reference();
    assert!(
        (uhf.total_energy - (-74.642_905_623_2)).abs() < 1.0e-8,
        "the UHF reference is {:.12}, QuAcK gives -74.6429056232",
        uhf.total_energy
    );
    assert_eq!((uhf.alpha_electrons, uhf.beta_electrons), (5, 4));

    let gw = open_shell_g0w0(&uhf, &eris, &options()).unwrap();
    assert!(
        gw.quasiparticle
            .iter()
            .all(|channel| channel.converged.iter().all(|converged| *converged)),
        "every orbital of both channels should converge"
    );

    for (spin, (expected_energies, expected_weights)) in
        [(QUACK_ALPHA_EV, QUACK_ALPHA_Z), (QUACK_BETA_EV, QUACK_BETA_Z)]
            .into_iter()
            .enumerate()
    {
        let (energies, weights) = sorted_spectrum(
            &gw.quasiparticle[spin].energies,
            &gw.quasiparticle[spin].renormalisation,
        );
        for (orbital, expected) in expected_energies.iter().enumerate() {
            assert!(
                (energies[orbital] - expected).abs() < 1.0e-5,
                "spin {spin} orbital {}: Behemoth gives {:.6} eV, QuAcK {expected:.6} eV",
                orbital + 1,
                energies[orbital]
            );
        }
        for (orbital, expected) in expected_weights.iter().enumerate() {
            assert!(
                (weights[orbital] - expected).abs() < 1.0e-6,
                "spin {spin} orbital {}: Z = {:.6}, QuAcK {expected:.6}",
                orbital + 1,
                weights[orbital]
            );
        }
    }

    assert!(
        (gw.galitskii_migdal_energy - QUACK_GALITSKII_MIGDAL).abs() < 1.0e-6,
        "the Galitskii-Migdal correlation energy is {:.9}, QuAcK reports \
         {QUACK_GALITSKII_MIGDAL}",
        gw.galitskii_migdal_energy
    );
}

/// The frontier orbitals, and which channel they come from.
///
/// For this cation both sit in the beta channel -- the LUMO being the orbital
/// the removed electron vacated. Taking the HOMO and LUMO from one channel by
/// construction would still give the right answer here, so the test asserts
/// the channel explicitly rather than only the energies.
#[test]
fn the_water_cation_frontier_orbitals_match_quack_and_lie_in_the_beta_channel() {
    let (uhf, eris) = water_cation_reference();
    let gw = open_shell_g0w0(&uhf, &eris, &options()).unwrap();

    let (homo_spin, homo) = gw.highest_occupied();
    let (lumo_spin, lumo) = gw.lowest_unoccupied();
    assert_eq!(homo_spin, 1, "the HOMO should be a beta orbital");
    assert_eq!(lumo_spin, 1, "the LUMO should be a beta orbital");
    assert!(
        (homo * HARTREE_TO_EV - (-26.868_646)).abs() < 1.0e-5,
        "the HOMO is {:.6} eV, QuAcK gives -26.868646",
        homo * HARTREE_TO_EV
    );
    assert!(
        (lumo * HARTREE_TO_EV - (-7.678_806)).abs() < 1.0e-5,
        "the LUMO is {:.6} eV, QuAcK gives -7.678806",
        lumo * HARTREE_TO_EV
    );
    assert!(
        (gw.gap() * HARTREE_TO_EV - 19.189_839).abs() < 2.0e-5,
        "the gap is {:.6} eV, QuAcK gives 19.189839",
        gw.gap() * HARTREE_TO_EV
    );
    // A cation binds its extra electron, so the affinity is positive.
    assert!(gw.electron_affinity() > 0.0);
}

/// The spectral scan must not disturb a well-behaved open-shell spectrum.
#[test]
fn the_spectral_scan_reproduces_the_newton_answer_on_the_water_cation() {
    let (uhf, eris) = water_cation_reference();
    let newton = open_shell_g0w0(&uhf, &eris, &options()).unwrap();

    let mut scanned_options = options();
    scanned_options.g0w0.quasiparticle.solver = QuasiparticleSolver::SpectralScan;
    scanned_options.g0w0.quasiparticle.scan.half_width = 10.0;
    let scanned = open_shell_g0w0(&uhf, &eris, &scanned_options).unwrap();

    for spin in 0..2 {
        let (newton_energies, _) = sorted_spectrum(
            &newton.quasiparticle[spin].energies,
            &newton.quasiparticle[spin].renormalisation,
        );
        let (scanned_energies, _) = sorted_spectrum(
            &scanned.quasiparticle[spin].energies,
            &scanned.quasiparticle[spin].renormalisation,
        );
        for (orbital, (ours, theirs)) in
            newton_energies.iter().zip(&scanned_energies).enumerate()
        {
            assert!(
                (ours - theirs).abs() < 1.0e-4,
                "spin {spin} orbital {orbital}: Newton {ours:.6} eV, scan {theirs:.6} eV"
            );
        }
    }
}

/// Freezing the oxygen core shrinks both channels and moves the answer.
#[test]
fn freezing_the_core_shrinks_both_spin_channels() {
    let (uhf, eris) = water_cation_reference();
    let all_electron = open_shell_g0w0(&uhf, &eris, &options()).unwrap();

    let mut frozen_options = options();
    frozen_options.frozen_core = 1;
    let frozen = open_shell_g0w0(&uhf, &eris, &frozen_options).unwrap();

    for spin in 0..2 {
        assert_eq!(
            frozen.quasiparticle[spin].energies.len(),
            all_electron.quasiparticle[spin].energies.len() - 1,
            "spin {spin} should lose exactly one orbital"
        );
    }
    let moved = (frozen.homo() - all_electron.homo()).abs() * HARTREE_TO_EV;
    assert!(
        moved > 1.0e-4,
        "freezing the core left the HOMO unchanged to {moved} eV"
    );
}
