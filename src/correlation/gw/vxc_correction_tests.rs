//! No QuAcK reference exists for a Kohn-Sham starting point, so these tests
//! lean on an identity the SCF itself supplies.
//!
//! At convergence the Kohn-Sham orbitals diagonalise the Kohn-Sham matrix, so
//!
//! ```text
//! eps_p = <p|h|p> + <p|J|p> + a_x Sig_x(p) + <p|V_xc^DFA|p>
//! ```
//!
//! Reassembling that from the pieces this module extracts checks all of them
//! at once -- the sign and factor of the exchange operator, the identity of
//! the local potential, and the exchange fraction -- against eigenvalues the
//! SCF produced by a completely different route.

use super::orbital_window::OrbitalWindow;
use super::vxc_correction::{kohn_sham_diagonals, kohn_sham_static_shift};
use crate::correlation::dft::functionals::{LibxcGgaPair, LibxcHybridGga};
use crate::correlation::dft::{GridPruning, MolecularGridOptions};
use crate::correlation::dft::{
    restricted_kohn_sham_gga, restricted_kohn_sham_hybrid_gga, DftTwoElectronMode, RksOptions,
    RksResult,
};
use crate::integrals::ao_to_mo::transform_ao_eri_block;
use crate::molecule::Molecule;

fn water() -> Molecule {
    Molecule::new(
        "3

O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
",
    )
    .charge(0)
    .multi(1)
    .basis("sto-3g")
}

/// Conventional two-electron integrals: the packed AO ERIs must be retained
/// for the exact-exchange operator to be buildable at all.
///
/// The grid is Behemoth's default size but **unpruned**, so that the same grid
/// can be requested from PySCF when these numbers are cross-checked. Pruning
/// schemes differ between codes and would otherwise leave a difference with no
/// clean attribution.
fn options() -> RksOptions {
    RksOptions {
        two_electron_mode: DftTwoElectronMode::Exact,
        energy_tolerance: 1.0e-11,
        density_tolerance: 1.0e-9,
        verbosity: 0,
        grid: MolecularGridOptions {
            radial_points: 75,
            angular_points: 302,
            pruning: GridPruning::None,
            weight_cutoff: 0.0,
            ..MolecularGridOptions::default()
        },
        ..RksOptions::default()
    }
}

fn pbe() -> RksResult {
    let mut molecule = water();
    restricted_kohn_sham_gga(
        &mut molecule,
        &options(),
        LibxcGgaPair::new("GGA_X_PBE", "GGA_C_PBE").unwrap(),
        "PBE",
    )
    .expect("water/STO-3G PBE must converge")
}

fn pbe0() -> RksResult {
    let mut molecule = water();
    let functional = LibxcHybridGga::new("HYB_GGA_XC_PBEH").unwrap();
    let fraction = functional.exact_exchange_fraction();
    restricted_kohn_sham_hybrid_gga(
        &mut molecule,
        &options(),
        functional,
        "HYB_GGA_XC_PBEH",
        fraction,
    )
    .expect("water/STO-3G PBE0 must converge")
}

fn full_window(result: &RksResult) -> OrbitalWindow {
    OrbitalWindow::all_electron(result.occupied_orbitals, result.molecular_orbitals.ncols())
        .unwrap()
}

/// `eps_p = <p|h|p> + <p|J|p> + a_x Sig_x(p) + <p|V_xc|p>`.
fn assert_orbital_energies_are_reproduced(result: &RksResult, label: &str) {
    let window = full_window(result);
    let diagonals = kohn_sham_diagonals(result, &window).unwrap();

    for (local, orbital) in window.active_orbitals().enumerate() {
        let column = result.molecular_orbitals.column(orbital);
        let core = column.dot(&result.core_hamiltonian.dot(&column));
        let coulomb = column.dot(&result.coulomb_matrix.dot(&column));
        let assembled = core
            + coulomb
            + diagonals.exact_exchange_fraction * diagonals.exchange_self_energy[local]
            + diagonals.local_potential[local];
        assert!(
            (assembled - result.orbital_energies[orbital]).abs() < 1.0e-8,
            "{label} orbital {orbital}: reassembled {assembled:.12} against the SCF's \
             {:.12}",
            result.orbital_energies[orbital]
        );
    }
}

#[test]
fn a_pure_functional_reference_reassembles_its_own_orbital_energies() {
    let result = pbe();
    assert!(
        result.exact_exchange_fraction.abs() < 1.0e-12,
        "PBE should carry no exact exchange, got {}",
        result.exact_exchange_fraction
    );
    assert_orbital_energies_are_reproduced(&result, "PBE");
}

#[test]
fn a_hybrid_reference_reassembles_its_own_orbital_energies() {
    let result = pbe0();
    assert!(
        (result.exact_exchange_fraction - 0.25).abs() < 1.0e-9,
        "PBE0 should carry a quarter exact exchange, got {}",
        result.exact_exchange_fraction
    );
    assert_orbital_energies_are_reproduced(&result, "PBE0");
}

/// The exchange operator against a direct molecular-orbital sum.
///
/// `Sig_x(p) = -sum_i (pi|ip)`. Extracting it from the Fock builder by
/// subtracting `J` is convenient but indirect, so it is checked against the
/// definition once.
#[test]
fn the_exchange_self_energy_matches_a_direct_molecular_orbital_sum() {
    let result = pbe();
    let window = full_window(&result);
    let diagonals = kohn_sham_diagonals(&result, &window).unwrap();

    let eris = result
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .expect("the conventional SCF retains packed AO integrals");
    // `(p i | j q)`, from which `Sig_x(p)` is the `i == j`, `q == p` slice.
    let block = transform_ao_eri_block(
        eris,
        &result.molecular_orbitals,
        window.active_orbitals(),
        window.active_occupied(),
        window.active_occupied(),
        window.active_orbitals(),
    )
    .unwrap();

    for p in 0..window.active_orbital_count() {
        let direct: f64 = -(0..window.active_occupied_count())
            .map(|i| block[(p, i, i, p)])
            .sum::<f64>();
        assert!(
            (diagonals.exchange_self_energy[p] - direct).abs() < 1.0e-10,
            "orbital {p}: the extracted Sig_x is {} but -sum_i (pi|ip) is {direct}",
            diagonals.exchange_self_energy[p]
        );
        assert!(
            diagonals.exchange_self_energy[p] < 0.0,
            "orbital {p}: the exchange self-energy must be negative, got {}",
            diagonals.exchange_self_energy[p]
        );
    }
}

/// For a pure functional the shift is the textbook `Sig_x - v_xc`.
#[test]
fn a_pure_functional_shift_is_the_whole_exchange_self_energy_minus_the_potential() {
    let result = pbe();
    let window = full_window(&result);
    let diagonals = kohn_sham_diagonals(&result, &window).unwrap();
    let shift = kohn_sham_static_shift(&result, &window).unwrap();

    for p in 0..window.active_orbital_count() {
        let expected = diagonals.exchange_self_energy[p] - diagonals.local_potential[p];
        assert!(
            (shift[p] - expected).abs() < 1.0e-12,
            "orbital {p}: the shift is {} but Sig_x - v_xc is {expected}",
            shift[p]
        );
    }
}

/// For a hybrid it is **not**, and the difference is large.
///
/// Using `Sig_x - v_xc^DFA` for PBE0 double-counts the quarter of exact
/// exchange already in the orbital energies. This test records how big that
/// mistake is, in the units a user would notice.
#[test]
fn a_hybrid_shift_removes_the_exchange_already_in_the_reference() {
    const HARTREE_TO_EV: f64 = 27.211_386_245_988;
    let result = pbe0();
    let window = full_window(&result);
    let diagonals = kohn_sham_diagonals(&result, &window).unwrap();
    let shift = kohn_sham_static_shift(&result, &window).unwrap();

    let homo = window.active_occupied_count() - 1;
    let naive = diagonals.exchange_self_energy[homo] - diagonals.local_potential[homo];
    let correct = shift[homo];
    let expected =
        (1.0 - result.exact_exchange_fraction) * diagonals.exchange_self_energy[homo]
            - diagonals.local_potential[homo];

    assert!(
        (correct - expected).abs() < 1.0e-12,
        "the hybrid shift is {correct} but (1 - a_x) Sig_x - v_xc is {expected}"
    );
    let error_ev = (naive - correct).abs() * HARTREE_TO_EV;
    assert!(
        error_ev > 1.0,
        "the naive formula should be wrong by electronvolts on PBE0; it differs by only \
         {error_ev} eV, so this test is not exercising the hybrid path"
    );
}


// ---------------------------------------------------------------------------
// G0W0@PBE against PySCF and MolGW.
//
// QuAcK cannot appear here: it has no Kohn-Sham GW at all -- its reference
// list is `RHF UHF GHF ROHF HFB` and `RG0W0.f90` never mentions `Vxc`. The
// rest of Stage 1 is validated against QuAcK exactly, in
// `restricted_driver_tests`; this one step is validated against the two codes
// that can do it.
//
//   PySCF  `gw_exact.GWExact(dft.RKS(xc='pbe'))`, exact frequency integration,
//          `tdscf.dRPA` screening, (75,302) unpruned grid, no frozen orbitals.
//   MolGW  3.4, `scf='PBE' postscf='GW'`, same geometry in bohr, STO-3G.
//          **RI** (`auxil_basis='PAUTO'`): MolGW's four-centre path is broken
//          against libint2 2.13.1 (helium/cc-pVDZ gives -3.987 Ha where the
//          answer is -2.855), while its RI path is correct. MolGW numbers
//          therefore carry a fitting error of a few hundredths of an eV and
//          are compared loosely; they are here for the *root structure*,
//          which does not depend on the integrals.
// ---------------------------------------------------------------------------

use super::g0w0::G0W0Options;
use super::quasiparticle::{QuasiparticleOptions, QuasiparticleSolver};
use super::quasiparticle_scan::SpectralScanOptions;
use super::restricted_driver::{closed_shell_kohn_sham_g0w0, GwOptions};

const HARTREE_TO_EV: f64 = 27.211_386_245_988;

fn gw_options(solver: QuasiparticleSolver, scan: SpectralScanOptions) -> GwOptions {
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
                solver,
                scan,
                ..QuasiparticleOptions::default()
            },
            ..G0W0Options::default()
        },
    }
}

/// The valence spectrum, where every code agrees.
#[test]
fn water_sto3g_g0w0_at_pbe_matches_pyscf_in_the_valence() {
    /// PySCF `gw_exact`, orbitals 3-7.
    const PYSCF_VALENCE_EV: [f64; 5] = [-15.877863, -10.682206, -8.151217, 17.098407, 20.222370];
    const FIRST_COMPARABLE: usize = 2;

    let result = pbe();
    assert!(
        (result.total_energy - (-75.218_368_845_113)).abs() < 5.0e-7,
        "the PBE reference energy is {:.12}, PySCF gives -75.218368845113",
        result.total_energy
    );

    let gw = closed_shell_kohn_sham_g0w0(
        &result,
        &gw_options(QuasiparticleSolver::Newton, SpectralScanOptions::default()),
    )
    .unwrap();
    for (offset, expected) in PYSCF_VALENCE_EV.iter().enumerate() {
        let orbital = FIRST_COMPARABLE + offset;
        let found = gw.quasiparticle.energies[orbital] * HARTREE_TO_EV;
        assert!(
            (found - expected).abs() < 1.0e-4,
            "orbital {}: Behemoth gives {found:.6} eV, PySCF {expected:.6} eV",
            orbital + 1
        );
    }

    // The correction is what distinguishes this from G0W0@HF.
    let window = full_window(&result);
    let shift = kohn_sham_static_shift(&result, &window).unwrap();
    let homo = window.active_occupied_count() - 1;
    assert!(
        (shift[homo] * HARTREE_TO_EV).abs() > 5.0,
        "the Sig_x - v_xc correction on the HOMO is only {} eV",
        shift[homo] * HARTREE_TO_EV
    );
}

/// The scan finds the root Newton misses, and it is the one PySCF reports.
///
/// Newton from the linearised value lands on the `Z = 0.112` branch of the
/// oxygen 1s. The scan finds four solutions and takes the `Z = 0.649` one,
/// which agrees with PySCF to a hundredth of a millielectronvolt. That the two
/// codes converge on the same answer once the *criterion* is fixed -- rather
/// than the arithmetic -- is the point of this test.
#[test]
fn the_spectral_scan_finds_the_core_root_that_newton_misses() {
    let result = pbe();
    let newton = closed_shell_kohn_sham_g0w0(
        &result,
        &gw_options(QuasiparticleSolver::Newton, SpectralScanOptions::default()),
    )
    .unwrap();
    let scanned = closed_shell_kohn_sham_g0w0(
        &result,
        &gw_options(
            QuasiparticleSolver::SpectralScan,
            SpectralScanOptions {
                half_width: 10.0,
                ..SpectralScanOptions::default()
            },
        ),
    )
    .unwrap();

    let newton_core = newton.quasiparticle.energies[0] * HARTREE_TO_EV;
    let scanned_core = scanned.quasiparticle.energies[0] * HARTREE_TO_EV;
    assert!(
        (newton_core - (-534.067_814)).abs() < 1.0e-4,
        "Newton's core root moved: {newton_core:.6} eV"
    );
    assert!(
        (scanned_core - (-562.909_937)).abs() < 1.0e-3,
        "the scan should reach PySCF's -562.909937 eV, got {scanned_core:.6} eV"
    );
    assert!(
        scanned.quasiparticle.renormalisation[0] > newton.quasiparticle.renormalisation[0],
        "the scan must choose the heavier peak: Z = {} against Newton's {}",
        scanned.quasiparticle.renormalisation[0],
        newton.quasiparticle.renormalisation[0]
    );

    // Newton's root is still there -- it is a real solution, just a lighter
    // one -- so the scan must report it too.
    assert!(
        scanned.quasiparticle.roots[0]
            .iter()
            .any(|root| (root.energy * HARTREE_TO_EV - newton_core).abs() < 1.0e-4),
        "the scan dropped the root Newton found: {:?}",
        scanned.quasiparticle.roots[0]
    );
    assert!(scanned.quasiparticle.with_multiple_solutions().contains(&0));

    // Newton's branch is not a well-defined quasiparticle; the scan's is,
    // barely. Both facts matter: the scan improves the state from 11% to 65%
    // of the spectral weight, and 65% is still low enough that the warning
    // threshold should catch it at a stricter setting.
    assert!(
        newton.quasiparticle.poorly_defined(0.5).contains(&0),
        "Newton's core Z = {} should be flagged",
        newton.quasiparticle.renormalisation[0]
    );
    assert!(
        !scanned.quasiparticle.poorly_defined(0.5).contains(&0),
        "the scan's core Z = {} should clear a half",
        scanned.quasiparticle.renormalisation[0]
    );
    assert!(
        scanned.quasiparticle.poorly_defined(0.8).contains(&0),
        "but it is still well short of a clean quasiparticle"
    );
}

/// The root structure against MolGW's, which is the only other code that
/// reports it.
///
/// MolGW is run with RI, so its energies carry a fitting error of a few tens
/// of a millielectronvolt. The *weights* do not depend on the integrals nearly
/// as strongly and agree far more closely -- `0.112311` against `0.112244` on
/// the third root of the oxygen core -- which is what makes this a meaningful
/// cross-check rather than a coincidence of ordering.
#[test]
fn the_root_structure_matches_molgw() {
    /// MolGW 3.4, `nomega_sigma=2001 step_sigma=0.01` (+/-272 eV), RI.
    /// Orbital 1 and orbital 2, the three largest-weight roots of each.
    const MOLGW_CORE: [(f64, f64); 3] = [
        (-562.950_371, 0.649_917),
        (-526.134_750, 0.135_909),
        (-534.120_664, 0.112_244),
    ];
    const MOLGW_SECOND: [(f64, f64); 3] = [
        (-37.343_542, 0.386_000),
        (-28.563_824, 0.272_561),
        (-30.988_420, 0.191_881),
    ];

    let result = pbe();
    let gw = closed_shell_kohn_sham_g0w0(
        &result,
        &gw_options(
            QuasiparticleSolver::SpectralScan,
            SpectralScanOptions {
                half_width: 10.0,
                ..SpectralScanOptions::default()
            },
        ),
    )
    .unwrap();

    for (orbital, expected) in [(0usize, MOLGW_CORE), (1usize, MOLGW_SECOND)] {
        let found = &gw.quasiparticle.roots[orbital];
        assert!(
            found.len() >= expected.len(),
            "orbital {orbital}: only {} roots found, MolGW reports at least {}",
            found.len(),
            expected.len()
        );
        for (rank, (energy, weight)) in expected.iter().enumerate() {
            let ours = found[rank];
            assert!(
                (ours.energy * HARTREE_TO_EV - energy).abs() < 0.1,
                "orbital {orbital} root {rank}: {:.6} eV against MolGW's {energy:.6} eV",
                ours.energy * HARTREE_TO_EV
            );
            assert!(
                (ours.weight - weight).abs() < 0.04,
                "orbital {orbital} root {rank}: Z = {:.6} against MolGW's {weight:.6}",
                ours.weight
            );
        }
    }
}

/// MolGW's own default window fails on exactly three states, and so does ours.
///
/// Reproducing another code's *failures* is a stronger check than reproducing
/// its successes: it means the scan is bracketing the same intervals, not
/// merely arriving at similar numbers by a different route. MolGW reports
/// `has no graphical solution in the calculated range` for states 1, 6 and 7
/// of this system, and warns.
#[test]
fn the_molgw_default_window_fails_on_the_same_three_states_molgw_fails_on() {
    let result = pbe();
    let gw = closed_shell_kohn_sham_g0w0(
        &result,
        &gw_options(
            QuasiparticleSolver::SpectralScan,
            SpectralScanOptions::molgw_defaults(),
        ),
    )
    .unwrap();

    let unsolved: Vec<usize> = gw.quasiparticle.unconverged();
    assert_eq!(
        unsolved,
        vec![0, 5, 6],
        "MolGW finds no solution for states 1, 6 and 7 in its default window; we find none for \
         {:?}",
        unsolved.iter().map(|o| o + 1).collect::<Vec<_>>()
    );

    // And where it does find one, it is MolGW's.
    const MOLGW_IN_WINDOW: [(usize, f64, f64); 4] = [
        (1, -28.563_824, 0.272_561),
        (2, -15.852_591, 0.523_489),
        (3, -10.680_376, 0.867_877),
        (4, -8.140_340, 0.900_917),
    ];
    for (orbital, energy, weight) in MOLGW_IN_WINDOW {
        let found = gw.quasiparticle.energies[orbital] * HARTREE_TO_EV;
        assert!(
            (found - energy).abs() < 0.05,
            "orbital {}: {found:.6} eV against MolGW's {energy:.6} eV",
            orbital + 1
        );
        assert!(
            (gw.quasiparticle.renormalisation[orbital] - weight).abs() < 0.03,
            "orbital {}: Z = {:.6} against MolGW's {weight:.6}",
            orbital + 1,
            gw.quasiparticle.renormalisation[orbital]
        );
    }
}

/// Changing the solver must not move the valence.
#[test]
fn the_solver_choice_does_not_change_the_frontier_orbitals() {
    let result = pbe();
    let newton = closed_shell_kohn_sham_g0w0(
        &result,
        &gw_options(QuasiparticleSolver::Newton, SpectralScanOptions::default()),
    )
    .unwrap();
    let scanned = closed_shell_kohn_sham_g0w0(
        &result,
        &gw_options(
            QuasiparticleSolver::SpectralScan,
            SpectralScanOptions::default(),
        ),
    )
    .unwrap();
    for (label, ours, theirs) in [
        ("HOMO", newton.homo(), scanned.homo()),
        ("LUMO", newton.lumo(), scanned.lumo()),
    ] {
        assert!(
            (ours - theirs).abs() * HARTREE_TO_EV < 1.0e-4,
            "the {label} moved from {:.6} to {:.6} eV when the solver changed",
            ours * HARTREE_TO_EV,
            theirs * HARTREE_TO_EV
        );
    }
}
