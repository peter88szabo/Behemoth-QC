//! qsGW against QuAcK (`qsRGW.f90`, 2026-10-03), water/cc-pVDZ, QuAcK's own
//! geometry (`mol/water.xyz`, Angstrom), spherical basis, all electrons.
//!
//! * Unregularised qsGW (`QsRegularization::Broadening`, eta = 0) has no
//!   fixed point here: QuAcK (`reg = F`) reports "Convergence failed" after
//!   256 cycles and Behemoth's commutator wanders for all 64 of its cycles.
//! * SRG-regularised qsGW (`reg = T`, s = 500, the Behemoth default) converges
//!   in both codes. QuAcK at `thresh = 1e-7`: HOMO -12.185096 eV, LUMO
//!   4.670497 eV, phRPA@qsGW correlation -0.243585 Eh.

use super::evgw::EvGwOptions;
use super::g0w0::G0W0Options;
use super::qsgw_drivers::closed_shell_qsgw;
use super::restricted_driver::{windows_for, GwOptions};
use super::self_energy_matrix::QsRegularization;
use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfBasisRepresentation, RhfOptions};
use crate::molecule::Molecule;

const HARTREE_TO_EV: f64 = 27.211_386_245_988;
const QUACK_HOMO_EV: f64 = -12.185096;
const QUACK_LUMO_EV: f64 = 4.670497;
const QUACK_RPA: f64 = -0.243585;

fn water() -> crate::hamiltonian::hartree_fock::RhfResult {
    let mut molecule = Molecule::new(
        "3
water (QuAcK mol/water.xyz)
O 0.00000000 0.00000000 -0.06990256
H 0.00000000 0.75753241 0.51843495
H 0.00000000 -0.75753241 0.51843495
",
    )
    .charge(0)
    .multi(1)
    .basis("cc-pvdz");
    restricted_hartree_fock(
        &mut molecule,
        &RhfOptions {
            verbosity: 0,
            basis_representation: RhfBasisRepresentation::Spherical,
            energy_tolerance: 1.0e-12,
            density_tolerance: 1.0e-10,
            ..RhfOptions::default()
        },
    )
    .expect("water/cc-pVDZ RHF")
}

fn qsgw(regularization: QsRegularization, convergence: f64) -> super::qsgw::QsGwResult {
    let rhf = water();
    let options = GwOptions {
        frozen_core: 0,
        frozen_virtual: 0,
        screening_frozen_core: None,
        screening_frozen_virtual: None,
        virtual_cutoff: None,
        screening_virtual_cutoff: None,
        g0w0: G0W0Options::default(),
    };
    let windows = windows_for(&rhf, &options).expect("windows");
    closed_shell_qsgw(
        &rhf,
        &windows,
        &options.g0w0,
        &EvGwOptions { convergence, damping: 0.5, qs_regularization: regularization, ..EvGwOptions::default() },
    )
    .expect("qsGW")
}

/// The old density commutator vanishes identically in this example.
/// The trial has both a wrong gap and a virtual--virtual rotation.
#[test]
fn qsgw_checks_the_diagonal_and_intraspace_blocks() {
    use ndarray::{array, Array2};
    let eye = Array2::eye(3);
    let f = array![[-0.6, 0., 0.], [0., 0.4, 0.12], [0., 0.12, 0.8]];
    let (error, peak) =
        super::qsgw::fixed_point_residual(&f, &eye, &[-0.5, 0.3, 0.8], &eye, &eye);
    assert!((peak - 0.12).abs() < 1e-14);
    assert!((error[(1, 1)] - error[(0, 0)] - 0.2).abs() < 1e-14);
}

#[test]
fn srg_qsgw_converges_and_matches_quack_on_water() {
    let result = qsgw(QsRegularization::default(), 1.0e-7);
    let last = result.history.last().expect("cycles");
    let (homo, lumo) = (last.homo * HARTREE_TO_EV, last.lumo * HARTREE_TO_EV);
    println!(
        "  SRG-qsGW@RHF water/cc-pVDZ: {} cycles, converged {}; HOMO {homo:.6} eV (QuAcK {QUACK_HOMO_EV}), LUMO {lumo:.6} eV (QuAcK {QUACK_LUMO_EV}), E_c(RPA) {:.6} (QuAcK {QUACK_RPA})",
        result.iterations, result.converged, last.rpa_correlation_energy
    );
    assert!(result.converged, "SRG-qsGW must converge on water/cc-pVDZ");
    assert!(result.iterations <= 20, "{} cycles", result.iterations);
    assert!((homo - QUACK_HOMO_EV).abs() < 2.0e-5, "HOMO {homo} vs QuAcK {QUACK_HOMO_EV}");
    assert!((lumo - QUACK_LUMO_EV).abs() < 2.0e-5, "LUMO {lumo} vs QuAcK {QUACK_LUMO_EV}");
    assert!((last.rpa_correlation_energy - QUACK_RPA).abs() < 2.0e-6);
}

#[test]
fn unregularised_qsgw_has_no_fixed_point_on_water_as_in_quack() {
    let result = qsgw(QsRegularization::Broadening, 1.0e-5);
    let tail: Vec<f64> = result.history.iter().rev().take(5).map(|h| h.max_change * HARTREE_TO_EV).collect();
    println!("  eta = 0 qsGW: {} cycles, converged {}, last residuals (eV) {tail:.3?}", result.iterations, result.converged);
    assert!(!result.converged, "if this now converges, the default regulariser may no longer be needed");
}
