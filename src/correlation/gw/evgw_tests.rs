//! evGW self-consistency: the satellite scissor ([`super::evgw_satellites`])
//! and the end-to-end result against QuAcK (`evRGW.f90`, 2026-10-03),
//! water/cc-pVDZ on QuAcK's geometry, spherical basis, all electrons, default
//! QuAcK settings (Newton from `eOld`, DIIS 5, `thresh = 1e-5`): converged at
//! cycle 10, HOMO -12.051716 eV, LUMO 4.689527 eV, gap 16.741243 eV.

use super::evgw::EvGwOptions;
use super::evgw_drivers::closed_shell_evgw;
use super::evgw::EvGwIteration;
use super::evgw_satellites::{stalled, SatelliteScissor};
use super::g0w0::G0W0Options;
use super::quasiparticle::QuasiparticleEnergies;
use super::restricted_driver::GwOptions;
use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfBasisRepresentation, RhfOptions};
use crate::molecule::Molecule;

const HARTREE_TO_EV: f64 = 27.211_386_245_988;
const QUACK_HOMO_EV: f64 = -12.051716;
const QUACK_LUMO_EV: f64 = 4.689527;

fn roots(energies: &[f64], weights: &[f64]) -> QuasiparticleEnergies {
    QuasiparticleEnergies {
        energies: energies.to_vec(),
        linearised: energies.to_vec(),
        renormalisation: weights.to_vec(),
        iterations: vec![1; energies.len()],
        converged: vec![true; energies.len()],
        roots: vec![Vec::new(); energies.len()],
    }
}

/// Two occupied, three virtual orbitals. A satellite takes its reference
/// energy plus the shift of the nearest quasiparticle *of its own occupation*,
/// stays a satellite until `Z` reaches three times the threshold, and a zero
/// threshold leaves every root alone.
#[test]
fn a_satellite_takes_the_shift_of_its_nearest_quasiparticle_with_hysteresis() {
    let reference = [-1.0, -0.5, 0.2, 1.0, 1.1];
    let mut scissor = SatelliteScissor::new(reference.len());

    // Orbital 1 (occupied) and 4 (virtual) are satellites. Orbital 1's nearest
    // orbital overall is the virtual 2, but it must borrow from occupied 0.
    let mut cycle = roots(&[-1.3, -0.9, 0.5, 1.4, 2.6], &[0.9, 0.01, 0.9, 0.8, 0.0]);
    assert_eq!(scissor.apply(&mut cycle, &reference, 2, 0.1), 2);
    assert!((cycle.energies[1] - (-0.5 + (-1.3 + 1.0))).abs() < 1e-15, "{}", cycle.energies[1]);
    assert!((cycle.energies[4] - (1.1 + (1.4 - 1.0))).abs() < 1e-15, "{}", cycle.energies[4]);
    assert_eq!(&cycle.energies[..1], &[-1.3]);
    assert_eq!(&cycle.energies[2..4], &[0.5, 1.4]);

    // Hysteresis: Z = 0.2 is above the threshold but below 3x, so orbital 4
    // stays a satellite; orbital 1 at Z = 0.35 is released.
    let mut cycle = roots(&[-1.3, -0.8, 0.5, 1.4, 2.6], &[0.9, 0.35, 0.9, 0.8, 0.2]);
    assert_eq!(scissor.apply(&mut cycle, &reference, 2, 0.1), 1);
    assert_eq!(cycle.energies[1], -0.8, "a released orbital keeps its root");
    assert!((cycle.energies[4] - 1.5).abs() < 1e-15);

    // A fresh orbital at Z = 0.2 is a quasiparticle: entry needs Z < 0.1.
    let mut fresh = SatelliteScissor::new(reference.len());
    let mut cycle = roots(&[-1.3, -0.8, 0.5, 1.4, 2.6], &[0.9, 0.9, 0.9, 0.8, 0.2]);
    assert_eq!(fresh.apply(&mut cycle, &reference, 2, 0.1), 0);

    // Threshold 0 (QuAcK): nothing is touched, not even a non-finite weight.
    let mut off = SatelliteScissor::new(reference.len());
    let mut cycle = roots(&[-1.3, -0.9, 0.5, 1.4, 2.6], &[0.9, f64::NAN, 0.9, 0.8, 0.0]);
    assert_eq!(off.apply(&mut cycle, &reference, 2, 0.0), 0);
    assert_eq!(cycle.energies, vec![-1.3, -0.9, 0.5, 1.4, 2.6]);
}

/// The stall test on the measured residual histories (root following, every
/// root solved, 2026-10-03): dHPALD evGW@PBE stalls at cycle 8; water
/// evGW@PBE (non-monotonic under DIIS, converged at 12) and evGW@RHF
/// (converged at 10) never do.
#[test]
fn the_stall_test_fires_on_dhpald_and_not_on_water() {
    let history = |residuals_ev: &[f64]| -> Vec<EvGwIteration> {
        residuals_ev
            .iter()
            .enumerate()
            .map(|(cycle, &residual)| EvGwIteration {
                iteration: cycle + 1,
                max_change: residual / HARTREE_TO_EV,
                homo: -0.3,
                lumo: 0.1,
                rpa_correlation_energy: -1.0,
                satellites: 0,
            })
            .collect()
    };
    let dhpald = [3.870, 4.502, 2.864, 2.742, 3.212, 2.301, 2.083, 1.444, 1.820];
    let first = (1..=dhpald.len()).find(|&cycles| stalled(&history(&dhpald[..cycles])));
    assert_eq!(first, Some(8), "dHPALD must stall at cycle 8");

    let water_pbe = [
        22.03, 8.980, 3.824, 3.089, 0.5311, 0.9628, 1.391, 5.004e-2, 5.458e-2, 1.588e-2, 1.398e-4,
        2.609e-5,
    ];
    let water_rhf = [12.11, 1.983, 0.6534, 0.3246, 3.503e-2, 1.622e-2, 9.442e-3, 2.940e-3, 1.224e-3, 9.244e-6];
    for (label, residuals) in [("PBE", &water_pbe[..]), ("RHF", &water_rhf[..])] {
        for cycles in 1..=residuals.len() {
            assert!(!stalled(&history(&residuals[..cycles])), "water {label} flagged at cycle {cycles}");
        }
    }
}

/// With no satellite the scissor changes nothing: evGW@RHF lands on QuAcK's
/// numbers with and without it.
#[test]
fn evgw_matches_quack_on_water_with_and_without_the_satellite_scissor() {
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
    let rhf = restricted_hartree_fock(
        &mut molecule,
        &RhfOptions {
            verbosity: 0,
            basis_representation: RhfBasisRepresentation::Spherical,
            energy_tolerance: 1.0e-12,
            density_tolerance: 1.0e-10,
            ..RhfOptions::default()
        },
    )
    .expect("water/cc-pVDZ RHF");
    let options = GwOptions {
        frozen_core: 0,
        frozen_virtual: 0,
        screening_frozen_core: None,
        screening_frozen_virtual: None,
        virtual_cutoff: None,
        screening_virtual_cutoff: None,
        g0w0: G0W0Options::default(),
    };
    for (label, satellite_weight) in [("satellite scissor 0.1 (default)", 0.1), ("every root solved (QuAcK)", 0.0)] {
        let result = closed_shell_evgw(
            &rhf,
            &options,
            &EvGwOptions { convergence: 1.0e-7, satellite_weight, ..EvGwOptions::default() },
        )
        .expect("evGW");
        let last = result.history.last().expect("cycles");
        let (homo, lumo) = (last.homo * HARTREE_TO_EV, last.lumo * HARTREE_TO_EV);
        println!(
            "  evGW@RHF water/cc-pVDZ, {label}: {} cycles, converged {}; HOMO {homo:.6} eV (QuAcK {QUACK_HOMO_EV}), LUMO {lumo:.6} eV (QuAcK {QUACK_LUMO_EV})",
            result.iterations, result.converged
        );
        assert!(result.converged, "{label}: evGW must converge on water/cc-pVDZ");
        // QuAcK stopped at its `thresh = 1e-5` Eh (2.7e-4 eV); the measured
        // differences are 1.2e-5 (HOMO) and 2.2e-5 eV (LUMO).
        assert!((homo - QUACK_HOMO_EV).abs() < 5.0e-5, "{label}: HOMO {homo} vs QuAcK {QUACK_HOMO_EV}");
        assert!((lumo - QUACK_LUMO_EV).abs() < 5.0e-5, "{label}: LUMO {lumo} vs QuAcK {QUACK_LUMO_EV}");
    }
}
