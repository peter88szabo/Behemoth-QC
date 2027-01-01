//! SA-CASSCF spectra against ORCA, root following, and the default solver on
//! a state-averaged saddle.

use anyhow::Result;
use ndarray::array;

use super::driver::restricted_casscf;
use super::options::{CasscfOptions, CiBackend};
use super::root_tracking::follow;
use super::spin_penalty::SpinPenalty;
use super::stability::StabilityAction;
use super::transition_properties::absorption_spectrum;
use crate::correlation::casci::AbInitioCasciActiveSpace;
use crate::correlation::xtb_correlation_methods::casci::CasciOptions;
use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfOptions, RhfResult};
use crate::molecule::Molecule;
use crate::properties::dipolemoment::ao_dipole_matrices;

const HARTREE_TO_EV: f64 = 27.211_386_245_988;

fn rhf(xyz: &str, basis: &str) -> Result<(Molecule, RhfResult)> {
    let mut molecule = Molecule::new(xyz).charge(0).multi(1).basis(basis);
    let reference = restricted_hartree_fock(&mut molecule, &RhfOptions { verbosity: 0, ..RhfOptions::default() })?;
    Ok((molecule, reference))
}

fn state_averaged(active: Vec<usize>, n_states: usize) -> CasscfOptions {
    CasscfOptions {
        active_space: AbInitioCasciActiveSpace::new(active),
        ci: CasciOptions { build_dense_hamiltonian: false, ..CasciOptions::default() },
        backend: CiBackend::Davidson,
        state_weights: vec![1.0 / n_states as f64; n_states],
        spin_penalty: Some(SpinPenalty::default()),
        verbosity: 0,
        // These tests check that the optimiser reproduces a reference
        // stationary point; the default stability restart would (correctly)
        // leave a saddle for the minimum below it.
        stability: StabilityAction::Off,
        ..CasscfOptions::default()
    }
}

/// ORCA 6.1.1, `mult 1; nroots 2`, water CAS(4,3)/STO-3G: E_avg
/// -74.739260421, 0 -> 1 at 12.646111 eV, fosc 0.003521095, D = 0.10661 au
/// (along x). CSF-based, so spin-pure; the S^2 penalty makes ours so too.
#[test]
fn state_averaged_spectrum_matches_orca() -> Result<()> {
    let (mut molecule, reference) = rhf(
        "3
H2O
O 0.000000 0.000000 0.000000
H 0.000000 0.757000 0.587000
H 0.000000 -0.757000 0.587000
",
        "sto-3g",
    )?;
    let eris = reference.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let result = restricted_casscf(&reference, eris, &state_averaged(vec![3, 4, 5], 2))?;
    let dipoles = ao_dipole_matrices(&mut molecule, reference.basis_representation)?;
    let lines = absorption_spectrum(&result, &dipoles)?;
    let line = &lines[0];
    let length = line.dipole.iter().map(|d| d * d).sum::<f64>().sqrt();
    println!(
        "  E_avg {:.10}  dE {:.6} eV  fosc {:.9}  |D| {:.5}",
        result.energy,
        line.excitation_energy * HARTREE_TO_EV,
        line.oscillator_strength,
        length
    );
    assert!((result.energy - (-74.739_260_421)).abs() < 1.0e-7);
    assert!((line.excitation_energy * HARTREE_TO_EV - 12.646_111).abs() < 1.0e-4);
    assert!((line.oscillator_strength - 0.003_521_095).abs() < 1.0e-7);
    assert!((length - 0.106_61).abs() < 1.0e-4);
    Ok(())
}

#[test]
fn roots_are_followed_by_overlap_not_energy_rank() {
    // Previous states 0 and 1; the current solver returns them swapped, with
    // an unrelated third root in between in energy.
    let previous = array![[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]];
    let current = array![[0.0, 0.1, 0.99], [0.98, 0.0, 0.1], [0.2, 0.99, 0.0]];
    assert_eq!(follow(&previous, &current, 2), vec![2, 0, 1]);
}

/// Formaldehyde SA(3)-CAS(4,3)/6-31G. From the RHF orbitals every solver stops
/// on a saddle at -113.6346870 (lowest CI-relaxed Hessian eigenvalue
/// -3.4e-2); the minimum below it is -113.6516818 (+3.2e-2), 13.6 mEh under
/// ORCA's -113.6380341. The default super-CI + QN reached it only after its
/// history was reset on energy rises; before that it cycled for 100 steps.
#[test]
fn the_default_solver_leaves_a_state_averaged_saddle() -> Result<()> {
    let (_, reference) = rhf(
        "4
formaldehyde
C 0.000000 0.000000 0.000000
O 0.000000 0.000000 1.208000
H 0.000000 0.943000 -0.587000
H 0.000000 -0.943000 -0.587000
",
        "6-31g",
    )?;
    let eris = reference.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let mut settings = state_averaged(vec![6, 7, 8], 3);
    settings.stability = StabilityAction::Restart;
    let result = restricted_casscf(&reference, eris, &settings)?;
    let report = result.stability.as_ref().unwrap();
    println!("  E_avg {:.10}  lowest {:+.4e}  iterations {}", result.energy, report.lowest_eigenvalue, result.iterations);
    assert!(report.stable);
    assert!((result.energy - (-113.651_681_757_5)).abs() < 1.0e-7);
    Ok(())
}

/// Canonical and natural orbitals change nothing physical: the energy, with
/// canonicalisation on and off, and the orthonormality of the orbitals; and
/// they do what they claim: gamma diagonal with descending occupations, the
/// Fock matrix diagonal within the inactive and virtual blocks.
#[test]
fn canonical_and_natural_orbitals_are_invariant_and_diagonal() -> Result<()> {
    use super::generalised_fock::{orbital_gradient, OrbitalGradientInput};
    let (_, reference) = rhf(
        "4
formaldehyde
C 0.000000 0.000000 0.000000
O 0.000000 0.000000 1.208000
H 0.000000 0.943000 -0.587000
H 0.000000 -0.943000 -0.587000
",
        "6-31g",
    )?;
    let eris = reference.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let mut raw = state_averaged(vec![6, 7, 8], 2);
    raw.canonicalise = false;
    let before = restricted_casscf(&reference, eris, &raw)?;
    let after = restricted_casscf(&reference, eris, &state_averaged(vec![6, 7, 8], 2))?;
    println!("  E raw {:.10}  canonical {:.10}", before.energy, after.energy);
    assert!((before.energy - after.energy).abs() < 1.0e-8);

    let c = &after.molecular_orbitals;
    let metric = c.t().dot(&reference.overlap).dot(c);
    let orthonormality = metric
        .indexed_iter()
        .map(|((p, q), v)| (v - if p == q { 1.0 } else { 0.0 }).abs())
        .fold(0.0_f64, f64::max);
    assert!(orthonormality < 1.0e-10, "orbitals not orthonormal: {orthonormality:.3e}");

    let gamma = &after.rdms.one_particle;
    let n = gamma.nrows();
    for u in 0..n {
        for v in 0..n {
            if u != v {
                assert!(gamma[(u, v)].abs() < 1.0e-6, "gamma not diagonal: {:.3e}", gamma[(u, v)]);
            }
        }
        if u + 1 < n {
            assert!(gamma[(u, u)] >= gamma[(u + 1, u + 1)] - 1.0e-10, "occupations not descending");
        }
    }

    let analytic = orbital_gradient(
        &OrbitalGradientInput {
            molecular_orbitals: c,
            core_hamiltonian: &reference.core_hamiltonian,
            ao_eris: eris,
            inactive: &after.inactive_orbitals,
            active: &after.active_orbitals,
        },
        &after.rdms.one_particle,
        &after.rdms.two_particle,
    )?;
    let fock = &analytic.inactive_fock + &analytic.active_fock;
    let n_mo = c.ncols();
    let virtual_orbitals: Vec<usize> =
        (0..n_mo).filter(|p| !after.inactive_orbitals.contains(p) && !after.active_orbitals.contains(p)).collect();
    let mut worst = 0.0_f64;
    for block in [&after.inactive_orbitals, &virtual_orbitals] {
        for &p in block.iter() {
            for &q in block.iter() {
                if p != q {
                    worst = worst.max(fock[(p, q)].abs());
                }
            }
        }
    }
    println!("  largest off-diagonal Fock element within a block: {worst:.3e}");
    assert!(worst < 1.0e-8);
    Ok(())
}
