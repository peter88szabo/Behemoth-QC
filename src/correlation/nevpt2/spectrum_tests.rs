//! NEVPT2 absorption spectra against ORCA 6.1.1, which prints both the
//! "CASSCF (NEVPT2 diagonal energies)" spectrum (CASSCF transition dipoles,
//! state-specific NEVPT2 energies) and the "QD-NEVPT2" spectrum (states mixed
//! by the effective Hamiltonian's eigenvectors).
//!
//! References:
//! `orca_qd_nevpt2/` formaldehyde CASCI(4,3)/cc-pVDZ at the RHF orbitals, three
//! singlets; `orca_qd_nevpt2_doublet/` NH2 CASCI(5,4)/cc-pVDZ at the ROHF
//! orbitals, three doublets. ORCA prints eV to 1e-6, D^2 to 1e-5 and f to
//! 1e-9; a transition dipole's sign is the arbitrary relative phase of two CI
//! vectors, so magnitudes are compared.

use anyhow::Result;
use ndarray::Array2;

use super::options::{FactorSource, NevptOptions};
use super::quasi_degenerate::qd_nevpt2;
use super::quasi_degenerate_tests::{casci, FORMALDEHYDE};
use super::spectrum::{absorption_lines, qd_nevpt2_spectrum, sc_nevpt2_spectrum};
use crate::correlation::casscf::casci_reference::casci_at_reference_orbitals;
use crate::correlation::casscf::open_shell::reference_from_rohf;
use crate::correlation::casscf::transition_properties::Transition;
use crate::correlation::casscf::{CasscfOptions, SpinPenalty};
use crate::correlation::casci::AbInitioCasciActiveSpace;
use crate::correlation::xtb_correlation_methods::casci::CasciOptions;
use crate::hamiltonian::hartree_fock::{
    build_packed_eris_for_reference, restricted_open_shell_hartree_fock, RhfBasisRepresentation, RhfOptions,
};
use crate::integrals::cholesky_eri::two_step::cholesky_two_step;
use crate::molecule::Molecule;
use crate::properties::dipolemoment::ao_dipole_matrices;

const HARTREE_TO_EV: f64 = 27.211_386_245_988;
const NH2: &str = "3
NH2
N 0.000000 0.000000 0.000000
H 0.000000 0.801900 0.636600
H 0.000000 -0.801900 0.636600
";

fn nevpt_options(roots: usize) -> NevptOptions {
    NevptOptions { factors: FactorSource::Cholesky { threshold: 1.0e-10 }, roots, verbosity: 0, ..NevptOptions::default() }
}

/// `(to, energy/eV, f, D^2, k, |D_k|)` per ORCA line, all from state 0.
/// `energy_tolerance` (eV) is the Behemoth-ORCA energy agreement established
/// for that system, not a property of the spectrum code.
fn check(label: &str, lines: &[Transition], orca: &[(usize, f64, f64, f64, usize, f64)], energy_tolerance: f64) {
    assert_eq!(lines.len(), orca.len(), "{label}: number of lines");
    for (line, &(to, ev, f, d2, k, dk)) in lines.iter().zip(orca) {
        let squared: f64 = line.dipole.iter().map(|d| d * d).sum();
        let energy = line.excitation_energy * HARTREE_TO_EV;
        println!(
            "  {label} {} -> {}: {energy:.6} eV (ORCA {ev:.6})  f {:.9} (ORCA {f:.9}, diff {:+.1e})  D2 {squared:.5} (ORCA {d2:.5})  |D{k}| {:.5} (ORCA {dk:.5})",
            line.from,
            line.to,
            line.oscillator_strength,
            line.oscillator_strength - f,
            line.dipole[k].abs()
        );
        assert_eq!((line.from, line.to), (0, to), "{label}: line order");
        assert!((energy - ev).abs() < energy_tolerance, "{label} 0 -> {to}: energy");
        assert!((line.oscillator_strength - f).abs() < 2.0e-6, "{label} 0 -> {to}: f");
        assert!((squared - d2).abs() < 1.0e-5, "{label} 0 -> {to}: D2");
        assert!((line.dipole[k].abs() - dk).abs() < 1.0e-5, "{label} 0 -> {to}: D component {k}");
    }
}

#[test]
fn closed_shell_sc_and_qd_spectra_match_orca_on_formaldehyde() -> Result<()> {
    let (rhf, reference, cholesky) = casci(FORMALDEHYDE, vec![6, 7, 8], 3)?;
    let qd = qd_nevpt2(&rhf, &reference, &cholesky, &nevpt_options(3))?;
    let mut molecule = Molecule::new(FORMALDEHYDE).charge(0).multi(1).basis("cc-pvdz");
    let dipoles = ao_dipole_matrices(&mut molecule, RhfBasisRepresentation::Spherical)?;
    let sc = sc_nevpt2_spectrum(&reference, &qd.state_specific, &dipoles)?;
    // Each root's energy agrees with ORCA to 5e-8 Eh (qd_nevpt2_matches_orca_on_formaldehyde).
    check("SC", &sc, &[(1, 4.151219, 0.0, 0.0, 2, 0.0), (2, 10.401666, 0.436173525, 1.71158, 2, 1.30828)], 5.0e-6);
    let quasi = qd_nevpt2_spectrum(&reference, &qd, &dipoles)?;
    check("QD", &quasi, &[(1, 4.151248, 0.0, 0.0, 2, 0.0), (2, 10.401723, 0.435955968, 1.71072, 2, 1.30795)], 5.0e-6);

    // Moving the dipole origin adds c S to the AO matrices: a constant on the
    // diagonal of the state dipole matrix, which no orthogonal mixing turns
    // into a transition moment.
    let shifted = [0, 1, 2].map(|k| &dipoles[k] + &(&rhf.overlap * [0.7, -1.3, 2.1][k]));
    let moved = qd_nevpt2_spectrum(&reference, &qd, &shifted)?;
    for (a, b) in quasi.iter().zip(&moved) {
        let worst = (0..3).map(|k| (a.dipole[k] - b.dipole[k]).abs()).fold(0.0, f64::max);
        println!("  QD {} -> {}: dipole change on moving the origin {worst:.1e}", a.from, a.to);
        assert!(worst < 1.0e-10, "the QD transition dipole depends on the origin");
    }
    Ok(())
}

#[test]
fn open_shell_sc_and_qd_spectra_match_orca_on_a_doublet() -> Result<()> {
    let mut molecule = Molecule::new(NH2).charge(0).multi(2).basis("cc-pvdz");
    let scf = RhfOptions { verbosity: 0, basis_representation: RhfBasisRepresentation::Spherical, ..RhfOptions::default() };
    let rohf = restricted_open_shell_hartree_fock(&mut molecule, &scf)?;
    let eris = build_packed_eris_for_reference(&mut molecule, &scf);
    let space = AbInitioCasciActiveSpace::new((2..6).collect()).with_open_shell_occupations(rohf.alpha_electrons, rohf.beta_electrons);
    let rhf = reference_from_rohf(&molecule, &rohf, Some(eris))?;
    let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let mut ci = CasciOptions { build_dense_hamiltonian: false, ..CasciOptions::default() };
    ci.davidson.tolerance = 1.0e-10;
    let options = CasscfOptions {
        active_space: space,
        ci,
        state_weights: vec![1.0 / 3.0; 3],
        spin_penalty: Some(SpinPenalty::default()),
        verbosity: 0,
        ..CasscfOptions::default()
    };
    let reference = casci_at_reference_orbitals(&rhf, eris, &options)?;
    let cholesky = cholesky_two_step(eris, 1.0e-10)?;
    let qd = qd_nevpt2(&rhf, &reference, &cholesky, &nevpt_options(3))?;
    let dipoles = ao_dipole_matrices(&mut molecule, RhfBasisRepresentation::Spherical)?;
    let orca = [(1, 2.266964, 0.003286883, 0.05918, 0, 0.24327), (2, 6.847353, 0.0, 0.0, 0, 0.0)];
    // ORCA's excited open-shell roots differ from PySCF's by up to 5.4e-7 Eh
    // (1.5e-5 eV); Behemoth matches PySCF to 5e-9 Eh
    // (casscf::open_shell_tests, every root of a doublet average).
    check("SC doublet", &sc_nevpt2_spectrum(&reference, &qd.state_specific, &dipoles)?, &orca, 2.0e-5);
    check("QD doublet", &qd_nevpt2_spectrum(&reference, &qd, &dipoles)?, &orca, 2.0e-5);
    Ok(())
}

/// Lines run from the lowest state of each multiplicity to the others of
/// that multiplicity, in ascending energy; the initial state is the lowest at
/// second order even when the CASSCF order differs.
#[test]
fn lines_stay_within_a_multiplicity_and_start_from_its_lowest_state() {
    let dipoles = [0, 1, 2].map(|k| Array2::from_shape_fn((4, 4), |(m, n)| if m == n { 0.0 } else { 0.1 * (k + 1) as f64 }));
    let lines = absorption_lines(&[0.30, -0.10, 0.20, 0.05], &[1, 3, 1, 3], &dipoles);
    let pairs: Vec<(usize, usize, Option<usize>)> = lines.iter().map(|l| (l.from, l.to, l.multiplicity)).collect();
    assert_eq!(pairs, vec![(2, 0, Some(1)), (1, 3, Some(3))]);
    assert!((lines[0].excitation_energy - 0.10).abs() < 1.0e-15);
    let squared = 0.01 + 0.04 + 0.09;
    assert!((lines[1].oscillator_strength - 2.0 / 3.0 * 0.15 * squared).abs() < 1.0e-15);
}
