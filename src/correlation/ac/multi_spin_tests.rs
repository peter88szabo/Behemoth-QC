//! AC on a singlet + triplet state average, against the single-spin paths at
//! the same orbitals.
//!
//! CASCI at the RHF orbitals of CH2 CAS(6e,6o)/cc-pVDZ, three records:
//! (A) one multi-spin average, 2 singlets + 1 triplet (`spin_blocks`);
//! (B) the 2 singlets alone (the spin-free root path, no blocks);
//! (C) the triplet alone in its `M_s = 1` sector (the spin-orbital path, no
//!     blocks).
//! AC is state-specific and invariant to rotations inside the inactive,
//! active and virtual spaces (each root gets its own natural orbitals and
//! Fock canonicalisation), so A's singlets must equal B and A's triplet C,
//! variant by variant -- B and C never touch the multi-spin code.

use anyhow::Result;

use super::acn::AcnOptions;
use super::driver::restricted_ac_roots;
use super::options::AcOptions;
use super::pair_space::PairScreening;
use super::result::AcResult;
use super::spectrum::ac_spectra;
use crate::correlation::casci::AbInitioCasciActiveSpace;
use crate::correlation::casscf::casci_reference::casci_at_reference_orbitals;
use crate::correlation::casscf::stability::StabilityAction;
use crate::correlation::casscf::{CasscfOptions, SpinBlock};
use crate::correlation::xtb_correlation_methods::casci::CasciOptions;
use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfBasisRepresentation, RhfOptions};
use crate::integrals::cholesky_eri::two_step::cholesky_two_step;
use crate::molecule::Molecule;
use crate::properties::dipolemoment::ao_dipole_matrices;

const HARTREE_TO_EV: f64 = 27.211_386_245_988;
const CH2: &str = "3
CH2
C 0.000000 0.000000 0.000000
H 0.000000 0.992800 0.464300
H 0.000000 -0.992800 0.464300
";

fn variants(r: &AcResult) -> [(&'static str, Option<f64>); 4] {
    [
        ("AC0", r.total_ac0()),
        ("ffAC0", r.total_ffac0()),
        ("ACn", r.total_acn()),
        ("AC1n", r.total_ac1n()),
    ]
}

#[test]
fn singlet_triplet_state_average_matches_the_single_spin_paths() -> Result<()> {
    let mut molecule = Molecule::new(CH2).charge(0).multi(1).basis("cc-pvdz");
    let representation = RhfBasisRepresentation::Spherical;
    let rhf = restricted_hartree_fock(&mut molecule, &RhfOptions { verbosity: 0, basis_representation: representation, ..RhfOptions::default() })?;
    let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let factors = cholesky_two_step(eris, 1.0e-10)?;
    let mut ci = CasciOptions { build_dense_hamiltonian: false, ..CasciOptions::default() };
    ci.davidson.tolerance = 1.0e-10;
    let base = CasscfOptions {
        active_space: AbInitioCasciActiveSpace::new((1..7).collect()),
        ci,
        stability: StabilityAction::Off,
        adaptive_ci_tolerance: false,
        verbosity: 0,
        ..CasscfOptions::default()
    };
    let multi = casci_at_reference_orbitals(
        &rhf,
        eris,
        &CasscfOptions { spin_blocks: SpinBlock::from_orca(&[1, 3], &[2, 1], &[1.0, 1.0])?, ..base.clone() },
    )?;
    let singlets = casci_at_reference_orbitals(&rhf, eris, &CasscfOptions { state_weights: vec![0.5, 0.5], ..base.clone() })?;
    let triplet = casci_at_reference_orbitals(
        &rhf,
        eris,
        &CasscfOptions { active_space: AbInitioCasciActiveSpace::new((1..7).collect()).with_spin_sector(4, 2), ..base.clone() },
    )?;
    let options = AcOptions {
        screening: PairScreening::metric(1.0e-2),
        ffac0: true,
        acn: Some(AcnOptions { max_order: 10, frequency_points: 48, frequency_scale: 1.0 }),
        verbosity: 0,
        ..AcOptions::default()
    };
    let a = restricted_ac_roots(&rhf, &multi, 3, &factors, &options, 0)?;
    let b = restricted_ac_roots(&rhf, &singlets, 2, &factors, &options, 0)?;
    let c = restricted_ac_roots(&rhf, &triplet, 1, &factors, &options, 0)?;
    let references = [(&b[0], "singlet 0"), (&b[1], "singlet 1"), (&c[0], "triplet 0")];

    println!("  {:>10} {:>6} {:>18} {:>18} {:>9}", "state", "AC", "multi-spin", "single-spin", "diff");
    let mut compared = 0;
    for (state, (reference, label)) in references.iter().enumerate() {
        assert!((a[state].reference_energy - reference.reference_energy).abs() < 1.0e-9, "{label}: CASCI energy");
        for ((variant, mine), (_, theirs)) in variants(&a[state]).into_iter().zip(variants(reference)) {
            match (mine, theirs) {
                (Some(x), Some(y)) => {
                    println!("  {:>10} {:>6} {:>18.10} {:>18.10} {:>9.1e}", label, variant, x, y, x - y);
                    assert!((x - y).abs() < 1.0e-8, "{label} {variant}: {x} vs {y}");
                    compared += 1;
                }
                (None, None) => println!(
                    "  {:>10} {:>6} {:>18} {:>18}",
                    label, variant, "unavailable", "unavailable"
                ),
                _ => panic!("{label} {variant}: one path has an energy, the other not"),
            }
        }
    }
    assert!(compared >= 6, "too few variants compared");

    // singlet-triplet gaps at common orbitals, and the spectrum of each manifold
    for (variant, _) in variants(&a[0]) {
        let e = |k: usize| variants(&a[k]).into_iter().find(|(v, _)| *v == variant).and_then(|(_, e)| e);
        if let (Some(s0), Some(t0)) = (e(0), e(2)) {
            println!("  {variant}: E(T0) - E(S0) = {:+.4} eV", (t0 - s0) * HARTREE_TO_EV);
        }
    }
    let ao_dipoles = ao_dipole_matrices(&mut molecule, representation)?;
    let spectra = ac_spectra(&multi, &a, &ao_dipoles)?;
    for spectrum in spectra.iter().filter(|s| s.missing.is_empty()) {
        // two singlets and one triplet: one line, inside the singlet manifold
        assert_eq!(spectrum.lines.len(), 1, "{}", spectrum.variant);
        let line = &spectrum.lines[0];
        assert_eq!(line.multiplicity, Some(1));
        assert_eq!((line.from.min(line.to), line.from.max(line.to)), (0, 1));
        println!("  {} spectrum: {} -> {} {:.4} eV f {:.6}", spectrum.variant, line.from, line.to, line.excitation_energy * HARTREE_TO_EV, line.oscillator_strength);
    }
    Ok(())
}
