//! AC absorption spectra: CASSCF transition dipoles with AC energies, checked
//! line by line against the CASSCF spectrum's dipoles (same transition
//! densities, independently built in `casscf::transition_properties`) and the
//! AC energies of each root.

use anyhow::Result;

use super::acn::AcnOptions;
use super::driver::restricted_ac_roots;
use super::options::AcOptions;
use super::pair_space::PairScreening;
use super::spectrum::ac_spectra;
use crate::correlation::casci::AbInitioCasciActiveSpace;
use crate::correlation::casscf::stability::StabilityAction;
use crate::correlation::casscf::{absorption_spectrum, restricted_casscf, CasscfOptions};
use crate::correlation::xtb_correlation_methods::casci::CasciOptions;
use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfBasisRepresentation, RhfOptions};
use crate::integrals::cholesky_eri::two_step::cholesky_two_step;
use crate::molecule::Molecule;
use crate::properties::dipolemoment::ao_dipole_matrices;

const HARTREE_TO_EV: f64 = 27.211_386_245_988;
const FORMALDEHYDE: &str = "4
formaldehyde
C 0.000000 0.000000 0.000000
O 0.000000 0.000000 1.208000
H 0.000000 0.943000 -0.587000
H 0.000000 -0.943000 -0.587000
";

#[test]
fn ac_spectra_pair_casscf_dipoles_with_ac_energies() -> Result<()> {
    let mut molecule = Molecule::new(FORMALDEHYDE).charge(0).multi(1).basis("cc-pvdz");
    let representation = RhfBasisRepresentation::Spherical;
    let rhf = restricted_hartree_fock(&mut molecule, &RhfOptions { verbosity: 0, basis_representation: representation, ..RhfOptions::default() })?;
    let factors = cholesky_two_step(rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap(), 1.0e-10)?;
    let mut ci = CasciOptions { build_dense_hamiltonian: false, ..CasciOptions::default() };
    ci.davidson.tolerance = 1.0e-10;
    let sa = restricted_casscf(
        &rhf,
        &factors,
        &CasscfOptions {
            active_space: AbInitioCasciActiveSpace::new(vec![6, 7, 8]),
            ci,
            state_weights: vec![1.0 / 3.0; 3],
            verbosity: 0,
            stability: StabilityAction::Off,
            adaptive_ci_tolerance: false,
            ..CasscfOptions::default()
        },
    )?;
    let options = AcOptions {
        screening: PairScreening::metric(1.0e-6),
        ffac0: true,
        acn: Some(AcnOptions { max_order: 10, frequency_points: 48, frequency_scale: 1.0 }),
        verbosity: 0,
        ..AcOptions::default()
    };
    let results = restricted_ac_roots(&rhf, &sa, 3, &factors, &options, 0)?;
    let ao_dipoles = ao_dipole_matrices(&mut molecule, representation)?;
    let spectra = ac_spectra(&sa, &results, &ao_dipoles)?;
    let casscf_lines = absorption_spectrum(&sa, &ao_dipoles)?;

    println!("  {:>6} {:>9} {:>11} {:>12} {:>10} {:>10}", "AC", "line", "dE / eV", "f", "|D| AC", "|D| CASSCF");
    for line in &casscf_lines {
        let d = line.dipole.iter().map(|x| x * x).sum::<f64>().sqrt();
        println!("  {:>6} {:>4} -> {} {:>11.6} {:>12.9} {:>10.6} {:>10.6}", "CASSCF", line.from, line.to, line.excitation_energy * HARTREE_TO_EV, line.oscillator_strength, d, d);
    }
    let mut checked = 0;
    for spectrum in &spectra {
        if !spectrum.missing.is_empty() {
            println!(
                "  {:>6}  no spectrum: no energy on root(s) {:?} (missing or unconverged series)",
                spectrum.variant, spectrum.missing
            );
            assert!(spectrum.lines.is_empty());
            continue;
        }
        let energy = |root: usize| -> f64 {
            let r = &results[root];
            match spectrum.variant {
                "AC0" => r.total_ac0().unwrap(),
                "ffAC0" => r.total_ffac0().unwrap(),
                "ACn" => r.reference_energy + r.acn.as_ref().unwrap().correlation(),
                _ => {
                    let a = r.acn.as_ref().unwrap();
                    r.reference_energy + a.ac1n[a.ac1n.len() - 1]
                }
            }
        };
        assert_eq!(spectrum.lines.len(), 2, "{}: two singlet lines from the lowest state", spectrum.variant);
        for line in &spectrum.lines {
            // the same pair in the CASSCF table (which runs from root 0)
            let other = if line.from == 0 { line.to } else { line.from };
            let reference = casscf_lines.iter().find(|l| l.to == other).expect("CASSCF line");
            let d_ac = line.dipole.iter().map(|x| x * x).sum::<f64>().sqrt();
            let d_casscf = reference.dipole.iter().map(|x| x * x).sum::<f64>().sqrt();
            let delta = energy(line.to) - energy(line.from);
            println!(
                "  {:>6} {:>4} -> {} {:>11.6} {:>12.9} {:>10.6} {:>10.6}",
                spectrum.variant,
                line.from,
                line.to,
                line.excitation_energy * HARTREE_TO_EV,
                line.oscillator_strength,
                d_ac,
                d_casscf
            );
            if line.from == 0 {
                for k in 0..3 {
                    assert!((line.dipole[k] - reference.dipole[k]).abs() < 1.0e-10, "{}: dipole component {k}", spectrum.variant);
                }
            } else {
                assert!((d_ac - d_casscf).abs() < 1.0e-10);
            }
            assert!((line.excitation_energy - delta).abs() < 1.0e-12, "{}: excitation energy", spectrum.variant);
            assert!(line.excitation_energy > 0.0);
            let expected = 2.0 / 3.0 * delta * d_ac * d_ac;
            assert!((line.oscillator_strength - expected).abs() < 1.0e-14, "{}: oscillator strength", spectrum.variant);
            checked += 1;
        }
    }
    assert!(spectra.iter().any(|s| s.variant == "AC0" && s.missing.is_empty()), "no AC0 spectrum");
    assert!(spectra.iter().any(|s| s.variant == "ffAC0" && s.missing.is_empty()), "no ffAC0 spectrum");
    assert!(checked >= 4);

    // Reuse the same CASSCF transition dipoles with deliberately different
    // order diagnostics. One failed variant must not hide another's lines.
    let mut synthetic = results.clone();
    for r in &mut synthetic {
        let n = r.acn.as_ref().unwrap().order_traces.len();
        let approved = Some(super::AcnStatus::Converged {
            order: n,
            last_increment: 0.0,
        });
        r.acn_status = approved;
        r.ac1n_status = approved;
    }
    for bad in [
        None,
        Some(super::AcnStatus::Unconverged {
            order: 10,
            last_increment: 2e-6,
            tail_estimate: None,
        }),
        Some(super::AcnStatus::Diverging {
            order: 10,
            growth: 1.2,
        }),
    ] {
        let mut cases = synthetic.clone();
        cases[1].ac1n_status = bad;
        let variants = ac_spectra(&sa, &cases, &ao_dipoles)?;
        let find = |name| variants.iter().find(|s| s.variant == name).unwrap();
        assert_eq!(find("AC1n").missing, vec![1]);
        assert!(find("AC1n").lines.is_empty());
        assert_eq!(find("ACn").lines.len(), 2);
    }
    Ok(())
}
