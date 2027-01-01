//! QD-NEVPT2: the transition machinery against the state-specific one it must
//! reduce to, and the effective Hamiltonian against ORCA 6.1.1.
//!
//! ORCA reference:
//! RHF/cc-pVDZ, then `MORead`, CASCI(4,3) (`maxiter 1`), three singlet roots,
//! `PTMethod SC_NEVPT2`, `QDType QD_VanVleck`. Its CASCI energies match PySCF's
//! and Behemoth's to 3e-8 Eh and its state-specific E(2) Behemoth's per-root
//! values to 2e-8 Eh.

use anyhow::Result;
use ndarray::Array2;

use super::active_products::ActiveTensors;
use super::driver::{evaluate_root, root_tensors, OrbitalSpaces};
use super::options::{FactorSource, NevptOptions};
use super::quasi_degenerate::qd_nevpt2;
use super::result::NevptTimings;
use super::root_orbitals::RootCanonicaliser;
use crate::correlation::casci::AbInitioCasciActiveSpace;
use crate::correlation::casscf::casci_reference::casci_at_reference_orbitals;
use crate::correlation::casscf::{CasscfOptions, CasscfResult, SpinPenalty};
use crate::correlation::casscf::strings::ExcitationTable;
use crate::correlation::xtb_correlation_methods::casci::CasciOptions;
use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfBasisRepresentation, RhfOptions, RhfResult};
use crate::integrals::cholesky_eri::two_step::cholesky_two_step;
use crate::integrals::cholesky_eri::CholeskyFactors;
use crate::molecule::Molecule;

pub(super) const FORMALDEHYDE: &str = "4
H2CO
C 0.000000 0.000000 0.000000
O 0.000000 0.000000 1.208000
H 0.000000 0.943000 -0.587000
H 0.000000 -0.943000 -0.587000
";

pub(super) fn casci(xyz: &str, active: Vec<usize>, n_roots: usize) -> Result<(RhfResult, CasscfResult, CholeskyFactors)> {
    let mut molecule = Molecule::new(xyz).charge(0).multi(1).basis("cc-pvdz");
    let rhf = restricted_hartree_fock(
        &mut molecule,
        &RhfOptions { verbosity: 0, basis_representation: RhfBasisRepresentation::Spherical, ..RhfOptions::default() },
    )?;
    let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let mut ci = CasciOptions { build_dense_hamiltonian: false, ..CasciOptions::default() };
    ci.davidson.tolerance = 1.0e-10;
    let reference = casci_at_reference_orbitals(
        &rhf,
        eris,
        &CasscfOptions {
            active_space: AbInitioCasciActiveSpace::new(active),
            ci,
            state_weights: vec![1.0 / n_roots as f64; n_roots],
            spin_penalty: Some(SpinPenalty::default()),
            verbosity: 0,
            ..CasscfOptions::default()
        },
    )?;
    let cholesky = cholesky_two_step(eris, 1.0e-10)?;
    Ok((rhf, reference, cholesky))
}

/// A root's transition densities with itself are its own (overlap 1), for
/// equal and unequal spin counts and an arbitrary normalised vector.
#[test]
fn transition_densities_of_a_root_with_itself_are_its_own() -> Result<()> {
    for (n, n_alpha, n_beta) in [(6, 3, 3), (6, 4, 2)] {
        let n_det = ExcitationTable::build(n, n_alpha)?.len() * ExcitationTable::build(n, n_beta)?.len();
        let mut psi: Vec<f64> = (0..n_det).map(|i| (i as f64 * 0.7318).sin() + 0.1 * (i as f64 * 1.913).cos()).collect();
        let norm = psi.iter().map(|x| x * x).sum::<f64>().sqrt();
        psi.iter_mut().for_each(|x| *x /= norm);
        let own = ActiveTensors::build(&psi, n, n_alpha, n_beta, 4000, true)?;
        let transition = ActiveTensors::transition(&psi, &psi, n, n_alpha, n_beta)?;
        let largest = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
        let worst = [
            largest(&own.gamma, &transition.gamma),
            largest(&own.t2, &transition.t2),
            largest(&own.gam, &transition.gam),
            largest(&own.r2p, &transition.r2p),
            largest(&own.r1t, &transition.r1t),
            largest(&own.r2t, &transition.r2t),
        ];
        println!("  CAS({n},{n_alpha}a{n_beta}b): overlap {:.15}, worst differences {:.2e}", transition.overlap, worst.iter().copied().fold(0.0, f64::max));
        assert!((transition.overlap - 1.0).abs() < 1.0e-12);
        assert!(worst.iter().all(|w| *w < 1.0e-12), "transition densities differ from the state's own: {worst:?}");
    }
    Ok(())
}

/// Every class's coupling of a root to itself equals that class's energy:
/// `-<V m|V m> / D(m) = -N(m) / D(m)`. Checks the coupling formulas, the
/// hole-density overlap terms and the (N+-1) vector overlaps class by class.
#[test]
fn every_class_coupling_of_a_root_to_itself_is_its_energy() -> Result<()> {
    let (rhf, reference, cholesky) = casci(FORMALDEHYDE, vec![6, 7, 8], 3)?;
    let options = NevptOptions { factors: FactorSource::Cholesky { threshold: 1.0e-10 }, verbosity: 0, ..NevptOptions::default() };
    let spaces = OrbitalSpaces::of(&reference, 0)?;
    let canonicaliser = RootCanonicaliser::new(
        &rhf,
        &cholesky,
        &reference.molecular_orbitals,
        &spaces.inactive,
        &spaces.active,
        &spaces.virtuals,
        0,
        true,
    )?;
    let n = spaces.active.len();
    for root in 0..3 {
        let mut timings = NevptTimings::default();
        let tensors = root_tensors(&reference, root, &spaces, &options, &mut timings)?;
        let canonical = canonicaliser.canonicalise(&Array2::from_shape_vec((n, n), tensors.gamma.clone())?)?;
        let (result, couplings) = evaluate_root(
            &reference,
            &spaces,
            root,
            &[root],
            &canonical.orbitals,
            canonical.energies,
            canonical.inactive_fock,
            &cholesky,
            tensors,
            &options,
            timings,
            std::time::Instant::now(),
        )?;
        for class in &result.classes {
            let diff = class.couplings[0] - class.energy;
            println!("  root {root} {:<6} {:<6} energy {:16.12}  self-coupling {:16.12}  diff {diff:+.1e}", class.label, class.class, class.energy, class.couplings[0]);
            assert!(diff.abs() < 1.0e-11 * class.energy.abs().max(1.0e-3), "root {root} {}: {diff:.2e}", class.label);
        }
        assert!((couplings[0] - result.correlation_energy).abs() < 1.0e-11);
    }
    Ok(())
}

/// ORCA 6.1.1 `QD_VanVleck` on formaldehyde CASCI(4,3)/cc-pVDZ, 3 roots.
/// Unsymmetrised H_eff printed to 1e-6: H[0][2] = -0.002134, H[2][0] =
/// +0.000869, root 1 (A2) uncoupled. QD energies and the QD - SS shifts to
/// the digits ORCA prints (1e-14).
#[test]
fn qd_nevpt2_matches_orca_on_formaldehyde() -> Result<()> {
    let (rhf, reference, cholesky) = casci(FORMALDEHYDE, vec![6, 7, 8], 3)?;
    let options = NevptOptions {
        factors: FactorSource::Cholesky { threshold: 1.0e-10 },
        roots: 3,
        verbosity: 1,
        ..NevptOptions::default()
    };
    let result = qd_nevpt2(&rhf, &reference, &cholesky, &options)?;
    let h = &result.effective_hamiltonian;
    // ORCA: state-specific totals (E0 + dE) and QD totals.
    let orca_ss = [
        -113.89767940253574 - 0.29899699938457,
        -113.70548411392139 - 0.33863778646656,
        -113.45746255434470 - 0.35695961883839,
    ];
    let orca_qd = [-114.19667744968899, -114.04412190038799, -113.81442112541446];
    println!("  H[0][2] {:+.6}  ORCA -0.002134   H[2][0] {:+.6}  ORCA +0.000869", h[(0, 2)], h[(2, 0)]);
    // A root's CI vector is fixed only up to sign: compare magnitudes and the
    // sign of the product, which is phase-free.
    assert!((h[(0, 2)].abs() - 0.002134).abs() < 1.0e-6, "|H[0][2]| = {:.7}", h[(0, 2)].abs());
    assert!((h[(2, 0)].abs() - 0.000869).abs() < 1.0e-6, "|H[2][0]| = {:.7}", h[(2, 0)].abs());
    assert!(h[(0, 2)] * h[(2, 0)] < 0.0, "ORCA's two elements have opposite signs");
    assert!(h[(0, 1)].abs() < 1.0e-10 && h[(1, 0)].abs() < 1.0e-10 && h[(1, 2)].abs() < 1.0e-10 && h[(2, 1)].abs() < 1.0e-10, "the A2 root couples");
    for k in 0..3 {
        let ss = result.state_specific[k].total_energy;
        let shift = result.energies[k] - ss;
        let orca_shift = orca_qd[k] - orca_ss[k];
        println!(
            "  root {k}: E(QD) {:.12}  ORCA {:.12}  diff {:+.1e}   shift {shift:+.6e}  ORCA {orca_shift:+.6e}",
            result.energies[k],
            orca_qd[k],
            result.energies[k] - orca_qd[k]
        );
        assert!((result.energies[k] - orca_qd[k]).abs() < 5.0e-8, "root {k}: QD energy");
        assert!((shift - orca_shift).abs() < 2.0e-9, "root {k}: QD shift {shift:.4e} vs ORCA {orca_shift:.4e}");
    }
    Ok(())
}

/// Each class's coupling numerator against the polarisation identity
/// `<V n|V m> = N((n+m)/sqrt2) - N(n)/2 - N(m)/2`, every term from a state's
/// own densities (the validated diagonal path), at fixed integrals and
/// denominators. A norm formula that relies on a symmetry only state
/// densities have fails this while reproducing every diagonal energy (class
/// (0)' did, before the transition densities were symmetrised).
#[test]
fn every_class_coupling_obeys_the_polarisation_identity() -> Result<()> {
    use super::context::NevptContext;
    use super::occupied_factors::OccupiedFactors;
    use super::{class_ij, class_ijr, class_ijrs, class_ir, class_rs, class_rsi};
    let (rhf, reference, cholesky) = casci(FORMALDEHYDE, vec![6, 7, 8], 3)?;
    let options = NevptOptions { factors: FactorSource::Cholesky { threshold: 1.0e-10 }, verbosity: 0, ..NevptOptions::default() };
    let spaces = OrbitalSpaces::of(&reference, 0)?;
    let canonicaliser = RootCanonicaliser::new(&rhf, &cholesky, &reference.molecular_orbitals, &spaces.inactive, &spaces.active, &spaces.virtuals, 0, true)?;
    let n = spaces.active.len();
    let (ket, bra) = (0, 2);
    let mut timings = NevptTimings::default();
    let tensors = root_tensors(&reference, ket, &spaces, &options, &mut timings)?;
    let canonical = canonicaliser.canonicalise(&Array2::from_shape_vec((n, n), tensors.gamma.clone())?)?;
    let factors = OccupiedFactors::from_cholesky(&cholesky, &canonical.orbitals, &spaces.occupied)?;
    let ctx = NevptContext::new(spaces.core.clone(), &spaces.inactive, spaces.active.clone(), spaces.virtuals.clone(), canonical.energies, canonical.inactive_fock, factors, tensors, options.zero_norm);
    let psi = |root: usize| reference.ci_vectors.column(root).to_vec();
    let mixed: Vec<f64> = psi(bra).iter().zip(psi(ket)).map(|(a, b)| (a + b) / 2f64.sqrt()).collect();
    let own = |vector: &[f64]| ActiveTensors::build(vector, n, 2, 2, 4000, true);
    let (sum, of_bra, of_ket) = (own(&mixed)?, own(&psi(bra))?, own(&psi(ket))?);
    let transition = ActiveTensors::transition(&psi(bra), &psi(ket), n, 2, 2)?;
    let classes: [(&str, &dyn Fn(&ActiveTensors) -> f64); 6] = [
        ("Sijrs (0)", &|t| class_ijrs::evaluate(&ctx, &[t]).1[0]),
        ("Sijr (+1)", &|t| class_ijr::evaluate(&ctx, &[t]).1[0]),
        ("Srsi (-1)", &|t| class_rsi::evaluate(&ctx, &[t]).1[0]),
        ("Srs (-2)", &|t| class_rs::evaluate(&ctx, &[t]).1[0]),
        ("Sij (+2)", &|t| class_ij::evaluate(&ctx, &[t]).1[0]),
        ("Sir (0)'", &|t| class_ir::evaluate(&ctx, &[t]).1[0]),
    ];
    let mut failed = Vec::new();
    for (label, class) in classes {
        let direct = class(&transition);
        let polarised = class(&sum) - 0.5 * class(&of_bra) - 0.5 * class(&of_ket);
        println!("  {label:<10} coupling <{bra}|H|{ket}> {direct:+.12}   polarisation {polarised:+.12}   diff {:+.1e}", direct - polarised);
        if (direct - polarised).abs() > 1.0e-11 {
            failed.push(label);
        }
    }
    assert!(failed.is_empty(), "couplings differ from the polarisation identity: {failed:?}");
    Ok(())
}
