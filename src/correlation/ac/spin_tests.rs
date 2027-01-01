//! Spin-orbital AC. The determinant test uses UMP2 and direct integration of the full phAC response.
//!
//! * the spin-resolved active RDMs add up to the CASSCF's spin-summed ones;
//! * the general double-commutator formula, fed spin-orbital quantities,
//!   equals brute-force spin-orbital commutators (open-shell CAS state);
//! * the production spin-orbital kernels equal the dense general formula;
//! * singlet in spin orbitals = spin-free (AC0, ffAC0, ACn);

use anyhow::Result;
use ndarray::{Array2, Array4};

use super::acn::AcnOptions;
use super::driver::{ac_from_reference, restricted_ac};
use super::full_ac_dense::dense_phac;
use super::integrand::pair_coulomb_dense;
use super::kernel_dense::dense_kernels;
use super::kernel_general::GeneralKernel;
use super::kernel_sectors::full_kernels;
use super::mo_factors::MoFactors;
use super::integral_classes::IntegralClass;
use super::options::AcOptions;
use super::pp_dense::{dense_pp_problem, dense_ppac0, PpPairSpace, PpSector};
use super::pair_space::{PairScreening, PairSpace};
use super::reference::AcReference;
use super::spin_rdms::spin_resolved_rdms;
use super::test_systems::{system, N2};
use super::zero_coupling::ZeroCoupling;
use crate::correlation::casci::AbInitioCasciActiveSpace;
use crate::correlation::casscf::casci_reference::casci_at_reference_orbitals;
use crate::correlation::casscf::open_shell::reference_from_rohf;
use crate::correlation::casscf::spin_penalty::SpinPenalty;
use crate::correlation::casscf::stability::StabilityAction;
use crate::correlation::casscf::{restricted_casscf, CasscfOptions, CasscfResult};
use crate::correlation::nevpt2::{sc_nevpt2_roots, NevptOptions};
use crate::correlation::ump2::{unrestricted_mp2, UmpOptions};
use crate::correlation::xtb_correlation_methods::casci::CasciOptions;
use crate::hamiltonian::hartree_fock::{
    build_packed_eris_for_reference, restricted_open_shell_hartree_fock, unrestricted_hartree_fock, RhfBasisRepresentation,
    RhfOptions, RhfResult,
};
use crate::integrals::cholesky_eri::two_step::cholesky_two_step;
use crate::integrals::cholesky_eri::CholeskyFactors;
use crate::molecule::Molecule;

const CH2: &str = "3
CH2
C 0.000000 0.000000 0.000000
H 0.000000 0.992800 0.464300
H 0.000000 -0.992800 0.464300
";
const NH2: &str = "3
NH2
N 0.000000 0.000000 0.000000
H 0.000000 0.801900 0.636600
H 0.000000 -0.801900 0.636600
";

/// ROHF-based open-shell CASSCF (or CASCI at the ROHF orbitals) and factors.
fn open_shell(xyz: &str, basis: &str, multiplicity: usize, active: Vec<usize>, optimise: bool) -> Result<(RhfResult, CasscfResult, CholeskyFactors)> {
    let mut molecule = Molecule::new(xyz).charge(0).multi(multiplicity).basis(basis);
    let options = RhfOptions { verbosity: 0, basis_representation: RhfBasisRepresentation::Spherical, ..RhfOptions::default() };
    let rohf = restricted_open_shell_hartree_fock(&mut molecule, &options)?;
    let eris = build_packed_eris_for_reference(&mut molecule, &options);
    let space = AbInitioCasciActiveSpace::new(active).with_open_shell_occupations(rohf.alpha_electrons, rohf.beta_electrons);
    let reference = reference_from_rohf(&molecule, &rohf, Some(eris))?;
    let eris = reference.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let factors = cholesky_two_step(eris, 1.0e-10)?;
    let mut ci = CasciOptions { build_dense_hamiltonian: false, ..CasciOptions::default() };
    ci.davidson.tolerance = 1.0e-10;
    let options = CasscfOptions {
        active_space: space,
        ci,
        spin_penalty: Some(SpinPenalty::default()),
        stability: StabilityAction::Off,
        adaptive_ci_tolerance: false,
        verbosity: 0,
        ..CasscfOptions::default()
    };
    let casscf = if optimise { restricted_casscf(&reference, &factors, &options)? } else { casci_at_reference_orbitals(&reference, eris, &options)? };
    Ok((reference, casscf, factors))
}

fn max_abs_difference<D: ndarray::Dimension>(a: &ndarray::Array<f64, D>, b: &ndarray::Array<f64, D>) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

#[test]
fn spin_resolved_rdms_add_up_to_the_spin_summed_ones() -> Result<()> {
    let (_, triplet, _) = open_shell(CH2, "cc-pvdz", 3, (1..7).collect(), true)?;
    let n2 = system(N2, "cc-pvdz", Some(vec![4, 5, 6, 7, 8, 9]))?;
    for (label, casscf) in [("CH2 3B1 CAS(6,6)", &triplet), ("N2 CAS(6,6)", n2.casscf.as_ref().unwrap())] {
        let na = casscf.active_orbitals.len();
        let rdms = spin_resolved_rdms(&casscf.determinants, na, &casscf.ci_vectors.column(0).to_vec())?;
        let one = &rdms.one[0] + &rdms.one[1];
        let mut two = Array4::<f64>::zeros((na, na, na, na));
        for s in 0..2 {
            for t in 0..2 {
                two = two + &rdms.two[s][t];
            }
        }
        let d1 = max_abs_difference(&one, &casscf.rdms.one_particle);
        let d2 = max_abs_difference(&two, &casscf.rdms.two_particle);
        let spin = (0..na).map(|t| rdms.one[0][(t, t)] - rdms.one[1][(t, t)]).sum::<f64>();
        println!("  {label}: sum of spin blocks vs CASSCF gamma {d1:.1e}, Gamma {d2:.1e}; tr(gamma^a - gamma^b) = {spin:.10}");
        assert!(d1 < 1.0e-10 && d2 < 1.0e-10);
    }
    Ok(())
}

#[test]
fn general_kernel_is_valid_for_spin_orbitals() -> Result<()> {
    // CH2 3B1 CASCI(6,6)/STO-3G at the ROHF orbitals: 7 MOs, 14 spin orbitals.
    let (rhf, casci, factors) = open_shell(CH2, "sto-3g", 3, (1..7).collect(), false)?;
    let orbitals = &casci.molecular_orbitals;
    let n = orbitals.ncols();
    let all: Vec<usize> = (0..n).collect();
    let g = MoFactors::transform(&factors, orbitals, &all, &all)?.dense_four_index();
    let h = orbitals.t().dot(&rhf.core_hamiltonian).dot(orbitals);
    let oracle = super::determinant_oracle::FullSpaceOracle::new(
        &h,
        &g,
        &casci.inactive_orbitals,
        &casci.active_orbitals,
        &casci.determinants,
        &casci.ci_vectors.column(0).to_vec(),
    )?;
    let m = 2 * n;
    let spin = |p: usize| p / n;
    let h_so = Array2::from_shape_fn((m, m), |(p, q)| if spin(p) == spin(q) { h[(p % n, q % n)] } else { 0.0 });
    let g_so = Array4::from_shape_fn((m, m, m, m), |(p, q, r, s)| {
        if spin(p) == spin(q) && spin(r) == spin(s) {
            g[(p % n, q % n, r % n, s % n)]
        } else {
            0.0
        }
    });
    let (gamma, gamma2) = oracle.spin_orbital_densities();
    let kernel = GeneralKernel::new(&h_so, &g_so, &gamma, &gamma2);
    // M_s-conserving excitations only: the oracle holds one M_s sector, so a
    // spin-flip a+_{p alpha} a_{q beta} has no image there (and the AC pairs
    // are spin-conserving anyway).
    let quadruples: Vec<(usize, usize, usize, usize)> = (0..m.pow(4))
        .map(|k| (k / m.pow(3), (k / m.pow(2)) % m, (k / m) % m, k % m))
        .filter(|&(a, b, c, d)| spin(a) == spin(b) && spin(c) == spin(d))
        .collect();
    let brute = oracle.spin_orbital_double_commutators(&quadruples);
    let mut worst = 0.0_f64;
    let mut largest = 0.0_f64;
    for (&(a, b, c, d), &expected) in quadruples.iter().zip(&brute) {
        worst = worst.max((kernel.double_commutator(a, b, c, d) - expected).abs());
        largest = largest.max(expected.abs());
    }
    println!("  CH2 3B1 CASCI(6,6)/STO-3G, {} spin-orbital double commutators: max |formula - brute force| {worst:.2e} (largest {largest:.3})", quadruples.len());
    assert!(worst < 1.0e-10);
    Ok(())
}

#[test]
fn spin_orbital_kernels_match_the_dense_general_formula() -> Result<()> {
    let (rhf, casscf, factors) = open_shell(CH2, "sto-3g", 3, (1..7).collect(), true)?;
    let reference = AcReference::from_casscf_root_spin_orbital(&rhf, &casscf, 0, &factors, 0)?;
    let pairs = PairSpace::build_screened(&reference, PairScreening::metric(1.0e-6))?;
    let all: Vec<usize> = (0..reference.number_of_orbitals()).collect();
    let mo = MoFactors::transform_for(&factors, &reference, &all, &all)?;
    let dense = dense_kernels(&reference, &pairs, &mo.dense_four_index())?;
    let production = full_kernels(&reference, &pairs, &mo)?;
    let full_plus = &dense.zeroth.plus + &dense.first.plus;
    let full_minus = &dense.zeroth.minus + &dense.first.minus;
    let dp = max_abs_difference(&production.plus, &full_plus);
    let dm = max_abs_difference(&production.minus, &full_minus);
    let active = MoFactors::transform_for(&factors, &reference, &reference.active, &reference.active)?.dense_four_index();
    let zero = ZeroCoupling::build(&reference, &pairs, &active)?;
    let (plus0, minus0) = zero.dense_kernels(pairs.len());
    let z0 = max_abs_difference(&plus0, &dense.zeroth.plus).max(max_abs_difference(&minus0, &dense.zeroth.minus));
    let largest = full_plus.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
    println!(
        "  CH2 3B1 CASSCF(6,6)/STO-3G in spin orbitals: {} pairs; production vs dense K+ {dp:.1e}, K- {dm:.1e} (largest {largest:.2}); \
         zero-coupling blocks vs dense K(0) {z0:.1e}; max|f_ia| {:.1e}",
        pairs.len(),
        reference.inactive_virtual_coupling
    );
    assert!(dp < 1.0e-9 && dm < 1.0e-9);
    assert!(z0 < 1.0e-6, "zero-coupling blocks differ from the dense K(0) by {z0:.2e}");
    Ok(())
}

#[test]
fn spin_orbital_path_reproduces_the_spin_free_singlet() -> Result<()> {
    let n2 = system(N2, "cc-pvdz", Some(vec![4, 5, 6, 7, 8, 9]))?;
    let casscf = n2.casscf.as_ref().unwrap();
    let base = AcOptions {
        screening: PairScreening::metric(1.0e-6),
        ffac0: true,
        acn: Some(AcnOptions { max_order: 10, frequency_points: 48, frequency_scale: 1.0 }),
        verbosity: 0,
        ..AcOptions::default()
    };
    let spin_free = restricted_ac(&n2.rhf, casscf, &n2.factors, &base)?;
    let spin_orbital = restricted_ac(&n2.rhf, casscf, &n2.factors, &AcOptions { spin_orbital: true, ..base.clone() })?;
    println!("  N2 CAS(6,6)/cc-pVDZ: spin-free ({} pairs) vs spin orbitals ({} pairs)", spin_free.pairs, spin_orbital.pairs);
    let rows = [
        ("AC0", spin_free.ac0.unwrap(), spin_orbital.ac0.unwrap()),
        ("ffAC0", spin_free.ffac0.unwrap().correlation, spin_orbital.ffac0.unwrap().correlation),
        ("pp IIIa", spin_free.ffac0.unwrap().pp_iiia, spin_orbital.ffac0.unwrap().pp_iiia),
        ("ACn(10)", spin_free.acn.as_ref().unwrap().correlation(), spin_orbital.acn.as_ref().unwrap().correlation()),
    ];
    let mut worst = 0.0_f64;
    for (label, a, b) in rows {
        println!("  {label:<8} {a:+.12} {b:+.12} {:+.1e}", b - a);
        worst = worst.max((a - b).abs());
    }
    assert!(worst < 1.0e-8, "spin-orbital and spin-free AC differ by {worst:e}");
    Ok(())
}

#[test]
fn uhf_limit_ac0_is_ump2_and_acn_converges_to_phac() -> Result<()> {
    let mut molecule = Molecule::new(NH2).charge(0).multi(2).basis("cc-pvdz");
    let options = RhfOptions { verbosity: 0, basis_representation: RhfBasisRepresentation::Spherical, ..RhfOptions::default() };
    let uhf = unrestricted_hartree_fock(&mut molecule, &options)?;
    let eris = build_packed_eris_for_reference(&mut molecule, &options);
    let factors = cholesky_two_step(&eris, 1.0e-10)?;
    let ump2 = unrestricted_mp2(&uhf, &eris, &UmpOptions { frozen_alpha_occupied_orbitals: 0, frozen_beta_occupied_orbitals: 0, ..UmpOptions::default() })?;
    let nodes = 21;
    let reference = AcReference::from_uhf(&uhf)?;
    let pairs = PairSpace::build_screened(&reference, PairScreening::metric(1.0e-10))?;
    let all: Vec<usize> = (0..reference.number_of_orbitals()).collect();
    let g = MoFactors::transform_for(&factors, &reference, &all, &all)?.dense_four_index();
    let dense = dense_kernels(&reference, &pairs, &g)?;
    let coulomb = pair_coulomb_dense(&pairs, &g).mapv(|v| v * reference.convention.energy_scale());
    let phac = dense_phac(&dense, &pairs, &coulomb, nodes)?.correlation;
    let ac = ac_from_reference(
        reference,
        &factors,
        &AcOptions {
            screening: PairScreening::metric(1.0e-10),
            acn: Some(AcnOptions { max_order: 30, frequency_points: 48, frequency_scale: 1.0 }),
            verbosity: 0,
            ..AcOptions::default()
        },
    )?;
    let ac0 = ac.ac0.unwrap();
    let acn = ac.acn.as_ref().unwrap();
    println!("  NH2 2B1 UHF/cc-pVDZ (<S^2> = {:.4}), {} spin-orbital pairs", uhf.spin_squared, ac.pairs);
    println!("  {:<46} {:>18} {:>18} {:>10}", "quantity", "Behemoth existing", "AC (spin orbitals)", "diff");
    println!("  {:<46} {:>18.12} {:>18.12} {:>+10.1e}", "UMP2 correlation vs AC0", ump2.correlation_energy, ac0, ac0 - ump2.correlation_energy);
    assert!((ac0 - ump2.correlation_energy).abs() < 1.0e-8, "AC0 on UHF must be UMP2");
    // ACn converges to it (slowly for this doublet, ~0.84 per order)
    let gaps: Vec<f64> = [10, 20, 30].iter().map(|&n| (acn.acn[n - 1] - phac).abs()).collect();
    assert!(gaps[0] > gaps[1] && gaps[1] > gaps[2] && gaps[2] < 1.0e-6, "ACn must approach the phAC limit: {gaps:?}");
    Ok(())
}

/// Open-shell CASSCF references: AC0, ffAC0 and ACn run in spin orbitals;
/// ACn(1) = AC0, production spin-orbital pp IIIa = dense pp IIIa; SC-NEVPT2
/// beside them.
#[test]
fn open_shell_casscf_references_are_internally_consistent() -> Result<()> {
    let options = AcOptions {
        screening: PairScreening::metric(1.0e-6),
        ffac0: true,
        acn: Some(AcnOptions { max_order: 10, frequency_points: 48, frequency_scale: 1.0 }),
        verbosity: 0,
        ..AcOptions::default()
    };
    println!(
        "  {:<18} {:>8} {:>16} {:>9} {:>16} {:>9} {:>16} {:>16} {:>16}",
        "system", "<S^2>", "AC0", "ACn1-AC0", "pp IIIa prod.", "vs dense", "ffAC0", "ACn(10)", "SC-NEVPT2 E(2)"
    );
    for (label, xyz, multiplicity, active) in [("CH2 3B1 CAS(6,6)", CH2, 3, (1..7).collect::<Vec<_>>()), ("NH2 2B1 CAS(5,4)", NH2, 2, (2..6).collect())] {
        let (rhf, casscf, factors) = open_shell(xyz, "cc-pvdz", multiplicity, active, true)?;
        let result = restricted_ac(&rhf, &casscf, &factors, &options)?;
        let reference = AcReference::from_casscf_root_spin_orbital(&rhf, &casscf, 0, &factors, 0)?;
        let all: Vec<usize> = (0..reference.number_of_orbitals()).collect();
        let g = MoFactors::transform_for(&factors, &reference, &all, &all)?.dense_four_index();
        let pp_pairs = PpPairSpace::build_sectors(&reference, 1.0e-6, &[PpSector::Va, PpSector::Ao]);
        let problem = dense_pp_problem(&reference, &pp_pairs, &g)?;
        let dense = dense_ppac0(&pp_pairs, &problem)?.classes.get(&IntegralClass::IIIa).copied().unwrap_or(0.0);
        let ff = result.ffac0.unwrap();
        let acn = result.acn.as_ref().unwrap();
        let nevpt2 = sc_nevpt2_roots(&rhf, &casscf, &factors, &NevptOptions { roots: 1, verbosity: 0, ..NevptOptions::default() })?;
        println!(
            "  {label:<18} {:>8.4} {:>16.10} {:>+9.1e} {:>16.10} {:>+9.1e} {:>16.10} {:>16.10} {:>16.10}",
            casscf.state_spin_squared[0],
            result.ac0.unwrap(),
            acn.acn[0] - result.ac0.unwrap(),
            ff.pp_iiia,
            ff.pp_iiia - dense,
            ff.correlation,
            acn.correlation(),
            nevpt2[0].correlation_energy
        );
        assert!((acn.acn[0] - result.ac0.unwrap()).abs() < 1.0e-9, "{label}: ACn(1) differs from AC0");
        assert!((ff.pp_iiia - dense).abs() < 1.0e-9, "{label}: spin-orbital pp IIIa differs from the dense path");
    }
    Ok(())
}

/// Closed-shell (M_s = 0) CASSCF with the S^2 penalty aimed at `target_spin`.
fn m_s_zero_casscf(xyz: &str, active: Vec<usize>, target_spin: f64) -> Result<(RhfResult, CasscfResult, CholeskyFactors)> {
    let mut molecule = Molecule::new(xyz).charge(0).multi(1).basis("cc-pvdz");
    let rhf = crate::hamiltonian::hartree_fock::restricted_hartree_fock(
        &mut molecule,
        &RhfOptions { verbosity: 0, basis_representation: RhfBasisRepresentation::Spherical, ..RhfOptions::default() },
    )?;
    let factors = cholesky_two_step(rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap(), 1.0e-10)?;
    let mut ci = CasciOptions { build_dense_hamiltonian: false, ..CasciOptions::default() };
    ci.davidson.tolerance = 1.0e-10;
    let casscf = restricted_casscf(
        &rhf,
        &factors,
        &CasscfOptions {
            active_space: AbInitioCasciActiveSpace::new(active),
            ci,
            spin_penalty: Some(SpinPenalty { target_spin: Some(target_spin), ..SpinPenalty::default() }),
            stability: StabilityAction::Off,
            adaptive_ci_tolerance: false,
            verbosity: 0,
            ..CasscfOptions::default()
        },
    )?;
    Ok((rhf, casscf, factors))
}

/// CH2 3B1 as the M_s = 1 (high-spin, ROHF-based) and the M_s = 0 component,
/// and the vertical 1A1 - 3B1 gap. The spin-orbital ERPA is not spin-adapted,
/// so the two triplet components need not give the same AC energy: this
/// measures that spin contamination of the approximation.
#[test]
fn methylene_triplet_components_and_singlet_triplet_gap() -> Result<()> {
    const HARTREE_TO_EV: f64 = 27.211_386_245_988;
    let options = AcOptions {
        screening: PairScreening::metric(1.0e-2),
        ffac0: true,
        acn: Some(AcnOptions { max_order: 10, frequency_points: 48, frequency_scale: 1.0 }),
        verbosity: 0,
        ..AcOptions::default()
    };
    let nevpt = |rhf: &RhfResult, cas: &CasscfResult, f: &CholeskyFactors| -> Result<f64> {
        Ok(sc_nevpt2_roots(rhf, cas, f, &NevptOptions { roots: 1, verbosity: 0, ..NevptOptions::default() })?[0].total_energy)
    };
    let acn = |r: &super::result::AcResult| r.reference_energy + r.acn.as_ref().unwrap().correlation();
    let (t1_rhf, t1, t1_f) = open_shell(CH2, "cc-pvdz", 3, (1..7).collect(), true)?;
    let (t0_rhf, t0, t0_f) = m_s_zero_casscf(CH2, (1..7).collect(), 1.0)?;
    let (s_rhf, s0, s_f) = m_s_zero_casscf(CH2, (1..7).collect(), 0.0)?;
    let t1_ac = restricted_ac(&t1_rhf, &t1, &t1_f, &options)?;
    let t0_ac = restricted_ac(&t0_rhf, &t0, &t0_f, &options)?;
    let s_ac = restricted_ac(&s_rhf, &s0, &s_f, &options)?;
    let (t1_n, t0_n, s_n) = (nevpt(&t1_rhf, &t1, &t1_f)?, nevpt(&t0_rhf, &t0, &t0_f)?, nevpt(&s_rhf, &s0, &s_f)?);
    let ev = |a: f64, b: f64| (a - b) * HARTREE_TO_EV;
    println!(
        "  CH2 cc-pVDZ CAS(6,6): <S^2> triplet M_s=1 {:.4}, triplet M_s=0 {:.4}, singlet {:.2e}",
        t1.state_spin_squared[0], t0.state_spin_squared[0], s0.state_spin_squared[0]
    );
    println!("  {:<10} {:>22} {:>16}", "method", "T(M_s=0) - T(M_s=1)", "S - T(M_s=1)");
    let rows = [
        ("CASSCF", t0_ac.reference_energy, t1_ac.reference_energy, s_ac.reference_energy),
        ("AC0", t0_ac.total_ac0().unwrap(), t1_ac.total_ac0().unwrap(), s_ac.total_ac0().unwrap()),
        ("ffAC0", t0_ac.total_ffac0().unwrap(), t1_ac.total_ffac0().unwrap(), s_ac.total_ffac0().unwrap()),
        ("ACn(10)", acn(&t0_ac), acn(&t1_ac), acn(&s_ac)),
        ("SC-NEVPT2", t0_n, t1_n, s_n),
    ];
    for (label, t0e, t1e, se) in rows {
        println!("  {label:<10} {:>19.4} eV {:>13.4} eV", ev(t0e, t1e), ev(se, t1e));
    }
    assert!((t0.state_spin_squared[0] - 2.0).abs() < 1.0e-6 && s0.state_spin_squared[0].abs() < 1.0e-6);
    assert!(ev(t0_ac.reference_energy, t1_ac.reference_energy).abs() < 1.0e-4, "the two CASSCF triplet components must be degenerate");
    Ok(())
}
