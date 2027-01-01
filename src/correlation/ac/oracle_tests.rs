//! Stage 0 gates.
//!
//! * the general double-commutator formula against brute-force commutators of
//!   a full-space determinant expansion, every `(a, b, c, d)`;
//! * the AC reference (re-naturalised, semicanonical, completed densities)
//!   against the densities of that expansion, and the reference energy rebuilt
//!   from them;
//! * the RHF limit: the normalised kernels are exactly singlet TDHF `A +- B`;
//! * the Dyall split on a converged CASSCF: `K^(0)` block diagonal,
//!   `K^(0) + K^(1) = K[H]`, both symmetric.
//!
//! Water/STO-3G with active MOs [3, 4, 5]: inactive [0, 1, 2], virtual [6] --
//! every pair sector occurs, and the full space has only 441 determinants.

use anyhow::Result;
use ndarray::{Array2, Array4};

use super::determinant_oracle::FullSpaceOracle;
use super::kernel_dense::{piece_kernels, HamiltonianPiece};
use super::kernel_general::GeneralKernel;
use super::mo_factors::MoFactors;
use super::pair_space::{PairSpace, Sector};
use super::rdm_completion::CompletedRdms;
use super::reference::AcReference;
use crate::correlation::casci::AbInitioCasciActiveSpace;
use crate::correlation::casscf::casci_reference::casci_at_reference_orbitals;
use crate::correlation::casscf::stability::StabilityAction;
use crate::correlation::casscf::{restricted_casscf, CasscfOptions, CasscfResult};
use crate::correlation::xtb_correlation_methods::casci::CasciOptions;
use crate::hamiltonian::tddft::{build_exact_rhf_response_matrices, ExactSpinChannel};
use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfBasisRepresentation, RhfOptions, RhfResult};
use crate::integrals::cholesky_eri::two_step::cholesky_two_step;
use crate::integrals::cholesky_eri::CholeskyFactors;
use crate::molecule::Molecule;

const WATER: &str = "3
H2O
O 0.000000 0.000000 0.000000
H 0.000000 0.757000 0.587000
H 0.000000 -0.757000 0.587000
";

pub(super) fn water_rhf() -> Result<RhfResult> {
    let mut molecule = Molecule::new(WATER).charge(0).multi(1).basis("sto-3g");
    restricted_hartree_fock(
        &mut molecule,
        &RhfOptions {
            verbosity: 0,
            basis_representation: RhfBasisRepresentation::Cartesian,
            ..RhfOptions::default()
        },
    )
}

/// Essentially exact factors (full rank for 28 AO pairs).
pub(super) fn tight_factors(rhf: &RhfResult) -> Result<CholeskyFactors> {
    cholesky_two_step(rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap(), 1.0e-12)
}

fn cas_options(active: Vec<usize>) -> CasscfOptions {
    let mut ci = CasciOptions { build_dense_hamiltonian: false, ..CasciOptions::default() };
    ci.davidson.tolerance = 1.0e-12;
    CasscfOptions {
        active_space: AbInitioCasciActiveSpace::new(active),
        ci,
        verbosity: 0,
        stability: StabilityAction::Off,
        ..CasscfOptions::default()
    }
}

/// CASSCF options of `casscf/reference_tests.rs` (defaults, stability off).
fn casscf_options(active: Vec<usize>) -> CasscfOptions {
    // Tight CI (as the NEVPT2 reference tests use): the natural orbitals of the
    // canonicalised record are only as exact as the CI re-solved in them.
    let mut ci = CasciOptions { build_dense_hamiltonian: false, ..CasciOptions::default() };
    ci.davidson.tolerance = 1.0e-10;
    CasscfOptions {
        active_space: AbInitioCasciActiveSpace::new(active),
        ci,
        verbosity: 0,
        stability: StabilityAction::Off,
        // canonicalisation takes its natural orbitals from the last iteration's
        // density; with the adaptive CI tolerance that density is loose.
        adaptive_ci_tolerance: false,
        ..CasscfOptions::default()
    }
}

pub(super) fn water_casci(rhf: &RhfResult) -> Result<CasscfResult> {
    let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    casci_at_reference_orbitals(rhf, eris, &cas_options(vec![3, 4, 5]))
}

/// `h` and dense `(pq|rs)` in the basis `orbitals`.
pub(super) fn mo_hamiltonian(rhf: &RhfResult, factors: &CholeskyFactors, orbitals: &Array2<f64>) -> Result<(Array2<f64>, Array4<f64>)> {
    let all: Vec<usize> = (0..orbitals.ncols()).collect();
    let g = MoFactors::transform(factors, orbitals, &all, &all)?.dense_four_index();
    let h = orbitals.t().dot(&rhf.core_hamiltonian).dot(orbitals);
    Ok((h, g))
}

/// `sum h gamma + 1/2 sum g Gamma`.
fn electronic_energy(h: &Array2<f64>, g: &Array4<f64>, gamma: &Array2<f64>, gamma2: &Array4<f64>) -> f64 {
    let one: f64 = h.iter().zip(gamma.iter()).map(|(a, b)| a * b).sum();
    let two: f64 = g.iter().zip(gamma2.iter()).map(|(a, b)| a * b).sum();
    one + 0.5 * two
}

pub(super) fn max_abs_difference<D: ndarray::Dimension>(a: &ndarray::Array<f64, D>, b: &ndarray::Array<f64, D>) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

pub(super) fn oracle_for(casci: &CasscfResult, h: &Array2<f64>, g: &Array4<f64>) -> Result<FullSpaceOracle> {
    let vector: Vec<f64> = casci.ci_vectors.column(0).to_vec();
    FullSpaceOracle::new(h, g, &casci.inactive_orbitals, &casci.active_orbitals, &casci.determinants, &vector)
}

#[test]
fn general_kernel_matches_brute_force_double_commutators() -> Result<()> {
    let rhf = water_rhf()?;
    let factors = tight_factors(&rhf)?;
    let casci = water_casci(&rhf)?;
    let (h, g) = mo_hamiltonian(&rhf, &factors, &casci.molecular_orbitals)?;
    let oracle = oracle_for(&casci, &h, &g)?;
    let (gamma, gamma2) = oracle.densities();

    // The determinant convention: the embedded expansion reproduces the
    // CASSCF code's own active densities, and the CASCI energy.
    let active = &casci.active_orbitals;
    let mut worst_rdm = 0.0_f64;
    for (x, &t) in active.iter().enumerate() {
        for (y, &u) in active.iter().enumerate() {
            worst_rdm = worst_rdm.max((gamma[(t, u)] - casci.rdms.one_particle[(x, y)]).abs());
            for (z, &v) in active.iter().enumerate() {
                for (w, &s) in active.iter().enumerate() {
                    worst_rdm = worst_rdm.max((gamma2[(t, u, v, s)] - casci.rdms.two_particle[(x, y, z, w)]).abs());
                }
            }
        }
    }
    let energy = electronic_energy(&h, &g, &gamma, &gamma2) + rhf.nuclear_repulsion_energy;
    println!("  embedded densities vs CASSCF code: {worst_rdm:.2e}; E {energy:.12} vs CASCI {:.12}", casci.energy);
    assert!(worst_rdm < 1.0e-10, "embedded densities differ from the CASSCF ones by {worst_rdm:.2e}");
    assert!((energy - casci.energy).abs() < 1.0e-9, "energy from the embedded densities is off");

    // Every quadruple, brute force against the formula.
    let n = h.nrows();
    let quadruples: Vec<(usize, usize, usize, usize)> = (0..n * n * n * n)
        .map(|k| (k / (n * n * n), (k / (n * n)) % n, (k / n) % n, k % n))
        .collect();
    let brute = oracle.double_commutators(&quadruples);
    let kernel = GeneralKernel::new(&h, &g, &gamma, &gamma2);
    let mut worst = 0.0_f64;
    let mut largest = 0.0_f64;
    for (&(a, b, c, d), &expected) in quadruples.iter().zip(&brute) {
        let formula = kernel.double_commutator(a, b, c, d);
        worst = worst.max((formula - expected).abs());
        largest = largest.max(expected.abs());
    }
    println!("  {} double commutators: max |formula - brute force| {worst:.2e} (largest element {largest:.3})", quadruples.len());
    assert!(worst < 1.0e-10, "the general double-commutator formula is off by {worst:.2e}");
    Ok(())
}

#[test]
fn completed_reference_densities_match_the_determinant_expansion() -> Result<()> {
    let rhf = water_rhf()?;
    let factors = tight_factors(&rhf)?;
    let casci = water_casci(&rhf)?;
    // The AC reference uses the canonicalised record's orbitals unchanged.
    let reference = AcReference::from_casscf(&casci, &rhf.core_hamiltonian, &factors)?;
    let (h, g) = mo_hamiltonian(&rhf, &factors, &reference.orbitals)?;
    let oracle = oracle_for(&casci, &h, &g)?;
    let (gamma_brute, gamma2_brute) = oracle.densities();

    let rdms = CompletedRdms::new(&reference);
    let gamma_completed = rdms.dense_one_particle();
    let gamma2_completed = rdms.dense_two_particle();
    let d1 = max_abs_difference(&gamma_brute, &gamma_completed);
    let d2 = max_abs_difference(&gamma2_brute, &gamma2_completed);
    println!(
        "  completed vs brute-force densities: gamma {d1:.2e}, Gamma {d2:.2e}; natural occupations {:?}; \
         max |f_ia| {:.2e}; semicanonical residual {:.2e}; natural-orbital residual {:.2e}",
        reference.active.iter().map(|&t| 2.0 * reference.occupations[t]).collect::<Vec<_>>(),
        reference.inactive_virtual_coupling,
        reference.semicanonical_residual,
        reference.natural_orbital_residual
    );
    assert!(d1 < 1.0e-9 && d2 < 1.0e-9, "completed densities differ: {d1:.2e} {d2:.2e}");
    assert!(reference.semicanonical_residual < 1.0e-9, "canonicalised orbitals are not semicanonical");

    let energy = electronic_energy(&h, &g, &gamma_completed, &gamma2_completed) + rhf.nuclear_repulsion_energy;
    println!("  E from completed densities {energy:.12}, CASCI {:.12}", casci.energy);
    assert!((energy - casci.energy).abs() < 1.0e-9);
    Ok(())
}

#[test]
fn rhf_reference_kernels_are_singlet_tdhf() -> Result<()> {
    let rhf = water_rhf()?;
    let factors = tight_factors(&rhf)?;
    let reference = AcReference::from_rhf(&rhf, &factors)?;
    let pairs = PairSpace::build(&reference, 1.0e-10)?;
    assert_eq!(pairs.count(Sector::Ov), pairs.len(), "an RHF reference has only inactive-virtual pairs");
    let (_, g) = mo_hamiltonian(&rhf, &factors, &reference.orbitals)?;
    let full = piece_kernels(&reference, &pairs, &g, HamiltonianPiece::Full)?;
    let zeroth = piece_kernels(&reference, &pairs, &g, HamiltonianPiece::ZerothOrder)?;

    // The oracle: Behemoth's own TDHF singlet builder (pair index i * n_vir + a,
    // the inactive-major order of the Ov sector), fed the same orbital
    // energies and integrals.
    let n_occ = reference.inactive.len();
    let n_mo = reference.number_of_orbitals();
    let n_vir = n_mo - n_occ;
    let eps: Vec<f64> = (0..n_mo).map(|p| reference.fock[(p, p)]).collect();
    let ovov = Array4::from_shape_fn((n_occ, n_vir, n_occ, n_vir), |(i, a, j, b)| g[(i, n_occ + a, j, n_occ + b)]);
    let oovv = Array4::from_shape_fn((n_occ, n_occ, n_vir, n_vir), |(i, j, a, b)| g[(i, j, n_occ + a, n_occ + b)]);
    let tdhf = build_exact_rhf_response_matrices(&eps, n_occ, &ovov, &oovv, ExactSpinChannel::Singlet)?;
    let plus = &tdhf.a + &tdhf.b;
    let minus = &tdhf.a - &tdhf.b;
    let worst = max_abs_difference(&full.plus, &plus).max(max_abs_difference(&full.minus, &minus));
    let mut worst_zeroth = 0.0_f64;
    for (x, pair) in pairs.pairs.iter().enumerate() {
        for y in 0..pairs.len() {
            let gap = if x == y { eps[pair.p] - eps[pair.q] } else { 0.0 };
            worst_zeroth = worst_zeroth.max((zeroth.plus[(x, y)] - gap).abs()).max((zeroth.minus[(x, y)] - gap).abs());
        }
    }
    println!(
        "  RHF: {} pairs; K+- vs tddft A+-B {worst:.2e}; K+-(0) vs diag(eps_a - eps_i) {worst_zeroth:.2e}",
        pairs.len()
    );
    assert!(worst < 1.0e-10 && worst_zeroth < 1.0e-10);
    Ok(())
}

#[test]
fn dyall_split_is_block_diagonal_and_symmetric_for_a_converged_casscf() -> Result<()> {
    let rhf = water_rhf()?;
    let factors = tight_factors(&rhf)?;
    let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let casscf = restricted_casscf(&rhf, eris, &casscf_options(vec![3, 4, 5]))?;
    let reference = AcReference::from_casscf(&casscf, &rhf.core_hamiltonian, &factors)?;
    let pairs = PairSpace::build(&reference, 1.0e-10)?;
    let (_, g) = mo_hamiltonian(&rhf, &factors, &reference.orbitals)?;
    let full = piece_kernels(&reference, &pairs, &g, HamiltonianPiece::Full)?;
    let zeroth = piece_kernels(&reference, &pairs, &g, HamiltonianPiece::ZerothOrder)?;
    let first = piece_kernels(&reference, &pairs, &g, HamiltonianPiece::Perturbation)?;

    // Linearity of the split.
    let split = max_abs_difference(&(&zeroth.plus + &first.plus), &full.plus)
        .max(max_abs_difference(&(&zeroth.minus + &first.minus), &full.minus));

    // Zero-coupling block structure: Aa | one block per inactive (Oa) | one per virtual (Av) | Ov diagonal.
    let block_of = |index: usize| -> (u8, usize) {
        let pair = pairs.pairs[index];
        match pair.sector {
            Sector::Aa => (0, 0),
            Sector::Oa => (1, pair.q),
            Sector::Av => (2, pair.p),
            Sector::Ov => (3, index),
        }
    };
    let mut off_block = 0.0_f64;
    for x in 0..pairs.len() {
        for y in 0..pairs.len() {
            if block_of(x) != block_of(y) {
                // unnormalised (A +- B), like the asymmetry check below
                let weight = (pairs.pairs[x].metric * pairs.pairs[y].metric).sqrt();
                off_block = off_block.max(weight * zeroth.plus[(x, y)].abs()).max(weight * zeroth.minus[(x, y)].abs());
            }
        }
    }
    println!(
        "  CASSCF E {:.10}, max|g| {:.1e}, max|f_ia| {:.1e}; pairs Aa {} Oa {} Av {} Ov {} (dropped {}); \
         split {split:.1e}; K(0) off-block {off_block:.1e}; asymmetry K(0) {:.1e} K(1) {:.1e} K {:.1e}; \
         natural-orbital residual {:.1e}",
        casscf.energy,
        casscf.max_gradient,
        reference.inactive_virtual_coupling,
        pairs.count(Sector::Aa),
        pairs.count(Sector::Oa),
        pairs.count(Sector::Av),
        pairs.count(Sector::Ov),
        pairs.discarded.len(),
        zeroth.asymmetry,
        first.asymmetry,
        full.asymmetry,
        reference.natural_orbital_residual
    );
    // Exact algebraically; rounding scales with the largest element (~1/m).
    let largest = full.plus.iter().chain(full.minus.iter()).fold(0.0_f64, |m, v| m.max(v.abs()));
    assert!(split < 1.0e-10 * largest.max(1.0), "K(0) + K(1) != K: {split:.2e} (largest element {largest:.2e})");
    // Off-block K(0) (inactive-virtual Fock coupling) and the kernel asymmetry
    // (generalised Brillouin theorem) both vanish at a stationary point and are
    // first order in the remaining orbital gradient.
    // The generalised Brillouin theorem makes A and B symmetric at a
    // stationary point. Judge it on the unnormalised A +- B: K divides by
    // sqrt(m_I m_J), which magnifies the O(gradient) residual by up to 1/m for
    // a nearly empty or nearly full active orbital.
    let tolerance = (20.0 * casscf.max_gradient).max(1.0e-8);
    let unnormalised_asymmetry = |k: &Array2<f64>| -> f64 {
        let mut worst = 0.0_f64;
        for (x, left) in pairs.pairs.iter().enumerate() {
            for (y, right) in pairs.pairs.iter().enumerate() {
                worst = worst.max(((k[(x, y)] - k[(y, x)]) * (left.metric * right.metric).sqrt()).abs());
            }
        }
        worst
    };
    let asymmetry = [&zeroth.plus, &zeroth.minus, &full.plus, &full.minus]
        .iter()
        .map(|k| unnormalised_asymmetry(k))
        .fold(0.0, f64::max);
    println!("  unnormalised A+-B asymmetry {asymmetry:.1e} (tolerance {tolerance:.1e})");
    assert!(off_block < tolerance, "K(0) is not block diagonal: {off_block:.2e} (tolerance {tolerance:.1e})");
    assert!(asymmetry < tolerance, "A +- B not symmetric: {asymmetry:.2e}");
    Ok(())
}
