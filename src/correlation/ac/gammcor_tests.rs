//! External check against GammCor (`~/Programs/GAMMCOR`, commit 8458dd3),
//! test `testjobs/pyscf-tests/test-ac0`.
//!
//! N2 at R = 2.075 bohr, cc-pVDZ (spherical), CASSCF(6,6) with 4 inactive
//! orbitals, from PySCF (`n2_pyscf.py`): E_CAS(PySCF) = -109.090057703102,
//! E_CAS(GammCor, own Cholesky integrals) = -109.09005847, **E_AC0 = -0.15519029**,
//! with pair screening ThrSelAct = 1e-8, ThrQInact = 1e-2 (non-default),
//! ThrQVirt = 1e-7 (GammCor reports 213 pairs). Its alpha = 0 Hamiltonian is the
//! group-product one; ours is Dyall. For the fixed-RDM AC0 they coincide
//! (Matousek et al., JCP 158, 054105 (2023)), which this comparison also tests.
//!
//! GammCor's printed per-block AC0 (`gammcor.out:559-567`; groups 1 inactive,
//! 2 active, 3 virtual, a pair labelled by (receiving group, giving group)):
//!
//! ```text
//! (21)(21) -0.00720443   (22)(21) -0.00193357   (31)(21) -0.00665898
//! (31)(22) -0.01479356   (31)(31) -0.01746074   (32)(21) -0.03228585
//! (32)(22) -0.00467422   (32)(31) -0.02305164   (32)(32) -0.04712730
//! ```
//!
//! Here AC0 comes from the dense path (finite-difference slope of the exact
//! dense integrand), i.e. independently of any production algorithm.

use std::collections::BTreeMap;

use anyhow::Result;
use ndarray::Array2;

use super::full_ac_dense::{integrand_at, zero_coupling_covariance};
use super::integrand::{pair_coulomb_dense, primed_out};
use super::kernel_dense::{dense_kernels, DenseKernels};
use super::mo_factors::MoFactors;
use super::pair_space::{PairScreening, PairSpace, Sector};
use super::reference::AcReference;
use super::response_dense::covariance;
use crate::correlation::casci::AbInitioCasciActiveSpace;
use crate::correlation::casscf::stability::StabilityAction;
use crate::correlation::casscf::{restricted_casscf, CasscfOptions};
use crate::correlation::xtb_correlation_methods::casci::CasciOptions;
use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfBasisRepresentation, RhfOptions};
use crate::integrals::cholesky_eri::two_step::cholesky_two_step;
use crate::molecule::Molecule;

/// R = 2.075 bohr = 1.098042712 Angstrom.
const N2: &str = "2
N2
N 0.000000 0.000000 0.000000
N 0.000000 0.000000 1.098042712
";
const GAMMCOR_AC0: f64 = -0.15519029;
const PYSCF_CASSCF: f64 = -109.090057703102;

/// GammCor's block label of a sector: (receiving group, giving group).
fn label(sector: Sector) -> &'static str {
    match sector {
        Sector::Oa => "21",
        Sector::Aa => "22",
        Sector::Ov => "31",
        Sector::Av => "32",
    }
}

/// `Tr{(G - G0) g}'` split by unordered sector pairs, GammCor-style labels.
fn block_integrand(pairs: &PairSpace, coulomb: &Array2<f64>, g: &Array2<f64>, g0: &Array2<f64>) -> BTreeMap<String, f64> {
    let mut blocks = BTreeMap::new();
    for i in 0..pairs.len() {
        for j in 0..pairs.len() {
            if primed_out(pairs, i, j) {
                continue;
            }
            let (a, b) = (label(pairs.pairs[i].sector), label(pairs.pairs[j].sector));
            let key = if a >= b { format!("({a})({b})") } else { format!("({b})({a})") };
            *blocks.entry(key).or_insert(0.0) += coulomb[(i, j)] * (g[(i, j)] - g0[(i, j)]);
        }
    }
    blocks
}

/// `1/2 W'(0)` per block from `W(h)`, `W(2h)` (`(-3W(0) + 4W(h) - W(2h))/2h`, `W(0) = 0`).
fn ac0_blocks(kernels: &DenseKernels, pairs: &PairSpace, coulomb: &Array2<f64>, step: f64) -> Result<BTreeMap<String, f64>> {
    let g0 = zero_coupling_covariance(kernels)?;
    let at = |alpha: f64| -> Result<BTreeMap<String, f64>> {
        let k_plus = &kernels.zeroth.plus + &(&kernels.first.plus * alpha);
        let k_minus = &kernels.zeroth.minus + &(&kernels.first.minus * alpha);
        Ok(block_integrand(pairs, coulomb, &covariance(&k_plus, &k_minus)?.matrix, &g0))
    };
    let (w1, w2) = (at(step)?, at(2.0 * step)?);
    Ok(w1.iter().map(|(k, v1)| (k.clone(), 0.5 * (4.0 * v1 - w2[k]) / (2.0 * step))).collect())
}

#[test]
fn ac0_matches_gammcor_on_n2_cas_6_6() -> Result<()> {
    let mut molecule = Molecule::new(N2).charge(0).multi(1).basis("cc-pvdz");
    let rhf = restricted_hartree_fock(
        &mut molecule,
        &RhfOptions { verbosity: 0, basis_representation: RhfBasisRepresentation::Spherical, ..RhfOptions::default() },
    )?;
    let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let mut ci = CasciOptions { build_dense_hamiltonian: false, ..CasciOptions::default() };
    ci.davidson.tolerance = 1.0e-10;
    let casscf = restricted_casscf(
        &rhf,
        eris,
        &CasscfOptions {
            active_space: AbInitioCasciActiveSpace::new(vec![4, 5, 6, 7, 8, 9]),
            ci,
            verbosity: 0,
            stability: StabilityAction::Off,
            adaptive_ci_tolerance: false,
            ..CasscfOptions::default()
        },
    )?;
    println!(
        "  N2 CAS(6,6)/cc-pVDZ: E_CASSCF {:.10} (PySCF {PYSCF_CASSCF:.10}, diff {:+.1e}), max|g| {:.1e}",
        casscf.energy,
        casscf.energy - PYSCF_CASSCF,
        casscf.max_gradient
    );
    assert!((casscf.energy - PYSCF_CASSCF).abs() < 1.0e-6, "not the PySCF CASSCF state");

    let factors = cholesky_two_step(eris, 1.0e-10)?;
    let reference = AcReference::from_casscf(&casscf, &rhf.core_hamiltonian, &factors)?;
    let all: Vec<usize> = (0..reference.number_of_orbitals()).collect();
    let g = MoFactors::transform(&factors, &reference.orbitals, &all, &all)?.dense_four_index();
    println!(
        "  natural occupations {:?}",
        reference.active.iter().map(|&t| format!("{:.5}", 2.0 * reference.occupations[t])).collect::<Vec<_>>()
    );

    for (name, screening) in [
        ("GammCor screening (1e-8, 1e-2, 1e-7)", PairScreening::gammcor(1.0e-8, 1.0e-2, 1.0e-7)),
        ("metric 1e-10", PairScreening::metric(1.0e-10)),
    ] {
        let pairs = PairSpace::build_screened(&reference, screening)?;
        let kernels = dense_kernels(&reference, &pairs, &g)?;
        let coulomb = pair_coulomb_dense(&pairs, &g);
        // Richardson on the O(h^2) one-sided slope: (4 E(h/2) - E(h)) / 3.
        let coarse = ac0_blocks(&kernels, &pairs, &coulomb, 1.0e-3)?;
        let fine = ac0_blocks(&kernels, &pairs, &coulomb, 5.0e-4)?;
        let blocks: BTreeMap<String, f64> = fine.iter().map(|(k, v)| (k.clone(), (4.0 * v - coarse[k]) / 3.0)).collect();
        let total: f64 = blocks.values().sum();
        println!("  {name}: {} pairs (dropped {}), AC0 {total:.8}  GammCor {GAMMCOR_AC0:.8}  diff {:+.2e}", pairs.len(), pairs.discarded.len(), total - GAMMCOR_AC0);
        for (key, value) in &blocks {
            println!("    {key} {value:+.8}");
        }
        if name.starts_with("GammCor") {
            assert!((total - GAMMCOR_AC0).abs() < 5.0e-6, "AC0 differs from GammCor by {:.2e}", total - GAMMCOR_AC0);
        }
        let _ = integrand_at;
    }
    Ok(())
}
