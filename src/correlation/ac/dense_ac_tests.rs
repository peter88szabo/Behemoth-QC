//! Stage 1 gates: the dense ERPA path.
//!
//! * the guide's scalar worked example (section 13): integration weights and
//!   signs of `W`, AC0 and the full alpha integral against closed forms;
//! * the RHF limit on water/cc-pVDZ: AC0 = MP2 (Behemoth's own MP2 from the same factors);
//! * the zero-coupling identity on a converged CASSCF: the unsubtracted primed
//!   integrand vanishes at alpha = 0.

use anyhow::Result;
use ndarray::{arr2, Array2, Array4};

use super::full_ac_dense::{dense_ac0_finite_difference, dense_phac, zero_coupling_covariance};
use super::integrand::{pair_coulomb_dense, unsubtracted_integrand};
use super::kernel_dense::{dense_kernels, DenseKernels, PieceKernels};
use super::mo_factors::MoFactors;
use super::pair_space::{Pair, PairSpace, Sector};
use super::reference::AcReference;
use crate::correlation::casci::AbInitioCasciActiveSpace;
use crate::correlation::casscf::stability::StabilityAction;
use crate::correlation::casscf::{restricted_casscf, CasscfOptions};
use crate::correlation::mp2::natural_orbitals::closed_shell_mp2_natural_orbitals_from_factors;
use crate::correlation::xtb_correlation_methods::casci::CasciOptions;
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

fn rhf(basis: &str) -> Result<RhfResult> {
    let mut molecule = Molecule::new(WATER).charge(0).multi(1).basis(basis);
    restricted_hartree_fock(
        &mut molecule,
        &RhfOptions { verbosity: 0, basis_representation: RhfBasisRepresentation::Spherical, ..RhfOptions::default() },
    )
}

fn factors(rhf: &RhfResult) -> Result<CholeskyFactors> {
    cholesky_two_step(rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap(), 1.0e-10)
}

fn dense_integrals(factors: &CholeskyFactors, reference: &AcReference) -> Result<Array4<f64>> {
    let all: Vec<usize> = (0..reference.number_of_orbitals()).collect();
    Ok(MoFactors::transform(factors, &reference.orbitals, &all, &all)?.dense_four_index())
}

#[test]
fn scalar_worked_example_of_the_guide() -> Result<()> {
    // K+ = 1 + 0.4 alpha, K- = 1 - 0.2 alpha, g = 0.1 (guide section 13):
    // G = sqrt((1 - 0.2a)/(1 + 0.4a)), W = 0.1 (G - 1),
    // E_AC0 = -0.015, int W = -0.013002790562.
    let one = |value: f64| arr2(&[[value]]);
    let kernels = DenseKernels {
        zeroth: PieceKernels { plus: one(1.0), minus: one(1.0), asymmetry: 0.0 },
        first: PieceKernels { plus: one(0.4), minus: one(-0.2), asymmetry: 0.0 },
    };
    let pairs = PairSpace {
        pairs: vec![Pair { p: 1, q: 0, metric: 1.0, sector: Sector::Ov }],
        threshold: 0.0,
        discarded: Vec::new(),
        sector_ranges: [(0, 0), (0, 0), (0, 0), (0, 1)],
        inactive_blocks: Vec::new(),
        virtual_blocks: Vec::new(),
        frozen: Vec::new(),
    };
    let g = one(0.1);
    let integral = dense_phac(&kernels, &pairs, &g, 40)?.correlation;
    let ac0 = dense_ac0_finite_difference(&kernels, &pairs, &g, 1.0e-4)?;
    println!("  scalar: int W = {integral:.12} (exact -0.013002790562), AC0 = {ac0:.10} (exact -0.015)");
    assert!((integral + 0.013002790562).abs() < 1.0e-11);
    assert!((ac0 + 0.015).abs() < 1.0e-8);
    Ok(())
}

#[test]
fn rhf_limit_ac0_is_mp2_from_identical_factors() -> Result<()> {
    let rhf = rhf("cc-pvdz")?;
    let factors = factors(&rhf)?;
    let reference = AcReference::from_rhf(&rhf, &factors)?;
    let pairs = PairSpace::build(&reference, 1.0e-10)?;
    let g = dense_integrals(&factors, &reference)?;
    let kernels = dense_kernels(&reference, &pairs, &g)?;
    let pair_coulomb = pair_coulomb_dense(&pairs, &g);

    // AC0 against MP2 from the same factors.
    let mp2 = closed_shell_mp2_natural_orbitals_from_factors(&rhf, &factors)?.correlation_energy;
    let mut ac0 = Vec::new();
    for step in [2.0e-3, 1.0e-3, 5.0e-4] {
        ac0.push((step, dense_ac0_finite_difference(&kernels, &pairs, &pair_coulomb, step)?));
    }
    for (step, value) in &ac0 {
        println!("  RHF water/cc-pVDZ: AC0(h = {step:.0e}) {value:.10}  MP2 {mp2:.10}  diff {:+.2e}", value - mp2);
    }
    let finest = ac0.last().unwrap().1;
    assert!((finest - mp2).abs() < 1.0e-7, "AC0 on an RHF reference must be MP2");

    Ok(())
}

#[test]
fn zero_coupling_identity_on_a_converged_casscf() -> Result<()> {
    let rhf = rhf("sto-3g")?;
    let factors = factors(&rhf)?;
    let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let mut ci = CasciOptions { build_dense_hamiltonian: false, ..CasciOptions::default() };
    ci.davidson.tolerance = 1.0e-10;
    let casscf = restricted_casscf(
        &rhf,
        eris,
        &CasscfOptions {
            active_space: AbInitioCasciActiveSpace::new(vec![3, 4, 5]),
            ci,
            verbosity: 0,
            stability: StabilityAction::Off,
            adaptive_ci_tolerance: false,
            ..CasscfOptions::default()
        },
    )?;
    let reference = AcReference::from_casscf(&casscf, &rhf.core_hamiltonian, &factors)?;
    let pairs = PairSpace::build(&reference, 1.0e-10)?;
    let g = dense_integrals(&factors, &reference)?;
    let kernels: DenseKernels = dense_kernels(&reference, &pairs, &g)?;
    let pair_coulomb = pair_coulomb_dense(&pairs, &g);
    let covariance_zero = zero_coupling_covariance(&kernels)?;
    let unsubtracted = unsubtracted_integrand(&reference, &pairs, &pair_coulomb, &g, &covariance_zero);
    let ac0 = dense_ac0_finite_difference(&kernels, &pairs, &pair_coulomb, 5.0e-4)?;
    println!(
        "  water CAS(4,3)/STO-3G: E_CASSCF {:.10} (max|g| {:.1e}); unsubtracted W(0) {unsubtracted:+.2e}; AC0 (FD) {ac0:.10}",
        casscf.energy, casscf.max_gradient
    );
    assert!(unsubtracted.abs() < 1.0e-6, "the zero-coupling identity fails: {unsubtracted:.2e}");

    // Stability along the path, for the record (finite-alpha phAC may be
    // unstable; that is reported, not repaired).
    for threshold in [1.0e-10, 1.0e-2] {
        let screened = PairSpace::build(&reference, threshold)?;
        let screened_kernels = dense_kernels(&reference, &screened, &g)?;
        let screened_coulomb = pair_coulomb_dense(&screened, &g);
        let zero = zero_coupling_covariance(&screened_kernels)?;
        println!("   metric threshold {threshold:.0e}: {} pairs (dropped {:?})", screened.len(),
            screened.discarded.iter().map(|d| (d.p, d.q, d.metric)).collect::<Vec<_>>());
        for step in 0..=10 {
            let alpha = step as f64 / 10.0;
            let k_minus = &screened_kernels.zeroth.minus + &(&screened_kernels.first.minus * alpha);
            let k_plus = &screened_kernels.zeroth.plus + &(&screened_kernels.first.plus * alpha);
            let lowest = |m: &Array2<f64>| -> f64 {
                crate::correlation::casscf::orbital_subspace::small_eigh(&super::response_dense::symmetrised(m))
                    .map(|(values, _)| values[0])
                    .unwrap_or(f64::NAN)
            };
            let w = super::full_ac_dense::integrand_at(&screened_kernels, &screened, &screened_coulomb, &zero, alpha)
                .map(|(value, _)| format!("{value:+.8}"))
                .unwrap_or_else(|_| "unstable".to_string());
            println!("    alpha {alpha:.1}: lowest K- {:+.4e}  lowest K+ {:+.4e}  W {w}", lowest(&k_minus), lowest(&k_plus));
        }
    }
    Ok(())
}
