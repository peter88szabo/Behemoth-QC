//! Stage 3 gates: the factor-based production path.
//!
//! * `kernel_sectors::full_kernels` equals the dense general-formula `K[H]`
//!   element by element (CASSCF water, N2; RHF water/cc-pVDZ);
//! * production AC0 (K^(1) = K[H] - K^(0) from factors) = GammCor on N2 and
//!   MP2 on RHF;
//! * ACn(n = 1) = AC0 to quadrature accuracy; ACn converges with the order to
//!   the dense phAC where the series and the response are stable, and on RHF to
//!   the dense phAC integral;
//! * the production ACn (`acn_modes`: mode basis, frequency batches) equals the
//!   pair-basis reference recursion (`acn`) order by order, for one frequency
//!   per batch and for all frequencies in one batch.

use anyhow::Result;
use ndarray::Array2;

use super::ac0::ac0_energy;
use super::acn::{acn_energy, AcnOptions};
use super::acn_modes::acn_energy_modes;
use super::mode_basis::ModeKernels;
use super::full_ac_dense::dense_phac;
use super::integrand::pair_coulomb_dense;
use super::kernel_dense::{piece_kernels, HamiltonianPiece};
use super::kernel_sectors::{full_kernels, SectorKernels};
use super::mo_factors::MoFactors;
use super::pair_space::{PairScreening, PairSpace};
use super::reference::AcReference;
use super::test_systems::{reference_of, system, System, N2, WATER};
use super::zero_coupling::ZeroCoupling;
use crate::correlation::mp2::natural_orbitals::closed_shell_mp2_natural_orbitals_from_factors;

/// The production ingredients for one system and screening.
struct Production {
    reference: AcReference,
    pairs: PairSpace,
    zero: ZeroCoupling,
    kernels: SectorKernels,
    first_plus: Array2<f64>,
    first_minus: Array2<f64>,
}

fn production(system: &System, screening: PairScreening) -> Result<Production> {
    let reference = reference_of(system)?;
    let pairs = PairSpace::build_screened(&reference, screening)?;
    let all: Vec<usize> = (0..reference.number_of_orbitals()).collect();
    let factors = MoFactors::transform(&system.factors, &reference.orbitals, &all, &all)?;
    let active_integrals =
        MoFactors::transform(&system.factors, &reference.orbitals, &reference.active, &reference.active)?.dense_four_index();
    let zero = ZeroCoupling::build(&reference, &pairs, &active_integrals)?;
    let kernels = full_kernels(&reference, &pairs, &factors)?;
    let (plus0, minus0) = zero.dense_kernels(pairs.len());
    let first_plus = &kernels.plus - &plus0;
    let first_minus = &kernels.minus - &minus0;
    Ok(Production { reference, pairs, zero, kernels, first_plus, first_minus })
}

fn max_abs(a: &Array2<f64>) -> f64 {
    a.iter().fold(0.0, |m, v| m.max(v.abs()))
}

/// Sector kernels against the dense general formula, relative to the largest element.
fn check_kernels(label: &str, system: &System, screening: PairScreening) -> Result<()> {
    let production = production(system, screening)?;
    let all: Vec<usize> = (0..production.reference.number_of_orbitals()).collect();
    let g = MoFactors::transform(&system.factors, &production.reference.orbitals, &all, &all)?.dense_four_index();
    let dense = piece_kernels(&production.reference, &production.pairs, &g, HamiltonianPiece::Full)?;
    let scale = max_abs(&dense.plus).max(max_abs(&dense.minus));
    let diff_plus = max_abs(&(&production.kernels.plus - &dense.plus));
    let diff_minus = max_abs(&(&production.kernels.minus - &dense.minus));
    let diff_coulomb = max_abs(&(&production.kernels.pair_coulomb - &pair_coulomb_dense(&production.pairs, &g)));
    println!(
        "  {label}: {} pairs; sector vs dense K+ {diff_plus:.1e}, K- {diff_minus:.1e} (largest element {scale:.2e}); g {diff_coulomb:.1e}",
        production.pairs.len()
    );
    assert!(diff_plus < 1.0e-10 * scale.max(1.0) && diff_minus < 1.0e-10 * scale.max(1.0) && diff_coulomb < 1.0e-10);
    Ok(())
}

#[test]
fn sector_kernels_equal_the_dense_general_formula() -> Result<()> {
    check_kernels("water CAS(4,3)/STO-3G", &system(WATER, "sto-3g", Some(vec![3, 4, 5]))?, PairScreening::metric(1.0e-10))?;
    check_kernels("RHF water/cc-pVDZ", &system(WATER, "cc-pvdz", None)?, PairScreening::metric(1.0e-10))?;
    check_kernels(
        "N2 CAS(6,6)/cc-pVDZ",
        &system(N2, "cc-pvdz", Some(vec![4, 5, 6, 7, 8, 9]))?,
        PairScreening::gammcor(1.0e-8, 1.0e-2, 1.0e-7),
    )?;
    Ok(())
}

#[test]
fn production_ac0_and_acn_on_n2_and_rhf_water() -> Result<()> {
    // N2: production AC0 against GammCor; ACn(1) against AC0; the order series.
    let n2 = system(N2, "cc-pvdz", Some(vec![4, 5, 6, 7, 8, 9]))?;
    let p = production(&n2, PairScreening::gammcor(1.0e-8, 1.0e-2, 1.0e-7))?;
    let ac0 = ac0_energy(&p.zero, &p.pairs, &p.first_plus, &p.first_minus, &p.kernels.pair_coulomb)?.correlation;
    println!("  N2 CAS(6,6): production AC0 {ac0:.10}  GammCor -0.15519029  diff {:+.1e}", ac0 + 0.15519029);
    assert!((ac0 + 0.15519029).abs() < 2.0e-7);
    for points in [18, 48] {
        let options = AcnOptions { max_order: 10, frequency_points: points, frequency_scale: 1.0 };
        let acn = acn_energy(&p.zero, &p.pairs, &p.first_plus, &p.first_minus, &p.kernels.scaled_factors, &options)?;
        println!("  N2 ACn, {points} frequencies: ACn(1) {:.10}  (AC0 diff {:+.1e})", acn.acn[0], acn.acn[0] - ac0);
        for (k, (value, ac1n)) in acn.acn.iter().zip(&acn.ac1n).enumerate() {
            println!("    n = {:>2}: order trace {:+.10}  ACn {value:.10}  AC1n {ac1n:.10}", k + 1, acn.order_traces[k]);
        }
        if points == 48 {
            assert!((acn.acn[0] - ac0).abs() < 1.0e-8, "ACn(1) must equal AC0");
        }
    }

    // RHF water/cc-pVDZ: AC0 = MP2, ACn approaches the dense phAC integral.
    let water = system(WATER, "cc-pvdz", None)?;
    let p = production(&water, PairScreening::metric(1.0e-10))?;
    let ac0 = ac0_energy(&p.zero, &p.pairs, &p.first_plus, &p.first_minus, &p.kernels.pair_coulomb)?.correlation;
    let mp2 = closed_shell_mp2_natural_orbitals_from_factors(&water.rhf, &water.factors)?.correlation_energy;
    let acn = acn_energy(
        &p.zero,
        &p.pairs,
        &p.first_plus,
        &p.first_minus,
        &p.kernels.scaled_factors,
        &AcnOptions { max_order: 16, frequency_points: 48, frequency_scale: 1.0 },
    )?;
    let all: Vec<usize> = (0..p.reference.number_of_orbitals()).collect();
    let g = MoFactors::transform(&water.factors, &p.reference.orbitals, &all, &all)?.dense_four_index();
    let dense = super::kernel_dense::dense_kernels(&p.reference, &p.pairs, &g)?;
    let phac = dense_phac(&dense, &p.pairs, &pair_coulomb_dense(&p.pairs, &g), 21)?.correlation;
    println!("  RHF water/cc-pVDZ: production AC0 {ac0:.12}  MP2 {mp2:.12}  diff {:+.1e}", ac0 - mp2);
    for (k, value) in acn.acn.iter().enumerate() {
        println!("    n = {:>2}: ACn {value:.12}  (phAC {phac:.12}, diff {:+.1e})", k + 1, value - phac);
    }
    assert!((ac0 - mp2).abs() < 1.0e-9);
    assert!((acn.acn[0] - ac0).abs() < 1.0e-8);
    assert!((acn.correlation() - phac).abs() < 1.0e-6, "ACn must converge to the dense phAC integral on an RHF reference");
    Ok(())
}

#[test]
fn acn_converges_to_the_dense_phac_on_a_stable_cas_reference() -> Result<()> {
    // Water CAS(4,3)/STO-3G with the near-null metric pairs screened out
    // (m < 1e-2): the finite-alpha response is stable on [0, 1] there.
    let water = system(WATER, "sto-3g", Some(vec![3, 4, 5]))?;
    let p = production(&water, PairScreening::metric(1.0e-2))?;
    let all: Vec<usize> = (0..p.reference.number_of_orbitals()).collect();
    let g = MoFactors::transform(&water.factors, &p.reference.orbitals, &all, &all)?.dense_four_index();
    let dense = super::kernel_dense::dense_kernels(&p.reference, &p.pairs, &g)?;
    let phac = dense_phac(&dense, &p.pairs, &pair_coulomb_dense(&p.pairs, &g), 21)?.correlation;
    let ac0 = ac0_energy(&p.zero, &p.pairs, &p.first_plus, &p.first_minus, &p.kernels.pair_coulomb)?.correlation;
    let acn = acn_energy(
        &p.zero,
        &p.pairs,
        &p.first_plus,
        &p.first_minus,
        &p.kernels.scaled_factors,
        &AcnOptions { max_order: 20, frequency_points: 48, frequency_scale: 1.0 },
    )?;
    println!("  water CAS(4,3)/STO-3G (screen 1e-2): AC0 {ac0:.10}  dense phAC {phac:.10}");
    for (k, value) in acn.acn.iter().enumerate() {
        println!("    n = {:>2}: ACn {value:.12}  diff to phAC {:+.1e}", k + 1, value - phac);
    }
    assert!((acn.acn[0] - ac0).abs() < 1.0e-8);
    assert!((acn.correlation() - phac).abs() < 1.0e-7);
    Ok(())
}

/// Check first-order AC on an actual CAS and vary the Taylor truncation,
/// frequency quadrature and screening independently. The angular-frequency
/// integration, rather than a tail diagnostic, controls agreement with AC0.
#[test]
fn ac_order_one_matches_ac0_and_is_diagnostic_only() -> Result<()> {
    let water = system(WATER, "sto-3g", Some(vec![3, 4, 5]))?;
    let calculate = |order, points, threshold| {
        let options = super::AcOptions {
            screening: PairScreening::metric(threshold),
            acn: Some(AcnOptions {
                max_order: order,
                frequency_points: points,
                frequency_scale: 1.0,
            }),
            verbosity: 0,
            ..super::AcOptions::default()
        };
        super::restricted_ac(
            &water.rhf,
            water.casscf.as_ref().unwrap(),
            &water.factors,
            &options,
        )
    };
    for (points, threshold) in [(48, 1e-2), (64, 1e-2), (48, 1e-6)] {
        let one = calculate(1, points, threshold)?;
        assert!((one.acn.as_ref().unwrap().acn[0] - one.ac0.unwrap()).abs() < 1e-8);
        for status in [one.acn_status, one.ac1n_status] {
            assert!(matches!(
                status,
                Some(super::AcnStatus::Insufficient { order: 1, .. })
            ));
        }
        assert_eq!(one.total_acn(), None);
        assert_eq!(one.total_ac1n(), None);
        let ten = calculate(10, points, threshold)?;
        assert!((one.acn.unwrap().acn[0] - ten.acn.as_ref().unwrap().acn[0]).abs() < 1e-11);
        assert_eq!(ten.total_acn().is_some(), ten.acn_status.unwrap().usable());
        assert_eq!(
            ten.total_ac1n().is_some(),
            ten.ac1n_status.unwrap().usable()
        );
    }
    Ok(())
}

#[test]
fn driver_runs_ac0_and_acn_on_n2_with_gammcor_screening() -> Result<()> {
    let n2 = system(N2, "cc-pvdz", Some(vec![4, 5, 6, 7, 8, 9]))?;
    let options = super::options::AcOptions {
        screening: PairScreening::gammcor(1.0e-8, 1.0e-2, 1.0e-7),
        verbosity: 2,
        ..super::options::AcOptions::default()
    };
    let result = super::driver::restricted_ac(&n2.rhf, n2.casscf.as_ref().unwrap(), &n2.factors, &options)?;
    let ac0 = result.ac0.unwrap();
    assert!((ac0 + 0.15519029).abs() < 2.0e-7, "driver AC0 {ac0} vs GammCor");
    assert_eq!(result.pairs, 213);
    Ok(())
}

#[test]
fn mode_basis_acn_equals_the_pair_basis_recursion() -> Result<()> {
    let n2 = system(N2, "cc-pvdz", Some(vec![4, 5, 6, 7, 8, 9]))?;
    let water = system(WATER, "cc-pvdz", None)?;
    let options = AcnOptions { max_order: 12, frequency_points: 18, frequency_scale: 1.0 };
    for (label, system, screening) in [
        ("N2 CAS(6,6)", &n2, PairScreening::gammcor(1.0e-8, 1.0e-2, 1.0e-7)),
        ("RHF water", &water, PairScreening::metric(1.0e-10)),
    ] {
        let p = production(system, screening)?;
        let reference = acn_energy(&p.zero, &p.pairs, &p.first_plus, &p.first_minus, &p.kernels.scaled_factors, &options)?;
        let modes = ModeKernels::new(&p.zero, &p.first_plus, &p.first_minus);
        // 0 MB forces one frequency per batch (odd top order 11: the last trace
        // comes from the A1 form); 100 GB puts all 18 in one batch (order 12).
        for (budget_mb, order) in [(0, 11), (100_000, 12)] {
            let batched = acn_energy_modes(
                &p.zero,
                &p.pairs,
                &modes,
                &p.kernels.scaled_factors,
                &AcnOptions { max_order: order, ..options },
                budget_mb,
            )?;
            let worst = reference
                .order_traces
                .iter()
                .zip(&batched.order_traces)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            println!(
                "  {label:<12} budget {budget_mb:>6} MB: ACn({order}) pair {:+.12} modes {:+.12}, worst order trace diff {worst:.1e}; \
                 pair {:.3} s ({} GEMMs) / modes {:.3} s ({} GEMMs)",
                reference.acn[order - 1],
                batched.correlation(),
                reference.timings.total_seconds,
                reference.timings.gemm_count,
                batched.timings.total_seconds,
                batched.timings.gemm_count
            );
            assert_eq!(batched.order_traces.len(), order);
            assert!(worst < 1.0e-11, "{label}: mode-basis ACn differs from the pair-basis recursion by {worst:e}");
            assert!((reference.ac1n[order - 1] - batched.ac1n[order - 1]).abs() < 1.0e-11);
        }
    }
    Ok(())
}

/// Diagnostic (ignored): the N2 ACn series to high order against the dense
/// finite-alpha phAC and the stability of the response along alpha.
#[test]
#[ignore]
fn diagnose_n2_acn_series() -> Result<()> {
    let n2 = system(N2, "cc-pvdz", Some(vec![4, 5, 6, 7, 8, 9]))?;
    for screening in [PairScreening::gammcor(1.0e-8, 1.0e-2, 1.0e-7), PairScreening::metric(5.0e-2)] {
        let p = production(&n2, screening)?;
        let all: Vec<usize> = (0..p.reference.number_of_orbitals()).collect();
        let g = MoFactors::transform(&n2.factors, &p.reference.orbitals, &all, &all)?.dense_four_index();
        let dense = super::kernel_dense::dense_kernels(&p.reference, &p.pairs, &g)?;
        let coulomb = pair_coulomb_dense(&p.pairs, &g);
        let zero_cov = super::full_ac_dense::zero_coupling_covariance(&dense)?;
        println!("  screening {screening:?}: {} pairs", p.pairs.len());
        for step in 0..=10 {
            let alpha = step as f64 / 10.0;
            let w = super::full_ac_dense::integrand_at(&dense, &p.pairs, &coulomb, &zero_cov, alpha)
                .map(|(v, lowest)| format!("{v:+.8} (lowest K- {:?})", lowest))
                .unwrap_or_else(|e| format!("unstable: {}", e.root_cause()));
            println!("    alpha {alpha:.1}: W {w}");
        }
        match dense_phac(&dense, &p.pairs, &coulomb, 21) {
            Ok(phac) => println!("    dense phAC {:.10}", phac.correlation),
            Err(e) => println!("    dense phAC failed: {}", e.root_cause()),
        }
        let acn = acn_energy(
            &p.zero,
            &p.pairs,
            &p.first_plus,
            &p.first_minus,
            &p.kernels.scaled_factors,
            &AcnOptions { max_order: 40, frequency_points: 48, frequency_scale: 1.0 },
        )?;
        for k in [1, 5, 10, 15, 20, 25, 30, 35, 40] {
            println!("    n = {k:>2}: order trace {:+.3e}  ACn {:.10}", acn.order_traces[k - 1], acn.acn[k - 1]);
        }
    }
    Ok(())
}
