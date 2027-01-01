//! pp stage 2 gates: dense spin-orbital ppAC0.
//!
//! * RHF water: ppAC0 (eq 79) equals closed-shell MP2 from `mp2::closed_shell_mp2`
//!   (all electrons, exact integrals), the finite-difference slope `1/2 W'(0)`
//!   agrees, `W(0) = 0`, and every contribution is class VII;
//! * converged CASSCF water: eq 79 equals the finite-difference slope, the
//!   class split adds up, and the four "EKT" classes (IIIb, VI, VII, VIII)
//!   equal the same classes of the production **ph**AC0 -- the ph/pp duality of
//!   JPCL 2024 Fig. 1, checked between two independent codes.

use std::collections::BTreeMap;

use anyhow::Result;

use super::ac0::{ac0_energy, sector_key};
use super::integral_classes::IntegralClass;
use super::kernel_sectors::full_kernels;
use super::mo_factors::MoFactors;
use super::pair_space::{PairScreening, PairSpace, Sector};
use super::pp_dense::{dense_pp_problem, dense_ppac0, dense_ppac0_finite_difference, pp_integrand, PpPairSpace};
use super::reference::AcReference;
use super::test_systems::{reference_of, system, System, WATER};
use super::zero_coupling::ZeroCoupling;
use crate::correlation::mp2::{closed_shell_mp2, Mp2Options};

/// Metric threshold shared by the ph and pp pair spaces.
const SCREEN: f64 = 1.0e-8;

fn dense_integrals(system: &System, reference: &AcReference) -> Result<ndarray::Array4<f64>> {
    let all: Vec<usize> = (0..reference.number_of_orbitals()).collect();
    Ok(MoFactors::transform(&system.factors, &reference.orbitals, &all, &all)?.dense_four_index())
}

/// Production phAC0 by integral class.
pub(super) fn ph_ac0_classes(system: &System, reference: &AcReference) -> Result<(f64, BTreeMap<IntegralClass, f64>)> {
    let pairs = PairSpace::build_screened(reference, PairScreening::metric(SCREEN))?;
    let all: Vec<usize> = (0..reference.number_of_orbitals()).collect();
    let factors = MoFactors::transform(&system.factors, &reference.orbitals, &all, &all)?;
    let active = MoFactors::transform(&system.factors, &reference.orbitals, &reference.active, &reference.active)?.dense_four_index();
    let zero = ZeroCoupling::build(reference, &pairs, &active)?;
    let kernels = full_kernels(reference, &pairs, &factors)?;
    let (plus0, minus0) = zero.dense_kernels(pairs.len());
    let energy = ac0_energy(&zero, &pairs, &(&kernels.plus - &plus0), &(&kernels.minus - &minus0), &kernels.pair_coulomb)?;
    let sector_of = |key: u8| [Sector::Aa, Sector::Oa, Sector::Av, Sector::Ov].into_iter().find(|&s| sector_key(s) == key).unwrap();
    let mut classes = BTreeMap::new();
    for (&(a, b), &value) in &energy.sectors {
        if let Some(class) = IntegralClass::of_ph_sectors(sector_of(a), sector_of(b)) {
            *classes.entry(class).or_insert(0.0) += value;
        }
    }
    Ok((energy.correlation, classes))
}

#[test]
fn rhf_ppac0_is_closed_shell_mp2_end_to_end() -> Result<()> {
    let water = system(WATER, "sto-3g", None)?;
    let reference = reference_of(&water)?;
    let pairs = PpPairSpace::build(&reference, SCREEN);
    let problem = dense_pp_problem(&reference, &pairs, &dense_integrals(&water, &reference)?)?;
    let analytic = dense_ppac0(&pairs, &problem)?;
    let slope = dense_ppac0_finite_difference(&pairs, &problem, 1.0e-4)?;
    let w0 = pp_integrand(&pairs, &problem, 0.0)?;
    let mp2 = closed_shell_mp2(&water.rhf, &Mp2Options { frozen_occupied_orbitals: 0, verbosity: 0, ..Mp2Options::default() })?;
    let mp2 = mp2.opposite_spin_correlation_energy + mp2.same_spin_correlation_energy;
    println!(
        "  RHF water/STO-3G: {} spin-orbital pp pairs ({} dropped)\n  {:<36} {:>18.12}\n  {:<36} {:>18.12} {:+.1e}\n  {:<36} {:>18.12} {:+.1e}\n  W(0) = {w0:+.2e}; classes {:?}",
        pairs.len(),
        pairs.discarded,
        "MP2 (closed_shell_mp2)",
        mp2,
        "ppAC0 analytic (eq 79)",
        analytic.correlation,
        analytic.correlation - mp2,
        "ppAC0 finite difference 1/2 W'(0)",
        slope,
        slope - mp2,
        analytic.classes
    );
    assert!((analytic.correlation - mp2).abs() < 1.0e-8, "RHF ppAC0 must be MP2");
    assert!((slope - analytic.correlation).abs() < 1.0e-6);
    assert!(w0.abs() < 1.0e-10);
    assert!(analytic.unclassified.abs() < 1.0e-14);
    Ok(())
}

#[test]
fn casscf_ppac0_slope_and_ekt_duality_with_phac0() -> Result<()> {
    let water = system(WATER, "sto-3g", Some(vec![3, 4, 5]))?;
    let reference = reference_of(&water)?;
    let pairs = PpPairSpace::build(&reference, SCREEN);
    let problem = dense_pp_problem(&reference, &pairs, &dense_integrals(&water, &reference)?)?;
    let analytic = dense_ppac0(&pairs, &problem)?;
    let slope = dense_ppac0_finite_difference(&pairs, &problem, 1.0e-4)?;
    let w0 = pp_integrand(&pairs, &problem, 0.0)?;
    let (ph_total, ph_classes) = ph_ac0_classes(&water, &reference)?;
    let class_sum: f64 = analytic.classes.values().sum();
    println!(
        "  CASSCF(4,3) water/STO-3G: {} spin-orbital pp pairs ({} dropped); max |f_ia| {:.1e}\n  ppAC0 analytic {:.12}, finite difference {:.12} ({:+.1e}); W(0) {w0:+.2e}; class sum {:+.1e}; phAC0 {:.12}",
        pairs.len(),
        pairs.discarded,
        reference.inactive_virtual_coupling,
        analytic.correlation,
        slope,
        slope - analytic.correlation,
        class_sum - analytic.correlation,
        ph_total
    );
    println!("  {:<6} {:>16} {:>16} {:>10}", "class", "phAC0", "ppAC0", "pp - ph");
    let mut worst_ekt = 0.0_f64;
    for class in IntegralClass::ALL {
        let ph = ph_classes.get(&class).copied().unwrap_or(0.0);
        let pp = analytic.classes.get(&class).copied().unwrap_or(0.0);
        println!("  {:<6} {:>16.10} {:>16.10} {:>+10.1e}{}", class.to_string(), ph, pp, pp - ph, if class.is_ekt() { "  EKT" } else { "" });
        if class.is_ekt() {
            worst_ekt = worst_ekt.max((pp - ph).abs());
        }
    }
    assert!((slope - analytic.correlation).abs() < 1.0e-6, "eq 79 differs from the finite-difference slope");
    // Bookkeeping is exact; integrals outside the classes (e.g. <vv|va>) enter
    // only through the O(|f_ia|) off-block part of A0 of a finite CASSCF.
    println!("  unclassified (off-block leakage, O(max |f_ia|)): {:+.1e}", analytic.unclassified);
    assert!((class_sum + analytic.unclassified - analytic.correlation).abs() < 1.0e-12);
    assert!(analytic.unclassified.abs() < 1.0e-7);
    assert!(worst_ekt < 1.0e-7, "EKT classes differ between ph and pp AC0 by {worst_ekt:.2e}");
    Ok(())
}
