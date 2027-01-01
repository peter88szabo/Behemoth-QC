//! Stage 2 gates: the block-diagonal zero-coupling solver and the analytic AC0.
//!
//! * the alpha = 0 blocks rebuilt from their modes equal the dense `K^(0)` of
//!   `kernel_dense` (water CAS(4,3)/STO-3G, N2 CAS(6,6)/cc-pVDZ);
//! * analytic AC0 equals the finite-difference slope of the dense integrand,
//!   equals MP2 on an RHF reference, and equals GammCor on N2 sector by sector.

use anyhow::Result;
use ndarray::Array2;

use super::ac0::{ac0_energy, sector_key};
use super::full_ac_dense::dense_ac0_finite_difference;
use super::integrand::pair_coulomb_dense;
use super::kernel_dense::dense_kernels;
use super::mo_factors::MoFactors;
use super::pair_space::{PairScreening, PairSpace, Sector};
use super::reference::AcReference;
use super::zero_coupling::ZeroCoupling;
use crate::correlation::mp2::natural_orbitals::closed_shell_mp2_natural_orbitals_from_factors;

use super::test_systems::{reference_of, system, System, N2, WATER};

/// Production AC0 (dense K^(1) for now) and the dense finite-difference AC0.
fn compare(label: &str, system: &System, screening: PairScreening) -> Result<(f64, f64, ac0_sectors::Map)> {
    let reference = reference_of(system)?;
    let pairs = PairSpace::build_screened(&reference, screening)?;
    let all: Vec<usize> = (0..reference.number_of_orbitals()).collect();
    let g = MoFactors::transform(&system.factors, &reference.orbitals, &all, &all)?.dense_four_index();
    let active_integrals =
        MoFactors::transform(&system.factors, &reference.orbitals, &reference.active, &reference.active)?.dense_four_index();
    let kernels = dense_kernels(&reference, &pairs, &g)?;
    let coulomb = pair_coulomb_dense(&pairs, &g);

    // The block solver against the dense zeroth-order kernels, unnormalised.
    let zero = ZeroCoupling::build(&reference, &pairs, &active_integrals)?;
    let (plus0, minus0) = zero.dense_kernels(pairs.len());
    let mut worst_block = 0.0_f64;
    for x in 0..pairs.len() {
        for y in 0..pairs.len() {
            let weight = (pairs.pairs[x].metric * pairs.pairs[y].metric).sqrt();
            let dense_plus = 0.5 * (kernels.zeroth.plus[(x, y)] + kernels.zeroth.plus[(y, x)]);
            let dense_minus = 0.5 * (kernels.zeroth.minus[(x, y)] + kernels.zeroth.minus[(y, x)]);
            worst_block = worst_block.max(weight * (plus0[(x, y)] - dense_plus).abs()).max(weight * (minus0[(x, y)] - dense_minus).abs());
        }
    }

    let analytic = ac0_energy(&zero, &pairs, &kernels.first.plus, &kernels.first.minus, &coulomb)?;
    let coarse = dense_ac0_finite_difference(&kernels, &pairs, &coulomb, 1.0e-3)?;
    let fine = dense_ac0_finite_difference(&kernels, &pairs, &coulomb, 5.0e-4)?;
    let numerical = (4.0 * fine - coarse) / 3.0;
    println!(
        "  {label}: {} pairs; K(0) blocks vs dense (unnormalised) {worst_block:.1e}; AC0 analytic {:.10}  finite difference {numerical:.10}  diff {:+.1e}",
        pairs.len(),
        analytic.correlation,
        analytic.correlation - numerical
    );
    // K(0) off-block elements are O(f_ia) at a converged CASSCF.
    assert!(worst_block < 1.0e-6, "{label}: zero-coupling blocks differ from the dense K(0)");
    let sectors = analytic.sectors.iter().map(|(&k, &v)| (k, v)).collect();
    Ok((analytic.correlation, numerical, sectors))
}

mod ac0_sectors {
    pub type Map = Vec<((u8, u8), f64)>;
}

#[test]
fn analytic_ac0_matches_the_dense_slope_on_water_cas_4_3() -> Result<()> {
    let system = system(WATER, "sto-3g", Some(vec![3, 4, 5]))?;
    let (analytic, numerical, _) = compare("water CAS(4,3)/STO-3G", &system, PairScreening::metric(1.0e-10))?;
    assert!((analytic - numerical).abs() < 1.0e-7);
    Ok(())
}

#[test]
fn analytic_ac0_is_mp2_on_rhf_water_cc_pvdz() -> Result<()> {
    let system = system(WATER, "cc-pvdz", None)?;
    let (analytic, numerical, _) = compare("RHF water/cc-pVDZ", &system, PairScreening::metric(1.0e-10))?;
    let mp2 = closed_shell_mp2_natural_orbitals_from_factors(&system.rhf, &system.factors)?.correlation_energy;
    println!("    MP2 (same factors) {mp2:.12}  analytic AC0 - MP2 {:+.1e}", analytic - mp2);
    assert!((analytic - mp2).abs() < 1.0e-9 && (analytic - numerical).abs() < 1.0e-7);
    Ok(())
}

#[test]
fn analytic_ac0_matches_gammcor_on_n2_sector_by_sector() -> Result<()> {
    let system = system(N2, "cc-pvdz", Some(vec![4, 5, 6, 7, 8, 9]))?;
    let (analytic, numerical, sectors) =
        compare("N2 CAS(6,6)/cc-pVDZ (GammCor screening)", &system, PairScreening::gammcor(1.0e-8, 1.0e-2, 1.0e-7))?;
    // GammCor gammcor.out:559-567, labels (receiving group, giving group).
    let gammcor = [
        ((Sector::Oa, Sector::Oa), -0.00720443),
        ((Sector::Aa, Sector::Oa), -0.00193357),
        ((Sector::Ov, Sector::Oa), -0.00665898),
        ((Sector::Ov, Sector::Aa), -0.01479356),
        ((Sector::Ov, Sector::Ov), -0.01746074),
        ((Sector::Av, Sector::Oa), -0.03228585),
        ((Sector::Av, Sector::Aa), -0.00467422),
        ((Sector::Av, Sector::Ov), -0.02305164),
        ((Sector::Av, Sector::Av), -0.04712730),
    ];
    let lookup = |a: Sector, b: Sector| -> f64 {
        let (x, y) = (sector_key(a), sector_key(b));
        let key = (x.min(y), x.max(y));
        sectors.iter().find(|(k, _)| *k == key).map(|(_, v)| *v).unwrap_or(0.0)
    };
    let mut worst = 0.0_f64;
    for ((a, b), reference) in gammcor {
        let ours = lookup(a, b);
        println!("    {:<16} x {:<16} {ours:+.8}  GammCor {reference:+.8}  diff {:+.1e}", a.label(), b.label(), ours - reference);
        worst = worst.max((ours - reference).abs());
    }
    println!("    total {analytic:.8}  GammCor -0.15519029  diff {:+.1e}", analytic + 0.15519029);
    assert!((analytic + 0.15519029).abs() < 2.0e-7 && worst < 2.0e-7 && (analytic - numerical).abs() < 1.0e-7);
    let _: Option<Array2<f64>> = None;
    Ok(())
}
