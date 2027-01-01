//! pp stage 3: dense ppAC / ppAC0 / ffAC0 against external references.
//!
//! * RHF water/cc-pVDZ: the alpha-integrated ppAC equals the pp-RPA@RHF
//!   correlation energy (JCTC 2026 sec. 3.4), compared with a QuAcK run
//!   (`ppRRPA`, singlet + 3 x triplet, all electrons; 2026-10-01, input in the
//!   session scratchpad): `Tr@ppRPA` = `AC@ppRPA` = -0.1513067869 Eh
//!   (singlet -0.0912348790, triplet -0.0600719079), E(RHF) -76.0267656731;
//! * N2 CASSCF(6,6)/cc-pVDZ at R = 2.08 bohr: the class split of phAC0 and
//!   ppAC0 and the totals against Tables S2 and S1 of the supporting
//!   information of Tucholska, Guo and Pernal (GammCor / Dalton, four
//!   decimals), <https://doi.org/10.1021/acs.jpclett.4c02788.s001>.

use std::collections::BTreeMap;

use anyhow::Result;

use super::integral_classes::IntegralClass;
use super::mo_factors::MoFactors;
use super::pp_dense::{dense_pp_problem, dense_ppac, dense_ppac0, PpPairSpace};
use super::pp_dense_tests::ph_ac0_classes;
use super::reference::AcReference;
use super::test_systems::{reference_of, system, System, N2_208, WATER};

const SCREEN: f64 = 1.0e-8;

/// QuAcK ppRPA@RHF, water/cc-pVDZ (geometry `test_systems::WATER`).
const QUACK_PPRPA_SINGLET: f64 = -0.0912348790;
const QUACK_PPRPA_TRIPLET: f64 = -0.0600719079;
const QUACK_PPRPA: f64 = -0.1513067869;


fn dense_integrals(system: &System, reference: &AcReference) -> Result<ndarray::Array4<f64>> {
    let all: Vec<usize> = (0..reference.number_of_orbitals()).collect();
    Ok(MoFactors::transform(&system.factors, &reference.orbitals, &all, &all)?.dense_four_index())
}

#[test]
fn rhf_ppac_equals_quack_pprpa() -> Result<()> {
    let water = system(WATER, "cc-pvdz", None)?;
    let reference = reference_of(&water)?;
    let pairs = PpPairSpace::build(&reference, SCREEN);
    let problem = dense_pp_problem(&reference, &pairs, &dense_integrals(&water, &reference)?)?;
    println!("  RHF water/cc-pVDZ: {} spin-orbital pp pairs; E(RHF) {:.10} (QuAcK -76.0267656731)", pairs.len(), reference.reference_energy);
    println!("  {:<34} {:>18} {:>18} {:>10}", "", "QuAcK ppRPA@RHF", "Behemoth ppAC", "diff");
    let mut last = 0.0;
    for nodes in [12, 20, 32] {
        let ppac = dense_ppac(&pairs, &problem, nodes)?;
        println!("  {:<34} {:>18.10} {:>18.10} {:>+10.1e}", format!("int_0^1 W_pp, {nodes} Gauss-Legendre nodes"), QUACK_PPRPA, ppac, ppac - QUACK_PPRPA);
        last = ppac;
    }
    println!(
        "  (QuAcK split: singlet {QUACK_PPRPA_SINGLET:.10}, triplet {QUACK_PPRPA_TRIPLET:.10}; ppAC0 = MP2 {:.10})",
        dense_ppac0(&pairs, &problem)?.correlation
    );
    assert!((last - QUACK_PPRPA).abs() < 1.0e-8, "ppAC on RHF must be the QuAcK ppRPA correlation energy");
    Ok(())
}

/// JPCL 2024 SI Table S2, N2 at 2.08 bohr, in the order of `IntegralClass::ALL`.
const TABLE_S2_PP: [f64; 9] = [-0.0053, -0.0397, -0.0176, -0.0327, -0.0010, -0.0013, -0.0067, -0.0174, -0.0231];
const TABLE_S2_PH: [f64; 9] = [-0.0072, -0.0471, -0.0148, -0.0327, -0.0047, -0.0019, -0.0067, -0.0174, -0.0231];
/// Table S1 totals (Eh).
const TABLE_S1_CASSCF: f64 = -109.0902;
const TABLE_S1_PPAC0: f64 = -109.2349;
const TABLE_S1_PHAC0: f64 = -109.2442;
const TABLE_S1_FFAC0: f64 = -109.2466;

#[test]
fn n2_classes_and_ffac0_against_jpcl_tables() -> Result<()> {
    let n2 = system(N2_208, "cc-pvdz", Some(vec![4, 5, 6, 7, 8, 9]))?;
    let reference = reference_of(&n2)?;
    let pairs = PpPairSpace::build(&reference, SCREEN);
    let problem = dense_pp_problem(&reference, &pairs, &dense_integrals(&n2, &reference)?)?;
    let pp = dense_ppac0(&pairs, &problem)?;
    let (ph_total, ph) = ph_ac0_classes(&n2, &reference)?;
    let get = |m: &BTreeMap<IntegralClass, f64>, c: IntegralClass| m.get(&c).copied().unwrap_or(0.0);
    let ff = ph_total - get(&ph, IntegralClass::IIIa) + get(&pp.classes, IntegralClass::IIIa);
    let e_ref = reference.reference_energy;

    println!(
        "  N2 CASSCF(6,6)/cc-pVDZ, R = 2.08 bohr: {} spin-orbital pp pairs; max |f_ia| {:.1e}; unclassified pp {:+.1e}",
        pairs.len(),
        reference.inactive_virtual_coupling,
        pp.unclassified
    );
    println!("  {:<6} {:>12} {:>12} {:>9} {:>12} {:>12} {:>9}", "class", "phAC0", "Table S2", "diff", "ppAC0", "Table S2", "diff");
    for (k, class) in IntegralClass::ALL.into_iter().enumerate() {
        let (x, y) = (get(&ph, class), get(&pp.classes, class));
        println!(
            "  {:<6} {:>12.6} {:>12.4} {:>+9.1e} {:>12.6} {:>12.4} {:>+9.1e}",
            class.to_string(),
            x,
            TABLE_S2_PH[k],
            x - TABLE_S2_PH[k],
            y,
            TABLE_S2_PP[k],
            y - TABLE_S2_PP[k]
        );
    }
    let s2_ph: f64 = TABLE_S2_PH.iter().sum();
    let s2_pp: f64 = TABLE_S2_PP.iter().sum();
    println!("  {:<22} {:>16} {:>14} {:>14}", "total energy", "Behemoth", "Table S1", "sum of S2");
    println!("  {:<22} {:>16.6} {:>14.4} {:>14}", "CASSCF", e_ref, TABLE_S1_CASSCF, "");
    println!("  {:<22} {:>16.6} {:>14.4} {:>14.4}", "CASSCF + phAC0", e_ref + ph_total, TABLE_S1_PHAC0, TABLE_S1_CASSCF + s2_ph);
    println!("  {:<22} {:>16.6} {:>14.4} {:>14.4}", "CASSCF + ppAC0", e_ref + pp.correlation, TABLE_S1_PPAC0, TABLE_S1_CASSCF + s2_pp);
    println!(
        "  {:<22} {:>16.6} {:>14.4} {:>14.4}",
        "CASSCF + ffAC0",
        e_ref + ff,
        TABLE_S1_FFAC0,
        TABLE_S1_CASSCF + s2_ph - TABLE_S2_PH[2] + TABLE_S2_PP[2]
    );

    // Every published class value within its rounding (4 decimals).
    for (k, class) in IntegralClass::ALL.into_iter().enumerate() {
        assert!((get(&ph, class) - TABLE_S2_PH[k]).abs() < 5.5e-5, "phAC0 class {class} vs Table S2");
        assert!((get(&pp.classes, class) - TABLE_S2_PP[k]).abs() < 5.5e-5, "ppAC0 class {class} vs Table S2");
    }
    assert!((e_ref - TABLE_S1_CASSCF).abs() < 1.0e-4);
    assert!((e_ref + pp.correlation - TABLE_S1_PPAC0).abs() < 1.0e-4);
    // Adding the Table S2 classes to the Table S1 CASSCF energy gives
    // phAC0 and ffAC0 totals 1.6 and 2.0 mEh lower than the printed S1
    // totals. Compare with the class sums, allowing for nine roundings.
    assert!((e_ref + ph_total - (TABLE_S1_CASSCF + s2_ph)).abs() < 5.0e-4);
    assert!((e_ref + ff - (TABLE_S1_CASSCF + s2_ph - TABLE_S2_PH[2] + TABLE_S2_PP[2])).abs() < 5.0e-4);
    Ok(())
}
