//! pp stage 4 gate: the production class-IIIa replacement (`ffac0`, factors +
//! ph zero-coupling EKT modes) against the dense spin-orbital ppAC0 class IIIa
//! (`pp_dense`, eq S.2 tensors), on a converged CASSCF water and on N2.

use anyhow::Result;

use super::ffac0::pp_class_iiia;
use super::integral_classes::IntegralClass;
use super::mo_factors::MoFactors;
use super::pair_space::{PairScreening, PairSpace};
use super::pp_dense::{dense_pp_problem, dense_ppac0, PpPairSpace};
use super::test_systems::{reference_of, system, N2_208, WATER};
use super::zero_coupling::ZeroCoupling;

const SCREEN: f64 = 1.0e-8;

#[test]
fn production_pp_class_iiia_equals_the_dense_path() -> Result<()> {
    println!("  {:<28} {:>18} {:>18} {:>10} {:>10}", "system", "dense pp IIIa", "production", "diff", "prod. s");
    for (label, xyz, basis) in [("water CAS(4,3)/STO-3G", WATER, "sto-3g"), ("N2 CAS(6,6)/cc-pVDZ 2.08", N2_208, "cc-pvdz")] {
        let active = if xyz == WATER { vec![3, 4, 5] } else { vec![4, 5, 6, 7, 8, 9] };
        let sys = system(xyz, basis, Some(active))?;
        let reference = reference_of(&sys)?;
        let all: Vec<usize> = (0..reference.number_of_orbitals()).collect();
        let factors = MoFactors::transform(&sys.factors, &reference.orbitals, &all, &all)?;

        let pp_pairs = PpPairSpace::build(&reference, SCREEN);
        let problem = dense_pp_problem(&reference, &pp_pairs, &factors.dense_four_index())?;
        let dense = dense_ppac0(&pp_pairs, &problem)?.classes.get(&IntegralClass::IIIa).copied().unwrap_or(0.0);

        let pairs = PairSpace::build_screened(&reference, PairScreening::metric(SCREEN))?;
        let active_integrals =
            MoFactors::transform(&sys.factors, &reference.orbitals, &reference.active, &reference.active)?.dense_four_index();
        let zero = ZeroCoupling::build(&reference, &pairs, &active_integrals)?;
        let production = pp_class_iiia(&reference, &pairs, &zero, &factors)?;
        println!(
            "  {label:<28} {dense:>18.12} {:>18.12} {:>+10.1e} {:>10.4}",
            production.pp_iiia,
            production.pp_iiia - dense,
            production.seconds
        );
        assert!((production.pp_iiia - dense).abs() < 1.0e-8, "{label}: production pp IIIa differs from the dense path");
    }
    Ok(())
}
