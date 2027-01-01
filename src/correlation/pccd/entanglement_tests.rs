//! Response occupations, orbital entanglement and the factor backend against
//! PyBEST 2.2.0 (`ROOpCCD` + `OrbitalEntanglementRpCCD`), water/cc-pVDZ, frozen
//! 1s, run 2026-10-03 (`ncore = 1`, gradient thresholds 1e-6).
//!
//! Compared as sorted lists: the two codes need not order the optimised
//! orbitals the same way, and every quantity here is invariant to that order.

use super::driver::{closed_shell_oo_pccd, closed_shell_oo_pccd_on_factors};
use super::options::PccdOptions;
use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfOptions};
use crate::molecule::Molecule;

const WATER: &str = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";
const PYBEST_ENERGY: f64 = -76.099_202_554_0;
const PYBEST_OCCUPATIONS: [f64; 6] = [1.99202862, 1.99059262, 1.98819058, 1.98459281, 0.01332378, 0.00836051];
const PYBEST_ENTROPY_SUM: f64 = 0.288_837_260_5;
const PYBEST_MUTUAL_INFORMATION_SUM: f64 = 0.304_680_730_4;
const PYBEST_MUTUAL_INFORMATION_TOP: [f64; 4] = [0.06431294, 0.04760259, 0.04616385, 0.03170581];

fn options() -> PccdOptions {
    PccdOptions { frozen_occupied_orbitals: 1, verbosity: 0, ..PccdOptions::default() }
}

#[test]
fn occupations_and_mutual_information_match_pybest() {
    let mut molecule = Molecule::new(WATER).charge(0).multi(1).basis("cc-pvdz");
    let reference = molecule
        .hartree_fock_closed_shell(&RhfOptions {
            verbosity: 0,
            basis_representation: RhfBasisRepresentation::Spherical,
            ..RhfOptions::default()
        })
        .expect("RHF");
    let result = closed_shell_oo_pccd(&reference, &options()).expect("OO-pCCD");
    assert!((result.total_energy - PYBEST_ENERGY).abs() < 1.0e-7, "E {} vs PyBEST {PYBEST_ENERGY}", result.total_energy);

    let entanglement = result.orbital_entanglement();
    let mut occupations = entanglement.occupations.clone();
    occupations.sort_by(|a, b| b.total_cmp(a));
    let entropy_sum: f64 = entanglement.single_orbital.iter().sum();
    let n = occupations.len();
    let mut links: Vec<f64> = (0..n).flat_map(|p| (p + 1..n).map(move |q| (p, q))).map(|(p, q)| entanglement.mutual_information[(p, q)]).collect();
    let link_sum: f64 = links.iter().sum();
    links.sort_by(|a, b| b.total_cmp(a));
    println!("  n_p   {:?}", &occupations[..6]);
    println!("  sum s {entropy_sum:.10} (PyBEST {PYBEST_ENTROPY_SUM}), sum I {link_sum:.10} (PyBEST {PYBEST_MUTUAL_INFORMATION_SUM})");
    println!("  top I {:?}", &links[..4]);
    for (ours, theirs) in occupations.iter().zip(PYBEST_OCCUPATIONS) {
        assert!((ours - theirs).abs() < 2.0e-6, "occupation {ours} vs {theirs}");
    }
    assert!((entropy_sum - PYBEST_ENTROPY_SUM).abs() < 2.0e-6);
    assert!((link_sum - PYBEST_MUTUAL_INFORMATION_SUM).abs() < 2.0e-6);
    for (ours, theirs) in links.iter().zip(PYBEST_MUTUAL_INFORMATION_TOP) {
        assert!((ours - theirs).abs() < 2.0e-6, "I {ours} vs {theirs}");
    }
    // The full-space occupations carry the frozen core and sum to N.
    let full = result.response_occupations();
    assert_eq!(full[0], 2.0);
    assert!((full.iter().sum::<f64>() - 10.0).abs() < 1.0e-9);

    // The Cholesky-factor backend (what a Cholesky CASSCF holds) reaches the
    // same stationary point.
    let eris = reference.packed_ao_electron_repulsion_integrals.as_ref().expect("packed ERIs");
    let factors = crate::integrals::cholesky_eri::two_step::cholesky_two_step(eris, 1.0e-9).expect("Cholesky");
    let factored = closed_shell_oo_pccd_on_factors(&reference, &factors, &options()).expect("OO-pCCD on factors");
    println!("  factors: E {:.10} vs exact {:.10}", factored.total_energy, result.total_energy);
    assert!((factored.total_energy - result.total_energy).abs() < 1.0e-7);
}
