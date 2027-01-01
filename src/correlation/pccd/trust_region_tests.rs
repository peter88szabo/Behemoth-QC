//! The trust-region OO-pCCD optimiser and the diagonal Hessian it divides by.

use super::driver::diagonal_hessian_against_finite_differences;
use super::options::PccdOptions;
use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfOptions};
use crate::molecule::Molecule;

const WATER: &str = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";

/// The PyBEST diagonal Hessian is `d^2 E / d kappa_pq^2` of the converged
/// pCCD energy (amplitudes relaxed), for occupied-occupied, occupied-virtual
/// and virtual-virtual pairs. Water/cc-pVDZ, frozen 1s, RHF orbitals.
#[test]
fn diagonal_hessian_matches_second_differences() {
    let mut molecule = Molecule::new(WATER).charge(0).multi(1).basis("cc-pvdz");
    let reference = molecule
        .hartree_fock_closed_shell(&RhfOptions {
            verbosity: 0,
            basis_representation: RhfBasisRepresentation::Spherical,
            ..RhfOptions::default()
        })
        .expect("RHF");
    let options = PccdOptions { frozen_occupied_orbitals: 1, verbosity: 0, ..PccdOptions::default() };
    // window: 4 occupied (0..4), 19 virtual
    let pairs = [(0, 1), (2, 3), (3, 4), (1, 7), (0, 10), (4, 5), (6, 12)];
    let values = diagonal_hessian_against_finite_differences(&reference, &options, 1.0e-3, &pairs).expect("FD");
    for (&(p, q), (analytic, numerical)) in pairs.iter().zip(&values) {
        println!("  ({p:2},{q:2})  analytic {analytic:14.8}  numerical {numerical:14.8}  diff {:.2e}", analytic - numerical);
    }
    for (analytic, numerical) in values {
        assert!((analytic - numerical).abs() < 1.0e-4 * (1.0 + numerical.abs()), "{analytic} vs {numerical}");
    }
}
