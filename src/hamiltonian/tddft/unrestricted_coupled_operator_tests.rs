//! A closed-shell system solved unrestricted must reproduce the restricted
//! answer.
//!
//! This is the test that pins the spin factors. Written per spin, `(A+B)`
//! carries no factor of two on the Coulomb or exchange-correlation terms --
//! that factor in the restricted operator *is* the sum over `sigma'`. A wrong
//! factor there is invisible in any open-shell calculation taken on its own,
//! because there is nothing to compare it against, so it has to be caught
//! here.

use anyhow::Result;
use ndarray::Array2;

use super::coupled_operator::RestrictedAoCoupledOperator;
use super::integral_source::{PreparedIntegrals, ResponseIntegralSource};
use super::stratmann::{solve_stratmann, StratmannOptions};
use super::types::{
    ExactReferenceMethod, ExactResponseMode, ExactResponseOptions, ExactSpinChannel,
};
use super::unrestricted_coupled_operator::UnrestrictedAoCoupledOperator;
use crate::correlation::rijk::RiJkOptions;
use crate::hamiltonian::hartree_fock::{
    restricted_hartree_fock, unrestricted_hartree_fock, HartreeFockTwoElectronMode, RhfOptions,
};
use crate::molecule::Molecule;

const WATER: &str = "\
O 0.0000 0.0000 0.1173
H 0.0000 0.7572 -0.4692
H 0.0000 -0.7572 -0.4692";
const AUX: &str = "def2-universal-jkfit";

fn fitted_options() -> (RhfOptions, ExactResponseOptions) {
    (
        RhfOptions {
            two_electron_mode: HartreeFockTwoElectronMode::Rijk(RiJkOptions {
                auxiliary_basis_name: AUX.to_string(),
            }),
            ..RhfOptions::default()
        },
        ExactResponseOptions {
            response_mode: ExactResponseMode::Coupled,
            integral_source: ResponseIntegralSource::Fitted {
                auxiliary_basis: AUX.to_string(),
            },
            ..ExactResponseOptions::default()
        },
    )
}

/// Lowest restricted excitation energies of one spin channel.
fn restricted_roots(spin: ExactSpinChannel, roots: usize) -> Result<Vec<f64>> {
    let (scf_options, response_options) = fitted_options();
    let mut molecule = Molecule::new(WATER)
        .name("restricted_reference")
        .charge(0)
        .multi(1)
        .basis("def2-svp");
    let rhf = restricted_hartree_fock(&mut molecule, &scf_options)?;
    anyhow::ensure!(rhf.converged, "the restricted reference must converge");
    let integrals = PreparedIntegrals::prepare(
        &mut molecule,
        rhf.basis_representation,
        rhf.packed_ao_electron_repulsion_integrals.as_ref(),
        &response_options,
    )?;
    let nao = rhf.molecular_orbitals.nrows();
    let operator = RestrictedAoCoupledOperator::new(
        ExactReferenceMethod::Rhf,
        &rhf.orbital_energies,
        rhf.occupied_orbitals,
        &rhf.molecular_orbitals,
        &integrals,
        spin,
        1.0,
        |d: &[Array2<f64>]| Ok(vec![Array2::zeros((nao, nao)); d.len()]),
    )?;
    let solution = solve_stratmann(
        &operator,
        roots,
        &StratmannOptions { tolerance: 1.0e-9, ..StratmannOptions::default() },
    )?;
    Ok(solution.excitation_energies.to_vec())
}

/// Lowest unrestricted excitation energies of the same closed-shell system.
fn unrestricted_roots(roots: usize) -> Result<Vec<f64>> {
    let (scf_options, response_options) = fitted_options();
    let mut molecule = Molecule::new(WATER)
        .name("unrestricted_reference")
        .charge(0)
        .multi(1)
        .basis("def2-svp");
    let uhf = unrestricted_hartree_fock(&mut molecule, &scf_options)?;
    anyhow::ensure!(uhf.converged, "the unrestricted reference must converge");
    let integrals = PreparedIntegrals::prepare(
        &mut molecule,
        uhf.basis_representation,
        None,
        &response_options,
    )?;
    let nao = uhf.alpha_molecular_orbitals.nrows();
    let operator = UnrestrictedAoCoupledOperator::new(
        ExactReferenceMethod::Rhf,
        &uhf.alpha_orbital_energies,
        &uhf.beta_orbital_energies,
        uhf.alpha_electrons,
        uhf.beta_electrons,
        &uhf.alpha_molecular_orbitals,
        &uhf.beta_molecular_orbitals,
        &integrals,
        1.0,
        |_a: &Array2<f64>, _b: &Array2<f64>| {
            Ok((Array2::zeros((nao, nao)), Array2::zeros((nao, nao))))
        },
    )?;
    let solution = solve_stratmann(
        &operator,
        roots,
        &StratmannOptions { tolerance: 1.0e-9, ..StratmannOptions::default() },
    )?;
    Ok(solution.excitation_energies.to_vec())
}

/// The unrestricted spectrum of a closed-shell molecule must contain both the
/// restricted singlet and the restricted triplet energies.
///
/// An unrestricted response on a closed-shell reference does not separate spin:
/// its roots are the singlets and triplets interleaved, and the lowest is
/// normally the triplet. So the test is containment, not a root-by-root
/// comparison -- matching "lowest against lowest" would compare a triplet with
/// a singlet and fail for a correct implementation.
#[test]
#[ignore = "three response solves"]
fn the_unrestricted_operator_reproduces_the_restricted_spectrum() {
    let singlets = restricted_roots(ExactSpinChannel::Singlet, 3).unwrap();
    let triplets = restricted_roots(ExactSpinChannel::Triplet, 3).unwrap();
    let unrestricted = unrestricted_roots(8).unwrap();

    println!("SPECTRUM singlets     {singlets:?}");
    println!("SPECTRUM triplets     {triplets:?}");
    println!("SPECTRUM unrestricted {unrestricted:?}");

    for (label, reference) in [("singlet", &singlets), ("triplet", &triplets)] {
        for (index, &target) in reference.iter().enumerate() {
            let closest = unrestricted
                .iter()
                .map(|&value| (value - target).abs())
                .fold(f64::INFINITY, f64::min);
            assert!(
                closest < 1.0e-6,
                "restricted {label} root {index} at {target:.10} has no match in the \
                 unrestricted spectrum; closest is {closest:.3e} away. A wrong spin factor \
                 in the Coulomb or exchange-correlation term of (A+B) shows up exactly here."
            );
        }
    }
}
