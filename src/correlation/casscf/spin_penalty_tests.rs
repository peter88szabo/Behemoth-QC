//! `S^2` and the spin penalty, checked against facts that need no reference
//! code: the spectrum of `S^2` on a full `M_s = 0` space, its commutation with
//! the Hamiltonian, and that the penalty removes wrong-spin roots without
//! moving the right-spin ones.

use anyhow::Result;
use ndarray::{Array1, Array2};

use super::ci::solve_direct;
use super::ci::DirectCasHamiltonian;
use super::spin_penalty::{solve_direct_with_spin_penalty, SpinPenalty, SpinSquared};
use crate::correlation::casci::common::build_common_orbital_active_space_hamiltonian;
use crate::correlation::casci::AbInitioCasciActiveSpace;
use crate::correlation::xtb_correlation_methods::casci::ActiveSpaceIntegrals;
use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfOptions};
use crate::molecule::Molecule;
use crate::numeric::davidson::{DavidsonOperator, DavidsonOptions};
use crate::numeric::linalg::{Backend, LinAlg};

/// Water, STO-3G, CAS(4,4) on orbitals 3-6: two occupied, two virtual.
pub(super) fn water_cas_4_4() -> Result<ActiveSpaceIntegrals> {
    let mut molecule = Molecule::new(
        "3
H2O
O 0.000000 0.000000 0.000000
H 0.000000 0.757000 0.587000
H 0.000000 -0.757000 0.587000
",
    )
    .charge(0)
    .multi(1)
    .basis("sto-3g");
    let rhf = restricted_hartree_fock(&mut molecule, &RhfOptions { verbosity: 0, ..RhfOptions::default() })?;
    let resolved = AbInitioCasciActiveSpace::new(vec![3, 4, 5, 6])
        .validate_and_resolve_rhf(rhf.molecular_orbitals.ncols(), rhf.occupied_orbitals)?;
    let prepared = build_common_orbital_active_space_hamiltonian(
        &rhf.molecular_orbitals,
        &rhf.core_hamiltonian,
        rhf.nuclear_repulsion_energy,
        rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap(),
        resolved,
        2048,
    )?;
    Ok(prepared.integrals)
}

#[test]
fn spin_squared_has_the_exact_spectrum_on_a_full_space() -> Result<()> {
    // CAS(4,4), M_s = 0: 36 determinants = 20 singlets + 15 triplets + 1 quintet.
    let spin = SpinSquared::new(4, 2, 2)?;
    let n = spin.dimension();
    assert_eq!(n, 36);
    let mut matrix = Array2::<f64>::zeros((n, n));
    for column in 0..n {
        let mut unit = vec![0.0; n];
        unit[column] = 1.0;
        for (row, value) in spin.apply(&unit).into_iter().enumerate() {
            matrix[(row, column)] = value;
        }
    }
    let asymmetry = (&matrix - &matrix.t()).iter().fold(0.0_f64, |w, v| w.max(v.abs()));
    assert!(asymmetry < 1.0e-12, "S^2 is not symmetric: {asymmetry:.3e}");
    let (values, _) = LinAlg::new(Backend::Auto)?.eigh(&matrix)?;
    let count = |target: f64| values.iter().filter(|v| (**v - target).abs() < 1.0e-10).count();
    println!("  S^2 spectrum: {} x 0, {} x 2, {} x 6", count(0.0), count(2.0), count(6.0));
    assert_eq!((count(0.0), count(2.0), count(6.0)), (20, 15, 1));
    Ok(())
}

#[test]
fn spin_squared_commutes_with_the_hamiltonian() -> Result<()> {
    let integrals = water_cas_4_4()?;
    let hamiltonian = DirectCasHamiltonian::new(&integrals)?;
    let spin = SpinSquared::new(integrals.n_orbitals, integrals.n_alpha, integrals.n_beta)?;
    let n = spin.dimension();
    let vector: Vec<f64> = (0..n).map(|k| ((k as f64 + 1.0) * 0.37).sin()).collect();
    let h_then_s = spin.apply(hamiltonian.apply(&Array1::from(vector.clone()))?.as_slice().unwrap());
    let s_then_h = hamiltonian.apply(&Array1::from(spin.apply(&vector)))?;
    let worst = h_then_s
        .iter()
        .zip(s_then_h.iter())
        .fold(0.0_f64, |w, (a, b)| w.max((a - b).abs()));
    println!("  max |[H, S^2] v| = {worst:.3e}");
    assert!(worst < 1.0e-10, "S^2 does not commute with H: {worst:.3e}");
    Ok(())
}

#[test]
fn the_penalty_removes_wrong_spin_roots_and_keeps_the_singlets() -> Result<()> {
    let integrals = water_cas_4_4()?;
    let spin = SpinSquared::new(integrals.n_orbitals, integrals.n_alpha, integrals.n_beta)?;
    let options = DavidsonOptions { tolerance: 1.0e-10, ..DavidsonOptions::default() };
    let roots = 4;
    let free = solve_direct(&integrals, roots, false, options.clone())?;
    let fixed = solve_direct_with_spin_penalty(&integrals, roots, false, options, SpinPenalty::default(), None)?;
    let spins = |solution: &super::ci::DirectCasSolution| -> Vec<f64> {
        (0..roots).map(|r| spin.expectation(&solution.vectors.column(r).to_vec())).collect()
    };
    let (free_spins, fixed_spins) = (spins(&free), spins(&fixed));
    for r in 0..roots {
        println!(
            "  root {r}: free E {:.10} <S^2> {:.6}   penalised E {:.10} <S^2> {:.6}",
            free.energies[r], free_spins[r], fixed.energies[r], fixed_spins[r]
        );
    }
    assert!(fixed_spins.iter().all(|s| s.abs() < 1.0e-6), "a penalised root is not a singlet");
    // The singlets of the free solve must reappear, in order, with unchanged energies.
    let free_singlets: Vec<f64> = free
        .energies
        .iter()
        .zip(&free_spins)
        .filter(|(_, s)| s.abs() < 1.0e-6)
        .map(|(e, _)| *e)
        .collect();
    assert!(free_spins.iter().any(|s| *s > 1.0), "no triplet among the free roots; the test proves nothing");
    for (k, energy) in free_singlets.iter().enumerate() {
        assert!(
            (fixed.energies[k] - energy).abs() < 1.0e-8,
            "singlet {k} moved: {} vs {}",
            fixed.energies[k],
            energy
        );
    }
    Ok(())
}
