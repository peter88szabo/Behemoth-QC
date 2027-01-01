//! Internal identities for the active-space density matrices.
//!
//! These check the RDMs against facts that hold for *any* normalised CI vector,
//! so they fail on a wrong phase or a wrong contraction without needing an
//! external reference. The comparison against PySCF lives in
//! `reference_tests.rs`; this file is what should catch a mistake first.

use anyhow::Result;
use ndarray::Array1;

use super::rdm::{reduced_density_matrices, WeightedState};
use crate::correlation::xtb_correlation_methods::casci::{
    solve_casci_dense, ActiveSpaceIntegrals,
};

/// A small two-electron, two-orbital problem with a known CI solution.
fn h2_like_integrals() -> Result<ActiveSpaceIntegrals> {
    use ndarray::{Array2, Array4};
    let n = 2usize;
    let mut one_body = Array2::<f64>::zeros((n, n));
    one_body[(0, 0)] = -1.25;
    one_body[(1, 1)] = -0.48;
    one_body[(0, 1)] = -0.12;
    one_body[(1, 0)] = -0.12;
    let mut two_body = Array4::<f64>::zeros((n, n, n, n));
    // A crude but valid (pq|rs) with the right permutational symmetry.
    let values = [[0.67, 0.18], [0.18, 0.60]];
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    if p == q && r == s {
                        two_body[(p, q, r, s)] = values[p][r];
                    } else if p == s && q == r {
                        two_body[(p, q, r, s)] = 0.15;
                    }
                }
            }
        }
    }
    ActiveSpaceIntegrals::new(n, 1, 1, 0.0, one_body, two_body)
}

/// `tr(gamma)` must be the electron count, for any normalised CI vector.
#[test]
fn the_one_particle_trace_is_the_electron_count() -> Result<()> {
    let integrals = h2_like_integrals()?;
    let (n_orb, n_alpha, n_beta) = (
        integrals.n_orbitals,
        integrals.n_alpha,
        integrals.n_beta,
    );
    let result = solve_casci_dense(integrals, 1)?;
    let ci = result.states[0].ci_vector.to_vec();
    let rdms = reduced_density_matrices(
        &[WeightedState {
            ci_vector: &ci,
            weight: 1.0,
        }],
        &result.determinants,
        n_orb,
    )?;
    let electrons = (n_alpha + n_beta) as f64;
    println!("  tr(gamma) = {:.12}, expected {electrons}", rdms.electron_count());
    assert!(
        (rdms.electron_count() - electrons).abs() < 1.0e-10,
        "tr(gamma) = {} but the state has {electrons} electrons",
        rdms.electron_count()
    );
    Ok(())
}

/// `sum_pq Gamma_ppqq = N(N-1)`: the number of ordered electron pairs.
///
/// This is the identity that holds for *any* state. `sum_pq Gamma_pqqp` looks
/// like a companion to it and is not: PySCF gives 2, -6 and 0 for two-, six-
/// and four-electron cases, because that contraction is state dependent. An
/// earlier revision of this test asserted the latter and failed against a
/// correct density matrix.
#[test]
fn the_two_particle_trace_matches_the_electron_pair_count() -> Result<()> {
    let integrals = h2_like_integrals()?;
    let (n_orb, n_alpha, n_beta) = (
        integrals.n_orbitals,
        integrals.n_alpha,
        integrals.n_beta,
    );
    let result = solve_casci_dense(integrals, 1)?;
    let ci = result.states[0].ci_vector.to_vec();
    let rdms = reduced_density_matrices(
        &[WeightedState {
            ci_vector: &ci,
            weight: 1.0,
        }],
        &result.determinants,
        n_orb,
    )?;
    let mut trace = 0.0;
    for p in 0..n_orb {
        for q in 0..n_orb {
            trace += rdms.two_particle[(p, p, q, q)];
        }
    }
    let electrons = (n_alpha + n_beta) as f64;
    let expected = electrons * (electrons - 1.0);
    println!("  sum Gamma_ppqq = {trace:.12}, expected {expected}");
    assert!(
        (trace - expected).abs() < 1.0e-10,
        "sum Gamma_ppqq = {trace} but expected {expected}"
    );
    Ok(())
}

/// The energy rebuilt from the densities must be the CI energy.
///
/// This is the strongest internal check: it exercises both densities, their
/// relative normalisation, and every phase, against a number the CI solver
/// produced independently.
#[test]
fn the_energy_rebuilt_from_the_densities_is_the_ci_energy() -> Result<()> {
    let integrals = h2_like_integrals()?;
    let n_orb = integrals.n_orbitals;
    let one_body = integrals.one_body.clone();
    let two_body = integrals.two_body.clone();
    let core = integrals.core_energy;
    let result = solve_casci_dense(integrals, 1)?;
    let ci = result.states[0].ci_vector.to_vec();
    let energy = result.states[0].energy;

    let rdms = reduced_density_matrices(
        &[WeightedState {
            ci_vector: &ci,
            weight: 1.0,
        }],
        &result.determinants,
        n_orb,
    )?;

    let mut rebuilt = core;
    for p in 0..n_orb {
        for q in 0..n_orb {
            rebuilt += one_body[(p, q)] * rdms.one_particle[(p, q)];
        }
    }
    for p in 0..n_orb {
        for q in 0..n_orb {
            for r in 0..n_orb {
                for s in 0..n_orb {
                    rebuilt += 0.5 * two_body[(p, q, r, s)] * rdms.two_particle[(p, q, r, s)];
                }
            }
        }
    }
    println!("  CI energy {energy:.12}, rebuilt {rebuilt:.12}, diff {:.3e}", (rebuilt - energy).abs());
    assert!(
        (rebuilt - energy).abs() < 1.0e-9,
        "energy from the densities is {rebuilt}, CI gave {energy}"
    );
    Ok(())
}

/// Averaging one state with itself must reproduce the single-state density.
///
/// Cheap, but it pins the weighting path that state-averaged CASSCF will use
/// before there is any state-averaged calculation to test it with.
#[test]
fn averaging_a_state_with_itself_changes_nothing() -> Result<()> {
    let integrals = h2_like_integrals()?;
    let n_orb = integrals.n_orbitals;
    let result = solve_casci_dense(integrals, 1)?;
    let ci: Array1<f64> = result.states[0].ci_vector.clone();
    let values = ci.to_vec();

    let single = reduced_density_matrices(
        &[WeightedState {
            ci_vector: &values,
            weight: 1.0,
        }],
        &result.determinants,
        n_orb,
    )?;
    let halved = reduced_density_matrices(
        &[
            WeightedState {
                ci_vector: &values,
                weight: 0.5,
            },
            WeightedState {
                ci_vector: &values,
                weight: 0.5,
            },
        ],
        &result.determinants,
        n_orb,
    )?;
    let worst = single
        .one_particle
        .iter()
        .zip(halved.one_particle.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(worst < 1.0e-12, "weighting changed the density by {worst:.3e}");
    Ok(())
}

// ---------------------------------------------------------------------------
// Orbital gradient
// ---------------------------------------------------------------------------

use ndarray::Array2;

use super::generalised_fock::{orbital_gradient, OrbitalGradientInput};
use super::transform::solve_at_orbitals;
use crate::correlation::casci::AbInitioCasciActiveSpace;
use crate::correlation::xtb_correlation_methods::casci::{CasciOptions, SolverMode};
use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfOptions};
use crate::molecule::Molecule;
use crate::solver::orbital_rotation::matrix_exponential;

fn dense_ci_options() -> CasciOptions {
    CasciOptions {
        solver: SolverMode::Dense,
        build_dense_hamiltonian: true,
        ..CasciOptions::default()
    }
}

/// The orbital gradient must be the derivative of the CI energy along `kappa`.
///
/// This is the check that matters for the orbital half of CASSCF. It does not
/// compare against another code: it differentiates the very energy the CI
/// solver produces, so a wrong sign, a missing inactive term or a transposed
/// index fails it regardless of whether anyone else would agree.
#[test]
fn the_orbital_gradient_matches_finite_differences() -> Result<()> {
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
    // Water in STO-3G: 7 orbitals, 10 electrons, 5 doubly occupied. A CAS(4,3)
    // on orbitals 3-5 keeps the CI space trivial; the gradient does not care
    // how large it is, only that every orbital class is represented -- there
    // are inactive, active and virtual orbitals here, and the three enter the
    // generalised Fock by different formulae.
    let rhf = restricted_hartree_fock(
        &mut molecule,
        &RhfOptions {
            verbosity: 0,
            ..RhfOptions::default()
        },
    )?;
    let eris = rhf
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .expect("RHF retains packed AO ERIs");
    let active_space = AbInitioCasciActiveSpace::new(vec![3, 4, 5]);
    let occupied = rhf.occupied_orbitals;
    let orbitals = rhf.molecular_orbitals.clone();
    let n_mo = orbitals.ncols();

    let energy_at = |coefficients: &Array2<f64>| -> Result<f64> {
        Ok(solve_at_orbitals(
            coefficients,
            &rhf.core_hamiltonian,
            rhf.nuclear_repulsion_energy,
            eris,
            &active_space,
            occupied,
            &dense_ci_options(),
            2048,
            1,
            false,
        )?
        .energy)
    };

    let solved = solve_at_orbitals(
        &orbitals,
        &rhf.core_hamiltonian,
        rhf.nuclear_repulsion_energy,
        eris,
        &active_space,
        occupied,
        &dense_ci_options(),
        2048,
        1,
        false,
    )?;
    let ci = solved.ci_vectors.column(0).to_vec();
    let rdms = reduced_density_matrices(
        &[WeightedState {
            ci_vector: &ci,
            weight: 1.0,
        }],
        &solved.determinants,
        solved.active.len(),
    )?;
    let analytic = orbital_gradient(
        &OrbitalGradientInput {
            molecular_orbitals: &orbitals,
            core_hamiltonian: &rhf.core_hamiltonian,
            ao_eris: eris,
            inactive: &solved.inactive,
            active: &solved.active,
        },
        &rdms.one_particle,
        &rdms.two_particle,
    )?;

    // Differentiate along a few independent rotations rather than all of them:
    // each finite difference needs two CI solves.
    // One pair from each class that actually couples: inactive-active,
    // inactive-virtual, active-virtual and active-active. A probe list that
    // happened to be all zeros would pass against any gradient at all, so the
    // test asserts below that at least one is non-trivial.
    let probes = [
        (1usize, 5usize),
        (2, 4),
        (0, 3),
        (1, 6),
        (4, 6),
        (3, 5),
    ];
    let step = 1.0e-4;
    let mut worst = 0.0_f64;
    for &(p, q) in probes.iter() {
        if p >= n_mo || q >= n_mo {
            continue;
        }
        let displace = |sign: f64| -> Result<f64> {
            let mut kappa = Array2::<f64>::zeros((n_mo, n_mo));
            kappa[(p, q)] = sign * step;
            kappa[(q, p)] = -sign * step;
            let rotated = orbitals.dot(&matrix_exponential(&kappa));
            energy_at(&rotated)
        };
        let numerical = (displace(1.0)? - displace(-1.0)?) / (2.0 * step);
        // g is dE/dkappa_pq with kappa antisymmetric, so the independent
        // parameter pq picks up both pq and qp.
        let value = analytic.gradient[(p, q)];
        println!("  kappa[{p},{q}]: analytic {value:+.8}  finite difference {numerical:+.8}");
        worst = worst.max((value - numerical).abs());
    }
    println!("  worst |analytic - finite difference| = {worst:.3e}");
    let largest = probes
        .iter()
        .filter(|(p, q)| *p < n_mo && *q < n_mo)
        .map(|&(p, q)| analytic.gradient[(p, q)].abs())
        .fold(0.0_f64, f64::max);
    assert!(
        largest > 1.0e-4,
        "every probed rotation has a vanishing gradient ({largest:.3e}); this tests nothing"
    );
    assert!(
        worst < 1.0e-6,
        "orbital gradient disagrees with finite differences by {worst:.3e}"
    );
    Ok(())
}

/// Where the time goes in one CASSCF cycle.
///
/// Not a correctness test: it is recorded because the answer was surprising.
/// The integral transformation is free and the CI solve is not -- 0.9 s for a
/// 400-determinant CAS(6,6) with the dense solver, 6.8 s with Davidson. Since
/// a macro-iteration performs tens of CI solves, that one number sets the cost
/// of the whole method, and it lives in the shared CASCI solver rather than in
/// anything CASSCF adds.
#[test]
#[ignore = "timing probe, not a correctness check"]
fn debug_single_ci_solve_cost() -> Result<()> {
    use crate::correlation::xtb_correlation_methods::casci::SolverMode;
    use std::time::Instant;

    let mut molecule = Molecule::new(
        "2
N2
N 0.000000 0.000000 0.000000
N 0.000000 0.000000 1.120000
",
    )
    .charge(0)
    .multi(1)
    .basis("sto-3g");
    let rhf = restricted_hartree_fock(
        &mut molecule,
        &RhfOptions {
            verbosity: 0,
            ..RhfOptions::default()
        },
    )?;
    let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let active_space = AbInitioCasciActiveSpace::new(vec![4, 5, 6, 7, 8, 9]);

    for (label, solver, dense) in [
        ("dense   ", SolverMode::Dense, true),
        ("davidson", SolverMode::Davidson, false),
    ] {
        let ci = CasciOptions {
            solver,
            build_dense_hamiltonian: dense,
            ..CasciOptions::default()
        };
        // Separate the two halves: transformation, then the CI solve alone.
        use crate::correlation::casci::common::build_common_orbital_active_space_hamiltonian;
        use crate::correlation::xtb_correlation_methods::casci::solve_casci;
        let resolved = active_space
            .validate_and_resolve_rhf(rhf.molecular_orbitals.ncols(), rhf.occupied_orbitals)?;
        let transform_start = Instant::now();
        let prepared = build_common_orbital_active_space_hamiltonian(
            &rhf.molecular_orbitals,
            &rhf.core_hamiltonian,
            rhf.nuclear_repulsion_energy,
            eris,
            resolved,
            2048,
        )?;
        let transform_seconds = transform_start.elapsed().as_secs_f64();
        let ci_start = Instant::now();
        let casci = solve_casci(prepared.integrals, ci)?;
        let ci_seconds = ci_start.elapsed().as_secs_f64();
        println!(
            "  {label}: {} determinants   transform {:.4} s   CI {:.4} s   E = {:.10}",
            casci.determinants.len(),
            transform_seconds,
            ci_seconds,
            casci.states[0].energy
        );
    }
    Ok(())
}

/// The direct CI Hamiltonian must reproduce the shared CASCI solver exactly.
///
/// Two independent routes to the same eigenvalue: the shared solver evaluates
/// `<I|H|J>` through the general operator-string machinery, this one contracts
/// string addressing tables. They share no code below the integrals, so a
/// wrong phase, a wrong `k_pq` fold or a wrong diagonal shows up here.
#[test]
fn the_direct_ci_hamiltonian_reproduces_the_shared_solver() -> Result<()> {
    use std::time::Instant;

    use super::ci::DirectCasHamiltonian;
    use crate::correlation::xtb_correlation_methods::casci::{solve_casci_dense, SolverMode};
    use crate::numeric::davidson::{davidson_lowest, DavidsonOperator, DavidsonOptions};

    let mut molecule = Molecule::new(
        "2
N2
N 0.000000 0.000000 0.000000
N 0.000000 0.000000 1.120000
",
    )
    .charge(0)
    .multi(1)
    .basis("sto-3g");
    let rhf = restricted_hartree_fock(
        &mut molecule,
        &RhfOptions {
            verbosity: 0,
            ..RhfOptions::default()
        },
    )?;
    let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let active_space = AbInitioCasciActiveSpace::new(vec![4, 5, 6, 7, 8, 9]);
    let resolved =
        active_space.validate_and_resolve_rhf(rhf.molecular_orbitals.ncols(), rhf.occupied_orbitals)?;
    let prepared = crate::correlation::casci::common::build_common_orbital_active_space_hamiltonian(
        &rhf.molecular_orbitals,
        &rhf.core_hamiltonian,
        rhf.nuclear_repulsion_energy,
        eris,
        resolved,
        2048,
    )?;
    let integrals = prepared.integrals.clone();

    let reference_start = Instant::now();
    let reference = solve_casci_dense(integrals.clone(), 1)?;
    let reference_seconds = reference_start.elapsed().as_secs_f64();

    let direct_start = Instant::now();
    let hamiltonian = DirectCasHamiltonian::new(&integrals)?;
    let solved = davidson_lowest(&hamiltonian, 1, DavidsonOptions::default())?;
    let direct_seconds = direct_start.elapsed().as_secs_f64();

    let expected = reference.states[0].energy;
    let obtained = solved.eigenvalues[0];
    println!(
        "  shared solver {expected:.10} in {reference_seconds:.3} s;  \
         direct {obtained:.10} in {direct_seconds:.3} s  \
         ({} determinants, speedup {:.0}x)",
        hamiltonian.dimension(),
        reference_seconds / direct_seconds.max(1.0e-9)
    );
    assert!(
        (obtained - expected).abs() < 1.0e-8,
        "direct CI gives {obtained:.10}, shared solver {expected:.10}"
    );
    let _ = SolverMode::Dense;
    Ok(())
}

/// The state-averaged orbital gradient must be the derivative of the
/// state-averaged energy.
///
/// The single-state finite-difference test above cannot see a mistake that
/// only appears when two different CI vectors are averaged. Water CAS(4,4)
/// has no virtual orbitals, so all twelve independent rotations are probed,
/// with both roots re-solved at every displaced geometry.
#[test]
fn the_state_averaged_gradient_matches_finite_differences() -> Result<()> {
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
    let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let active_space = AbInitioCasciActiveSpace::new(vec![3, 4, 5, 6]);
    let weights = [0.5, 0.5];
    let solve = |coefficients: &Array2<f64>| {
        solve_at_orbitals(
            coefficients,
            &rhf.core_hamiltonian,
            rhf.nuclear_repulsion_energy,
            eris,
            &active_space,
            rhf.occupied_orbitals,
            &dense_ci_options(),
            2048,
            2,
            false,
        )
    };
    let averaged = |coefficients: &Array2<f64>| -> Result<f64> {
        let solved = solve(coefficients)?;
        Ok(weights.iter().zip(&solved.state_energies).map(|(w, e)| w * e).sum())
    };
    // Start away from the RHF orbitals, so the test is not at a special point.
    let n_mo = rhf.molecular_orbitals.ncols();
    let mut kick = Array2::<f64>::zeros((n_mo, n_mo));
    kick[(4, 1)] = 0.05;
    kick[(1, 4)] = -0.05;
    kick[(6, 2)] = -0.03;
    kick[(2, 6)] = 0.03;
    let orbitals = rhf.molecular_orbitals.dot(&matrix_exponential(&kick));

    let solved = solve(&orbitals)?;
    let vectors: Vec<Vec<f64>> = (0..2).map(|r| solved.ci_vectors.column(r).to_vec()).collect();
    let states: Vec<WeightedState> = vectors
        .iter()
        .zip(&weights)
        .map(|(v, &w)| WeightedState { ci_vector: v, weight: w })
        .collect();
    let rdms = reduced_density_matrices(&states, &solved.determinants, solved.active.len())?;
    let analytic = orbital_gradient(
        &OrbitalGradientInput {
            molecular_orbitals: &orbitals,
            core_hamiltonian: &rhf.core_hamiltonian,
            ao_eris: eris,
            inactive: &solved.inactive,
            active: &solved.active,
        },
        &rdms.one_particle,
        &rdms.two_particle,
    )?;
    let step = 1.0e-4;
    let mut worst = 0.0_f64;
    for &p in &solved.active {
        for &q in &solved.inactive {
            let displace = |sign: f64| -> Result<f64> {
                let mut kappa = Array2::<f64>::zeros((n_mo, n_mo));
                kappa[(p, q)] = sign * step;
                kappa[(q, p)] = -sign * step;
                averaged(&orbitals.dot(&matrix_exponential(&kappa)))
            };
            let numerical = (displace(1.0)? - displace(-1.0)?) / (2.0 * step);
            let value = analytic.gradient[(p, q)];
            println!("  kappa[{p},{q}]: analytic {value:+.8}  finite difference {numerical:+.8}");
            worst = worst.max((value - numerical).abs());
        }
    }
    println!("  worst |analytic - finite difference| = {worst:.3e}");
    assert!(worst < 1.0e-6, "state-averaged gradient disagrees with finite differences by {worst:.3e}");
    Ok(())
}

/// The one-GEMM RDM builder must reproduce the table-scanning one, for one
/// state and for a weighted average of two.
#[test]
fn the_gemm_density_builder_matches_the_scanning_one() -> Result<()> {
    use super::rdm::reduced_density_matrices_scan;
    use super::rdm_gemm::reduced_density_matrices_gemm;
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
    let solved = solve_at_orbitals(
        &rhf.molecular_orbitals,
        &rhf.core_hamiltonian,
        rhf.nuclear_repulsion_energy,
        rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap(),
        &AbInitioCasciActiveSpace::new(vec![2, 3, 4, 5, 6]),
        rhf.occupied_orbitals,
        &dense_ci_options(),
        2048,
        2,
        false,
    )?;
    let v0 = solved.ci_vectors.column(0).to_vec();
    let v1 = solved.ci_vectors.column(1).to_vec();
    let n = solved.active.len();
    for states in [
        vec![WeightedState { ci_vector: &v0, weight: 1.0 }],
        vec![WeightedState { ci_vector: &v0, weight: 0.3 }, WeightedState { ci_vector: &v1, weight: 0.7 }],
    ] {
        let scan = reduced_density_matrices_scan(&states, &solved.determinants, n)?;
        let gemm = reduced_density_matrices_gemm(&states, &solved.determinants, n)?;
        let one = (&scan.one_particle - &gemm.one_particle).iter().fold(0.0_f64, |w, v| w.max(v.abs()));
        let two = (&scan.two_particle - &gemm.two_particle).iter().fold(0.0_f64, |w, v| w.max(v.abs()));
        println!("  {} state(s): max |d gamma| {one:.2e}, max |d Gamma| {two:.2e}", states.len());
        assert!(one < 1.0e-12 && two < 1.0e-12, "GEMM RDMs differ: {one:.2e} {two:.2e}");
    }
    Ok(())
}

#[test]
fn the_blocked_density_builder_matches_the_scanning_one() -> Result<()> {
    use super::rdm::reduced_density_matrices_scan;
    use super::rdm_blocked::reduced_density_matrices_blocked;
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
    let solved = solve_at_orbitals(
        &rhf.molecular_orbitals,
        &rhf.core_hamiltonian,
        rhf.nuclear_repulsion_energy,
        rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap(),
        &AbInitioCasciActiveSpace::new(vec![2, 3, 4, 5, 6]),
        rhf.occupied_orbitals,
        &dense_ci_options(),
        2048,
        2,
        false,
    )?;
    let v0 = solved.ci_vectors.column(0).to_vec();
    let v1 = solved.ci_vectors.column(1).to_vec();
    let n = solved.active.len();
    for states in [
        vec![WeightedState { ci_vector: &v0, weight: 1.0 }],
        vec![WeightedState { ci_vector: &v0, weight: 0.3 }, WeightedState { ci_vector: &v1, weight: 0.7 }],
    ] {
        let scan = reduced_density_matrices_scan(&states, &solved.determinants, n)?;
        let blocked = reduced_density_matrices_blocked(&states, &solved.determinants, n)?;
        let one = (&scan.one_particle - &blocked.one_particle).iter().fold(0.0_f64, |w, v| w.max(v.abs()));
        let two = (&scan.two_particle - &blocked.two_particle).iter().fold(0.0_f64, |w, v| w.max(v.abs()));
        println!("  {} state(s): max |d gamma| {one:.2e}, max |d Gamma| {two:.2e}", states.len());
        assert!(one < 1.0e-12 && two < 1.0e-12, "blocked RDMs differ: {one:.2e} {two:.2e}");
    }
    Ok(())
}

/// GEMM against blocked density builders at CAS(12,12) size (853,776
/// determinants) on an arbitrary normalised vector. Run with
/// `cargo test --release --lib time_casscf_density_builders_cas12 -- --ignored --nocapture`.
#[test]
#[ignore]
fn time_casscf_density_builders_cas12() -> Result<()> {
    use super::rdm_blocked::reduced_density_matrices_blocked;
    use super::rdm_gemm::reduced_density_matrices_gemm;
    use crate::correlation::xtb_correlation_methods::casci::determinant::generate_bitstrings;
    use crate::correlation::xtb_correlation_methods::casci::Determinant;
    let n = 12;
    let strings = generate_bitstrings(n, 6)?;
    let determinants: Vec<Determinant> = strings
        .iter()
        .flat_map(|&a| strings.iter().map(move |&b| Determinant { alpha_bits: a, beta_bits: b }))
        .collect();
    let mut psi: Vec<f64> = (0..determinants.len()).map(|i| (i as f64 * 0.7318).sin() + 0.1 * (i as f64 * 1.913).cos()).collect();
    let norm = psi.iter().map(|x| x * x).sum::<f64>().sqrt();
    psi.iter_mut().for_each(|x| *x /= norm);
    let states = [WeightedState { ci_vector: &psi, weight: 1.0 }];
    for _ in 0..2 {
        let t = std::time::Instant::now();
        let gemm = reduced_density_matrices_gemm(&states, &determinants, n)?;
        let gemm_seconds = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let blocked = reduced_density_matrices_blocked(&states, &determinants, n)?;
        let blocked_seconds = t.elapsed().as_secs_f64();
        let two = (&gemm.two_particle - &blocked.two_particle).iter().fold(0.0_f64, |w, v| w.max(v.abs()));
        println!(
            "  CAS(12,12) {} determinants, {} threads: gemm {gemm_seconds:.3} s, blocked {blocked_seconds:.3} s, max |d Gamma| {two:.2e}",
            determinants.len(),
            rayon::current_num_threads()
        );
        assert!(two < 1.0e-10);
    }
    Ok(())
}
