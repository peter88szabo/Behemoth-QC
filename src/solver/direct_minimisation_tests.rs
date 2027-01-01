//! Direct-minimisation tests, restricted and unrestricted.
//!
//! Validated on Hartree-Fock rather than Kohn-Sham, deliberately. The orbital
//! gradient `G = 2 (n_q - n_p) F` is the same object for both -- only the matrix
//! called `F` differs -- and Hartree-Fock's Fock build is one function call, so
//! an error in the rotation, the gradient convention or the L-BFGS step shows up
//! here without any exchange-correlation machinery in the way.
//!
//! The unrestricted case is tested on a **closed-shell** molecule on purpose.
//! Two independent spin channels, started from displaced orbitals, must come
//! back to the restricted answer -- a number known independently from the SCF.
//! If the two-channel bookkeeping were wrong, the channels would drift apart
//! and land somewhere else.

use ndarray::Array2;

use super::direct_minimisation::{
    canonicalise, closed_shell_occupations, minimise_over_orbital_rotations,
    orbital_gradient_from_fock, orbital_directional_derivative, unrestricted_occupations,
    DirectMinimisationOptions,
};
use super::orbital_rotation::{matrix_exponential, rotate_active_orbitals};
use crate::hamiltonian::hartree_fock::{RhfOptions, RhfResult};
use crate::molecule::Molecule;

const WATER: &str = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";

/// The full antisymmetric representation stores each physical rotation twice.
/// Compare its line-search slope against the independently evaluated energy
/// E = 2 c_occ^T h c_occ, both at the start and at a nonzero trial scale.
#[test]
fn line_search_slope_counts_each_orbital_pair_once() {
    let h = ndarray::array![[-1.0, 0.2], [0.2, 0.5]];
    let direction = ndarray::array![[0.0, 0.3], [-0.3, 0.0]];
    let flat_direction: Vec<_> = direction.iter().copied().collect();
    let energy = |scale: f64| {
        let orbitals = matrix_exponential(&(&direction * scale));
        let occupied = orbitals.column(0);
        2.0 * occupied.dot(&h.dot(&occupied))
    };
    for scale in [0.0, 0.4] {
        let orbitals = matrix_exponential(&(&direction * scale));
        let fock_mo = orbitals.t().dot(&h).dot(&orbitals);
        let gradient = orbital_gradient_from_fock(&fock_mo, &[2.0, 0.0]);
        let flat_gradient: Vec<_> = gradient.iter().copied().collect();
        let analytic = orbital_directional_derivative(&flat_gradient, &flat_direction);
        let step = 1e-5;
        let numerical = (energy(scale + step) - energy(scale - step)) / (2.0 * step);
        assert!((analytic - numerical).abs() < 1e-9, "{analytic} != {numerical}");
    }
}

fn reference(basis: &str) -> RhfResult {
    let mut molecule = Molecule::new(WATER).charge(0).multi(1).basis(basis);
    molecule
        .hartree_fock_closed_shell(&RhfOptions {
            verbosity: 0,
            ..RhfOptions::default()
        })
        .expect("the reference converges")
}

/// Generate the same displaced water determinant for any eigensolver signs.
/// Flipping a column of C preserves its density, but a subsequent fixed
/// occupied–virtual rotation U generally gives a different density for C U.
/// Orient each nondegenerate reference orbital by its largest AO component
/// first. Use the first index within sqrt(machine epsilon) of that relative
/// maximum to resolve symmetry-related ties across parallel Fock reductions.
/// This is a fixture convention for water, with no change to physical MOs.
fn displaced(orbitals: &Array2<f64>, seed: usize) -> Array2<f64> {
    let count = orbitals.ncols();
    let mut oriented = orbitals.clone();
    for mut orbital in oriented.columns_mut() {
        let peak = orbital.iter().map(|x| x.abs()).fold(0.0, f64::max);
        assert!(peak > 0.0);
        let pivot = orbital
            .iter()
            .find(|x| x.abs() >= peak * (1.0 - f64::EPSILON.sqrt()))
            .unwrap();
        if *pivot < 0.0 {
            orbital *= -1.0;
        }
    }
    let mut generator = Array2::<f64>::zeros((count, count));
    for p in 0..count {
        for q in (p + 1)..count {
            let value = 0.05 * (((p * 11 + q * 5 + seed) % 7) as f64 - 3.0);
            generator[(p, q)] = value;
            generator[(q, p)] = -value;
        }
    }
    rotate_active_orbitals(&oriented, 0..count, &matrix_exponential(&generator))
}

#[test]
fn the_line_search_fixture_is_independent_of_orbital_signs() {
    let reference = reference("6-31g");
    let orbitals = &reference.molecular_orbitals;
    let mut reversed = orbitals.clone();
    // Include both occupied and virtual columns. A global sign alone would
    // preserve the displaced determinant even without the phase convention.
    for mut column in reversed.columns_mut().into_iter().step_by(2) {
        column *= -1.0;
    }
    for seed in 0..3 {
        assert_eq!(displaced(orbitals, seed), displaced(&reversed, seed));
    }
}

// ---------------------------------------------------------------------------
// Restricted: one spin channel
// ---------------------------------------------------------------------------

/// A closed-shell Hartree-Fock evaluator over the spin-general interface.
fn restricted_evaluator(
    result: &RhfResult,
) -> impl FnMut(&[Array2<f64>]) -> anyhow::Result<(f64, Vec<Array2<f64>>)> + '_ {
    let core = result.core_hamiltonian.clone();
    let eris = result
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .expect("the reference retained its packed ERIs");
    let nuclear = result.nuclear_repulsion_energy;
    let occupied = result.occupied_orbitals;

    move |coefficients: &[Array2<f64>]| {
        let block = coefficients[0].slice(ndarray::s![.., ..occupied]).to_owned();
        let density = block.dot(&block.t()) * 2.0;
        let fock = crate::hamiltonian::hartree_fock::matrices::
            build_fock_matrix_with_exact_exchange_fraction(&core, &density, eris, 1.0)?;
        let electronic = 0.5 * (&density * &(&core + &fock)).sum();
        Ok((nuclear + electronic, vec![fock]))
    }
}

#[test]
fn the_gradient_matches_finite_differences() {
    // The check that catches a wrong sign or a wrong factor: it differentiates
    // the actual energy along one antisymmetric rotation parameter at a time.
    let result = reference("sto-3g");
    let occupations = closed_shell_occupations(
        result.molecular_orbitals.ncols(),
        result.occupied_orbitals,
    );
    let count = result.molecular_orbitals.ncols();
    let mut evaluate = restricted_evaluator(&result);

    let start = displaced(&result.molecular_orbitals, 3);
    let (_, fock) = evaluate(std::slice::from_ref(&start)).expect("evaluates");
    let fock_mo = start.t().dot(&fock[0].dot(&start));
    let analytic = orbital_gradient_from_fock(&fock_mo, &occupations[0]);

    let displacement = 1.0e-4;
    let mut worst = 0.0f64;
    for p in 0..count {
        for q in (p + 1)..count {
            if occupations[0][p] == occupations[0][q] {
                continue; // redundant rotation, zero by construction
            }
            let mut direction = Array2::<f64>::zeros((count, count));
            direction[(p, q)] = 1.0;
            direction[(q, p)] = -1.0;

            let mut energies = [0.0f64; 2];
            for (slot, sign) in [(0usize, 1.0f64), (1, -1.0)] {
                let rotation = matrix_exponential(&(&direction * (sign * displacement)));
                let moved = rotate_active_orbitals(&start, 0..count, &rotation);
                energies[slot] = evaluate(std::slice::from_ref(&moved)).expect("evaluates").0;
            }
            let numerical = (energies[0] - energies[1]) / (2.0 * displacement);
            worst = worst.max((analytic[(p, q)] - numerical).abs());
        }
    }
    assert!(
        worst < 1.0e-6,
        "analytic vs finite-difference orbital gradient differs by {worst:.3e}"
    );
}

#[test]
fn the_occupied_and_virtual_blocks_are_redundant() {
    // Rotations within the occupied space, or within the virtual space, leave a
    // single determinant unchanged. The gradient must be exactly zero there --
    // not small, zero -- or the optimiser would wander along directions that
    // cannot lower the energy.
    let occupations = closed_shell_occupations(7, 5);
    let fock_mo = Array2::from_shape_fn((7, 7), |(p, q)| 1.0 + p as f64 + 3.0 * q as f64);
    let gradient = orbital_gradient_from_fock(&fock_mo, &occupations[0]);

    for p in 0..7 {
        for q in 0..7 {
            if occupations[0][p] == occupations[0][q] {
                assert_eq!(gradient[(p, q)], 0.0, "redundant rotation ({p},{q})");
            }
        }
    }
}

#[test]
fn restricted_minimisation_recovers_the_scf_solution() {
    for basis in ["sto-3g", "6-31g"] {
        let result = reference(basis);
        let occupations = closed_shell_occupations(
            result.molecular_orbitals.ncols(),
            result.occupied_orbitals,
        );
        let start = displaced(&result.molecular_orbitals, 0);

        let mut evaluate = restricted_evaluator(&result);
        let displaced_energy = evaluate(std::slice::from_ref(&start)).expect("evaluates").0;
        assert!(
            displaced_energy > result.total_energy + 1.0e-4,
            "{basis}: the displacement must actually raise the energy"
        );

        let solution = minimise_over_orbital_rotations(
            vec![start],
            &occupations,
            &DirectMinimisationOptions {
                gradient_threshold: 1.0e-7,
                ..DirectMinimisationOptions::default()
            },
            evaluate,
        )
        .expect("the minimisation runs");

        assert!(solution.converged, "{basis}: |g| = {:.3e}", solution.gradient_norm);
        let difference = (solution.energy - result.total_energy).abs();
        assert!(
            difference < 1.0e-8,
            "{basis}: got {} against SCF {}, difference {difference:.3e}",
            solution.energy,
            result.total_energy
        );
    }
}

#[test]
fn minimisation_is_a_no_op_at_the_scf_solution() {
    let result = reference("sto-3g");
    let occupations = closed_shell_occupations(
        result.molecular_orbitals.ncols(),
        result.occupied_orbitals,
    );
    let solution = minimise_over_orbital_rotations(
        vec![result.molecular_orbitals.clone()],
        &occupations,
        &DirectMinimisationOptions {
            gradient_threshold: 1.0e-7,
            ..DirectMinimisationOptions::default()
        },
        restricted_evaluator(&result),
    )
    .expect("runs");

    assert!(solution.converged);
    assert_eq!(solution.iterations, 1, "a converged start needs no step");
    assert!((solution.energy - result.total_energy).abs() < 1.0e-9);
}

/// Check a last step whose physical energy decrease is smaller than the
/// rounding of a large constant offset. For one doubly occupied orbital at
/// angle θ and h = diag(0, 1) Eh, E = −75 + 2 sin²θ and |g| = 2 |sin 2θ|.
/// A 45 nanoradian step from 60 nanoradians crosses the gradient threshold.
/// Limit the search to one trial so a rejected step leaves the seed intact.
#[test]
fn roundoff_can_only_rescue_an_unresolved_downhill_rotation() {
    let run = |radius: f64, noise: f64, resolution: f64| {
        let theta = 6.0e-8;
        let start = matrix_exponential(&ndarray::array![[0.0, -theta], [theta, 0.0]]);
        let mut initial = true;
        minimise_over_orbital_rotations(
            vec![start],
            &closed_shell_occupations(2, 1),
            &DirectMinimisationOptions {
                gradient_threshold: 1.0e-7,
                trust_radius: radius,
                energy_resolution: resolution,
                line_search_steps: 1,
                max_iterations: 2,
                ..DirectMinimisationOptions::default()
            },
            |orbitals| {
                let mut energy = -75.0 + 2.0 * orbitals[0][(1, 0)].powi(2);
                if !initial {
                    energy += noise;
                }
                initial = false;
                Ok((energy, vec![ndarray::array![[0.0, 0.0], [0.0, 1.0]]]))
            },
        )
        .expect("two-level rotation")
    };
    let noise = 3.0 * f64::EPSILON * 75.0;
    let good = run(4.5e-8, noise, 1.0e-11);
    assert!(good.converged && good.gradient_norm < 1.0e-7);
    assert_eq!(good.energy_evaluations, 2);
    assert!((good.orbitals[0][(1, 0)] - 1.5e-8).abs() < 1.0e-14);

    // Reject a resolved increase, a rise above the requested resolution
    // and a step too short to flatten the directional derivative.
    for rejected in [
        run(4.5e-8, 1.0e-9, 1.0e-11),
        run(4.5e-8, noise, 1.0e-14),
        run(1.0e-9, noise, 1.0e-11),
    ] {
        assert!((rejected.orbitals[0][(1, 0)] - 6.0e-8).abs() < 1.0e-14);
    }
}

#[test]
fn the_line_search_beats_one_energy_evaluation_per_iteration_on_average() {
    // The slope at a trial point comes from the Fock matrices that trial
    // already returned, so a step meeting both Wolfe conditions is recognised
    // without a second build. The earlier search had no slope: it found out
    // that a step was long enough only by doubling it and paying a build to
    // watch that fail, once per iteration, every iteration. That put a hard
    // floor of two evaluations per iteration on every run it ever made, which
    // is what this asserts against.
    let mut total_iterations = 0usize;
    let mut total_evaluations = 0usize;
    let mut single_build_cases = 0usize;
    for basis in ["sto-3g", "6-31g"] {
        let result = reference(basis);
        let occupations =
            closed_shell_occupations(result.molecular_orbitals.ncols(), result.occupied_orbitals);
        for seed in 0..3 {
            let solution = minimise_over_orbital_rotations(
                vec![displaced(&result.molecular_orbitals, seed)],
                &occupations,
                &DirectMinimisationOptions {
                    gradient_threshold: 1.0e-7,
                    ..DirectMinimisationOptions::default()
                },
                restricted_evaluator(&result),
            )
            .expect("the minimisation runs");
            assert!(
                solution.converged && solution.gradient_norm < 1.0e-7,
                "{basis} seed {seed}: |g| = {:.3e}",
                solution.gradient_norm
            );
            assert!(
                (solution.energy - result.total_energy).abs() < 1.0e-8,
                "{basis} seed {seed}: reached {} against SCF {}",
                solution.energy,
                result.total_energy
            );
            if solution.energy_evaluations == solution.iterations {
                single_build_cases += 1;
            }
            total_iterations += solution.iterations;
            total_evaluations += solution.energy_evaluations;
        }
    }

    assert!(
        total_evaluations < 2 * total_iterations,
        "{total_evaluations} evaluations over {total_iterations} iterations is not below the \
         two-per-iteration floor the probing search could never beat"
    );
    assert!(
        single_build_cases >= 3,
        "only {single_build_cases} of six cases reached one Fock build per iteration"
    );
}

#[test]
fn a_handback_stops_early_and_says_so() {
    let result = reference("6-31g");
    let occupations =
        closed_shell_occupations(result.molecular_orbitals.ncols(), result.occupied_orbitals);
    let threshold = 1.0e-3;

    let full = minimise_over_orbital_rotations(
        vec![displaced(&result.molecular_orbitals, 0)],
        &occupations,
        &DirectMinimisationOptions {
            gradient_threshold: 1.0e-7,
            ..DirectMinimisationOptions::default()
        },
        restricted_evaluator(&result),
    )
    .expect("the full minimisation runs");

    let early = minimise_over_orbital_rotations(
        vec![displaced(&result.molecular_orbitals, 0)],
        &occupations,
        &DirectMinimisationOptions {
            gradient_threshold: 1.0e-7,
            handback_threshold: Some(threshold),
            ..DirectMinimisationOptions::default()
        },
        restricted_evaluator(&result),
    )
    .expect("the handing-back minimisation runs");

    assert!(early.handed_back, "the run should have handed back");
    assert!(early.converged, "a handback is a successful exit, not a failure");
    assert!(!full.handed_back, "no threshold means no handback");
    assert!(
        early.iterations < full.iterations,
        "handing back at {threshold:.0e} took {} iterations against {} for full convergence",
        early.iterations,
        full.iterations
    );
    assert!(
        early.gradient_norm < threshold,
        "|g| = {:.3e} is not below the threshold it stopped at",
        early.gradient_norm
    );
    // Stopping early costs energy, and the caller owes that to an SCF. The
    // point is that it is a good guess, not that it is the answer.
    assert!(early.energy > full.energy);
    assert!(early.energy - full.energy < 1.0e-4);
}

#[test]
fn a_handback_needs_a_banked_energy_gain_not_just_a_small_gradient() {
    // The region a stalled SCF sits in is both flat and low-gradient -- that is
    // what a stall is. A handback on the gradient alone therefore fires within
    // a few iterations of entry and returns the caller the point it was already
    // stuck on. On a stretched C-O bond that cost 8.8 mEh: the run converged
    // tidily onto the wrong solution. Requiring a real drop first is the fix,
    // and this pins it: a start that is already the answer has no drop to give,
    // so no handback may happen however slack the gradient threshold.
    let result = reference("sto-3g");
    let occupations =
        closed_shell_occupations(result.molecular_orbitals.ncols(), result.occupied_orbitals);
    let solution = minimise_over_orbital_rotations(
        vec![result.molecular_orbitals.clone()],
        &occupations,
        &DirectMinimisationOptions {
            gradient_threshold: 1.0e-7,
            handback_threshold: Some(1.0e-1),
            ..DirectMinimisationOptions::default()
        },
        restricted_evaluator(&result),
    )
    .expect("runs");

    assert!(
        !solution.handed_back,
        "nothing was gained, so there is nothing to hand back"
    );
    assert!(solution.converged);
    assert!((solution.energy - result.total_energy).abs() < 1.0e-9);
}

#[test]
fn a_gain_smaller_than_the_minimum_blocks_the_handback() {
    // The same guard stated the other way round: a displacement that the
    // minimiser really does repair still may not hand back if the repair is
    // worth less than the minimum gain. Failing this test costs only time.
    let result = reference("6-31g");
    let occupations =
        closed_shell_occupations(result.molecular_orbitals.ncols(), result.occupied_orbitals);
    let solution = minimise_over_orbital_rotations(
        vec![displaced(&result.molecular_orbitals, 0)],
        &occupations,
        &DirectMinimisationOptions {
            gradient_threshold: 1.0e-7,
            handback_threshold: Some(1.0e-3),
            handback_minimum_gain: 1.0e3,
            ..DirectMinimisationOptions::default()
        },
        restricted_evaluator(&result),
    )
    .expect("runs");

    assert!(!solution.handed_back, "no gain can clear a 1000 Eh bar");
    assert!(solution.converged);
    assert!((solution.energy - result.total_energy).abs() < 1.0e-8);
}

#[test]
fn a_small_gradient_is_accepted_when_the_energy_noise_stops_the_search() {
    // A large molecule on a quadrature grid resolves its energy to about 1e-11
    // Eh only. Rounding the energy gives the same noise here; the gradient
    // target below it cannot be reached by comparing energies.
    let result = reference("6-31g");
    let occupations =
        closed_shell_occupations(result.molecular_orbitals.ncols(), result.occupied_orbitals);
    let mut exact = restricted_evaluator(&result);
    let solution = minimise_over_orbital_rotations(
        vec![displaced(&result.molecular_orbitals, 0)],
        &occupations,
        &DirectMinimisationOptions {
            gradient_threshold: 1.0e-12,
            energy_resolution: 1.0e-18,
            ..DirectMinimisationOptions::default()
        },
        |orbitals: &[Array2<f64>]| {
            let (energy, focks) = exact(orbitals)?;
            Ok(((energy * 1.0e11).round() / 1.0e11, focks))
        },
    )
    .expect("runs");

    assert!(solution.converged, "|g| = {:.3e}", solution.gradient_norm);
    assert!(solution.gradient_norm < 1.0e-5);
    assert!((solution.energy - result.total_energy).abs() < 1.0e-8);
}

// ---------------------------------------------------------------------------
// Unrestricted: two spin channels
// ---------------------------------------------------------------------------

/// An unrestricted Hartree-Fock evaluator over the same interface.
fn unrestricted_evaluator(
    result: &RhfResult,
) -> impl FnMut(&[Array2<f64>]) -> anyhow::Result<(f64, Vec<Array2<f64>>)> + '_ {
    let core = result.core_hamiltonian.clone();
    let eris = result
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .expect("the reference retained its packed ERIs");
    let nuclear = result.nuclear_repulsion_energy;
    let occupied = result.occupied_orbitals;

    move |coefficients: &[Array2<f64>]| {
        let spin_density = |channel: &Array2<f64>| {
            let block = channel.slice(ndarray::s![.., ..occupied]).to_owned();
            block.dot(&block.t())
        };
        let alpha_density = spin_density(&coefficients[0]);
        let beta_density = spin_density(&coefficients[1]);
        let (alpha_fock, beta_fock) =
            crate::hamiltonian::hartree_fock::scf::open_shell_fock::
                build_open_shell_focks_with_exact_exchange_fraction(
                    &core,
                    &alpha_density,
                    &beta_density,
                    eris,
                    1.0,
                )?;
        // E = 1/2 [ tr(P h) + tr(P_a F_a) + tr(P_b F_b) ], P = P_a + P_b.
        let total_density = &alpha_density + &beta_density;
        let electronic = 0.5
            * ((&total_density * &core).sum()
                + (&alpha_density * &alpha_fock).sum()
                + (&beta_density * &beta_fock).sum());
        Ok((nuclear + electronic, vec![alpha_fock, beta_fock]))
    }
}

#[test]
fn unrestricted_minimisation_recovers_the_restricted_solution() {
    // Two independent spin channels on a closed-shell molecule, each started
    // from a *differently* displaced set of orbitals so they cannot stay
    // accidentally identical. They must come back together onto the restricted
    // Hartree-Fock energy -- a number the SCF produced independently.
    //
    // This is the test that the spin-general engine actually works: one joint
    // L-BFGS history across both channels, one trust radius, one line search.
    for basis in ["sto-3g", "6-31g"] {
        let result = reference(basis);
        let count = result.molecular_orbitals.ncols();
        let occupations =
            unrestricted_occupations(count, result.occupied_orbitals, result.occupied_orbitals);

        let alpha = displaced(&result.molecular_orbitals, 1);
        let beta = displaced(&result.molecular_orbitals, 4);
        assert!(
            (&alpha - &beta).iter().any(|value| value.abs() > 1.0e-3),
            "{basis}: the two channels must start genuinely apart"
        );

        let solution = minimise_over_orbital_rotations(
            vec![alpha, beta],
            &occupations,
            &DirectMinimisationOptions {
                gradient_threshold: 1.0e-7,
                ..DirectMinimisationOptions::default()
            },
            unrestricted_evaluator(&result),
        )
        .expect("the minimisation runs");

        assert!(
            solution.converged,
            "{basis}: |g| = {:.3e} after {} iterations",
            solution.gradient_norm, solution.iterations
        );
        assert_eq!(solution.orbitals.len(), 2, "two channels must come back");

        let difference = (solution.energy - result.total_energy).abs();
        assert!(
            difference < 1.0e-7,
            "{basis}: unrestricted minimisation gave {} against restricted SCF {}, \
             difference {difference:.3e}",
            solution.energy,
            result.total_energy
        );
    }
}

#[test]
fn canonicalisation_orders_the_orbital_energies_without_moving_the_energy() {
    // Direct minimisation leaves the Fock matrix block-diagonal, not diagonal.
    // Canonicalising is a redundant rotation, so it must reorder the orbital
    // energies and leave the total energy untouched.
    let result = reference("sto-3g");
    let occupations = closed_shell_occupations(
        result.molecular_orbitals.ncols(),
        result.occupied_orbitals,
    );
    let mut evaluate = restricted_evaluator(&result);

    let solution = minimise_over_orbital_rotations(
        vec![displaced(&result.molecular_orbitals, 2)],
        &occupations,
        &DirectMinimisationOptions {
            gradient_threshold: 1.0e-7,
            ..DirectMinimisationOptions::default()
        },
        restricted_evaluator(&result),
    )
    .expect("runs");

    let (_, fock) = evaluate(&solution.orbitals).expect("evaluates");
    let (energies, canonical) =
        canonicalise(&solution.orbitals[0], &fock[0], result.occupied_orbitals)
            .expect("canonicalises");

    for i in 1..result.occupied_orbitals {
        assert!(
            energies[i] >= energies[i - 1] - 1.0e-10,
            "occupied orbital energies are not ordered: {energies:?}"
        );
    }
    let after = evaluate(std::slice::from_ref(&canonical)).expect("evaluates").0;
    assert!(
        (after - solution.energy).abs() < 1.0e-10,
        "canonicalisation moved the energy by {:.3e}",
        (after - solution.energy).abs()
    );
}

// ---------------------------------------------------------------------------
// Coupled rotations: restricted open shell
// ---------------------------------------------------------------------------

use super::direct_minimisation::{
    minimise_over_coupled_rotations, restricted_open_shell_blocks, RotationBlock,
};

#[test]
fn coupled_blocks_reproduce_the_restricted_open_shell_shell_structure() {
    // The whole restricted-open-shell coupling is the sum of two blocks over one
    // rotation. Nothing in the engine knows about closed, open or virtual
    // shells -- the structure has to fall out of the arithmetic, and this checks
    // that it does:
    //
    //   closed -> virtual   -2 (Fa + Fb)
    //   closed -> open      -2 Fb
    //   open   -> virtual   -2 Fa
    //   closed-closed, open-open, virtual-virtual   exactly zero
    let (closed, open, orbitals) = (2usize, 1usize, 5usize);
    let blocks = restricted_open_shell_blocks(orbitals, closed, open);
    assert_eq!(blocks.len(), 2);
    assert!(blocks.iter().all(|block| block.rotation == 0));

    let alpha = Array2::from_shape_fn((orbitals, orbitals), |(p, q)| 1.0 + p as f64 + 7.0 * q as f64);
    let beta = Array2::from_shape_fn((orbitals, orbitals), |(p, q)| 2.0 + 3.0 * p as f64 + q as f64);

    let mut total = Array2::<f64>::zeros((orbitals, orbitals));
    for (block, fock) in blocks.iter().zip([&alpha, &beta]) {
        total = total + orbital_gradient_from_fock(fock, &block.occupations);
    }

    for p in 0..orbitals {
        for q in 0..orbitals {
            let shell = |index: usize| {
                if index < closed {
                    0
                } else if index < closed + open {
                    1
                } else {
                    2
                }
            };
            let expected = match (shell(p), shell(q)) {
                (0, 2) => -2.0 * (alpha[(p, q)] + beta[(p, q)]),
                (2, 0) => 2.0 * (alpha[(p, q)] + beta[(p, q)]),
                (0, 1) => -2.0 * beta[(p, q)],
                (1, 0) => 2.0 * beta[(p, q)],
                (1, 2) => -2.0 * alpha[(p, q)],
                (2, 1) => 2.0 * alpha[(p, q)],
                _ => 0.0, // same shell: redundant rotation
            };
            assert!(
                (total[(p, q)] - expected).abs() < 1.0e-12,
                "({p},{q}) gave {} against {expected}",
                total[(p, q)]
            );
        }
    }
}

#[test]
fn a_shared_rotation_reproduces_the_restricted_closed_shell_result() {
    // A closed shell written as two coupled blocks of one electron each must be
    // identical to one block of two. That is the consistency check between the
    // coupled path and the ordinary one -- if the block sum were wrong by a
    // factor, this is where it shows.
    let result = reference("sto-3g");
    let count = result.molecular_orbitals.ncols();
    let occupied = result.occupied_orbitals;

    let one_electron: Vec<f64> = (0..count)
        .map(|p| if p < occupied { 1.0 } else { 0.0 })
        .collect();
    let coupled = vec![
        RotationBlock { occupations: one_electron.clone(), rotation: 0 },
        RotationBlock { occupations: one_electron, rotation: 0 },
    ];

    let start = displaced(&result.molecular_orbitals, 5);
    let solution = minimise_over_coupled_rotations(
        vec![start],
        &coupled,
        &DirectMinimisationOptions {
            gradient_threshold: 1.0e-7,
            ..DirectMinimisationOptions::default()
        },
        // Both blocks see the same closed-shell Fock matrix.
        {
            let mut inner = restricted_evaluator(&result);
            move |orbitals: &[Array2<f64>]| {
                let (energy, fock) = inner(orbitals)?;
                Ok((energy, vec![fock[0].clone(), fock[0].clone()]))
            }
        },
    )
    .expect("the coupled minimisation runs");

    assert!(solution.converged, "|g| = {:.3e}", solution.gradient_norm);
    assert_eq!(solution.orbitals.len(), 1, "one shared rotation");
    let difference = (solution.energy - result.total_energy).abs();
    assert!(
        difference < 1.0e-8,
        "coupled blocks gave {} against SCF {}, difference {difference:.3e}",
        solution.energy,
        result.total_energy
    );
}
