//! ROKS-BFGS (Algorithm II) on the same O2 X^3(Sigma_g^-) -> a^1(Delta_g)
//! problem [`super::o2_delta_g`] and [`super::o2_delta_g_gfdiis`] validate
//! SGM and GFDIIS against.
//!
//! Direct energy minimization is exactly the algorithm the implementation
//! notes flag as unsafe alone, so this test's job is not only to check that
//! it reaches the right energy but that its own collapse guard
//! ([`super::bfgs::BfgsSolution::collapsed`]) stays false throughout --
//! confirming the guard is not simply dead code that never fires on a real
//! molecule.

use ndarray::{Array2, Axis};

use crate::correlation::dft::functionals::{GgaFunctional, LibxcAssembledGga, LibxcHybridGga};

use super::bfgs::{minimize_energy_via_bfgs, BfgsOptions};
use super::evaluator::{nonredundant_pairs, rotation_from_step};
use super::o2_delta_g::{build_o2_singlet_problem, o2_molecule, O2SingletProblem, HARTREE_TO_EV};
use super::sgm::{minimize_square_gradient, SgmOptions};

fn run_case<F, B>(label: &str, exact_exchange_fraction: f64, build_functional: B)
where
    F: GgaFunctional + 'static,
    B: Fn() -> F,
{
    let mut roks_molecule = o2_molecule(0, 1);
    let O2SingletProblem {
        context,
        spec,
        initial_orbitals,
        triplet_total_energy,
        closed,
    } = build_o2_singlet_problem(
        label,
        exact_exchange_fraction,
        build_functional,
        &mut roks_molecule,
    );

    // Reference point: SGM from the same initial guess on the same problem
    // instance, exactly as `o2_delta_g` and `o2_delta_g_gfdiis` run it.
    let sgm_options = SgmOptions {
        max_iterations: 200,
        gradient_tolerance: 5.0e-5,
        square_gradient_tolerance: 5.0e-8,
        ..SgmOptions::default()
    };
    let sgm_solution =
        minimize_square_gradient(initial_orbitals.clone(), &spec, &sgm_options, |orbitals| {
            context.evaluate(orbitals, &spec)
        })
        .unwrap_or_else(|error| panic!("SGM reference run must succeed ({label}): {error}"));
    assert!(
        sgm_solution.converged,
        "SGM reference did not converge for O2 1(Delta_g) ({label})"
    );

    // The actual case under test: direct BFGS from the same initial guess.
    let overlap = context.overlap().clone();
    let bfgs_options = BfgsOptions {
        max_iterations: 200,
        gradient_tolerance: 5.0e-5,
        ..BfgsOptions::default()
    };
    let bfgs_solution = minimize_energy_via_bfgs(
        initial_orbitals,
        &overlap,
        &spec,
        &bfgs_options,
        |orbitals| context.evaluate(orbitals, &spec),
    )
    .unwrap_or_else(|error| panic!("BFGS must run without error ({label}): {error}"));

    for (index, iteration) in bfgs_solution.history.iter().enumerate() {
        if index % 10 == 0 || index + 1 == bfgs_solution.history.len() {
            println!(
                "[{label}]   it {:3}  E={:14.8}  max|g|={:.3e}  trust={:.3e}  overlap={:.6}",
                iteration.iteration,
                iteration.energy,
                iteration.max_abs_gradient,
                iteration.trust_radius,
                iteration.occupied_subspace_overlap
            );
        }
    }

    assert!(
        !bfgs_solution.collapsed,
        "[{label}] BFGS's collapse guard fired -- the occupied subspace drifted away from the \
         initial guess instead of converging to the nearby a^1(Delta_g) state"
    );
    assert!(
        bfgs_solution.converged,
        "BFGS did not converge for O2 1(Delta_g) ({label}): max|g|={:.3e} after {} iterations",
        bfgs_solution.evaluation.max_abs_gradient(),
        bfgs_solution.iterations
    );

    // The optimized orbitals must remain orthonormal.
    let product = bfgs_solution
        .orbitals
        .t()
        .dot(&overlap)
        .dot(&bfgs_solution.orbitals);
    let orthonormality_error = (&product - &Array2::<f64>::eye(product.len_of(Axis(0))))
        .iter()
        .map(|value| value.abs())
        .fold(0.0, f64::max);
    assert!(
        orthonormality_error < 1.0e-6,
        "BFGS orbitals drifted from AO-metric orthonormality ({label}): {orthonormality_error:.3e}"
    );

    // Cross-solver validation against SGM, the dependency-free reference.
    let energy_disagreement =
        (bfgs_solution.evaluation.energy - sgm_solution.evaluation.energy).abs();
    println!(
        "[{label}] BFGS E={:.8}  SGM E={:.8}  |disagreement|={:.3e} Eh",
        bfgs_solution.evaluation.energy, sgm_solution.evaluation.energy, energy_disagreement
    );
    assert!(
        energy_disagreement < 1.0e-5,
        "[{label}] BFGS and SGM disagree on the converged O2 singlet energy: {:.8} vs {:.8}",
        bfgs_solution.evaluation.energy,
        sgm_solution.evaluation.energy
    );

    let gap_hartree = bfgs_solution.evaluation.energy - triplet_total_energy;
    let gap_ev = gap_hartree * HARTREE_TO_EV;
    println!(
        "[{label}] O2 3(Sigma_g^-) -> 1(Delta_g) via BFGS:  E_triplet={:.8}  E_singlet={:.8}  \
         gap={:.4} eV (experiment: 0.98 eV)",
        triplet_total_energy, bfgs_solution.evaluation.energy, gap_ev
    );
    assert!(
        gap_ev > 0.05 && gap_ev < 3.0,
        "[{label}] singlet-triplet gap {gap_ev:.4} eV is not a plausible a^1(Delta_g) \
         excitation energy"
    );

    // Stationary against open-open (pi_g^*/pi_g^*) mixing specifically.
    let pairs = nonredundant_pairs(&spec, bfgs_solution.orbitals.len_of(Axis(1)));
    let open_open_index = pairs
        .iter()
        .position(|(p, q)| *p == closed + 1 && *q == closed)
        .unwrap_or_else(|| panic!("the two open orbitals must form a nonredundant pair ({label})"));
    let mut probe = vec![0.0; pairs.len()];
    probe[open_open_index] = 1.0e-3;
    let rotation =
        rotation_from_step(&probe, &pairs, bfgs_solution.orbitals.len_of(Axis(1))).unwrap();
    let displaced = bfgs_solution.orbitals.dot(&rotation);
    let displaced_energy = context.evaluate(&displaced, &spec).unwrap().energy;
    assert!(
        displaced_energy >= bfgs_solution.evaluation.energy - OPEN_OPEN_PROBE_TOLERANCE,
        "[{label}] an open-open rotation lowered the BFGS energy further: {} -> {}",
        bfgs_solution.evaluation.energy,
        displaced_energy
    );
}

/// Largest energy decrease an open-open probe rotation may produce and still
/// count as stationary. The solvers stop at a maximum orbital gradient of
/// 5e-5 (their `gradient_tolerance`), so a 1e-3 rotation can lower the
/// energy by up to about 5e-5 * 1e-3 = 5e-8 Eh through the residual gradient
/// alone; the earlier 1e-8 bound was tighter than the convergence criterion
/// it was checking and failed on residuals of 1-3e-8.
const OPEN_OPEN_PROBE_TOLERANCE: f64 = 1.0e-7;

#[test]
fn o2_first_excited_singlet_delta_g_bfgs_agrees_with_sgm_pbe() {
    run_case("PBE", 0.0, || {
        LibxcAssembledGga::parse("gga_x_pbe+gga_c_pbe").expect("PBE must be available via LibXC")
    });
}

#[test]
fn o2_first_excited_singlet_delta_g_bfgs_agrees_with_sgm_pbe0() {
    let fraction = LibxcHybridGga::new("hyb_gga_xc_pbeh")
        .expect("PBE0 must be available via LibXC")
        .exact_exchange_fraction();
    run_case("PBE0", fraction, || {
        LibxcHybridGga::new("hyb_gga_xc_pbeh").expect("PBE0 must be available via LibXC")
    });
}
