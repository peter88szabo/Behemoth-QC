//! GFDIIS (Algorithm I) on the same O2 X^3(Sigma_g^-) -> a^1(Delta_g) problem
//! [`super::o2_delta_g`] validates SGM against.
//!
//! The problem instance (converged triplet reference, ROKS context, spec,
//! initial guess) is built by the *same* shared setup
//! ([`super::o2_delta_g::build_o2_singlet_problem`]) that the SGM test uses,
//! so running SGM here too and comparing its converged energy against
//! GFDIIS's is a real cross-solver validation on the real molecule -- not
//! just the abstract diagonal surrogate both solvers already agree on in
//! `generalized_fock_diis::tests::gfdiis_and_sgm_agree_on_the_diagonal_surrogate_from_the_same_start`.

use ndarray::{Array2, Axis};

use crate::correlation::dft::functionals::{GgaFunctional, LibxcAssembledGga, LibxcHybridGga};

use super::evaluator::{nonredundant_pairs, rotation_from_step};
use super::generalized_fock_diis::{solve_generalized_fock_diis, GfDiisOptions};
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
    // instance, exactly as `o2_delta_g` runs it.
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

    // The actual case under test: GFDIIS from the same initial guess.
    let overlap = context.overlap().clone();
    let gfdiis_options = GfDiisOptions {
        max_iterations: 200,
        gradient_tolerance: 5.0e-5,
        square_gradient_tolerance: 5.0e-8,
        ..GfDiisOptions::default()
    };
    let gfdiis_solution = solve_generalized_fock_diis(
        initial_orbitals,
        &overlap,
        &spec,
        &gfdiis_options,
        |orbitals| context.evaluate(orbitals, &spec),
    )
    .unwrap_or_else(|error| panic!("GFDIIS must run without error ({label}): {error}"));

    for (index, iteration) in gfdiis_solution.history.iter().enumerate() {
        if index % 10 == 0 || index + 1 == gfdiis_solution.history.len() {
            println!(
                "[{label}]   it {:3}  E={:14.8}  max|g|={:.3e}  Delta={:.3e}  shifts={}  margin={:.3e}",
                iteration.iteration,
                iteration.energy,
                iteration.max_abs_gradient,
                iteration.square_gradient,
                iteration.shifts_active,
                iteration.assignment_margin
            );
        }
    }

    assert!(
        gfdiis_solution.converged,
        "GFDIIS did not converge for O2 1(Delta_g) ({label}): max|g|={:.3e} Delta={:.3e} after {} iterations",
        gfdiis_solution.evaluation.max_abs_gradient(),
        gfdiis_solution.evaluation.square_gradient(),
        gfdiis_solution.iterations
    );

    // The optimized orbitals must remain orthonormal.
    let product = gfdiis_solution
        .orbitals
        .t()
        .dot(&overlap)
        .dot(&gfdiis_solution.orbitals);
    let orthonormality_error = (&product - &Array2::<f64>::eye(product.len_of(Axis(0))))
        .iter()
        .map(|value| value.abs())
        .fold(0.0, f64::max);
    assert!(
        orthonormality_error < 1.0e-6,
        "GFDIIS orbitals drifted from AO-metric orthonormality ({label}): {orthonormality_error:.3e}"
    );

    // Cross-solver validation: two independent solvers on the *same* problem
    // instance, started from the *same* initial guess, must land on the same
    // energy -- agreement here is a real test since GFDIIS's block operator
    // and IMOM state tracking share nothing algorithmically with SGM's
    // square-gradient trust-region descent.
    let energy_disagreement =
        (gfdiis_solution.evaluation.energy - sgm_solution.evaluation.energy).abs();
    println!(
        "[{label}] GFDIIS E={:.8}  SGM E={:.8}  |disagreement|={:.3e} Eh",
        gfdiis_solution.evaluation.energy, sgm_solution.evaluation.energy, energy_disagreement
    );
    assert!(
        energy_disagreement < 1.0e-5,
        "[{label}] GFDIIS and SGM disagree on the converged O2 singlet energy: {:.8} vs {:.8}",
        gfdiis_solution.evaluation.energy,
        sgm_solution.evaluation.energy
    );

    let gap_hartree = gfdiis_solution.evaluation.energy - triplet_total_energy;
    let gap_ev = gap_hartree * HARTREE_TO_EV;
    println!(
        "[{label}] O2 3(Sigma_g^-) -> 1(Delta_g) via GFDIIS:  E_triplet={:.8}  E_singlet={:.8}  \
         gap={:.4} eV (experiment: 0.98 eV)",
        triplet_total_energy, gfdiis_solution.evaluation.energy, gap_ev
    );
    assert!(
        gap_ev > 0.05 && gap_ev < 3.0,
        "[{label}] singlet-triplet gap {gap_ev:.4} eV is not a plausible a^1(Delta_g) \
         excitation energy"
    );

    // Stationary against open-open (pi_g^* / pi_g^*) mixing specifically, not
    // merely against closed-open/open-virtual rotations -- the same probe
    // `o2_delta_g` runs on the SGM solution.
    let pairs = nonredundant_pairs(&spec, gfdiis_solution.orbitals.len_of(Axis(1)));
    let open_open_index = pairs
        .iter()
        .position(|(p, q)| *p == closed + 1 && *q == closed)
        .unwrap_or_else(|| panic!("the two open orbitals must form a nonredundant pair ({label})"));
    let mut probe = vec![0.0; pairs.len()];
    probe[open_open_index] = 1.0e-3;
    let rotation =
        rotation_from_step(&probe, &pairs, gfdiis_solution.orbitals.len_of(Axis(1))).unwrap();
    let displaced = gfdiis_solution.orbitals.dot(&rotation);
    let displaced_energy = context.evaluate(&displaced, &spec).unwrap().energy;
    assert!(
        displaced_energy >= gfdiis_solution.evaluation.energy - OPEN_OPEN_PROBE_TOLERANCE,
        "[{label}] an open-open rotation lowered the GFDIIS energy further: {} -> {}",
        gfdiis_solution.evaluation.energy,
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
fn o2_first_excited_singlet_delta_g_gfdiis_agrees_with_sgm_pbe() {
    run_case("PBE", 0.0, || {
        LibxcAssembledGga::parse("gga_x_pbe+gga_c_pbe").expect("PBE must be available via LibXC")
    });
}

#[test]
fn o2_first_excited_singlet_delta_g_gfdiis_agrees_with_sgm_pbe0() {
    let fraction = LibxcHybridGga::new("hyb_gga_xc_pbeh")
        .expect("PBE0 must be available via LibXC")
        .exact_exchange_fraction();
    run_case("PBE0", fraction, || {
        LibxcHybridGga::new("hyb_gga_xc_pbeh").expect("PBE0 must be available via LibXC")
    });
}
