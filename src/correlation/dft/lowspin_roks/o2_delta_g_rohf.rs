//! Low-spin ROHF (Hartree-Fock, no exchange-correlation functional) on the
//! same O2 X^3(Sigma_g^-) -> a^1(Delta_g) problem the DFT-based tests
//! ([`super::o2_delta_g`], [`super::o2_delta_g_gfdiis`],
//! [`super::o2_delta_g_bfgs`]) validate.
//!
//! Unlike those, this is not expected to land anywhere near the
//! experimental 0.98 eV gap: plain Hartree-Fock has no correlation energy,
//! and correlation contributes essentially all of the physics that
//! discriminates a triplet from a low-spin singlet built from the same
//! orbitals. The point of this test is solver correctness -- that
//! [`RohfContext`](super::hf_context::RohfContext) plugs into the same
//! generic evaluator/solver stack correctly and all three engines agree with
//! each other on a real molecule -- not agreement with experiment.

use ndarray::{Array2, Axis};

use crate::hamiltonian::hartree_fock::{
    unrestricted_hartree_fock, RhfBasisRepresentation, RhfEriAlgorithm, RhfOptions,
};
use crate::molecule::Molecule;

use super::evaluator::{nonredundant_pairs, rotation_from_step};
use super::generalized_fock_diis::{solve_generalized_fock_diis, GfDiisOptions};
use super::hf_context::RohfContext;
use super::sgm::{minimize_square_gradient, SgmOptions};
use super::spec::RoksStateSpec;

const O2_BOND_LENGTH_ANGSTROM: f64 = 1.2075;
const HARTREE_TO_EV: f64 = 27.211_386_245_988;

fn o2_geometry() -> String {
    format!(
        "2
O2
O 0.0 0.0 0.0
O 0.0 0.0 {O2_BOND_LENGTH_ANGSTROM}
"
    )
}

fn o2_molecule(charge: isize, multiplicity: usize) -> Molecule {
    Molecule::new(&o2_geometry())
        .charge(charge)
        .multi(multiplicity)
        .basis("def2-svp")
}

fn rhf_options() -> RhfOptions {
    RhfOptions {
        basis_representation: RhfBasisRepresentation::Spherical,
        eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
        ..RhfOptions::default()
    }
}

#[test]
fn o2_singlet_rohf_sgm_and_gfdiis_agree_and_stay_above_the_triplet() {
    // Step 1: converge the UHF triplet reference, exactly as the DFT tests
    // converge the UKS one.
    let mut triplet_molecule = o2_molecule(0, 3);
    let triplet = unrestricted_hartree_fock(&mut triplet_molecule, &rhf_options())
        .unwrap_or_else(|error| panic!("UHF triplet reference must converge: {error}"));
    assert!(
        triplet.converged,
        "UHF 3(Sigma_g^-) reference did not converge"
    );
    assert_eq!(triplet.alpha_electrons, 9);
    assert_eq!(triplet.beta_electrons, 7);

    let closed = triplet.beta_electrons;
    let open = triplet.alpha_electrons - triplet.beta_electrons;
    assert_eq!(
        open, 2,
        "O2's ground state must have exactly two unpaired electrons"
    );

    let spec = RoksStateSpec::two_orbital_singlet(closed).unwrap();
    let initial_orbitals = triplet.alpha_molecular_orbitals.clone();

    // Step 2: a fresh ROHF context for the same geometry/basis.
    let mut rohf_molecule = o2_molecule(0, 1);
    rohf_molecule.flatten_atom_orbital_info_for_hamiltonian();
    let context = RohfContext::new(&mut rohf_molecule, &rhf_options())
        .unwrap_or_else(|error| panic!("ROHF context setup must succeed: {error}"));

    // Step 3: converge with both SGM (reference) and GFDIIS (production),
    // from the same initial guess on the same problem instance.
    let sgm_solution = minimize_square_gradient(
        initial_orbitals.clone(),
        &spec,
        &SgmOptions::default(),
        |orbitals| context.evaluate(orbitals, &spec),
    )
    .unwrap_or_else(|error| panic!("SGM must run without error: {error}"));
    assert!(
        sgm_solution.converged,
        "SGM did not converge for O2 low-spin ROHF singlet: max|g|={:.3e} Delta={:.3e} after {} iterations",
        sgm_solution.evaluation.max_abs_gradient(),
        sgm_solution.evaluation.square_gradient(),
        sgm_solution.iterations
    );

    let gfdiis_solution = solve_generalized_fock_diis(
        initial_orbitals,
        context.overlap(),
        &spec,
        &GfDiisOptions::default(),
        |orbitals| context.evaluate(orbitals, &spec),
    )
    .unwrap_or_else(|error| panic!("GFDIIS must run without error: {error}"));
    assert!(
        gfdiis_solution.converged,
        "GFDIIS did not converge for O2 low-spin ROHF singlet: max|g|={:.3e} after {} iterations",
        gfdiis_solution.evaluation.max_abs_gradient(),
        gfdiis_solution.iterations
    );

    println!(
        "[ROHF] SGM E={:.8}  GFDIIS E={:.8}  ({} vs {} iterations)",
        sgm_solution.evaluation.energy,
        gfdiis_solution.evaluation.energy,
        sgm_solution.iterations,
        gfdiis_solution.iterations
    );

    // Cross-solver agreement is the real test here (see module doc comment):
    // no fitted functional/grid noise, so both should land on the exact same
    // stationary point to high precision.
    let disagreement = (sgm_solution.evaluation.energy - gfdiis_solution.evaluation.energy).abs();
    assert!(
        disagreement < 1.0e-6,
        "SGM and GFDIIS disagree on the converged ROHF singlet energy: {:.8} vs {:.8}",
        sgm_solution.evaluation.energy,
        gfdiis_solution.evaluation.energy
    );

    // Orbitals must remain orthonormal in the AO metric.
    let overlap = context.overlap();
    for (label, orbitals) in [
        ("SGM", &sgm_solution.orbitals),
        ("GFDIIS", &gfdiis_solution.orbitals),
    ] {
        let product = orbitals.t().dot(overlap).dot(orbitals);
        let error = (&product - &Array2::<f64>::eye(product.len_of(Axis(0))))
            .iter()
            .map(|value| value.abs())
            .fold(0.0, f64::max);
        assert!(
            error < 1.0e-6,
            "{label} ROHF orbitals drifted from orthonormality: {error:.3e}"
        );
    }

    // The low-spin singlet must be genuinely above the triplet (collapse
    // onto, or below, the ground state means the solver found the wrong
    // root) -- but no tight window against experiment, per the module doc
    // comment: HF has no correlation energy.
    let gap_ev = (gfdiis_solution.evaluation.energy - triplet.total_energy) * HARTREE_TO_EV;
    println!("[ROHF] O2 3(Sigma_g^-) -> 1(Delta_g) gap: {gap_ev:.4} eV (HF, no correlation)");
    assert!(
        gap_ev > 0.0,
        "the ROHF singlet must lie above the triplet reference; gap={gap_ev:.4} eV"
    );

    // Stationary against open-open (pi_g^*/pi_g^*) mixing specifically.
    let pairs = nonredundant_pairs(&spec, gfdiis_solution.orbitals.len_of(Axis(1)));
    let open_open_index = pairs
        .iter()
        .position(|(p, q)| *p == closed + 1 && *q == closed)
        .expect("the two open orbitals must form a nonredundant pair");
    let mut probe = vec![0.0; pairs.len()];
    probe[open_open_index] = 1.0e-3;
    let rotation =
        rotation_from_step(&probe, &pairs, gfdiis_solution.orbitals.len_of(Axis(1))).unwrap();
    let displaced = gfdiis_solution.orbitals.dot(&rotation);
    let displaced_energy = context.evaluate(&displaced, &spec).unwrap().energy;
    assert!(
        displaced_energy >= gfdiis_solution.evaluation.energy - 1.0e-8,
        "an open-open rotation lowered the ROHF energy further: {} -> {}",
        gfdiis_solution.evaluation.energy,
        displaced_energy
    );
}
