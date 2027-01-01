//! The reaction-field response must differentiate the reaction-field operator.

use ndarray::Array2;

use crate::hamiltonian::hartree_fock::{
    restricted_hartree_fock, RhfBasisRepresentation, RhfOptions,
};
use crate::molecule::Molecule;

use super::conductor::Scaling;
use super::cpcm::{ContinuumSolvation, CpcmOptions};
use super::response::{ReactionFieldResponse, SolventResponse};

const WATER: &str = "\
O 0.0000 0.0000 0.1173
H 0.0000 0.7572 -0.4692
H 0.0000 -0.7572 -0.4692";

fn options() -> CpcmOptions {
    CpcmOptions {
        epsilon: 78.3553,
        scaling: Scaling::CPcm,
        switching_width: 0.2,
        verbosity: 0,
        ..CpcmOptions::default()
    }
}

/// The response is the derivative of the ground-state solvation operator.
///
/// That identity defines the object, so it is the right test, and it needs no
/// second code: the ground-state operator is built by the validated path, and
/// this differentiates it numerically along a density direction.
///
/// Concretely, the reaction field adds `V_solv[D]` to the Fock matrix. Its
/// response to a density change `n` is `dV_solv/dD` contracted with `n`, so
///
/// ```text
/// apply(n) == [ V_solv[D + h n] - V_solv[D - h n] ] / 2h
/// ```
///
/// The comparison is run in the **equilibrium** treatment, because that is the
/// one whose dielectric matches the ground-state operator being differentiated.
/// A non-equilibrium response deliberately answers a different question and
/// would not reproduce this.
#[test]
fn the_reaction_field_response_differentiates_the_solvation_operator() {
    for representation in [
        RhfBasisRepresentation::Spherical,
        RhfBasisRepresentation::Cartesian,
    ] {
        let cpcm = options();
        let mut molecule = Molecule::new(WATER)
            .name("reaction_field_response")
            .charge(0)
            .multi(1)
            .basis("def2-svp");
        let scf_options = RhfOptions {
            basis_representation: representation,
            verbosity: 0,
            ..RhfOptions::default()
        };
        let rhf = restricted_hartree_fock(&mut molecule, &scf_options).unwrap();
        let solvation = ContinuumSolvation::new(&molecule, cpcm.clone()).unwrap();

        // A physically shaped direction: a symmetrised occupied-virtual block,
        // which is the shape a transition density actually has.
        let occupied = rhf.molecular_orbitals.slice(ndarray::s![.., 0..1]).to_owned();
        let virtuals = rhf
            .molecular_orbitals
            .slice(ndarray::s![.., rhf.occupied_orbitals..rhf.occupied_orbitals + 1])
            .to_owned();
        let raw = occupied.dot(&virtuals.t());
        let direction: Array2<f64> = (&raw + &raw.t()) * 0.35;

        let response = ReactionFieldResponse::new(
            &mut molecule,
            solvation.cavity(),
            representation,
            cpcm.epsilon,
            cpcm.scaling,
            SolventResponse::Equilibrium,
        )
        .unwrap();
        let analytic = response.apply(&direction).unwrap();

        // The ground-state operator at a displaced density, built the way the
        // SCF builds it: potential at the tesserae, charges, embedding.
        let points: Vec<[f64; 3]> = solvation
            .cavity()
            .tesserae
            .iter()
            .map(|t| t.position)
            .collect();
        let operator_at = |density: &Array2<f64>| -> Array2<f64> {
            let potential =
                super::potential::solute_potential(&mut molecule.clone(), density, representation, &points)
                    .unwrap();
            let charges = solvation.solver_for_tests().charges(&potential).unwrap();
            let environment = solvation.environment(&charges).unwrap();
            let prepared = crate::embedding::PreparedGaussianEmbedding::new(
                &mut molecule.clone(),
                &environment,
                representation,
            )
            .unwrap();
            prepared.potential().clone()
        };
        let step = 1.0e-4;
        let plus = operator_at(&(&rhf.density + &(&direction * step)));
        let minus = operator_at(&(&rhf.density - &(&direction * step)));
        let numeric = (plus - minus) / (2.0 * step);

        let scale = analytic
            .iter()
            .chain(numeric.iter())
            .fold(0.0f64, |a, v| a.max(v.abs()));
        let deviation = analytic
            .iter()
            .zip(numeric.iter())
            .fold(0.0f64, |a, (x, y)| a.max((x - y).abs()));
        println!(
            "RFRESP {representation:?} scale {scale:.6e} deviation {deviation:.3e}"
        );
        assert!(scale > 1.0e-8, "{representation:?}: the comparison is vacuous");
        assert!(
            deviation < 1.0e-8 * scale.max(1.0),
            "{representation:?}: the reaction-field response does not differentiate the \
             solvation operator; deviation {deviation:.3e} on a scale of {scale:.3e}"
        );
    }
}

/// Non-equilibrium responds more weakly than equilibrium, and both are
/// non-trivial.
///
/// The optical dielectric is far smaller than the static one, so only the fast
/// electronic part of the polarization follows. The response must therefore be
/// smaller in magnitude but not zero, and must not simply scale by the ratio of
/// the dielectrics -- the conductor scaling `f(eps)` is nonlinear in `eps`.
#[test]
fn the_non_equilibrium_response_is_weaker_than_the_equilibrium_one() {
    let cpcm = options();
    let representation = RhfBasisRepresentation::Spherical;
    let mut molecule = Molecule::new(WATER)
        .name("reaction_field_optical")
        .charge(0)
        .multi(1)
        .basis("def2-svp");
    let scf_options = RhfOptions {
        basis_representation: representation,
        verbosity: 0,
        ..RhfOptions::default()
    };
    let rhf = restricted_hartree_fock(&mut molecule, &scf_options).unwrap();
    let solvation = ContinuumSolvation::new(&molecule, cpcm.clone()).unwrap();
    let occupied = rhf.molecular_orbitals.slice(ndarray::s![.., 0..1]).to_owned();
    let virtuals = rhf
        .molecular_orbitals
        .slice(ndarray::s![.., rhf.occupied_orbitals..rhf.occupied_orbitals + 1])
        .to_owned();
    let raw = occupied.dot(&virtuals.t());
    let direction: Array2<f64> = (&raw + &raw.t()) * 0.35;

    let magnitude = |treatment: SolventResponse| {
        let response = ReactionFieldResponse::new(
            &mut molecule.clone(),
            solvation.cavity(),
            representation,
            cpcm.epsilon,
            cpcm.scaling,
            treatment,
        )
        .unwrap();
        response
            .apply(&direction)
            .unwrap()
            .iter()
            .fold(0.0f64, |a, v| a.max(v.abs()))
    };

    // Water: n = 1.3328, so the optical constant is about 1.7764.
    let optical = magnitude(SolventResponse::NonEquilibrium {
        optical_epsilon: 1.7764,
    });
    let equilibrium = magnitude(SolventResponse::Equilibrium);
    println!("RFRESP optical {optical:.6e} equilibrium {equilibrium:.6e} ratio {:.4}", optical / equilibrium);

    assert!(optical > 1.0e-8, "the optical response must not vanish");
    assert!(
        optical < equilibrium,
        "the optical response ({optical}) should be weaker than the equilibrium one \
         ({equilibrium})"
    );
    // f(eps) = (eps-1)/eps is 0.437 at 1.7764 and 0.987 at 78.36, so the ratio
    // is set by the conductor scaling rather than by the dielectrics directly.
    let ratio = optical / equilibrium;
    let expected = ((1.7764 - 1.0) / 1.7764) / ((cpcm.epsilon - 1.0) / cpcm.epsilon);
    assert!(
        (ratio - expected).abs() < 0.02,
        "the optical/equilibrium ratio is {ratio}, but the C-PCM scaling predicts {expected}"
    );
}
