//! The excited-state gradient in a polarizable continuum, against a finite
//! difference.

use crate::correlation::dft::{GridPruning, MolecularGridOptions, RksOptions};
use crate::correlation::rijk::RiJkOptions;
use crate::correlation::dft::DftTwoElectronMode;
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::hamiltonian::tddft::gradient::unrestricted_kohn_sham_excited_state_gradient_in_continuum;
use crate::hamiltonian::tddft::integral_source::ResponseIntegralSource;
use crate::hamiltonian::tddft::types::{
    ExactResponseMode, ExactResponseOptions, ExactSpinChannel,
};
use crate::molecule::Molecule;
use crate::solvation::conductor::Scaling;
use crate::solvation::cpcm::{ContinuumSolvation, CpcmOptions};
use crate::solvation::SolventResponse;

const AUX: &str = "def2-universal-jkfit";
const BOHR_IN_ANGSTROM: f64 = 0.529_177_210_9;

fn cpcm_options() -> CpcmOptions {
    CpcmOptions {
        epsilon: 78.3553,
        scaling: Scaling::CPcm,
        // Smooth: a hard-cut cavity has no usable gradient at all.
        switching_width: 0.2,
        verbosity: 0,
        ..CpcmOptions::default()
    }
}

fn options() -> (RksOptions, ExactResponseOptions) {
    (
        RksOptions {
            two_electron_mode: DftTwoElectronMode::Rijk(RiJkOptions {
                auxiliary_basis_name: AUX.to_string(),
            }),
            basis_representation: RhfBasisRepresentation::Cartesian,
            grid_response: true,
            grid: MolecularGridOptions {
                pruning: GridPruning::None,
                ..MolecularGridOptions::default()
            },
            verbosity: 0,
            ..RksOptions::default()
        },
        ExactResponseOptions {
            response_mode: ExactResponseMode::Coupled,
            spin_channel: ExactSpinChannel::Unrestricted,
            solvent_response: Some(SolventResponse::Equilibrium),
            integral_source: ResponseIntegralSource::Fitted {
                auxiliary_basis: AUX.to_string(),
            },
            ..ExactResponseOptions::default()
        },
    )
}

/// The solvated excited-state gradient against a finite difference of the
/// solvated excitation energy.
///
/// This is what pins `CONTINUUM_TRANSITION_WEIGHT`. The `excitation` field is
/// differentiated rather than `total`, because the excitation energy is the
/// quantity the new solvation terms belong to; the ground-state half is
/// already validated separately.
///
/// The cavity must be rebuilt at each displaced geometry, which is the whole
/// point: the tesserae ride on the atoms and the conductor matrix deforms, and
/// those are exactly the terms being checked.
#[test]
#[ignore = "a solvated UKS solve, a response solve and a gradient per displacement"]
fn the_solvated_excited_state_gradient_reproduces_its_finite_difference() {
    let (uks_options, response_options) = options();
    let cpcm = cpcm_options();
    let functional = "gga_x_pbe+gga_c_pbe";

    let geometry = |displacement: f64, atom: usize, axis: usize| -> String {
        let mut coords = [
            [0.0_f64, 0.00, 0.14],
            [0.0, 0.81, -0.48],
            [0.0, -0.81, -0.48],
        ];
        coords[atom][axis] += displacement;
        format!(
            "\
N {:.10} {:.10} {:.10}
H {:.10} {:.10} {:.10}
H {:.10} {:.10} {:.10}",
            coords[0][0], coords[0][1], coords[0][2],
            coords[1][0], coords[1][1], coords[1][2],
            coords[2][0], coords[2][1], coords[2][2],
        )
    };
    let run = |text: &str| {
        let mut molecule = Molecule::new(text)
            .name("solvated_excited_gradient")
            .charge(0)
            .multi(2)
            .basis("def2-svp");
        let solvation = ContinuumSolvation::new(&molecule, cpcm.clone()).unwrap();
        unrestricted_kohn_sham_excited_state_gradient_in_continuum(
            &mut molecule,
            &uks_options,
            &response_options,
            functional,
            AUX,
            0,
            &solvation,
            cpcm.epsilon,
            cpcm.scaling,
            SolventResponse::Equilibrium,
        )
        .expect("the solvated excited-state gradient must assemble")
    };

    let step = 1.0e-3;
    let reference = run(&geometry(0.0, 0, 0));
    assert!(reference.embedding.is_none(), "tesserae are not fixed sites");
    println!(
        "SOLVEXC omega {:.9} free energy {:.9}",
        reference.excitation_energy, reference.ground_state_energy
    );

    for (atom, axis) in [(0, 2), (1, 1), (1, 2)] {
        let plus = run(&geometry(step, atom, axis)).excitation_energy;
        let minus = run(&geometry(-step, atom, axis)).excitation_energy;
        let numeric = (plus - minus) / (2.0 * step) * BOHR_IN_ANGSTROM;
        let analytic = reference.excitation[atom][axis];
        let scale = analytic.abs().max(numeric.abs()).max(1.0e-3);
        println!(
            "SOLVEXC {atom} {axis} analytic {analytic:>14.8} numeric {numeric:>14.8} \
             ratio {:.6} rel {:.3e}",
            analytic / numeric,
            (analytic - numeric).abs() / scale
        );
        assert!(
            (analytic - numeric).abs() < 5.0e-5 * scale,
            "solvated excited-state gradient {atom}/{axis}: analytic={analytic} \
             finite difference={numeric}"
        );
    }
}

/// The solvated excited-state gradient against ORCA, and more importantly the
/// gas-to-solvent *shift*.
///
/// The absolute comparison is limited by things that have nothing to do with
/// the new code: the cavity is discretised differently from ORCA's, and this
/// path fits the two-electron derivative where ORCA does not. The **shift**
/// between the same calculation with and without the continuum cancels most of
/// that, and it is precisely what the solvation terms contribute.
///
/// ORCA 6.1.1, water/def2-SVP, LibXC B3LYP, full RPA, `IROOT 1`, `EnGrad`:
///
/// | environment | O z | H y |
/// |---|---|---|
/// | gas | -0.112621110 | -0.072150901 |
/// | CPCM(water) | -0.107470038 | -0.074073391 |
/// | shift | +0.005151072 | -0.001922490 |
///
/// ORCA forces equilibrium conditions for an analytic excited-state gradient
/// and says so, which is the treatment used on both sides here.
#[test]
#[ignore = "two solvated and two gas-phase excited-state gradients"]
fn the_solvated_excited_state_gradient_shift_matches_orca() {
    use crate::hamiltonian::tddft::gradient::unrestricted_kohn_sham_excited_state_gradient;

    const WATER: &str =
        "\
O 0.0000 0.0000 0.1173
H 0.0000 0.7572 -0.4692
H 0.0000 -0.7572 -0.4692";
    const XC: &str = "hyb_gga_xc_b3lyp";
    // The lowest singlet is the second root of the unrestricted spectrum; the
    // triplet lies below it. Established in `tddft::continuum_tests`.
    const LOWEST_SINGLET: usize = 1;
    const ORCA_GAS: [f64; 2] = [-0.112621110, -0.072150901];
    const ORCA_SOLVATED: [f64; 2] = [-0.107470038, -0.074073391];

    let (uks_options, mut response_options) = options();
    let cpcm = cpcm_options();

    let solvated = {
        let mut molecule = Molecule::new(WATER)
            .name("orca_solvated")
            .charge(0)
            .multi(1)
            .basis("def2-svp");
        let solvation = ContinuumSolvation::new(&molecule, cpcm.clone()).unwrap();
        unrestricted_kohn_sham_excited_state_gradient_in_continuum(
            &mut molecule,
            &uks_options,
            &response_options,
            XC,
            AUX,
            LOWEST_SINGLET,
            &solvation,
            cpcm.epsilon,
            cpcm.scaling,
            SolventResponse::Equilibrium,
        )
        .expect("the solvated gradient must assemble")
    };

    response_options.solvent_response = None;
    let gas = {
        let mut molecule = Molecule::new(WATER)
            .name("orca_gas")
            .charge(0)
            .multi(1)
            .basis("def2-svp");
        unrestricted_kohn_sham_excited_state_gradient(
            &mut molecule,
            &uks_options,
            &response_options,
            XC,
            AUX,
            LOWEST_SINGLET,
        )
        .expect("the gas-phase gradient must assemble")
    };

    // Oxygen z and the first hydrogen's y, the two ORCA reports as nonzero.
    let components = [(0usize, 2usize), (1, 1)];
    for (index, (atom, axis)) in components.iter().enumerate() {
        let ours_gas = gas.total[*atom][*axis];
        let ours_solvated = solvated.total[*atom][*axis];
        let shift = ours_solvated - ours_gas;
        let orca_shift = ORCA_SOLVATED[index] - ORCA_GAS[index];
        println!(
            "ORCAGRAD {atom} {axis}  gas {ours_gas:>12.8} (orca {:>12.8})  solvated \
             {ours_solvated:>12.8} (orca {:>12.8})  shift {shift:>12.8} (orca {orca_shift:>12.8})",
            ORCA_GAS[index], ORCA_SOLVATED[index]
        );
        // The shift is the quantity the new terms produce. A wrong sign or a
        // missing factor would be obvious here; a cavity difference is not.
        assert!(
            (shift - orca_shift).abs() < 1.0e-3,
            "the solvation shift of component {atom}/{axis} is {shift:.8}, ORCA finds \
             {orca_shift:.8}"
        );
        // The absolute values, loosely: the fitted two-electron derivative and
        // a different cavity both enter here.
        assert!(
            (ours_solvated - ORCA_SOLVATED[index]).abs() < 6.0e-3,
            "the solvated gradient component {atom}/{axis} is {ours_solvated:.8}, ORCA finds \
             {:.8}",
            ORCA_SOLVATED[index]
        );
    }
}

/// The transition dipole and oscillator strength, against ORCA.
///
/// ORCA 6.1.1, water/def2-SVP, LibXC B3LYP, full RPA, gas phase:
///
/// | root | `|mu|` / a.u. | oscillator strength |
/// |---|---|---|
/// | 1, the lowest singlet | 0.31237 | 0.018162 |
/// | 3 | 0.56917 | 0.078380 |
///
/// The sign of a transition dipole is arbitrary, so only magnitudes are
/// compared.
///
/// This **checks** the normalisation rather than fixing it: the factor of one
/// half is derived from the symmetrisation of the transition density, not
/// fitted here. Two roots of very different strength are used because that is
/// what distinguishes the two cases -- a derived constant leaves the stronger
/// root agreeing closely (0.09% here) while a value fitted to both would
/// spread the residual evenly across them.
#[test]
#[ignore = "two excited-state gradients"]
fn the_transition_dipole_matches_orca() {
    use crate::hamiltonian::tddft::gradient::unrestricted_kohn_sham_excited_state_gradient;

    const WATER: &str =
        "\
O 0.0000 0.0000 0.1173
H 0.0000 0.7572 -0.4692
H 0.0000 -0.7572 -0.4692";
    const XC: &str = "hyb_gga_xc_b3lyp";
    // Behemoth's unrestricted spectrum interleaves triplets; roots 1, 4 and 5
    // are the singlets ORCA calls 1, 2 and 3.
    const SINGLETS: [(usize, f64, f64); 2] = [(1, 0.31237, 0.018162), (5, 0.56917, 0.078380)];

    // Exact integrals on both sides: the fitted response is about one per
    // cent off in the transition vector, which would blur the comparison this
    // test exists to make sharp.
    let uks_options = RksOptions {
        basis_representation: RhfBasisRepresentation::Cartesian,
        grid_response: true,
        grid: MolecularGridOptions {
            pruning: GridPruning::None,
            ..MolecularGridOptions::default()
        },
        verbosity: 0,
        ..RksOptions::default()
    };
    let response_options = ExactResponseOptions {
        response_mode: ExactResponseMode::Coupled,
        spin_channel: ExactSpinChannel::Unrestricted,
        ..ExactResponseOptions::default()
    };

    for (root, reference_magnitude, reference_strength) in SINGLETS {
        let mut molecule = Molecule::new(WATER)
            .name("transition_dipole")
            .charge(0)
            .multi(1)
            .basis("def2-svp");
        let result = unrestricted_kohn_sham_excited_state_gradient(
            &mut molecule,
            &uks_options,
            &response_options,
            XC,
            AUX,
            root,
        )
        .expect("the gradient must assemble");

        let magnitude = result
            .transition_dipole
            .iter()
            .map(|v| v * v)
            .sum::<f64>()
            .sqrt();
        println!(
            "TDIP root {root}  omega {:.6}  mu = [{:>9.5} {:>9.5} {:>9.5}]  |mu| {magnitude:.5} \
             (orca {reference_magnitude:.5})  f {:.6} (orca {reference_strength:.6})",
            result.excitation_energy,
            result.transition_dipole[0],
            result.transition_dipole[1],
            result.transition_dipole[2],
            result.oscillator_strength
        );
        assert!(
            (magnitude - reference_magnitude).abs() < 5.0e-3,
            "root {root}: |mu| = {magnitude:.5}, ORCA finds {reference_magnitude:.5}"
        );
        assert!(
            (result.oscillator_strength - reference_strength).abs() < 1.0e-3,
            "root {root}: f = {:.6}, ORCA finds {reference_strength:.6}",
            result.oscillator_strength
        );
    }
}
