//! The production UKS excited-state gradient entry point.
//!
//! The finite-difference test next door proves the gradient formula. These
//! prove the *driver*: that the assembled entry point wires the same pieces
//! together, refuses what it cannot do, and returns something with the
//! symmetries a gradient must have.

use crate::correlation::dft::{GridPruning, MolecularGridOptions, RksOptions};
use crate::correlation::rijk::RiJkOptions;
use crate::correlation::dft::DftTwoElectronMode;
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::hamiltonian::tddft::gradient::unrestricted_kohn_sham_excited_state_gradient;
use crate::hamiltonian::tddft::integral_source::ResponseIntegralSource;
use crate::hamiltonian::tddft::types::{
    ExactResponseMode, ExactResponseOptions, ExactSpinChannel,
};
use crate::molecule::Molecule;

const AUX: &str = "def2-universal-jkfit";
const AMINO: &str = "\
N 0.0000 0.0000 0.1400
H 0.0000 0.8100 -0.4800
H 0.0000 -0.8100 -0.4800";

fn options() -> (RksOptions, ExactResponseOptions) {
    (
        RksOptions {
            two_electron_mode: DftTwoElectronMode::Rijk(RiJkOptions {
                auxiliary_basis_name: AUX.to_string(),
            }),
            basis_representation: RhfBasisRepresentation::Cartesian,
            // The exchange-correlation gradient terms differentiate the Becke
            // weights, so the ground-state half must too.
            grid_response: true,
            grid: MolecularGridOptions {
                pruning: GridPruning::None,
                ..MolecularGridOptions::default()
            },
            ..RksOptions::default()
        },
        ExactResponseOptions {
            response_mode: ExactResponseMode::Coupled,
            spin_channel: ExactSpinChannel::Unrestricted,
            integral_source: ResponseIntegralSource::Fitted {
                auxiliary_basis: AUX.to_string(),
            },
            ..ExactResponseOptions::default()
        },
    )
}

/// H2+ has one alpha electron and an empty beta occupied space. The
/// promotion has a well-defined force despite having no beta NTO pair.
#[test]
fn a_pure_spin_gradient_preserves_the_empty_beta_block() {
    let mut largest_error = 0.0_f64;
    // The hybrid includes the exact-exchange terms for the occupied spin.
    // The empty-spin contribution must vanish for both kernels.
    for (functional, mode) in [
        ("lda_x", ExactResponseMode::Tda),
        ("hyb_gga_xc_pbeh", ExactResponseMode::Tda),
        ("hyb_gga_xc_pbeh", ExactResponseMode::Coupled),
    ] {
        let (mut reference, mut response) = options();
        reference.verbosity = 0;
        response.response_mode = mode;
        response.number_of_roots = Some(1);
        let at = |distance: f64| {
            let mut molecule = Molecule::new(&format!("\
H 0 0 0
H 0 0 {distance:.12}"))
                .name("pure_spin_gradient")
                .charge(1)
                .multi(2)
                .basis("sto-3g");
            unrestricted_kohn_sham_excited_state_gradient(
                &mut molecule,
                &reference,
                &response,
                functional,
                AUX,
                0,
            )
            .unwrap()
        };
        let result = at(1.05);
        assert!(result.total.iter().flatten().all(|v| v.is_finite()));
        let blocks = &result.natural_transition_orbitals;
        // Coupled eigenvectors normalize X²−Y². Only TDA requires X²=1.
        assert!(blocks[0].total_weight >= 1.0 - 1e-8);
        if mode == ExactResponseMode::Tda {
            assert!((blocks[0].total_weight - 1.0).abs() < 1e-8);
        }
        assert_eq!(blocks[1].total_weight, 0.0);
        assert!(blocks[1].pairs.is_empty());
        assert!(blocks[1].unavailable_reason.is_some());

        // Distances are angstrom, returned derivatives are Eh/bohr.
        let step = 5e-4;
        let plus = at(1.05 + step);
        let minus = at(1.05 - step);
        let scale = 0.529_177_210_9 / (2.0 * step);
        let ground = (plus.ground_state_energy - minus.ground_state_energy) * scale;
        let omega = (plus.excitation_energy - minus.excitation_energy) * scale;
        let analytic_omega = result.excitation[1][2];
        let analytic_ground = result.total[1][2] - analytic_omega;
        println!(
            "{functional} {mode:?}, derivatives in Eh/bohr, analytic and numerical\n  E0 {:.10} {analytic_ground:.10} {ground:.10}\n  omega {:.10} {analytic_omega:.10} {omega:.10}\n  total {:.10} {:.10}",
            result.ground_state_energy, result.excitation_energy, result.total[1][2], ground+omega
        );
        println!(
            "  excitation components h {:.10} S {:.10} two {:.10} XC {:.10}",
            result.one_electron[1][2],
            result.overlap[1][2],
            result.two_electron[1][2],
            result.exchange_correlation[1][2]
        );
        for error in [
            ground - analytic_ground,
            omega - analytic_omega,
            ground + omega - result.total[1][2],
        ] {
            assert!(error.is_finite());
            largest_error = largest_error.max(error.abs());
        }
    }
    assert!(
        largest_error < 5e-5,
        "empty beta space, maximum derivative error {largest_error:.3e} Eh/bohr"
    );
}

/// An excited-state gradient has no net force and no net torque.
///
/// Both follow from the excitation energy being invariant under rigid motion,
/// and neither is imposed anywhere in the code: every term is assembled from
/// derivative integrals independently, so the cancellation is a real check on
/// the assembly. A missing term, a wrong weight on one of them, or a
/// quadrature-weight derivative left out would all show up here.
///
/// This costs one gradient evaluation, where the finite-difference test costs
/// fourteen, so it is the cheap guard that runs against the production entry
/// point rather than against a hand-assembled copy.
#[test]
#[ignore = "one UKS solve, one response solve and one gradient assembly"]
fn the_uks_excited_state_gradient_has_no_net_force_or_torque() {
    let (uks_options, response_options) = options();
    let mut molecule = Molecule::new(AMINO)
        .name("uks_excited_driver")
        .charge(0)
        .multi(2)
        .basis("def2-svp");

    let result = unrestricted_kohn_sham_excited_state_gradient(
        &mut molecule,
        &uks_options,
        &response_options,
        "hyb_gga_xc_pbeh",
        AUX,
        0,
    )
    .expect("the UKS excited-state gradient must assemble");

    println!(
        "UKSDRV omega {:.8} ground {:.8} relaxation weight {:.4}",
        result.excitation_energy, result.ground_state_energy, result.relaxation_weight
    );
    assert!(
        result.excitation_energy > 0.0 && result.excitation_energy.is_finite(),
        "the excitation energy must be positive and finite, got {}",
        result.excitation_energy
    );
    // Furche warns the relaxation part "is often of the same order of
    // magnitude as the unrelaxed part", so a vanishing one means the Z vector
    // was silently dropped.
    assert!(
        result.relaxation_weight > 1.0e-3,
        "the orbital-relaxation part of P is {}, which means the Z vector is not contributing",
        result.relaxation_weight
    );

    for (label, gradient) in [
        ("excitation", &result.excitation),
        ("total", &result.total),
    ] {
        assert!(
            gradient.iter().flatten().all(|v| v.is_finite()),
            "the {label} gradient contains a non-finite component"
        );
        let mut force = [0.0; 3];
        let mut torque = [0.0; 3];
        for (atom, component) in molecule.atom.iter().zip(gradient.iter()) {
            let r = atom.coord;
            for axis in 0..3 {
                force[axis] += component[axis];
            }
            torque[0] += r[1] * component[2] - r[2] * component[1];
            torque[1] += r[2] * component[0] - r[0] * component[2];
            torque[2] += r[0] * component[1] - r[1] * component[0];
        }
        let scale = gradient
            .iter()
            .flatten()
            .fold(0.0f64, |m, v| m.max(v.abs()))
            .max(1.0e-6);
        let worst_force = force.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let worst_torque = torque.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        println!(
            "UKSDRV {label:<11} scale {scale:.6} net force {worst_force:.3e} \
             net torque {worst_torque:.3e}"
        );
        // The tolerance is loose next to the finite-difference test because
        // the quadrature is a default grid here, and a Becke grid breaks exact
        // rotational invariance at the level its own weight derivative is
        // converged to.
        assert!(
            worst_force < 1.0e-6 * scale.max(1.0),
            "the {label} gradient has a net force of {worst_force} on a scale of {scale}"
        );
        assert!(
            worst_torque < 1.0e-5 * scale.max(1.0),
            "the {label} gradient has a net torque of {worst_torque} on a scale of {scale}"
        );
    }
}

/// A functional with a kernel but no KXC cannot supply the state
/// gradient, even for numerical frequencies. Use the actual r²SCAN01
/// variant here. M06-2X and regular r²SCAN have separate positive tests.
#[test]
fn the_uks_excited_state_gradient_refuses_functionals_it_cannot_differentiate() {
    let (uks_options, response_options) = options();
    let spec = "mgga_x_r2scan01+mgga_c_r2scan01";
    let mut molecule = Molecule::new(AMINO)
        .name("uks_excited_refusal")
        .charge(0)
        .multi(2)
        .basis("def2-svp");
    let error = unrestricted_kohn_sham_excited_state_gradient(
        &mut molecule,
        &uks_options,
        &response_options,
        spec,
        AUX,
        0,
    )
    .expect_err("missing spin derivatives must be detected before SCF");
    let message = format!("{error:#}");
    assert!(
        message.contains("third derivatives") && message.contains(spec),
        "{message}"
    );
}

// Differentiate Ω and E₀ + Ω through the complete UKS gradient
// driver. Every solver and functional uses these same three components.
// Dense TPSS is expensive enough to require independent time limits
// for the three coordinates, each with a fresh center calculation.
const NH2_AXES: &[(usize, usize)] = &[(0, 2), (1, 1), (1, 2)];

/// PBE tests the GGA response and moving weights.
#[test]
#[ignore = "dense UKS response and two gradients per point on a fine grid"]
fn the_uks_excited_state_gradient_reproduces_its_finite_difference_end_to_end_pbe() {
    check_uks_derivatives(
        crate::hamiltonian::tddft::ExactResponseSolver::Dense,
        "gga_x_pbe+gga_c_pbe",
        NH2_AXES,
    );
}

/// Slater exchange with VWN correlation tests the local response.
#[test]
#[ignore = "dense UKS response and two gradients per point on a fine grid"]
fn the_uks_excited_state_gradient_reproduces_its_finite_difference_end_to_end_lda() {
    check_uks_derivatives(
        crate::hamiltonian::tddft::ExactResponseSolver::Dense,
        "lda_x+lda_c_vwn",
        NH2_AXES,
    );
}

/// TPSS tests kinetic-energy density dependence for N z.
#[test]
#[ignore = "dense UKS TPSS response for the reference and both displacements"]
fn the_uks_excited_state_gradient_reproduces_its_finite_difference_end_to_end_tpss_n_z() {
    check_uks_derivatives(
        crate::hamiltonian::tddft::ExactResponseSolver::Dense,
        "mgga_x_tpss+mgga_c_tpss",
        &[(0, 2)],
    );
}

/// TPSS tests kinetic-energy density dependence for H y.
#[test]
#[ignore = "dense UKS TPSS response for the reference and both displacements"]
fn the_uks_excited_state_gradient_reproduces_its_finite_difference_end_to_end_tpss_h_y() {
    check_uks_derivatives(
        crate::hamiltonian::tddft::ExactResponseSolver::Dense,
        "mgga_x_tpss+mgga_c_tpss",
        &[(1, 1)],
    );
}

/// TPSS tests kinetic-energy density dependence for H z.
#[test]
#[ignore = "dense UKS TPSS response for the reference and both displacements"]
fn the_uks_excited_state_gradient_reproduces_its_finite_difference_end_to_end_tpss_h_z() {
    check_uks_derivatives(
        crate::hamiltonian::tddft::ExactResponseSolver::Dense,
        "mgga_x_tpss+mgga_c_tpss",
        &[(1, 2)],
    );
}

/// Exercise the CLI default as well. This selects the paired Stratmann
/// equations on the same operator, with the same nuclear displacements,
/// response tolerance and finite-difference acceptance tests.
#[test]
#[ignore = "matrix-free UKS response and two gradients per point on a fine grid"]
fn matrix_free_uks_excitation_and_total_derivatives_match_finite_differences() {
    for functional in [
        "gga_x_pbe+gga_c_pbe",
        "lda_x+lda_c_vwn",
        "mgga_x_tpss+mgga_c_tpss",
    ] {
        check_uks_derivatives(
            crate::hamiltonian::tddft::ExactResponseSolver::Auto,
            functional,
            NH2_AXES,
        );
    }
}

/// On doublet NH₂ a local, a gradient-dependent and a tau-dependent
/// functional exercise distinct XC kernel and weight derivatives.
/// Geometry is in angstrom. The conversion below puts the numerical
/// derivatives in Eh/bohr, matching the analytical gradient convention.
/// Compare the excitation and the sum separately. Their difference
/// isolates the ground-state contribution.
fn check_uks_derivatives(
    solver: crate::hamiltonian::tddft::ExactResponseSolver,
    functional: &str,
    axes: &[(usize, usize)],
) {
    let (mut uks_options, mut response_options) = options();
    response_options.solver = solver;
    // Fine and unpruned: a pruning decision flipping between displaced
    // geometries is not something any analytic gradient accounts for.
    uks_options.grid = MolecularGridOptions {
        pruning: GridPruning::None,
        ..MolecularGridOptions::from_level(crate::correlation::dft::GridLevel::Fine)
    };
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
    let run = |text: &str, functional: &str| {
        let mut molecule = Molecule::new(text)
            .name("uks_excited_end_to_end")
            .charge(0)
            .multi(2)
            .basis("def2-svp");
        unrestricted_kohn_sham_excited_state_gradient(
            &mut molecule,
            &uks_options,
            &response_options,
            functional,
            AUX,
            0,
        )
        .unwrap_or_else(|error| panic!("{functional}: the gradient must assemble: {error:#}"))
    };

    const BOHR_IN_ANGSTROM: f64 = 0.529_177_210_9;
    let step = 5.0e-4;
    let reference = run(&geometry(0.0, 0, 0), functional);
    println!(
        "UKSE2E {functional} omega {:.8} ground {:.8} relaxation weight {:.4}",
        reference.excitation_energy, reference.ground_state_energy, reference.relaxation_weight
    );

    for &(atom, axis) in axes {
        let plus = run(&geometry(step, atom, axis), functional);
        let minus = run(&geometry(-step, atom, axis), functional);
        for (label, analytic, high, low) in [
            (
                "excitation",
                reference.excitation[atom][axis],
                plus.excitation_energy,
                minus.excitation_energy,
            ),
            (
                "total",
                reference.total[atom][axis],
                plus.ground_state_energy + plus.excitation_energy,
                minus.ground_state_energy + minus.excitation_energy,
            ),
        ] {
            let numeric = (high - low) / (2.0 * step) * BOHR_IN_ANGSTROM;
            let scale = analytic.abs().max(numeric.abs()).max(1.0e-3);
            println!(
                "UKSE2E {functional} {label:<10} {atom} {axis} {analytic:>14.8} \
                 {numeric:>14.8} rel={:.3e}",
                (analytic - numeric).abs() / scale
            );
            assert!(
                (analytic - numeric).abs() < 2.0e-5 * scale,
                "{functional} UKS {label} gradient {atom}/{axis}: analytic={analytic} \
                 finite difference={numeric}"
            );
        }
    }
}

/// Dispersion reaches the excited state's total gradient, and contributes
/// exactly nothing to the excitation gradient.
///
/// Both halves of that are physics, not plumbing. A D3 or D4 correction is a
/// function of the nuclear positions alone -- D4 also of the *ground-state*
/// charges -- so it shifts the whole potential energy surface rigidly. The
/// excited state's own gradient therefore picks it up in full, while the
/// gradient of the excitation *energy*, which is a difference between two
/// states at the same geometry, cannot see it at all.
///
/// The test asserts both directions, because either one failing would be a
/// real bug: a missing shift would mean the excited-state surface has no
/// dispersion, and a non-zero shift in the excitation gradient would mean it
/// had been double-counted.
#[test]
#[ignore = "two UKS solves with a response solve each"]
fn dispersion_shifts_the_total_gradient_and_not_the_excitation_gradient() {
    use crate::dispersion::dft_d4::D4Config;
    use crate::dispersion::MolecularCorrectionOptions;

    let (base_options, response_options) = options();
    let mut with_dispersion = base_options.clone();
    with_dispersion.molecular_corrections = MolecularCorrectionOptions {
        d4: Some(D4Config::new("pbe")),
        ..MolecularCorrectionOptions::default()
    };

    let run = |uks_options: &crate::correlation::dft::RksOptions| {
        let mut molecule = Molecule::new(AMINO)
            .name("uks_excited_dispersion")
            .charge(0)
            .multi(2)
            .basis("def2-svp");
        unrestricted_kohn_sham_excited_state_gradient(
            &mut molecule,
            uks_options,
            &response_options,
            "gga_x_pbe+gga_c_pbe",
            AUX,
            0,
        )
        .expect("the gradient must assemble")
    };

    let bare = run(&base_options);
    let corrected = run(&with_dispersion);

    // The excitation energy itself is unchanged: dispersion never enters the
    // response.
    println!(
        "DISP omega bare {:.10} corrected {:.10}",
        bare.excitation_energy, corrected.excitation_energy
    );
    assert!(
        (bare.excitation_energy - corrected.excitation_energy).abs() < 1.0e-9,
        "dispersion changed the excitation energy, which it cannot do"
    );

    let mut worst_excitation = 0.0f64;
    let mut worst_total_shift = 0.0f64;
    for atom in 0..3 {
        for axis in 0..3 {
            worst_excitation = worst_excitation
                .max((bare.excitation[atom][axis] - corrected.excitation[atom][axis]).abs());
            worst_total_shift =
                worst_total_shift.max((bare.total[atom][axis] - corrected.total[atom][axis]).abs());
        }
    }
    println!(
        "DISP excitation gradient shift {worst_excitation:.3e}, \
         total gradient shift {worst_total_shift:.3e}"
    );
    assert!(
        worst_excitation < 1.0e-9,
        "dispersion moved the excitation gradient by {worst_excitation}, which it cannot do"
    );
    assert!(
        worst_total_shift > 1.0e-6,
        "dispersion did not reach the excited state's total gradient at all \
         (largest shift {worst_total_shift})"
    );
}

/// TPSSh: a hybrid meta-GGA excited-state gradient against its own finite
/// difference.
///
/// This is the functional class the driver refused until the semilocal kernel
/// and third derivatives were forwarded from `LibxcHybridMgga` to the
/// `LibxcMgga` it wraps. A hybrid's exchange-correlation kernel *is* its
/// semilocal kernel -- the exact-exchange fraction multiplies a separate term
/// the response operator applies -- so the forwarding is the whole fix, and
/// the risk it carries is double-counting exchange. A finite difference is the
/// only thing that settles that: a doubled exchange contribution would move
/// the gradient far more than the tolerance below.
#[test]
#[ignore = "several hybrid meta-GGA excited-state gradients"]
fn the_hybrid_meta_gga_excited_state_gradient_matches_its_finite_difference() {
    const XC: &str = "hyb_mgga_xc_tpssh";
    const STEP: f64 = 2.0e-3;
    const BOHR_IN_ANGSTROM: f64 = 0.529_177_210_9;
    // NH2, an open shell, so the unrestricted path is exercised rather than a
    // closed shell dressed as one.
    let geometry = |shift: f64| {
        format!(
            "\
N 0.0000 0.0000 {:.6}
H 0.0000 0.8100 -0.4800
H 0.0000 -0.8100 -0.4800",
            0.1400 + shift
        )
    };
    let (uks_options, response_options) = options();

    let at = |text: &str, want_gradient: bool| -> (f64, Option<Vec<[f64; 3]>>) {
        let mut molecule = Molecule::new(text)
            .name("tpssh_excited_gradient")
            .charge(0)
            .multi(2)
            .basis("def2-svp");
        let result = unrestricted_kohn_sham_excited_state_gradient(
            &mut molecule,
            &uks_options,
            &response_options,
            XC,
            AUX,
            0,
        )
        .expect("the TPSSh excited-state gradient must run");
        let excitation = result.excitation_energy;
        (excitation, want_gradient.then_some(result.excitation))
    };

    let (omega, gradient) = at(&geometry(0.0), true);
    let gradient = gradient.unwrap();
    println!("TPSSh omega = {omega:.9} Eh");

    let plus = at(&geometry(STEP), false).0;
    let minus = at(&geometry(-STEP), false).0;
    let numeric = (plus - minus) / (2.0 * STEP) * BOHR_IN_ANGSTROM;
    let analytic = gradient[0][2];
    let scale = analytic.abs().max(numeric.abs()).max(1.0e-3);
    println!(
        "TPSSh d(omega)/dz on N: analytic {analytic:.8}, numeric {numeric:.8}, rel {:.3e}",
        (analytic - numeric).abs() / scale
    );
    assert!(
        (analytic - numeric).abs() < 5.0e-5 * scale,
        "the TPSSh excited-state gradient disagrees with its finite difference: analytic \
         {analytic}, numeric {numeric}. Double-counted exact exchange in the meta-GGA kernel is \
         the first thing to suspect."
    );
}
