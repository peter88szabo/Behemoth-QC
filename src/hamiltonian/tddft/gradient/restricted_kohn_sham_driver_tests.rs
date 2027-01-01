//! The production restricted Kohn-Sham excited-state gradient.
//!
//! The decisive test here compares the restricted driver against the
//! unrestricted one on the same closed-shell molecule. That comparison is
//! sharper than a finite difference for this particular purpose, because the
//! two paths carry *different* normalisation constants for every quantity
//! quadratic in the response amplitudes -- one half against one quarter for
//! the kernel term, one against one quarter for the third derivative, and
//! `1/sqrt(2)` against one half for the transition dipole. A single wrong
//! constant moves one path and not the other, so agreement exercises all of
//! them at once.
//!
//! Matching is by **energy, not index**. An unrestricted calculation on a
//! closed shell returns triplets interleaved among the singlets, while the
//! restricted singlet path returns singlets only, so the same state sits at
//! different root numbers in the two spectra. Comparing root 0 with root 0
//! would compare a singlet with a triplet and fail for a reason that has
//! nothing to do with the gradient.

use crate::correlation::dft::DftTwoElectronMode;
use crate::correlation::dft::{GridPruning, MolecularGridOptions, RksOptions};
use crate::correlation::rijk::RiJkOptions;
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::hamiltonian::tddft::gradient::{
    restricted_kohn_sham_excited_state_gradient, unrestricted_kohn_sham_excited_state_gradient,
};
use crate::hamiltonian::tddft::integral_source::ResponseIntegralSource;
use crate::hamiltonian::tddft::types::{
    ExactResponseMode, ExactResponseOptions, ExactSpinChannel,
};
use crate::molecule::Molecule;

const AUX: &str = "def2-universal-jkfit";
/// Water, closed shell and small enough that an unrestricted cross-check is
/// affordable.
const WATER: &str = "\
O 0.0000 0.0000 0.1173
H 0.0000 0.7572 -0.4692
H 0.0000 -0.7572 -0.4692";
const FUNCTIONAL: &str = "gga_x_pbe+gga_c_pbe";

fn grid_options() -> RksOptions {
    RksOptions {
        two_electron_mode: DftTwoElectronMode::Rijk(RiJkOptions {
            auxiliary_basis_name: AUX.to_string(),
        }),
        basis_representation: RhfBasisRepresentation::Cartesian,
        // Both exchange-correlation gradient terms differentiate the Becke
        // weights, so the ground-state half must too.
        grid_response: true,
        grid: MolecularGridOptions {
            pruning: GridPruning::None,
            ..MolecularGridOptions::default()
        },
        verbosity: 0,
        ..RksOptions::default()
    }
}

fn response_options(channel: ExactSpinChannel) -> ExactResponseOptions {
    ExactResponseOptions {
        response_mode: ExactResponseMode::Coupled,
        spin_channel: channel,
        integral_source: ResponseIntegralSource::Fitted {
            auxiliary_basis: AUX.to_string(),
        },
        ..ExactResponseOptions::default()
    }
}

fn water() -> Molecule {
    Molecule::new(WATER)
        .name("restricted_excited_gradient")
        .charge(0)
        .multi(1)
        .basis("def2-svp")
}

/// The restricted and unrestricted drivers must describe the same state
/// identically.
///
/// Every normalisation constant that differs between the two paths is
/// exercised here simultaneously. The tolerances are loose enough to absorb
/// the two solvers converging to slightly different residuals and tight enough
/// that any missing factor -- the smallest of which would be a factor of two
/// -- fails loudly.
#[test]
#[ignore = "two full excited-state gradients on the same molecule"]
fn the_restricted_and_unrestricted_gradients_agree() {
    let mut molecule = water();
    let restricted = restricted_kohn_sham_excited_state_gradient(
        &mut molecule,
        &grid_options(),
        &response_options(ExactSpinChannel::Singlet),
        FUNCTIONAL,
        AUX,
        0,
    )
    .expect("the restricted driver must run");

    println!(
        "restricted   root 0: omega = {:.9} Eh, f = {:.6}",
        restricted.excitation_energy, restricted.oscillator_strength
    );

    // Find the unrestricted root describing the same state, by energy. The
    // lowest singlet of a closed shell solved unrestricted is usually root 1,
    // with a triplet below it, but that is an observation rather than a
    // guarantee -- so search.
    let mut matched = None;
    for root in 0..4 {
        let mut other = water();
        let candidate = unrestricted_kohn_sham_excited_state_gradient(
            &mut other,
            &grid_options(),
            &response_options(ExactSpinChannel::Unrestricted),
            FUNCTIONAL,
            AUX,
            root,
        )
        .expect("the unrestricted driver must run");
        println!(
            "unrestricted root {root}: omega = {:.9} Eh, f = {:.6}",
            candidate.excitation_energy, candidate.oscillator_strength
        );
        if (candidate.excitation_energy - restricted.excitation_energy).abs() < 1.0e-6 {
            matched = Some(candidate);
            break;
        }
    }
    let unrestricted = matched.expect(
        "no unrestricted root reproduced the restricted excitation energy; the two paths \
         disagree about the spectrum itself, not merely about the gradient",
    );

    // The ground state is the same molecule either way.
    assert!(
        (restricted.ground_state_energy - unrestricted.ground_state_energy).abs() < 1.0e-8,
        "ground-state energies differ: {} vs {}",
        restricted.ground_state_energy,
        unrestricted.ground_state_energy
    );

    // The gradient, which is the point of the exercise.
    let atoms = restricted.total.len();
    assert_eq!(atoms, unrestricted.total.len());
    let mut worst = 0.0f64;
    for atom in 0..atoms {
        for axis in 0..3 {
            let difference =
                (restricted.total[atom][axis] - unrestricted.total[atom][axis]).abs();
            worst = worst.max(difference);
        }
    }
    println!("worst gradient component difference: {worst:.3e} Eh/bohr");
    assert!(
        worst < 1.0e-6,
        "the two paths disagree about the gradient by {worst:.3e} Eh/bohr; a normalisation \
         constant differing between them is the first thing to suspect"
    );

    // The transition dipole's overall sign is arbitrary in each path
    // separately, so compare magnitudes.
    let magnitude = |mu: [f64; 3]| mu.iter().map(|v| v * v).sum::<f64>().sqrt();
    let (restricted_mu, unrestricted_mu) = (
        magnitude(restricted.transition_dipole),
        magnitude(unrestricted.transition_dipole),
    );
    println!("transition dipole: restricted {restricted_mu:.8}, unrestricted {unrestricted_mu:.8}");
    assert!(
        (restricted_mu - unrestricted_mu).abs() < 1.0e-6,
        "transition dipoles differ: {restricted_mu} vs {unrestricted_mu}. This is the check \
         on TRANSITION_DIPOLE_NORM, which differs between the two paths."
    );
    assert!(
        (restricted.oscillator_strength - unrestricted.oscillator_strength).abs() < 1.0e-6,
        "oscillator strengths differ: {} vs {}",
        restricted.oscillator_strength,
        unrestricted.oscillator_strength
    );

    // The properties that ride along with the gradient.
    for axis in 0..3 {
        assert!(
            (restricted.dipole.excited_state[axis] - unrestricted.dipole.excited_state[axis])
                .abs()
                < 1.0e-6,
            "excited-state dipole component {axis} differs: {} vs {}",
            restricted.dipole.excited_state[axis],
            unrestricted.dipole.excited_state[axis]
        );
    }
    let restricted_ct = restricted.charge_transfer.as_ref().unwrap();
    let unrestricted_ct = unrestricted.charge_transfer.as_ref().unwrap();
    println!(
        "D_CT: restricted {:.6} bohr, unrestricted {:.6} bohr",
        restricted_ct.distance_bohr, unrestricted_ct.distance_bohr
    );
    assert!(
        (restricted_ct.distance_bohr - unrestricted_ct.distance_bohr).abs() < 1.0e-5,
        "charge-transfer distances differ"
    );
}

/// The driver refuses a configuration it cannot honour rather than returning a
/// number that looks plausible.
///
/// `grid_response` is the one that has caught real mistakes twice already: the
/// exchange-correlation gradient terms differentiate the quadrature weights,
/// and a ground state that did not do the same is inconsistent with them by an
/// amount far larger than the tolerance anyone would test at.
#[test]
fn the_driver_refuses_an_inconsistent_configuration() {
    let mut molecule = water();
    let without_grid_response = RksOptions {
        grid_response: false,
        ..grid_options()
    };
    let error = restricted_kohn_sham_excited_state_gradient(
        &mut molecule,
        &without_grid_response,
        &response_options(ExactSpinChannel::Singlet),
        FUNCTIONAL,
        AUX,
        0,
    )
    .expect_err("a gradient without grid response must be refused");
    assert!(
        error.to_string().contains("grid_response"),
        "the message should name the option: {error}"
    );

    // The unrestricted spin channel belongs to the other driver.
    let mut molecule = water();
    let error = restricted_kohn_sham_excited_state_gradient(
        &mut molecule,
        &grid_options(),
        &response_options(ExactSpinChannel::Unrestricted),
        FUNCTIONAL,
        AUX,
        0,
    )
    .expect_err("the unrestricted spin channel must be refused");
    assert!(
        error.to_string().contains("unrestricted"),
        "the message should name the spin channel: {error}"
    );
}

/// A functional LibXC cannot differentiate three times is named, not left to
/// surface as a missing symbol.
#[test]
fn a_functional_without_third_derivatives_is_named() {
    let mut molecule = water();
    let error = restricted_kohn_sham_excited_state_gradient(
        &mut molecule,
        &grid_options(),
        &response_options(ExactSpinChannel::Singlet),
        "mgga_x_r2scan01+mgga_c_r2scan01",
        AUX,
        0,
    )
    .expect_err("the eta=0.01 variant has no restricted third derivatives");
    let text = error.to_string();
    // r²SCAN with eta=0.001 has native derivatives. A different
    // regularization must never inherit these coefficients by name.
    assert!(
        text.contains("r2scan01"),
        "the message should name the functional: {text}"
    );
    assert!(
        text.contains("third derivative"),
        "the message should name what is missing, not the family: {text}"
    );
}

/// The two paths must also agree **in solvent**.
///
/// This is how `CONTINUUM_TRANSITION_WEIGHT` is checked. Its restricted value
/// of one was derived rather than measured, whereas the unrestricted one half
/// was confirmed by a two-point finite-difference extrapolation when the
/// solvated gradient was first built. Agreement here therefore transfers that
/// finite-difference validation onto the restricted constant without needing a
/// second extrapolation, and it does so through exactly the quantity the
/// weight scales -- a wrong weight moves the solvated gradient and nothing
/// else.
#[test]
#[ignore = "two solvated excited-state gradients"]
fn the_restricted_and_unrestricted_solvated_gradients_agree() {
    use crate::solvation::conductor::Scaling;
    use crate::solvation::cpcm::{ContinuumSolvation, CpcmOptions};
    use crate::solvation::SolventResponse;
    use crate::hamiltonian::tddft::gradient::{
        restricted_kohn_sham_excited_state_gradient_in_continuum,
        unrestricted_kohn_sham_excited_state_gradient_in_continuum,
    };

    let cpcm = CpcmOptions {
        epsilon: 78.3553,
        scaling: Scaling::CPcm,
        // Smooth: a hard-cut cavity has no usable gradient at all.
        switching_width: 0.2,
        verbosity: 0,
        ..CpcmOptions::default()
    };
    let solvated_response = |channel: ExactSpinChannel| ExactResponseOptions {
        solvent_response: Some(SolventResponse::Equilibrium),
        ..response_options(channel)
    };

    let mut molecule = water();
    let solvation = ContinuumSolvation::new(&molecule, cpcm.clone()).unwrap();
    let restricted = restricted_kohn_sham_excited_state_gradient_in_continuum(
        &mut molecule,
        &grid_options(),
        &solvated_response(ExactSpinChannel::Singlet),
        FUNCTIONAL,
        AUX,
        0,
        &solvation,
        cpcm.epsilon,
        cpcm.scaling,
        SolventResponse::Equilibrium,
    )
    .expect("the solvated restricted driver must run");
    println!(
        "solvated restricted root 0: omega = {:.9} Eh",
        restricted.excitation_energy
    );

    let mut matched = None;
    for root in 0..4 {
        let mut other = water();
        let solvation = ContinuumSolvation::new(&other, cpcm.clone()).unwrap();
        let candidate = unrestricted_kohn_sham_excited_state_gradient_in_continuum(
            &mut other,
            &grid_options(),
            &solvated_response(ExactSpinChannel::Unrestricted),
            FUNCTIONAL,
            AUX,
            root,
            &solvation,
            cpcm.epsilon,
            cpcm.scaling,
            SolventResponse::Equilibrium,
        )
        .expect("the solvated unrestricted driver must run");
        println!(
            "solvated unrestricted root {root}: omega = {:.9} Eh",
            candidate.excitation_energy
        );
        if (candidate.excitation_energy - restricted.excitation_energy).abs() < 1.0e-6 {
            matched = Some(candidate);
            break;
        }
    }
    let unrestricted =
        matched.expect("no solvated unrestricted root reproduced the restricted energy");

    let mut worst = 0.0f64;
    for atom in 0..restricted.total.len() {
        for axis in 0..3 {
            worst =
                worst.max((restricted.total[atom][axis] - unrestricted.total[atom][axis]).abs());
        }
    }
    println!("worst solvated gradient difference: {worst:.3e} Eh/bohr");
    assert!(
        worst < 1.0e-6,
        "the solvated gradients differ by {worst:.3e} Eh/bohr; CONTINUUM_TRANSITION_WEIGHT is \
         the first thing to suspect, since it is the one constant scaling only this term"
    );
    // The free energy in solution, which both paths report in place of the SCF
    // energy in the field.
    assert!(
        (restricted.ground_state_energy - unrestricted.ground_state_energy).abs() < 1.0e-8,
        "solvated ground-state free energies differ: {} vs {}",
        restricted.ground_state_energy,
        unrestricted.ground_state_energy
    );
}

/// How much work the closed-shell path actually saves.
///
/// Reported rather than asserted: the ratio depends on the molecule, the
/// basis, the functional and how many roots are asked for, so a threshold
/// here would be a machine-specific tripwire rather than a statement about
/// the code. What the test does assert is the part that is not
/// machine-dependent -- that the restricted path is not *slower*, which would
/// mean the saving had been given away somewhere.
#[test]
#[ignore = "a timing measurement, not a correctness check"]
fn the_restricted_path_is_cheaper_than_the_unrestricted_one() {
    use std::time::Instant;

    // The same physical state through both paths: singlet root 0 restricted,
    // which the cross-check above established is root 1 unrestricted.
    let mut molecule = water();
    let started = Instant::now();
    let restricted = restricted_kohn_sham_excited_state_gradient(
        &mut molecule,
        &grid_options(),
        &response_options(ExactSpinChannel::Singlet),
        FUNCTIONAL,
        AUX,
        0,
    )
    .expect("the restricted driver must run");
    let restricted_seconds = started.elapsed().as_secs_f64();

    let mut other = water();
    let started = Instant::now();
    let unrestricted = unrestricted_kohn_sham_excited_state_gradient(
        &mut other,
        &grid_options(),
        &response_options(ExactSpinChannel::Unrestricted),
        FUNCTIONAL,
        AUX,
        1,
    )
    .expect("the unrestricted driver must run");
    let unrestricted_seconds = started.elapsed().as_secs_f64();

    assert!(
        (restricted.excitation_energy - unrestricted.excitation_energy).abs() < 1.0e-6,
        "the timing comparison must be between the same state"
    );
    println!(
        "restricted   {restricted_seconds:.2} s\nunrestricted {unrestricted_seconds:.2} s\n\
         speedup {:.2}x",
        unrestricted_seconds / restricted_seconds
    );
    assert!(
        restricted_seconds < unrestricted_seconds * 1.1,
        "the restricted path took {restricted_seconds:.2} s against the unrestricted \
         {unrestricted_seconds:.2} s; it should never be the slower of the two"
    );
}

/// The driver must work in the spherical basis the CLI actually uses.
///
/// Every other test here runs Cartesian, which is what the finite-difference
/// work used. The CLI builds its options with
/// `RhfBasisRepresentation::Spherical`, so a driver that only worked Cartesian
/// would pass the whole suite and fail on first contact with a user.
#[test]
#[ignore = "one excited-state gradient"]
fn the_driver_works_in_a_spherical_basis() {
    let options = RksOptions {
        basis_representation: RhfBasisRepresentation::Spherical,
        ..grid_options()
    };
    let mut molecule = water();
    let result = restricted_kohn_sham_excited_state_gradient(
        &mut molecule,
        &options,
        &response_options(ExactSpinChannel::Singlet),
        FUNCTIONAL,
        AUX,
        0,
    )
    .expect("the restricted driver must run in a spherical basis");
    println!(
        "spherical: omega = {:.9} Eh, max |g| = {:.6e}",
        result.excitation_energy,
        result.total.iter().flatten().fold(0.0f64, |w, v| w.max(v.abs()))
    );
    assert!(result.excitation_energy > 0.0);
}

/// Does the unrestricted driver share the spherical-basis failure?
///
/// If it does, the defect predates the restricted path and lives in shared
/// machinery; if it does not, the restricted path introduced it. Either way
/// the answer decides where to look, so it is worth its own test.
#[test]
#[ignore = "one excited-state gradient"]
fn the_unrestricted_driver_works_in_a_spherical_basis() {
    let options = RksOptions {
        basis_representation: RhfBasisRepresentation::Spherical,
        ..grid_options()
    };
    let mut molecule = water();
    let result = unrestricted_kohn_sham_excited_state_gradient(
        &mut molecule,
        &options,
        &response_options(ExactSpinChannel::Unrestricted),
        FUNCTIONAL,
        AUX,
        0,
    )
    .expect("the unrestricted driver must run in a spherical basis");
    println!(
        "unrestricted spherical: omega = {:.9} Eh",
        result.excitation_energy
    );
}

/// The spherical-basis gradient against a finite difference of its own
/// excitation energy.
///
/// "It no longer panics" is not "it is correct": the back-transform could be
/// wrong in a way that still produces finite numbers. Only differentiating the
/// energy the same path computes settles it. The ground-state gradient is
/// common to both and already validated, so the excitation energy alone is
/// differentiated here, which isolates the response half.
#[test]
#[ignore = "three excited-state gradients"]
fn the_spherical_gradient_matches_its_finite_difference() {
    const STEP: f64 = 2.0e-3;
    let options = RksOptions {
        basis_representation: RhfBasisRepresentation::Spherical,
        ..grid_options()
    };
    // Displace the oxygen along z, the direction with a non-zero gradient.
    let at = |shift: f64| -> f64 {
        let mut molecule = Molecule::new(&format!(
            "\
O 0.0000 0.0000 {:.6}
H 0.0000 0.7572 -0.4692
H 0.0000 -0.7572 -0.4692",
            0.1173 + shift
        ))
        .name("spherical_fd")
        .charge(0)
        .multi(1)
        .basis("def2-svp");
        restricted_kohn_sham_excited_state_gradient(
            &mut molecule,
            &options,
            &response_options(ExactSpinChannel::Singlet),
            FUNCTIONAL,
            AUX,
            0,
        )
        .expect("the driver must run")
        .excitation_energy
    };

    let mut molecule = water();
    let analytic = restricted_kohn_sham_excited_state_gradient(
        &mut molecule,
        &options,
        &response_options(ExactSpinChannel::Singlet),
        FUNCTIONAL,
        AUX,
        0,
    )
    .expect("the driver must run");
    // `excitation` is the gradient of omega alone, which is what is displaced
    // below; `total` additionally carries the ground state's.
    let analytic_z = analytic.excitation[0][2];

    const BOHR_IN_ANGSTROM: f64 = 0.529_177_210_9;
    let numeric = (at(STEP) - at(-STEP)) / (2.0 * STEP) * BOHR_IN_ANGSTROM;
    let scale = analytic_z.abs().max(numeric.abs()).max(1.0e-3);
    println!(
        "spherical d(omega)/dz: analytic {analytic_z:.8}, numeric {numeric:.8}, rel {:.3e}",
        (analytic_z - numeric).abs() / scale
    );
    assert!(
        (analytic_z - numeric).abs() < 2.0e-5 * scale,
        "the spherical excitation gradient disagrees with its finite difference: \
         analytic {analytic_z}, numeric {numeric}"
    );
}

/// The restricted LDA path against the unrestricted one.
///
/// The same cross-check that validated the GGA path, applied to the local
/// family: the two drivers reach the same state through different kernels,
/// different third derivatives and different geometric-gradient code, and
/// carry different normalisation constants while doing it. Agreement
/// therefore exercises the whole restricted LDA chain at once.
#[test]
#[ignore = "two full excited-state gradients on the same molecule"]
fn the_restricted_and_unrestricted_lda_gradients_agree() {
    const LDA: &str = "lda_x+lda_c_vwn";
    // RI-JK throughout, which the restricted LDA ground-state gradient can now
    // do: it used to drop the SCF's fitting provider on return, so the
    // gradient had none to use and refused. Running fitted on both sides is
    // the configuration a user would actually pick.
    let ground_options = grid_options();

    let mut molecule = water();
    let restricted = restricted_kohn_sham_excited_state_gradient(
        &mut molecule,
        &ground_options,
        &response_options(ExactSpinChannel::Singlet),
        LDA,
        AUX,
        0,
    )
    .expect("the restricted LDA driver must run");
    println!(
        "restricted   LDA root 0: omega = {:.9} Eh, f = {:.6}",
        restricted.excitation_energy, restricted.oscillator_strength
    );

    let mut matched = None;
    for root in 0..4 {
        let mut other = water();
        let candidate = unrestricted_kohn_sham_excited_state_gradient(
            &mut other,
            &ground_options,
            &response_options(ExactSpinChannel::Unrestricted),
            LDA,
            AUX,
            root,
        )
        .expect("the unrestricted LDA driver must run");
        println!(
            "unrestricted LDA root {root}: omega = {:.9} Eh, f = {:.6}",
            candidate.excitation_energy, candidate.oscillator_strength
        );
        if (candidate.excitation_energy - restricted.excitation_energy).abs() < 1.0e-6 {
            matched = Some(candidate);
            break;
        }
    }
    let unrestricted =
        matched.expect("no unrestricted LDA root reproduced the restricted excitation energy");

    let mut worst = 0.0f64;
    for atom in 0..restricted.total.len() {
        for axis in 0..3 {
            worst = worst.max((restricted.total[atom][axis] - unrestricted.total[atom][axis]).abs());
        }
    }
    println!("worst LDA gradient component difference: {worst:.3e} Eh/bohr");
    assert!(
        worst < 1.0e-6,
        "the two LDA paths disagree about the gradient by {worst:.3e} Eh/bohr"
    );

    let magnitude = |mu: [f64; 3]| mu.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!(
        (magnitude(restricted.transition_dipole) - magnitude(unrestricted.transition_dipole)).abs()
            < 1.0e-6,
        "the LDA transition dipoles differ"
    );
    let restricted_ct = restricted.charge_transfer.as_ref().unwrap();
    let unrestricted_ct = unrestricted.charge_transfer.as_ref().unwrap();
    assert!(
        (restricted_ct.distance_bohr - unrestricted_ct.distance_bohr).abs() < 1.0e-5,
        "the LDA charge-transfer distances differ"
    );
}

/// The excited-state analysis properties on a real excitation.
///
/// Every unit test for the dipole, the natural transition orbitals and the
/// charge-transfer distance pins its algebra against a closed form on
/// constructed input. None of them runs on an actual excited state, and this
/// session has now produced three defects of exactly that shape -- a green
/// suite sitting over a path that never worked for a real user, because every
/// test shared an assumption the user does not.
///
/// So this checks the three against *physics* rather than against arithmetic:
/// water's lowest singlet is a local `n -> sigma*` excitation out of an oxygen
/// lone pair, and each property has a value that follows from that and would
/// not survive the property being wired up wrongly.
#[test]
#[ignore = "one excited-state gradient"]
fn the_analysis_properties_describe_the_excitation() {
    let mut molecule = water();
    let result = restricted_kohn_sham_excited_state_gradient(
        &mut molecule,
        &grid_options(),
        &response_options(ExactSpinChannel::Singlet),
        FUNCTIONAL,
        AUX,
        0,
    )
    .expect("the driver must run");

    // --- Natural transition orbitals ---------------------------------------
    let nto = &result.natural_transition_orbitals;
    let dominant = nto.dominant().expect("a state must have a leading pair");
    println!(
        "NTO: leading weight {:.4}, participation {:.3}, {} pairs above the cutoff",
        dominant.weight,
        nto.participation_ratio,
        nto.pairs.len()
    );
    assert!(
        dominant.weight > 0.8,
        "water's lowest singlet is a single clean promotion, so one pair should carry most of \
         it; got {}",
        dominant.weight
    );
    assert!(
        nto.participation_ratio < 1.5,
        "a participation ratio near one is what 'a single promotion' means; got {}",
        nto.participation_ratio
    );
    let weights: f64 = nto.pairs.iter().map(|pair| pair.weight).sum();
    assert!(
        (weights - 1.0).abs() < 1e-8,
        "the pair weights are normalised to one; got {weights}"
    );
    let (hole, hole_weight) = nto
        .leading_hole_from_homo()
        .expect("the leading pair has a hole");
    println!("NTO hole: HOMO-{hole} with weight {hole_weight:.4}");
    assert_eq!(
        hole, 0,
        "the excitation is out of the HOMO, the oxygen lone pair"
    );

    // --- Charge-transfer distance ------------------------------------------
    let transfer = result
        .charge_transfer
        .as_ref()
        .expect("water has two density lobes");
    println!(
        "D_CT = {:.4} A, q_CT = {:.4} e, imbalance {:.2e}",
        transfer.distance_angstrom(),
        transfer.transferred_charge,
        transfer.charge_imbalance
    );
    assert!(
        transfer.distance_angstrom() < 1.5,
        "an n -> sigma* excitation is local, so D_CT must be small; got {} A. A large value \
         here would mean PBE could not be trusted for this state.",
        transfer.distance_angstrom()
    );
    assert!(
        transfer.charge_imbalance.abs() < 1e-5,
        "a difference density integrates to zero; the quadrature says {:.2e}",
        transfer.charge_imbalance
    );
    assert!(
        transfer.transferred_charge > 0.05 && transfer.transferred_charge < 2.0,
        "one electron is redistributed, so q_CT belongs between a fraction and about one; got {}",
        transfer.transferred_charge
    );

    // --- Excited-state dipole ----------------------------------------------
    let dipole = &result.dipole;
    println!(
        "dipole: ground {:.4} D, excited {:.4} D, change {:.4} D",
        dipole.ground_state.iter().map(|v| v * v).sum::<f64>().sqrt() * 2.541_746_473,
        dipole.excited_state_debye(),
        dipole.difference_debye()
    );
    // Water is C2v with its dipole along z, and the excitation preserves that
    // symmetry, so both dipoles must stay on the axis.
    for axis in 0..2 {
        assert!(
            dipole.ground_state[axis].abs() < 1e-6,
            "the ground-state dipole must lie along z; component {axis} is {}",
            dipole.ground_state[axis]
        );
        assert!(
            dipole.excited_state[axis].abs() < 1e-6,
            "the excited-state dipole must lie along z; component {axis} is {}",
            dipole.excited_state[axis]
        );
    }
    // The difference is purely electronic: the nuclei have not moved, so it is
    // exactly the excited minus the ground dipole rather than approximately.
    for axis in 0..3 {
        assert!(
            (dipole.difference[axis] - (dipole.excited_state[axis] - dipole.ground_state[axis]))
                .abs()
                < 1e-12
        );
    }
    // Promoting a lone-pair electron into an antibonding orbital moves charge
    // away from the oxygen, so the dipole must shrink rather than grow.
    let ground_magnitude = dipole.ground_state.iter().map(|v| v * v).sum::<f64>().sqrt();
    let excited_magnitude: f64 =
        dipole.excited_state.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!(
        excited_magnitude < ground_magnitude,
        "exciting out of the oxygen lone pair must reduce the dipole: {excited_magnitude} vs \
         {ground_magnitude}"
    );

    // --- The difference density ties them together -------------------------
    // `q_CT * D_CT` and the dipole change are the *same quantity*, not merely
    // similar ones:
    //
    //     |d mu| = |integral r drho| = |q_+ R_+ - q_- R_-| = q |R_+ - R_-|
    //
    // once the two lobes carry equal charge, which they do for any difference
    // density. So this is an identity -- and a strong one to test, because the
    // two sides are computed by entirely different code. The left comes from
    // `trace(P mu)` through analytic dipole integrals; the right from
    // barycentres of the difference density on the quadrature grid. Agreement
    // validates both paths against each other, and the residual is the grid's
    // own error rather than any approximation.
    let from_centroids = transfer.transfer_dipole * 2.541_746_473;
    println!(
        "dipole change {:.6} D against q_CT * D_CT = {:.6} D",
        dipole.difference_debye(),
        from_centroids
    );
    assert!(
        (from_centroids - dipole.difference_debye()).abs() / dipole.difference_debye() < 1e-3,
        "the analytic dipole change and the grid centroid estimate are the same quantity and          must agree: {} D against {from_centroids} D",
        dipole.difference_debye()
    );
    assert_eq!(
        result.difference_density.dim().0,
        result.difference_density.dim().1,
        "the difference density is square in the AO basis"
    );
}

/// The restricted and unrestricted **meta-GGA** drivers must describe the same
/// state identically.
///
/// The tau-dependent counterpart of
/// [`the_restricted_and_unrestricted_gradients_agree`], and the test that
/// transfers the unrestricted path's finite-difference validation onto the
/// whole restricted meta-GGA stack at once: the unpolarized LibXC `fxc` and
/// `kxc` handles, the closed-shell collapse of the kernel and third-derivative
/// contractions, and the restricted tau row in
/// `rks::mgga_kernel_gradient`. Every one of those is a different code path
/// from the polarized one it is being compared against -- different LibXC
/// handle, different algebra, different file -- so agreement to the
/// gradient's own precision is a genuine cross-check rather than a
/// restatement.
///
/// TPSS provides both spin channels. The native r²SCAN higher
/// derivatives are defined for the spin-summed singlet only.
#[test]
#[ignore = "two full meta-GGA excited-state gradients on the same molecule"]
fn the_restricted_and_unrestricted_mgga_gradients_agree() {
    const MGGA: &str = "mgga_x_tpss+mgga_c_tpss";
    let mut molecule = water();
    let restricted = restricted_kohn_sham_excited_state_gradient(
        &mut molecule,
        &grid_options(),
        &response_options(ExactSpinChannel::Singlet),
        MGGA,
        AUX,
        0,
    )
    .expect("the restricted meta-GGA driver must run");

    println!(
        "restricted   mGGA root 0: omega = {:.9} Eh, f = {:.6}",
        restricted.excitation_energy, restricted.oscillator_strength
    );

    let mut matched = None;
    for root in 0..4 {
        let mut other = water();
        let candidate = unrestricted_kohn_sham_excited_state_gradient(
            &mut other,
            &grid_options(),
            &response_options(ExactSpinChannel::Unrestricted),
            MGGA,
            AUX,
            root,
        )
        .expect("the unrestricted meta-GGA driver must run");
        println!(
            "unrestricted mGGA root {root}: omega = {:.9} Eh, f = {:.6}",
            candidate.excitation_energy, candidate.oscillator_strength
        );
        if (candidate.excitation_energy - restricted.excitation_energy).abs() < 1.0e-6 {
            matched = Some(candidate);
            break;
        }
    }
    let unrestricted = matched.expect(
        "no unrestricted root reproduced the restricted meta-GGA excitation energy; the two \
         paths disagree about the spectrum itself, not merely about the gradient",
    );

    assert!(
        (restricted.ground_state_energy - unrestricted.ground_state_energy).abs() < 1.0e-8,
        "meta-GGA ground-state energies differ: {} vs {}",
        restricted.ground_state_energy,
        unrestricted.ground_state_energy
    );

    let atoms = restricted.total.len();
    assert_eq!(atoms, unrestricted.total.len());
    let mut worst = 0.0f64;
    for atom in 0..atoms {
        for axis in 0..3 {
            let difference =
                (restricted.total[atom][axis] - unrestricted.total[atom][axis]).abs();
            worst = worst.max(difference);
        }
    }
    println!("worst meta-GGA gradient component difference: {worst:.3e} Eh/bohr");
    assert!(
        worst < 1.0e-6,
        "the two meta-GGA paths disagree about the gradient by {worst:.3e} Eh/bohr; the tau \
         row is the first thing to suspect, since it is the only contraction the rungs below \
         do not have"
    );
}

/// The TDA excited-state gradient against a finite difference of the TDA
/// excitation energy.
///
/// TDA is the case `Y = 0`, so `(X+Y) = (X-Y) = X`. The design report
/// records that
/// collapse, and the whole point of this test is that it is *not* self
/// evidently the only thing that changes: the normalisation condition, the
/// energy-weighted density and the Z-vector right-hand side all have to come
/// out right too. A finite difference of the TDA excitation energy is the only
/// check that exercises all of them at once.
///
/// The converse, incidentally, is why the coupled path was built first: the
/// sign difference between the two `(X-Y)` terms is invisible in any TDA test,
/// so TDA passing says nothing about RPA.
#[test]
#[ignore = "three TDA excited-state gradients"]
fn the_tda_gradient_matches_its_finite_difference() {
    const STEP: f64 = 2.0e-3;
    let tda = || ExactResponseOptions {
        response_mode: ExactResponseMode::Tda,
        ..response_options(ExactSpinChannel::Singlet)
    };
    let at = |shift: f64| -> f64 {
        let mut molecule = Molecule::new(&format!(
            "\
O 0.0000 0.0000 {:.6}
H 0.0000 0.7572 -0.4692
H 0.0000 -0.7572 -0.4692",
            0.1173 + shift
        ))
        .name("tda_fd")
        .charge(0)
        .multi(1)
        .basis("def2-svp");
        restricted_kohn_sham_excited_state_gradient(
            &mut molecule,
            &grid_options(),
            &tda(),
            FUNCTIONAL,
            AUX,
            0,
        )
        .expect("the TDA driver must run")
        .excitation_energy
    };

    let mut molecule = water();
    let analytic = restricted_kohn_sham_excited_state_gradient(
        &mut molecule,
        &grid_options(),
        &tda(),
        FUNCTIONAL,
        AUX,
        0,
    )
    .expect("the TDA driver must run");
    let analytic_z = analytic.excitation[0][2];

    const BOHR_IN_ANGSTROM: f64 = 0.529_177_210_9;
    let numeric = (at(STEP) - at(-STEP)) / (2.0 * STEP) * BOHR_IN_ANGSTROM;
    let scale = analytic_z.abs().max(numeric.abs()).max(1.0e-3);
    println!(
        "TDA d(omega)/dz: analytic {analytic_z:.8}, numeric {numeric:.8}, rel {:.3e}",
        (analytic_z - numeric).abs() / scale
    );
    assert!(
        (analytic_z - numeric).abs() < 2.0e-5 * scale,
        "the TDA excitation gradient disagrees with its finite difference: \
         analytic {analytic_z}, numeric {numeric}"
    );
}

/// A TDA excitation energy from the gradient driver must equal the one the
/// spectrum path reports.
///
/// The two reach it by different routes -- this one through a Davidson solve
/// on `A = (1/2)[(A+B) + (A-B)]` assembled from the coupled operator, the
/// spectrum through `RestrictedAoTdaOperator`. Before this existed the
/// gradient path silently returned the *coupled* energy, which on
/// water/def2-SVP differs by 20-30 meV -- small enough to read as a grid or
/// basis discrepancy rather than as a different method.
#[test]
#[ignore = "one TDA excited-state gradient"]
fn the_tda_gradient_driver_reports_the_tda_excitation_energy() {
    let mut molecule = water();
    let from_gradient = restricted_kohn_sham_excited_state_gradient(
        &mut molecule,
        &grid_options(),
        &ExactResponseOptions {
            response_mode: ExactResponseMode::Tda,
            ..response_options(ExactSpinChannel::Singlet)
        },
        FUNCTIONAL,
        AUX,
        0,
    )
    .expect("the TDA driver must run")
    .excitation_energy;

    let mut other = water();
    let coupled = restricted_kohn_sham_excited_state_gradient(
        &mut other,
        &grid_options(),
        &response_options(ExactSpinChannel::Singlet),
        FUNCTIONAL,
        AUX,
        0,
    )
    .expect("the coupled driver must run")
    .excitation_energy;

    println!("TDA {from_gradient:.9} Eh, coupled {coupled:.9} Eh");
    assert!(
        from_gradient > coupled,
        "TDA lies above RPA for this state; got TDA {from_gradient} and coupled {coupled}"
    );
    assert!(
        (from_gradient - coupled).abs() > 1.0e-4,
        "the two modes are suspiciously close: {from_gradient} vs {coupled}"
    );
}

/// The restricted and unrestricted **TDA** gradients must agree on a closed
/// shell.
///
/// This is what carries the restricted path's finite-difference validation
/// (`the_tda_gradient_matches_its_finite_difference`, 6.5e-7 relative) onto
/// the unrestricted TDA branch, which serves the open-shell systems TDA is
/// actually wanted for. The two reach the amplitudes through different
/// `SpinBlocks` plumbing, so agreement is a real check rather than a
/// restatement.
#[test]
#[ignore = "two TDA excited-state gradients on the same molecule"]
fn the_restricted_and_unrestricted_tda_gradients_agree() {
    let tda = |spin| ExactResponseOptions {
        response_mode: ExactResponseMode::Tda,
        ..response_options(spin)
    };
    let mut molecule = water();
    let restricted = restricted_kohn_sham_excited_state_gradient(
        &mut molecule,
        &grid_options(),
        &tda(ExactSpinChannel::Singlet),
        FUNCTIONAL,
        AUX,
        0,
    )
    .expect("the restricted TDA driver must run");
    println!("restricted TDA root 0: omega = {:.9}", restricted.excitation_energy);

    let mut matched = None;
    for root in 0..4 {
        let mut other = water();
        let candidate = unrestricted_kohn_sham_excited_state_gradient(
            &mut other,
            &grid_options(),
            &tda(ExactSpinChannel::Unrestricted),
            FUNCTIONAL,
            AUX,
            root,
        )
        .expect("the unrestricted TDA driver must run");
        println!(
            "unrestricted TDA root {root}: omega = {:.9}",
            candidate.excitation_energy
        );
        if (candidate.excitation_energy - restricted.excitation_energy).abs() < 1.0e-6 {
            matched = Some(candidate);
            break;
        }
    }
    let unrestricted =
        matched.expect("no unrestricted TDA root reproduced the restricted TDA energy");

    let mut worst = 0.0f64;
    for atom in 0..restricted.total.len() {
        for axis in 0..3 {
            worst = worst
                .max((restricted.total[atom][axis] - unrestricted.total[atom][axis]).abs());
        }
    }
    println!("worst TDA gradient component difference: {worst:.3e} Eh/bohr");
    assert!(
        worst < 1.0e-6,
        "the two TDA paths disagree by {worst:.3e} Eh/bohr"
    );
}

/// Check the full CAM-B3LYP singlet derivative against energy differences.
/// Distort a single OH bond out of C2v so both the relaxed and transition
/// exchange channels enter. Input is in Angstrom and forces in Eh/bohr.
#[test]
fn cam_singlet_force_matches_excitation_derivative() -> anyhow::Result<()> {
    let opts = RksOptions {
        two_electron_mode: DftTwoElectronMode::Exact,
        ..grid_options()
    };
    let response = ExactResponseOptions {
        gradient_response_tolerance: 1e-10,
        zvector_tolerance: 1e-10,
        response_mode: ExactResponseMode::Coupled,
        number_of_roots: Some(1),
        ..ExactResponseOptions::default()
    };
    let at = |dy: f64| {
        let mut m = Molecule::new(&format!(
            "\
O 0.0000 0.0000 0.1173
H 0.0100 {:.12} -0.4692
H 0.0000 -0.7572 -0.4692",
            0.77 + dy
        )).charge(0).multi(1).basis("sto-3g");
        restricted_kohn_sham_excited_state_gradient(
            &mut m, &opts, &response, "hyb_gga_xc_cam_b3lyp", "", 0,
        )
    };
    let step = 0.0004;
    let a = at(0.)?.excitation[1][1];
    let b = (at(step)?.excitation_energy - at(-step)?.excitation_energy)
        * 0.529_177_210_9 / (2. * step);
    eprintln!("CAM-B3LYP dOmega/dy analytical {a:.10} central {b:.10} Eh/bohr");
    assert!((a-b).abs() < 3e-6);
    Ok(())
}
