//! The scan's mechanics, on self-energies whose roots are known by hand.
//!
//! A real GW self-energy cannot tell us whether the scan found *all* the
//! roots, only whether it found some. So these use a model self-energy built
//! from explicit poles, where the number and position of the solutions follow
//! from algebra rather than from a second numerical method.

use super::quasiparticle_scan::{
    scan_for_quasiparticle_roots, SpectralScanOptions,
};
use super::self_energy::FrequencyDependentSelfEnergy;

/// `Sig_c(w) = sum_k residue_k / (w - pole_k)`.
///
/// The quasiparticle equation `w - eps - shift = Sig_c(w)` then has one more
/// solution than it has poles when the residues are positive, because between
/// consecutive poles `Sig_c` sweeps the whole real line while the left side
/// only rises linearly.
struct ModelSelfEnergy {
    energy: f64,
    poles: Vec<f64>,
    residues: Vec<f64>,
}

impl FrequencyDependentSelfEnergy for ModelSelfEnergy {
    fn correlation(&self, _orbital: usize, frequency: f64) -> f64 {
        self.poles
            .iter()
            .zip(&self.residues)
            .map(|(pole, residue)| residue / (frequency - pole))
            .sum()
    }

    fn correlation_derivative(&self, _orbital: usize, frequency: f64) -> f64 {
        self.poles
            .iter()
            .zip(&self.residues)
            .map(|(pole, residue)| {
                let gap = frequency - pole;
                -residue / (gap * gap)
            })
            .sum()
    }

    fn mean_field_energy(&self, _orbital: usize) -> f64 {
        self.energy
    }

    fn orbitals(&self) -> usize {
        1
    }
}

fn two_pole_model() -> ModelSelfEnergy {
    ModelSelfEnergy {
        energy: 0.0,
        poles: vec![-0.6, 0.7],
        residues: vec![0.05, 0.04],
    }
}

fn options() -> SpectralScanOptions {
    SpectralScanOptions {
        half_width: 3.0,
        step: 0.005,
        ..SpectralScanOptions::default()
    }
}

/// Two poles with positive residues give three solutions.
#[test]
fn a_two_pole_self_energy_has_three_solutions() {
    let model = two_pole_model();
    let roots = scan_for_quasiparticle_roots(&model, 0, 0.0, &options()).unwrap();
    assert_eq!(
        roots.len(),
        3,
        "expected three solutions, got {:?}",
        roots.iter().map(|r| r.energy).collect::<Vec<_>>()
    );
}

/// Every reported root must actually solve the equation.
#[test]
fn every_reported_root_satisfies_the_quasiparticle_equation() {
    let model = two_pole_model();
    let shift = 0.11;
    let roots = scan_for_quasiparticle_roots(&model, 0, shift, &options()).unwrap();
    assert!(!roots.is_empty());
    for root in &roots {
        let residual = root.energy
            - model.mean_field_energy(0)
            - shift
            - model.correlation(0, root.energy);
        assert!(
            residual.abs() < 1.0e-10,
            "the root at {} has residual {residual:.3e}",
            root.energy
        );
    }
}

/// The poles themselves are sign changes and must not be reported.
///
/// This is MolGW's `if (z_zero < 0.00001) cycle`. Without it the scan would
/// return the poles of `Sig_c` as if they were quasiparticle peaks -- twice as
/// many "solutions" as exist, half of them divergences.
#[test]
fn the_poles_of_the_self_energy_are_not_reported_as_solutions() {
    let model = two_pole_model();
    let roots = scan_for_quasiparticle_roots(&model, 0, 0.0, &options()).unwrap();
    for pole in &model.poles {
        for root in &roots {
            assert!(
                (root.energy - pole).abs() > 1.0e-3,
                "a pole at {pole} was reported as a solution at {}",
                root.energy
            );
        }
    }
}

#[test]
fn the_roots_come_back_ordered_by_descending_spectral_weight() {
    let model = two_pole_model();
    let roots = scan_for_quasiparticle_roots(&model, 0, 0.0, &options()).unwrap();
    for pair in roots.windows(2) {
        assert!(
            pair[0].weight >= pair[1].weight,
            "weights are not descending: {} then {}",
            pair[0].weight,
            pair[1].weight
        );
    }
    for root in &roots {
        assert!(
            root.weight > 0.0 && root.weight <= 1.0 + 1.0e-9,
            "a weight of {} is outside (0,1]",
            root.weight
        );
    }
}

/// A window that excludes every solution returns nothing rather than guessing.
#[test]
fn a_window_that_reaches_no_solution_returns_nothing() {
    let model = ModelSelfEnergy {
        energy: 0.0,
        poles: vec![40.0],
        residues: vec![1.0],
    };
    let roots = scan_for_quasiparticle_roots(
        &model,
        0,
        30.0,
        &SpectralScanOptions {
            half_width: 0.2,
            step: 0.005,
            ..SpectralScanOptions::default()
        },
    )
    .unwrap();
    assert!(
        roots.is_empty(),
        "nothing should be found in this window, got {roots:?}"
    );
}

/// Polishing removes the step-size dependence of the reported root.
#[test]
fn polished_roots_do_not_move_when_the_step_is_halved() {
    let model = two_pole_model();
    let coarse = scan_for_quasiparticle_roots(
        &model,
        0,
        0.0,
        &SpectralScanOptions {
            half_width: 3.0,
            step: 0.02,
            polish: true,
            ..SpectralScanOptions::default()
        },
    )
    .unwrap();
    let fine = scan_for_quasiparticle_roots(
        &model,
        0,
        0.0,
        &SpectralScanOptions {
            half_width: 3.0,
            step: 0.002,
            polish: true,
            ..SpectralScanOptions::default()
        },
    )
    .unwrap();
    assert_eq!(coarse.len(), fine.len());
    for (rough, exact) in coarse.iter().zip(&fine) {
        assert!(
            (rough.energy - exact.energy).abs() < 1.0e-9,
            "a polished root moved from {} to {} when the step changed",
            rough.energy,
            exact.energy
        );
    }
}

/// Without polishing it does move, which is why polishing is the default.
#[test]
fn unpolished_roots_carry_the_step_size_as_an_error() {
    let model = two_pole_model();
    let unpolished = |step: f64| {
        scan_for_quasiparticle_roots(
            &model,
            0,
            0.0,
            &SpectralScanOptions {
                half_width: 3.0,
                step,
                polish: false,
                ..SpectralScanOptions::default()
            },
        )
        .unwrap()
    };
    let coarse = unpolished(0.05);
    let fine = unpolished(0.002);
    let moved = coarse
        .iter()
        .zip(&fine)
        .map(|(rough, exact)| (rough.energy - exact.energy).abs())
        .fold(0.0f64, f64::max);
    assert!(
        moved > 1.0e-6,
        "linear interpolation should depend on the step; the largest move was {moved:.3e}"
    );
}

#[test]
fn a_window_narrower_than_one_step_is_refused() {
    let model = two_pole_model();
    let message = scan_for_quasiparticle_roots(
        &model,
        0,
        0.0,
        &SpectralScanOptions {
            half_width: 0.001,
            step: 0.01,
            ..SpectralScanOptions::default()
        },
    )
    .err()
    .expect("a window narrower than its own step must be refused")
    .to_string();
    assert!(
        message.contains("wider"),
        "the refusal should say what is wrong, got: {message}"
    );
}

/// MolGW's defaults are what they claim to be.
#[test]
fn the_molgw_defaults_reproduce_molgws_scan_window() {
    let molgw = SpectralScanOptions::molgw_defaults();
    // nomega_sigma = 51 points at step_sigma = 0.01 Ha spans +/-0.25 Ha.
    assert!((molgw.half_width - 0.25).abs() < 1.0e-12);
    assert!((molgw.step - 0.01).abs() < 1.0e-12);
    assert_eq!(molgw.maximum_roots, 4);
    assert!(!molgw.polish, "MolGW takes the linear interpolation as-is");
    // And the default here is deliberately wider; see the module docs.
    assert!(SpectralScanOptions::default().half_width > molgw.half_width);
}
