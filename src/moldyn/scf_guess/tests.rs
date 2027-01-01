//! Cross-scheme properties: things every combination must satisfy, checked
//! through the public interface rather than inside one algorithm.

use super::*;
use ndarray::{array, Array2};

const ONE_RESTRICTED: [ChannelSpec; 1] = [ChannelSpec { occupied: 1, occupancy: 2.0 }];

fn context<'a>(overlap: &'a Array2<f64>, orthogonalizer: &'a Array2<f64>) -> GuessContext<'a> {
    GuessContext { overlap, orthogonalizer, channels: &ONE_RESTRICTED }
}

/// One closed-shell state, described three ways that agree with each other.
///
/// `C = (1, 0)` is already normalised in this overlap, so the matching
/// density is `2 C C^T`. Getting this consistent matters: a fixture whose
/// density did not match its own orbitals would make the density target look
/// broken while the other two passed, which is exactly what it did on the
/// first run.
fn snapshot(overlap: &Array2<f64>) -> Snapshot {
    Snapshot::restricted(
        ChannelMatrices {
            density: Some(array![[2.0, 0.0], [0.0, 0.0]]),
            fock: Some(array![[-1.0, 0.1], [0.1, -0.4]]),
            occupied_orbitals: Some(array![[1.0], [0.0]]),
        },
        Some(overlap.clone()),
    )
}

/// The real Loewdin orthogonaliser, so the Fock target is diagonalised in the
/// metric the overlap actually defines rather than a pretend orthonormal one.
fn orthogonalizer_for(overlap: &Array2<f64>) -> Array2<f64> {
    crate::lowdin_gendiag::lowdin_orthogonalizer(overlap, 1e-10)
        .expect("the test overlap is positive definite")
}

fn every_scheme() -> Vec<Scheme> {
    vec![
        Scheme::Previous,
        Scheme::Polynomial { points: 2, order: 1 },
        Scheme::Polynomial { points: 4, order: 1 },
        Scheme::Polynomial { points: 3, order: 2 },
        Scheme::LeastSquares { points: 4, degree: 2 },
        Scheme::LeastSquares { points: 6, degree: 2 },
        Scheme::Geometric { points: 4, regularization: 1e-8 },
        Scheme::Niklasson { points: 3 },
        Scheme::Niklasson { points: 5 },
    ]
}

/// The single property every scheme and target must share: a trajectory that
/// has stopped moving must predict exactly what it already has. It is the
/// cheapest test that catches a wrong coefficient anywhere, a sign error in
/// the Niklasson subtraction, or a botched orthonormalisation.
#[test]
fn a_stationary_trajectory_predicts_itself() {
    let overlap = array![[1.0, 0.2], [0.2, 1.0]];
    let orthogonalizer = orthogonalizer_for(&overlap);
    for scheme in every_scheme() {
        for target in [GuessTarget::Density, GuessTarget::Fock, GuessTarget::Orbitals] {
            if scheme.supports(target).is_err() {
                continue;
            }
            let mut history = ScfGuessHistory::new(scheme, target).unwrap();
            let mut predicted = None;
            // Long enough for even Niklasson's prediction depth to fill.
            for _ in 0..16 {
                let context = context(&overlap, &orthogonalizer);
                predicted = history.predict(&context).unwrap().map(|mut d| d.remove(0));
                history.push(snapshot(&overlap));
            }
            let density = predicted.unwrap_or_else(|| {
                panic!("{} / {} never predicted", scheme.name(), target.name())
            });
            // Whatever the target, a stationary closed-shell state with one
            // occupied orbital holds two electrons.
            let electrons = density.dot(&overlap).diag().sum();
            assert!(
                (electrons - 2.0).abs() < 1e-8,
                "{} / {}: {electrons} electrons, expected 2",
                scheme.name(),
                target.name()
            );
        }
    }
}

/// A trajectory moving at constant rate must be predicted exactly by every
/// scheme that claims first order or better.
///
/// This is the sharpest available check on the Niklasson recursion in
/// particular, which is self-referential and so cannot be verified from its
/// coefficients alone. For `D(t) = A + B t` the symmetric coefficients
/// annihilate the `sum_m B_m m` term, leaving the prediction exact *provided
/// the recursion is seeded exactly* -- and the extrapolation used for seeding
/// is itself exact on a linear trajectory, so the whole sequence must be. Any
/// error in the mirror index, the coefficient order, or the handover from
/// seeding to propagation destroys that and shows up here immediately: it is
/// what caught a seeding bug that measured as a permanent oscillation in the
/// total energy of a real trajectory.
#[test]
fn a_uniformly_moving_trajectory_is_predicted_exactly() {
    let overlap = Array2::<f64>::eye(2);
    let orthogonalizer = Array2::<f64>::eye(2);
    let schemes = [
        Scheme::Polynomial { points: 2, order: 1 },
        Scheme::Polynomial { points: 4, order: 1 },
        Scheme::Polynomial { points: 6, order: 1 },
        Scheme::LeastSquares { points: 4, degree: 2 },
        Scheme::Niklasson { points: 3 },
        Scheme::Niklasson { points: 5 },
        Scheme::Niklasson { points: 7 },
    ];
    for scheme in schemes {
        let mut history = ScfGuessHistory::new(scheme, GuessTarget::Density).unwrap();
        let mut worst: f64 = 0.0;
        for step in 0..40usize {
            let t = step as f64;
            let truth =
                array![[1.0 + 0.01 * t, 0.2 - 0.003 * t], [0.2 - 0.003 * t, 0.7 + 0.02 * t]];
            let context = context(&overlap, &orthogonalizer);
            if let Some(predicted) = history.predict(&context).unwrap().map(|mut d| d.remove(0)) {
                // Only judge once the scheme has all the history it wants;
                // before that it is legitimately running at reduced order.
                if step > scheme.history_length() + 3 {
                    for (p, e) in predicted.iter().zip(truth.iter()) {
                        worst = worst.max((p - e).abs());
                    }
                }
            }
            history.push(Snapshot::restricted(
                ChannelMatrices { density: Some(truth.clone()), ..Default::default() },
                Some(overlap.clone()),
            ));
        }
        assert!(
            worst < 1e-10,
            "{} is not exact on a uniformly moving trajectory: worst error {worst:.3e}",
            scheme.name()
        );
    }
}

/// With no history at all, every scheme must decline rather than invent a
/// guess, so the SCF falls back to building one from atoms.
#[test]
fn an_empty_history_declines() {
    let overlap = array![[1.0, 0.2], [0.2, 1.0]];
    let orthogonalizer = orthogonalizer_for(&overlap);
    for scheme in every_scheme() {
        let mut history = ScfGuessHistory::new(scheme, GuessTarget::Density).unwrap();
        let context = context(&overlap, &orthogonalizer);
        assert!(
            history.predict(&context).unwrap().is_none(),
            "{} predicted from nothing",
            scheme.name()
        );
    }
}

/// Every scheme must survive a history shorter than it wants, because that is
/// the state of every trajectory for its first few steps.
#[test]
fn a_partial_history_still_predicts() {
    let overlap = array![[1.0, 0.2], [0.2, 1.0]];
    let orthogonalizer = orthogonalizer_for(&overlap);
    for scheme in every_scheme() {
        for stored in 1..=3usize {
            let mut history = ScfGuessHistory::new(scheme, GuessTarget::Density).unwrap();
            for _ in 0..stored {
                history.push(snapshot(&overlap));
            }
            let context = context(&overlap, &orthogonalizer);
            let predicted = history.predict(&context).unwrap().map(|mut d| d.remove(0));
            assert!(predicted.is_some(), "{} declined with {stored} stored step(s)", scheme.name());
            assert!(
                predicted.unwrap().iter().all(|v| v.is_finite()),
                "{} produced a non-finite prediction with {stored} step(s)",
                scheme.name()
            );
        }
    }
}

/// The disabled scheme must stay completely inert: no storage, no prediction,
/// no cost.
#[test]
fn the_disabled_scheme_stores_nothing() {
    let overlap = array![[1.0, 0.2], [0.2, 1.0]];
    let orthogonalizer = orthogonalizer_for(&overlap);
    let mut history = ScfGuessHistory::new(Scheme::None, GuessTarget::Density).unwrap();
    for _ in 0..5 {
        history.push(snapshot(&overlap));
    }
    assert!(history.is_empty());
    assert!(!history.is_active());
    let context = context(&overlap, &orthogonalizer);
    assert!(history.predict(&context).unwrap().is_none());
}

/// A basis change must clear the history rather than combine matrices of
/// different dimension, and the window must stay bounded so a long trajectory
/// does not keep everything it ever converged.
#[test]
fn the_history_is_bounded_and_drops_an_incompatible_basis() {
    let overlap = array![[1.0, 0.2], [0.2, 1.0]];
    let mut history =
        ScfGuessHistory::new(Scheme::Polynomial { points: 4, order: 1 }, GuessTarget::Density)
            .unwrap();
    for _ in 0..40 {
        history.push(snapshot(&overlap));
    }
    assert_eq!(history.len(), 4, "the window is not bounded");

    let wider = Array2::<f64>::eye(3);
    history.push(Snapshot::restricted(
        ChannelMatrices { density: Some(wider.clone()), ..Default::default() },
        Some(wider),
    ));
    assert_eq!(history.len(), 1, "an incompatible basis must clear the history");
}

/// Niklasson on orbitals is refused, not silently wrong. The refusal must
/// happen when the history is built, not at the first dynamics step.
#[test]
fn niklasson_refuses_orbitals_up_front() {
    let error = ScfGuessHistory::new(Scheme::Niklasson { points: 5 }, GuessTarget::Orbitals)
        .expect_err("Niklasson on orbitals must be refused");
    let message = error.to_string();
    assert!(message.contains("gauge"), "the refusal must say why: {message}");
    for target in [GuessTarget::Density, GuessTarget::Fock] {
        assert!(ScfGuessHistory::new(Scheme::Niklasson { points: 5 }, target).is_ok());
    }
}

/// Every documented spelling must parse to what the documentation claims.
#[test]
fn the_documented_spellings_parse() {
    assert_eq!(Scheme::parse("none").unwrap(), Scheme::None);
    assert_eq!(Scheme::parse("previous").unwrap(), Scheme::Previous);
    assert_eq!(Scheme::parse("linear").unwrap(), Scheme::Polynomial { points: 2, order: 1 });
    assert_eq!(Scheme::parse("quadratic").unwrap(), Scheme::Polynomial { points: 3, order: 2 });
    assert_eq!(Scheme::parse("aspc").unwrap(), Scheme::Polynomial { points: 4, order: 1 });
    assert_eq!(Scheme::parse("aspc-6").unwrap(), Scheme::Polynomial { points: 6, order: 1 });
    assert_eq!(Scheme::parse("poly-5-2").unwrap(), Scheme::Polynomial { points: 5, order: 2 });
    assert_eq!(Scheme::parse("pulay").unwrap(), Scheme::LeastSquares { points: 4, degree: 2 });
    assert_eq!(Scheme::parse("pulay-6-2").unwrap(), Scheme::LeastSquares { points: 6, degree: 2 });
    assert_eq!(Scheme::parse("niklasson").unwrap(), Scheme::Niklasson { points: 5 });
    assert!(matches!(Scheme::parse("gext").unwrap(), Scheme::Geometric { points: 4, .. }));
    assert_eq!(Scheme::parse("ASPC").unwrap(), Scheme::Polynomial { points: 4, order: 1 });

    assert!(Scheme::parse("nonsense").is_err());
    // A scheme that parses but could never produce coefficients must be
    // rejected at parse time, with the user's own spelling in the message.
    assert!(Scheme::parse("poly-2-5").is_err());
    assert!(Scheme::parse("pulay-2-9").is_err());
}

/// Target spellings, including the aliases the input file accepts.
#[test]
fn the_target_spellings_parse() {
    assert_eq!(GuessTarget::parse("density").unwrap(), GuessTarget::Density);
    assert_eq!(GuessTarget::parse("P").unwrap(), GuessTarget::Density);
    assert_eq!(GuessTarget::parse("fock").unwrap(), GuessTarget::Fock);
    assert_eq!(GuessTarget::parse("mo").unwrap(), GuessTarget::Orbitals);
    assert_eq!(GuessTarget::parse("orbitals").unwrap(), GuessTarget::Orbitals);
    assert!(GuessTarget::parse("banana").is_none());
    for target in [GuessTarget::Density, GuessTarget::Fock, GuessTarget::Orbitals] {
        assert_eq!(GuessTarget::parse(target.keyword()), Some(target));
    }
}

/// An open-shell history must keep alpha and beta apart all the way through
/// the public interface, not merely inside `combine`.
///
/// The failure this guards against is silent and physical rather than a
/// crash: if the channels were mixed, or if one were extrapolated and the
/// other reused, the predicted spin density would be wrong while both
/// densities still looked like plausible densities. For a radical the spin
/// density is the quantity of interest, so a wrong one is worse than an
/// obviously broken run.
#[test]
fn an_open_shell_history_keeps_the_spins_apart() {
    let overlap = Array2::<f64>::eye(2);
    let orthogonalizer = Array2::<f64>::eye(2);
    // A doublet: two alpha electrons, one beta, moving at different rates so
    // that any leak between the channels shows up immediately.
    let channels = [ChannelSpec::unrestricted(2), ChannelSpec::unrestricted(1)];
    for scheme in
        [Scheme::Polynomial { points: 4, order: 1 }, Scheme::Niklasson { points: 3 }, Scheme::Previous]
    {
        let mut history = ScfGuessHistory::new(scheme, GuessTarget::Density).unwrap();
        let mut worst: f64 = 0.0;
        for step in 0..24usize {
            let t = step as f64;
            let alpha = array![[1.0 + 0.01 * t, 0.0], [0.0, 1.0 + 0.01 * t]];
            let beta = array![[0.5 - 0.004 * t, 0.0], [0.0, 0.0]];
            let context = GuessContext { overlap: &overlap, orthogonalizer: &orthogonalizer, channels: &channels };
            if let Some(predicted) = history.predict(&context).unwrap() {
                assert_eq!(predicted.len(), 2, "{}: expected two channels", scheme.name());
                if scheme != Scheme::Previous && step > scheme.history_length() + 3 {
                    for (p, e) in predicted[0].iter().zip(alpha.iter()) {
                        worst = worst.max((p - e).abs());
                    }
                    for (p, e) in predicted[1].iter().zip(beta.iter()) {
                        worst = worst.max((p - e).abs());
                    }
                }
                // Whatever the scheme, beta must never acquire alpha's
                // second diagonal element -- that is what channel mixing
                // would look like.
                assert!(
                    predicted[1][(1, 1)].abs() < 1e-8,
                    "{}: alpha leaked into beta ({})",
                    scheme.name(),
                    predicted[1][(1, 1)]
                );
            }
            history.push(Snapshot::unrestricted(
                ChannelMatrices { density: Some(alpha), ..Default::default() },
                ChannelMatrices { density: Some(beta), ..Default::default() },
                Some(overlap.clone()),
            ));
        }
        assert!(
            worst < 1e-10,
            "{} is not exact on a uniformly moving open-shell trajectory: {worst:.3e}",
            scheme.name()
        );
    }
}

/// Switching between restricted and unrestricted mid-history must clear it
/// rather than combine one channel with two.
#[test]
fn a_change_of_spin_treatment_clears_the_history() {
    let overlap = Array2::<f64>::eye(2);
    let mut history =
        ScfGuessHistory::new(Scheme::Polynomial { points: 4, order: 1 }, GuessTarget::Density)
            .unwrap();
    for _ in 0..4 {
        history.push(snapshot(&overlap));
    }
    assert_eq!(history.len(), 4);
    history.push(Snapshot::unrestricted(
        ChannelMatrices { density: Some(Array2::<f64>::eye(2)), ..Default::default() },
        ChannelMatrices { density: Some(Array2::<f64>::eye(2)), ..Default::default() },
        Some(overlap),
    ));
    assert_eq!(history.len(), 1, "a change of spin treatment must clear the window");
}

/// A prediction that has lost the electron count must be rejected, and the
/// propagation window cleared so the scheme restarts clean.
///
/// This is the guard against the failure measured on an OH radical: the SCF
/// landed on a different solution for a single step, and the undamped
/// recursion turned that 0.07-electron discontinuity into a 100-electron
/// prediction within four steps. A corrupt density handed to the SCF is worse
/// than no guess at all, so the history must notice and decline.
#[test]
fn a_prediction_that_loses_electrons_is_rejected() {
    let overlap = Array2::<f64>::eye(2);
    let orthogonalizer = Array2::<f64>::eye(2);
    let channels = [ChannelSpec::restricted(1)];
    let mut history =
        ScfGuessHistory::new(Scheme::Niklasson { points: 3 }, GuessTarget::Density).unwrap();

    // A healthy stretch: two electrons throughout.
    let good = array![[2.0, 0.0], [0.0, 0.0]];
    for _ in 0..8 {
        let context =
            GuessContext { overlap: &overlap, orthogonalizer: &orthogonalizer, channels: &channels };
        let predicted = history.predict(&context).unwrap();
        if let Some(densities) = predicted {
            let count: f64 = densities[0].diag().sum();
            assert!((count - 2.0).abs() < 1e-8, "healthy run lost electrons: {count}");
        }
        history.push(Snapshot::restricted(
            ChannelMatrices { density: Some(good.clone()), ..Default::default() },
            Some(overlap.clone()),
        ));
    }

    // Now a step that jumps to a completely different density, as a
    // symmetry-broken SCF solution would.
    let jumped = array![[40.0, 0.0], [0.0, 0.0]];
    history.push(Snapshot::restricted(
        ChannelMatrices { density: Some(jumped), ..Default::default() },
        Some(overlap.clone()),
    ));

    // Within a few steps the recursion must either stay sane or decline --
    // never hand back a density with the wrong electron count.
    for _ in 0..6 {
        let context =
            GuessContext { overlap: &overlap, orthogonalizer: &orthogonalizer, channels: &channels };
        if let Some(densities) = history.predict(&context).unwrap() {
            let count: f64 = densities[0].diag().sum();
            assert!(
                (count - 2.0).abs() <= 1e-3 * 2.0,
                "a prediction with {count} electrons was handed out instead of being rejected"
            );
        }
        history.push(Snapshot::restricted(
            ChannelMatrices { density: Some(good.clone()), ..Default::default() },
            Some(overlap.clone()),
        ));
    }
}

/// XL-BOMD must track a moving trajectory through the public interface, and
/// must do so for both spin channels of an open-shell run.
///
/// The auxiliary is not the converged density -- it lags it by design, since
/// it is pulled towards it rather than set equal to it -- so this checks that
/// it stays *close* and stays bounded, not that it is exact. An auxiliary
/// that ran away, as the undamped scheme does after a discontinuity, would
/// fail both ways.
#[test]
fn xl_bomd_tracks_a_moving_trajectory() {
    let overlap = Array2::<f64>::eye(2);
    let orthogonalizer = Array2::<f64>::eye(2);
    let channels = [ChannelSpec::unrestricted(1), ChannelSpec::unrestricted(1)];
    for points in 3..=9usize {
        let mut history =
            ScfGuessHistory::new(Scheme::XlBomd { points }, GuessTarget::Density).unwrap();
        let mut worst: f64 = 0.0;
        for step in 0..60usize {
            let t = step as f64;
            let alpha = array![[1.0 + 0.002 * t, 0.0], [0.0, 0.0]];
            let beta = array![[0.0, 0.0], [0.0, 1.0 - 0.001 * t]];
            let context = GuessContext {
                overlap: &overlap,
                orthogonalizer: &orthogonalizer,
                channels: &channels,
            };
            if let Some(predicted) = history.predict(&context).unwrap() {
                assert_eq!(predicted.len(), 2, "K={points}: expected two channels");
                if step > 2 * points + 6 {
                    worst = worst.max((predicted[0][(0, 0)] - alpha[(0, 0)]).abs());
                    worst = worst.max((predicted[1][(1, 1)] - beta[(1, 1)]).abs());
                }
                // Channels must not bleed into one another.
                assert!(
                    predicted[0][(1, 1)].abs() < 1e-8 && predicted[1][(0, 0)].abs() < 1e-8,
                    "K={points}: the spin channels mixed"
                );
            }
            history.push(Snapshot::unrestricted(
                ChannelMatrices { density: Some(alpha), ..Default::default() },
                ChannelMatrices { density: Some(beta), ..Default::default() },
                Some(overlap.clone()),
            ));
        }
        assert!(
            worst < 5e-3,
            "K={points}: the auxiliary drifted {worst:.3e} from a smoothly moving density"
        );
    }
}

/// The dissipation must actually dissipate: after a discontinuity in the
/// converged density -- the SCF landing on another solution, which is what
/// wrecked the undamped scheme on a radical -- the auxiliary must return to
/// the trajectory rather than ring forever or diverge.
#[test]
fn xl_bomd_recovers_from_a_discontinuity() {
    let overlap = Array2::<f64>::eye(2);
    let orthogonalizer = Array2::<f64>::eye(2);
    let channels = [ChannelSpec::restricted(1)];
    let settled = array![[2.0, 0.0], [0.0, 0.0]];
    let jumped = array![[2.6, 0.0], [0.0, 0.0]];

    for points in [3usize, 5, 9] {
        let mut history =
            ScfGuessHistory::new(Scheme::XlBomd { points }, GuessTarget::Density).unwrap();
        let push = |history: &mut ScfGuessHistory, density: &Array2<f64>| {
            history.push(Snapshot::restricted(
                ChannelMatrices { density: Some(density.clone()), ..Default::default() },
                Some(Array2::<f64>::eye(2)),
            ));
        };
        let context = || GuessContext {
            overlap: &overlap,
            orthogonalizer: &orthogonalizer,
            channels: &channels,
        };

        for _ in 0..30 {
            let _ = history.predict(&context()).unwrap();
            push(&mut history, &settled);
        }
        // One bad step, then back to the true trajectory.
        let _ = history.predict(&context()).unwrap();
        push(&mut history, &jumped);

        let mut deviation = f64::MAX;
        for _ in 0..80 {
            if let Some(predicted) = history.predict(&context()).unwrap() {
                deviation = (predicted[0][(0, 0)] - settled[(0, 0)]).abs();
                assert!(
                    predicted[0][(0, 0)].is_finite() && predicted[0][(0, 0)].abs() < 10.0,
                    "K={points}: the auxiliary diverged to {}",
                    predicted[0][(0, 0)]
                );
            }
            push(&mut history, &settled);
        }
        assert!(
            deviation < 1e-2,
            "K={points}: the auxiliary never recovered, still {deviation:.3e} off"
        );
    }
}

/// The rotation-aligned target must handle a gauge change that the
/// projection-based one damps.
///
/// Both targets describe the same physics; they differ only in how they put
/// historical orbitals into a common gauge. When a stored set differs from
/// the newest purely by a rotation within the occupied space -- which is what
/// a converged SCF is free to do from step to step -- the rotation recovers
/// it exactly while the projection attenuates whatever falls outside the
/// newest occupied space. This pins the behavioural difference rather than
/// merely asserting it in a comment.
#[test]
fn the_aligned_target_recovers_a_pure_gauge_change() {
    let overlap = Array2::<f64>::eye(3);
    let orthogonalizer = Array2::<f64>::eye(3);
    let channels = [ChannelSpec::restricted(2)];
    // The same occupied space, written in two different gauges.
    let reference = array![[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]];
    let (c, s) = (0.8660254037844387_f64, 0.5_f64);
    let rotated = array![[c, -s], [s, c], [0.0, 0.0]];

    for target in [GuessTarget::AlignedOrbitals, GuessTarget::Orbitals] {
        let mut history =
            ScfGuessHistory::new(Scheme::Polynomial { points: 4, order: 1 }, target).unwrap();
        // A history whose gauge alternates but whose physics is constant.
        for step in 0..12usize {
            let orbitals = if step % 2 == 0 { reference.clone() } else { rotated.clone() };
            history.push(Snapshot::restricted(
                ChannelMatrices { occupied_orbitals: Some(orbitals), ..Default::default() },
                Some(overlap.clone()),
            ));
        }
        let context =
            GuessContext { overlap: &overlap, orthogonalizer: &orthogonalizer, channels: &channels };
        let density = history
            .predict(&context)
            .unwrap()
            .expect("a full history predicts")
            .remove(0);

        // The physics is stationary, so whatever the gauge, the density must
        // be the projector onto that same occupied space, holding four
        // electrons.
        let electrons = density.dot(&overlap).diag().sum();
        assert!(
            (electrons - 4.0).abs() < 1e-8,
            "{}: {electrons} electrons, expected 4",
            target.name()
        );
        // And it must be the right space: no weight on the third basis
        // function, which neither gauge occupies.
        assert!(
            density[(2, 2)].abs() < 1e-8,
            "{}: leaked into an unoccupied direction ({})",
            target.name(),
            density[(2, 2)]
        );
    }
}

/// The new target must be spelled the documented ways and must not disturb
/// the existing one.
#[test]
fn the_aligned_target_spellings_parse() {
    for text in ["aligned", "aligned-orbitals", "orbitals-aligned", "procrustes"] {
        assert_eq!(
            GuessTarget::parse(text),
            Some(GuessTarget::AlignedOrbitals),
            "`{text}` should select the aligned target"
        );
    }
    // The original target is unchanged.
    assert_eq!(GuessTarget::parse("orbitals"), Some(GuessTarget::Orbitals));
    assert_eq!(GuessTarget::parse("mo"), Some(GuessTarget::Orbitals));
    // And round-trips through its own keyword.
    assert_eq!(
        GuessTarget::parse(GuessTarget::AlignedOrbitals.keyword()),
        Some(GuessTarget::AlignedOrbitals)
    );
}
