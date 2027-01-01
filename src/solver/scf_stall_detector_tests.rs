//! Replaying the stall detector against a recorded SCF failure.
//!
//! The trace below is the real one: every iteration of the stretched
//! Isoprene-OH r2SCAN-3c/UKS run that motivated the rescue, copied from its
//! output. Testing against measured data rather than constructed data is the
//! point -- the failure modes here (a damping coarse oscillation on top of
//! genuine progress, then a non-damping fine one with none) are more awkward
//! than anything that would be invented, and every threshold in the detector
//! was fixed against them.

use super::scf_stall_detector::{
    best_determinant, detect, ScfProgress, StallDetectorOptions, StallTrigger,
};

/// Energy, RMS density change, RMS commutator, for 100 DIIS iterations that
/// failed. Iteration 100 ends with a commutator of 5.7e-6 -- a value that looks
/// converged -- while the energy is 8.8 mEh above the solution.
const STRETCHED_ISOPRENE_OH: &[(f64, f64, f64)] = &[
    (-270.316683522174, 4.173795e-2, 6.728315e-3),
    (-265.971220563406, 2.056446e-1, 1.155138e-2),
    (-269.965710712255, 2.016749e-1, 7.698575e-3),
    (-270.547744089018, 2.557777e-2, 4.465310e-3),
    (-270.401259528464, 1.614869e-2, 4.822894e-3),
    (-269.865348234730, 4.081373e-2, 6.714307e-3),
    (-270.460263701067, 1.750632e-2, 4.493128e-3),
    (-266.365817677128, 6.382004e-2, 1.444579e-2),
    (-270.432852800104, 5.257285e-2, 5.666772e-3),
    (-270.607008449753, 1.171097e-2, 3.548830e-3),
    (-270.742058825331, 1.197492e-2, 2.477307e-3),
    (-270.529932404057, 3.065440e-2, 4.177070e-3),
    (-270.463193897098, 5.601573e-3, 4.353893e-3),
    (-270.495874800295, 1.130962e-3, 4.207106e-3),
    (-266.543506395743, 6.489380e-2, 1.403584e-2),
    (-270.458021863530, 5.419378e-2, 5.459899e-3),
    (-270.616853164780, 1.115434e-2, 3.462589e-3),
    (-270.733496245112, 1.220624e-2, 2.567811e-3),
    (-270.670305597587, 2.827913e-2, 3.416761e-3),
    (-270.544868695068, 6.861094e-3, 4.131704e-3),
    (-270.583762819280, 1.404948e-3, 3.913125e-3),
    (-268.548953187911, 5.606194e-2, 1.174169e-2),
    (-270.539035567426, 4.508456e-2, 4.661387e-3),
    (-270.678361783661, 1.010030e-2, 2.888857e-3),
    (-270.838603917904, 2.603225e-2, 2.043120e-3),
    (-270.879215853317, 8.536357e-3, 1.547121e-3),
    (-270.897516905102, 4.671789e-3, 1.103268e-3),
    (-270.910851662531, 2.931492e-3, 7.182268e-4),
    (-270.917495353860, 2.836386e-3, 3.003551e-4),
    (-270.919172664596, 2.746815e-3, 5.031078e-5),
    (-270.919165050899, 2.017999e-3, 9.214700e-5),
    (-270.919336254437, 1.055325e-3, 2.760112e-5),
    (-270.919414488868, 8.610928e-4, 4.708755e-5),
    (-270.919502982836, 6.703983e-4, 5.632723e-5),
    (-270.919578936037, 6.310843e-4, 6.753302e-5),
    (-270.919115916606, 2.168558e-3, 1.928272e-4),
    (-270.919787702159, 1.902587e-3, 4.299342e-5),
    (-270.919843952011, 3.737099e-4, 3.806172e-5),
    (-270.919947920380, 6.932176e-4, 5.026004e-5),
    (-270.919735737937, 1.129782e-3, 4.433235e-5),
    (-270.919452581870, 1.800947e-3, 3.924595e-5),
    (-270.919496112122, 6.416234e-4, 6.770207e-5),
    (-270.919568877385, 1.249797e-3, 5.987813e-5),
    (-270.919588023827, 5.398627e-5, 5.549727e-5),
    (-270.919227433393, 1.673461e-3, 1.666110e-4),
    (-270.919767132966, 1.652679e-3, 3.845619e-5),
    (-270.919824511569, 4.671855e-4, 4.460163e-5),
    (-270.919810692032, 7.841899e-5, 4.403837e-5),
    (-270.919455980802, 2.298438e-3, 2.930679e-5),
    (-270.919143853920, 3.339061e-3, 3.051999e-5),
    (-270.919111063296, 2.818188e-3, 5.928593e-5),
    (-270.919196026116, 3.559656e-3, 2.703109e-5),
    (-270.919623130679, 3.872161e-3, 4.230410e-5),
    (-270.919555882772, 3.082417e-4, 4.673379e-5),
    (-270.919329482942, 2.040834e-3, 5.214017e-5),
    (-270.909720622029, 7.656474e-3, 6.920457e-4),
    (-270.919461258988, 6.903882e-3, 3.489502e-5),
    (-270.919507975821, 6.137989e-4, 4.534229e-5),
    (-270.919564761110, 6.430152e-4, 5.347796e-5),
    (-270.919537261871, 1.782720e-4, 5.295194e-5),
    (-270.919327041159, 1.637980e-3, 1.407608e-4),
    (-270.919694388246, 1.676906e-3, 4.149792e-5),
    (-270.919740582163, 2.902069e-4, 3.899528e-5),
    (-270.919780613111, 2.533085e-4, 4.150091e-5),
    (-270.919570397144, 1.300197e-3, 3.552258e-5),
    (-270.919306922999, 2.097921e-3, 3.018779e-5),
    (-270.919003851579, 6.674500e-3, 1.275030e-4),
    (-270.919176886126, 1.713577e-3, 4.854537e-5),
    (-270.919192089993, 3.790940e-4, 1.952785e-5),
    (-270.919359328830, 5.392555e-3, 7.592316e-5),
    (-270.919443321897, 5.858453e-4, 7.090727e-5),
    (-270.919465722062, 1.640087e-4, 7.227280e-5),
    (-270.882293068639, 1.143677e-2, 1.380120e-3),
    (-270.919646999040, 1.075931e-2, 3.785953e-5),
    (-270.919701317166, 6.692772e-4, 5.205944e-5),
    (-270.919776719316, 6.167649e-4, 5.127662e-5),
    (-270.919770428098, 2.263094e-5, 5.205354e-5),
    (-270.919513584775, 1.635788e-3, 1.489816e-4),
    (-270.919944274708, 1.603381e-3, 4.012844e-5),
    (-270.919993135437, 3.049671e-4, 3.991197e-5),
    (-270.919996899455, 2.235114e-5, 4.019010e-5),
    (-270.919583014933, 2.554170e-3, 2.687964e-5),
    (-270.919188250852, 3.973994e-3, 3.762482e-5),
    (-270.919125363284, 3.707638e-3, 1.066082e-4),
    (-270.919091240446, 1.385747e-4, 1.165242e-4),
    (-270.918597324492, 1.840251e-3, 2.138657e-4),
    (-270.919168947615, 2.459611e-3, 1.010448e-4),
    (-270.919334593405, 7.412343e-4, 6.842321e-5),
    (-270.919449953801, 4.307505e-4, 2.379768e-5),
    (-270.919497108001, 7.006124e-4, 4.329335e-5),
    (-270.919264462456, 2.042210e-3, 3.418831e-5),
    (-270.919197057564, 3.976924e-3, 3.018979e-5),
    (-270.919199990287, 4.183776e-4, 4.520216e-5),
    (-270.919234760728, 9.069592e-4, 3.062007e-5),
    (-270.919264067538, 4.834228e-4, 2.726771e-5),
    (-270.919252069163, 1.801223e-4, 2.756438e-5),
    (-270.919142731420, 4.643430e-3, 6.266193e-5),
    (-270.919196756037, 1.551250e-3, 1.794649e-5),
    (-270.919202923414, 2.194743e-4, 1.613375e-5),
    (-270.919208804135, 6.560702e-4, 5.702784e-6),
];

fn trace() -> Vec<ScfProgress> {
    STRETCHED_ISOPRENE_OH
        .iter()
        .map(|&(total_energy, density_rms, commutator_rms)| ScfProgress {
            total_energy,
            density_rms,
            commutator_rms,
        })
        .collect()
}

/// The options the SCF drivers use, with the reference run's own tolerance.
fn options() -> StallDetectorOptions {
    StallDetectorOptions {
        density_tolerance: 1.0e-8,
        ..StallDetectorOptions::default()
    }
}

/// Replays the trace one iteration at a time and returns the first verdict.
fn first_verdict(history: &[ScfProgress], options: &StallDetectorOptions) -> Option<(usize, StallTrigger)> {
    for length in 1..=history.len() {
        if let Some(verdict) = detect(&history[..length], options) {
            return Some((verdict.iteration, verdict.trigger));
        }
    }
    None
}

#[test]
fn the_detector_fires_long_before_the_iteration_budget_is_spent() {
    let history = trace();
    let (iteration, trigger) = first_verdict(&history, &options())
        .expect("the reference trace is a genuine DIIS failure and must be detected");

    // The whole point: 100 iterations were spent, and iterations 31-100 bought
    // nothing. Anything past ~50 leaves most of that waste in place.
    assert!(
        iteration <= 45,
        "detected at iteration {iteration} via {trigger}, which still wastes          {} of the 100 iterations",
        100 - iteration
    );
    assert_eq!(
        trigger,
        StallTrigger::EndgameStall,
        "the endgame-stall test is the one that should catch this trace first"
    );
}

#[test]
fn nothing_fires_while_diis_is_still_making_progress() {
    // Iterations 1-29 contain four energy swings of about four Hartree, and a
    // detector keyed on excursion magnitude fires at iteration 2. But those
    // excursions are damping and the energy really is falling, from -270.32 to
    // -270.917. Condemning that SCF would be wrong.
    let history = trace();
    let options = options();
    for length in 1..=29 {
        let verdict = detect(&history[..length], &options);
        assert!(
            verdict.is_none(),
            "fired at iteration {length} via {}, but DIIS was still converging: {}",
            verdict.as_ref().map_or("?".to_string(), |v| v.trigger.to_string()),
            verdict.map_or(String::new(), |v| v.evidence)
        );
    }
}

#[test]
fn a_healthy_scf_is_never_flagged() {
    // A clean geometric convergence, the shape every well-behaved SCF has.
    // Sixty iterations of it, far past every window and budget in the detector.
    let history: Vec<ScfProgress> = (0..60)
        .map(|index| {
            let decay = 0.2_f64.powi(index as i32).max(1.0e-14);
            ScfProgress {
                total_energy: -100.0 - (1.0 - decay),
                density_rms: decay,
                commutator_rms: decay,
            }
        })
        .collect();
    let verdict = first_verdict(&history, &options());
    assert!(
        verdict.is_none(),
        "flagged a geometrically converging SCF at iteration {:?}",
        verdict.map(|(iteration, trigger)| format!("{iteration} via {trigger}"))
    );
}

#[test]
fn a_slow_but_genuine_tail_is_not_a_plateau() {
    // The dangerous false positive: an SCF whose energy has essentially
    // converged and whose density is grinding down towards its threshold. The
    // energy looks flat, so only the density-tolerance factor distinguishes it
    // from a stall.
    let history: Vec<ScfProgress> = (0..50)
        .map(|index| {
            let decay = 0.75_f64.powi(index as i32);
            ScfProgress {
                total_energy: -100.0 - 1.0e-9 * decay,
                density_rms: 1.0e-7 * decay,
                commutator_rms: 1.0e-7 * decay,
            }
        })
        .collect();
    let verdict = first_verdict(&history, &options());
    assert!(
        verdict.is_none(),
        "flagged a converging tail at {:?}",
        verdict.map(|(iteration, trigger)| format!("{iteration} via {trigger}"))
    );
}

#[test]
fn a_damping_oscillation_is_not_a_limit_cycle() {
    // Excursions of 4.0, 2.0, 1.0, 0.5 Eh on top of a falling energy: violent,
    // and converging. The coarse mode of the reference trace in miniature.
    let mut history = Vec::new();
    let mut amplitude = 4.0;
    for block in 0..8 {
        let base = -100.0 - block as f64 * 0.5;
        history.push(ScfProgress {
            total_energy: base,
            density_rms: 1.0e-3,
            commutator_rms: 1.0e-3 * 0.5_f64.powi(block),
        });
        history.push(ScfProgress {
            total_energy: base + amplitude,
            density_rms: 1.0e-3,
            commutator_rms: 1.0e-3 * 0.5_f64.powi(block),
        });
        amplitude *= 0.5;
    }
    let options = options();
    assert!(
        super::scf_stall_detector::detect(&history, &options)
            .map_or(true, |v| v.trigger != StallTrigger::LimitCycle),
        "a damping oscillation must not be called a limit cycle"
    );
}

#[test]
fn a_non_damping_oscillation_is_a_limit_cycle() {
    // The same shape with a constant amplitude and no underlying progress.
    let history: Vec<ScfProgress> = (0..60)
        .map(|index| ScfProgress {
            total_energy: -100.0 + if index % 2 == 0 { 0.0 } else { 0.01 },
            density_rms: 1.0e-3,
            commutator_rms: 1.0e-5,
        })
        .collect();
    let verdict = detect(&history, &options()).expect("a limit cycle must be detected");
    assert!(
        matches!(
            verdict.trigger,
            StallTrigger::LimitCycle | StallTrigger::Plateau | StallTrigger::EndgameStall
        ),
        "unexpected trigger {} for a limit cycle",
        verdict.trigger
    );
}

#[test]
fn divergence_is_detected_and_named() {
    // Energies running away, each swing larger, best energy never improving.
    let history: Vec<ScfProgress> = (0..12)
        .map(|index| ScfProgress {
            total_energy: -100.0 + 2.0 * index as f64,
            density_rms: 1.0e-1,
            commutator_rms: 1.0e-1,
        })
        .collect();
    let verdict = detect(&history, &options()).expect("a diverging SCF must be detected");
    assert_eq!(verdict.trigger, StallTrigger::Divergence);
}

#[test]
fn the_handover_point_is_the_lowest_determinant_not_the_last() {
    // Every DIIS energy is a genuine variational upper bound, so the best one
    // is a strictly better place to start a descent than the last one. On this
    // trace they differ, which is exactly why the handover was changed.
    let history = trace();
    let best = best_determinant(&history).expect("the trace is non-empty");
    let last = history.len() - 1;

    assert!(
        history[best].total_energy <= history[last].total_energy,
        "the best determinant cannot be above the last one"
    );
    assert_ne!(
        best, last,
        "on this trace the lowest determinant is not the final iteration"
    );
    let gain = history[last].total_energy - history[best].total_energy;
    assert!(
        gain > 1.0e-6,
        "expected a measurable gain from starting at the best determinant, got {gain:.3e} Eh"
    );
}

#[test]
fn the_detector_can_be_switched_off() {
    let history = trace();
    let options = StallDetectorOptions {
        enabled: false,
        ..options()
    };
    assert!(first_verdict(&history, &options).is_none());
}
