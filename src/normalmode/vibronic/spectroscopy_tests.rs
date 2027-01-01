use super::{harmonic_tests::model, *};
use ndarray::array;

/// Opposite phases can cancel the origin. A simultaneous phase change
/// of the transition dipole and slope must leave all lines unchanged.
#[test]
fn signed_intensity_and_closure() {
    let m = HarmonicMap::from_duschinsky(&model(array![[1.]], vec![1.], vec![1800.], vec![1800.]))
        .unwrap();
    let p = m.progression(BandKind::Absorption, 20, 25).unwrap();
    let mut peaks = vec![];
    for sign in [1., -1.] {
        let d = [[2. * sign, 0., 0.]];
        let mu = OpticalMoment::Electric {
            dipole: [sign, 0., 0.],
            derivatives: Some(&d),
        };
        let mut lines = vec![];
        let s = optical_lines(&p, 0.18, mu, |v, line| {
            if v.is_empty() {
                assert!(line.interference < 0. && line.strength < 1e-24);
                assert!((line.ht + line.condon + line.interference).abs() < 1e-13);
            }
            lines.push(line.observable);
            Ok(())
        })
        .unwrap();
        assert!((s.dipole_squared - 3.).abs() < 1e-12);
        peaks.push(lines);
    }
    assert_eq!(peaks[0], peaks[1]);
}

/// Forbidden spin-free transitions still have vibrational overlaps.
/// For emission, omit negative photon energies from rates, preserve
/// rather than renormalize their mathematical FC probabilities.
#[test]
fn dark_or_closed_lines() {
    let m = HarmonicMap::from_duschinsky(&model(array![[1.]], vec![1.], vec![2000.], vec![1800.]))
        .unwrap();
    let p = m.progression(BandKind::Emission, 30, 31).unwrap();
    let dark = optical_lines(&p, 0.001, OpticalMoment::CondonStrength(0.), |_, _| Ok(())).unwrap();
    assert!(dark.observable == 0. && dark.coverage.probability > 0.99999);
    let s = optical_lines(&p, 0.001, OpticalMoment::CondonStrength(1.), |_, line| {
        if line.energy <= 0. {
            assert_eq!(line.observable, 0.);
        }
        Ok(())
    })
    .unwrap();
    assert!(s.closed_probability > 0.1);
    let a = 4. / (3. * 2.4188843265864e-17)
        * (0.001f64 / 137.035999084).powi(3)
        * m.origin_amplitude.powi(2);
    assert!((s.observable - a).abs() < 1e-10);
}

/// The energy-weighted sum includes signed linear Herzberg–Teller
/// interference, mode mixing, squeeze and a non-orthogonal projection.
/// Compare an origin-only calculation to direct summation to Q=50.
#[test]
fn infinite_absorption_matches_deep_ladder() {
    let m = HarmonicMap::from_duschinsky(&model(
        array![[0.8, -0.6], [0.594, 0.792]],
        vec![0.5, -0.4],
        vec![800., 1500.],
        vec![1700., 1100.],
    ))
    .unwrap();
    let a = m.progression(BandKind::Absorption, 0, 1).unwrap();
    let b = m.progression(BandKind::Absorption, 50, 1400).unwrap();
    for moment in [
        OpticalMoment::CondonStrength(0.6),
        OpticalMoment::Electric {
            dipole: [-0.7, 0., 0.4],
            derivatives: Some(&[[0.3, -1.2, 0.1], [0.1, 0., -0.9]]),
        },
    ] {
        let total = optical_lines(&a, 0.104, moment, |_, _| Ok(())).unwrap();
        let direct = optical_lines(&b, 0.104, moment, |_, _| Ok(())).unwrap();
        assert!(total.observable < 0.9 * direct.observable);
        assert!((total.complete_oscillator_strength.unwrap() - direct.observable).abs() < 2e-13);
        assert!((direct.dipole_squared - moment.closure()).abs() < 2e-12);
    }
}

/// The Raman tail bound must contain the change caused by adding
/// many intermediate states, even near resonance and with opposing
/// transition slopes. The intensities have arbitrary common units.
#[test]
fn truncated_raman_intensity_bound() {
    let m = HarmonicMap::from_duschinsky(&model(
        array![[0.8, -0.6], [0.6, 0.8]],
        vec![1.2, -0.5],
        vec![960., 1450.],
        vec![1260., 850.],
    ))
    .unwrap();
    let moment = OpticalMoment::Electric {
        dipole: [0.5, 0.4, 0.],
        derivatives: Some(&[[0.7, 0., -0.1], [-0.1, -0.2, 0.5]]),
    };
    let bands = |q| {
        let p = m.progression(BandKind::Absorption, q, 1400).unwrap();
        resonance_raman(&p, 0.14, moment, &[3.87, 4.62], 0.04)
            .unwrap()
            .0
    };
    let deep = bands(50);
    for q in [0, 6, 12, 24] {
        for (t, u) in bands(q).iter().zip(&deep) {
            assert!((t.total - u.total).abs() <= t.truncation_bound + u.truncation_bound + 1e-14);
            if q == 24 {
                assert!(t.truncation_bound < 1e-6 * u.total);
            }
        }
    }
}
