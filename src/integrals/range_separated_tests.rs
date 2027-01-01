//! Operator identities and analytic limits independent of molecular SCF.
use super::eri_mcmurchie_primitive::{eri_prim_hermite_with_kernel, EriScratch, HermitePair};
use super::range_separated::CoulombKernel;

#[test]
fn range_separated_boys_limits_and_small_short_range_remainder() {
    for omega in [0.0, 1e-8, 0.11, 0.33, 1.0, 1e4, 1e8] {
        let mut sr = [0.0; 25];
        let mut lr = [0.0; 25];
        CoulombKernel::Separated {
            omega,
            short_range: 1.0,
            long_range: 0.0,
        }
        .boys_moments(1.0, 0.0, &mut sr);
        CoulombKernel::Separated {
            omega,
            short_range: 0.0,
            long_range: 1.0,
        }
        .boys_moments(1.0, 0.0, &mut lr);
        let s = omega / omega.hypot(1.0);
        for m in 0..25 {
            let k = (2 * m + 1) as f64;
            assert!((lr[m] - s.powf(k) / k).abs() < 2e-15);
            assert!((sr[m] + lr[m] - 1.0 / k).abs() < 2e-15);
            if omega > 1e3 {
                // ∫_s^1 u^(2m) du approaches (1-s)~rho/(2 omega²).
                assert!((sr[m] * 2.0 * omega * omega - 1.0).abs() < 3e-7);
            }
        }
    }
}

#[test]
fn range_separated_angular_complement_and_permutation() {
    let a = [0.1, -0.3, 0.7];
    let b = [-0.8, 0.4, -0.2];
    let c = [0.3, 0.8, 0.5];
    let d = [0.5, -0.1, -0.4];
    let mut scratch = EriScratch::new();
    for angular in [[0, 0, 0], [1, 0, 0], [1, 1, 0], [2, 1, 0], [2, 2, 0]] {
        let ab = HermitePair::new(&angular, &[0, 1, 0], 0.7, 1.3, &a, &b);
        let cd = HermitePair::new(&[1, 0, 0], &[0, 0, 1], 0.2, 0.8, &c, &d);
        let full = eri_prim_hermite_with_kernel(&mut scratch, &ab, &cd, CoulombKernel::Full);
        for omega in [1e-8, 0.11, 0.33, 2.0, 1e4] {
            let sr = CoulombKernel::Separated {
                omega,
                short_range: 1.0,
                long_range: 0.0,
            };
            let lr = CoulombKernel::Separated {
                omega,
                short_range: 0.0,
                long_range: 1.0,
            };
            let x = eri_prim_hermite_with_kernel(&mut scratch, &ab, &cd, sr);
            let y = eri_prim_hermite_with_kernel(&mut scratch, &ab, &cd, lr);
            assert!((x + y - full).abs() < 2e-13);
            assert!((y - eri_prim_hermite_with_kernel(&mut scratch, &cd, &ab, lr)).abs() < 2e-13);
        }
    }
}

#[test]
fn range_separated_parameters_reject_nonphysical_values() {
    for omega in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(CoulombKernel::Separated {
            omega,
            short_range: 0.19,
            long_range: 0.65
        }
        .validate()
        .is_err());
    }
}
/// Independent 80-decimal mpmath quadrature of the positive incomplete
/// moment, rho=0.7 and omega=10^6. These values probe nonzero remainders
/// down to 10^-56, where a full-minus-long-range subtraction is unusable.
#[test]
fn range_separated_short_range_high_precision_oracle() {
    for (m, t, expected) in [
        (0, 1.3, 9.5386127561897734064e-14),
        (5, 1.3, 9.5386127561730808341e-14),
        (12, 25.0, 4.8607803527569718491e-24),
        (24, 25.0, 4.8607803527365565716e-24),
        (0, 100.0, 1.3020265916521799538e-56),
        (24, 100.0, 1.3020265916412429304e-56),
    ] {
        let mut moments = [0.0; 25];
        CoulombKernel::Separated {
            omega: 1e6,
            short_range: 1.0,
            long_range: 0.0,
        }
        .boys_moments(0.7, t, &mut moments);
        assert!(
            (moments[m] / expected - 1.0).abs() < 5e-13,
            "m={m} T={t}: {} versus {expected}",
            moments[m]
        );
    }
}

#[test]
fn range_separated_pair_cache_respects_memory_budget() {
    let mut m = crate::molecule::Molecule::new(
        "2
H2
H 0 0 0
H 0 0 .74
",
    )
    .basis("sto-3g");
    let error = super::range_separated_molecular::build(
        &mut m,
        true,
        CoulombKernel::Separated {
            omega: 0.33,
            short_range: 0.19,
            long_range: 0.65,
        },
        1,
    )
    .unwrap_err();
    assert!(error.to_string().contains("MiB"));
}
