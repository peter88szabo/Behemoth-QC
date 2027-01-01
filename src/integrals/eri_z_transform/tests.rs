use super::*;
use crate::integrals::eri_obara_saika::{KetRoute, OsEngine};

const VARIANTS: [OsZVariant; 4] = [
    OsZVariant::Direct, OsZVariant::Cached, OsZVariant::Factored, OsZVariant::CoefficientDp,
];

#[test]
fn coefficient_recurrence_matches_direct_pairing_sum() {
    let factorial = factorials();
    let mut moments = Vec::new();
    for mean_a in [0.0, 0.31] {
        for mean_c in [0.0, -0.27] {
            for cross in [0.0, 1e-90, 0.23] {
                let factors = [
                    [mean_a, -0.43], [mean_c, 0.19],
                    [0.35, -0.14], [0.37, -0.12], [0.0, cross],
                ];
                // Change strides and shrink/grow degrees repeatedly: the
                // write-once kernel must preserve zero coefficients in reused tails.
                for (mmax, nmax) in [
                    (0, 0), (3, 1), (6, 6), (1, 5), (0, 6),
                    (6, 0), (1, 1), (0, 0), (6, 6), (2, 3),
                ] {
                    prepare_moments(&mut moments, mmax, nmax, &factors);
                    for m in 0..=mmax {
                        for n in 0..=nmax {
                            let expected = direct_moment(m, n, &factors, &factorial);
                            let actual = &moments[m * (nmax + 1) + n];
                            assert_eq!(actual.degree, m + n);
                            for (i, (&a, &b)) in actual.coefficients.iter()
                                .zip(&expected.coefficients).enumerate() {
                                assert!((a-b).abs() <= 2e-12 * b.abs().max(1.0),
                                    "m={m} n={n} i={i} cross={cross}: {a} != {b}");
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn shifted_boys_contractions_match_full_polynomial_product() {
    let mut contractions = BoysContractions::default();
    let mut boys = [0.0; CAPACITY];
    let mut evaluator = BoysEvaluator::default();
    for t in [0.0, 1e-10, 0.7, 10.0, 100.0] {
        evaluator.sequence_eri(24, t, &mut boys[..=24]);
        for dx in 0..=8 {
            for dy in 0..=8 {
                for dz in 0..=8 {
                    let polynomials: [Poly; 3] = std::array::from_fn(|axis| {
                        let mut value = Poly::default();
                        value.degree = [dx, dy, dz][axis];
                        for k in 0..=value.degree {
                            value.coefficients[k] = if (k + axis) % 3 == 0 {
                                0.0
                            } else {
                                ((k * 7 + axis * 3) as f64 - 11.0) / 17.0
                            };
                        }
                        value
                    });
                    let [x, y, z] = polynomials;
                    contractions.prepare(&[z], dx + dy + dz, &boys);
                    let expected = x.multiply(&y).multiply(&z).boys_dot(&boys);
                    let actual = contractions.contract(&x, &y, 0);
                    assert!((actual - expected).abs() <= 2e-13 * expected.abs().max(1.0),
                        "t={t} degrees={dx},{dy},{dz}: {actual} != {expected}");
                }
            }
        }
    }
}

fn shells(angular: [usize; 4], coincident: bool, ratio: f64, contracted: bool) -> [OsShell; 4] {
    let centers = [
        [0.1, -0.2, 0.3],
        [0.7, 0.3, -0.4],
        [-0.5, 0.2, 0.1],
        [0.2, -0.6, 0.4],
    ];
    std::array::from_fn(|i| {
        let exponent = (0.45 + 0.19 * i as f64) * if i < 2 { ratio } else { 1.0 };
        OsShell::from_factorized(
            if coincident { [0.0; 3] } else { centers[i] },
            angular[i],
            if contracted {
                vec![exponent, 0.4 * exponent]
            } else {
                vec![exponent]
            },
            if contracted {
                vec![0.7, -0.2]
            } else {
                vec![0.7]
            },
            (0..n_cart(angular[i]))
                .map(|k| 0.8 + 0.11 * k as f64)
                .collect(),
        )
    })
}

fn check(angular: [usize; 4], coincident: bool, ratio: f64, contracted: bool, tolerance: f64) {
    let [a, b, c, d] = shells(angular, coincident, ratio, contracted);
    let bra = PreparedOsShellPair::from_shells(&a, &b);
    let ket = PreparedOsShellPair::from_shells(&c, &d);
    let length = angular.map(n_cart).iter().product();
    let mut expected = vec![0.0; length];
    // The actual pure OS engine, with no hybrid dispatch. Vertical is an
    // additional control for the Auto route used in the molecular benchmark.
    for route in [KetRoute::Auto, KetRoute::Vertical] {
        let mut reference = OsEngine::new();
        reference.route = route;
        reference.eri_shell_block_prepared_screened(
            &a,
            &b,
            &c,
            &d,
            &bra,
            &ket,
            tolerance,
            &mut expected,
        );
        for variant in VARIANTS {
            let mut engine = OsZEngine::new(variant);
            let mut actual = vec![f64::NAN; length];
            engine.eri_shell_block_prepared(&a, &b, &c, &d, &bra, &ket, tolerance, &mut actual);
            for (index, (&value, &old)) in actual.iter().zip(&expected).enumerate() {
                assert!((value - old).abs() <= 2e-11 * old.abs().max(1.0),
                    "{variant:?} {route:?} angular={angular:?} ratio={ratio} coincident={coincident} tol={tolerance} index={index}: {value} != {old}");
            }
            // Reused workspace must not retain unscreened values.
            engine.eri_shell_block_prepared(&a, &b, &c, &d, &bra, &ket, 1e100, &mut actual);
            assert!(actual.iter().all(|&value| value == 0.0));
        }
    }
}

#[test]
fn analytical_low_order_coefficients() {
    let f = factorials();
    let pa = 0.31;
    let qc = -0.27;
    let wp = -0.43;
    let wq = 0.19;
    let half_p = 0.7;
    let rho_p = 0.4;
    let cross = 0.23;
    let factors = [
        [pa, wp],
        [qc, wq],
        [half_p / 2.0, -half_p * rho_p / 2.0],
        [0.37, -0.12],
        [0.0, cross],
    ];
    for (m, n, expected) in [
        (1, 0, vec![pa, wp]),
        (
            2,
            0,
            vec![pa * pa + half_p, 2.0 * pa * wp - half_p * rho_p, wp * wp],
        ),
        (1, 1, vec![pa * qc, pa * wq + qc * wp + cross, wp * wq]),
    ] {
        let actual = direct_moment(m, n, &factors, &f);
        for (i, value) in expected.iter().enumerate() {
            assert!((actual.coefficients[i] - value).abs() < 1e-15);
        }
    }
}

#[test]
fn all_spdf_shell_blocks_match_pure_os() {
    for a in 0..=3 {
        for b in 0..=3 {
            for c in 0..=3 {
                for d in 0..=3 {
                    check([a, b, c, d], false, 1.0, false, 0.0);
                }
            }
        }
    }
}

#[test]
fn signed_contractions_limits_and_screening_match_pure_os() {
    for angular in [
        [0, 0, 0, 0],
        [1, 0, 2, 1],
        [3, 0, 1, 0],
        [3, 1, 2, 1],
        [4, 0, 1, 0],
        [6, 0, 0, 0],
    ] {
        for ratio in [1e-4, 1.0, 1e4] {
            for coincident in [false, true] {
                for tolerance in [0.0, 1e-8] {
                    check(angular, coincident, ratio, true, tolerance);
                }
            }
        }
    }
}

#[test]
fn permutations_and_spherical_blocks_match_pure_os() {
    use crate::integrals::eri_spherical::{SphericalEriAlgorithm, SphericalEriEngine};
    for angular in [
        [3, 1, 2, 0],
        [1, 3, 0, 2],
        [2, 0, 3, 1],
        [0, 2, 1, 3],
        [4, 1, 2, 0],
    ] {
        let [a, b, c, d] = shells(angular, false, 1.0, true);
        let bra = PreparedOsShellPair::from_shells(&a, &b);
        let ket = PreparedOsShellPair::from_shells(&c, &d);
        let length = spherical_eri_block_len(angular);
        let mut expected = vec![0.0; length];
        SphericalEriEngine::new().eri_shell_block(
            &a,
            &b,
            &c,
            &d,
            SphericalEriAlgorithm::ObaraSaika,
            &mut expected,
        );
        for variant in VARIANTS {
            let mut actual = vec![0.0; length];
            OsZEngine::new(variant).spherical_prepared(
                &a,
                &b,
                &c,
                &d,
                &bra,
                &ket,
                0.0,
                &mut actual,
            );
            for (&value, &old) in actual.iter().zip(&expected) {
                assert!(
                    (value - old).abs() < 2e-11 * old.abs().max(1.0),
                    "{variant:?} {angular:?}: {value} != {old}"
                );
            }
        }
    }
}
