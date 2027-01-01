//! Independent identities and cross-engine regressions for the Rust ECP engine.
use super::native_angular::{self as angular, Moments};
use super::*;
use crate::molecule::Molecule;

/// Cartesian sphere moments and normalized projectors must agree before any
/// molecular integral is considered. This catches projector normalization and
/// missing sine/cosine components for every supported ECP channel.
#[test]
fn native_projectors_are_orthonormal() {
    for l in 0..=7 {
        let hs = angular::harmonics(l);
        for (i, a) in hs.iter().enumerate() {
            for (j, b) in hs.iter().enumerate() {
                let value: f64 = angular::product(a, b)
                    .iter()
                    .map(|t| t.coefficient * angular::sphere_moment(t.powers))
                    .sum();
                assert!(
                    (value - if i == j { 1.0 } else { 0.0 }).abs() < 2e-11,
                    "l={l}, {i}/{j}: {value}"
                );
            }
        }
    }
}

/// A separate angular product quadrature verifies the analytic generating-
/// function moments, including the small-argument and large-argument branches.
#[test]
fn native_exponential_moments_match_sphere_quadrature() {
    let direction = [0.3_f64, -0.4, 0.5];
    let norm = direction.iter().map(|x| x * x).sum::<f64>().sqrt();
    let u = direction.map(|x| x / norm);
    let moments = Moments::new(u, 8);
    let rule = crate::integrals::quadrature::gauss_legendre_unit_interval(80);
    for k in [0.0, 1e-8, 0.03, 1.3, 39.9, 40.1, 150.0] {
        let table = moments.evaluate(k);
        for powers in [[0, 0, 0], [1, 0, 0], [2, 1, 1], [0, 2, 6], [3, 3, 2]] {
            let mut reference = 0.0;
            for &(z, w) in &rule {
                let z = 2.0 * z - 1.0;
                let rho = (1.0 - z * z).sqrt();
                for j in 0..160 {
                    let phi = 2.0 * std::f64::consts::PI * j as f64 / 160.0;
                    let point = [rho * phi.cos(), rho * phi.sin(), z];
                    let v = (0..3).fold(1.0, |v, q| v * point[q].powi(powers[q] as i32));
                    reference += 2.0 * w * 2.0 * std::f64::consts::PI / 160.0
                        * v
                        * (k * ((0..3).map(|q| u[q] * point[q]).sum::<f64>() - 1.0)).exp();
                }
            }
            let actual = moments.contract(
                &vec![angular::Term {
                    powers,
                    radial: 0,
                    coefficient: 1.0,
                }],
                1.0,
                &table,
            );
            assert!(
                (actual - reference).abs() < 2e-12,
                "k={k}, {powers:?}: {actual} vs {reference}"
            );
        }
    }
}

/// A compact asymmetric, three-centre test operator includes every supported
/// radial power. Its centre has no basis, keeping ECP motion distinct from the
/// two moving Gaussian centres and exercising nonlocal s/p/d/f projectors.
pub(super) fn fixture(l: usize) -> Molecule {
    let mut m = Molecule::new(
        "3
three centres
H 0.1 -0.2 0.3
H 0.4 0.2 1.1
H -0.7 0.5 -0.1
",
    )
    .basis("sto-3g");
    m.atom[0].basis.shells.clear();
    m.atom[0].ecp = Some(Ecp {
        name: "independent fixture".into(),
        core_electrons: 0,
        local_angular: 4,
        terms: (0..5)
            .map(|n| EcpTerm {
                power: n,
                angular: if n == 4 { 4 } else { n },
                exponent: 0.6 + n as f64 * 0.2,
                coefficient: (n as f64 + 1.0) * if n % 2 == 0 { 1.0 } else { -1.0 },
            })
            .collect(),
    });
    for atom in 1..3 {
        let s = &mut m.atom[atom].basis.shells[0];
        s.exponents = vec![0.4 + atom as f64 * 0.3, 2.1];
        s.coefficients = vec![0.7, -0.2];
        let angular = if atom == 1 { l } else { 1 };
        s.lshells = (0..=angular)
            .flat_map(|x| {
                (0..=angular - x).map(move |y| [x as isize, y as isize, (angular - x - y) as isize])
            })
            .collect();
        s.shellsize = s.lshells.len() as isize;
    }
    m
}

/// Analytic all-on-centre local Gaussian, independent of libecpint or any
/// numerical quadrature. Its only atomic derivative is exactly zero.
#[test]
fn native_local_gaussian_exact() {
    let mut m = Molecule::new("H 0 0 0").basis("sto-3g");
    m.method.ecp_backend = EcpBackend::NativeRust;
    m.atom[0].ecp = Some(Ecp {
        name: "Gaussian".into(),
        core_electrons: 0,
        local_angular: 0,
        terms: vec![EcpTerm {
            power: 2,
            angular: 0,
            exponent: 0.7,
            coefficient: 1.3,
        }],
    });
    let s = &m.atom[0].basis.shells[0];
    let mut expected = 0.0;
    for (&a, &ca) in s.exponents.iter().zip(&s.coefficients) {
        for (&b, &cb) in s.exponents.iter().zip(&s.coefficients) {
            expected += 1.3
                * ca
                * cb
                * crate::integrals::nuclear::normalize_prim_gau(a, &[0, 0, 0])
                * crate::integrals::nuclear::normalize_prim_gau(b, &[0, 0, 0])
                * (std::f64::consts::PI / (a + b + 0.7)).powf(1.5);
        }
    }
    assert!((matrix(&m).unwrap()[[0, 0]] - expected).abs() < 2e-12);
    assert!(derivative_matrices(&m)
        .unwrap()
        .iter()
        .all(|d| d.iter().all(|v| *v == 0.0)));
}

/// Compare independent engines on nonlocal integrals and ALL three nuclear
/// roles. Finite differences test the native analytical derivatives separately.
#[test]
#[cfg(feature = "libecpint")]
fn native_three_center_values_and_derivatives() {
    let m = fixture(2);
    let a = matrix_with_backend(&m, EcpBackend::NativeRust).unwrap();
    let b = matrix_with_backend(&m, EcpBackend::Libecpint).unwrap();
    let error = (&a - &b).iter().map(|v| v.abs()).fold(0.0, f64::max);
    assert!(error < 2e-9, "native/library matrix difference {error}");
    let da = derivative_matrices_with_backend(&m, EcpBackend::NativeRust).unwrap();
    let db = derivative_matrices_with_backend(&m, EcpBackend::Libecpint).unwrap();
    let error = da
        .iter()
        .zip(&db)
        .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()))
        .fold(0.0, f64::max);
    assert!(error < 1e-8, "native/library derivative difference {error}");
    for atom in 0..3 {
        let h = 2e-5;
        let mut plus = m.clone();
        let mut minus = m.clone();
        plus.atom[atom].coord[1] += h;
        minus.atom[atom].coord[1] -= h;
        let fd = (matrix_with_backend(&plus, EcpBackend::NativeRust).unwrap()
            - matrix_with_backend(&minus, EcpBackend::NativeRust).unwrap())
            / (2.0 * h);
        let error = (&fd - &da[3 * atom + 1])
            .iter()
            .map(|v| v.abs())
            .fold(0.0, f64::max);
        assert!(
            error < 2e-7,
            "native finite difference atom {atom}: {error}"
        );
    }
    for axis in 0..3 {
        let residual = (&da[axis] + &da[axis + 3] + &da[axis + 6])
            .iter()
            .map(|v| v.abs())
            .fold(0.0, f64::max);
        assert!(residual < 1e-12, "translation residual {residual}");
    }
}

/// Real paired gold ECP, mixed contracted shells and nonsymmetric displacement.
#[test]
#[cfg(feature = "libecpint")]
fn native_gold_hydride_matches_library() {
    let m = Molecule::new(
        "\
Au 0.1 -0.2 0.3
H 0.4 0.1 1.8
",
    )
    .basis("def2-svp");
    let start = std::time::Instant::now();
    let a = matrix_with_backend(&m, EcpBackend::NativeRust).unwrap();
    let b = matrix_with_backend(&m, EcpBackend::Libecpint).unwrap();
    let error = (&a - &b).iter().map(|v| v.abs()).fold(0.0, f64::max);
    eprintln!(
        "AuH native ECP values {:?}, maximum error {error:.6e}",
        start.elapsed()
    );
    assert!(error < 3e-9, "gold ECP matrix difference {error}");
    let start = std::time::Instant::now();
    let da = derivative_matrices_with_backend(&m, EcpBackend::NativeRust).unwrap();
    let db = derivative_matrices_with_backend(&m, EcpBackend::Libecpint).unwrap();
    let error = da
        .iter()
        .zip(&db)
        .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()))
        .fold(0.0, f64::max);
    eprintln!(
        "AuH native ECP derivatives {:?}, maximum error {error:.6e}",
        start.elapsed()
    );
    assert!(error < 2e-8, "gold ECP gradient difference {error}");
}

/// Stress i-shell Cartesian moments, diffuse/tight primitives and the highest
/// admitted nonlocal projector. Small nonlocal channels must not be discarded
/// merely because they cancel strongly in the harmonic expansion.
#[test]
#[cfg(feature = "libecpint")]
fn native_high_angular_and_exponent_range() {
    for (l, exponents, channel) in [(6, vec![0.4, 2.1], 7), (3, vec![0.002, 120.0], 3)] {
        let mut m = fixture(l);
        m.atom[0].ecp.as_mut().unwrap().local_angular = (channel + 1) as u8;
        m.atom[0].ecp.as_mut().unwrap().terms = vec![
            EcpTerm {
                power: 0,
                angular: channel + 1,
                exponent: 1.7,
                coefficient: 0.6,
            },
            EcpTerm {
                power: 4,
                angular: channel,
                exponent: 0.3,
                coefficient: -0.8,
            },
        ];
        for atom in 1..3 {
            m.atom[atom].basis.shells[0].exponents = exponents.clone();
        }
        let a = matrix_with_backend(&m, EcpBackend::NativeRust).unwrap();
        let b = matrix_with_backend(&m, EcpBackend::Libecpint).unwrap();
        let error = (&a - &b).iter().map(|v| v.abs()).fold(0.0, f64::max);
        eprintln!("stress orbital l={l}, projector l={channel}, value error {error:.6e}");
        assert!(error < 3e-9, "native stress integral error {error}");
        let da = derivative_matrices_with_backend(&m, EcpBackend::NativeRust).unwrap();
        let db = derivative_matrices_with_backend(&m, EcpBackend::Libecpint).unwrap();
        let error = da
            .iter()
            .zip(&db)
            .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()))
            .fold(0.0, f64::max);
        eprintln!("stress orbital l={l}, projector l={channel}, derivative error {error:.6e}");
        if l == 6 {
            assert!(error < 2e-8, "native stress derivative error {error}");
        } else {
            // In this extreme contraction libecpint's first derivative differs
            // from both its finite differences and a 60-digit direct integral.
            // Keep the high-precision reference, rather than weakening a native
            // accuracy threshold to accommodate a reference-engine discrepancy.
            // See validation/ecp/native/stress_reference.py (24/36-point radial
            // convergence); its derivative is a central difference at 2e-5 bohr.
            let reference_value = -0.00026046403271745633484530255689_f64;
            let reference_derivative = 0.00002940237508385785994692068437_f64;
            assert!((a[[0, 0]] - reference_value).abs() < 1e-12);
            assert!((da[2][[0, 0]] - reference_derivative).abs() < 5e-11);
            for atom in 0..3 {
                let h = 2e-5;
                let mut plus = m.clone();
                let mut minus = m.clone();
                plus.atom[atom].coord[2] += h;
                minus.atom[atom].coord[2] -= h;
                let fd = (matrix_with_backend(&plus, EcpBackend::NativeRust).unwrap()
                    - matrix_with_backend(&minus, EcpBackend::NativeRust).unwrap())
                    / (2.0 * h);
                let residual = (&fd - &da[3 * atom + 2])
                    .iter()
                    .map(|v| v.abs())
                    .fold(0.0, f64::max);
                assert!(
                    residual < 2e-8,
                    "tight/diffuse native finite difference atom {atom}: {residual}"
                );
            }
        }
    }
}

/// Invalid input must fail explicitly on the Rust path, including nonfinite
/// contractions and malformed radial conventions; a ghost carries no operator.
#[test]
fn native_rejects_invalid_operator() {
    let mut m = fixture(1);
    m.atom[0].ecp.as_mut().unwrap().terms[0].power = 5;
    assert!(matrix_with_backend(&m, EcpBackend::NativeRust).is_err());
    m.atom[0].ecp.as_mut().unwrap().terms[0].power = 0;
    m.atom[1].basis.shells[0].exponents[0] = f64::NAN;
    assert!(matrix_with_backend(&m, EcpBackend::NativeRust).is_err());
    m.atom[1].basis.shells[0].exponents[0] = 0.7;
    m.atom[0].ghost = true;
    assert!(matrix_with_backend(&m, EcpBackend::NativeRust).is_err());
}

/// A broad local Gaussian acting on a very tight displaced f shell used to
/// expose cancellation in an ECP-centred monomial expansion. Product-centre
/// overlap recurrences must agree with independent 60-digit quadrature;
/// the positive potential exp(-ζr²) is also bounded by the identity operator.
/// libecpint is not the reference for this synthetic extreme: it violates
/// that bound, so using it here would incorrectly reject the stable result.
#[test]
fn native_tight_displaced_local_gaussian() {
    let mut m = fixture(3);
    m.atom[0].coord = [0.0; 3];
    let e = m.atom[0].ecp.as_mut().unwrap();
    e.local_angular = 0;
    e.terms = vec![EcpTerm {
        angular: 0,
        power: 2,
        exponent: 0.02,
        coefficient: 1.0,
    }];
    m.atom[1].coord = [3.7, -2.1, 1.3];
    m.atom[1].basis.shells[0].exponents = vec![5000.0];
    m.atom[1].basis.shells[0].coefficients = vec![1.0];
    m.atom[2].basis.shells.clear();
    let a = matrix_with_backend(&m, EcpBackend::NativeRust).unwrap();
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../../../validation/ecp/native/tight_local_reference.json"
    ))
    .unwrap();
    let mut value_error = 0.0_f64;
    for ((i, j), v) in a.indexed_iter() {
        value_error = value_error.max((*v - reference["matrix"][i][j].as_f64().unwrap()).abs());
        assert!(
            (*v - reference["matrix"][i][j].as_f64().unwrap()).abs() < 2e-13,
            "tight local Gaussian {i}/{j}: {v}"
        );
    }
    for v in a.diag() {
        assert!(*v > 0.0 && *v <= 1.0);
    }
    let derivatives = derivative_matrices_with_backend(&m, EcpBackend::NativeRust).unwrap();
    let mut derivative_error = 0.0_f64;
    for q in 0..3 {
        for ((i, j), v) in derivatives[3 + q].indexed_iter() {
            derivative_error =
                derivative_error.max((*v - reference["gradient"][q][i][j].as_f64().unwrap()).abs());
            assert!(
                (*v - reference["gradient"][q][i][j].as_f64().unwrap()).abs() < 2e-10,
                "tight local derivative {q}/{i}/{j}: {v}"
            );
            assert!((*v + derivatives[q][[i, j]]).abs() < 2e-13);
        }
    }
    eprintln!("60-digit tight-local reference: matrix error {value_error:.6e}, derivative error {derivative_error:.6e}");
}
