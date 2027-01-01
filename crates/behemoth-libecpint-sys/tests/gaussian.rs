//! Check the C ABI, shell ordering and derivatives without the chemistry engine.
use behemoth_libecpint_sys::{behemoth_ecp_compute, Center, Shell, Term};
use std::ffi::CStr;

#[test]
fn displaced_local_gaussian_matches_all_derivative_planes() {
    let distance = 0.8;
    let exponent = 0.5;
    let coefficient = 1.0;
    let shell = Shell {
        center: [0.0; 3],
        angular: 0,
        atom: 0,
        count: 1,
        exponents: &exponent,
        coefficients: &coefficient,
    };
    let term = Term {
        power: 2,
        angular: 0,
        exponent: 0.7,
        coefficient: 1.3,
    };
    let center = Center {
        center: [0.0, 0.0, distance],
        atom: 1,
        count: 1,
        terms: &term,
    };
    // Two s functions on A give exp(-|r-A|²). Multiply by the local ECP
    // Gaussian on B and complete the square to get I = C exp(-b |A-B|²).
    let p = 1.0 + term.exponent;
    let b = term.exponent / p;
    let integral =
        term.coefficient * (std::f64::consts::PI / p).powf(1.5) * (-b * distance * distance).exp();
    let slope = [0.0, 0.0, 2.0 * b * distance, 0.0, 0.0, -2.0 * b * distance];
    for order in 0..=2 {
        let mut output = vec![f64::NAN; 6_usize.pow(order)];
        let mut error = [0; 512];
        // SAFETY: the single shell and ECP refer to live scalar values,
        // output has one AO pair per Cartesian derivative plane.
        let status = unsafe {
            behemoth_ecp_compute(
                1,
                &shell,
                1,
                &center,
                2,
                1,
                order as i32,
                output.as_mut_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        let message = CStr::from_bytes_until_nul(&error.map(|c| c as u8))
            .unwrap()
            .to_string_lossy()
            .into_owned();
        assert_eq!(status, 0, "{message}");
        for (plane, &actual) in output.iter().enumerate() {
            let expected = match order {
                0 => integral,
                1 => integral * slope[plane],
                _ => {
                    let (i, j) = (plane / 6, plane % 6);
                    let curvature = if i == j {
                        -2.0 * b
                    } else if i % 3 == j % 3 {
                        2.0 * b
                    } else {
                        0.0
                    };
                    integral * (slope[i] * slope[j] + curvature)
                }
            };
            assert!(
                (actual - expected).abs() < 1e-10,
                "order {order}, plane {plane}: {actual} vs {expected}"
            );
        }
    }
}
