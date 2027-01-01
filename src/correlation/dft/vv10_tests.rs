//! Functional-derivative checks of the nonlocal double integral.
use super::vv10::{evaluate, Vv10Parameters, Vv10Point};

/// Differentiating the complete discrete energy probes both ends of Phi and
/// the beta normalization term, independently of the potential expressions.
#[test]
fn vv10_potential_is_derivative_of_double_integral() {
    let parameters = Vv10Parameters { b: 6.0, c: 0.01 };
    let mut points: Vec<_> = (0..7)
        .map(|i| Vv10Point {
            position: [i as f64 * 0.7, (i * i) as f64 * 0.2, 0.3],
            weight: 0.4 + i as f64 * 0.1,
            density: 0.08 + i as f64 * 0.03,
            sigma: 0.005 + i as f64 * 0.002,
        })
        .collect();
    let values = evaluate(&points, parameters).unwrap();
    let energy = |p: &[Vv10Point]| {
        p.iter()
            .zip(evaluate(p, parameters).unwrap())
            .map(|(p, v)| p.weight * p.density * v.exc)
            .sum::<f64>()
    };
    for i in 0..points.len() {
        let step = 1e-6;
        let rho = points[i].density;
        points[i].density = rho + step;
        let plus = energy(&points);
        points[i].density = rho - step;
        let minus = energy(&points);
        points[i].density = rho;
        assert!(((plus - minus) / (2.0 * step) - points[i].weight * values[i].vrho).abs() < 2e-10);
        let sigma = points[i].sigma;
        points[i].sigma = sigma + step;
        let plus = energy(&points);
        points[i].sigma = sigma - step;
        let minus = energy(&points);
        points[i].sigma = sigma;
        assert!(((plus - minus) / (2.0 * step) - points[i].weight * values[i].vsigma).abs() < 2e-9);
    }
    points[0].sigma = 0.0;
    let zero = evaluate(&points, parameters).unwrap();
    assert_eq!(zero[0].vsigma, 0.0);
    assert!(zero[0].vrho.is_finite());
}

/// Complete names select distinct electronic recipes and never double count
/// their dispersion. This also covers raw identifiers and literature spelling.
#[test]
fn wb97_named_recipes_preserve_distinct_physics() {
    use super::{range_separated_methods::resolve, RksOptions};
    let d3 = resolve("ωB97X-D3").unwrap();
    let bj = resolve("wB97X-D3(BJ)").unwrap();
    assert_ne!(d3.libxc, bj.libxc);
    let mut options = RksOptions::default();
    bj.configure(&mut options).unwrap();
    assert!(!options.nonlocal.enabled);
    assert!(options.molecular_corrections.d3.is_some());
    assert!(resolve("wB97X-V").unwrap().configure(&mut options).is_err());
    assert_eq!(
        resolve("libxc:hyb_gga_xc_wb97x_v").unwrap().keyword,
        "wb97x-v"
    );
}

/// Every advertised alias must resolve to an installed LibXC functional and
/// a genuine separated kernel; X/M V must also expose its VV10 coefficients.
#[test]
#[cfg(feature = "libxc")]
fn wb97_catalog_has_complete_libxc_components() {
    use super::{
        functionals::{LibxcAssembledHybridMgga, LibxcHybridGga},
        range_separated_methods::METHODS,
    };
    for method in METHODS {
        let (kernel, nlc) = if method.libxc.starts_with("hyb_mgga") {
            let f = LibxcAssembledHybridMgga::parse_for_scf(method.libxc).unwrap();
            (f.range_separation(), f.vv10_parameters().unwrap())
        } else {
            let f = LibxcHybridGga::new_for_scf(method.libxc).unwrap();
            (f.range_separation(), f.vv10_parameters().unwrap())
        };
        assert!(kernel.is_some(), "{}", method.keyword);
        if method.keyword.ends_with("-v") {
            assert!(nlc.is_some(), "{}", method.keyword);
        }
    }
}
