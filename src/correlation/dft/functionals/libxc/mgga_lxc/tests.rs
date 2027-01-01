//! Independent tests of high partials for the restricted LibXC adapter.
use super::*;
use crate::correlation::dft::functionals::{
    MggaFunctional, MggaKernelFunctional, MggaOutput, MggaThirdDerivativeFunctional,
    RestrictedMggaKernelOutput, RestrictedMggaThirdDerivativeOutput,
};

/// Compare an energy-density series to all available LibXC lower orders
/// at the same arguments. Values here include the factor of total n.
fn check_lower(spec: &str, point: [f64; 3], series: taylor::Jet, third: bool) -> Result<()> {
    let f = if spec.starts_with("mgga_") && !spec.contains('+') {
        LibxcAssembledMgga::Single(LibxcMgga::new(spec)?)
    } else {
        LibxcAssembledMgga::for_response(spec)?.0
    };
    let [r, s, t] = point.map(|x| [x]);
    let mut v = [MggaOutput::default()];
    let mut h = [RestrictedMggaKernelOutput::default()];
    let mut k = [RestrictedMggaThirdDerivativeOutput::default()];
    f.evaluate_restricted_batch(&r, &s, &t, &mut v);
    f.evaluate_restricted_kernel_batch(&r, &s, &t, &mut h)?;
    let v = &v[0];
    let h = &h[0];
    let mut reference = vec![
        v.energy_density,
        v.restricted_potential(),
        v.restricted_sigma_potential(),
        v.restricted_tau_potential(),
        h.density_density,
        h.density_sigma,
        h.density_tau,
        h.sigma_sigma,
        h.sigma_tau,
        h.tau_tau,
    ];
    if third {
        f.evaluate_restricted_third_derivative_batch(&r, &s, &t, &mut k)?;
        let a = &k[0];
        reference.extend([
            a.rrr, a.rrs, a.rrt, a.rss, a.rst, a.rtt, a.sss, a.sst, a.stt, a.ttt,
        ]);
    }
    let test = [series.value()]
        .into_iter()
        .chain(series.derivatives::<3>(1))
        .chain(series.derivatives::<6>(2))
        .chain(series.derivatives::<10>(3));
    for (i, (a, b)) in test.zip(reference).enumerate() {
        let diff = (a - b).abs() / (1. + b.abs());
        assert!(
            diff < 1e-9,
            "{spec} at {point:?} partial {i}: series {a}, reference {b}, error {diff}"
        );
    }
    Ok(())
}

/// Check both TPSS versions near the tau_W/tau clamp and
/// enforce exact vacuum screening, including all mixed fourth partials.
#[test]
fn tau_tpss_lower_orders() -> Result<()> {
    for (spec, revised) in [("mgga_c_tpss", false), ("mgga_c_revtpss", true)] {
        for point in [
            [0.38, 0.12, 0.65],
            [1.23, 0.84, 0.67],
            [0.09, 0.02, 0.032],
            [0.11, 0.75, 1.3],
            [1e-18, 0., 0.],
        ] {
            let j = tpss::energy(revised, point[0], point[1], point[2]);
            check_lower(spec, point, j, true)?;
            if point[0] < 1e-16 {
                assert_eq!(j.derivatives::<15>(4), [0.; 15]);
            }
        }
    }
    Ok(())
}

/// At tau=tau_W only the side z<=1 is physically accessible to an RKS
/// density. Check both rounded representations of the very same orbital
/// against the analytical one-sided TPSS series, through fourth order.
#[test]
fn tau_tpss_single_orbital_limit() -> Result<()> {
    for (spec, revised) in [("mgga_c_tpss", false), ("mgga_c_revtpss", true)] {
        let f = LibxcAssembledMgga::Single(LibxcMgga::new(spec)?);
        let (n, t) = (0.25, 0.0625);
        let s = 8. * n * t;
        let jet = tpss::energy(revised, n, s, t);
        let target = jet.derivatives::<15>(4);
        for f64_offset in [-4., 0., 4.] {
            let raw = s * (1. + f64_offset * f64::EPSILON);
            check_lower(spec, [n, raw, t], jet, true)?;
            let l = f.restricted_lxc(&[n], &[raw], &[t])?;
            for (&a, b) in l[0].iter().zip(target) {
                assert!(
                    (a - b).abs() < 1e-10 * (1. + b.abs()),
                    "{spec} {a} versus {b}"
                );
            }
        }
    }
    Ok(())
}

/// Check the unpolarized exchange and correlation branches separately
/// with the same input variables as standard LibXC. Include points
/// below and above the r²SCAN alpha=2.5 junction, outside its ambiguity.
#[test]
fn tau_scan_lower_orders() -> Result<()> {
    for (spec, regular, ax, ac) in [
        ("mgga_x_scan", false, 1., 0.),
        ("mgga_c_scan", false, 0., 1.),
        ("mgga_x_r2scan", true, 1., 0.),
        ("mgga_c_r2scan", true, 0., 1.),
    ] {
        for z in [
            [0.38, 0.12, 0.65],
            [1.23, 0.84, 0.67],
            [0.11, 0.75, 1.3],
            [0.36, 0.0146, 0.31],
            [0.71, 0.0474, 1.94],
            [0.002, 0.000015, 0.0015],
            [0.003, 0.000038, 0.002],
        ] {
            let j = scan::energy(z[0], z[1], z[2], regular, false, ax, ac);
            check_lower(spec, z, j, !regular)?;
        }
    }
    Ok(())
}

/// A restricted-only KXC must not enable an unsupported spin derivative.
/// The exchange and correlation switches join at dimensionless alpha=2.5
/// with different fourth derivatives on the two sides. A Taylor series
/// through the join itself would have an arbitrary fourth coefficient.
#[test]
fn tau_r2scan_boundaries() -> Result<()> {
    use std::f64::consts::PI;
    let (n, s) = (0.45, 0.081);
    let w = 0.125 * s / n;
    let tu = 0.3 * (3. * PI * PI * n).powf(2. / 3.) * n;
    let t = w + 2.5 * (tu + 0.001 * w);
    for spec in ["mgga_x_r2scan+mgga_c_r2scan", "hyb_mgga_xc_r2scan0"] {
        let (f, _, _) = LibxcAssembledMgga::for_response(spec)?;
        assert!(f.supports_restricted_third_derivatives());
        assert!(f.supports_third_derivatives());
        assert!(f.supports_spin_lxc());
        assert!(f
            .restricted_lxc(&[n], &[s], &[t])
            .unwrap_err()
            .to_string()
            .contains("alpha=2.5"));
        let a = f.restricted_lxc(&[n, n, n, 0.], &[s, s, s, 0.], &[w, t + 1e-8, t - 1e-8, 0.])?;
        assert!(a[0].iter().all(|v| v.is_finite()));
        assert!((a[1][14] - a[2][14]).abs() > 1e-5);
        assert_eq!(a[3], [0.; 15]);
    }
    Ok(())
}
