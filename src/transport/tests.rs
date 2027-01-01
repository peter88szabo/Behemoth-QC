//! Physics regressions derived from the supplied manual and independent
//! analytic limits. Model inputs below are explicitly converted from eV.

use super::algebra::{adjoint, inverse, norm, trace};
use super::density::{
    equilibrium_density, fermi_poles, nonequilibrium_density, spectral_metric, BoundState,
};
use super::integration::{current, integrate, IntegrationOptions};
use super::leads::{embedding, graphene_onsite, patch_embedding, surface_green};
use super::observables::{HARTREE_TO_EV, KB_HARTREE};
use super::*;
use ndarray::{array, s};

/// Convert an eV number to the library's hartree convention.
fn ev(x: f64) -> f64 {
    x / HARTREE_TO_EV
}
/// One-by-one complex matrix for analytic single-channel models.
fn scalar(x: Complex) -> Matrix {
    Matrix::from_elem((1, 1), x)
}
/// Compare complex matrices by the absolute Frobenius norm.
fn close(a: &Matrix, b: &Matrix, tol: f64) {
    let error = norm(&(a - b));
    assert!(error < tol, "matrix error {error:.6e} >= {tol:.6e}");
}
/// Manual resonance, epsilon=0 and full lead widths .08/.02 eV.
fn level() -> (Device, WideBandLead, WideBandLead) {
    let d = Device::new(scalar(0.0.into()), scalar(1.0.into()), 1e-12).unwrap();
    let t = WideBandLead::on_aos(d.overlap(), &[0], ev(0.08), 0.0).unwrap();
    let s = WideBandLead::on_aos(d.overlap(), &[0], ev(0.02), 0.0).unwrap();
    (d, t, s)
}
/// Exact zero-regulator option for wide-band analytic models.
fn exact() -> SolveOptions {
    SolveOptions {
        eta: 0.0,
        negative_width_tolerance: 1e-12,
    }
}

#[test]
fn resonant_level_peak_width_current_and_sign() {
    let (d, t, s) = level();
    let leads: [&dyn Lead; 2] = [&t, &s];
    for (e, expected) in [(0.0, 0.64), (0.05, 0.32), (-0.05, 0.32)] {
        assert!((transmission(&d, &leads, ev(e), 0, 1, exact()).unwrap() - expected).abs() < 2e-14);
    }
    let reservoirs = [
        Reservoir {
            chemical_potential: ev(0.05),
            temperature_kelvin: 0.0,
        },
        Reservoir {
            chemical_potential: ev(-0.05),
            temperature_kelvin: 0.0,
        },
    ];
    let (i, error, _) = current(
        &d,
        &leads,
        &reservoirs,
        0,
        1,
        2,
        &[ev(-0.05), 0.0, ev(0.05)],
        exact(),
        IntegrationOptions::default(),
    )
    .unwrap();
    assert!((i - 3.89461569).abs() < 1e-8, "current {i}");
    assert!(error < 1e-6);
    let (reverse, _, _) = current(
        &d,
        &leads,
        &reservoirs,
        1,
        0,
        2,
        &[ev(-0.05), ev(0.05)],
        exact(),
        IntegrationOptions::default(),
    )
    .unwrap();
    assert!((i + reverse).abs() < 1e-10);
}

#[test]
fn continuum_injection_recovers_exact_biased_occupation() {
    let (d, t, s) = level();
    let leads: [&dyn Lead; 2] = [&t, &s];
    let reservoirs = [
        Reservoir {
            chemical_potential: ev(0.05),
            temperature_kelvin: 0.0,
        },
        Reservoir {
            chemical_potential: ev(-0.05),
            temperature_kelvin: 0.0,
        },
    ];
    // E=halfwidth*tan(theta) covers the entire real line without tail truncation.
    let half = ev(0.05);
    let pi = std::f64::consts::PI;
    let result = integrate(
        &[-pi / 2.0, -pi / 4.0, 0.0, pi / 4.0, pi / 2.0],
        IntegrationOptions::default(),
        |theta| {
            let e = half * theta.tan();
            let p = solve(&d, &leads, e, exact())?;
            let (lesser, _) = p.keldysh(e, &reservoirs)?;
            Ok(lesser.mapv(|v| v * Complex::new(0.0, -half / (theta.cos().powi(2) * 2.0 * pi))))
        },
    )
    .unwrap();
    assert!((result.value[(0, 0)].re - 0.65).abs() < 1e-12);
}

#[test]
fn spectral_identity_and_independent_lead_currents() {
    let (d, t, s) = level();
    let leads: [&dyn Lead; 2] = [&t, &s];
    let reservoirs = [
        Reservoir {
            chemical_potential: ev(0.05),
            temperature_kelvin: 300.0,
        },
        Reservoir {
            chemical_potential: ev(-0.05),
            temperature_kelvin: 300.0,
        },
    ];
    let p = solve(&d, &leads, ev(0.013), exact()).unwrap();
    assert!(p.spectral_residual < 1e-13 && p.solve_residual < 1e-13);
    let currents = p.lead_current_integrands(ev(0.013), &reservoirs).unwrap();
    let expected = p.transmissions[(1, 0)]
        * (reservoirs[0].occupation(ev(0.013)).unwrap()
            - reservoirs[1].occupation(ev(0.013)).unwrap());
    assert!((currents[0] - expected).abs() < 1e-13);
    assert!((currents[0] + currents[1]).abs() < 1e-13);
    let (l, g) = p.keldysh(ev(0.013), &reservoirs).unwrap();
    close(&(g - l), &(&p.green - adjoint(&p.green)), 1e-10);
}

#[test]
fn nonorthogonal_chain_matches_decaying_quadratic_branch() {
    for e in [-2.1, -1.25, -0.37, 0.43, 1.68, 2.82] {
        let z = Complex::new(ev(e), ev(1e-7));
        let b = 0.1 * z + ev(1.0);
        let discriminant = (z * z - 4.0 * b * b).sqrt();
        let roots = [
            (z - discriminant) / (2.0 * b * b),
            (z + discriminant) / (2.0 * b * b),
        ];
        let reference = if (b * roots[0]).norm() < (b * roots[1]).norm() {
            roots[0]
        } else {
            roots[1]
        };
        let result = surface_green(
            &scalar(z),
            &scalar(b),
            &scalar(b),
            SurfaceOptions::default(),
        )
        .unwrap();
        assert!((result.green[(0, 0)] - reference).norm() < 1e-6);
        let sigma = b * b * result.green[(0, 0)];
        let gd = 1.0 / (z - 2.0 * sigma);
        let tr = (-2.0 * sigma.im).powi(2) * gd.norm_sqr();
        let expected = if e > -5.0 / 3.0 && e < 2.5 { 1.0 } else { 0.0 };
        assert!((tr - expected).abs() < 2e-6, "E={e}, T={tr}");
    }
}

#[test]
fn complex_schur_gauge_covariance_and_pristine_patch() {
    let h = array![
        [
            Complex::new(-0.2, 0.0),
            Complex::new(0.04, 0.03),
            Complex::new(-0.1, 0.02)
        ],
        [
            Complex::new(0.04, -0.03),
            Complex::new(0.1, 0.0),
            Complex::new(0.07, -0.05)
        ],
        [
            Complex::new(-0.1, -0.02),
            Complex::new(0.07, 0.05),
            Complex::new(0.3, 0.0)
        ]
    ];
    let s = array![
        [
            Complex::new(1.1, 0.0),
            Complex::new(0.03, 0.02),
            Complex::new(0.08, -0.03)
        ],
        [
            Complex::new(0.03, -0.02),
            Complex::new(1.0, 0.0),
            Complex::new(-0.02, 0.01)
        ],
        [
            Complex::new(0.08, 0.03),
            Complex::new(-0.02, -0.01),
            Complex::new(1.2, 0.0)
        ]
    ];
    let z = Complex::new(0.17, 0.09);
    let full = inverse(&(s.mapv(|v| z * v) - &h)).unwrap();
    let hc = h.slice(s![..2, 2..]).to_owned();
    let sc = s.slice(s![..2, 2..]).to_owned();
    let sigma = embedding(z, &hc, &sc, &scalar(1.0 / (z * s[(2, 2)] - h[(2, 2)]))).unwrap();
    let hd = h.slice(s![..2, ..2]).to_owned();
    let sd = s.slice(s![..2, ..2]).to_owned();
    let g = inverse(&(sd.mapv(|v| z * v) - &hd - &sigma)).unwrap();
    close(&g, &full.slice(s![..2, ..2]).to_owned(), 1e-12);
    let shifted_h = &h + s.mapv(|v| 0.73 * v);
    let shifted_z = z + 0.73;
    close(
        &full,
        &inverse(&(s.mapv(|v| shifted_z * v) - shifted_h)).unwrap(),
        1e-12,
    );
    let b = array![
        [Complex::new(1.2, 0.1), Complex::new(0.08, -0.03)],
        [Complex::new(-0.05, 0.02), Complex::new(0.9, -0.07)]
    ];
    let k = sd.mapv(|v| z * v) - &hd - &sigma;
    let gp = inverse(&adjoint(&b).dot(&k).dot(&b)).unwrap();
    close(&b.dot(&gp).dot(&adjoint(&b)), &g, 1e-12);
    close(&patch_embedding(z, &hd, &sd, &g).unwrap(), &sigma, 1e-12);
}

#[test]
fn complex_pole_density_matches_closed_spectrum_without_losing_phases() {
    let h = array![
        [Complex::new(-0.15, 0.0), Complex::new(0.027, 0.012)],
        [Complex::new(0.027, -0.012), Complex::new(0.09, 0.0)]
    ];
    let d = Device::new(h.clone(), Matrix::eye(2), 0.0).unwrap();
    let r = Reservoir {
        chemical_potential: 0.0,
        temperature_kelvin: 0.025 / KB_HARTREE,
    };
    let p = equilibrium_density(&d, &[], r, 12).unwrap();
    // Analytic two-level spectral projectors, independent of LAPACK vectors.
    let center = -0.03;
    let radius = (0.12_f64.powi(2) + 0.027_f64.powi(2) + 0.012_f64.powi(2)).sqrt();
    let flo = 1.0 / (1.0 + (40.0 * (center - radius)).exp());
    let fhi = 1.0 / (1.0 + (40.0 * (center + radius)).exp());
    let expected = Matrix::eye(2).mapv(|v| v * (flo + fhi) * 0.5)
        + (h - Matrix::eye(2).mapv(|v| v * center)).mapv(|v| v * (fhi - flo) / (2.0 * radius));
    close(&p, &expected, 2e-12);
    assert!(p[(0, 1)].im.abs() > 0.01);
    let poles = fermi_poles(1).unwrap();
    assert!((poles[0].0 - 12_f64.sqrt()).abs() < 1e-13);
    assert!((poles[0].1 - 1.5).abs() < 1e-13);
}

#[test]
fn fermi_poles_cover_heavy_basis_virtual_energy_range() {
    // Au/def2-SVP includes tight contracted functions and virtual energies
    // above 5 keV. Check the entire retained spectrum, not only the bias
    // window: inaccurate virtual occupations produce a fictitious net charge.
    let poles = fermi_poles(1024).unwrap();
    let kt_ev = KB_HARTREE * HARTREE_TO_EV * 300.0;
    for energy_ev in [-270.0, -0.15, 0.0, 0.15, 5516.0] {
        let x = energy_ev / kt_ev;
        let occupation = 0.5
            - poles
                .iter()
                .map(|&(xi, r)| 2.0 * r * x / (x * x + xi * xi))
                .sum::<f64>();
        let exact = 1.0 / (1.0 + x.exp());
        assert!(
            (occupation - exact).abs() < 1e-10,
            "incorrect Fermi occupation at {energy_ev} eV: {occupation}"
        );
    }
}

#[test]
fn cached_contact_factor_keeps_per_solve_passivity_validation() {
    // A cached constant width must not bypass a stricter tolerance requested
    // later by the caller. Its tiny negative eigenvalue is constructor-allowed
    // roundoff, while a positive channel remains available for transport.
    let d = Device::new(Matrix::eye(2), Matrix::eye(2), 0.0).unwrap();
    let width = array![
        [Complex::new(-1e-14, 0.0), 0.0.into()],
        [0.0.into(), Complex::new(0.1, 0.0)]
    ];
    let contact = WideBandLead::new(Matrix::zeros((2, 2)), width).unwrap();
    let leads: [&dyn Lead; 1] = [&contact];
    let permissive = SolveOptions {
        eta: 0.0,
        negative_width_tolerance: 1e-13,
    };
    assert!(solve(&d, &leads, 0.5, permissive).is_ok());
    let strict = SolveOptions {
        negative_width_tolerance: 1e-15,
        ..permissive
    };
    assert!(solve(&d, &leads, 0.5, strict).is_err());
}

#[test]
fn bound_state_has_charge_and_explicit_preparation() {
    let d = Device::new(scalar((-0.15).into()), scalar(1.2.into()), 0.0).unwrap();
    let zero = WideBandLead::on_aos(d.overlap(), &[0], 0.0, 0.0).unwrap();
    let leads: [&dyn Lead; 1] = [&zero];
    let r = Reservoir {
        chemical_potential: 0.0,
        temperature_kelvin: 0.025 / KB_HARTREE,
    };
    let equilibrium = equilibrium_density(&d, &leads, r, 20).unwrap();
    assert!((1.2 * equilibrium[(0, 0)].re - 1.0 / (1.0 + (-5_f64).exp())).abs() < 1e-12);
    let bound = BoundState {
        energy: -0.125,
        occupation: 0.3,
        residue: scalar((1.0 / 1.2).into()),
    };
    let p = nonequilibrium_density(
        &d,
        &leads,
        &[r],
        0,
        20,
        &[-0.1, 0.1],
        &[bound],
        SolveOptions::default(),
        IntegrationOptions::default(),
    )
    .unwrap();
    assert!((p.electron_count - 0.3).abs() < 1e-12);
}

#[test]
fn finite_temperature_density_agrees_with_direct_injection_and_reference_swap() {
    let (d, t, s) = level();
    let leads: [&dyn Lead; 2] = [&t, &s];
    let r = [
        Reservoir {
            chemical_potential: ev(0.05),
            temperature_kelvin: 300.0,
        },
        Reservoir {
            chemical_potential: ev(-0.05),
            temperature_kelvin: 300.0,
        },
    ];
    let panels = [ev(-1.0), ev(-0.05), 0.0, ev(0.05), ev(1.0)];
    let p = nonequilibrium_density(
        &d,
        &leads,
        &r,
        1,
        128,
        &panels,
        &[],
        exact(),
        IntegrationOptions::default(),
    )
    .unwrap();
    let q = nonequilibrium_density(
        &d,
        &leads,
        &r,
        0,
        128,
        &panels,
        &[],
        exact(),
        IntegrationOptions::default(),
    )
    .unwrap();
    let pi = std::f64::consts::PI;
    let half = ev(0.05);
    let reference = integrate(
        &[-pi / 2.0, -pi / 4.0, 0.0, pi / 4.0, pi / 2.0],
        IntegrationOptions::default(),
        |theta| {
            let e = half * theta.tan();
            let point = solve(&d, &leads, e, exact())?;
            let (lesser, _) = point.keldysh(e, &r)?;
            Ok(lesser.mapv(|v| v * Complex::new(0.0, -half / (theta.cos().powi(2) * 2.0 * pi))))
        },
    )
    .unwrap();
    close(&p.density, &reference.value, 2e-7);
    close(&p.density, &q.density, 2e-7);
}

#[test]
fn lead_overlap_changes_projected_spectral_sum() {
    let d = Device::new(scalar(0.0.into()), scalar(1.0.into()), 0.0).unwrap();
    let lead = LayeredLead::new(
        scalar(0.0.into()),
        scalar(1.0.into()),
        scalar((-1.0).into()),
        scalar(0.1.into()),
        scalar((-1.0).into()),
        scalar(0.1.into()),
        0.0,
        SurfaceOptions::default(),
    )
    .unwrap();
    let m = spectral_metric(&d, &[&lead, &lead]).unwrap();
    assert!((m[(0, 0)].re - 1.0 / (1.0 - 0.04_f64).sqrt()).abs() < 1e-12);
    let z = Complex::new(0.3, 1e6);
    let g = inverse(&(d.pencil(z) - lead.retarded(z).unwrap() * 2.0)).unwrap();
    close(&g.mapv(|v| z * v), &m, 1e-6);
}

#[test]
fn native_contact_projector_and_transport_are_basis_covariant() {
    let s = array![
        [Complex::new(1.2, 0.0), Complex::new(0.1, 0.05)],
        [Complex::new(0.1, -0.05), Complex::new(1.0, 0.0)]
    ];
    let h = array![
        [Complex::new(-0.1, 0.0), Complex::new(0.03, 0.02)],
        [Complex::new(0.03, -0.02), Complex::new(0.2, 0.0)]
    ];
    let d = Device::new(h.clone(), s.clone(), 0.0).unwrap();
    let l = WideBandLead::on_aos(&s, &[0], 0.1, 0.0).unwrap();
    let r = WideBandLead::on_aos(&s, &[1], 0.15, 0.0).unwrap();
    let b = array![
        [Complex::new(1.1, 0.0), Complex::new(0.1, 0.03)],
        [Complex::new(-0.02, 0.04), Complex::new(0.9, 0.0)]
    ];
    let dt = Device::new(
        adjoint(&b).dot(&h).dot(&b),
        adjoint(&b).dot(&s).dot(&b),
        0.0,
    )
    .unwrap();
    let transformed = |lead: &WideBandLead| {
        let sig = lead.retarded(Complex::new(0.0, 0.0)).unwrap();
        let gamma = (&sig - adjoint(&sig)).mapv(|v| v * Complex::new(0.0, 1.0));
        WideBandLead::new(Matrix::zeros((2, 2)), adjoint(&b).dot(&gamma).dot(&b)).unwrap()
    };
    let lt = transformed(&l);
    let rt = transformed(&r);
    let a = transmission(&d, &[&l, &r], 0.01, 0, 1, exact()).unwrap();
    let c = transmission(&dt, &[&lt, &rt], 0.01, 0, 1, exact()).unwrap();
    assert!((a - c).abs() < 1e-12);
    let p = solve(&d, &[&l, &r], 0.01, exact()).unwrap();
    let direct = trace(
        &p.broadenings[1]
            .dot(&p.green)
            .dot(&p.broadenings[0])
            .dot(&adjoint(&p.green)),
    )
    .re;
    assert!((direct - a).abs() < 1e-12);
}

#[test]
fn disconnected_fragments_transmit_zero_and_parallel_channels_sum() {
    let d = Device::new(Matrix::zeros((2, 2)), Matrix::eye(2), 0.0).unwrap();
    let l = WideBandLead::on_aos(d.overlap(), &[0], 0.1, 0.0).unwrap();
    let r = WideBandLead::on_aos(d.overlap(), &[1], 0.1, 0.0).unwrap();
    assert_eq!(
        transmission(&d, &[&l, &r], 0.0, 0, 1, exact()).unwrap(),
        0.0
    );
    let both = WideBandLead::on_aos(d.overlap(), &[0, 1], 0.1, 0.0).unwrap();
    assert!((transmission(&d, &[&both, &both], 0.0, 0, 1, exact()).unwrap() - 2.0).abs() < 1e-12);
}

#[test]
fn gaussian_plane_matches_normalized_ss_formula_and_orientation() {
    use super::vacuum::{bardeen_plane, GaussianPrimitive};
    let t = GaussianPrimitive::normalized(0.5, [0.0, 0.0, 2.0], [0, 0, 0]).unwrap();
    let s = GaussianPrimitive::normalized(0.5, [0.0, 0.0, -2.0], [0, 0, 0]).unwrap();
    let expected = -0.5 * std::f64::consts::PI * 4.0 * t.amplitude.powi(2) * (-4.0_f64).exp();
    let b = bardeen_plane(&[t], &[s], 0.0).unwrap();
    assert!((b - expected).abs() < 1e-14);
    assert!((b + bardeen_plane(&[s], &[t], 0.0).unwrap()).abs() < 1e-14);
}

#[test]
fn graphene_retarded_symmetry_and_high_energy_sum_rule() {
    let plus = graphene_onsite(Complex::new(ev(0.3), ev(0.04)), ev(-2.7), 0.0, 60).unwrap();
    let minus = graphene_onsite(Complex::new(ev(-0.3), ev(0.04)), ev(-2.7), 0.0, 60).unwrap();
    assert!(plus.im < 0.0);
    assert!((minus + plus.conj()).norm() < 1e-12);
    let z = Complex::new(0.0, 100.0);
    assert!((z * graphene_onsite(z, ev(-2.7), 0.0, 30).unwrap() - 1.0).norm() < 1e-5);
}

#[test]
fn invalid_metrics_contacts_panels_and_nonconvergence_are_errors() {
    assert!(Device::new(
        Matrix::eye(2),
        array![[1.0.into(), 2.0.into()], [2.0.into(), 1.0.into()]],
        0.0
    )
    .is_err());
    assert!(WideBandLead::new(scalar(0.0.into()), scalar((-0.1).into())).is_err());
    assert!(WideBandLead::on_aos(&Matrix::eye(2), &[0, 0], 0.1, 0.0).is_err());
    assert!(
        integrate(&[1.0, 0.0], IntegrationOptions::default(), |_| Ok(scalar(
            1.0.into()
        )))
        .is_err()
    );
    assert!(surface_green(
        &scalar(Complex::new(0.4, 1e-9)),
        &scalar(1.0.into()),
        &scalar(1.0.into()),
        SurfaceOptions {
            max_iterations: 1,
            ..SurfaceOptions::default()
        }
    )
    .is_err());
    let r = Reservoir {
        chemical_potential: 0.0,
        temperature_kelvin: 300.0,
    };
    assert_eq!(r.occupation(1e100).unwrap(), 0.0);
    assert_eq!(r.occupation(-1e100).unwrap(), 1.0);
}
