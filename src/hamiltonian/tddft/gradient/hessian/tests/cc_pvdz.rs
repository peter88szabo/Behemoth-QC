//! End-to-end convergence of every unprojected Hessian and permanent
//! dipole derivative. These tests are deliberately opt-in. One test runs
//! one analytical Hessian and 36 independent displaced-state calculations.
//! Use release mode and a single test thread so that each grid and BLAS
//! calculation stays within the requested memory and worker budget.

use super::*;

/// Asymmetric water in Angstrom, displaced by dx bohr on coordinate c.
/// Avoid point-group degeneracies and cancel the input parser's exact
/// length conversion when differentiating the wavefunction in atomic units.
fn displaced(c: usize, dx: f64) -> Molecule {
    let mut xyz = [
        [0., 0., 0.1173],
        [0.091, 0.77, -0.4692],
        [0., -0.7572, -0.4785],
    ];
    xyz[c / 3][c % 3] += dx * crate::utils::xyzparser::XYZ_BOHR_TO_ANGSTROM;
    let [o, h, k] = xyz;
    Molecule::new(&format!(
        "\
O {:.15} {:.15} {:.15}
H {:.15} {:.15} {:.15}
H {:.15} {:.15} {:.15}",
        o[0], o[1], o[2], h[0], h[1], h[2], k[0], k[1], k[2]
    ))
    .name("singlet_tau_cc_pvdz_water")
    .charge(0)
    .multi(1)
    .basis("cc-pvdz")
}

/// RKS plus the first adiabatic singlet excitation. Use both sides of
/// each coordinate and two step sizes. Compare *before* projection and
/// symmetrization so an antisymmetric force error remains visible.
/// The gradient reference also has to differentiate the total state energy.
fn convergence(spec: &str, mode: ExactResponseMode) -> Result<()> {
    let mut scf = settings();
    scf.grid.radial_points = 45;
    scf.grid.angular_points = 110;
    scf.max_memory_mb = 4096;
    let opts = ExactResponseOptions {
        response_mode: mode,
        number_of_roots: Some(3),
        gradient_response_tolerance: 1e-10,
        zvector_tolerance: 1e-10,
        max_memory_mb: 4096,
        ..ExactResponseOptions::default()
    };
    let a = restricted_kohn_sham_excited_state_hessian(
        &mut displaced(0, 0.),
        &scf,
        &opts,
        spec,
        0,
        true,
    )?;
    let dip = a.dipole_derivatives.as_ref().unwrap();
    // In bohr. Richardson extrapolation eliminates the central O(h^2)
    // term without relying on cancellation between Cartesian columns.
    // r²SCAN joins the two alpha branches at 2.5 through third
    // order only. On this grid, a 0.001 bohr displacement switches
    // branches at several sites. The smaller pair stays on the same
    // branches. This changes only the independent gradient reference.
    // For SCAN the exponential switch is smooth but varies rapidly.
    // Halving a 0.001-bohr step reduced the raw error by a factor of
    // four, yet left a measurable fourth-order dipole error after
    // extrapolation. Use the same short pair for both SCAN families.
    let h = if spec.contains("scan") { 1e-4 } else { 1e-3 };
    let mut h_err = [0.0_f64; 3];
    let mut d_err = [0.0_f64; 3];
    let mut grad_err = 0.0_f64;
    let mut translation = 0.0_f64;
    for c in 0..9 {
        let grad = |x| {
            restricted_kohn_sham_excited_state_gradient(
                &mut displaced(c, x),
                &scf,
                &opts,
                spec,
                "",
                0,
            )
        };
        let pp = grad(h)?;
        let mm = grad(-h)?;
        let p = grad(0.5 * h)?;
        let m = grad(-0.5 * h)?;
        let errors =
            |ref_value: f64, component: &dyn Fn(&RestrictedExcitedStateGradientResult) -> f64| {
                let coarse = (component(&pp) - component(&mm)) / (2. * h);
                let fine = (component(&p) - component(&m)) / h;
                [coarse, fine, (4. * fine - coarse) / 3.].map(|x| {
                    assert!(x.is_finite() && ref_value.is_finite());
                    (x - ref_value).abs()
                })
            };
        let ge = errors(a.gradient.total[c / 3][c % 3], &|g| {
            g.ground_state_energy + g.excitation_energy
        });
        grad_err = grad_err.max(ge[2]);
        for i in 0..9 {
            let e = errors(a.hessian[(i, c)], &|g| g.total[i / 3][i % 3]);
            for l in 0..3 {
                h_err[l] = h_err[l].max(e[l]);
            }
        }
        for i in 0..3 {
            let e = errors(dip[(c, i)], &|g| g.dipole.excited_state[i]);
            for l in 0..3 {
                d_err[l] = d_err[l].max(e[l]);
            }
            translation =
                translation.max((0..3).map(|j| a.hessian[(c, 3 * j + i)]).sum::<f64>().abs());
        }
    }
    eprintln!("cc-pVDZ {spec} {mode:?} h={h:.1e} H {h_err:?} dipole {d_err:?} grad {grad_err:.4e} translation {translation:.4e}");
    assert!(a.first_derivative_error < 1e-6 && a.reciprocity_error < 1e-10);
    assert!(grad_err < 1e-6 && translation < 1e-8);
    assert!(h_err[2] < 3e-7 && d_err[2] < 3e-7);
    Ok(())
}

/// Verify all 81 force constants and 27 dipole derivatives for mgga_x_m06_l+mgga_c_m06_l.
#[test]
#[ignore = "cc-pVDZ water at 36 displaced geometries, run with --release"]
fn all_columns_m06_l() -> Result<()> {
    convergence("mgga_x_m06_l+mgga_c_m06_l", ExactResponseMode::Coupled)
}

/// Verify all 81 force constants and 27 dipole derivatives for hyb_mgga_x_m06_2x+mgga_c_m06_2x.
#[test]
#[ignore = "cc-pVDZ water at 36 displaced geometries, run with --release"]
fn all_columns_m06_2x() -> Result<()> {
    convergence("hyb_mgga_x_m06_2x+mgga_c_m06_2x", ExactResponseMode::Tda)
}

/// Verify all 81 force constants and 27 dipole derivatives for hyb_mgga_x_m11+mgga_c_m11.
#[test]
#[ignore = "cc-pVDZ water at 36 displaced geometries, run with --release"]
fn all_columns_m11() -> Result<()> {
    convergence("hyb_mgga_x_m11+mgga_c_m11", ExactResponseMode::Coupled)
}

/// Verify all 81 force constants and 27 dipole derivatives for hyb_mgga_xc_tpssh.
#[test]
#[ignore = "cc-pVDZ water at 36 displaced geometries, run with --release"]
fn all_columns_tpssh() -> Result<()> {
    convergence("hyb_mgga_xc_tpssh", ExactResponseMode::Coupled)
}

/// Verify all 81 force constants and 27 dipole derivatives for mgga_x_r2scan+mgga_c_r2scan.
#[test]
#[ignore = "cc-pVDZ water at 36 displaced geometries, run with --release"]
fn all_columns_r2scan() -> Result<()> {
    convergence("mgga_x_r2scan+mgga_c_r2scan", ExactResponseMode::Coupled)
}

/// Verify all 81 force constants and 27 dipole derivatives for hyb_mgga_xc_r2scan0.
#[test]
#[ignore = "cc-pVDZ water at 36 displaced geometries, run with --release"]
fn all_columns_r2scan0() -> Result<()> {
    convergence("hyb_mgga_xc_r2scan0", ExactResponseMode::Tda)
}

/// Verify all 81 force constants and 27 dipole derivatives for mgga_x_scan+mgga_c_scan.
#[test]
#[ignore = "cc-pVDZ water at 36 displaced geometries, run with --release"]
fn all_columns_scan() -> Result<()> {
    convergence("mgga_x_scan+mgga_c_scan", ExactResponseMode::Tda)
}
