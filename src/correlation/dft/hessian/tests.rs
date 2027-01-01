//! Molecular checks on an asymmetric, fixed-topology grid. Displace
//! *all* nuclei, differentiate every Cartesian gradient and dipole
//! component, and compare before any translational/rotational projection.

use super::super::{DftTwoElectronMode, GridPruning, MolecularGridOptions, RksOptions};
use super::{check_libxc_hessian_model, driver, KsHessianResult};
use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfInitialGuess};
use crate::integrals::range_separated::CoulombKernel;
use crate::molecule::Molecule;
use crate::properties::dipolemoment::ab_initio_dipole_moment;
use anyhow::Result;
use ndarray::Array2;

const PBE: &str = "gga_x_pbe+gga_c_pbe";
const BLYP: &str = "gga_x_b88+gga_c_lyp";
const PBE0: &str = "hyb_gga_xc_pbeh";
const B3LYP: &str = "hyb_gga_xc_b3lyp";
const R2SCAN: &str = "mgga_x_r2scan+mgga_c_r2scan";
const SVWN: &str = "lda_x+lda_c_vwn";
const CAM: &str = "hyb_gga_xc_cam_b3lyp";
const LC_WPBE: &str = "hyb_gga_xc_lc_wpbe";
const HSE06: &str = "hyb_gga_xc_hse06";
const WB97X: &str = "hyb_gga_xc_wb97x";
const WB97XV: &str = "hyb_gga_xc_wb97x_v";
const WB97MV: &str = "hyb_mgga_xc_wb97m_v";
const M06_2X: &str = "hyb_mgga_x_m06_2x+mgga_c_m06_2x";
const TPSS: &str = "mgga_x_tpss+mgga_c_tpss";
const TPSSH: &str = "hyb_mgga_xc_tpssh";
const M11: &str = "hyb_mgga_x_m11+mgga_c_m11";
const MN12_SX: &str = "hyb_mgga_x_mn12_sx+mgga_c_mn12_sx";
const WR2SCAN: &str = "hyb_mgga_x_wr2scan+mgga_c_r2scan";
const LC_TMLYP: &str = "hyb_mgga_xc_lc_tmlyp";

/// Differentiate gradients of the same RI-JK Hamiltonian. This exercises
/// pure and hybrid, restricted and unrestricted response including the
/// occupied-projector terms in the exchange fit.
#[test]
fn rijk_cpks_displaced_gradients() -> Result<()> {
    for (open, spec) in [
        (false, R2SCAN),
        (false, PBE0),
        (false, SVWN),
        (false, TPSSH),
        (true, PBE),
        (true, TPSSH),
    ] {
        let mut o = options();
        o.two_electron_mode = DftTwoElectronMode::Rijk(Default::default());
        o.initial_guess = RhfInitialGuess::SuperpositionAtomicDensity;
        o.orbital_gradient_tolerance = 1e-11;
        o.density_tolerance = 1e-11;
        let mut m = molecule(open, "sto-3g");
        let h = if open {
            m.density_functional_unrestricted_libxc_hessian(&o, spec)?
        } else {
            m.density_functional_closed_shell_libxc_hessian(&o, spec)?
        };
        let u = [0.35, -0.23, 0.42, 0.11, 0.32, -0.19, -0.44, 0.28, -0.47];
        let ([dh, dd, de], _) = errors(
            &h,
            open,
            spec,
            &o,
            &m,
            &u,
            &[(5e-4, 4. / 3.), (1e-3, -1. / 3.)],
        )?;
        eprintln!("RI-JK open={open} {spec}: Hessian {dh:e}, dipole {dd:e}, energy {de:e}");
        assert!(h.translation_residual < 1e-8 && h.maximum_residual < 1e-9);
        assert!(dh < 3e-6 && dd < 3e-6 && de < 2e-5);
    }
    Ok(())
}

/// In the separated fit a new radial metric enters both explicit and
/// response terms. Verify pure short range, pure long range, mixed CAM,
/// tau and nonlocal terms in both spin conventions. Separately compare
/// the first derivative with SCF energies, so a shared error in the
/// derivative recurrence cannot pass a gradient-difference test alone.
#[test]
fn separated_rijk_cpks_displaced_gradients() -> Result<()> {
    let mut o = options();
    o.two_electron_mode = DftTwoElectronMode::Rijk(Default::default());
    o.initial_guess = RhfInitialGuess::SuperpositionAtomicDensity;
    o.orbital_gradient_tolerance = 1e-11;
    o.density_tolerance = 1e-11;
    o.nonlocal.grid.radial_points = 12;
    o.nonlocal.grid.angular_points = 14;
    let u = [0.35, -0.23, 0.42, 0.11, 0.32, -0.19, -0.44, 0.28, -0.47];
    for (open, spec) in [
        (false, HSE06),
        (true, CAM),
        (false, LC_WPBE),
        (true, MN12_SX),
        (false, M11),
        (true, WR2SCAN),
        (false, WB97MV),
        (true, WB97XV),
        (true, HSE06),
        (true, LC_WPBE),
        (false, CAM),
        (false, WR2SCAN),
        (true, M11),
    ] {
        // Check the *same* smooth piece of the discrete screened-PBE
        // functional at all five geometries. The wider stencil on 16 x 38
        // crosses a branch even with conventional four-centre exchange.
        // The small long-range metric eigenvalues in LC-wPBE also amplify
        // roundoff in gradient differences at very small steps.
        let step = match spec {
            HSE06 => 0.0005,
            LC_WPBE => 0.001,
            _ => 0.004,
        };
        (o.grid.radial_points, o.grid.angular_points) = match spec {
            HSE06 | LC_WPBE => (20, 50),
            _ => (16, 38),
        };
        let mut m = molecule(open, "sto-3g");
        let (g, h, iterative) = if open {
            let d = m.density_functional_unrestricted_libxc_gradient(&o, spec)?;
            let a = driver::unrestricted(&mut m, &o, spec, &d.uks, false)?;
            let b = driver::unrestricted(&mut m, &o, spec, &d.uks, true)?;
            (d.gradient, a, b)
        } else {
            let d = m.density_functional_closed_shell_libxc_gradient(&o, spec)?;
            let a = driver::restricted(&mut m, &o, spec, &d.rks, false)?;
            let b = driver::restricted(&mut m, &o, spec, &d.rks, true)?;
            (d.gradient, a, b)
        };
        assert_ne!(h.solver, iterative.solver);
        assert!((&h.hessian - &iterative.hessian)
            .iter()
            .all(|v| v.abs() < 1e-8));
        assert!((&h.dipole_derivatives - &iterative.dipole_derivatives)
            .iter()
            .all(|v| v.abs() < 1e-8));
        let g0 = g.iter().flatten().zip(u).map(|(x, y)| x * y).sum::<f64>();
        let steps = [(step, 4. / 3.), (2. * step, -1. / 3.)];
        let ([dh, dd, de], slope) = errors(&h, open, spec, &o, &m, &u, &steps)?;
        let dg = slope - g0;
        eprintln!("separated RI-JK open={open} {spec}: gradient {dg:e}, Hessian {dh:e}, dipole {dd:e}, energy {de:e}");
        assert!(h.translation_residual < 1e-8 && h.maximum_residual < 1e-9);
        assert!(dg.abs() < 5e-8 && dh < 1e-7 && dd < 1e-7 && de < 2e-5);
    }
    Ok(())
}

/// Geometry-only corrections change only the explicit block. Exercise
/// named hybrid recipes that switch off VV10 and an independent refitted
/// PBEh-3c kernel through the normal SCF and gradient entry points.
#[test]
fn composite_cpks_displaced_gradients() -> Result<()> {
    use crate::dispersion::{dft_d3::D3Config, dft_d4::D4Config, gcp::GcpConfig};
    for (open, spec) in [
        (false, "wb97x-d"),
        (true, "wb97x-d3"),
        (false, "wb97x-d3bj"),
        (true, "wb97x-d4"),
        (true, "wb97m-d3bj"),
        (false, "wb97m-d4"),
        (false, "PBEh-3c"),
        (true, "PBEh-3c"),
        (false, R2SCAN),
        (true, PBE0),
    ] {
        let mut o = options();
        o.initial_guess = RhfInitialGuess::SuperpositionAtomicDensity;
        o.orbital_gradient_tolerance = 1e-11;
        o.density_tolerance = 1e-11;
        // A small common basis isolates the Hamiltonian terms. Input
        // tests exercise the published basis of each complete composite.
        if spec == "PBEh-3c" {
            o.molecular_corrections.d3 = Some(D3Config::d3_bj("pbeh3c").with_three_body(true));
            o.molecular_corrections.gcp = Some(GcpConfig::new("pbeh3c", ""));
        } else if spec == R2SCAN || spec == PBE0 {
            o.two_electron_mode = DftTwoElectronMode::Rijk(Default::default());
            o.molecular_corrections.d4 = Some(D4Config::new("pbe0").with_three_body(true));
        }
        let mut m = molecule(open, "sto-3g");
        let h = if open {
            m.density_functional_unrestricted_libxc_hessian(&o, spec)?
        } else {
            m.density_functional_closed_shell_libxc_hessian(&o, spec)?
        };
        let u = [0.35, -0.23, 0.42, 0.11, 0.32, -0.19, -0.44, 0.28, -0.47];
        let ([dh, dd, de], _) = errors(
            &h,
            open,
            spec,
            &o,
            &m,
            &u,
            &[(5e-4, 4. / 3.), (1e-3, -1. / 3.)],
        )?;
        eprintln!("corrected open={open} {spec}: Hessian {dh:e}, dipole {dd:e}, energy {de:e}");
        assert!(h.translation_residual < 1e-8 && h.maximum_residual < 1e-9);
        assert!(dh < 3e-6 && dd < 3e-6 && de < 2e-5);
    }
    Ok(())
}

/// Reject a saved SCF result if the caller changes any post-SCF term,
/// even if both calls select the same functional and basis.
#[test]
fn saved_corrections_must_match() -> Result<()> {
    use crate::dispersion::dft_d3::D3Config;
    let mut o = options();
    o.molecular_corrections.d3 = Some(D3Config::d3_bj("pbe"));
    let mut r = molecule(false, "sto-3g");
    let mut u = molecule(true, "sto-3g");
    let sr = r.density_functional_closed_shell_libxc(&o, PBE)?;
    let su = u.density_functional_unrestricted_libxc(&o, PBE)?;
    let mut result = r.density_functional_closed_shell_libxc_hessian_from_result(&o, PBE, &sr)?;
    let before = result.hessian.clone();
    assert!(result
        .add_molecular_correction_curvature(&r, &o.molecular_corrections, &sr.molecular_corrections)
        .is_err());
    assert_eq!(before, result.hessian);
    assert_eq!(result.hessian, result.hessian.t());
    o.molecular_corrections.d3.as_mut().unwrap().three_body = true;
    assert!(r
        .density_functional_closed_shell_libxc_hessian_from_result(&o, PBE, &sr)
        .is_err());
    assert!(u
        .density_functional_unrestricted_libxc_hessian_from_result(&o, PBE, &su)
        .is_err());
    Ok(())
}

/// Non-axis-aligned water or amidogen with non-equivalent bonds.
fn molecule(open: bool, basis: &str) -> Molecule {
    let (heavy, multi) = if open { ("N", 2) } else { ("O", 1) };
    Molecule::new(&format!(
        "3
bent
{heavy} 0.02 -0.02 0.04
H 0.76 -0.11 0.57
H -0.83 0.04 0.60
"
    ))
    .multi(multi)
    .basis(basis)
}

/// The small grid is deliberately sensitive to point and partition
/// derivatives. These tests check derivatives of the discrete energy,
/// independent of convergence to a complete quadrature.
fn options() -> RksOptions {
    RksOptions {
        energy_tolerance: 1e-12,
        density_tolerance: 1e-10,
        orbital_gradient_tolerance: 1e-10,
        initial_guess: RhfInitialGuess::CoreHamiltonian,
        max_iterations: 180,
        verbosity: 0,
        grid_response: true,
        eri_screening_tolerance: 0.,
        max_memory_mb: 1024,
        uks_mgga_preliminary_grid: false,
        grid: MolecularGridOptions {
            radial_points: 16,
            angular_points: 38,
            weight_cutoff: 0.,
            pruning: GridPruning::None,
            ..MolecularGridOptions::default()
        },
        ..RksOptions::default()
    }
}

/// Each geometry has a new SCF solution. The gradient and dipole are
/// the pre-existing AO derivative and property implementations.
fn displaced(
    open: bool,
    spec: &str,
    o: &RksOptions,
    mut m: Molecule,
    direction: &[f64],
    delta: f64,
) -> Result<(Vec<[f64; 3]>, [f64; 3], f64)> {
    for (x, &v) in direction.iter().enumerate() {
        m.atom[x / 3].coord[x % 3] += delta * v;
        m.xyz[x / 3][x % 3] += delta * v;
    }
    let (g, p, e) = if open {
        let d = if spec == "PBEh-3c" {
            m.density_functional_unrestricted_pbeh_3c_gradient(o)?
        } else {
            m.density_functional_unrestricted_libxc_gradient(o, spec)?
        };
        (d.gradient, d.uks.density, d.uks.total_energy)
    } else {
        let d = if spec == "PBEh-3c" {
            m.density_functional_closed_shell_pbeh_3c_gradient(o)?
        } else {
            m.density_functional_closed_shell_libxc_gradient(o, spec)?
        };
        (d.gradient, d.rks.density, d.rks.total_energy)
    };
    let dipole =
        ab_initio_dipole_moment(&mut m, o.basis_representation, &p, &Array2::zeros(p.dim()))?;
    Ok((g, dipole.mu_total, e))
}

/// Return the largest error in the nuclear and dipole directional
/// derivatives. A separate energy curvature catches a common sign error
/// that could otherwise be shared with the gradient implementation.
/// Also return the directional energy slope in Eh/bohr, so testing the
/// gradient itself costs no extra displaced SCF evaluations.
/// Each (step in bohr, coefficient) acts on a centred difference. Taking
/// (h,4/3), (2h,-1/3) cancels the leading O(h²) truncation error.
fn errors(
    h: &KsHessianResult,
    open: bool,
    spec: &str,
    o: &RksOptions,
    m: &Molecule,
    u: &[f64],
    stencil: &[(f64, f64)],
) -> Result<([f64; 3], f64)> {
    let mut force_fd = vec![0.; u.len()];
    let mut dipole_fd = [0.; 3];
    let mut slope = 0.;
    let mut curvature = 0.;
    for &(step, w) in stencil {
        let (gp, dp, ep) = displaced(open, spec, o, m.clone(), u, step)?;
        let (gm, dm, em) = displaced(open, spec, o, m.clone(), u, -step)?;
        for (y, fd) in force_fd.iter_mut().enumerate() {
            *fd += w * (gp[y / 3][y % 3] - gm[y / 3][y % 3]) / (2. * step);
        }
        for k in 0..3 {
            dipole_fd[k] += w * (dp[k] - dm[k]) / (2. * step);
        }
        slope += w * (ep - em) / (2. * step);
        curvature += w * (ep + em - 2. * h.total_energy) / (step * step);
    }
    let mut dh = 0_f64;
    let mut dd = 0_f64;
    let mut energy = 0.;
    for (y, &fd) in force_fd.iter().enumerate() {
        let exact = (0..u.len()).map(|x| h.hessian[(x, y)] * u[x]).sum::<f64>();
        dh = dh.max((exact - fd).abs());
        energy += u[y] * exact;
    }
    for (k, &fd) in dipole_fd.iter().enumerate() {
        let exact = (0..u.len())
            .map(|x| h.dipole_derivatives[(x, k)] * u[x])
            .sum::<f64>();
        dd = dd.max((exact - fd).abs());
    }
    Ok(([dh, dd, (energy - curvature).abs()], slope))
}

/// Test every component for the principal restricted and unrestricted
/// cases. Directional tests provide additional functional coverage.
fn check(open: bool, spec: &str, all: bool) -> Result<()> {
    let mut o = options();
    // At h=1e-4 the dipole quotient amplifies a last-iteration
    // SCF error by 10^4. Tighten this check independently of the
    // production convergence settings (see gga_response_step_study).
    o.orbital_gradient_tolerance = 1e-12;
    o.density_tolerance = 1e-12;
    // The bare core guess can converge to a higher NH2 determinant or
    // switch configurations in the displaced hybrids. The atomic guess
    // recovers the lower branch on the whole nine-axis stencil.
    if spec.contains("mgga") || [CAM, LC_WPBE, HSE06, WB97X, WB97XV].contains(&spec) {
        o.initial_guess = RhfInitialGuess::SuperpositionAtomicDensity;
    }
    // Keep an independent unpruned quadrature for VV10. The deliberately
    // small regression grid tests derivatives of the discretized model.
    o.nonlocal.grid.radial_points = 14;
    o.nonlocal.grid.angular_points = 26;
    // The screened PBE energy stencil is sensitive to the grid here.
    // On 20 x 50 both spin cases agree at two displacement sizes.
    if spec == HSE06 {
        o.grid.radial_points = 20;
        o.grid.angular_points = 50;
    }
    let mut m = molecule(open, "sto-3g");
    let h = if open {
        m.density_functional_unrestricted_libxc_hessian(&o, spec)?
    } else {
        m.density_functional_closed_shell_libxc_hessian(&o, spec)?
    };
    assert!(h.maximum_residual < 1e-9);
    assert!(
        h.translation_residual < 2e-8,
        "translation residual {:e}",
        h.translation_residual
    );
    let mut maximum = [0_f64; 3];
    for axis in 0..if all { 9 } else { 1 } {
        let mut u = [0.; 9];
        if all {
            u[axis] = 1.;
        } else {
            u = [0.1, -0.3, 0.2, 0.4, -0.2, 0.3, -0.1, 0.2, 0.15];
        }
        // A 2e-4 bohr energy second difference amplifies even 1e-12 Eh
        // roundoff in the screened PBE exchange by 2.5e-5 Eh/bohr².
        // Use a wider fourth-order stencil for HSE06 to keep the energy
        // check independent and retain the same acceptance thresholds.
        let stencil: &[(f64, f64)] = if spec == HSE06 {
            &[(5e-4, 4. / 3.), (1e-3, -1. / 3.)]
        } else {
            &[(2e-4, 1.)]
        };
        let (err, _) = errors(&h, open, spec, &o, &m, &u, stencil)?;
        for (x, e) in maximum.iter_mut().zip(err) {
            *x = x.max(e);
        }
    }
    eprintln!("{spec} UKS={open} all={all} max Hessian {:e}, dipole {:e}, energy curvature {:e}, CPKS {:e}, translation {:e}",
        maximum[0],maximum[1],maximum[2],h.maximum_residual,h.translation_residual);
    assert!(maximum[0] < 3e-7 && maximum[1] < 3e-7 && maximum[2] < 2e-5);
    Ok(())
}

#[test]
fn rks_pbe_water_all_displacements() -> Result<()> {
    check(false, PBE, true)
}

/// Differentiate every gradient component and the dipole independently
/// for a GGA and a τ-meta-GGA with separate moving VV10 grids.
#[test]
fn vv10_all_displacements() -> Result<()> {
    for spec in [WB97MV, WB97XV] {
        for open in [false, true] {
            check(open, spec, true)?;
        }
    }
    Ok(())
}

/// A saved VV10 solution is tied to both quadratures. Altering the NLC
/// grid must fail even when the ordinary semilocal grid is identical.
#[test]
fn saved_vv10_grid_is_part_of_the_scf_reference() -> Result<()> {
    let mut o = options();
    o.nonlocal.grid.radial_points = 12;
    o.nonlocal.grid.angular_points = 26;
    let mut r = molecule(false, "sto-3g");
    let mut u = molecule(true, "sto-3g");
    let closed = r.density_functional_closed_shell_libxc(&o, WB97MV)?;
    let open = u.density_functional_unrestricted_libxc(&o, WB97XV)?;
    assert!(
        closed.nonlocal_correlation_energy.abs() > 1e-8
            && open.nonlocal_correlation_energy.abs() > 1e-8
    );
    o.nonlocal.grid.angular_points = 38;
    for attempt in [
        driver::restricted(&mut r, &o, WB97MV, &closed, false),
        driver::unrestricted(&mut u, &o, WB97XV, &open, false),
    ] {
        let err = attempt.err().expect("changed nonlocal grid accepted");
        assert!(err.to_string().contains("VV10"), "{err}");
    }
    o.nonlocal.enabled = false;
    assert!(check_libxc_hessian_model(&r, &o, "wb97m-v").is_err());
    assert!(check_libxc_hessian_model(&u, &o, "wb97x-v").is_err());
    Ok(())
}

/// Exercise the kinetic-density gradient and Hessian terms on unrelated
/// LibXC families, including all mixed spin derivatives for amidogen.
#[test]
fn pure_meta_gga_all_displacements() -> Result<()> {
    for spec in [R2SCAN, TPSS] {
        for open in [false, true] {
            check(open, spec, true)?;
        }
    }
    Ok(())
}

/// A complete hybrid and a separately assembled exchange-correlation pair
/// exercise distinct LibXC interfaces and exact-exchange coefficients.
#[test]
fn global_hybrid_meta_gga_all_displacements() -> Result<()> {
    for spec in [TPSSH, M06_2X] {
        for open in [false, true] {
            check(open, spec, true)?;
        }
    }
    Ok(())
}

/// Mixed, short-range and long-range-only exact exchange combined with
/// the kinetic-energy density. Exercise both component assembly orders.
#[test]
fn separated_meta_gga_all_displacements() -> Result<()> {
    for spec in [
        M11,
        "hyb_mgga_x_revm11+mgga_c_revm11",
        MN12_SX,
        "hyb_mgga_x_m06_sx+mgga_c_m06_sx",
        WR2SCAN,
        LC_TMLYP,
    ] {
        for open in [false, true] {
            check(open, spec, true)?;
        }
    }
    Ok(())
}

/// An exchange component must never fall back to a global hybrid by
/// retaining only the short-range coefficient. Compare the actual
/// kernels used by the SCF with LibXC's fixed CAM parameters in bohr⁻¹.
#[test]
fn separated_meta_gga_kernels_and_reversed_pairs() -> Result<()> {
    let mut m = molecule(false, "sto-3g");
    let o = options();
    for (spec, omega, sr, lr) in [
        ("m11", 0.25, 0.428, 1.0),
        ("mgga_c_m11+hyb_mgga_x_m11", 0.25, 0.428, 1.0),
        ("revm11", 0.4, 0.225, 1.0),
        ("ωr2scan", 0.3, 0., 1.),
    ] {
        let scf = m.density_functional_closed_shell_libxc(&o, spec)?;
        assert!(scf.converged);
        let Some(CoulombKernel::Separated {
            omega: w,
            short_range: a,
            long_range: b,
        }) = scf.range_separation
        else {
            panic!("missing separated operator for {spec}")
        };
        assert!((w - omega).abs().max((a - sr).abs()).max((b - lr).abs()) < 1e-12);
        let h = m.density_functional_closed_shell_libxc_hessian_from_result(&o, spec, &scf)?;
        assert_eq!(h.total_energy, scf.total_energy);
        assert!(h.maximum_residual < 1e-9);
    }
    Ok(())
}

/// Mixed, long-range-only and short-range-only HF exchange probe three
/// independent limits of the weighted ERI recurrence. In every case the
/// Coulomb integral and its derivatives must remain full range.
#[test]
fn restricted_range_separated_all_displacements() -> Result<()> {
    for spec in [CAM, LC_WPBE, HSE06, WB97X] {
        check(false, spec, true)?;
    }
    Ok(())
}

/// Both independent spin densities enter J. Only equal spins exchange
/// through the erf/erfc operator. Compare nine independent perturbations.
#[test]
fn unrestricted_range_separated_all_displacements() -> Result<()> {
    for spec in [CAM, LC_WPBE, HSE06, WB97X] {
        check(true, spec, true)?;
    }
    Ok(())
}

/// Verify all nine Cartesian perturbations, including the same-spin
/// exchange response at two different nonzero HF fractions.
#[test]
fn global_hybrids_all_displacements() -> Result<()> {
    for spec in [PBE0, B3LYP] {
        for open in [false, true] {
            check(open, spec, true)?;
        }
    }
    Ok(())
}

/// Edge occupations: no rotations for a one-function He atom, and no
/// occupied beta orbital for H2+. Moving the entire ion by one bohr
/// changes its fixed-origin dipole by one atomic unit along that axis.
#[test]
fn empty_sectors_and_charged_dipole() -> Result<()> {
    let o = options();
    let mut he = Molecule::new(
        "1
helium
He 0 0 0
",
    )
    .basis("sto-3g");
    let r = he.density_functional_closed_shell_libxc_hessian(&o, PBE)?;
    assert_eq!(r.rotations, 0);
    assert!(r
        .hessian
        .iter()
        .chain(&r.dipole_derivatives)
        .all(|x| x.abs() < 1e-11));
    let mut ion = Molecule::new(
        "2
ion
H 0 0 0
H 0.2 0.1 1.0
",
    )
    .basis("sto-3g")
    .charge(1)
    .multi(2);
    let u = ion.density_functional_unrestricted_libxc_hessian(&o, PBE)?;
    assert!(u.translation_residual < 1e-10);
    for a in 0..3 {
        for b in 0..3 {
            let q = u.dipole_derivatives[(a, b)] + u.dipole_derivatives[(a + 3, b)];
            assert!((q - if a == b { 1. } else { 0. }).abs() < 1e-9);
        }
    }
    Ok(())
}

/// A second pure GGA with a different exchange and correlation pair.
/// Use a denser grid than the all-coordinate PBE test.
#[test]
fn blyp_curvature() -> Result<()> {
    let mut o = options();
    o.orbital_gradient_tolerance = 1e-12;
    o.density_tolerance = 1e-12;
    o.grid.radial_points = 24;
    o.grid.angular_points = 86;
    let spec = BLYP;
    for open in [false, true] {
        let mut m = molecule(open, "sto-3g");
        let h = if open {
            m.density_functional_unrestricted_libxc_hessian(&o, spec)?
        } else {
            m.density_functional_closed_shell_libxc_hessian(&o, spec)?
        };
        let u = [0.1, -0.3, 0.2, 0.4, -0.2, 0.3, -0.1, 0.2, 0.15];
        // Richardson extrapolation cancels the leading step error while
        // retaining a well-resolved second difference of the energy.
        let (err, _) = errors(
            &h,
            open,
            spec,
            &o,
            &m,
            &u,
            &[(5e-4, 4. / 3.), (1e-3, -1. / 3.)],
        )?;
        eprintln!(
            "BLYP UKS={open} Hessian {:e}, dipole {:e}, curvature {:e}",
            err[0], err[1], err[2]
        );
        assert!(err[0] < 1e-7 && err[1] < 1e-7 && err[2] < 4e-6);
    }
    Ok(())
}
/// Full moving-grid force and dipole differences from independent PySCF
/// calculations. Use the same physical grid, including the radial scale,
/// angular rule and equal-size partition. Coordinates are stored in bohr.
fn external(case: &str) -> Result<()> {
    let data: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../validation/dft_hessian/dft_reference.json"
    ))?;
    let reference = &data[case];
    let open = reference["spin"].as_u64().unwrap() == 1;
    let spec = reference["spec"].as_str().unwrap();
    let mut m = molecule(open, data["basis"].as_str().unwrap());
    let coordinates: Vec<[f64; 3]> = serde_json::from_value(data["coords"].clone())?;
    for (a, pos) in coordinates.into_iter().enumerate() {
        m.xyz[a] = pos;
        m.atom[a].coord = pos;
    }
    let mut o = options();
    o.basis_representation = RhfBasisRepresentation::Spherical;
    // For NH2 with full long-range exchange the bare core guess can
    // converge to a higher stationary UKS determinant. Start from the
    // neutral atoms and check the absolute energy before comparing response.
    if open && spec == LC_WPBE {
        o.initial_guess = RhfInitialGuess::SuperpositionAtomicDensity;
    }
    let grid = reference.get("grid").unwrap_or(&data["grid"]);
    o.grid.radial_points = grid[0].as_u64().unwrap() as usize;
    o.grid.angular_points = grid[1].as_u64().unwrap() as usize;
    o.grid.radius_adjustment = super::super::BeckeRadiusAdjustment::None;
    let (h, kernel) = if open {
        let scf = m.density_functional_unrestricted_libxc(&o, spec)?;
        (
            m.density_functional_unrestricted_libxc_hessian_from_result(&o, spec, &scf)?,
            scf.range_separation,
        )
    } else {
        let scf = m.density_functional_closed_shell_libxc(&o, spec)?;
        (
            m.density_functional_closed_shell_libxc_hessian_from_result(&o, spec, &scf)?,
            scf.range_separation,
        )
    };
    // The full kernel is independently extracted from PySCF. Check
    // parameters before interpreting any energy or derivative differences.
    if let Some(expected) = reference.get("exchange") {
        let Some(CoulombKernel::Separated {
            omega,
            short_range,
            long_range,
        }) = kernel
        else {
            panic!("missing range-separated exchange for {case}")
        };
        for (field, value) in [
            ("omega", omega),
            ("short_range", short_range),
            ("long_range", long_range),
        ] {
            assert!(
                (value - expected[field].as_f64().unwrap()).abs() < 1e-12,
                "{case} {field}"
            );
        }
    } else {
        assert!(kernel.is_none(), "unexpected range separation for {case}");
    }
    let de = (h.total_energy - reference["energy"].as_f64().unwrap()).abs();
    let compare = |a: &Array2<f64>, field: &str| {
        a.indexed_iter()
            .map(|((i, j), x)| (x - reference[field][i][j].as_f64().unwrap()).abs())
            .fold(0., f64::max)
    };
    let dh = compare(&h.hessian, "hessian");
    let dd = compare(&h.dipole_derivatives, "dipole");
    eprintln!("{case} cc-pVDZ PySCF energy {de:e}, Hessian {dh:e}, dipole {dd:e}, CPKS {:e}, translations {:e}",h.maximum_residual,h.translation_residual);
    assert!(
        de < 5e-8
            && dh < 5e-7
            && dd < 5e-7
            && h.maximum_residual < 1e-9
            && h.translation_residual < 2e-8
    );
    Ok(())
}
#[test]
fn pyscf_water_pbe_cc_pvdz() -> Result<()> {
    external("water_pbe")
}
#[test]
fn pyscf_amidogen_pbe_cc_pvdz() -> Result<()> {
    external("amidogen_pbe")
}
#[test]
fn pyscf_water_svwn_cc_pvdz() -> Result<()> {
    external("water_svwn")
}
#[test]
fn pyscf_amidogen_svwn_cc_pvdz() -> Result<()> {
    external("amidogen_svwn")
}
#[test]
fn pyscf_water_pbe0_cc_pvdz() -> Result<()> {
    external("water_pbe0")
}
#[test]
fn pyscf_amidogen_pbe0_cc_pvdz() -> Result<()> {
    external("amidogen_pbe0")
}
#[test]
fn pyscf_water_b3lyp_cc_pvdz() -> Result<()> {
    external("water_b3lyp")
}
#[test]
fn pyscf_amidogen_b3lyp_cc_pvdz() -> Result<()> {
    external("amidogen_b3lyp")
}
#[test]
fn pyscf_water_cam_b3lyp_cc_pvdz() -> Result<()> {
    external("water_cam_b3lyp")
}
#[test]
fn pyscf_amidogen_cam_b3lyp_cc_pvdz() -> Result<()> {
    external("amidogen_cam_b3lyp")
}
#[test]
fn pyscf_water_lc_wpbe_cc_pvdz() -> Result<()> {
    external("water_lc_wpbe")
}
#[test]
fn pyscf_amidogen_lc_wpbe_cc_pvdz() -> Result<()> {
    external("amidogen_lc_wpbe")
}
#[test]
fn pyscf_water_hse06_cc_pvdz() -> Result<()> {
    external("water_hse06")
}
#[test]
fn pyscf_amidogen_hse06_cc_pvdz() -> Result<()> {
    external("amidogen_hse06")
}
#[test]
fn pyscf_water_wb97x_cc_pvdz() -> Result<()> {
    external("water_wb97x")
}
#[test]
fn pyscf_amidogen_wb97x_cc_pvdz() -> Result<()> {
    external("amidogen_wb97x")
}
/// Convergence study to separate a noisy SCF difference quotient from
/// a systematic error in the GGA response.
#[test]
#[ignore = "extended SCF and difference-step study"]
fn gga_response_step_study() -> Result<()> {
    step_study(PBE, options())
}

/// Check second-order convergence of BLYP dipole differences on the
/// same quadrature as the fourth-order derivative regression.
#[test]
#[ignore = "extended SCF and difference-step study"]
fn blyp_step_study() -> Result<()> {
    let mut o = options();
    o.grid.radial_points = 24;
    o.grid.angular_points = 86;
    step_study(BLYP, o)
}

/// Compare both spin cases at fixed quadrature with the same displacements
/// and two independent SCF tolerances. The input step is in bohr.
fn step_study(spec: &str, mut o: RksOptions) -> Result<()> {
    let u = [0.1, -0.3, 0.2, 0.4, -0.2, 0.3, -0.1, 0.2, 0.15];
    for open in [true, false] {
        let mut m = molecule(open, "sto-3g");
        for tolerance in [1e-12, 1e-10] {
            o.orbital_gradient_tolerance = tolerance;
            o.density_tolerance = tolerance;
            let h = if open {
                m.density_functional_unrestricted_libxc_hessian(&o, spec)?
            } else {
                m.density_functional_closed_shell_libxc_hessian(&o, spec)?
            };
            for step in [2e-3, 1e-3, 5e-4, 2e-4, 1e-4, 5e-5] {
                let (err, _) = errors(&h, open, spec, &o, &m, &u, &[(step, 1.)])?;
                eprintln!("UKS {open} tol={tolerance:e} stationarity={:e} h={step:e} Hessian {:e}, dipole {:e}, energy {:e}",h.stationarity,err[0],err[1],err[2]);
            }
        }
    }
    Ok(())
}
#[test]
fn uks_pbe_amidogen_all_displacements() -> Result<()> {
    check(true, PBE, true)
}
#[test]
fn lda_both_spin_cases() -> Result<()> {
    for open in [false, true] {
        check(open, SVWN, false)?;
    }
    Ok(())
}

/// Check the family and the complete electronic model after resolving
/// named aliases. A separated GGA kernel can be used only when there
/// are no missing nonlocal, fitted, or additive derivatives.
#[test]
fn eligible_semilocal_and_hybrid_models_require_complete_derivatives() -> Result<()> {
    let r = molecule(false, "sto-3g");
    let u = molecule(true, "sto-3g");
    let o = options();
    for spec in [
        SVWN,
        PBE,
        BLYP,
        PBE0,
        B3LYP,
        CAM,
        LC_WPBE,
        HSE06,
        WB97X,
        "LC-ωPBE",
        "hse06",
        "cam-b3lyp",
        R2SCAN,
        TPSS,
        TPSSH,
        M06_2X,
        M11,
        MN12_SX,
        WR2SCAN,
        LC_TMLYP,
        "revm11",
        "m06-sx",
        "wb97x-v",
        WB97XV,
        "wb97m-v",
        WB97MV,
    ] {
        check_libxc_hessian_model(&r, &o, spec)?;
        check_libxc_hessian_model(&u, &o, spec)?;
    }
    // SCAN-L uses the density Laplacian. Passing zero for that argument
    // would silently differentiate a different energy.
    for spec in ["mgga_x_scanl+mgga_c_scanl", "mgga_x_r2scanl+mgga_c_r2scanl"] {
        assert!(check_libxc_hessian_model(&r, &o, spec).is_err());
        assert!(check_libxc_hessian_model(&u, &o, spec).is_err());
    }
    // A named recipe can override a bare semilocal specification.
    let mut named = o.clone();
    named.functional_display_name = Some("cam-b3lyp".into());
    check_libxc_hessian_model(&u, &named, PBE)?;
    check_libxc_hessian_model(&r, &named, B3LYP)?;
    for spec in [
        "wb97x-d",
        "wb97x-d3",
        "wb97x-d3bj",
        "wb97x-d4",
        "wb97m-d3bj",
        "wb97m-d4",
    ] {
        check_libxc_hessian_model(&r, &o, spec)?;
        named.functional_display_name = Some(spec.into());
        check_libxc_hessian_model(&u, &named, WB97X)?;
    }
    let mut cholesky = o.clone();
    cholesky.range_cholesky_threshold = Some(1e-8);
    assert!(check_libxc_hessian_model(&u, &cholesky, LC_WPBE).is_err());
    let mut fitted = o.clone();
    fitted.two_electron_mode = DftTwoElectronMode::Rijk(Default::default());
    check_libxc_hessian_model(&r, &fitted, PBE0)?;
    check_libxc_hessian_model(&r, &fitted, CAM)?;
    let mut corrected = o;
    corrected.molecular_corrections.chg = true;
    check_libxc_hessian_model(&u, &corrected, B3LYP)?;
    Ok(())
}

/// A saved hybrid reference must retain its exact fraction and its
/// semilocal identity. B3LYP and B3LYP5 share the exchange fraction
/// but have distinct VWN correlation parameterizations.
#[test]
fn saved_global_hybrid_references_match_their_exchange_and_correlation() -> Result<()> {
    let mut r = molecule(false, "sto-3g");
    let mut u = molecule(true, "sto-3g");
    let o = options();
    let closed = r.density_functional_closed_shell_libxc(&o, PBE0)?;
    let open = u
        .density_functional_unrestricted_libxc_gradient(&o, B3LYP)?
        .uks;
    assert!((closed.exact_exchange_fraction - 0.25).abs() < 1e-14);
    assert!((open.exact_exchange_fraction - 0.20).abs() < 1e-14);
    assert!(closed.range_separation.is_none() && open.range_separation.is_none());
    let rh = r.density_functional_closed_shell_libxc_hessian_from_result(&o, PBE0, &closed)?;
    let uh = u.density_functional_unrestricted_libxc_hessian_from_result(&o, B3LYP, &open)?;
    assert_eq!(rh.total_energy, closed.total_energy);
    assert_eq!(uh.total_energy, open.total_energy);
    assert!(rh.maximum_residual < 1e-9 && uh.maximum_residual < 1e-9);
    assert!(r
        .density_functional_closed_shell_libxc_hessian_from_result(&o, B3LYP, &closed)
        .is_err());
    let other = "hyb_gga_xc_b3lyp5";
    check_libxc_hessian_model(&u, &o, other)?;
    assert!(u
        .density_functional_unrestricted_libxc_hessian_from_result(&o, other, &open)
        .is_err());
    Ok(())
}

/// With identical exchange weights, the τ-dependent semilocal energy
/// must still match the one used to produce the saved determinant.
#[test]
fn saved_meta_gga_references_require_the_same_semilocal_energy() -> Result<()> {
    let mut r = molecule(false, "sto-3g");
    let mut u = molecule(true, "sto-3g");
    let o = options();
    let hybrid = r.density_functional_closed_shell_libxc(&o, TPSSH)?;
    let meta = u.density_functional_unrestricted_libxc(&o, R2SCAN)?;
    assert!(hybrid.converged && meta.converged);
    let rh = r.density_functional_closed_shell_libxc_hessian_from_result(&o, TPSSH, &hybrid)?;
    let uh = u.density_functional_unrestricted_libxc_hessian_from_result(&o, R2SCAN, &meta)?;
    assert_eq!(rh.total_energy, hybrid.total_energy);
    assert_eq!(uh.total_energy, meta.total_energy);
    assert!(r
        .density_functional_closed_shell_libxc_hessian_from_result(&o, M06_2X, &hybrid)
        .is_err());
    assert!(u
        .density_functional_unrestricted_libxc_hessian_from_result(&o, TPSS, &meta)
        .is_err());
    Ok(())
}

/// A saved determinant must retain omega (in inverse bohr), both exchange
/// weights, and the same semilocal component. HSE06 and PBE0 have the
/// same short-range coefficient. LC-wPBE and LC-BLYP have identical
/// limiting fractions but use different omega and semilocal exchange.
#[test]
fn saved_separated_hybrid_references_require_the_full_exchange_kernel() -> Result<()> {
    let mut r = molecule(false, "sto-3g");
    let mut u = molecule(true, "sto-3g");
    let o = options();
    let closed = r
        .density_functional_closed_shell_libxc_gradient(&o, HSE06)?
        .rks;
    let mut open = u
        .density_functional_unrestricted_libxc_gradient(&o, LC_WPBE)?
        .uks;
    let a = r.density_functional_closed_shell_libxc_hessian_from_result(&o, "hse06", &closed)?;
    let b = u.density_functional_unrestricted_libxc_hessian_from_result(&o, "LC-ωPBE", &open)?;
    assert_eq!(a.total_energy, closed.total_energy);
    assert_eq!(b.total_energy, open.total_energy);
    assert!(r
        .density_functional_closed_shell_libxc_hessian_from_result(&o, PBE0, &closed)
        .is_err());
    assert!(u
        .density_functional_unrestricted_libxc_hessian_from_result(&o, "lc-blyp", &open)
        .is_err());
    // A public output field alone cannot establish compatibility.
    open.range_separation = Some(CoulombKernel::Separated {
        omega: 0.33,
        short_range: 0.,
        long_range: 1.,
    });
    assert!(u
        .density_functional_unrestricted_libxc_hessian_from_result(&o, LC_WPBE, &open)
        .is_err());
    let err = u
        .density_functional_unrestricted_libxc_hessian_from_result(&o, "lc-blyp", &open)
        .err()
        .expect("private exchange metadata should detect modified omega");
    assert!(err.to_string().contains("exchange differs"), "{err}");
    Ok(())
}

/// Compare dense and iterative response on identical orbitals. The
/// latter uses full-range direct J for UKS. Range-separated exchange
/// always contracts the weighted, packed tensor in both solver paths.
#[test]
fn streamed_and_dense_cpks_agree() -> Result<()> {
    let mut o = options();
    o.grid.radial_points = 12;
    o.grid.angular_points = 14;
    o.nonlocal.grid.radial_points = 12;
    o.nonlocal.grid.angular_points = 14;
    o.basis_representation = RhfBasisRepresentation::Cartesian;
    for (open, spec) in [
        (false, SVWN),
        (true, PBE),
        (false, B3LYP),
        (true, PBE0),
        (false, CAM),
        (true, CAM),
        (false, LC_WPBE),
        (true, LC_WPBE),
        (false, HSE06),
        (true, HSE06),
        (false, R2SCAN),
        (true, R2SCAN),
        (false, TPSSH),
        (true, TPSSH),
        (false, WR2SCAN),
        (true, M11),
        (false, WB97MV),
        (true, WB97XV),
    ] {
        let mut m = molecule(open, "sto-3g");
        let (a, b) = if open {
            let mut scf = m.density_functional_unrestricted_libxc(&o, spec)?;
            let dense = driver::unrestricted(&mut m, &o, spec, &scf, false)?;
            // Discard the full Coulomb tensor to exercise integral-direct
            // J and matrix-free XC. The other branch keeps its AO tensor.
            scf.packed_ao_electron_repulsion_integrals = None;
            (dense, driver::unrestricted(&mut m, &o, spec, &scf, true)?)
        } else {
            let scf = m.density_functional_closed_shell_libxc(&o, spec)?;
            (
                driver::restricted(&mut m, &o, spec, &scf, false)?,
                driver::restricted(&mut m, &o, spec, &scf, true)?,
            )
        };
        let dh = (&a.hessian - &b.hessian)
            .iter()
            .map(|x| x.abs())
            .fold(0., f64::max);
        let dd = (&a.dipole_derivatives - &b.dipole_derivatives)
            .iter()
            .map(|x| x.abs())
            .fold(0., f64::max);
        eprintln!(
            "{spec} UKS={open} {:?} vs {:?} Hessian {dh:e}, dipole {dd:e}",
            a.solver, b.solver
        );
        assert_ne!(a.solver, b.solver);
        assert!(dh < 1e-8 && dd < 1e-8);
    }
    Ok(())
}

/// An SCF saved by a UKS gradient carries the same kernel information
/// as a standalone energy result. A new display name must have no effect.
#[test]
fn reuse_uks_gradient_for_cpks() -> Result<()> {
    let mut m = molecule(true, "sto-3g");
    let mut o = options();
    o.functional_display_name = Some("label for the gradient".into());
    let g = m.density_functional_unrestricted_libxc_gradient(&o, PBE)?;
    o.functional_display_name = Some("label for the Hessian".into());
    let h = m.density_functional_unrestricted_libxc_hessian_from_result(&o, PBE, &g.uks)?;
    assert_eq!(h.total_energy, g.uks.total_energy);
    assert!(h.maximum_residual < 1e-9);
    assert!(m
        .density_functional_unrestricted_libxc_hessian_from_result(
            &o,
            "gga_x_b88+gga_c_lyp",
            &g.uks,
        )
        .is_err());
    Ok(())
}

/// Reject a different functional even if its exact-exchange fraction
/// matches. A fitted, frozen-grid or dispersion-corrected energy needs a
/// corresponding derivative model.
#[test]
fn incompatible_hamiltonian_and_reference_are_rejected() -> Result<()> {
    let mut o = options();
    let mut m = molecule(false, "sto-3g");
    let r = m.density_functional_closed_shell_libxc(&o, PBE)?;
    assert!(m
        .density_functional_closed_shell_libxc_hessian_from_result(&o, SVWN, &r)
        .is_err());
    o.grid.radial_points += 1;
    assert!(m
        .density_functional_closed_shell_libxc_hessian_from_result(&o, PBE, &r)
        .is_err());
    o.grid_response = false;
    assert!(check_libxc_hessian_model(&m, &o, PBE).is_err());
    o.grid_response = true;
    o.two_electron_mode = DftTwoElectronMode::Rijk(Default::default());
    check_libxc_hessian_model(&m, &o, PBE)?;
    o.two_electron_mode = DftTwoElectronMode::Exact;
    o.molecular_corrections.chg = true;
    check_libxc_hessian_model(&m, &o, PBE)?;
    let mut m = molecule(true, "sto-3g");
    let o = options();
    let u = m.density_functional_unrestricted_libxc(&o, PBE)?;
    assert!(m
        .density_functional_unrestricted_libxc_hessian_from_result(&o, SVWN, &u)
        .is_err());
    // The target Hamiltonian is field-free. It cannot inherit orbitals
    // from a calculation in a field that is subsequently switched off.
    m.method.elec_field = [0.002, 0., 0.];
    let field = m.density_functional_unrestricted_libxc(&o, PBE)?;
    m.method.elec_field = [0.; 3];
    assert!(m
        .density_functional_unrestricted_libxc_hessian_from_result(&o, PBE, &field)
        .is_err());
    m.atom[0].coord[0] += 0.01;
    assert!(m
        .density_functional_unrestricted_libxc_hessian_from_result(&o, PBE, &u)
        .is_err());
    Ok(())
}
