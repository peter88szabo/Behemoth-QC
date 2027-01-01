//! Tests of the ring-series analysis.
//!
//! The synthetic three-transition model and its numbers are those of the
//! manuscript (`validate_kernels.py`, `validate_analytic_structure.py` in the
//! supplementary material): `D = diag(0.7, 1.3, 2.1)`, `V = L L^T` in
//! explicit spin orbitals (spin factor 2).

use ndarray::{array, Array2};

use super::conformal::mapped_sums;
use super::driver::{analyse_ring_series, restricted_ring_series, RingSystem};
use super::gap_kernel::{cycle_sum, gap_kernel};
use super::options::RingSeriesOptions;
use super::ring_ccd::ring_ccd_series;

fn model(scale: f64) -> RingSystem {
    let factors: Array2<f64> = array![[0.3, 0.1], [0.1, 0.4], [0.2, -0.1]] * scale.sqrt();
    RingSystem { factors, gaps: vec![0.7, 1.3, 2.1], spin_factor: 2.0 }
}

fn options() -> RingSeriesOptions {
    RingSeriesOptions { max_order: 60, frequency_points: 200, frequency_scale: 0.5, ..RingSeriesOptions::default() }
}

/// The convergent model: rho, E^(2..5) and E_dRPA against the published
/// values, by the sweep, the plasmon formula and the ring-CCD recursion.
#[test]
fn synthetic_model_matches_published_values() {
    let analysis = analyse_ring_series(&model(1.0), &options()).expect("analysis");
    let published = [-0.012887244128421, 0.002407345244142, -0.000602726456330, 0.000174441444064];
    println!("  rho = {:.12} (published 0.426317420317)", analysis.rho());
    assert!((analysis.rho() - 0.426317420317).abs() < 1.0e-11);
    for (k, expected) in published.iter().enumerate() {
        let m = k + 2;
        let sweep = analysis.coefficient(m);
        let recursion = analysis.dense.recursion[m];
        println!("  E^({m}): sweep {sweep:.15}  recursion {recursion:.15}  published {expected:.15}");
        assert!((sweep - expected).abs() < 1.0e-13);
        assert!((recursion - expected).abs() < 1.0e-14);
    }
    let plasmon = analysis.dense.e_drpa_plasmon.expect("plasmon");
    println!("  E_dRPA: sweep {:.15}  plasmon {plasmon:.15}  coupling integral {:.15}", analysis.e_drpa, analysis.e_drpa_coupling);
    assert!((analysis.e_drpa - (-0.010949487034419)).abs() < 1.0e-13);
    assert!((plasmon - (-0.010949487034419)).abs() < 1.0e-14);
    assert!((analysis.e_drpa_coupling - analysis.e_drpa).abs() < 1.0e-12);
    assert!(analysis.u_c_check.abs() < 1.0e-7);
    assert!(analysis.bounds.satisfied && analysis.ratios.monotone);
    let soft = analysis.soft_mode.as_ref().expect("soft mode");
    println!("  soft mode at {:.12}, -R = {:.12}", soft.lambda_zero, -1.0 / analysis.rho());
    assert!((soft.lambda_zero * analysis.rho() + 1.0).abs() < 1.0e-10);
    // A convergent series: the plain sum and the mapped sum both reach E_dRPA.
    let plain: f64 = (2..=60).map(|m| analysis.coefficient(m)).sum();
    let mapped = analysis.conformal.sums.last().expect("mapped sums").1;
    println!("  plain sum {plain:.15}, mapped sum {mapped:.15}");
    assert!((plain - analysis.e_drpa).abs() < 1.0e-13 && (mapped - analysis.e_drpa).abs() < 1.0e-13);
}

/// The divergent model (`V` scaled to `rho = 2.4`): published plasmon
/// energy and amplitude, the large-order law, and the mapped sums from exact
/// ring-CCD coefficients (published errors 3.4e-5, 3.58e-10 at orders 10, 20).
#[test]
fn divergent_model_amplitude_and_resummation() {
    let system = model(5.629608093931926);
    let analysis = analyse_ring_series(&system, &RingSeriesOptions { max_order: 120, frequency_points: 400, ..options() }).expect("analysis");
    let rho = analysis.rho();
    println!("  rho = {rho:.12} (2.4), amplitude {:.12} (published 0.119144680137647)", analysis.static_diagnostic.amplitude);
    assert!((rho - 2.4).abs() < 1.0e-10);
    assert!((analysis.static_diagnostic.amplitude - 0.119144680137647).abs() < 1.0e-9);
    let plasmon = analysis.dense.e_drpa_plasmon.expect("plasmon");
    println!("  E(1): plasmon {plasmon:.15}  sweep {:.15}  (published -0.218635336344506)", analysis.e_drpa);
    assert!((plasmon + 0.218635336344506).abs() < 1.0e-13);
    assert!((analysis.e_drpa - plasmon).abs() < 1.0e-12);
    // Quadrature against the recursion at every order the recursion reaches.
    let worst = (2..analysis.dense.recursion.len())
        .map(|m| (analysis.coefficient(m) / analysis.dense.recursion[m] - 1.0).abs())
        .fold(0.0, f64::max);
    println!("  max relative difference sweep vs recursion, orders 2..{}: {worst:.2e}", analysis.dense.recursion.len() - 1);
    assert!(worst < 1.0e-9);
    for (m, ratio) in &analysis.ratios.amplitude_ratio {
        println!("  |E^({m})| R^m m^1.5 / A = {ratio:.6}");
    }
    assert!(analysis.ratios.first_ratio_above_one.is_some() && analysis.ratios.monotone);
    // Mapped sums from the exact recursion coefficients through order 40.
    let recursion = ring_ccd_series(&system.gaps, &system.coulomb(), &system.coulomb(), 0.5, 41);
    let scaled: Vec<f64> = recursion.iter().enumerate().map(|(m, e)| e / rho.powi(m as i32)).collect();
    let sums = mapped_sums(&scaled, rho, 40, None);
    for (n, sum) in &sums.sums {
        if [10, 20, 30, 40].contains(n) {
            println!("  mapped sum n = {n}: error {:.3e}", sum - plasmon);
        }
    }
    let at = |n: usize| sums.sums.iter().find(|(k, _)| *k == n).expect("order").1 - plasmon;
    assert!((at(10).abs() - 3.4e-5).abs() < 1.0e-6);
    assert!((at(20).abs() - 3.58e-10).abs() < 1.0e-11);
    // The exact transform adds no rounding; beyond n ~ 30 the 1e-15 relative
    // rounding of the double-precision recursion coefficients, amplified by
    // 4^m C(n+m-1, n-m) w1^n, limits the sum (the manuscript's 70-digit
    // coefficients reach 4e-16 at n = 40; a double-precision transform gave
    // 1e-10 at 30 and 1e-7 at 40).
    assert!(at(30).abs() < 1.0e-12);
    assert!(at(40).abs() < 1.0e-9);
}

/// Water/cc-pVDZ RHF, frozen 1s: the closed-shell sweep and the dense
/// plasmon energy against Behemoth's existing direct-RPA routes on the same
/// fitted integrals.
#[test]
fn water_matches_existing_direct_rpa() {
    use crate::correlation::gw::{restricted_hartree_fock_drpa, DirectRpaIntegrals, DirectRpaOptions, DirectRpaRoute};
    use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfOptions};
    use crate::integrals::ri_jk::InCoreRiJk;
    use crate::molecule::Molecule;
    let mut molecule = Molecule::new("3

O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
")
        .charge(0)
        .multi(1)
        .basis("cc-pvdz");
    let scf = RhfOptions {
        energy_tolerance: 1.0e-12,
        density_tolerance: 1.0e-10,
        verbosity: 0,
        basis_representation: RhfBasisRepresentation::Spherical,
        ..RhfOptions::default()
    };
    let result = molecule.hartree_fock_closed_shell(&scf).expect("RHF");
    let provider = InCoreRiJk::new(&molecule, "cc-pvdz-rifit", result.basis_representation).expect("fitting domain");
    let analysis = restricted_ring_series(&result, &provider, 1, &options()).expect("ring series");
    let route = |route| DirectRpaOptions { frozen_core: 1, route, ..DirectRpaOptions::default() };
    let plasmon = restricted_hartree_fock_drpa(&result, DirectRpaIntegrals::Fitted(&provider), &route(DirectRpaRoute::Plasmon)).expect("plasmon").correlation;
    let acfd = restricted_hartree_fock_drpa(&result, DirectRpaIntegrals::Fitted(&provider), &route(DirectRpaRoute::AdiabaticConnection)).expect("ACFD").correlation;
    println!(
        "  water: rho {:.6}, E_dRPA sweep {:.12}, dense plasmon {:.12}; existing plasmon {plasmon:.12}, existing ACFD {acfd:.12}",
        analysis.rho(),
        analysis.e_drpa,
        analysis.dense.e_drpa_plasmon.unwrap_or(f64::NAN)
    );
    assert!((analysis.dense.e_drpa_plasmon.expect("dense plasmon") - plasmon).abs() < 1.0e-11);
    assert!((analysis.e_drpa - plasmon).abs() < 1.0e-9);
    assert!((acfd - plasmon).abs() < 1.0e-6);
    let worst = (2..analysis.dense.recursion.len())
        .map(|m| (analysis.coefficient(m) / analysis.dense.recursion[m] - 1.0).abs())
        .fold(0.0, f64::max);
    println!("  water: max relative difference sweep vs recursion {worst:.2e}; E^(2) sweep {:.12} dense {:.12}", analysis.coefficient(2), analysis.dense.e2_dense.unwrap_or(f64::NAN));
    assert!(worst < 1.0e-6);
}

/// The Hurwitz-minor kernel against brute-force quadrature of
/// `(2/pi) int_0^inf prod D_l / (w^2 + D_l^2) dw`, for distinct and for
/// coincident gaps (repeated transition labels in a cycle).
#[test]
fn gap_kernel_matches_quadrature() {
    let quadrature = |gaps: &[f64]| {
        // w = tan(theta), composite Simpson on (0, pi/2).
        let intervals = 200_000;
        let h = std::f64::consts::FRAC_PI_2 / intervals as f64;
        let f = |theta: f64| {
            let w = theta.tan();
            let jacobian = 1.0 + w * w;
            gaps.iter().map(|d| d / (w * w + d * d)).product::<f64>() * jacobian
        };
        let mut sum = f(0.0);
        for k in 1..intervals {
            sum += f(k as f64 * h) * if k % 2 == 1 { 4.0 } else { 2.0 };
        }
        // The integrand vanishes at pi/2 for two or more gaps.
        sum * h / 3.0 * std::f64::consts::FRAC_2_PI
    };
    for gaps in [
        vec![0.7, 1.3],
        vec![0.7, 1.3, 2.1],
        vec![0.5, 0.5, 0.5],
        vec![0.4, 1.1, 0.4, 3.0],
        vec![0.6, 0.6, 2.5, 0.9, 1.7],
        vec![0.3, 0.8, 0.3, 0.8, 1.9, 0.3],
    ] {
        let kernel = gap_kernel(&gaps);
        let reference = quadrature(&gaps);
        println!("  S_{}({gaps:?}) = {kernel:.15}, quadrature {reference:.15}", gaps.len());
        assert!((kernel / reference - 1.0).abs() < 1.0e-11);
    }
    // Closed forms: S_2 = 1/(D1 + D2), and 3/(8 D^2) for three equal gaps.
    assert!((gap_kernel(&[0.7, 1.3]) - 0.5).abs() < 1.0e-15);
    assert!((gap_kernel(&[2.0, 2.0, 2.0]) - 3.0 / 32.0).abs() < 1.0e-15);
}

/// The explicit cycle sums reproduce the published synthetic coefficients
/// and, on the divergent model, the ring-CCD recursion to order 8.
#[test]
fn cycle_sums_match_published_and_recursion() {
    let published = [-0.012887244128421, 0.002407345244142, -0.000602726456330, 0.000174441444064];
    let system = model(1.0);
    let v = system.coulomb();
    for (k, expected) in published.iter().enumerate() {
        let m = k + 2;
        let cycle = cycle_sum(&v, &system.gaps, m);
        println!("  E^({m}): cycle sum {cycle:.15}  published {expected:.15}");
        assert!((cycle - expected).abs() < 1.0e-14);
    }
    let divergent = model(5.629608093931926);
    let v = divergent.coulomb();
    let recursion = ring_ccd_series(&divergent.gaps, &v, &v, 0.5, 8);
    for m in 2..=8 {
        let cycle = cycle_sum(&v, &divergent.gaps, m);
        println!("  divergent E^({m}): cycle sum {cycle:.15e}  recursion {:.15e}", recursion[m]);
        assert!((cycle / recursion[m] - 1.0).abs() < 1.0e-12);
    }
}

/// Frozen O 1s, cc-pVDZ/cc-pVDZ-RIFIT. Independent PySCF stability
/// eigenvalues rounded to six decimal places.
#[test]
fn water_exchange_stability_and_coefficients() {
    use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfOptions};
    use crate::integrals::ri_jk::InCoreRiJk;
    use crate::molecule::Molecule;
    let mut molecule = Molecule::new("3
Water
O 0.0 0.0 0.1173
H 0.0 0.7572 -0.4692
H 0.0 -0.7572 -0.4692
")
        .charge(0)
        .multi(1)
        .basis("cc-pvdz");
    let scf = RhfOptions {
        energy_tolerance: 1.0e-12,
        density_tolerance: 1.0e-10,
        verbosity: 0,
        basis_representation: RhfBasisRepresentation::Spherical,
        ..RhfOptions::default()
    };
    let result = molecule.hartree_fock_closed_shell(&scf).expect("RHF");
    let provider = InCoreRiJk::new(&molecule, "cc-pvdz-rifit", result.basis_representation).expect("fitting domain");
    let analysis = restricted_ring_series(&result, &provider, 1, &options()).expect("ring series");
    let x = analysis.exchange.as_ref().expect("exchange analysis");
    println!(
        "  rho {:.6}  mu_max {:.6}  tau_T {:.6}  tau_S {:.6}  tau_- {:.6}  rho_x {:.6} (DS {:.6})  regime {}",
        analysis.rho(),
        x.mu_max_singlet,
        x.tau_triplet,
        x.tau_singlet,
        x.tau_minus,
        x.rho_x,
        x.rho_x_domb_sykes.unwrap_or(f64::NAN),
        x.regime
    );
    println!("  E_MP2(RI) {:.10}  E^(2)_x - E_MP2 {:.1e}  E_phRPAx {:.10}", x.e_mp2, x.series[2] - x.e_mp2, x.e_rpax.unwrap_or(f64::NAN));
    assert!(x.mu_max_below_rho && x.max_eigenvalue_triplet < 1.0e-10 && x.max_eigenvalue_minus < 1.0e-10);
    assert!((x.series[2] - x.e_mp2).abs() < 1.0e-12);
    for (value, script) in [(x.mu_max_singlet, 0.575552), (x.tau_triplet, 0.699311), (x.tau_singlet, 0.519559), (x.tau_minus, 0.564874)] {
        assert!((value - script).abs() < 2.0e-6, "{value} against the script's {script}");
    }
    assert!((x.e_mp2 - (-0.20165084)).abs() < 1.0e-7);
    assert!((x.e_rpax.expect("stable") - (-0.27486340)).abs() < 1.0e-7);
    assert!(x.regime.starts_with("II"));
}


#[test]
fn short_exchange_series_and_unstable_triplet() {
    use super::exchange::{exchange_analysis, ExchangeIntegrals};
    let integrals = ExchangeIntegrals {j: array![[0.25]], k1: array![[0.8]], k2: array![[0.25]]};
    let x = exchange_analysis(&[1.0], &integrals, 1.0, Some(4)).unwrap();
    assert_eq!(x.series.len(), 5);
    assert!((x.series[2] - x.e_mp2).abs() < 1e-14);
    assert!(x.rho_x_domb_sykes.is_none() && x.rho_x_two_step.is_none());
    assert!((x.tau_triplet-1.05).abs() < 1e-14);
    assert!(x.e_rpax.is_none() && x.channel_plasmon[0].is_some() && x.channel_plasmon[1].is_none());
    assert!(x.coupling_scan.iter().any(|&(l,s,t)| l==1.0 && s>0.0 && t<0.0));
}
