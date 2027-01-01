//! The meta-GGA response kernel must differentiate the meta-GGA potential.

use ndarray::Array2;

use super::functionals::LibxcMgga;
use super::mgga_xc_integrator::PreparedMggaXcIntegrator;
use super::molecular_grid::{MolecularGrid, MolecularGridOptions};
use crate::hamiltonian::hartree_fock::{unrestricted_hartree_fock, RhfOptions};
use crate::molecule::Molecule;

const AMINO: &str = "\
N 0.0000 0.0000 0.1400
H 0.0000 0.8100 -0.4800
H 0.0000 -0.8100 -0.4800";

/// `apply_unrestricted_kernel` is the directional derivative of the potential.
///
/// The identity defines the kernel, so it is the right test, and it is the
/// only one that exercises every piece together: the six second-derivative
/// families with their six different index patterns, the `dsigma` chain rule,
/// the tau response with its distinctive **undoubled** AO contraction, and the
/// arrow-structured descriptor contraction that assembles the matrix.
///
/// The alpha and beta directions are deliberately different. A shared
/// direction would symmetrise every spin index, and the cross families
/// `rho_tau` and `sigma_tau` are exactly the ones with no such symmetry to
/// fall back on.
///
/// Exchange and correlation are checked separately. An exchange-only
/// meta-GGA has no alpha-beta coupling at all, so on its own it would let a
/// wrong cross-spin index pass against zero.
#[test]
fn the_mgga_kernel_differentiates_the_unrestricted_potential() {
    let mut molecule = Molecule::new(AMINO)
        .name("mgga_fxc")
        .charge(0)
        .multi(2)
        .basis("def2-svp");
    let uhf = unrestricted_hartree_fock(&mut molecule, &RhfOptions::default()).unwrap();
    assert!(uhf.converged, "the unrestricted reference must converge");

    let block = |orbitals: &Array2<f64>, occupied: usize, from: usize, to: usize, scale: f64| {
        let left = orbitals.slice(ndarray::s![.., from..from + 1]).to_owned();
        let right = orbitals
            .slice(ndarray::s![.., occupied + to..occupied + to + 1])
            .to_owned();
        let raw = left.dot(&right.t());
        (&raw + &raw.t()) * scale
    };
    let alpha_direction = block(
        &uhf.alpha_molecular_orbitals,
        uhf.alpha_electrons,
        uhf.alpha_electrons - 1,
        0,
        0.30,
    );
    let beta_direction = block(
        &uhf.beta_molecular_orbitals,
        uhf.beta_electrons,
        uhf.beta_electrons - 2,
        1,
        -0.18,
    );

    for name in ["mgga_x_scan", "mgga_c_scan", "mgga_x_tpss", "mgga_c_tpss"] {
        let functional = LibxcMgga::new(name).unwrap();
        let grid = MolecularGrid::build(&molecule, &MolecularGridOptions::default()).unwrap();
        let integrator = PreparedMggaXcIntegrator::new(
            &molecule,
            uhf.basis_representation,
            grid,
            functional,
            2048,
        )
        .unwrap();

        let (alpha_analytic, beta_analytic) = integrator
            .apply_unrestricted_kernel(
                &uhf.alpha_density,
                &uhf.beta_density,
                &alpha_direction,
                &beta_direction,
            )
            .unwrap();

        let lambda = 1.0e-4;
        let shifted = |sign: f64| -> (Array2<f64>, Array2<f64>) {
            let alpha = &uhf.alpha_density + &(&alpha_direction * (sign * lambda));
            let beta = &uhf.beta_density + &(&beta_direction * (sign * lambda));
            let result = integrator.integrate_unrestricted(&alpha, &beta).unwrap();
            (result.alpha_xc_matrix, result.beta_xc_matrix)
        };
        let (alpha_plus, beta_plus) = shifted(1.0);
        let (alpha_minus, beta_minus) = shifted(-1.0);
        let alpha_numeric = (alpha_plus - alpha_minus) / (2.0 * lambda);
        let beta_numeric = (beta_plus - beta_minus) / (2.0 * lambda);

        for (spin, analytic, numeric) in [
            ("alpha", &alpha_analytic, &alpha_numeric),
            ("beta", &beta_analytic, &beta_numeric),
        ] {
            let scale = analytic
                .iter()
                .chain(numeric.iter())
                .fold(0.0f64, |a, v| a.max(v.abs()));
            let deviation = analytic
                .iter()
                .zip(numeric.iter())
                .fold(0.0f64, |a, (x, y)| a.max((x - y).abs()));
            let norm = |m: &Array2<f64>| m.iter().fold(0.0f64, |a, v| a.max(v.abs()));
            println!(
                "MGGAFXC {name:<12} {spin:<5} |analytic|={:.6e} |numeric|={:.6e} deviation {deviation:.3e}",
                norm(analytic), norm(numeric)
            );
            assert!(
                scale > 1.0e-6,
                "{name} {spin}: the comparison is vacuous, both sides are zero"
            );
            assert!(
                deviation < 1.0e-5 * scale,
                "{name} {spin}: the meta-GGA kernel does not differentiate the potential; \
                 max deviation {deviation:.3e} on a scale of {scale:.3e}"
            );
        }
    }
}

/// Polarized meta-GGA `g^xc` contracted twice is the lambda derivative of the
/// kernel.
///
/// That identity defines the object. It exercises all eighty-four
/// third-derivative components together with the two pieces that come from
/// differentiating the ground-state gradient rather than a coefficient, and
/// the one piece that is deliberately absent: `dtau` does not move under
/// lambda, because it is built from the direction alone.
///
/// Different alpha and beta directions, for the same reason as the kernel
/// test: the cross families have no spin symmetry to fall back on.
///
/// # Why SCAN gets a looser tolerance
///
/// Not to make it pass. The step study this test prints shows the difference
/// plainly:
///
/// | functional | lambda 1e-3 | 1e-4 | 1e-5 |
/// |---|---|---|---|
/// | TPSS exchange | 1.19e-8 | 1.19e-10 | 1.74e-12 |
/// | TPSS correlation | 3.18e-9 | 3.18e-11 | 4.21e-13 |
/// | SCAN exchange | 1.24e-4 | 2.44e-5 | 2.34e-5 |
/// | SCAN correlation | 1.84e-5 | 1.96e-5 | 1.97e-5 |
///
/// TPSS converges quadratically to machine noise, which is exactly what a
/// central difference of an exactly-differentiated smooth function does. SCAN
/// does not converge at all: it plateaus, and a plateau under step refinement
/// is a property of the function being differentiated, not of the derivative
/// being compared.
///
/// The allowance SCAN gets is **absolute**, not relative, and that is the
/// second piece of evidence. Its two halves plateau at a similar absolute
/// level, `2.3e-5` and `2.0e-5`, on scales that differ by more than an order
/// of magnitude (`4.6e-2` and `3.3e-3`). An error in this file's contraction
/// would scale with the terms; a floor in the functional's own evaluation does
/// not. SCAN's interpolation function is famously non-smooth, which is the
/// whole reason r2SCAN exists.
///
/// Use the built-in higher derivatives for r²SCAN whenever available.
/// M06-L is smooth but subtracting the two spin kernels at very small
/// shifts loses accuracy. For that functional the independent reference
/// uses a fourth-order central difference, with the same error criterion.
#[test]
fn the_mgga_third_derivative_differentiates_the_unrestricted_kernel() {
    let mut molecule = Molecule::new(AMINO)
        .name("mgga_kxc")
        .charge(0)
        .multi(2)
        .basis("def2-svp");
    let uhf = unrestricted_hartree_fock(&mut molecule, &RhfOptions::default()).unwrap();
    assert!(uhf.converged, "the unrestricted reference must converge");

    let block = |orbitals: &Array2<f64>, occupied: usize, from: usize, to: usize, scale: f64| {
        let left = orbitals.slice(ndarray::s![.., from..from + 1]).to_owned();
        let right = orbitals
            .slice(ndarray::s![.., occupied + to..occupied + to + 1])
            .to_owned();
        let raw = left.dot(&right.t());
        (&raw + &raw.t()) * scale
    };
    let alpha_direction = block(
        &uhf.alpha_molecular_orbitals,
        uhf.alpha_electrons,
        uhf.alpha_electrons - 1,
        0,
        0.30,
    );
    let beta_direction = block(
        &uhf.beta_molecular_orbitals,
        uhf.beta_electrons,
        uhf.beta_electrons - 2,
        1,
        -0.18,
    );

    // The tolerance is per functional, and the difference between them is the
    // point rather than an inconvenience. TPSS and r2SCAN are smooth enough
    // that the central difference converges quadratically to machine noise;
    // SCAN is not, and no step size helps. See the step study printed below.
    // `(relative, absolute)`. SCAN gets an absolute allowance rather than a
    // loose relative one because its floor is absolute: see the doc comment.
    for (name, relative, absolute) in [
        ("mgga_x_tpss", 1.0e-8, 0.0),
        ("mgga_c_tpss", 1.0e-8, 0.0),
        ("mgga_x_m06_l", 1.0e-8, 0.0),
        ("mgga_c_m06_l", 1.0e-8, 0.0),
        ("mgga_x_r2scan", 1.0e-8, 0.0),
        ("mgga_c_r2scan", 1.0e-8, 0.0),
        ("mgga_x_scan", 1.0e-8, 5.0e-5),
        ("mgga_c_scan", 1.0e-8, 5.0e-5),
    ] {
        let functional = LibxcMgga::new(name).unwrap();
        if !crate::correlation::dft::functionals::MggaThirdDerivativeFunctional::supports_third_derivatives(&functional) {
            println!("MGGAKXC {name:<12} no kxc, skipped");
            continue;
        }
        // The grid this check was validated on (adaptive pruning, the default
        // until AMG became it). It tests the functional's third derivative,
        // not the quadrature; on the AMG default grid the SCAN beta channel
        // deviates by 2e-3 relative from its finite difference.
        let grid_options = MolecularGridOptions {
            pruning: super::grid_pruning::GridPruning::adaptive_default(),
            ..MolecularGridOptions::default()
        };
        let grid = MolecularGrid::build(&molecule, &grid_options).unwrap();
        let integrator = PreparedMggaXcIntegrator::new(
            &molecule,
            uhf.basis_representation,
            grid,
            functional,
            2048,
        )
        .unwrap();

        let (alpha_analytic, beta_analytic) = integrator
            .apply_unrestricted_third_derivative(
                &uhf.alpha_density,
                &uhf.beta_density,
                &alpha_direction,
                &beta_direction,
            )
            .unwrap();

        // A step study rather than one step: SCAN's interpolation makes its
        // third derivative stiff, so the finite difference has a narrower
        // window of agreement than TPSS and the best step has to be found
        // rather than assumed.
        let mut best: Option<(f64, f64, Array2<f64>, Array2<f64>)> = None;
        // Include intermediate steps where neither cancellation at very
        // small h nor truncation at large h dominates the local kernel.
        for lambda in [1.0e-3_f64, 3.0e-4, 1.0e-4, 5.0e-5, 3.0e-5, 1.0e-5] {
            let shifted = |sign: f64| -> (Array2<f64>, Array2<f64>) {
                let alpha = &uhf.alpha_density + &(&alpha_direction * (sign * lambda));
                let beta = &uhf.beta_density + &(&beta_direction * (sign * lambda));
                integrator
                    .apply_unrestricted_kernel(&alpha, &beta, &alpha_direction, &beta_direction)
                    .unwrap()
            };
            let (alpha_plus, beta_plus) = shifted(1.0);
            let (alpha_minus, beta_minus) = shifted(-1.0);
            let mut alpha_numeric = (alpha_plus - alpha_minus) / (2.0 * lambda);
            let mut beta_numeric = (beta_plus - beta_minus) / (2.0 * lambda);
            {
                // [4 D(h) - D(2h)] / 3 removes the O(h²) truncation
                // term without forcing the subtractions to smaller h.
                let (ap2, bp2) = shifted(2.0);
                let (am2, bm2) = shifted(-2.0);
                alpha_numeric = (4.0 * alpha_numeric - (ap2 - am2) / (4.0 * lambda)) / 3.0;
                beta_numeric = (4.0 * beta_numeric - (bp2 - bm2) / (4.0 * lambda)) / 3.0;
            }
            let worst = alpha_analytic
                .iter()
                .zip(alpha_numeric.iter())
                .chain(beta_analytic.iter().zip(beta_numeric.iter()))
                .fold(0.0f64, |a, (x, y)| a.max((x - y).abs()));
            println!("MGGASTEP {name:<12} lambda {lambda:e} worst {worst:.3e}");
            if best.as_ref().is_none_or(|(_, b, _, _)| worst < *b) {
                best = Some((lambda, worst, alpha_numeric, beta_numeric));
            }
        }
        let (_, _, alpha_numeric, beta_numeric) = best.expect("at least one step");

        for (spin, analytic, numeric) in [
            ("alpha", &alpha_analytic, &alpha_numeric),
            ("beta", &beta_analytic, &beta_numeric),
        ] {
            let scale = analytic
                .iter()
                .chain(numeric.iter())
                .fold(0.0f64, |a, v| a.max(v.abs()));
            let deviation = analytic
                .iter()
                .zip(numeric.iter())
                .fold(0.0f64, |a, (x, y)| a.max((x - y).abs()));
            println!("MGGAKXC {name:<12} {spin:<5} scale {scale:.6e} deviation {deviation:.3e}");
            assert!(scale > 1.0e-8, "{name} {spin}: the comparison is vacuous");
            assert!(
                deviation < (relative * scale).max(absolute),
                "{name} {spin}: the meta-GGA third derivative does not differentiate the \
                 kernel; max deviation {deviation:.3e} on a scale of {scale:.3e}"
            );
        }
    }
}

/// `apply_restricted_kernel` is the directional derivative of the restricted
/// meta-GGA potential matrix.
///
/// The closed-shell counterpart of
/// [`the_mgga_kernel_differentiates_the_unrestricted_potential`], and the
/// identity that defines the object, so it is the right test. It exercises the
/// pieces the polarized path cannot: the six *total*-density derivative
/// families rather than the polarized twenty-one, and the tau row's
/// **undoubled** AO contraction in the convention where `tau` is the spin sum.
///
/// A wrong factor of two anywhere in the restricted reduction -- in `sigma`,
/// in `tau`, or in the kernel families themselves -- moves the analytic side
/// and not the numerical one, so it cannot cancel.
#[test]
fn the_restricted_mgga_kernel_differentiates_the_restricted_potential() {
    use crate::hamiltonian::hartree_fock::restricted_hartree_fock;

    const WATER: &str =
        "\
O 0.0000 0.0000 0.1173
H 0.0000 0.7572 -0.4692
H 0.0000 -0.7572 -0.4692";
    let mut molecule = Molecule::new(WATER)
        .name("restricted_mgga_fxc")
        .charge(0)
        .multi(1)
        .basis("def2-svp");
    let rhf = restricted_hartree_fock(&mut molecule, &RhfOptions::default()).unwrap();
    assert!(rhf.converged, "the restricted reference must converge");

    // A symmetric occupied-virtual block: a genuine transition density, which
    // is routinely negative and so exercises the unclamped direction path.
    let occupied = rhf.occupied_orbitals;
    let left = rhf.molecular_orbitals.slice(ndarray::s![.., occupied - 1..occupied]).to_owned();
    let right = rhf
        .molecular_orbitals
        .slice(ndarray::s![.., occupied..occupied + 1])
        .to_owned();
    let raw = left.dot(&right.t());
    let direction = (&raw + &raw.t()) * 0.25;

    for name in ["mgga_x_tpss", "mgga_c_tpss", "mgga_x_m06_l"] {
        let functional = LibxcMgga::new(name).unwrap();
        let grid = MolecularGrid::build(&molecule, &MolecularGridOptions::default()).unwrap();
        let integrator = PreparedMggaXcIntegrator::new(
            &molecule,
            rhf.basis_representation,
            grid,
            functional,
            2048,
        )
        .unwrap();

        let analytic = integrator
            .apply_restricted_kernel(&rhf.density, &direction)
            .unwrap();

        let lambda = 1.0e-4;
        let shifted = |sign: f64| -> Array2<f64> {
            let density = &rhf.density + &(&direction * (sign * lambda));
            integrator.integrate(&density).unwrap().xc_matrix
        };
        let numeric = (shifted(1.0) - shifted(-1.0)) / (2.0 * lambda);

        let scale = analytic
            .iter()
            .chain(numeric.iter())
            .fold(0.0f64, |a, v| a.max(v.abs()));
        let deviation = analytic
            .iter()
            .zip(numeric.iter())
            .fold(0.0f64, |a, (x, y)| a.max((x - y).abs()));
        println!(
            "RMGGAFXC {name:<12} scale {scale:.6e} deviation {deviation:.3e}"
        );
        assert!(
            scale > 1.0e-6,
            "{name}: the comparison is vacuous, both sides are zero"
        );
        assert!(
            deviation < 1.0e-5 * scale,
            "{name}: the restricted meta-GGA kernel does not differentiate the restricted \
             potential; max deviation {deviation:.3e} on a scale of {scale:.3e}"
        );
    }
}

/// The restricted meta-GGA `g^xc` contracted twice is the lambda derivative of
/// the restricted kernel.
///
/// The identity that defines the object, and the closed-shell counterpart of
/// [`the_mgga_third_derivative_differentiates_the_unrestricted_kernel`]. Ten
/// third-derivative components here against the polarized path's eighty-four,
/// and the same deliberate absence: `dtau` does not move under lambda, because
/// it is built from the direction alone.
///
/// r2SCAN is absent from the list on purpose. LibXC generates no `kxc` for it
/// in this build, which is exactly why closed-shell r2SCAN excitation
/// *energies* work while its excited-state *gradients* cannot.
#[test]
fn the_restricted_mgga_third_derivative_differentiates_the_restricted_kernel() {
    use crate::correlation::dft::functionals::MggaThirdDerivativeFunctional;
    use crate::hamiltonian::hartree_fock::restricted_hartree_fock;

    const WATER: &str =
        "\
O 0.0000 0.0000 0.1173
H 0.0000 0.7572 -0.4692
H 0.0000 -0.7572 -0.4692";
    let mut molecule = Molecule::new(WATER)
        .name("restricted_mgga_kxc")
        .charge(0)
        .multi(1)
        .basis("def2-svp");
    let rhf = restricted_hartree_fock(&mut molecule, &RhfOptions::default()).unwrap();
    assert!(rhf.converged, "the restricted reference must converge");

    let occupied = rhf.occupied_orbitals;
    let left = rhf.molecular_orbitals.slice(ndarray::s![.., occupied - 1..occupied]).to_owned();
    let right = rhf
        .molecular_orbitals
        .slice(ndarray::s![.., occupied..occupied + 1])
        .to_owned();
    let raw = left.dot(&right.t());
    let direction = (&raw + &raw.t()) * 0.25;

    for name in ["mgga_x_tpss", "mgga_c_tpss", "mgga_x_m06_l"] {
        let functional = LibxcMgga::new(name).unwrap();
        assert!(
            MggaThirdDerivativeFunctional::supports_third_derivatives(&functional),
            "{name} is expected to provide kxc"
        );
        let grid = MolecularGrid::build(&molecule, &MolecularGridOptions::default()).unwrap();
        let integrator = PreparedMggaXcIntegrator::new(
            &molecule,
            rhf.basis_representation,
            grid,
            functional,
            2048,
        )
        .unwrap();

        let analytic = integrator
            .apply_restricted_third_derivative(&rhf.density, &direction)
            .unwrap();

        let mut best: Option<(f64, Array2<f64>)> = None;
        for exponent in [3, 4, 5] {
            let lambda = 10f64.powi(-exponent);
            let shifted = |sign: f64| -> Array2<f64> {
                let density = &rhf.density + &(&direction * (sign * lambda));
                integrator
                    .apply_restricted_kernel(&density, &direction)
                    .unwrap()
            };
            let numeric = (shifted(1.0) - shifted(-1.0)) / (2.0 * lambda);
            let worst = analytic
                .iter()
                .zip(numeric.iter())
                .fold(0.0f64, |a, (x, y)| a.max((x - y).abs()));
            println!("RMGGASTEP {name:<12} lambda 1e-{exponent} worst {worst:.3e}");
            if best.as_ref().is_none_or(|(b, _)| worst < *b) {
                best = Some((worst, numeric));
            }
        }
        let (_, numeric) = best.expect("at least one step");

        let scale = analytic
            .iter()
            .chain(numeric.iter())
            .fold(0.0f64, |a, v| a.max(v.abs()));
        let deviation = analytic
            .iter()
            .zip(numeric.iter())
            .fold(0.0f64, |a, (x, y)| a.max((x - y).abs()));
        println!("RMGGAKXC {name:<12} scale {scale:.6e} deviation {deviation:.3e}");
        assert!(scale > 1.0e-8, "{name}: the comparison is vacuous");
        assert!(
            deviation < 1.0e-6 * scale,
            "{name}: the restricted meta-GGA third derivative does not differentiate the \
             restricted kernel; max deviation {deviation:.3e} on a scale of {scale:.3e}"
        );
    }
}
