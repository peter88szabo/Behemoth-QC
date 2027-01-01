//! The collinear spin-flip kernel, at its two limits and across the switch.
//!
//! The kernel is a quotient that becomes 0/0 over most of a molecule, so the
//! tests here are about exactly that: the polarised branch against the
//! quotient it claims to be, the unpolarised branch against the derivative it
//! claims to be, and the two against each other where they meet.

use super::functionals::{
    LdaFunctional, LdaKernelFunctional, LdaKernelOutput, LdaOutput, LibxcLdaPair,
};
use super::spin_flip_kernel::lda_spin_flip_kernel;

const SPEC: (&str, &str) = ("lda_x", "lda_c_vwn");

fn functional() -> LibxcLdaPair {
    LibxcLdaPair::new(SPEC.0, SPEC.1).expect("the LDA pair must be available")
}

/// At a spin-polarised point the kernel is the quotient it is defined to be.
///
/// Checked against `v_alpha` and `v_beta` evaluated separately, so a slip in
/// which potential is subtracted from which -- a sign error that would make
/// the kernel repel rather than bind -- shows up immediately.
#[test]
fn a_polarised_point_matches_the_quotient() {
    let f = functional();
    let rho_alpha = vec![0.31, 0.08, 1.4];
    let rho_beta = vec![0.17, 0.02, 0.9];
    let mut kernel = vec![0.0; 3];
    lda_spin_flip_kernel(&f, &rho_alpha, &rho_beta, &mut kernel).unwrap();

    let mut potentials = vec![LdaOutput::default(); 3];
    f.evaluate_batch(&rho_alpha, &rho_beta, &mut potentials);
    for point in 0..3 {
        let expected = (potentials[point].potential_alpha - potentials[point].potential_beta)
            / (rho_alpha[point] - rho_beta[point]);
        assert!(
            (kernel[point] - expected).abs() < 1e-12,
            "point {point}: {} vs {expected}",
            kernel[point]
        );
        // Exchange is more attractive for the majority spin, so the kernel
        // binds rather than repels.
        assert!(
            kernel[point] < 0.0,
            "the spin-flip kernel must be negative where the density is polarised, got {}",
            kernel[point]
        );
    }
}

/// At an unpolarised point the kernel is the second-derivative limit.
///
/// `rho_alpha = rho_beta` exactly, where the quotient is 0/0 and only the
/// limit exists.
#[test]
fn an_unpolarised_point_matches_the_second_derivative_limit() {
    let f = functional();
    let rho = vec![0.25, 0.7, 1.1];
    let mut kernel = vec![0.0; 3];
    lda_spin_flip_kernel(&f, &rho, &rho, &mut kernel).unwrap();

    let mut kernels = vec![LdaKernelOutput::default(); 3];
    f.evaluate_kernel_batch(&rho, &rho, &mut kernels).unwrap();
    for point in 0..3 {
        let expected = 0.5
            * (kernels[point].alpha_alpha - 2.0 * kernels[point].alpha_beta
                + kernels[point].beta_beta);
        assert!(
            (kernel[point] - expected).abs() < 1e-12,
            "point {point}: {} vs {expected}",
            kernel[point]
        );
        assert!(
            kernel[point].is_finite(),
            "the unpolarised limit must be finite, not 0/0"
        );
    }
}

/// At fixed total density the spin-symmetric quotient is even in ζ.
/// Each decade closer to zero reduces its leading O(ζ²) change by
/// about a factor of 100 until floating-point cancellation intervenes.
#[test]
fn the_quotient_converges_quadratically_onto_the_limit() {
    let f = functional();
    const RHO: f64 = 0.4;
    let mut limit = vec![0.0; 1];
    lda_spin_flip_kernel(&f, &[RHO], &[RHO], &mut limit).unwrap();

    println!("  polarisation        kernel        limit      relative   ratio");
    let mut previous: Option<f64> = None;
    for exponent in 2..=4 {
        let s = 10f64.powi(-exponent);
        let mut value = vec![0.0; 1];
        lda_spin_flip_kernel(&f, &[RHO + 0.5 * s], &[RHO - 0.5 * s], &mut value).unwrap();
        let relative = (value[0] - limit[0]).abs() / limit[0].abs();
        let ratio = previous.map(|p: f64| p / relative).unwrap_or(f64::NAN);
        println!(
            "  {s:>12.1e}   {:>11.6}   {:>10.6}   {relative:>11.2e}   {ratio:>6.1}",
            value[0], limit[0]
        );
        if let Some(p) = previous {
            // Quadratic: each decade of s improves the agreement a
            // hundredfold. Anything else means the limit is not the quotient's
            // limit.
            let ratio = p / relative;
            assert!(
                (ratio - 100.0).abs() / 100.0 < 0.2,
                "expected hundredfold improvement per decade, got {ratio:.1}"
            );
        }
        previous = Some(relative);
    }
    assert!(
        previous.unwrap() < 1.0e-8,
        "by 1e-4 polarisation the quotient should sit within 1e-8 of the limit"
    );
}

/// Bound the numerical change just across the relative switch for this
/// functional and density. The near-zero branch drops terms of order ζ²,
/// so the two expressions need not be exactly equal at a finite threshold.
#[test]
fn the_branches_agree_at_the_switch() {
    let f = functional();
    const RHO: f64 = 0.4;
    // Just above and just below the threshold, so the two evaluations take
    // different branches.
    const THRESHOLD: f64 = 2.0 * RHO * super::spin_flip_kernel::UNPOLARIZED_THRESHOLD;
    let mut above = vec![0.0; 1];
    let s = THRESHOLD * 1.01;
    lda_spin_flip_kernel(&f, &[RHO + 0.5 * s], &[RHO - 0.5 * s], &mut above).unwrap();
    let mut below = vec![0.0; 1];
    let s = THRESHOLD * 0.99;
    lda_spin_flip_kernel(&f, &[RHO + 0.5 * s], &[RHO - 0.5 * s], &mut below).unwrap();

    let jump = (above[0] - below[0]).abs() / below[0].abs();
    println!("  across the switch: {} vs {}, relative jump {jump:.2e}", above[0], below[0]);
    assert!(
        jump < 1.0e-9,
        "the switch between branches must be invisible; the jump is {jump:.2e}"
    );
}

/// Mismatched input is refused rather than read past the end.
#[test]
fn mismatched_input_is_refused() {
    let f = functional();
    let mut kernel = vec![0.0; 2];
    assert!(lda_spin_flip_kernel(&f, &[0.3], &[0.1], &mut kernel).is_err());
    assert!(lda_spin_flip_kernel(&f, &[0.3, 0.2], &[0.1], &mut kernel).is_err());
}

/// Probe: does the recombined numerator vanish as `m^2`?
///
/// The gradient-corrected spin-flip kernel needs
///
/// ```text
/// W0 = A/m - (D . grad m)/m^2  =  [ A m - D . grad m ] / m^2
/// ```
///
/// and the second form is only useful if the numerator is `O(m^2)`. Both `A`
/// and `D` are individually `O(m)`, so `A m` and `D . grad m` are each
/// `O(m^2)` *provided* `grad m` does not itself blow up -- which is exactly
/// the question, since the trouble is on the nodal surface where `m -> 0` with
/// `grad m` finite.
///
/// The probe bins real grid points by `|m|` and reports the numerator scaled
/// by `m^2`. If that ratio settles to a finite value as `|m|` falls, the
/// `1/m^2` obstacle dissolves and the gradient kernel is ordinary work. If it
/// grows like `1/m`, a regularisation is genuinely needed.
#[test]
#[ignore = "probe"]
fn probe_recombined_numerator_scaling() {
    use super::functionals::{GgaFunctional, GgaOutput, LibxcGgaPair};
    use super::ao_grid::PreparedAoBasis;
    use super::{GridPruning, MolecularGrid, MolecularGridOptions, RksOptions};
    use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
    use crate::molecule::Molecule;

    const GEOMETRY: &str = "\
C 0.0000000 0.0000000 0.0000000
H 0.0000000 0.9914000 -0.4215000
H 0.0000000 -0.9914000 -0.4215000";
    let mut molecule = Molecule::new(GEOMETRY).charge(0).multi(3).basis("def2-svp");
    let options = RksOptions {
        basis_representation: RhfBasisRepresentation::Spherical,
        grid: MolecularGridOptions {
            pruning: GridPruning::None,
            ..MolecularGridOptions::default()
        },
        verbosity: 0,
        ..RksOptions::default()
    };
    let functional = LibxcGgaPair::new("gga_x_pbe", "gga_c_pbe").unwrap();
    let reference = molecule
        .density_functional_unrestricted_libxc(&options, "gga_x_pbe+gga_c_pbe")
        .expect("the triplet PBE reference must converge");
    let grid = MolecularGrid::build(&molecule, &options.grid).unwrap();
    let basis = PreparedAoBasis::new(&molecule, reference.basis_representation).unwrap();
    let n = basis.number_of_aos();

    // Collect (|m|, numerator, m^2) over the whole grid.
    let mut samples: Vec<(f64, f64, f64)> = Vec::new();
    const BATCH: usize = 256;
    for start in (0..grid.len()).step_by(BATCH) {
        let end = (start + BATCH).min(grid.len());
        let points = end - start;
        let ao = basis.evaluate_batch_with_gradient(grid.batch(start..end));

        let field = |density: &ndarray::Array2<f64>| -> (Vec<f64>, [Vec<f64>; 3]) {
            let contracted = density.dot(&ao.values);
            let value: Vec<f64> = (0..points)
                .map(|p| (0..n).map(|mu| ao.values[(mu, p)] * contracted[(mu, p)]).sum())
                .collect();
            // grad rho = 2 sum_munu P chi_mu grad chi_nu
            let gradient = std::array::from_fn(|axis| {
                (0..points)
                    .map(|p| {
                        2.0 * (0..n)
                            .map(|mu| ao.gradient[axis][(mu, p)] * contracted[(mu, p)])
                            .sum::<f64>()
                    })
                    .collect::<Vec<f64>>()
            });
            (value, gradient)
        };
        let (rho_a, grad_a) = field(&reference.alpha_density);
        let (rho_b, grad_b) = field(&reference.beta_density);

        for p in 0..points {
            let (ra, rb) = (rho_a[p].max(0.0), rho_b[p].max(0.0));
            if ra + rb < 1.0e-8 {
                continue;
            }
            let ga: [f64; 3] = std::array::from_fn(|axis| grad_a[axis][p]);
            let gb: [f64; 3] = std::array::from_fn(|axis| grad_b[axis][p]);
            let dot = |x: [f64; 3], y: [f64; 3]| x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
            let out: GgaOutput =
                functional.evaluate(ra, rb, dot(ga, ga), dot(ga, gb), dot(gb, gb));

            let m = ra - rb;
            let grad_m: [f64; 3] = std::array::from_fn(|axis| ga[axis] - gb[axis]);
            let a_term = out.potential_alpha - out.potential_beta;
            // D = 2 f_saa grad_a - 2 f_sbb grad_b + f_sab (grad_b - grad_a)
            let d: [f64; 3] = std::array::from_fn(|axis| {
                2.0 * out.potential_sigma_aa * ga[axis] - 2.0 * out.potential_sigma_bb * gb[axis]
                    + out.potential_sigma_ab * (gb[axis] - ga[axis])
            });
            let numerator = a_term * m - dot(d, grad_m);
            samples.push((m.abs(), numerator, m * m));
        }
    }

    samples.sort_by(|x, y| x.0.total_cmp(&y.0));
    println!("  {} grid points with density", samples.len());
    println!();
    println!("      |m| range          points     mean |N|      mean m^2    mean |N|/m^2");
    // Decade bins in |m|.
    for exponent in (-9..0).rev() {
        let low = 10f64.powi(exponent);
        let high = 10f64.powi(exponent + 1);
        let bin: Vec<&(f64, f64, f64)> = samples
            .iter()
            .filter(|(m, _, _)| *m >= low && *m < high)
            .collect();
        if bin.is_empty() {
            continue;
        }
        let count = bin.len() as f64;
        let mean_n: f64 = bin.iter().map(|(_, nn, _)| nn.abs()).sum::<f64>() / count;
        let mean_m2: f64 = bin.iter().map(|(_, _, m2)| m2).sum::<f64>() / count;
        let mean_ratio: f64 =
            bin.iter().map(|(_, nn, m2)| nn.abs() / m2).sum::<f64>() / count;
        println!(
            "  [{low:.0e}, {high:.0e})   {:>8}   {mean_n:>10.3e}   {mean_m2:>10.3e}   {mean_ratio:>12.3e}",
            bin.len()
        );
    }
    println!();
    println!(
        "  If the last column settles, [A m - D.grad m]/m^2 is finite and the 1/m^2 obstacle"
    );
    println!("  dissolves. If it grows by ten per decade, the numerator is only O(m).");
}
