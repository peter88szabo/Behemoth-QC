//! The analytic CI-relaxed Hessian product against a central difference of
//! the fully re-optimised gradient.

use anyhow::Result;
use ndarray::Array2;

use super::driver::{ci_options_for, densities_for, solve_for};
use super::generalised_fock::{orbital_gradient, OrbitalGradientInput};
use super::relaxed_hessian_product::RelaxedHessian;
use super::rotation_space::{max_abs, RotationSpace};
use super::stability::StabilityAction;
use crate::correlation::casci::AbInitioCasciActiveSpace;
use crate::correlation::casscf::{restricted_casscf, CasscfOptions};
use crate::correlation::xtb_correlation_methods::casci::CasciOptions;
use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfOptions};
use crate::molecule::Molecule;
use crate::solver::orbital_rotation::matrix_exponential;

#[test]
fn analytic_relaxed_products_match_a_reoptimised_central_difference() -> Result<()> {
    let mut molecule = Molecule::new(
        "3
H2O
O 0.000000 0.000000 0.000000
H 0.000000 0.757000 0.587000
H 0.000000 -0.757000 0.587000
",
    )
    .charge(0)
    .multi(1)
    .basis("6-31g");
    let rhf = restricted_hartree_fock(&mut molecule, &RhfOptions { verbosity: 0, ..RhfOptions::default() })?;
    let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let mut ci = CasciOptions { build_dense_hamiltonian: false, ..CasciOptions::default() };
    ci.davidson.tolerance = 1.0e-12;
    let options = CasscfOptions {
        active_space: AbInitioCasciActiveSpace::new(vec![3, 4, 5, 6]),
        ci,
        stability: StabilityAction::Off,
        adaptive_ci_tolerance: false,
        verbosity: 0,
        ..CasscfOptions::default()
    };
    let converged = restricted_casscf(&rhf, eris, &options)?;
    let orbitals = converged.molecular_orbitals.clone();
    let ci_options = ci_options_for(&options);
    let base = solve_for(&orbitals, &rhf, eris, &options, &ci_options, None)?;
    let (rdms, _, _) = densities_for(&base, &options)?;
    let space = RotationSpace::with_frozen(orbitals.ncols(), &[], &base.inactive, &base.active);
    let ci_vector = base.ci_vectors.column(0).to_vec();
    let relaxed = RelaxedHessian::new(
        &space, &rhf, eris, &options, &orbitals, &base.inactive, &base.active, &ci_vector, &base.determinants, &rdms,
    )?
    .expect("single state");

    // Reference: CI re-solved to 1e-12 at C exp(+-hX), central difference.
    let relaxed_gradient = |coefficients: &Array2<f64>| -> Result<Array2<f64>> {
        let solved = solve_for(coefficients, &rhf, eris, &options, &ci_options, Some(&base))?;
        let (r, _, _) = densities_for(&solved, &options)?;
        Ok(orbital_gradient(
            &OrbitalGradientInput {
                molecular_orbitals: coefficients,
                core_hamiltonian: &rhf.core_hamiltonian,
                ao_eris: eris,
                inactive: &solved.inactive,
                active: &solved.active,
            },
            &r.one_particle,
            &r.two_particle,
        )?
        .gradient)
    };
    let g0 = relaxed_gradient(&orbitals)?;
    let n = space.dimension();
    let vectors: Vec<Vec<f64>> = (0..3)
        .map(|k| (0..n).map(|i| ((i * (k + 3) + 7 * k) as f64 * 0.731).sin()).collect())
        .collect();
    let mut products = Vec::new();
    let mut central = RelaxedHessian::new(
        &space, &rhf, eris, &options, &orbitals, &base.inactive, &base.active, &ci_vector, &base.determinants, &rdms,
    )?
    .expect("single state");
    central.central = true;
    for v in &vectors {
        let analytic = relaxed.apply(v)?;
        let analytic_central = central.apply(v)?;
        let h = 3.0e-4 / max_abs(v);
        let x = space.unpack(v);
        let plus = relaxed_gradient(&orbitals.dot(&matrix_exponential(&(&x * h))))?;
        let minus = relaxed_gradient(&orbitals.dot(&matrix_exponential(&(&x * -h))))?;
        let commutator = g0.dot(&x) - x.dot(&g0);
        let reference = space.pack(&((plus - minus) / (2.0 * h) - commutator * 0.5));
        let scale = reference.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let error = analytic.iter().zip(&reference).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        let error_central = analytic_central.iter().zip(&reference).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        println!(
            "  |H v| {scale:.4e}, max |analytic - reference|: forward {error:.3e} ({:.1e} rel), central {error_central:.3e} ({:.1e} rel)",
            error / scale,
            error_central / scale
        );
        assert!(error_central < 1.0e-5 * scale, "central relaxed product off by {error_central:.2e}");
        assert!(error < 1.0e-3 * scale, "relaxed product off by {error:.2e} (scale {scale:.2e})");
        products.push(analytic);
    }
    // Symmetry: v1.(H v2) = v2.(H v1)
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let (a, b) = (dot(&vectors[0], &products[1]), dot(&vectors[1], &products[0]));
    println!("  symmetry: v0.Hv1 {a:.8e}  v1.Hv0 {b:.8e}");
    assert!((a - b).abs() < 1.0e-3 * a.abs().max(b.abs()));
    let stats = relaxed.statistics();
    println!("  {} products, {} CI response iterations", stats.products, stats.response_iterations);
    Ok(())
}
