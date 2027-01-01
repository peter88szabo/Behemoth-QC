//! Pointwise and integrated exchange tests for transverse LDA response.

use super::*;
use crate::correlation::dft::functionals::{LdaFunctional, LibxcLda};
use crate::correlation::dft::{GridPruning, MolecularGridOptions};

/// Dirac exchange has vσ = −(6/π)^(1/3) ρσ^(1/3) in Hartree. Divide
/// the difference of cubes algebraically so this reference does not
/// subtract nearly equal potentials at the numerical switch.
fn analytic(a: f64, b: f64) -> f64 {
    let (x, y) = (a.cbrt(), b.cbrt());
    -(6.0 / std::f64::consts::PI).cbrt() / (x * x + x * y + y * y)
}

/// At a:b = 8:1 the old absolute switch gave 35/24 of the correct
/// answer for t = 1e-6. Preserve the same fractional polarisation over
/// ten orders of magnitude, then check both sides of the relative switch.
#[test]
fn exchange_keeps_its_polarization_in_the_density_tail() -> Result<()> {
    let f = LibxcLda::new("lda_x")?;
    for t in [1.0, 1e-3, 1e-6, 1e-8, 1e-10] {
        let d = UNPOLARIZED_THRESHOLD;
        let a = [8. * t, t, t, t * (1. + 0.99 * d), t * (1. + 1.01 * d), 0.];
        let b = [t, 8. * t, t, t * (1. - 0.99 * d), t * (1. - 1.01 * d), 0.];
        let mut got = [0.; 6];
        lda_spin_flip_kernel(&f, &a, &b, &mut got)?;
        for i in 0..5 {
            let exact = analytic(a[i], b[i]);
            assert!(
                (got[i] / exact - 1.).abs() < 1e-8,
                "t={t} i={i}, {} vs {exact}",
                got[i]
            );
        }
        assert_eq!(got[5], 0.);
        println!(
            "SFTAIL t={t:.1e} computed={:.12e} exact={:.12e}",
            got[0],
            analytic(a[0], b[0])
        );
    }
    Ok(())
}

/// At a fully polarised point use the actual functional's endpoint
/// convention. No singular longitudinal kernel enters the quotient.
#[test]
fn vacant_spin_uses_the_evaluated_potentials() -> Result<()> {
    let f = LibxcLda::new("lda_x")?;
    for a in [1., 1e-6, 1e-10] {
        let v = f.evaluate(a, 0.);
        let expected = (v.potential_alpha - v.potential_beta) / a;
        let mut got = [0.; 2];
        lda_spin_flip_kernel(&f, &[a, 0.], &[0., a], &mut got)?;
        assert!(got
            .iter()
            .all(|v| v.is_finite() && (v / expected - 1.).abs() < 1e-10));
    }
    for bad in [-1e-9, f64::INFINITY, f64::NAN] {
        assert!(lda_spin_flip_kernel(&f, &[bad], &[0.], &mut [0.]).is_err());
    }
    Ok(())
}

/// Integrate one AO product on a hydrogen grid. The outer 6-31G s
/// function φ carries model spin densities 8φ²/9 and φ²/9. Multiplying
/// the exact kernel by φ⁴ gives −(6/π)^(1/3) 9^(2/3) |φ|^(8/3)/7.
/// This tests the assembly on a real diffuse tail without an SCF or a
/// spin-purity assumption. The common quadrature cancels grid error.
#[test]
fn integrated_exchange_matches_the_analytic_tail() -> Result<()> {
    let molecule = Molecule::new("H 0 0 0").basis("6-31g").multi(2);
    let rep = RhfBasisRepresentation::Cartesian;
    let basis = PreparedAoBasis::new(&molecule, rep)?;
    let grid = MolecularGrid::build(
        &molecule,
        &MolecularGridOptions {
            radial_points: 50,
            angular_points: 110,
            pruning: GridPruning::None,
            weight_cutoff: 0.,
            ..Default::default()
        },
    )?;
    let n = basis.number_of_aos();
    let mut column = Array2::zeros((n, 1));
    column[(n - 1, 0)] = 1.;
    let density = column.dot(&column.t());
    let f = LibxcLda::new("lda_x")?;
    let matrix = lda_spin_flip_xc_matrix(
        &molecule,
        rep,
        &grid,
        &f,
        &(&density * (8. / 9.)),
        &(&density * (1. / 9.)),
        &column,
        &column,
    )?;
    let ao = basis.evaluate_batch(grid.batch(0..grid.len()));
    let mut exact = 0.;
    let mut old = 0.;
    for (&w, &v) in grid.weights().iter().zip(ao.row(n - 1)) {
        let rho = v * v;
        let contribution = w * analytic(8. / 9., 1. / 9.) * rho.powf(4. / 3.);
        exact += contribution;
        old += if 7. * rho / 9. <= 1e-5 {
            contribution * (35. / 24.)
        } else {
            contribution
        };
    }
    println!(
        "SFINTEGRAL computed={:.12e} exact={exact:.12e} old_switch={old:.12e}",
        matrix[(0, 0)]
    );
    assert!((matrix[(0, 0)] - exact).abs() < 1e-9);
    assert!((old - exact).abs() > 1e-8);
    // A genuinely negative input is not a vacuum. Finite, excessive
    // orbital amplitudes must also fail if their products overflow.
    let error = lda_spin_flip_xc_matrix(
        &molecule,
        rep,
        &grid,
        &f,
        &(-&density),
        &density,
        &column,
        &column,
    )
    .unwrap_err();
    assert!(error.to_string().contains("negative spin density"));
    let huge = &column * 1e200;
    assert!(
        lda_spin_flip_xc_matrix(&molecule, rep, &grid, &f, &density, &density, &huge, &huge,)
            .is_err()
    );
    Ok(())
}

/// Measure the effect on complete spin-flip roots, with one shared UKS
/// determinant, basis and quadrature for both models. Reconstruct the
/// historical *absolute* switch here only. The comparison with a diagonal
/// matrix in the separate ORCA check cannot determine this difference.
#[test]
#[ignore = "triplet CH2 UKS and two complete spin-flip spectra on two grids"]
fn molecular_effect_of_the_dilute_spin_flip_switch() -> Result<()> {
    for (radial, angular) in [(75, 302), (99, 590)] {
        compare_methylene_spectra(radial, angular)?;
    }
    Ok(())
}

/// Use one freshly converged determinant per unpruned quadrature. Within
/// each pair the transverse switch is the only change. Energies are in Eh.
fn compare_methylene_spectra(radial: usize, angular: usize) -> Result<()> {
    use crate::correlation::dft::functionals::LibxcLdaPair;
    use crate::correlation::dft::{unrestricted_kohn_sham_lda_with_functional, RksOptions};
    let mut m = Molecule::new(
        "3
CH2
C 0 0 0
H 0 0.9914 -0.4215
H 0 -0.9914 -0.4215
",
    )
    .charge(0)
    .multi(3)
    .basis("def2-svp");
    let options = RksOptions {
        basis_representation: RhfBasisRepresentation::Spherical,
        grid: MolecularGridOptions {
            radial_points: radial,
            angular_points: angular,
            pruning: GridPruning::None,
            ..Default::default()
        },
        energy_tolerance: 1e-10,
        density_tolerance: 1e-9,
        verbosity: 0,
        ..Default::default()
    };
    let f = LibxcLdaPair::new("lda_x", "lda_c_vwn")?;
    let r =
        unrestricted_kohn_sham_lda_with_functional(&mut m, &options, f.clone(), "lda_x+lda_c_vwn")?;
    let grid = MolecularGrid::build(&m, &options.grid)?;
    let basis = PreparedAoBasis::new(&m, r.basis_representation)?;
    let occ = r
        .alpha_molecular_orbitals
        .slice(ndarray::s![.., ..r.alpha_electrons])
        .to_owned();
    let vir = r
        .beta_molecular_orbitals
        .slice(ndarray::s![.., r.beta_electrons..])
        .to_owned();
    let mut corrected = lda_spin_flip_xc_matrix(
        &m,
        r.basis_representation,
        &grid,
        &f,
        &r.alpha_density,
        &r.beta_density,
        &occ,
        &vir,
    )?;
    let dim = occ.ncols() * vir.ncols();
    let mut old = Array2::<f64>::zeros((dim, dim));

    // Rebuild X diag(w f_old) Xᵀ with the old kernel at the actual spin
    // densities, retaining signed weights. Keep the matrix dimensions and
    // occupied-major order identical to the production routine.
    for start in (0..grid.len()).step_by(256) {
        let end = (start + 256).min(grid.len());
        let points = end - start;
        let phi = basis.evaluate_batch(grid.batch(start..end));
        let density = |d: &Array2<f64>| {
            let p = d.dot(&phi);
            (0..points)
                .map(|g| {
                    (0..phi.nrows())
                        .map(|mu| phi[(mu, g)] * p[(mu, g)])
                        .sum::<f64>()
                        .max(0.)
                })
                .collect::<Vec<_>>()
        };
        let a = density(&r.alpha_density);
        let b = density(&r.beta_density);
        let mut v = vec![LdaOutput::default(); points];
        let mut k = vec![LdaKernelOutput::default(); points];
        f.evaluate_batch(&a, &b, &mut v);
        f.evaluate_kernel_batch(&a, &b, &mut k)?;
        let ca = occ.t().dot(&phi);
        let cb = vir.t().dot(&phi);
        let products = Array2::from_shape_fn((dim, points), |(ia, g)| {
            ca[(ia / vir.ncols(), g)] * cb[(ia % vir.ncols(), g)]
        });
        let mut weighted = products.clone();
        for g in 0..points {
            let m = a[g] - b[g];
            let value = if m.abs() > 1e-5 {
                (v[g].potential_alpha - v[g].potential_beta) / m
            } else {
                0.5 * (k[g].alpha_alpha - 2. * k[g].alpha_beta + k[g].beta_beta)
            };
            assert!(value.is_finite());
            weighted
                .column_mut(g)
                .mapv_inplace(|x| x * (value * grid.weights()[start + g]));
        }
        old += &weighted.dot(&products.t());
    }

    // The projected spin-lowering direction has components ⟨iα|aβ⟩.
    // Spin contamination and the TDA projection limit its accuracy as a
    // zero mode. A scale test checks the kernel's sign and normalization
    // without demanding an exact zero from this finite-basis determinant.
    let overlaps = occ.t().dot(&r.overlap).dot(&vir);
    let mut lowering =
        ndarray::Array1::from_shape_fn(dim, |ia| overlaps[(ia / vir.ncols(), ia % vir.ncols())]);
    let norm = lowering.dot(&lowering).sqrt();
    assert!(norm > 0.0);
    lowering /= norm;
    let interaction = corrected.dot(&lowering);

    // LDA carries no exact exchange. The common diagonal is ε_aβ−ε_iα.
    // Report energies relative to the high-spin determinant and differences
    // from the lowest spin-flip state separately. The latter cancel any
    // uniform shift of the roots. This test makes no general error estimate.
    for ia in 0..dim {
        let gap = r.beta_orbital_energies[r.beta_electrons + ia % vir.ncols()]
            - r.alpha_orbital_energies[ia / vir.ncols()];
        corrected[(ia, ia)] += gap;
        old[(ia, ia)] += gap;
    }
    let residual = corrected.dot(&lowering);
    let error = |scale: f64| {
        let r = &residual + &(&interaction * (scale - 1.0));
        r.dot(&r).sqrt()
    };
    let (half, unit, twice) = (error(0.5), error(1.), error(2.));
    println!("SFSCALE {radial}/{angular} half={half:.6e} unit={unit:.6e} double={twice:.6e}");
    assert!(unit < 0.25 * half.min(twice));
    let algebra = LinAlg::new(Backend::Auto)?;
    let (now, _) = algebra.eigh(&corrected)?;
    let (previous, _) = algebra.eigh(&old)?;
    let mut peak = 0.0_f64;
    for i in 0..6 {
        let delta = now[i] - previous[i];
        let gap_delta = (now[i] - now[0]) - (previous[i] - previous[0]);
        assert!(delta.is_finite() && gap_delta.is_finite());
        peak = peak.max(delta.abs());
        println!("SFMETHYLENE {radial}/{angular} root={} old={:.12e} new={:.12e} delta={delta:.6e} gap_delta={gap_delta:.6e}",i+1,previous[i],now[i]);
    }
    assert!(peak > 1e-12, "this fixture no longer resolves the switch");
    assert!(
        now[0].abs() < 5e-3,
        "the spin-lowered triplet should be near zero"
    );
    Ok(())
}
