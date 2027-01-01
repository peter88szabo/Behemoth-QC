//! Regression controls for the user-selectable RKS solver. All three
//! numerical checks compare the *parent* functional, including its response.
use super::*;
use crate::correlation::dft::{GridLevel, GridPruning};

const WATER: &str = "3
water
O 0.000 0.000 0.000
H 0.757 0 0.587
H -0.757 0 0.587
";

/// Small, reproducible molecular control. Default (Old) and corrected runs
/// start separately from the same atomic guess in the same AO basis.
fn options() -> RksOptions {
    RksOptions {
        verbosity: 0,
        grid: MolecularGridOptions::from_level(GridLevel::Standard),
        max_memory_mb: 800,
        ..RksOptions::default()
    }
}

#[test]
fn corrected_grid_is_optional_and_respects_parent_orders_and_memory() -> Result<()> {
    let mut o = options();
    assert_eq!(o.corrected_grid, None);
    assert_eq!(o.grid.pruning, GridPruning::amg_default());
    assert_eq!(split_budget(800, &o)?, (800, 0));
    o.corrected_grid = Some(CorrectedGrid::Auto);
    let (a, b) = split_budget(800, &o)?;
    assert!(a > 0 && b > 0 && a + b == 800);
    assert!(split_budget(1, &o).is_err());
    for (n, r, a) in [
        (4, 14, 26),
        (23, 14, 26),
        (24, 13, 26),
        (42, 14, 14),
        (60, 10, 14),
        (68, 9, 14),
        (150, 9, 14),
    ] {
        let q = CorrectedGrid::Auto.compact_rule(&o.grid, n)?;
        assert_eq!((q.radial_points, q.angular_points), (r, a));
        assert_eq!(q.pruning, GridPruning::None);
    }
    o.grid.pruning = GridPruning::None;
    o.grid.radial_points = 8;
    o.grid.angular_points = 14;
    let q = CorrectedGrid::Auto.compact_rule(&o.grid, 4)?;
    assert_eq!((q.radial_points, q.angular_points), (8, 14));
    for (r, a) in [(0, 14), (5, 13), (9, 14), (8, 26)] {
        o.corrected_grid = Some(CorrectedGrid::Fixed {
            radial_points: r,
            angular_points: a,
        });
        assert!(o.validate().is_err());
    }
    Ok(())
}

/// A fallback must still give the same physical energy and stable occupied
/// subspace. Validate the public result and the last physical history row.
fn same_solution(old: &RksResult, new: &RksResult, o: &RksOptions) {
    assert!(old.timings.corrected_grid.is_none());
    let stats = new.timings.corrected_grid.unwrap();
    assert!(stats.pilot_iterations > 0 && stats.pilot_iterations <= PILOT_STEPS);
    assert!(stats.compact_iterations > 0);
    assert!(stats.compact_points < old.grid_points);
    assert_eq!(old.grid_points, new.grid_points);
    assert_eq!(new.history.len(), new.iterations);
    for (i, row) in new.history.iter().enumerate() {
        assert_eq!(row.iteration, i + 1);
    }
    let last = new.history.last().unwrap();
    assert!(new.converged && last.commutator_rms < o.orbital_gradient_tolerance);
    assert!(last.energy_change < o.energy_tolerance && last.density_rms < o.density_tolerance);
    assert!((old.total_energy - new.total_energy).abs() < 5e-10);
    assert!((new.total_energy - last.total_energy).abs() < 5e-12);
    assert!((old.integrated_electron_count - new.integrated_electron_count).abs() < 1e-8);
    assert!((old.xc_energy - new.xc_energy).abs() < 2e-6);
    for (x, y) in old.orbital_energies.iter().zip(&new.orbital_energies) {
        assert!((x - y).abs() < 3e-6);
    }
    for (x, y) in old.kohn_sham_matrix.iter().zip(&new.kohn_sham_matrix) {
        assert!((x - y).abs() < 3e-6);
    }
}

#[test]
fn corrected_grid_lda_and_stored_or_direct_pbe_recover_parent() -> Result<()> {
    let water = || Molecule::new(WATER).basis("sto-3g");
    for (lda, direct) in [(true, false), (false, false), (false, true)] {
        let mut o = options();
        o.use_integral_direct_fock = direct;
        let energy = |o: &RksOptions| {
            if lda {
                restricted_kohn_sham_lda(&mut water(), o)
            } else {
                restricted_kohn_sham_pbe(&mut water(), o)
            }
        };
        let old = energy(&o)?;
        o.corrected_grid = Some(CorrectedGrid::Auto);
        let new = energy(&o)?;
        same_solution(&old, &new, &o);
        assert!(!new.timings.corrected_grid.unwrap().parent_fallback);
    }
    Ok(())
}

#[cfg(feature = "libxc")]
#[test]
fn corrected_grid_rijk_hybrid_and_meta_gradients_recover_parent() -> Result<()> {
    use crate::correlation::dft::functionals::{LibxcHybridGga, LibxcMggaPair};
    use crate::correlation::dft::rks::{
        restricted_kohn_sham_hybrid_gga_gradient, restricted_kohn_sham_mgga_gradient,
    };
    for hybrid in [false, true] {
        let mut o = options();
        o.two_electron_mode = DftTwoElectronMode::Rijk(Default::default());
        let gradient = |opt: &RksOptions| {
            let mut m = Molecule::new(WATER).basis("def2-svp");
            if hybrid {
                restricted_kohn_sham_hybrid_gga_gradient(
                    &mut m,
                    opt,
                    LibxcHybridGga::new("hyb_gga_xc_pbeh")?,
                    "PBE0",
                    0.25,
                )
            } else {
                restricted_kohn_sham_mgga_gradient(
                    &mut m,
                    opt,
                    LibxcMggaPair::new("mgga_x_r2scan", "mgga_c_r2scan")?,
                    "r2SCAN",
                )
            }
        };
        let old = gradient(&o)?;
        o.corrected_grid = Some(CorrectedGrid::Fixed {
            radial_points: 10,
            angular_points: 26,
        });
        let new = gradient(&o)?;
        same_solution(&old.rks, &new.rks, &o);
        let stats = new.rks.timings.corrected_grid.unwrap();
        assert!(stats.compact_points <= 3 * 10 * 26);
        assert!(!stats.parent_fallback && stats.parent_checks >= 2);
        // dE/dR is Hartree/bohr, including parent weight and point motion.
        for (u, v) in old
            .gradient
            .iter()
            .flatten()
            .zip(new.gradient.iter().flatten())
        {
            assert!((u - v).abs() < 1e-7, "parent dE/dR: {u} vs {v}");
        }
    }
    Ok(())
}

/// Replacing the corrected compact build also computes the next affine term.
/// Compare that update with an explicit re-integration of the bare rule.
/// In particular, a shared nonlocal term must not leak into the correction.
#[test]
fn corrected_grid_refresh_matches_fresh_calibration() {
    use ndarray::array;
    let xc = |xc_energy, xc_matrix| XcIntegrationResult {
        xc_energy,
        xc_matrix,
        integrated_electron_count: 2.,
        timings: Default::default(),
    };
    let mut term = ReferenceDifference {
        dv: array![[0.1, 0.02], [0.02, -0.5]],
        offset: -0.23,
    };
    let d = array![[1., 1.], [1., 1.]];
    let a = xc(-0.88, array![[-0.3, 0.05], [0.05, -0.55]]);
    let q = xc(-0.85, array![[-0.42, 0.02], [0.02, -0.48]]);
    let expected = ReferenceDifference::new(&d, &a, &q);
    let common = array![[0.12, 0.04], [0.04, 0.01]];
    let mut b = KohnShamBuild {
        nonlocal_correlation_energy: 0.12,
        coulomb: None,
        two_electron_energy: 0.,
        xc_matrix: &q.xc_matrix + &common,
        xc_energy: q.xc_energy + 0.12,
        kohn_sham_matrix: &q.xc_matrix + &common + Mat::eye(2),
        electronic_energy: q.xc_energy + 0.12 + 2.,
        integrated_electron_count: 1.99,
    };
    term.apply(&d, &mut b);
    term.replace(&d, &mut b, &a.xc_matrix + &common, a.xc_energy + 0.12, 2.);
    assert!((&term.dv - &expected.dv).iter().all(|v| v.abs() < 1e-14));
    assert!((term.offset - expected.offset).abs() < 1e-14);
    assert!((b.electronic_energy - (a.xc_energy + 0.12 + 2.)).abs() < 1e-14);
    assert!(
        (&b.kohn_sham_matrix - (&a.xc_matrix + &common + Mat::eye(2)))
            .iter()
            .all(|v| v.abs() < 1e-14)
    );
    assert_eq!(b.integrated_electron_count, 2.);
}
