//! Metric and electron-conservation controls for the same public APIs
//! used by the orbital writers and the population table.

use super::{natural_orbitals_from_density, natural_orbitals_from_spin_summed_density};
use crate::numeric::linalg::Backend;
use crate::properties::{population_analysis, PopulationAnalysisInput};
use anyhow::Result;
use ndarray::{array, Array2};

/// The second basis function has norm sqrt(s). Double occupation of
/// that normalized orbital gives P₂₂ = 2/s. An eigenvalue floor gives
/// the wrong metric, an occupation of 200 at s = 1e-14 and CᵀSC = 0.01.
#[test]
fn small_resolved_overlap_preserves_norm_and_occupation() -> Result<()> {
    for s in [1.0, 1e-10, 1e-12, 1e-14] {
        let overlap = array![[1., 0.], [0., s]];
        let spin = array![[0., 0.], [0., 1.0 / s]];
        for backend in [Backend::Auto, Backend::Pure] {
            let r = natural_orbitals_from_density(&spin, &spin, &overlap, backend)?;
            assert!((r.occupations[0] - 2.0).abs() < 1e-10);
            assert!(r.occupations[1].abs() < 1e-10);
            let gram = r.coefficients.t().dot(&overlap.dot(&r.coefficients));
            assert!((gram - Array2::<f64>::eye(2))
                .iter()
                .all(|d| d.abs() < 1e-10));
        }
        let input = PopulationAnalysisInput {
            overlap,
            p_alpha: spin.clone(),
            p_beta: spin,
            ao_to_atom: vec![0, 0],
            atom_labels: vec!["He".into()],
            atom_z: vec![2.],
            atom_core_z: None,
            atom_coords_bohr: vec![[0.; 3]],
            mo_energies: None,
            dipole_x: None,
            dipole_y: None,
            dipole_z: None,
        };
        let report = population_analysis(&input)?;
        assert!((report.natural_occupations[0] - 2.).abs() < 1e-10);
        assert!((report.natural_orbital_pops[0][0] - 2.).abs() < 1e-10);
        assert!(report.lowdin_charge[0].abs() < 1e-10);
    }
    Ok(())
}

/// A non-diagonal metric and a relaxed (nonvariational) density exercise
/// the full transform. Clipping negative occupations would alter Tr(P S).
#[test]
fn rotated_metric_preserves_the_unclipped_response_density() -> Result<()> {
    let overlap = array![[1., 0.4], [0.4, 1.]];
    let p = array![[2.1, 0.], [0., -0.1]];
    let result = natural_orbitals_from_spin_summed_density(&p, &overlap, Backend::Auto)?;
    let c = &result.coefficients;
    let rebuilt = c.dot(&Array2::from_diag(&result.occupations)).dot(&c.t());
    assert!((result.occupations.sum() - 2.).abs() < 1e-10);
    assert!(result.occupations[1] < 0.);
    assert!((rebuilt - p).iter().all(|x| x.abs() < 1e-10));
    Ok(())
}

/// A requested complete set cannot be normalized in a singular metric.
/// Reject an unresolved, indefinite or corrupt matrix before diagonalization
/// or inversion can obscure the cause.
#[test]
fn unresolved_metrics_and_invalid_densities_fail() {
    let eye = Array2::eye(2);
    for s in [0., -1e-13, 1e-20, f64::NAN, f64::INFINITY] {
        let overlap = array![[1., 0.], [0., s]];
        assert!(natural_orbitals_from_spin_summed_density(&eye, &overlap, Backend::Auto).is_err());
    }
    for p in [
        array![[1., 0.1], [0., 0.]],
        array![[1., 0.], [0., f64::NAN]],
    ] {
        assert!(natural_orbitals_from_density(&p, &p.t().to_owned(), &eye, Backend::Auto).is_err());
        assert!(natural_orbitals_from_spin_summed_density(&p, &eye, Backend::Auto).is_err());
    }
    let rectangular = Array2::zeros((2, 3));
    assert!(
        natural_orbitals_from_spin_summed_density(&rectangular, &rectangular, Backend::Auto)
            .is_err()
    );
}
