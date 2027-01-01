use super::*;
use crate::correlation::dft::functionals::Pbe;
use crate::correlation::dft::{GridPruning, MolecularGridOptions};
use ndarray::ShapeBuilder;

fn compare(a: &SpinXcIntegrationResult, b: &SpinXcIntegrationResult) {
    assert!((a.xc_energy - b.xc_energy).abs() < 2e-11);
    assert!((a.integrated_alpha_electrons - b.integrated_alpha_electrons).abs() < 2e-11);
    assert!((a.integrated_beta_electrons - b.integrated_beta_electrons).abs() < 2e-11);
    for (a, b) in [
        (&a.alpha_xc_matrix, &b.alpha_xc_matrix),
        (&a.beta_xc_matrix, &b.beta_xc_matrix),
    ] {
        let error = a
            .iter()
            .zip(b)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(error < 2e-11, "spin XC matrix error {error:e}");
    }
}

#[test]
fn uks_gga_fused_and_factorized_match_phase_oracle() {
    let molecule = Molecule::new(
        "2
HCl
H .1 -.2 .3
Cl .3 .4 1.5
",
    )
    .basis("def2-tzvp");
    for representation in [
        RhfBasisRepresentation::Spherical,
        RhfBasisRepresentation::Cartesian,
    ] {
        let grid = MolecularGrid::build(
            &molecule,
            &MolecularGridOptions {
                radial_points: 35,
                angular_points: 110,
                pruning: GridPruning::None,
                ..MolecularGridOptions::default()
            },
        )
        .unwrap()
        .spatially_ordered(256);
        let mut cached =
            PreparedGgaXcIntegrator::new(&molecule, representation, grid.clone(), Pbe, 256)
                .unwrap();
        assert!(cached.has_cached_ao_values());
        let nao = cached.number_of_aos();
        // Fortran-order input verifies that orbital gathering is layout-independent.
        let ca = Array2::from_shape_fn((nao, 3).f(), |(mu, i)| {
            0.07 * ((mu * 7 + i * 3 + 1) as f64).sin()
        });
        for nb in [0, 1, 3] {
            let cb = Array2::from_shape_fn((nao, nb).f(), |(mu, i)| {
                0.04 * ((mu * 5 + i * 7 + 2) as f64).cos()
            });
            let da = ca.dot(&ca.t());
            let db = cb.dot(&cb.t());
            let mut oracle = SpinXcIntegrationResult {
                xc_energy: 0.0,
                integrated_alpha_electrons: 0.0,
                integrated_beta_electrons: 0.0,
                alpha_xc_matrix: Array2::zeros((nao, nao)),
                beta_xc_matrix: Array2::zeros((nao, nao)),
                timings: XcIntegrationTimings::default(),
            };
            let _guard = SingleThreadedBlas::acquire();
            if let AoStorage::Cached(batches) = &cached.ao_storage {
                cached
                    .integrate_unrestricted_wave_oracle(
                        &da,
                        &db,
                        batches.iter().map(|b| ((b.start, b.end), &b.values)),
                        &mut oracle,
                    )
                    .unwrap();
            }
            drop(_guard);
            complete_gga_xc_matrix(&mut oracle.alpha_xc_matrix);
            complete_gga_xc_matrix(&mut oracle.beta_xc_matrix);
            // One-batch waves exercise the small-budget boundary; a full wave
            // exercises grouped accumulation and its ordered triangular merge.
            for wave in [1, usize::MAX] {
                cached.batches_per_wave = wave;
                let actual = cached.integrate_unrestricted(&da, &db).unwrap();
                compare(&actual, &oracle);
                assert!(actual.timings.fused_xc_seconds > 0.0);
                compare(
                    &cached
                        .integrate_unrestricted_with_orbitals(&da, &db, &ca, 3, &cb, nb)
                        .unwrap(),
                    &oracle,
                );
            }
            let on_demand =
                PreparedGgaXcIntegrator::new(&molecule, representation, grid.clone(), Pbe, 1)
                    .unwrap();
            assert!(!on_demand.has_cached_ao_values());
            compare(
                &on_demand.integrate_unrestricted(&da, &db).unwrap(),
                &oracle,
            );
            compare(
                &on_demand
                    .integrate_unrestricted_with_orbitals(&da, &db, &ca, 3, &cb, nb)
                    .unwrap(),
                &oracle,
            );
        }
    }
}

#[test]
fn uks_gga_spatial_preparation_matches_original_quadrature() {
    let molecule = Molecule::new(
        "2
HCl
H .1 -.2 .3
Cl .3 .4 1.5
",
    )
    .basis("def2-tzvp");
    for representation in [
        RhfBasisRepresentation::Spherical,
        RhfBasisRepresentation::Cartesian,
    ] {
        let grid = MolecularGrid::build(
            &molecule,
            &MolecularGridOptions {
                radial_points: 35,
                angular_points: 110,
                pruning: GridPruning::None,
                ..MolecularGridOptions::default()
            },
        )
        .unwrap();
        let original =
            PreparedGgaXcIntegrator::new(&molecule, representation, grid.clone(), Pbe, 256)
                .unwrap();
        let nao = original.number_of_aos();
        let ca = Array2::from_shape_fn((nao, 3).f(), |(mu, i)| {
            0.07 * ((mu * 7 + i * 3 + 1) as f64).sin()
        });
        let da = ca.dot(&ca.t());
        for memory_mb in [256, 1] {
            let spatial = PreparedGgaXcIntegrator::new_unrestricted(
                &molecule,
                representation,
                grid.clone(),
                Pbe,
                memory_mb,
            )
            .unwrap();
            assert_eq!(spatial.grid_point_count(), grid.len());
            assert_eq!(spatial.has_cached_ao_values(), memory_mb == 256);
            let expected = grid.clone().spatially_ordered(spatial.batch_size);
            for i in 0..grid.len() {
                assert_eq!(spatial.grid.point(i), expected.point(i));
            }
            assert_eq!(spatial.grid.weights(), expected.weights());
            assert_eq!(spatial.grid.base_weights(), expected.base_weights());
            assert_eq!(spatial.grid.owners(), expected.owners());
            for nb in [0, 1, 3] {
                let cb = Array2::from_shape_fn((nao, nb).f(), |(mu, i)| {
                    0.04 * ((mu * 5 + i * 7 + 2) as f64).cos()
                });
                let db = cb.dot(&cb.t());
                let oracle = original.integrate_unrestricted(&da, &db).unwrap();
                compare(&spatial.integrate_unrestricted(&da, &db).unwrap(), &oracle);
                compare(
                    &spatial
                        .integrate_unrestricted_with_orbitals(&da, &db, &ca, 3, &cb, nb)
                        .unwrap(),
                    &oracle,
                );
            }
        }
    }
}
