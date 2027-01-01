//! Tests for radial rules, molecular partitioning, and assembled grids.

use std::f64::consts::PI;

use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::molecule::Molecule;

#[cfg(feature = "libxc")]
use super::functionals::LibxcLdaPair;
use super::functionals::Svwn5;
use super::{
    radial_grid, BeckePartition, BeckeRadiusAdjustment, GridLevel, GridPruning, MolecularGrid,
    MolecularGridOptions, PreparedAoBasis, PreparedXcIntegrator, RadialScheme,
};
use ndarray::array;
use rayon::ThreadPoolBuilder;

#[test]
fn grid_level_standard_matches_the_project_default() {
    let from_level = MolecularGridOptions::from_level(GridLevel::Standard);
    let default = MolecularGridOptions::default();
    assert_eq!(from_level.radial_points, default.radial_points);
    assert_eq!(from_level.angular_points, default.angular_points);
    assert_eq!(from_level.weight_cutoff, default.weight_cutoff);
    assert_eq!(GridLevel::default(), GridLevel::Standard);
    assert_eq!(GridLevel::Standard.level_number(), 3);
}

#[test]
fn grid_level_point_counts_increase_monotonically_with_level() {
    let levels = [
        GridLevel::Coarse,
        GridLevel::Economy,
        GridLevel::Standard,
        GridLevel::Fine,
    ];
    for pair in levels.windows(2) {
        let (cheaper, pricier) = (pair[0], pair[1]);
        assert!(cheaper.radial_points() < pricier.radial_points());
        assert!(cheaper.angular_points() < pricier.angular_points());
    }
}

#[test]
fn grid_level_round_trips_through_its_level_number() {
    for level in [
        GridLevel::Coarse,
        GridLevel::Economy,
        GridLevel::Standard,
        GridLevel::Fine,
    ] {
        assert_eq!(
            GridLevel::from_level_number(level.level_number()),
            Some(level)
        );
    }
    assert_eq!(GridLevel::from_level_number(0), None);
    assert_eq!(GridLevel::from_level_number(5), None);
}

#[test]
fn every_grid_level_builds_a_valid_grid() {
    for level in [
        GridLevel::Coarse,
        GridLevel::Economy,
        GridLevel::Standard,
        GridLevel::Fine,
    ] {
        MolecularGridOptions::from_level(level)
            .validate()
            .unwrap_or_else(|error| panic!("{} should be a valid grid: {error}", level.name()));
    }
}

#[test]
fn grid_pruning_defaults_to_amg_and_none_reproduces_the_unpruned_point_count() {
    // A single, isolated atom has no partition boundary anywhere: its own
    // Becke weight is exactly 1.0 at every point, so nothing about pruning
    // (which only ever reduces angular order where the partition weight is
    // least angularly varying) can be exercised here -- this test instead
    // pins down the *accounting*: with angular pruning explicitly disabled,
    // `candidate_points` is exactly radial_points * angular_points per atom,
    // matching the pre-pruning behavior exactly.
    let helium = Molecule::new("1
He
He 0.0 0.0 0.0
").basis("sto-3g");
    let grid = MolecularGrid::build(
        &helium,
        &MolecularGridOptions {
            radial_points: 10,
            angular_points: 50,
            pruning: GridPruning::None,
            ..MolecularGridOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        MolecularGridOptions::default().pruning,
        GridPruning::amg_default()
    );
    assert_eq!(grid.statistics().candidate_points, 10 * 50);
    assert_eq!(grid.statistics().retained_points, 10 * 50);
}

#[test]
fn adaptive_pruning_reduces_total_points_for_a_multi_atom_molecule() {
    let water = Molecule::new("3
water
O 0.0 0.0 0.0
H 0.0 0.757 0.586
H 0.0 -0.757 0.586
");
    let options = |pruning| MolecularGridOptions {
        radial_points: 50,
        angular_points: 302,
        pruning,
        ..MolecularGridOptions::default()
    };
    let unpruned = MolecularGrid::build(&water, &options(GridPruning::None)).unwrap();
    let pruned = MolecularGrid::build(&water, &options(GridPruning::adaptive_default())).unwrap();

    // A real multi-atom Becke partition can drive a handful of weights to
    // exactly zero even with pruning off (a point that lands exactly on a
    // partition boundary), so the unpruned count is not necessarily the bare
    // radial*angular*atoms product -- only that pruning strictly reduces it
    // further is asserted here.
    assert!(
        unpruned.len() <= 3 * 50 * 302,
        "unpruned point count {} should not exceed the un-cut upper bound",
        unpruned.len()
    );
    assert!(
        pruned.len() < unpruned.len(),
        "pruned grid ({} points) should be smaller than the unpruned grid ({} points)",
        pruned.len(),
        unpruned.len()
    );
}

#[test]
fn tight_adaptive_keeps_radial_nodes_weights_and_expected_angular_counts() {
    let hydrogen = Molecule::new("1
H
H 0.0 0.0 0.0
");
    let options = MolecularGridOptions {
        radial_points: 99,
        angular_points: 590,
        pruning: GridPruning::TightAdaptive,
        ..MolecularGridOptions::default()
    };
    let grid = MolecularGrid::build(&hydrogen, &options).unwrap();
    assert_eq!(grid.statistics().candidate_points, 24 * 26 + 25 * 434 + 50 * 590);
    assert_eq!(grid.len(), grid.statistics().candidate_points);
    let radial = radial_grid(options.radial_scheme, options.radial_points, 1).unwrap();
    let mut start = 0;
    for (shell, node) in radial.iter().enumerate() {
        let angular = if shell < 24 { 26 } else if shell < 49 { 434 } else { 590 };
        let end = start + angular;
        for point in start..end {
            let radius = grid.point(point).iter().map(|x| x * x).sum::<f64>().sqrt();
            assert!((radius - node.radius).abs() < 1e-13 * node.radius);
        }
        let expected_weight = 4.0 * PI * node.radius.powi(2) * node.weight;
        let weight = grid.weights()[start..end].iter().sum::<f64>();
        assert!((weight - expected_weight).abs() < 1e-12 * expected_weight.abs());
        start = end;
    }
    assert_eq!(start, grid.len());
    assert_eq!(grid.weights(), grid.base_weights());
}

#[test]
fn tight_adaptive_multi_atom_candidate_count_uses_the_same_radial_resolution() {
    let water = Molecule::new("3
water
O 0 0 0
H 0 .757 .586
H 0 -.757 .586
");
    let options = MolecularGridOptions {
        radial_points: 99,
        angular_points: 590,
        pruning: GridPruning::TightAdaptive,
        ..MolecularGridOptions::default()
    };
    let tight = MolecularGrid::build(&water, &options).unwrap();
    let full = MolecularGrid::build(&water, &MolecularGridOptions {
        pruning: GridPruning::None,
        ..options
    }).unwrap();
    assert_eq!(tight.statistics().candidate_points, 3 * (24 * 26 + 25 * 434 + 50 * 590));
    assert_eq!(full.statistics().candidate_points, 3 * 99 * 590);
    assert!(tight.len() < full.len());
}

#[test]
fn adaptive_pruning_still_integrates_electron_count_correctly() {
    // The pruning decision is density-independent (it only ever looks at the
    // Becke partition weight), so a real SCF density is not required here --
    // an arbitrary positive-semidefinite one exercises the same integration
    // path a real calculation would use.
    let water = Molecule::new("3
water
O 0.0 0.0 0.0
H 0.0 0.757 0.586
H 0.0 -0.757 0.586
")
        .basis("sto-3g");
    let options = |pruning| MolecularGridOptions {
        radial_points: 75,
        angular_points: 302,
        pruning,
        ..MolecularGridOptions::default()
    };
    let unpruned_grid = MolecularGrid::build(&water, &options(GridPruning::None)).unwrap();
    let pruned_grid =
        MolecularGrid::build(&water, &options(GridPruning::adaptive_default())).unwrap();
    assert!(pruned_grid.len() < unpruned_grid.len());

    let number_of_aos = PreparedAoBasis::new(&water, RhfBasisRepresentation::Cartesian)
        .unwrap()
        .number_of_aos();
    let coefficients =
        ndarray::Array2::from_shape_fn((number_of_aos, 5.min(number_of_aos)), |(ao, orbital)| {
            0.3 + 0.05 * ao as f64 - 0.02 * orbital as f64
        });
    let density = 2.0 * coefficients.dot(&coefficients.t());

    let unpruned_integrator = PreparedXcIntegrator::new(
        &water,
        RhfBasisRepresentation::Cartesian,
        unpruned_grid,
        Svwn5,
        256,
    )
    .unwrap();
    let pruned_integrator = PreparedXcIntegrator::new(
        &water,
        RhfBasisRepresentation::Cartesian,
        pruned_grid,
        Svwn5,
        256,
    )
    .unwrap();
    let unpruned_result = unpruned_integrator.integrate(&density).unwrap();
    let pruned_result = pruned_integrator.integrate(&density).unwrap();

    let electron_count_difference =
        (unpruned_result.integrated_electron_count - pruned_result.integrated_electron_count).abs();
    assert!(
        electron_count_difference < 1.0e-4,
        "pruned electron count differs from the unpruned reference by {electron_count_difference:.3e}"
    );
    // The per-shell convergence test bounds the *partition weight's* own
    // truncation error to `tolerance`, not the final XC energy directly, and
    // per-shell errors need not cancel across the many shells this energy is
    // summed over -- so the accepted energy difference here is looser than
    // `adaptive_default`'s 1e-6 angular tolerance, matching the same
    // "meaningfully close, not bit-identical" standard used for the
    // cached-vs-on-demand GGA agreement test elsewhere in this module.
    let energy_difference = (unpruned_result.xc_energy - pruned_result.xc_energy).abs();
    assert!(
        energy_difference < 5.0e-4,
        "pruned xc_energy differs from the unpruned reference by {energy_difference:.3e}"
    );
}

#[test]
fn experimental_pruning_preserves_radial_nodes_and_shell_weights() {
    let molecule = Molecule::new("1
H
H 0 0 0
");
    for pruning in [GridPruning::CorePruned, GridPruning::Multizone,
        GridPruning::MultizoneLight, GridPruning::MultizoneLoose] {
        let options = MolecularGridOptions {
            radial_points: 99, angular_points: 590, pruning,
            ..MolecularGridOptions::default()
        };
        let grid = MolecularGrid::build(&molecule, &options).unwrap();
        let radial = radial_grid(options.radial_scheme, 99, 1).unwrap();
        let mut point = 0;
        for node in radial {
            let start = point;
            let mut sum = 0.0;
            while point < grid.len() {
                let r = grid.point(point).iter().map(|x| x * x).sum::<f64>().sqrt();
                if (r - node.radius).abs() > 1e-12 * node.radius { break; }
                sum += grid.weights()[point];
                point += 1;
            }
            let count = point - start;
            assert!(super::lebedev::SUPPORTED_LEBEDEV_RULES.iter().any(|&(_, n)| n == count));
            let expected = 4.0 * PI * node.radius.powi(2) * node.weight;
            assert!((sum - expected).abs() < 1e-12 * expected.abs());
        }
        assert_eq!(point, grid.len());
        assert_eq!(grid.weights(), grid.base_weights());
        let tight = MolecularGrid::build(&molecule, &MolecularGridOptions {
            pruning: GridPruning::TightAdaptive, ..options
        }).unwrap();
        assert!(grid.len() < tight.len());
    }
}

#[test]
fn experimental_pruning_candidate_topology_is_geometry_independent() {
    let a = Molecule::new("3
water
O 0 0 0
H 0 .757 .586
H 0 -.757 .586
");
    let b = Molecule::new("3
distorted
O .1 .2 .3
H .3 .9 .8
H -.4 -.8 .7
");
    let options = MolecularGridOptions { radial_points: 99, angular_points: 590,
        ..MolecularGridOptions::default() };
    let tight = MolecularGrid::build(&a, &MolecularGridOptions {
        pruning: GridPruning::TightAdaptive, ..options.clone()
    }).unwrap().statistics().candidate_points;
    for pruning in [GridPruning::CorePruned, GridPruning::Multizone,
        GridPruning::MultizoneLight, GridPruning::MultizoneLoose] {
        let options = MolecularGridOptions { pruning, ..options.clone() };
        let first = MolecularGrid::build(&a, &options).unwrap();
        let second = MolecularGrid::build(&b, &options).unwrap();
        assert_eq!(first.statistics().candidate_points, second.statistics().candidate_points);
        assert!(first.statistics().candidate_points < tight);
        // Exact-zero Becke weights can be discarded; test pre-filter topology.
    }
}

#[test]
fn grid_pruning_validate_rejects_an_unsupported_minimum() {
    let options = MolecularGridOptions {
        pruning: GridPruning::Adaptive {
            tolerance: 1.0e-6,
            minimum_angular_points: 51, // not a supported Lebedev point count
        },
        ..MolecularGridOptions::default()
    };
    assert!(options.validate().is_err());
}

#[test]
fn grid_pruning_validate_rejects_a_minimum_above_the_ceiling() {
    let options = MolecularGridOptions {
        angular_points: 110,
        pruning: GridPruning::Adaptive {
            tolerance: 1.0e-6,
            minimum_angular_points: 302, // exceeds angular_points above
        },
        ..MolecularGridOptions::default()
    };
    assert!(options.validate().is_err());
}

#[test]
fn grid_pruning_validate_rejects_a_nonpositive_tolerance() {
    let options = MolecularGridOptions {
        pruning: GridPruning::Adaptive {
            tolerance: 0.0,
            minimum_angular_points: 50,
        },
        ..MolecularGridOptions::default()
    };
    assert!(options.validate().is_err());
}

#[test]
fn static_threshold_pruning_reduces_total_points_for_a_multi_atom_molecule() {
    let water = Molecule::new("3
water
O 0.0 0.0 0.0
H 0.0 0.757 0.586
H 0.0 -0.757 0.586
");
    let options = |pruning| MolecularGridOptions {
        radial_points: 50,
        angular_points: 302,
        pruning,
        ..MolecularGridOptions::default()
    };
    let unpruned = MolecularGrid::build(&water, &options(GridPruning::None)).unwrap();
    let pruned =
        MolecularGrid::build(&water, &options(GridPruning::static_threshold_default())).unwrap();

    assert!(
        pruned.len() < unpruned.len(),
        "pruned grid ({} points) should be smaller than the unpruned grid ({} points)",
        pruned.len(),
        unpruned.len()
    );
}

#[test]
fn static_threshold_pruning_still_integrates_electron_count_correctly() {
    let water = Molecule::new("3
water
O 0.0 0.0 0.0
H 0.0 0.757 0.586
H 0.0 -0.757 0.586
")
        .basis("sto-3g");
    let options = |pruning| MolecularGridOptions {
        radial_points: 75,
        angular_points: 302,
        pruning,
        ..MolecularGridOptions::default()
    };
    let unpruned_grid = MolecularGrid::build(&water, &options(GridPruning::None)).unwrap();
    let pruned_grid =
        MolecularGrid::build(&water, &options(GridPruning::static_threshold_default())).unwrap();
    assert!(pruned_grid.len() < unpruned_grid.len());

    let number_of_aos = PreparedAoBasis::new(&water, RhfBasisRepresentation::Cartesian)
        .unwrap()
        .number_of_aos();
    let coefficients =
        ndarray::Array2::from_shape_fn((number_of_aos, 5.min(number_of_aos)), |(ao, orbital)| {
            0.3 + 0.05 * ao as f64 - 0.02 * orbital as f64
        });
    let density = 2.0 * coefficients.dot(&coefficients.t());

    let unpruned_integrator = PreparedXcIntegrator::new(
        &water,
        RhfBasisRepresentation::Cartesian,
        unpruned_grid,
        Svwn5,
        256,
    )
    .unwrap();
    let pruned_integrator = PreparedXcIntegrator::new(
        &water,
        RhfBasisRepresentation::Cartesian,
        pruned_grid,
        Svwn5,
        256,
    )
    .unwrap();
    let unpruned_result = unpruned_integrator.integrate(&density).unwrap();
    let pruned_result = pruned_integrator.integrate(&density).unwrap();

    // This scheme has no per-shell convergence check (that is the whole
    // reason it is cheaper to build than `Adaptive`), so it is expected to
    // be visibly less precise at a given nominal minimum order -- the
    // tolerance here is looser than the equivalent `Adaptive` test's for
    // exactly that reason, not because the result is only approximately
    // checked.
    let electron_count_difference =
        (unpruned_result.integrated_electron_count - pruned_result.integrated_electron_count).abs();
    assert!(
        electron_count_difference < 5.0e-3,
        "pruned electron count differs from the unpruned reference by {electron_count_difference:.3e}"
    );
    let energy_difference = (unpruned_result.xc_energy - pruned_result.xc_energy).abs();
    assert!(
        energy_difference < 5.0e-3,
        "pruned xc_energy differs from the unpruned reference by {energy_difference:.3e}"
    );
}

#[test]
fn grid_pruning_validate_rejects_a_bad_static_threshold_window() {
    let inverted = MolecularGridOptions {
        pruning: GridPruning::StaticThreshold {
            inner_threshold: 3.0,
            outer_threshold: 0.5, // outer must exceed inner
            minimum_angular_points: 50,
        },
        ..MolecularGridOptions::default()
    };
    assert!(inverted.validate().is_err());

    let negative_inner = MolecularGridOptions {
        pruning: GridPruning::StaticThreshold {
            inner_threshold: -1.0,
            outer_threshold: 3.0,
            minimum_angular_points: 50,
        },
        ..MolecularGridOptions::default()
    };
    assert!(negative_inner.validate().is_err());
}

#[test]
fn grid_pruning_validate_rejects_an_unsupported_static_threshold_minimum() {
    let options = MolecularGridOptions {
        pruning: GridPruning::StaticThreshold {
            inner_threshold: 0.5,
            outer_threshold: 3.0,
            minimum_angular_points: 51, // not a supported Lebedev point count
        },
        ..MolecularGridOptions::default()
    };
    assert!(options.validate().is_err());
}

#[test]
fn treutler_ahlrichs_oxygen_rule_matches_reference_nodes() {
    // Published M4 reference values for ten oxygen nodes. The point-by-point
    // check validates the atom scale, transform, derivative, and ascending order.
    let expected_radii = [
        3.880_352_680_000_975e-3,
        3.559_164_071_569_3e-2,
        1.299_161_593_027_781e-1,
        3.252_787_339_924_585e-1,
        6.632_418_599_303_036e-1,
        1.190_694_470_998_005,
        1.967_218_229_416_847,
        3.086_273_590_229_259,
        4.744_847_286_808_738,
        7.580_608_536_759_057,
    ];
    let expected_weights = [
        1.241_200_904_866_489e-2,
        5.686_160_015_171_444e-2,
        1.381_992_510_007_789e-1,
        2.594_215_969_455_626e-1,
        4.242_125_856_584_251e-1,
        6.403_256_316_679_262e-1,
        9.274_014_805_540_355e-1,
        1.340_060_352_237_967,
        2.060_315_804_166_272,
        4.048_368_116_127_131,
    ];
    let points = radial_grid(RadialScheme::TreutlerAhlrichsM4, 10, 8).unwrap();
    for ((point, &radius), &weight) in points.iter().zip(&expected_radii).zip(&expected_weights) {
        assert!((point.radius - radius).abs() < 3.0e-15 * radius.max(1.0));
        assert!((point.weight - weight).abs() < 3.0e-15 * weight.max(1.0));
    }
}

#[test]
fn radial_rule_integrates_a_decaying_spherical_function() {
    // Integral over R3 of exp(-r) is 4 pi times integral r^2 exp(-r) dr = 8 pi.
    let points = radial_grid(RadialScheme::TreutlerAhlrichsM4, 100, 8).unwrap();
    let integral = 4.0
        * PI
        * points
            .iter()
            .map(|point| point.weight * point.radius.powi(2) * (-point.radius).exp())
            .sum::<f64>();
    // The M4 transformation is not a Gaussian quadrature for this integrand;
    // the finite 100-node reference has an error of about one part in 2.5e6.
    assert!((integral - 8.0 * PI).abs() < 1.1e-5);
}

#[test]
fn becke_partition_is_normalized_and_symmetric_at_h2_midpoint() {
    let centers = [[0.0, 0.0, -0.7], [0.0, 0.0, 0.7]];
    let partition =
        BeckePartition::new(&centers, &[1, 1], BeckeRadiusAdjustment::BraggSlater).unwrap();
    let mut weights = [0.0; 2];
    partition.weights([0.0, 0.0, 0.0], &mut weights);
    assert!((weights[0] - 0.5).abs() < 2.0e-15);
    assert!((weights[1] - 0.5).abs() < 2.0e-15);

    partition.weights([0.2, -0.1, 0.4], &mut weights);
    assert!((weights.iter().sum::<f64>() - 1.0).abs() < 2.0e-15);
    assert!(weights.iter().all(|value| *value >= 0.0 && *value <= 1.0));
}

#[test]
fn one_atom_molecular_grid_integrates_a_gaussian() {
    // Integral over R3 of exp(-r^2) is pi^(3/2). A one-atom Becke partition is
    // exactly one, so this exercises radial and solid-angle conventions only.
    let hydrogen = Molecule::new("1
H
H 0.0 0.0 0.0
");
    let grid = MolecularGrid::build(
        &hydrogen,
        &MolecularGridOptions {
            radial_points: 90,
            angular_points: 6,
            pruning: GridPruning::None,
            ..MolecularGridOptions::default()
        },
    )
    .unwrap();
    let integral = (0..grid.len())
        .map(|point| {
            let coordinate = grid.point(point);
            let radius_squared = coordinate.iter().map(|value| value * value).sum::<f64>();
            grid.weights()[point] * (-radius_squared).exp()
        })
        .sum::<f64>();
    assert!((integral - PI.powf(1.5)).abs() < 2.0e-11);
    assert_eq!(grid.statistics().candidate_points, 90 * 6);
    assert_eq!(grid.statistics().retained_points, 90 * 6);
}

#[test]
fn normalized_hydrogen_ao_integrates_to_unit_overlap() {
    let hydrogen = Molecule::new("1
H
H 0.0 0.0 0.0
").basis("sto-3g");
    let grid = MolecularGrid::build(
        &hydrogen,
        &MolecularGridOptions {
            radial_points: 100,
            angular_points: 50,
            ..MolecularGridOptions::default()
        },
    )
    .unwrap();
    let basis = PreparedAoBasis::new(&hydrogen, RhfBasisRepresentation::Cartesian).unwrap();
    assert_eq!(basis.number_of_aos(), 1);
    let values = basis.evaluate_batch(grid.batch(0..grid.len()));
    let overlap = grid
        .weights()
        .iter()
        .enumerate()
        .map(|(point, &weight)| weight * values[(0, point)].powi(2))
        .sum::<f64>();
    assert!(
        (overlap - 1.0).abs() < 2.0e-10,
        "grid overlap was {overlap:.15}"
    );
}

#[test]
fn spherical_def2_svp_grid_overlap_matches_d_shell_integrals() {
    // Carbon/def2-SVP contains a d shell, so this catches both the molecular
    // contraction convention and the normalized Cartesian-to-spherical map.
    let mut carbon = Molecule::new("1
C
C 0.0 0.0 0.0
").basis("def2-svp");
    carbon.flatten_atom_orbital_info_for_hamiltonian();
    let cartesian_overlap = carbon.build_overlap_matrix();
    let spherical_basis = MolecularSphericalBasis::new(&carbon);
    let analytic_overlap = spherical_basis
        .transform_operator(&cartesian_overlap)
        .unwrap();
    let grid = MolecularGrid::build(
        &carbon,
        &MolecularGridOptions {
            radial_points: 120,
            angular_points: 302,
            weight_cutoff: 0.0,
            ..MolecularGridOptions::default()
        },
    )
    .unwrap();
    let basis = PreparedAoBasis::new(&carbon, RhfBasisRepresentation::Spherical).unwrap();
    let values = basis.evaluate_batch(grid.batch(0..grid.len()));
    assert_eq!(values.nrows(), analytic_overlap.nrows());

    let mut maximum_error = 0.0_f64;
    for left in 0..values.nrows() {
        for right in 0..=left {
            let numerical = (0..grid.len())
                .map(|point| grid.weights()[point] * values[(left, point)] * values[(right, point)])
                .sum::<f64>();
            maximum_error = maximum_error.max((numerical - analytic_overlap[(left, right)]).abs());
        }
    }
    assert!(
        maximum_error < 2.0e-8,
        "maximum spherical def2-SVP grid-overlap error was {maximum_error:.8e}"
    );
}

#[test]
fn xc_matrix_is_the_density_derivative_of_grid_energy() {
    let hydrogen = Molecule::new("1
H
H 0.0 0.0 0.0
").basis("sto-3g");
    let grid = MolecularGrid::build(
        &hydrogen,
        &MolecularGridOptions {
            radial_points: 90,
            angular_points: 50,
            ..MolecularGridOptions::default()
        },
    )
    .unwrap();
    let integrator = PreparedXcIntegrator::new(
        &hydrogen,
        RhfBasisRepresentation::Cartesian,
        grid,
        Svwn5,
        64,
    )
    .unwrap();
    let density = array![[1.0]];
    let result = integrator.integrate(&density).unwrap();
    assert!((result.integrated_electron_count - 1.0).abs() < 2.0e-9);
    assert!(result.xc_energy < 0.0);

    let step = 1.0e-5;
    let plus = integrator.integrate(&array![[1.0 + step]]).unwrap();
    let minus = integrator.integrate(&array![[1.0 - step]]).unwrap();
    let finite_difference = (plus.xc_energy - minus.xc_energy) / (2.0 * step);
    assert!(
        (result.xc_matrix[(0, 0)] - finite_difference).abs() < 2.0e-9,
        "Vxc={} finite difference={finite_difference}",
        result.xc_matrix[(0, 0)]
    );
}

#[cfg(feature = "libxc")]
#[test]
fn analytical_lda_fxc_action_matches_finite_difference_of_xc_matrix() {
    let hydrogen = Molecule::new("2
H2
H 0.0 0.0 -0.70
H 0.0 0.0 0.70
").basis("sto-3g");
    let grid = MolecularGrid::build(
        &hydrogen,
        &MolecularGridOptions {
            radial_points: 90,
            angular_points: 50,
            ..MolecularGridOptions::default()
        },
    )
    .unwrap();
    let integrator = PreparedXcIntegrator::new(
        &hydrogen,
        RhfBasisRepresentation::Cartesian,
        grid,
        LibxcLdaPair::new("lda_x", "lda_c_vwn").unwrap(),
        64,
    )
    .unwrap();
    let density = array![[0.80, 0.20], [0.20, 0.70]];
    let direction = array![[0.20, -0.05], [-0.05, -0.10]];
    let analytical = integrator
        .apply_restricted_kernel(&density, &direction)
        .unwrap();

    let step = 1.0e-5;
    let plus_density = &density + &direction.mapv(|value| step * value);
    let minus_density = &density - &direction.mapv(|value| step * value);
    let plus = integrator.integrate(&plus_density).unwrap().xc_matrix;
    let minus = integrator.integrate(&minus_density).unwrap().xc_matrix;
    let finite_difference = (plus - minus) / (2.0 * step);
    let maximum_error = analytical
        .iter()
        .zip(finite_difference.iter())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        maximum_error < 2.0e-7,
        "analytical delta Vxc/delta P disagrees with the central finite difference: maximum AO-matrix error={maximum_error:.3e}\nanalytical={analytical:?}\nfinite_difference={finite_difference:?}"
    );
}

#[cfg(feature = "libxc")]
#[test]
fn unrestricted_lda_kernel_blocks_recover_closed_shell_density_and_spin_channels() {
    use super::functionals::LdaKernelChannel;

    let hydrogen = Molecule::new("2
H2
H 0.0 0.0 -0.70
H 0.0 0.0 0.70
").basis("sto-3g");
    let grid = MolecularGrid::build(
        &hydrogen,
        &MolecularGridOptions {
            radial_points: 90,
            angular_points: 50,
            ..MolecularGridOptions::default()
        },
    )
    .unwrap();
    let integrator = PreparedXcIntegrator::new(
        &hydrogen,
        RhfBasisRepresentation::Cartesian,
        grid,
        LibxcLdaPair::new("lda_x", "lda_c_vwn").unwrap(),
        64,
    )
    .unwrap();
    let density = array![[0.80, 0.20], [0.20, 0.70]];
    let one_spin_density = 0.5 * &density;
    let occupied = array![[0.70], [0.50]];
    let virtuals = array![[-0.30], [0.80]];
    let unrestricted = integrator
        .build_unrestricted_ov_kernel_matrix(
            &one_spin_density,
            &one_spin_density,
            occupied.view(),
            virtuals.view(),
            occupied.view(),
            virtuals.view(),
        )
        .unwrap();
    let density_channel = integrator
        .build_closed_shell_ov_kernel_matrix(
            &density,
            occupied.view(),
            virtuals.view(),
            LdaKernelChannel::Density,
        )
        .unwrap();
    let spin_channel = integrator
        .build_closed_shell_ov_kernel_matrix(
            &density,
            occupied.view(),
            virtuals.view(),
            LdaKernelChannel::Spin,
        )
        .unwrap();
    assert!(
        (unrestricted[(0, 0)] + unrestricted[(0, 1)] - density_channel[(0, 0)]).abs() < 2.0e-12
    );
    assert!((unrestricted[(0, 0)] - unrestricted[(0, 1)] - spin_channel[(0, 0)]).abs() < 2.0e-12);
    assert!((unrestricted[(0, 0)] - unrestricted[(1, 1)]).abs() < 2.0e-12);
    assert!((unrestricted[(0, 1)] - unrestricted[(1, 0)]).abs() < 2.0e-12);
}

#[test]
fn occupied_orbital_density_path_matches_ao_density_path() {
    let hydrogen = Molecule::new("1
H
H 0.0 0.0 0.0
").basis("sto-3g");
    let grid = MolecularGrid::build(
        &hydrogen,
        &MolecularGridOptions {
            radial_points: 90,
            angular_points: 50,
            ..MolecularGridOptions::default()
        },
    )
    .unwrap();
    let integrator = PreparedXcIntegrator::new(
        &hydrogen,
        RhfBasisRepresentation::Cartesian,
        grid,
        Svwn5,
        64,
    )
    .unwrap();
    let coefficients = array![[0.7]];
    let density = array![[0.98]];
    let ao_result = integrator.integrate(&density).unwrap();
    let orbital_result = integrator
        .integrate_with_orbitals(&density, &coefficients, 1)
        .unwrap();
    assert!((ao_result.xc_energy - orbital_result.xc_energy).abs() < 2.0e-14);
    assert!(
        (ao_result.integrated_electron_count - orbital_result.integrated_electron_count).abs()
            < 2.0e-14
    );
    assert!((ao_result.xc_matrix[(0, 0)] - orbital_result.xc_matrix[(0, 0)]).abs() < 2.0e-14);
}

#[test]
fn parallel_xc_integration_matches_the_one_worker_path() {
    let hydrogen = Molecule::new("1
H
H 0.0 0.0 0.0
").basis("sto-3g");
    let density = array![[0.98]];
    let integrate = |threads| {
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let grid = MolecularGrid::build(
                    &hydrogen,
                    &MolecularGridOptions {
                        radial_points: 100,
                        angular_points: 50,
                        ..MolecularGridOptions::default()
                    },
                )
                .unwrap();
                let integrator = PreparedXcIntegrator::new(
                    &hydrogen,
                    RhfBasisRepresentation::Cartesian,
                    grid,
                    Svwn5,
                    64,
                )
                .unwrap();
                integrator.integrate(&density).unwrap()
            })
    };
    let serial = integrate(1);
    let parallel = integrate(4);
    assert!((parallel.xc_energy - serial.xc_energy).abs() < 2.0e-13);
    assert!(
        (parallel.integrated_electron_count - serial.integrated_electron_count).abs() < 2.0e-13
    );
    assert!((parallel.xc_matrix[(0, 0)] - serial.xc_matrix[(0, 0)]).abs() < 2.0e-13);
}

#[test]
fn unrestricted_lda_integrator_has_the_exact_closed_shell_limit() {
    let hydrogen = Molecule::new("1
H
H 0.0 0.0 0.0
").basis("sto-3g");
    let grid = MolecularGrid::build(
        &hydrogen,
        &MolecularGridOptions {
            radial_points: 90,
            angular_points: 50,
            ..MolecularGridOptions::default()
        },
    )
    .unwrap();
    let integrator = PreparedXcIntegrator::new(
        &hydrogen,
        RhfBasisRepresentation::Cartesian,
        grid,
        Svwn5,
        64,
    )
    .unwrap();
    let total_density = array![[0.98]];
    let spin_density = &total_density * 0.5;
    let restricted = integrator.integrate(&total_density).unwrap();
    let unrestricted = integrator
        .integrate_unrestricted(&spin_density, &spin_density)
        .unwrap();
    assert!((unrestricted.xc_energy - restricted.xc_energy).abs() < 2.0e-13);
    assert!(
        (unrestricted.integrated_alpha_electrons + unrestricted.integrated_beta_electrons
            - restricted.integrated_electron_count)
            .abs()
            < 2.0e-13
    );
    assert!((unrestricted.alpha_xc_matrix[(0, 0)] - restricted.xc_matrix[(0, 0)]).abs() < 2.0e-13);
    assert_eq!(unrestricted.alpha_xc_matrix, unrestricted.beta_xc_matrix);
}
