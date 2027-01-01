use std::f64::consts::PI;

use super::{LebedevGrid, LebedevGridError, LebedevWeightNormalization, SUPPORTED_LEBEDEV_RULES};

const TEST_TOLERANCE: f64 = 2.0e-13;

#[test]
fn every_rule_has_the_declared_size_and_unit_directions() {
    for &(exactness, point_count) in SUPPORTED_LEBEDEV_RULES {
        let grid = LebedevGrid::from_point_count(point_count, LebedevWeightNormalization::Unit)
            .expect("a declared Lebedev rule must be constructible");

        assert_eq!(grid.algebraic_exactness(), exactness);
        assert_eq!(grid.len(), point_count);
        assert!(!grid.is_empty());
        assert_eq!(grid.normalization(), LebedevWeightNormalization::Unit);

        for point in grid.points() {
            let squared_norm = point
                .direction
                .iter()
                .map(|value| value * value)
                .sum::<f64>();
            assert!(
                (squared_norm - 1.0).abs() < 32.0 * f64::EPSILON,
                "{point_count}-point rule contains a direction with squared norm {squared_norm}"
            );
        }
    }
}

#[test]
fn weights_follow_the_requested_normalization() {
    for &(_, point_count) in SUPPORTED_LEBEDEV_RULES {
        let unit =
            LebedevGrid::from_point_count(point_count, LebedevWeightNormalization::Unit).unwrap();
        let solid_angle =
            LebedevGrid::from_point_count(point_count, LebedevWeightNormalization::SolidAngle)
                .unwrap();

        assert!((unit.weight_sum() - 1.0).abs() < TEST_TOLERANCE);
        assert!((solid_angle.weight_sum() - 4.0 * PI).abs() < 4.0 * PI * TEST_TOLERANCE);
    }
}

#[test]
fn exactness_selector_uses_the_smallest_sufficient_rule() {
    let grid = LebedevGrid::for_exactness(30, LebedevWeightNormalization::Unit).unwrap();
    assert_eq!(grid.algebraic_exactness(), 31);
    assert_eq!(grid.len(), 350);

    let grid = LebedevGrid::for_exactness(32, LebedevWeightNormalization::Unit).unwrap();
    assert_eq!(grid.algebraic_exactness(), 35);
    assert_eq!(grid.len(), 434);

    let grid = LebedevGrid::for_exactness(126, LebedevWeightNormalization::Unit).unwrap();
    assert_eq!(grid.algebraic_exactness(), 131);
    assert_eq!(grid.len(), 5810);
    assert_eq!(
        LebedevGrid::from_point_count(100, LebedevWeightNormalization::Unit).unwrap_err(),
        LebedevGridError::UnsupportedPointCount(100)
    );
    assert_eq!(
        LebedevGrid::for_exactness(132, LebedevWeightNormalization::Unit).unwrap_err(),
        LebedevGridError::ExactnessTooHigh {
            requested: 132,
            maximum: 131,
        }
    );
}

#[test]
fn rules_integrate_cartesian_monomials_through_their_exactness() {
    for &(exactness, point_count) in SUPPORTED_LEBEDEV_RULES {
        let grid =
            LebedevGrid::from_point_count(point_count, LebedevWeightNormalization::Unit).unwrap();

        // Exhaustively verify the low and medium rules. For the larger rules,
        // the representative set below reaches their highest nonzero degree
        // without turning the normal unit-test suite into a long benchmark.
        if point_count <= 590 {
            for x_power in 0..=exactness {
                for y_power in 0..=exactness - x_power {
                    for z_power in 0..=exactness - x_power - y_power {
                        assert_monomial(&grid, point_count, x_power, y_power, z_power);
                    }
                }
            }
        }

        let highest_even_degree = exactness - exactness % 2;
        let balanced_x = (highest_even_degree / 3) & !1;
        let balanced_y = ((highest_even_degree - balanced_x) / 2) & !1;
        let balanced_z = highest_even_degree - balanced_x - balanced_y;
        for &(x_power, y_power, z_power) in &[
            (0, 0, 0),
            (2, 0, 0),
            (highest_even_degree, 0, 0),
            (exactness, 0, 0),
        ] {
            assert_monomial(&grid, point_count, x_power, y_power, z_power);
        }
        if highest_even_degree >= 4 {
            for &(x_power, y_power, z_power) in &[
                (2, 2, 0),
                (highest_even_degree.saturating_sub(2), 2, 0),
                (highest_even_degree.saturating_sub(4), 2, 2),
                (balanced_x, balanced_y, balanced_z),
            ] {
                assert_monomial(&grid, point_count, x_power, y_power, z_power);
            }
        }
    }
}

fn assert_monomial(
    grid: &LebedevGrid,
    point_count: usize,
    x_power: usize,
    y_power: usize,
    z_power: usize,
) {
    let numerical = grid
        .points()
        .iter()
        .map(|point| {
            point.weight
                * point.direction[0].powi(x_power as i32)
                * point.direction[1].powi(y_power as i32)
                * point.direction[2].powi(z_power as i32)
        })
        .sum::<f64>();
    let analytical = normalized_sphere_monomial(x_power, y_power, z_power);
    let error = (numerical - analytical).abs();

    assert!(
        error < TEST_TOLERANCE,
        "{point_count}-point rule failed x^{x_power} y^{y_power} z^{z_power}: numerical={numerical:e}, analytical={analytical:e}, error={error:e}"
    );
}

#[test]
fn angular_directions_map_to_shifted_spheres() {
    let grid = LebedevGrid::from_point_count(6, LebedevWeightNormalization::Unit).unwrap();
    let center = [1.0, -2.0, 0.5];
    let radius = 3.0;

    for point in grid.points() {
        let position = point.at_radius(center, radius);
        let squared_distance = position
            .iter()
            .zip(center)
            .map(|(coordinate, origin)| (coordinate - origin).powi(2))
            .sum::<f64>();
        assert!((squared_distance - radius * radius).abs() < TEST_TOLERANCE);
    }
}

fn normalized_sphere_monomial(x_power: usize, y_power: usize, z_power: usize) -> f64 {
    if x_power % 2 != 0 || y_power % 2 != 0 || z_power % 2 != 0 {
        return 0.0;
    }

    let numerator = odd_double_factorial(x_power as isize - 1)
        * odd_double_factorial(y_power as isize - 1)
        * odd_double_factorial(z_power as isize - 1);
    let denominator = odd_double_factorial((x_power + y_power + z_power + 1) as isize);
    numerator / denominator
}

fn odd_double_factorial(value: isize) -> f64 {
    if value <= 0 {
        return 1.0;
    }

    (1..=value).step_by(2).map(|factor| factor as f64).product()
}
