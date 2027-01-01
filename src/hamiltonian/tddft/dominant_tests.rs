//! Tests of `dominant`: the configuration with the largest squared amplitude,
//! its weight, and its position relative to the frontier of its own spin.

use ndarray::array;

use super::dominant::dominant_configurations;
use super::types::{ExactConfiguration, ExactOrbitalSpin};

fn configuration(spin: Option<ExactOrbitalSpin>, occupied: usize, virtual_orbital: usize) -> ExactConfiguration {
    ExactConfiguration { spin, occupied, virtual_orbital, energy_gap: 0.0 }
}

#[test]
fn restricted_roots_name_their_dominant_pair_from_the_frontier() {
    // Occupied 3, 4 (HOMO 4), virtual 5, 6 (LUMO 5); one column per root.
    let configurations = [
        configuration(None, 3, 5),
        configuration(None, 3, 6),
        configuration(None, 4, 5),
        configuration(None, 4, 6),
    ];
    let vectors = array![[0.1, 0.9], [0.2, -0.3], [-0.95, 0.1], [0.1, 0.2]];
    let dominant = dominant_configurations(&configurations, &vectors);
    assert_eq!(dominant.len(), 2);
    assert_eq!((dominant[0].occupied, dominant[0].virtual_orbital), (4, 5));
    assert_eq!((dominant[0].below_homo, dominant[0].above_lumo), (0, 0));
    let norm: f64 = [0.1_f64, 0.2, 0.95, 0.1].iter().map(|v| v * v).sum();
    assert!((dominant[0].weight - 0.95 * 0.95 / norm).abs() < 1.0e-12);
    assert_eq!((dominant[1].below_homo, dominant[1].above_lumo), (1, 0));
    assert_eq!(dominant[1].label(), "H-1 -> L+0");
}

#[test]
fn unrestricted_roots_count_from_the_frontier_of_their_spin() {
    // Alpha: HOMO 3, LUMO 4. Beta: HOMO 2, LUMO 3.
    let alpha = Some(ExactOrbitalSpin::Alpha);
    let beta = Some(ExactOrbitalSpin::Beta);
    let configurations = [configuration(alpha, 2, 4), configuration(alpha, 3, 4), configuration(beta, 1, 3), configuration(beta, 2, 5)];
    let vectors = array![[0.1], [0.2], [0.9], [0.3]];
    let dominant = dominant_configurations(&configurations, &vectors);
    assert_eq!(dominant[0].spin, beta);
    assert_eq!((dominant[0].below_homo, dominant[0].above_lumo), (1, 0));
    assert_eq!(dominant[0].label(), "beta H-1 -> L+0");
}
