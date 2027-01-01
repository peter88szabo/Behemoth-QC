//! Real-harmonic Gaunt coefficients for on-site orbital products.
//!
//! Two AOs on the same centre multiply into a finite set of auxiliary angular
//! channels through the real-harmonic product theorem
//!
//! ```text
//! Y_{l1 m1} Y_{l2 m2} = sum_{LM} G^{LM}_{l1m1,l2m2} Y_{LM},
//! G^{LM}_{l1m1,l2m2} = integral Y_{l1m1} Y_{l2m2} Y_{LM} dOmega.
//! ```
//!
//! # Why this is computed by quadrature rather than from Wigner symbols
//!
//! The usual route builds complex Gaunt coefficients from Wigner 3j symbols
//! and then transforms all three indices into the real basis. That is three
//! separate places to get a sign or ordering convention wrong, and this
//! engine's real-harmonic convention is deliberately Behemoth's own rather
//! than a textbook one.
//!
//! A real spherical harmonic times `r^l` is a homogeneous polynomial, so the
//! integrand above is a polynomial of degree `l1 + l2 + L` on the sphere. A
//! Lebedev rule of at least that algebraic order therefore evaluates the
//! integral *exactly*, up to round-off. The design document independently
//! prescribes comparing tabulated Gaunt coefficients against direct angular
//! quadrature; using the quadrature as the definition makes the two agree by
//! construction and removes the convention risk entirely.
//!
//! This is a build-time table, never a hot-loop computation.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use crate::correlation::dft::{LebedevGrid, LebedevWeightNormalization};

use super::conventions::{spherical_component_count, MAX_COUPLING_ANGULAR_MOMENTUM};
use super::solid_harmonics;

/// Coefficients below this magnitude are treated as exact zeros.
///
/// Selection-rule zeros come out of the quadrature at round-off level, so a
/// threshold well above round-off but far below any physical coefficient keeps
/// the expansion genuinely sparse.
const GAUNT_ZERO: f64 = 1.0e-12;

/// One nonzero angular channel of an on-site product.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProductChannel {
    /// Angular momentum of the auxiliary channel.
    pub angular_momentum: usize,
    /// Component index within that channel, in Behemoth's ordering.
    pub component: usize,
    /// The Gaunt coefficient.
    pub coefficient: f64,
}

/// Angular momenta `L` allowed for a product of shells `l1` and `l2`.
///
/// The triangle condition and the parity rule together are exact: any other
/// `L` has an identically vanishing Gaunt coefficient.
pub fn allowed_angular_momenta(l1: usize, l2: usize) -> Vec<usize> {
    let low = l1.abs_diff(l2);
    let high = l1 + l2;
    (low..=high).filter(|l| (l1 + l2 + l) % 2 == 0).collect()
}

/// Expands one on-site product of real harmonics into auxiliary channels.
///
/// Results are cached, since the same shell-pair patterns recur for every atom
/// of an element.
pub fn product_expansion(l1: usize, c1: usize, l2: usize, c2: usize) -> Vec<ProductChannel> {
    assert!(
        l1 + l2 <= MAX_COUPLING_ANGULAR_MOMENTUM,
        "product l1+l2={} exceeds the coupling maximum {MAX_COUPLING_ANGULAR_MOMENTUM}",
        l1 + l2
    );
    let key = (l1, c1, l2, c2);
    let cache = cache();
    if let Some(hit) = cache.lock().expect("gaunt cache").get(&key) {
        return hit.clone();
    }
    let computed = compute_product_expansion(l1, c1, l2, c2);
    cache
        .lock()
        .expect("gaunt cache")
        .insert(key, computed.clone());
    computed
}

/// One real Gaunt coefficient.
pub fn real_gaunt(l1: usize, c1: usize, l2: usize, c2: usize, big_l: usize, big_c: usize) -> f64 {
    product_expansion(l1, c1, l2, c2)
        .into_iter()
        .find(|channel| channel.angular_momentum == big_l && channel.component == big_c)
        .map(|channel| channel.coefficient)
        .unwrap_or(0.0)
}

#[allow(clippy::type_complexity)]
fn cache() -> &'static Mutex<HashMap<(usize, usize, usize, usize), Vec<ProductChannel>>> {
    static CACHE: OnceLock<Mutex<HashMap<(usize, usize, usize, usize), Vec<ProductChannel>>>> =
        OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn compute_product_expansion(l1: usize, c1: usize, l2: usize, c2: usize) -> Vec<ProductChannel> {
    // One rule integrates every allowed channel exactly. Cache the angular
    // values across component pairs; repeated polynomial evaluation dominated
    // cold setup for enriched auxiliary metrics.
    let exactness = 2 * (l1 + l2);
    let grid = LebedevGrid::for_exactness(exactness, LebedevWeightNormalization::SolidAngle)
        .expect("Lebedev rule for a tabulated product order");
    let left = angular_values(exactness, l1, &grid);
    let right = angular_values(exactness, l2, &grid);
    let weighted: Vec<f64> = grid.points().iter().enumerate()
        .map(|(i, p)| p.weight * left[c1][i] * right[c2][i]).collect();
    let mut channels = Vec::new();
    for big_l in allowed_angular_momenta(l1, l2) {
        let targets = angular_values(exactness, big_l, &grid);
        for component in 0..spherical_component_count(big_l) {
            let integral: f64 = weighted.iter().zip(&targets[component]).map(|(w, y)| w*y).sum();
            if integral.abs() > GAUNT_ZERO {
                channels.push(ProductChannel {
                    angular_momentum: big_l,
                    component,
                    coefficient: integral,
                });
            }
        }
    }
    channels
}

fn angular_values(exactness: usize, l: usize, grid: &LebedevGrid) -> Arc<Vec<Vec<f64>>> {
    type Tables = HashMap<(usize, usize), Arc<Vec<Vec<f64>>>>;
    static VALUES: OnceLock<Mutex<Tables>> = OnceLock::new();
    let cache = VALUES.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (exactness, l);
    if let Some(values) = cache.lock().expect("Gaunt angular values").get(&key) {
        return Arc::clone(values);
    }
    let values = Arc::new(solid_harmonics::shell(l).iter().map(|h|
        grid.points().iter().map(|p| h.value(p.direction)).collect()
    ).collect());
    Arc::clone(cache.lock().expect("Gaunt angular values").entry(key).or_insert(values))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn triangle_and_parity_rules_are_respected() {
        assert_eq!(allowed_angular_momenta(0, 0), vec![0]);
        assert_eq!(allowed_angular_momenta(1, 1), vec![0, 2]);
        assert_eq!(allowed_angular_momenta(0, 1), vec![1]);
        assert_eq!(allowed_angular_momenta(1, 2), vec![1, 3]);
        assert_eq!(allowed_angular_momenta(2, 2), vec![0, 2, 4]);
    }

    #[test]
    fn s_times_s_is_the_constant_channel() {
        // Y_00^2 = 1/(4 pi) = Y_00 / sqrt(4 pi), so G = 1/sqrt(4 pi).
        let channels = product_expansion(0, 0, 0, 0);
        assert_eq!(channels.len(), 1);
        assert_eq!(channels[0].angular_momentum, 0);
        assert!(
            (channels[0].coefficient - (4.0 * PI).sqrt().recip()).abs() < 1.0e-12,
            "{}",
            channels[0].coefficient
        );
    }

    #[test]
    fn g_enriched_auxiliary_products_reach_l16() {
        // A g*g generator has l=8 auxiliaries; their metric needs L=16.
        let channels = product_expansion(8, 8, 8, 8);
        assert!(channels.iter().any(|c| c.angular_momentum == 16));
        assert!((real_gaunt(8, 8, 8, 8, 0, 0) - (4.0 * PI).sqrt().recip()).abs() < 1e-11);
        for probe in [[0.3_f64, -0.5, 0.81], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]] {
            let norm = probe.iter().map(|x| x*x).sum::<f64>().sqrt();
            let unit = probe.map(|x| x/norm);
            let exact = solid_harmonics::component(8, 8).value(unit).powi(2);
            let rebuilt: f64 = channels.iter().map(|c| c.coefficient
                * solid_harmonics::component(c.angular_momentum, c.component).value(unit)).sum();
            assert!((rebuilt-exact).abs() < 1e-9, "{rebuilt} vs {exact}");
        }
    }

    #[test]
    fn s_times_any_shell_reproduces_that_shell() {
        // Y_00 Y_lm = Y_lm / sqrt(4 pi), a single channel.
        for l in 1..=4usize {
            for c in 0..spherical_component_count(l) {
                let channels = product_expansion(0, 0, l, c);
                assert_eq!(channels.len(), 1, "l={l} c={c}");
                assert_eq!(channels[0].angular_momentum, l);
                assert_eq!(channels[0].component, c);
                assert!((channels[0].coefficient - (4.0 * PI).sqrt().recip()).abs() < 1.0e-11);
            }
        }
    }

    #[test]
    fn expansion_reproduces_the_product_pointwise() {
        // The defining property: summing the channels must rebuild the
        // product at arbitrary directions on the sphere.
        let probes: [[f64; 3]; 4] = [
            [0.3, -0.5, 0.81],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [-0.37, 0.66, 0.21],
        ];
        for l1 in 0..=3usize {
            for l2 in 0..=3usize {
                for c1 in 0..spherical_component_count(l1) {
                    for c2 in 0..spherical_component_count(l2) {
                        let channels = product_expansion(l1, c1, l2, c2);
                        for probe in probes {
                            let norm =
                                (probe[0] * probe[0] + probe[1] * probe[1] + probe[2] * probe[2])
                                    .sqrt();
                            let unit = [probe[0] / norm, probe[1] / norm, probe[2] / norm];
                            let exact = solid_harmonics::component(l1, c1).value(unit)
                                * solid_harmonics::component(l2, c2).value(unit);
                            let rebuilt: f64 = channels
                                .iter()
                                .map(|channel| {
                                    channel.coefficient
                                        * solid_harmonics::component(
                                            channel.angular_momentum,
                                            channel.component,
                                        )
                                        .value(unit)
                                })
                                .sum();
                            assert!(
                                (rebuilt - exact).abs() < 1.0e-10,
                                "l1={l1},{c1} l2={l2},{c2}: {rebuilt} vs {exact}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn coefficients_are_symmetric_under_exchange() {
        for l1 in 0..=3usize {
            for l2 in 0..=3usize {
                for c1 in 0..spherical_component_count(l1) {
                    for c2 in 0..spherical_component_count(l2) {
                        let forward = product_expansion(l1, c1, l2, c2);
                        let reverse = product_expansion(l2, c2, l1, c1);
                        assert_eq!(forward.len(), reverse.len());
                        for (a, b) in forward.iter().zip(&reverse) {
                            assert_eq!(a.angular_momentum, b.angular_momentum);
                            assert_eq!(a.component, b.component);
                            assert!((a.coefficient - b.coefficient).abs() < 1.0e-12);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn no_channel_violates_the_selection_rules() {
        for l1 in 0..=4usize {
            for l2 in 0..=4usize {
                let allowed = allowed_angular_momenta(l1, l2);
                for c1 in 0..spherical_component_count(l1) {
                    for c2 in 0..spherical_component_count(l2) {
                        for channel in product_expansion(l1, c1, l2, c2) {
                            assert!(
                                allowed.contains(&channel.angular_momentum),
                                "l1={l1} l2={l2} produced forbidden L={}",
                                channel.angular_momentum
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn caching_returns_identical_results() {
        let first = product_expansion(2, 1, 3, 4);
        let second = product_expansion(2, 1, 3, 4);
        assert_eq!(first, second);
    }
}
