//! Low-angular-momentum hybrid ERI kernels layered on top of Obara-Saika.
//!
//! This file deliberately contains the explicit shell-block formulas used by
//! the hybrid ERI option. The generic Obara-Saika engine remains in
//! eri_obara_saika_primitive.rs and is the fallback for every unsupported
//! quartet. Keeping the two paths separate makes the optimized formulas easy
//! to audit and avoids entangling them with the arbitrary-angular-momentum
//! recurrence implementation.
//!
//! The implemented blocks cover the common s, p, and d quartets through total
//! angular momentum three in the ordered form produced by the molecular
//! recurrence-cost ordering. They retain the contraction convention:
//!
//! 1. Build the primitive fundamental integral and Boys sequence.
//! 2. Apply the explicit low-L vertical and horizontal relations.
//! 3. Contract the primitive contributions directly into the final AO block.
//!
//! No intermediate shell block or HRR matrix is required for these cases. The
//! generic OS path continues to handle all remaining shells, and remains the
//! reference implementation for testing this module.

use crate::integrals::eri_obara_saika_primitive::{OsPrimitivePair, OsShell, PreparedOsShellPair};
use crate::numeric::boys::BoysEvaluator;
use std::sync::{
    atomic::{AtomicU64, AtomicUsize, Ordering},
    OnceLock,
};

/// Two pi to the power five halves, the primitive ERI source prefactor.
const TWO_PI_POW_5_2: f64 = 34.986_836_655_249_725_f64;

/// Safe separable upper bound used by the OS primitive screening loop.
const SEPARABLE_SOURCE_BOUND_FACTOR: f64 = 24.739_429_451_193_146_f64;

/// Cartesian d components in the shell ordering used throughout Behemoth.
const D_COMPONENTS: [[usize; 3]; 6] = [
    [2, 0, 0],
    [1, 1, 0],
    [1, 0, 1],
    [0, 2, 0],
    [0, 1, 1],
    [0, 0, 2],
];

/// Reports whether the scalar hybrid engine has an explicit kernel for one
/// recurrence-cost-ordered angular pattern.
pub(crate) const fn explicit_energy_kernel_available(angular: [usize; 4]) -> bool {
    matches!(
        angular,
        [0, 0, 0, 0]
            | [1, 0, 0, 0]
            | [1, 1, 0, 0]
            | [1, 0, 1, 0]
            | [2, 0, 0, 0]
            | [2, 0, 1, 0]
            | [1, 1, 1, 0]
            | [2, 1, 0, 0]
            | [2, 1, 1, 0]
            | [2, 0, 1, 1]
            | [2, 0, 2, 0]
    )
}

const KERNEL_COVERAGE_BASE: usize = 5;
const KERNEL_COVERAGE_PATTERNS: usize = KERNEL_COVERAGE_BASE.pow(4);
static KERNEL_COVERAGE_ENABLED: OnceLock<bool> = OnceLock::new();
static KERNEL_COUNTS: [AtomicUsize; KERNEL_COVERAGE_PATTERNS] =
    [const { AtomicUsize::new(0) }; KERNEL_COVERAGE_PATTERNS];
static PRIMITIVE_WORK: [AtomicUsize; KERNEL_COVERAGE_PATTERNS] =
    [const { AtomicUsize::new(0) }; KERNEL_COVERAGE_PATTERNS];
static OTHER_KERNEL_COUNTS: AtomicUsize = AtomicUsize::new(0);
static KERNEL_NANOSECONDS: [AtomicU64; KERNEL_COVERAGE_PATTERNS] =
    [const { AtomicU64::new(0) }; KERNEL_COVERAGE_PATTERNS];
static OTHER_NANOSECONDS: AtomicU64 = AtomicU64::new(0);
static OTHER_PRIMITIVE_WORK: AtomicUsize = AtomicUsize::new(0);

#[inline]
pub(crate) fn energy_kernel_coverage_enabled() -> bool {
    *KERNEL_COVERAGE_ENABLED.get_or_init(|| {
        std::env::var("BEHEMOTH_ERI_ENERGY_COVERAGE")
            .map(|value| value != "0" && !value.eq_ignore_ascii_case("false"))
            .unwrap_or(false)
    })
}

#[inline]
fn encode_kernel_pattern(angular: [usize; 4]) -> Option<usize> {
    if angular.iter().any(|&l| l >= KERNEL_COVERAGE_BASE) {
        return None;
    }
    Some(
        (((angular[0] * KERNEL_COVERAGE_BASE + angular[1]) * KERNEL_COVERAGE_BASE + angular[2])
            * KERNEL_COVERAGE_BASE)
            + angular[3],
    )
}

fn decode_kernel_pattern(mut index: usize) -> [usize; 4] {
    let mut angular = [0usize; 4];
    for position in (0..4).rev() {
        angular[position] = index % KERNEL_COVERAGE_BASE;
        index /= KERNEL_COVERAGE_BASE;
    }
    angular
}

pub(crate) fn reset_energy_kernel_coverage() {
    if !energy_kernel_coverage_enabled() {
        return;
    }
    for value in KERNEL_COUNTS.iter().chain(PRIMITIVE_WORK.iter()) {
        value.store(0, Ordering::Relaxed);
    }
    for value in &KERNEL_NANOSECONDS {
        value.store(0, Ordering::Relaxed);
    }
    OTHER_KERNEL_COUNTS.store(0, Ordering::Relaxed);
    OTHER_PRIMITIVE_WORK.store(0, Ordering::Relaxed);
    OTHER_NANOSECONDS.store(0, Ordering::Relaxed);
}

#[inline]
pub(crate) fn record_energy_kernel_measurement(
    angular: [usize; 4],
    primitive_quartets: usize,
    nanoseconds: u64,
) {
    if let Some(index) = encode_kernel_pattern(angular) {
        KERNEL_COUNTS[index].fetch_add(1, Ordering::Relaxed);
        PRIMITIVE_WORK[index].fetch_add(primitive_quartets, Ordering::Relaxed);
        KERNEL_NANOSECONDS[index].fetch_add(nanoseconds, Ordering::Relaxed);
    } else {
        OTHER_KERNEL_COUNTS.fetch_add(1, Ordering::Relaxed);
        OTHER_PRIMITIVE_WORK.fetch_add(primitive_quartets, Ordering::Relaxed);
        OTHER_NANOSECONDS.fetch_add(nanoseconds, Ordering::Relaxed);
    }
}

pub(crate) fn print_energy_kernel_coverage() {
    if !energy_kernel_coverage_enabled() {
        return;
    }
    let mut rows = (0..KERNEL_COVERAGE_PATTERNS)
        .filter_map(|index| {
            let count = KERNEL_COUNTS[index].load(Ordering::Relaxed);
            (count != 0).then_some((
                PRIMITIVE_WORK[index].load(Ordering::Relaxed),
                index,
                count,
                KERNEL_NANOSECONDS[index].load(Ordering::Relaxed),
            ))
        })
        .collect::<Vec<_>>();
    rows.sort_unstable_by(|left, right| right.3.cmp(&left.3));
    eprintln!("ERI ENERGY KERNEL COVERAGE");
    eprintln!("  L1 L2 L3 L4      kind       quartets   primitive work      seconds");
    for (work, index, count, nanoseconds) in rows {
        let angular = decode_kernel_pattern(index);
        let kind = if explicit_energy_kernel_available(angular) {
            "explicit"
        } else {
            "fallback"
        };
        eprintln!(
            "  {:2} {:2} {:2} {:2}  {:>8}  {:11}  {:15}  {:11.6}",
            angular[0],
            angular[1],
            angular[2],
            angular[3],
            kind,
            count,
            work,
            nanoseconds as f64 * 1.0e-9,
        );
    }
    let other_count = OTHER_KERNEL_COUNTS.load(Ordering::Relaxed);
    if other_count != 0 {
        eprintln!(
            "  angular momentum above g: {} quartets, {} primitive quartets, {:.6} seconds",
            other_count,
            OTHER_PRIMITIVE_WORK.load(Ordering::Relaxed),
            OTHER_NANOSECONDS.load(Ordering::Relaxed) as f64 * 1.0e-9,
        );
    }
}

/// Primitive-quartet values reused by every explicit vertical recurrence.
///
/// These quantities depend on both primitive pairs and therefore cannot be
/// stored in either prepared shell pair independently. Computing them once in
/// the common visitor removes repeated divisions, P minus Q coordinate
/// differences, and ratio-times-coordinate products from the explicit kernels.
#[derive(Clone, Copy)]
struct PrimitiveQuartetGeometry {
    rho_p: f64,
    rho_q: f64,
    half_pq: f64,
    bra_transfer: [f64; 3],
    ket_transfer: [f64; 3],
}

/// Attempts one explicit low-L shell-block calculation.
///
/// A true result means that out has been fully overwritten by this module. A
/// false result means that the caller must run the unchanged generic OS path.
/// The shell ordering is important: the supported patterns are ordered as
/// ss|ss, ps|ss, pp|ss, and ps|ps.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_eri_shell_block_prepared_screened(
    a: &OsShell,
    b: &OsShell,
    c: &OsShell,
    d: &OsShell,
    bra_pairs: &PreparedOsShellPair,
    ket_pairs: &PreparedOsShellPair,
    primitive_tolerance: f64,
    out: &mut [f64],
) -> bool {
    match (a.l, b.l, c.l, d.l) {
        (0, 0, 0, 0) => {
            explicit_ssss(a, b, c, d, bra_pairs, ket_pairs, primitive_tolerance, out);
            true
        }
        (1, 0, 0, 0) => {
            explicit_psss(a, b, c, d, bra_pairs, ket_pairs, primitive_tolerance, out);
            true
        }
        (1, 1, 0, 0) => {
            explicit_ppss(a, b, c, d, bra_pairs, ket_pairs, primitive_tolerance, out);
            true
        }
        (1, 0, 1, 0) => {
            explicit_psps(a, b, c, d, bra_pairs, ket_pairs, primitive_tolerance, out);
            true
        }
        (2, 0, 0, 0) => {
            explicit_dsss(a, b, c, d, bra_pairs, ket_pairs, primitive_tolerance, out);
            true
        }
        (2, 0, 1, 0) => {
            explicit_dsps(a, b, c, d, bra_pairs, ket_pairs, primitive_tolerance, out);
            true
        }
        (1, 1, 1, 0) => {
            explicit_ppps(a, b, c, d, bra_pairs, ket_pairs, primitive_tolerance, out);
            true
        }
        (2, 1, 0, 0) => {
            explicit_dpss(a, b, c, d, bra_pairs, ket_pairs, primitive_tolerance, out);
            true
        }
        (2, 1, 1, 0) => {
            explicit_dpps(a, b, c, d, bra_pairs, ket_pairs, primitive_tolerance, out);
            true
        }
        (2, 0, 1, 1) => {
            explicit_dspp(a, b, c, d, bra_pairs, ket_pairs, primitive_tolerance, out);
            true
        }
        (2, 0, 2, 0) => {
            explicit_dsds(a, b, c, d, bra_pairs, ket_pairs, primitive_tolerance, out);
            true
        }
        _ => false,
    }
}

/// Visits the screened primitive quartets in the identical order and with the
/// identical upper bounds used by the generic OS implementation. The callback
/// receives the requested Boys sequence after every order has been multiplied
/// by the coefficient-weighted source prefactor. Thus every explicit formula
/// below retains the exact same screened contraction semantics as its generic
/// counterpart while applying the shared prefactor only once per order.
#[inline]
fn visit_primitive_quartets<F>(
    bra_pairs: &PreparedOsShellPair,
    ket_pairs: &PreparedOsShellPair,
    primitive_tolerance: f64,
    boys_order: usize,
    needs_ket_geometry: bool,
    mut visit: F,
) where
    F: FnMut(&OsPrimitivePair, &OsPrimitivePair, &PrimitiveQuartetGeometry, &[f64; 6]),
{
    let boys_evaluator = BoysEvaluator::new();
    let Some(largest_ket_rank) = ket_pairs
        .primitive_pairs
        .first()
        .map(|pair| pair.screening_rank)
    else {
        return;
    };

    for bra_pair in &bra_pairs.primitive_pairs {
        let bra_screening_factor = SEPARABLE_SOURCE_BOUND_FACTOR * bra_pair.screening_rank;
        if primitive_tolerance > 0.0 {
            let remaining_upper_bound = bra_screening_factor * largest_ket_rank;
            if remaining_upper_bound <= primitive_tolerance {
                break;
            }
        }

        let p = bra_pair.exponent_sum;
        let bra_source_factor = TWO_PI_POW_5_2 * bra_pair.coefficient_times_inverse_exponent_sum;
        for ket_pair in &ket_pairs.primitive_pairs {
            if primitive_tolerance > 0.0 {
                let remaining_upper_bound = bra_screening_factor * ket_pair.screening_rank;
                if remaining_upper_bound <= primitive_tolerance {
                    break;
                }
            }

            let q = ket_pair.exponent_sum;
            let pq_sum = p + q;
            let inverse_pq_sum = pq_sum.recip();
            let weighted_prefactor = bra_source_factor
                * ket_pair.coefficient_times_inverse_exponent_sum
                * inverse_pq_sum.sqrt();
            let source_upper_bound = weighted_prefactor.abs();
            if primitive_tolerance > 0.0 && source_upper_bound <= primitive_tolerance {
                continue;
            }

            let xpq = [
                bra_pair.product_center[0] - ket_pair.product_center[0],
                bra_pair.product_center[1] - ket_pair.product_center[1],
                bra_pair.product_center[2] - ket_pair.product_center[2],
            ];
            let alpha = p * q * inverse_pq_sum;
            let t = alpha * (xpq[0] * xpq[0] + xpq[1] * xpq[1] + xpq[2] * xpq[2]);
            let mut boys = [0.0; 6];
            match bra_pairs.energy_kernel {
                crate::integrals::range_separated::CoulombKernel::Full => {
                    boys_evaluator.sequence_eri(boys_order, t, &mut boys[..=boys_order]);
                }
                radial => radial.shell_moments(boys_evaluator, alpha, t, &mut boys[..=boys_order]),
            }
            if primitive_tolerance > 0.0
                && source_upper_bound * boys[0].abs() <= primitive_tolerance
            {
                continue;
            }

            let rho_p = q * inverse_pq_sum;
            let (rho_q, half_pq, ket_transfer) = if needs_ket_geometry {
                let rho_q = p * inverse_pq_sum;
                (
                    rho_q,
                    0.5 * inverse_pq_sum,
                    [rho_q * xpq[0], rho_q * xpq[1], rho_q * xpq[2]],
                )
            } else {
                (0.0, 0.0, [0.0; 3])
            };
            let geometry = PrimitiveQuartetGeometry {
                rho_p,
                rho_q,
                half_pq,
                bra_transfer: [rho_p * xpq[0], rho_p * xpq[1], rho_p * xpq[2]],
                ket_transfer,
            };
            for value in &mut boys[..=boys_order] {
                *value *= weighted_prefactor;
            }
            visit(bra_pair, ket_pair, &geometry, &boys);
        }
    }
}

/// Explicit contracted ss|ss shell block.
#[allow(clippy::too_many_arguments)]
fn explicit_ssss(
    a: &OsShell,
    b: &OsShell,
    c: &OsShell,
    d: &OsShell,
    bra_pairs: &PreparedOsShellPair,
    ket_pairs: &PreparedOsShellPair,
    primitive_tolerance: f64,
    out: &mut [f64],
) {
    assert_eq!(out.len(), 1);
    out.fill(0.0);
    let scale = a.scale[0] * b.scale[0] * c.scale[0] * d.scale[0];
    let boys_evaluator = BoysEvaluator::new();
    let Some(largest_ket_rank) = ket_pairs
        .primitive_pairs
        .first()
        .map(|pair| pair.screening_rank)
    else {
        return;
    };

    // The ss|ss class accounts for more primitive quartets than any other
    // class in the cc-pVDZ benchmark. It has no recurrence geometry, so its
    // loop intentionally avoids constructing transfer ratios and higher Boys
    // orders needed by the general explicit-kernel visitor.
    let mut contracted = 0.0;
    for bra_pair in &bra_pairs.primitive_pairs {
        let bra_screening_factor = SEPARABLE_SOURCE_BOUND_FACTOR * bra_pair.screening_rank;
        if primitive_tolerance > 0.0 {
            let remaining_upper_bound = bra_screening_factor * largest_ket_rank;
            if remaining_upper_bound <= primitive_tolerance {
                break;
            }
        }

        let p = bra_pair.exponent_sum;
        let bra_source_factor = TWO_PI_POW_5_2 * bra_pair.coefficient_times_inverse_exponent_sum;
        for ket_pair in &ket_pairs.primitive_pairs {
            if primitive_tolerance > 0.0 {
                let remaining_upper_bound = bra_screening_factor * ket_pair.screening_rank;
                if remaining_upper_bound <= primitive_tolerance {
                    break;
                }
            }

            let q = ket_pair.exponent_sum;
            let inverse_pq_sum = (p + q).recip();
            let weighted_prefactor = bra_source_factor
                * ket_pair.coefficient_times_inverse_exponent_sum
                * inverse_pq_sum.sqrt();
            let source_upper_bound = weighted_prefactor.abs();
            if primitive_tolerance > 0.0 && source_upper_bound <= primitive_tolerance {
                continue;
            }

            let dx = bra_pair.product_center[0] - ket_pair.product_center[0];
            let dy = bra_pair.product_center[1] - ket_pair.product_center[1];
            let dz = bra_pair.product_center[2] - ket_pair.product_center[2];
            let rho = p * q * inverse_pq_sum;
            let argument = rho * (dx * dx + dy * dy + dz * dz);
            let fundamental = match bra_pairs.energy_kernel {
                crate::integrals::range_separated::CoulombKernel::Full => boys_evaluator.f0(argument),
                radial => {
                    let mut value = [0.0];
                    radial.shell_moments(boys_evaluator, rho, argument, &mut value);
                    value[0]
                }
            };
            if primitive_tolerance > 0.0
                && source_upper_bound * fundamental.abs() <= primitive_tolerance
            {
                continue;
            }

            contracted += weighted_prefactor * fundamental;
        }
    }
    out[0] = scale * contracted;
}

/// Explicit contracted ps|ss shell block.
///
/// The formula is the first bra OS vertical relation evaluated only for the
/// three Cartesian p components. No HRR is needed because the second bra
/// shell is s.
#[allow(clippy::too_many_arguments)]
fn explicit_psss(
    a: &OsShell,
    b: &OsShell,
    c: &OsShell,
    d: &OsShell,
    bra_pairs: &PreparedOsShellPair,
    ket_pairs: &PreparedOsShellPair,
    primitive_tolerance: f64,
    out: &mut [f64],
) {
    assert_eq!(out.len(), 3);
    out.fill(0.0);
    let scale = b.scale[0] * c.scale[0] * d.scale[0];

    visit_primitive_quartets(
        bra_pairs,
        ket_pairs,
        primitive_tolerance,
        1,
        false,
        |bra_pair, _, geometry, source| {
            for axis in 0..3 {
                let theta_p = bra_pair.product_minus_first_center[axis] * source[0]
                    - geometry.bra_transfer[axis] * source[1];
                out[axis] += theta_p;
            }
        },
    );
    for axis in 0..3 {
        out[axis] *= scale * a.scale[axis];
    }
}

/// Explicit contracted pp|ss shell block.
///
/// First build the combined two-quantum bra function about A. The one-step
/// bra HRR then gives the physical p on A and p on B integral. This is the
/// only supported explicit block that contains a horizontal recurrence.
#[allow(clippy::too_many_arguments)]
fn explicit_ppss(
    a: &OsShell,
    b: &OsShell,
    c: &OsShell,
    d: &OsShell,
    bra_pairs: &PreparedOsShellPair,
    ket_pairs: &PreparedOsShellPair,
    primitive_tolerance: f64,
    out: &mut [f64],
) {
    assert_eq!(out.len(), 9);
    out.fill(0.0);
    let ab = [
        a.cent[0] - b.cent[0],
        a.cent[1] - b.cent[1],
        a.cent[2] - b.cent[2],
    ];
    let ket_scale = c.scale[0] * d.scale[0];

    visit_primitive_quartets(
        bra_pairs,
        ket_pairs,
        primitive_tolerance,
        2,
        false,
        |bra_pair, _, geometry, source| {
            let half_p = 0.5 * bra_pair.inverse_exponent_sum;
            let mut theta_p_n0 = [0.0; 3];
            let mut theta_p_n1 = [0.0; 3];
            for axis in 0..3 {
                theta_p_n0[axis] = bra_pair.product_minus_first_center[axis] * source[0]
                    - geometry.bra_transfer[axis] * source[1];
                theta_p_n1[axis] = bra_pair.product_minus_first_center[axis] * source[1]
                    - geometry.bra_transfer[axis] * source[2];
            }

            for first_axis in 0..3 {
                for second_axis in 0..3 {
                    let lowering_term = if first_axis == second_axis {
                        half_p * (source[0] - geometry.rho_p * source[1])
                    } else {
                        0.0
                    };
                    let combined = bra_pair.product_minus_first_center[second_axis]
                        * theta_p_n0[first_axis]
                        - geometry.bra_transfer[second_axis] * theta_p_n1[first_axis]
                        + lowering_term;
                    let hrr_value = combined + ab[second_axis] * theta_p_n0[first_axis];
                    out[first_axis * 3 + second_axis] += hrr_value;
                }
            }
        },
    );
    for first_axis in 0..3 {
        for second_axis in 0..3 {
            out[first_axis * 3 + second_axis] *=
                a.scale[first_axis] * b.scale[second_axis] * ket_scale;
        }
    }
}

/// Explicit contracted ps|ps shell block.
///
/// The bra p function is evaluated at auxiliary orders zero and one. The ket
/// p recurrence then consumes those two values. Since both second shells are
/// s, this relation is already the final shell block and needs no HRR.
#[allow(clippy::too_many_arguments)]
fn explicit_psps(
    a: &OsShell,
    b: &OsShell,
    c: &OsShell,
    d: &OsShell,
    bra_pairs: &PreparedOsShellPair,
    ket_pairs: &PreparedOsShellPair,
    primitive_tolerance: f64,
    out: &mut [f64],
) {
    assert_eq!(out.len(), 9);
    out.fill(0.0);
    let outer_scale = b.scale[0] * d.scale[0];

    visit_primitive_quartets(
        bra_pairs,
        ket_pairs,
        primitive_tolerance,
        2,
        true,
        |bra_pair, ket_pair, geometry, source| {
            let mut theta_p_n0 = [0.0; 3];
            let mut theta_p_n1 = [0.0; 3];
            for axis in 0..3 {
                theta_p_n0[axis] = bra_pair.product_minus_first_center[axis] * source[0]
                    - geometry.bra_transfer[axis] * source[1];
                theta_p_n1[axis] = bra_pair.product_minus_first_center[axis] * source[1]
                    - geometry.bra_transfer[axis] * source[2];
            }

            for bra_axis in 0..3 {
                for ket_axis in 0..3 {
                    let lowering_term = if bra_axis == ket_axis {
                        geometry.half_pq * source[1]
                    } else {
                        0.0
                    };
                    let theta_pp = ket_pair.product_minus_first_center[ket_axis]
                        * theta_p_n0[bra_axis]
                        + geometry.ket_transfer[ket_axis] * theta_p_n1[bra_axis]
                        + lowering_term;
                    out[bra_axis * 3 + ket_axis] += theta_pp;
                }
            }
        },
    );
    for bra_axis in 0..3 {
        for ket_axis in 0..3 {
            out[bra_axis * 3 + ket_axis] *= outer_scale * a.scale[bra_axis] * c.scale[ket_axis];
        }
    }
}

/// Builds the bra p and d vertical-recurrence intermediates needed by every
/// explicit block containing a d shell. The arrays are fixed-size stack data,
/// and their loop bounds are compile-time constants. This removes the dynamic
/// Cartesian table, auxiliary-order strides, and recurrence-route branches
/// used by the arbitrary-angular-momentum OS engine.
#[inline(always)]
fn bra_p_and_d_intermediates(
    bra_pair: &OsPrimitivePair,
    geometry: &PrimitiveQuartetGeometry,
    source: &[f64; 6],
) -> ([[f64; 3]; 3], [[f64; 2]; 6]) {
    let half_p = 0.5 * bra_pair.inverse_exponent_sum;

    // A p intermediate of auxiliary order n depends only on source orders n
    // and n plus one. Three orders are sufficient for every block supported by
    // this file through total angular momentum three.
    let mut p_values = [[0.0; 3]; 3];
    for axis in 0..3 {
        for order in 0..3 {
            p_values[axis][order] = bra_pair.product_minus_first_center[axis] * source[order]
                - geometry.bra_transfer[axis] * source[order + 1];
        }
    }

    // Each d component is formed by raising its first nonzero direction. The
    // remaining one-quantum component selects the required p intermediate.
    // A repeated Cartesian direction also contributes the ordinary lowering
    // term proportional to one over twice the bra exponent sum.
    let mut d_values = [[0.0; 2]; 6];
    for (d_index, component) in D_COMPONENTS.iter().enumerate() {
        let raise_axis = if component[0] > 0 {
            0
        } else if component[1] > 0 {
            1
        } else {
            2
        };
        let mut lower_component = *component;
        lower_component[raise_axis] -= 1;
        let lower_p_axis = if lower_component[0] > 0 {
            0
        } else if lower_component[1] > 0 {
            1
        } else {
            2
        };
        let lowering_coefficient = (component[raise_axis] - 1) as f64 * half_p;

        for order in 0..2 {
            d_values[d_index][order] = bra_pair.product_minus_first_center[raise_axis]
                * p_values[lower_p_axis][order]
                - geometry.bra_transfer[raise_axis] * p_values[lower_p_axis][order + 1]
                + lowering_coefficient * (source[order] - geometry.rho_p * source[order + 1]);
        }
    }

    (p_values, d_values)
}

/// Returns the shell-order index of the d component formed from two p axes.
#[inline(always)]
const fn d_index_from_axes(first_axis: usize, second_axis: usize) -> usize {
    match (first_axis, second_axis) {
        (0, 0) => 0,
        (0, 1) | (1, 0) => 1,
        (0, 2) | (2, 0) => 2,
        (1, 1) => 3,
        (1, 2) | (2, 1) => 4,
        (2, 2) => 5,
        _ => unreachable!(),
    }
}

/// Returns the p axis left after lowering one direction of a d component.
#[inline(always)]
fn lowered_d_p_axis(component: &[usize; 3], axis: usize) -> usize {
    debug_assert!(component[axis] > 0);
    let mut lowered = *component;
    lowered[axis] -= 1;
    if lowered[0] > 0 {
        0
    } else if lowered[1] > 0 {
        1
    } else {
        2
    }
}

/// Explicit contracted ds|ss shell block.
///
/// The six d components are obtained from a two-step bra vertical recurrence.
/// With all other shells s, those six contracted values are already the final
/// normalized AO block.
#[allow(clippy::too_many_arguments)]
fn explicit_dsss(
    a: &OsShell,
    b: &OsShell,
    c: &OsShell,
    d: &OsShell,
    bra_pairs: &PreparedOsShellPair,
    ket_pairs: &PreparedOsShellPair,
    primitive_tolerance: f64,
    out: &mut [f64],
) {
    assert_eq!(out.len(), 6);
    out.fill(0.0);
    let outer_scale = b.scale[0] * c.scale[0] * d.scale[0];

    visit_primitive_quartets(
        bra_pairs,
        ket_pairs,
        primitive_tolerance,
        2,
        false,
        |bra_pair, _, geometry, source| {
            let (_, d_values) = bra_p_and_d_intermediates(bra_pair, geometry, source);
            for d_index in 0..6 {
                out[d_index] += d_values[d_index][0];
            }
        },
    );
    for d_index in 0..6 {
        out[d_index] *= outer_scale * a.scale[d_index];
    }
}

/// Explicit contracted ds|ps shell block.
///
/// The ket p relation consumes the bra d intermediates at auxiliary orders zero
/// and one. Its cross-electron lowering term uses the corresponding bra p
/// intermediate, so the entire block remains a small fixed stack calculation.
#[allow(clippy::too_many_arguments)]
fn explicit_dsps(
    a: &OsShell,
    b: &OsShell,
    c: &OsShell,
    d: &OsShell,
    bra_pairs: &PreparedOsShellPair,
    ket_pairs: &PreparedOsShellPair,
    primitive_tolerance: f64,
    out: &mut [f64],
) {
    assert_eq!(out.len(), 18);
    out.fill(0.0);
    let outer_scale = b.scale[0] * d.scale[0];

    visit_primitive_quartets(
        bra_pairs,
        ket_pairs,
        primitive_tolerance,
        3,
        true,
        |bra_pair, ket_pair, geometry, source| {
            let (p_values, d_values) = bra_p_and_d_intermediates(bra_pair, geometry, source);

            for (d_index, component) in D_COMPONENTS.iter().enumerate() {
                for ket_axis in 0..3 {
                    let lowering = if component[ket_axis] > 0 {
                        let p_axis = lowered_d_p_axis(component, ket_axis);
                        component[ket_axis] as f64 * geometry.half_pq * p_values[p_axis][1]
                    } else {
                        0.0
                    };
                    let value = ket_pair.product_minus_first_center[ket_axis]
                        * d_values[d_index][0]
                        + geometry.ket_transfer[ket_axis] * d_values[d_index][1]
                        + lowering;
                    out[d_index * 3 + ket_axis] += value;
                }
            }
        },
    );
    for d_index in 0..6 {
        for ket_axis in 0..3 {
            out[d_index * 3 + ket_axis] *= outer_scale * a.scale[d_index] * c.scale[ket_axis];
        }
    }
}

/// Explicit contracted ds|ds shell block.
///
/// Both d functions are generated by fixed two-step vertical recurrences. The
/// ket recurrence reuses the bra p and d intermediates, including ordinary
/// same-centre lowering and cross-electron lowering terms.
#[allow(clippy::too_many_arguments)]
fn explicit_dsds(
    a: &OsShell,
    b: &OsShell,
    c: &OsShell,
    d: &OsShell,
    bra_pairs: &PreparedOsShellPair,
    ket_pairs: &PreparedOsShellPair,
    primitive_tolerance: f64,
    out: &mut [f64],
) {
    assert_eq!(out.len(), 36);
    out.fill(0.0);
    let outer_scale = b.scale[0] * d.scale[0];

    visit_primitive_quartets(
        bra_pairs,
        ket_pairs,
        primitive_tolerance,
        4,
        true,
        |bra_pair, ket_pair, geometry, source| {
            let (p_values, d_values) = bra_p_and_d_intermediates_l4(bra_pair, geometry, source);
            let half_q = 0.5 * ket_pair.inverse_exponent_sum;

            for (bra_d_index, bra_component) in D_COMPONENTS.iter().enumerate() {
                for (ket_d_index, ket_component) in D_COMPONENTS.iter().enumerate() {
                    let raise_axis = if ket_component[0] > 0 {
                        0
                    } else if ket_component[1] > 0 {
                        1
                    } else {
                        2
                    };
                    let mut lowered_ket = *ket_component;
                    lowered_ket[raise_axis] -= 1;
                    let ket_p_axis = if lowered_ket[0] > 0 {
                        0
                    } else if lowered_ket[1] > 0 {
                        1
                    } else {
                        2
                    };

                    let mut ket_p_on_d = [0.0; 2];
                    for order in 0..2 {
                        let cross_lowering = if bra_component[ket_p_axis] > 0 {
                            let bra_p_axis = lowered_d_p_axis(bra_component, ket_p_axis);
                            bra_component[ket_p_axis] as f64
                                * geometry.half_pq
                                * p_values[bra_p_axis][order + 1]
                        } else {
                            0.0
                        };
                        ket_p_on_d[order] = ket_pair.product_minus_first_center[ket_p_axis]
                            * d_values[bra_d_index][order]
                            + geometry.ket_transfer[ket_p_axis] * d_values[bra_d_index][order + 1]
                            + cross_lowering;
                    }

                    let same_center_lowering = (ket_component[raise_axis] - 1) as f64
                        * half_q
                        * (d_values[bra_d_index][0] - geometry.rho_q * d_values[bra_d_index][1]);
                    let cross_lowering = if bra_component[raise_axis] > 0 {
                        let bra_p_axis = lowered_d_p_axis(bra_component, raise_axis);
                        let ket_p_on_bra_p_n1 = ket_pair.product_minus_first_center[ket_p_axis]
                            * p_values[bra_p_axis][1]
                            + geometry.ket_transfer[ket_p_axis] * p_values[bra_p_axis][2]
                            + if bra_p_axis == ket_p_axis {
                                geometry.half_pq * source[2]
                            } else {
                                0.0
                            };
                        bra_component[raise_axis] as f64 * geometry.half_pq * ket_p_on_bra_p_n1
                    } else {
                        0.0
                    };
                    out[bra_d_index * 6 + ket_d_index] +=
                        ket_pair.product_minus_first_center[raise_axis] * ket_p_on_d[0]
                            + geometry.ket_transfer[raise_axis] * ket_p_on_d[1]
                            + same_center_lowering
                            + cross_lowering;
                }
            }
        },
    );
    for bra_d_index in 0..6 {
        for ket_d_index in 0..6 {
            out[bra_d_index * 6 + ket_d_index] *=
                outer_scale * a.scale[bra_d_index] * c.scale[ket_d_index];
        }
    }
}

/// Explicit contracted pp|ps shell block.
///
/// A bra HRR turns each combined d intermediate into a p on A and p on B.
/// Applying that same one-step transformation to the ket-p intermediates avoids
/// constructing or multiplying the generic sparse HRR matrices.
#[allow(clippy::too_many_arguments)]
fn explicit_ppps(
    a: &OsShell,
    b: &OsShell,
    c: &OsShell,
    d: &OsShell,
    bra_pairs: &PreparedOsShellPair,
    ket_pairs: &PreparedOsShellPair,
    primitive_tolerance: f64,
    out: &mut [f64],
) {
    assert_eq!(out.len(), 27);
    out.fill(0.0);
    let ab = [
        a.cent[0] - b.cent[0],
        a.cent[1] - b.cent[1],
        a.cent[2] - b.cent[2],
    ];
    let outer_scale = d.scale[0];

    visit_primitive_quartets(
        bra_pairs,
        ket_pairs,
        primitive_tolerance,
        3,
        true,
        |bra_pair, ket_pair, geometry, source| {
            let (p_values, d_values) = bra_p_and_d_intermediates(bra_pair, geometry, source);

            for first_axis in 0..3 {
                for second_axis in 0..3 {
                    let d_index = d_index_from_axes(first_axis, second_axis);
                    let component = &D_COMPONENTS[d_index];
                    for ket_axis in 0..3 {
                        let d_lowering = if component[ket_axis] > 0 {
                            let p_axis = lowered_d_p_axis(component, ket_axis);
                            component[ket_axis] as f64 * geometry.half_pq * p_values[p_axis][1]
                        } else {
                            0.0
                        };
                        let ket_on_d = ket_pair.product_minus_first_center[ket_axis]
                            * d_values[d_index][0]
                            + geometry.ket_transfer[ket_axis] * d_values[d_index][1]
                            + d_lowering;
                        let p_lowering = if first_axis == ket_axis {
                            geometry.half_pq * source[1]
                        } else {
                            0.0
                        };
                        let ket_on_p = ket_pair.product_minus_first_center[ket_axis]
                            * p_values[first_axis][0]
                            + geometry.ket_transfer[ket_axis] * p_values[first_axis][1]
                            + p_lowering;
                        let value = ket_on_d + ab[second_axis] * ket_on_p;
                        let output_index = (first_axis * 3 + second_axis) * 3 + ket_axis;
                        out[output_index] += value;
                    }
                }
            }
        },
    );
    for first_axis in 0..3 {
        for second_axis in 0..3 {
            for ket_axis in 0..3 {
                let output_index = (first_axis * 3 + second_axis) * 3 + ket_axis;
                out[output_index] *=
                    outer_scale * a.scale[first_axis] * b.scale[second_axis] * c.scale[ket_axis];
            }
        }
    }
}

/// Explicit contracted dp|ss shell block.
///
/// Raising a d component in the direction of the p function on B produces the
/// required combined f intermediate. One bra HRR step then returns the physical
/// d on A and p on B integral. The f value is formed on demand and never stored.
#[allow(clippy::too_many_arguments)]
fn explicit_dpss(
    a: &OsShell,
    b: &OsShell,
    c: &OsShell,
    d: &OsShell,
    bra_pairs: &PreparedOsShellPair,
    ket_pairs: &PreparedOsShellPair,
    primitive_tolerance: f64,
    out: &mut [f64],
) {
    assert_eq!(out.len(), 18);
    out.fill(0.0);
    let ab = [
        a.cent[0] - b.cent[0],
        a.cent[1] - b.cent[1],
        a.cent[2] - b.cent[2],
    ];
    let outer_scale = c.scale[0] * d.scale[0];

    visit_primitive_quartets(
        bra_pairs,
        ket_pairs,
        primitive_tolerance,
        3,
        false,
        |bra_pair, _, geometry, source| {
            let (p_values, d_values) = bra_p_and_d_intermediates(bra_pair, geometry, source);
            let half_p = 0.5 * bra_pair.inverse_exponent_sum;

            for (d_index, component) in D_COMPONENTS.iter().enumerate() {
                for second_axis in 0..3 {
                    let lowering = if component[second_axis] > 0 {
                        let p_axis = lowered_d_p_axis(component, second_axis);
                        component[second_axis] as f64
                            * half_p
                            * (p_values[p_axis][0] - geometry.rho_p * p_values[p_axis][1])
                    } else {
                        0.0
                    };
                    let combined_f = bra_pair.product_minus_first_center[second_axis]
                        * d_values[d_index][0]
                        - geometry.bra_transfer[second_axis] * d_values[d_index][1]
                        + lowering;
                    let value = combined_f + ab[second_axis] * d_values[d_index][0];
                    out[d_index * 3 + second_axis] += value;
                }
            }
        },
    );
    for d_index in 0..6 {
        for second_axis in 0..3 {
            out[d_index * 3 + second_axis] *= outer_scale * a.scale[d_index] * b.scale[second_axis];
        }
    }
}

/// Builds the longer bra recurrence required by the dp|ps block.
///
/// This separate helper prevents the lower-order kernels from computing unused
/// auxiliary orders. The returned d orders also support the f intermediates
/// required by future first derivatives of d-shell integrals.
#[inline(always)]
fn bra_p_and_d_intermediates_l4(
    bra_pair: &OsPrimitivePair,
    geometry: &PrimitiveQuartetGeometry,
    source: &[f64; 6],
) -> ([[f64; 4]; 3], [[f64; 3]; 6]) {
    let half_p = 0.5 * bra_pair.inverse_exponent_sum;

    let mut p_values = [[0.0; 4]; 3];
    for axis in 0..3 {
        for order in 0..4 {
            p_values[axis][order] = bra_pair.product_minus_first_center[axis] * source[order]
                - geometry.bra_transfer[axis] * source[order + 1];
        }
    }

    let mut d_values = [[0.0; 3]; 6];
    for (d_index, component) in D_COMPONENTS.iter().enumerate() {
        let raise_axis = if component[0] > 0 {
            0
        } else if component[1] > 0 {
            1
        } else {
            2
        };
        let mut lower_component = *component;
        lower_component[raise_axis] -= 1;
        let lower_p_axis = if lower_component[0] > 0 {
            0
        } else if lower_component[1] > 0 {
            1
        } else {
            2
        };
        let lowering_coefficient = (component[raise_axis] - 1) as f64 * half_p;
        for order in 0..3 {
            d_values[d_index][order] = bra_pair.product_minus_first_center[raise_axis]
                * p_values[lower_p_axis][order]
                - geometry.bra_transfer[raise_axis] * p_values[lower_p_axis][order + 1]
                + lowering_coefficient * (source[order] - geometry.rho_p * source[order + 1]);
        }
    }

    (p_values, d_values)
}

/// Returns the shell-order index of a Cartesian component with total degree two.
#[inline(always)]
const fn d_index_from_component(component: [usize; 3]) -> usize {
    match component {
        [2, 0, 0] => 0,
        [1, 1, 0] => 1,
        [1, 0, 1] => 2,
        [0, 2, 0] => 3,
        [0, 1, 1] => 4,
        [0, 0, 2] => 5,
        _ => unreachable!(),
    }
}

/// Explicit contracted dp|ps shell block.
///
/// The bra HRR requires an f intermediate for every d component and p direction
/// on B. The ket p recurrence is applied to that f intermediate and to the d
/// term entering the HRR. Only two f auxiliary orders are formed, on demand.
#[allow(clippy::too_many_arguments)]
fn explicit_dpps(
    a: &OsShell,
    b: &OsShell,
    c: &OsShell,
    d: &OsShell,
    bra_pairs: &PreparedOsShellPair,
    ket_pairs: &PreparedOsShellPair,
    primitive_tolerance: f64,
    out: &mut [f64],
) {
    assert_eq!(out.len(), 54);
    out.fill(0.0);
    let ab = [
        a.cent[0] - b.cent[0],
        a.cent[1] - b.cent[1],
        a.cent[2] - b.cent[2],
    ];
    let outer_scale = d.scale[0];

    visit_primitive_quartets(
        bra_pairs,
        ket_pairs,
        primitive_tolerance,
        4,
        true,
        |bra_pair, ket_pair, geometry, source| {
            let (p_values, d_values) = bra_p_and_d_intermediates_l4(bra_pair, geometry, source);
            let half_p = 0.5 * bra_pair.inverse_exponent_sum;

            for (d_index, d_component) in D_COMPONENTS.iter().enumerate() {
                for second_axis in 0..3 {
                    let mut f_component = *d_component;
                    f_component[second_axis] += 1;
                    let d_to_f_lowering = if d_component[second_axis] > 0 {
                        let p_axis = lowered_d_p_axis(d_component, second_axis);
                        Some((p_axis, d_component[second_axis] as f64 * half_p))
                    } else {
                        None
                    };
                    let mut f_values = [0.0; 2];
                    for order in 0..2 {
                        let lowering = d_to_f_lowering
                            .map(|(p_axis, coefficient)| {
                                coefficient
                                    * (p_values[p_axis][order]
                                        - geometry.rho_p * p_values[p_axis][order + 1])
                            })
                            .unwrap_or(0.0);
                        f_values[order] = bra_pair.product_minus_first_center[second_axis]
                            * d_values[d_index][order]
                            - geometry.bra_transfer[second_axis] * d_values[d_index][order + 1]
                            + lowering;
                    }

                    for ket_axis in 0..3 {
                        let f_lowering = if f_component[ket_axis] > 0 {
                            let mut lowered_f = f_component;
                            lowered_f[ket_axis] -= 1;
                            let lower_d_index = d_index_from_component(lowered_f);
                            f_component[ket_axis] as f64
                                * geometry.half_pq
                                * d_values[lower_d_index][1]
                        } else {
                            0.0
                        };
                        let ket_on_f = ket_pair.product_minus_first_center[ket_axis] * f_values[0]
                            + geometry.ket_transfer[ket_axis] * f_values[1]
                            + f_lowering;

                        let d_lowering = if d_component[ket_axis] > 0 {
                            let p_axis = lowered_d_p_axis(d_component, ket_axis);
                            d_component[ket_axis] as f64 * geometry.half_pq * p_values[p_axis][1]
                        } else {
                            0.0
                        };
                        let ket_on_d = ket_pair.product_minus_first_center[ket_axis]
                            * d_values[d_index][0]
                            + geometry.ket_transfer[ket_axis] * d_values[d_index][1]
                            + d_lowering;
                        let value = ket_on_f + ab[second_axis] * ket_on_d;
                        let output_index = (d_index * 3 + second_axis) * 3 + ket_axis;
                        out[output_index] += value;
                    }
                }
            }
        },
    );
    for d_index in 0..6 {
        for second_axis in 0..3 {
            for ket_axis in 0..3 {
                let output_index = (d_index * 3 + second_axis) * 3 + ket_axis;
                out[output_index] *=
                    outer_scale * a.scale[d_index] * b.scale[second_axis] * c.scale[ket_axis];
            }
        }
    }
}

/// Explicit contracted ds|pp shell block.
///
/// The ket pair first rises vertically through p and d about C. A one-step ket
/// HRR then places the second p function on D. The bra remains a physical d
/// shell throughout, so no bra transformation or dynamic recurrence table is
/// needed.
#[allow(clippy::too_many_arguments)]
fn explicit_dspp(
    a: &OsShell,
    b: &OsShell,
    c: &OsShell,
    d: &OsShell,
    bra_pairs: &PreparedOsShellPair,
    ket_pairs: &PreparedOsShellPair,
    primitive_tolerance: f64,
    out: &mut [f64],
) {
    assert_eq!(out.len(), 54);
    out.fill(0.0);
    let cd = [
        c.cent[0] - d.cent[0],
        c.cent[1] - d.cent[1],
        c.cent[2] - d.cent[2],
    ];
    let outer_scale = b.scale[0];

    visit_primitive_quartets(
        bra_pairs,
        ket_pairs,
        primitive_tolerance,
        4,
        true,
        |bra_pair, ket_pair, geometry, source| {
            let (p_values, d_values) = bra_p_and_d_intermediates_l4(bra_pair, geometry, source);
            let half_q = 0.5 * ket_pair.inverse_exponent_sum;

            for (bra_d_index, bra_component) in D_COMPONENTS.iter().enumerate() {
                for first_ket_axis in 0..3 {
                    let mut ket_p_on_d = [0.0; 2];
                    for order in 0..2 {
                        let lowering = if bra_component[first_ket_axis] > 0 {
                            let p_axis = lowered_d_p_axis(bra_component, first_ket_axis);
                            bra_component[first_ket_axis] as f64
                                * geometry.half_pq
                                * p_values[p_axis][order + 1]
                        } else {
                            0.0
                        };
                        ket_p_on_d[order] = ket_pair.product_minus_first_center[first_ket_axis]
                            * d_values[bra_d_index][order]
                            + geometry.ket_transfer[first_ket_axis]
                                * d_values[bra_d_index][order + 1]
                            + lowering;
                    }

                    for second_ket_axis in 0..3 {
                        let same_axis_lowering = if first_ket_axis == second_ket_axis {
                            half_q
                                * (d_values[bra_d_index][0]
                                    - geometry.rho_q * d_values[bra_d_index][1])
                        } else {
                            0.0
                        };
                        let cross_lowering = if bra_component[second_ket_axis] > 0 {
                            let p_axis = lowered_d_p_axis(bra_component, second_ket_axis);
                            let ket_p_on_lower_bra_at_n1 = ket_pair.product_minus_first_center
                                [first_ket_axis]
                                * p_values[p_axis][1]
                                + geometry.ket_transfer[first_ket_axis] * p_values[p_axis][2]
                                + if p_axis == first_ket_axis {
                                    geometry.half_pq * source[2]
                                } else {
                                    0.0
                                };
                            bra_component[second_ket_axis] as f64
                                * geometry.half_pq
                                * ket_p_on_lower_bra_at_n1
                        } else {
                            0.0
                        };
                        let combined_ket_d = ket_pair.product_minus_first_center[second_ket_axis]
                            * ket_p_on_d[0]
                            + geometry.ket_transfer[second_ket_axis] * ket_p_on_d[1]
                            + same_axis_lowering
                            + cross_lowering;
                        let value = combined_ket_d + cd[second_ket_axis] * ket_p_on_d[0];
                        let output_index = bra_d_index * 9 + first_ket_axis * 3 + second_ket_axis;
                        out[output_index] += value;
                    }
                }
            }
        },
    );
    for bra_d_index in 0..6 {
        for first_ket_axis in 0..3 {
            for second_ket_axis in 0..3 {
                let output_index = bra_d_index * 9 + first_ket_axis * 3 + second_ket_axis;
                out[output_index] *= outer_scale
                    * a.scale[bra_d_index]
                    * c.scale[first_ket_axis]
                    * d.scale[second_ket_axis];
            }
        }
    }
}

/// Builds the bra p and d orders required by total-angular-momentum-five blocks.
#[inline(always)]
fn bra_p_and_d_intermediates_l5(
    bra_pair: &OsPrimitivePair,
    geometry: &PrimitiveQuartetGeometry,
    source: &[f64; 6],
) -> ([[f64; 5]; 3], [[f64; 4]; 6]) {
    let half_p = 0.5 * bra_pair.inverse_exponent_sum;

    let mut p_values = [[0.0; 5]; 3];
    for axis in 0..3 {
        for order in 0..5 {
            p_values[axis][order] = bra_pair.product_minus_first_center[axis] * source[order]
                - geometry.bra_transfer[axis] * source[order + 1];
        }
    }

    let mut d_values = [[0.0; 4]; 6];
    for (d_index, component) in D_COMPONENTS.iter().enumerate() {
        let raise_axis = if component[0] > 0 {
            0
        } else if component[1] > 0 {
            1
        } else {
            2
        };
        let lower_p_axis = lowered_d_p_axis(component, raise_axis);
        let lowering_coefficient = (component[raise_axis] - 1) as f64 * half_p;
        for order in 0..4 {
            d_values[d_index][order] = bra_pair.product_minus_first_center[raise_axis]
                * p_values[lower_p_axis][order]
                - geometry.bra_transfer[raise_axis] * p_values[lower_p_axis][order + 1]
                + lowering_coefficient * (source[order] - geometry.rho_p * source[order + 1]);
        }
    }

    (p_values, d_values)
}

/// Explicit contracted dp|ds shell block.
///
/// The bra d and p pair is formed through an on-demand f intermediate. The ket
/// d recurrence then uses fixed p and d intermediates at the required auxiliary
/// orders. No general Cartesian table or post-contraction HRR matrix is used.
///
/// Retained as a rollback reference: measured organic-molecule workloads run
/// this pattern substantially faster through the generic OS fallback.
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
fn explicit_dpds(
    a: &OsShell,
    b: &OsShell,
    c: &OsShell,
    d: &OsShell,
    bra_pairs: &PreparedOsShellPair,
    ket_pairs: &PreparedOsShellPair,
    primitive_tolerance: f64,
    out: &mut [f64],
) {
    assert_eq!(out.len(), 108);
    out.fill(0.0);
    let ab = [
        a.cent[0] - b.cent[0],
        a.cent[1] - b.cent[1],
        a.cent[2] - b.cent[2],
    ];
    let outer_scale = d.scale[0];

    visit_primitive_quartets(
        bra_pairs,
        ket_pairs,
        primitive_tolerance,
        5,
        true,
        |bra_pair, ket_pair, geometry, source| {
            let (p_values, d_values) = bra_p_and_d_intermediates_l5(bra_pair, geometry, source);
            let half_p = 0.5 * bra_pair.inverse_exponent_sum;
            let half_q = 0.5 * ket_pair.inverse_exponent_sum;

            for (bra_d_index, bra_d_component) in D_COMPONENTS.iter().enumerate() {
                for second_bra_axis in 0..3 {
                    let mut f_component = *bra_d_component;
                    f_component[second_bra_axis] += 1;
                    let mut f_values = [0.0; 3];
                    for order in 0..3 {
                        let lowering = if bra_d_component[second_bra_axis] > 0 {
                            let p_axis = lowered_d_p_axis(bra_d_component, second_bra_axis);
                            bra_d_component[second_bra_axis] as f64
                                * half_p
                                * (p_values[p_axis][order]
                                    - geometry.rho_p * p_values[p_axis][order + 1])
                        } else {
                            0.0
                        };
                        f_values[order] = bra_pair.product_minus_first_center[second_bra_axis]
                            * d_values[bra_d_index][order]
                            - geometry.bra_transfer[second_bra_axis]
                                * d_values[bra_d_index][order + 1]
                            + lowering;
                    }

                    for (ket_d_index, ket_d_component) in D_COMPONENTS.iter().enumerate() {
                        let raise_ket_axis = if ket_d_component[0] > 0 {
                            0
                        } else if ket_d_component[1] > 0 {
                            1
                        } else {
                            2
                        };
                        let lower_ket_p_axis = lowered_d_p_axis(ket_d_component, raise_ket_axis);

                        let mut ket_p_on_f = [0.0; 2];
                        let mut ket_p_on_bra_d = [0.0; 2];
                        for order in 0..2 {
                            let f_lowering = if f_component[lower_ket_p_axis] > 0 {
                                let mut lowered_f = f_component;
                                lowered_f[lower_ket_p_axis] -= 1;
                                let lower_d_index = d_index_from_component(lowered_f);
                                f_component[lower_ket_p_axis] as f64
                                    * geometry.half_pq
                                    * d_values[lower_d_index][order + 1]
                            } else {
                                0.0
                            };
                            ket_p_on_f[order] = ket_pair.product_minus_first_center
                                [lower_ket_p_axis]
                                * f_values[order]
                                + geometry.ket_transfer[lower_ket_p_axis] * f_values[order + 1]
                                + f_lowering;

                            let d_lowering = if bra_d_component[lower_ket_p_axis] > 0 {
                                let p_axis = lowered_d_p_axis(bra_d_component, lower_ket_p_axis);
                                bra_d_component[lower_ket_p_axis] as f64
                                    * geometry.half_pq
                                    * p_values[p_axis][order + 1]
                            } else {
                                0.0
                            };
                            ket_p_on_bra_d[order] = ket_pair.product_minus_first_center
                                [lower_ket_p_axis]
                                * d_values[bra_d_index][order]
                                + geometry.ket_transfer[lower_ket_p_axis]
                                    * d_values[bra_d_index][order + 1]
                                + d_lowering;
                        }

                        let ket_same_axis_coefficient =
                            (ket_d_component[raise_ket_axis] - 1) as f64 * half_q;
                        let ket_same_axis_f = ket_same_axis_coefficient
                            * (f_values[0] - geometry.rho_q * f_values[1]);
                        let ket_same_axis_d = ket_same_axis_coefficient
                            * (d_values[bra_d_index][0]
                                - geometry.rho_q * d_values[bra_d_index][1]);

                        let ket_cross_f = if f_component[raise_ket_axis] > 0 {
                            let mut lowered_f = f_component;
                            lowered_f[raise_ket_axis] -= 1;
                            let lower_d_index = d_index_from_component(lowered_f);
                            let lower_d_component = &D_COMPONENTS[lower_d_index];
                            let lower_d_p_term = if lower_d_component[lower_ket_p_axis] > 0 {
                                let p_axis = lowered_d_p_axis(lower_d_component, lower_ket_p_axis);
                                lower_d_component[lower_ket_p_axis] as f64
                                    * geometry.half_pq
                                    * p_values[p_axis][2]
                            } else {
                                0.0
                            };
                            let ket_p_at_n1 = ket_pair.product_minus_first_center[lower_ket_p_axis]
                                * d_values[lower_d_index][1]
                                + geometry.ket_transfer[lower_ket_p_axis]
                                    * d_values[lower_d_index][2]
                                + lower_d_p_term;
                            f_component[raise_ket_axis] as f64 * geometry.half_pq * ket_p_at_n1
                        } else {
                            0.0
                        };

                        let ket_cross_d = if bra_d_component[raise_ket_axis] > 0 {
                            let lower_p_axis = lowered_d_p_axis(bra_d_component, raise_ket_axis);
                            let ket_p_at_n1 = ket_pair.product_minus_first_center[lower_ket_p_axis]
                                * p_values[lower_p_axis][1]
                                + geometry.ket_transfer[lower_ket_p_axis]
                                    * p_values[lower_p_axis][2]
                                + if lower_p_axis == lower_ket_p_axis {
                                    geometry.half_pq * source[2]
                                } else {
                                    0.0
                                };
                            bra_d_component[raise_ket_axis] as f64 * geometry.half_pq * ket_p_at_n1
                        } else {
                            0.0
                        };

                        let ket_d_on_f = ket_pair.product_minus_first_center[raise_ket_axis]
                            * ket_p_on_f[0]
                            + geometry.ket_transfer[raise_ket_axis] * ket_p_on_f[1]
                            + ket_same_axis_f
                            + ket_cross_f;
                        let ket_d_on_bra_d = ket_pair.product_minus_first_center[raise_ket_axis]
                            * ket_p_on_bra_d[0]
                            + geometry.ket_transfer[raise_ket_axis] * ket_p_on_bra_d[1]
                            + ket_same_axis_d
                            + ket_cross_d;
                        let value = ket_d_on_f + ab[second_bra_axis] * ket_d_on_bra_d;
                        let output_index = (bra_d_index * 3 + second_bra_axis) * 6 + ket_d_index;
                        out[output_index] += value;
                    }
                }
            }
        },
    );
    for bra_d_index in 0..6 {
        for second_bra_axis in 0..3 {
            for ket_d_index in 0..6 {
                let output_index = (bra_d_index * 3 + second_bra_axis) * 6 + ket_d_index;
                out[output_index] *= outer_scale
                    * a.scale[bra_d_index]
                    * b.scale[second_bra_axis]
                    * c.scale[ket_d_index];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrals::eri_obara_saika_primitive::OsEngine;

    fn shell(center: [f64; 3], l: usize, exponent: f64) -> OsShell {
        let component_count = (l + 1) * (l + 2) / 2;
        let scales = (0..component_count)
            .map(|index| 0.8 + 0.11 * index as f64)
            .collect();
        OsShell::from_factorized(center, l, vec![exponent], vec![1.0], scales)
    }

    fn compare_with_generic(a: OsShell, b: OsShell, c: OsShell, d: OsShell) {
        let bra_pairs = PreparedOsShellPair::from_shells(&a, &b);
        let ket_pairs = PreparedOsShellPair::from_shells(&c, &d);
        let mut hybrid = vec![0.0; a.scale.len() * b.scale.len() * c.scale.len() * d.scale.len()];
        assert!(try_eri_shell_block_prepared_screened(
            &a,
            &b,
            &c,
            &d,
            &bra_pairs,
            &ket_pairs,
            0.0,
            &mut hybrid
        ));
        let mut generic = vec![0.0; hybrid.len()];
        OsEngine::new().eri_shell_block_prepared(
            &a,
            &b,
            &c,
            &d,
            &bra_pairs,
            &ket_pairs,
            &mut generic,
        );
        for (index, (&value, &reference)) in hybrid.iter().zip(&generic).enumerate() {
            assert!(
                (value - reference).abs() < 2.0e-13,
                "component {index}: hybrid {value:.16e}, generic {reference:.16e}"
            );
        }
    }

    #[test]
    fn explicit_blocks_match_generic_os() {
        let s_a = shell([0.1, -0.3, 0.2], 0, 0.9);
        let s_b = shell([-0.2, 0.4, -0.1], 0, 0.7);
        let s_c = shell([0.5, 0.2, -0.4], 0, 1.2);
        let s_d = shell([-0.6, -0.1, 0.3], 0, 0.6);
        let p_a = shell([0.1, -0.3, 0.2], 1, 0.9);
        let p_b = shell([-0.2, 0.4, -0.1], 1, 0.7);
        let p_c = shell([0.5, 0.2, -0.4], 1, 1.2);

        compare_with_generic(s_a.clone(), s_b.clone(), s_c.clone(), s_d.clone());
        compare_with_generic(p_a.clone(), s_b.clone(), s_c.clone(), s_d.clone());
        compare_with_generic(p_a.clone(), p_b, s_c.clone(), s_d.clone());
        compare_with_generic(p_a, s_b, p_c, s_d);
    }

    #[test]
    fn extended_d_blocks_match_generic_os() {
        let s_b = shell([-0.2, 0.4, -0.1], 0, 0.7);
        let s_c = shell([0.5, 0.2, -0.4], 0, 1.2);
        let s_d = shell([-0.6, -0.1, 0.3], 0, 0.6);
        let p_a = shell([0.1, -0.3, 0.2], 1, 0.9);
        let p_b = shell([-0.2, 0.4, -0.1], 1, 0.7);
        let p_c = shell([0.5, 0.2, -0.4], 1, 1.2);
        let d_a = shell([0.1, -0.3, 0.2], 2, 0.9);

        compare_with_generic(d_a.clone(), s_b.clone(), s_c.clone(), s_d.clone());
        compare_with_generic(d_a.clone(), s_b.clone(), p_c.clone(), s_d.clone());
        compare_with_generic(p_a, p_b.clone(), p_c, s_d.clone());
        compare_with_generic(d_a, p_b, s_c, s_d);
    }

    #[test]
    fn dp_ps_block_matches_generic_os() {
        let d_a = shell([0.1, -0.3, 0.2], 2, 0.9);
        let p_b = shell([-0.2, 0.4, -0.1], 1, 0.7);
        let p_c = shell([0.5, 0.2, -0.4], 1, 1.2);
        let s_d = shell([-0.6, -0.1, 0.3], 0, 0.6);
        compare_with_generic(d_a, p_b, p_c, s_d);

        let d_a = shell([0.1, -0.3, 0.2], 2, 0.9);
        let s_b = shell([-0.2, 0.4, -0.1], 0, 0.7);
        let p_c = shell([0.5, 0.2, -0.4], 1, 1.2);
        let p_d = shell([-0.6, -0.1, 0.3], 1, 0.6);
        compare_with_generic(d_a, s_b, p_c, p_d);

        let d_a = shell([0.1, -0.3, 0.2], 2, 0.9);
        let s_b = shell([-0.2, 0.4, -0.1], 0, 0.7);
        let d_c = shell([0.5, 0.2, -0.4], 2, 1.2);
        let s_d = shell([-0.6, -0.1, 0.3], 0, 0.6);
        compare_with_generic(d_a, s_b, d_c, s_d);
    }
}
