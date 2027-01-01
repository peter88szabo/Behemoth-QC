//! Precomputed tables for the quantities the hot paths kept rebuilding.
//!
//! Three things in this module are evaluated once per *shell pair* but depend
//! only on small integers, so recomputing them is pure waste:
//!
//! * **Gauss-Legendre nodes.** [`crate::integrals::nao_engine::grid::radial_rules::gauss_legendre_unit_interval`]
//!   finds its nodes by Newton iteration on the Legendre polynomial. That is
//!   the right way to *generate* them and entirely the wrong thing to do inside
//!   [`super::rotation::harmonic_rotation_matrix`], which called it twice for
//!   every shell pair in the molecule.
//! * **Associated Legendre coefficients.** [`super::primitive::legendre_polynomial_coefficients`]
//!   returns a fresh `Vec` on every call, and
//!   [`super::harmonics::real_spherical_harmonic`] calls it once per
//!   evaluation — hundreds of times per rotation matrix.
//! * **Harmonic normalisation.** Two factorial lookups and a square root per
//!   harmonic evaluation, for a value determined by `(l, m)`.
//!
//! Everything here is keyed by angular momentum or node count, is immutable
//! after first use, and is built lazily so a calculation that never touches
//! Slater integrals pays nothing.

use std::sync::OnceLock;

use crate::integrals::nao_engine::grid::radial_rules::gauss_legendre_unit_interval;

/// Largest angular momentum the tables cover.
///
/// Matches the reach of the rest of the module; beyond it the uncached paths
/// still work, they are simply slower.
pub const MAX_TABULATED_ANGULAR_MOMENTUM: usize = 8;

/// Largest Gauss-Legendre node count tabulated.
///
/// The rotation projection needs `l + 2` and the Gaunt quadrature
/// `(l1 + l2 + L)/2 + 2`, so this covers everything the module can ask for.
const MAX_TABULATED_NODES: usize = 40;

/// Gauss-Legendre nodes and weights on `(0, 1)`, indexed by node count.
fn gauss_table() -> &'static Vec<Vec<(f64, f64)>> {
    static TABLE: OnceLock<Vec<Vec<(f64, f64)>>> = OnceLock::new();
    TABLE.get_or_init(|| {
        (0..=MAX_TABULATED_NODES)
            .map(|count| {
                if count == 0 {
                    Vec::new()
                } else {
                    gauss_legendre_unit_interval(count)
                }
            })
            .collect()
    })
}

/// Gauss-Legendre nodes and weights on `(0, 1)`, without recomputing them.
///
/// Falls back to generating them for counts beyond the table, so correctness
/// never depends on the table being large enough.
pub fn gauss_legendre_cached(count: usize) -> Vec<(f64, f64)> {
    if count <= MAX_TABULATED_NODES {
        gauss_table()[count].clone()
    } else {
        gauss_legendre_unit_interval(count)
    }
}

/// Flat index for an `(l, m)` pair with `m` in `-l ..= l`.
#[inline]
fn angular_index(l: i32, m: i32) -> usize {
    (l * l + l + m) as usize
}

/// Number of `(l, m)` pairs up to [`MAX_TABULATED_ANGULAR_MOMENTUM`].
const ANGULAR_SLOTS: usize =
    (MAX_TABULATED_ANGULAR_MOMENTUM + 1) * (MAX_TABULATED_ANGULAR_MOMENTUM + 1);

/// Associated Legendre polynomial coefficients, indexed by `(l, m)`.
fn legendre_table() -> &'static Vec<Vec<f64>> {
    static TABLE: OnceLock<Vec<Vec<f64>>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = vec![Vec::new(); ANGULAR_SLOTS];
        for l in 0..=MAX_TABULATED_ANGULAR_MOMENTUM as i32 {
            for m in -l..=l {
                table[angular_index(l, m)] =
                    super::primitive::legendre_polynomial_coefficients(l, m);
            }
        }
        table
    })
}

/// Legendre coefficients without allocating.
///
/// Returns an empty slice when `|m| > l`, matching the uncached function.
pub fn legendre_coefficients_cached(l: i32, m: i32) -> &'static [f64] {
    if l < 0 || m.abs() > l || l as usize > MAX_TABULATED_ANGULAR_MOMENTUM {
        return &[];
    }
    &legendre_table()[angular_index(l, m)]
}

/// Real-harmonic normalisation, indexed by `(l, m)`.
fn normalisation_table() -> &'static Vec<f64> {
    static TABLE: OnceLock<Vec<f64>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = vec![0.0; ANGULAR_SLOTS];
        for l in 0..=MAX_TABULATED_ANGULAR_MOMENTUM as i32 {
            for m in -l..=l {
                table[angular_index(l, m)] = super::harmonics::harmonic_normalisation_uncached(l, m);
            }
        }
        table
    })
}

/// Harmonic normalisation without the factorial lookups and square root.
pub fn harmonic_normalisation_cached(l: i32, m: i32) -> f64 {
    if l < 0 || m.abs() > l || l as usize > MAX_TABULATED_ANGULAR_MOMENTUM {
        return super::harmonics::harmonic_normalisation_uncached(l, m);
    }
    normalisation_table()[angular_index(l, m)]
}
