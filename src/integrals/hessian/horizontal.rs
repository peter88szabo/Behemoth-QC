//! Transfer angular momentum after radial contraction (Head-Gordon–Pople).
//!
//! Expand (r-B)^b = sum_{k<=b} binom(b,k) (A-B)^(b-k) (r-A)^k.
//! The sparse rows depend on the displacement of two nuclei. A row with
//! a zero scalar coefficient can still have a finite first or second
//! derivative, even at exactly coincident coordinates.

use super::centers::IntegralDerivatives as Jet;
use super::vertical::Affine;
use crate::integrals::eri_obara_saika::{dense, n_cart, n_cart_cum, CartTable, OsShell};

/// Evaluate the small Cartesian binomial coefficient without factorials.
#[inline]
fn choose(n: usize, k: usize) -> f64 {
    let k = k.min(n - k);
    (0..k).fold(1., |c, i| c * ((n - i) as f64) / (i + 1) as f64)
}

/// Add a polynomial HRR weight times one contracted integral. Hessian
/// entries store actual derivatives, without the Taylor factor 1/2.
#[inline]
fn weighted<const N: usize, const H: usize>(w: &Jet<N, H>, x: &Jet<N, H>, out: &mut Jet<N, H>) {
    out.axpy(w.value, x);
    for i in 0..N {
        out.gradient[i] += w.gradient[i] * x.value;
        if H == 0 {
            continue;
        }
        for j in 0..=i {
            let k = i * (i + 1) / 2 + j;
            out.curvature[k] += w.curvature[k] * x.value
                + w.gradient[i] * x.gradient[j]
                + w.gradient[j] * x.gradient[i];
        }
    }
}

/// Apply a sparse angular transfer to the inner index of an outer × combined
/// integral plane. Transpose the bra result so that the ket index becomes
/// the inner index for the second pass. The final result is (a,b,c,d)
/// with d contiguous. Cartesian scales recover the normalized components
/// after all shifts, so no artificial raised-shell normalization enters.
pub(super) fn transfer<const TRANSPOSE: bool, const N: usize, const H: usize>(
    table: &CartTable,
    [a, b]: [&OsShell; 2],
    ab: Affine,
    source: &[Jet<N, H>],
    result: &mut Vec<Jet<N, H>>,
) {
    let width = n_cart_cum(a.l + b.l);
    let outer = source.len() / width;
    let rows = n_cart(a.l) * n_cart(b.l);
    result.resize(outer * rows, Jet::ZERO);
    let common = ab.slope[..N / 3].iter().all(|&s| s == 0.) && ab.value == [0.; 3];
    for (ia, da) in table.shell(a.l).enumerate() {
        let u = table.comp[da].map(usize::from);
        for (ib, db) in table.shell(b.l).enumerate() {
            let v = table.comp[db].map(usize::from);
            let scale = a.scale[ia] * b.scale[ib];
            let row = ia * n_cart(b.l) + ib;
            let col = dense(u[0] + v[0], u[1] + v[1], u[2] + v[2]);
            let index = |k: usize| {
                if TRANSPOSE {
                    row * outer + k
                } else {
                    k * rows + row
                }
            };
            // The k=b term is the only constant weight. It overwrites
            // every output entry, so a separate zeroing pass is unnecessary.
            for k in 0..outer {
                let x = &source[k * width + col];
                let out = &mut result[index(k)];
                if scale == 1. {
                    *out = *x;
                } else {
                    *out = Jet::ZERO;
                    out.axpy(scale, x);
                }
            }
            if b.l == 0 || common {
                continue;
            }
            for i in 0..=v[0] {
                for j in 0..=v[1] {
                    for l in 0..=v[2] {
                        let powers = [v[0] - i, v[1] - j, v[2] - l];
                        if powers == [0; 3] {
                            continue;
                        }
                        let col = dense(u[0] + i, u[1] + j, u[2] + l);
                        let c = scale * choose(v[0], i) * choose(v[1], j) * choose(v[2], l);
                        // The most common transfer is linear, including
                        // every p partner. Only one Cartesian slope per
                        // moving centre contributes to the product rule.
                        if powers.iter().sum::<usize>() == 1 {
                            let axis = powers.iter().position(|&n| n == 1).unwrap();
                            let linear = ab.scaled(c);
                            for k in 0..outer {
                                linear.add_product(
                                    axis,
                                    &source[k * width + col],
                                    &mut result[index(k)],
                                );
                            }
                            continue;
                        }
                        // Differentiate the monomial by repeated products,
                        // never by division by a displacement component.
                        let mut weight = Jet::ZERO;
                        weight.value = c;
                        for axis in 0..3 {
                            for _ in 0..powers[axis] {
                                let previous = weight;
                                weight = Jet::ZERO;
                                ab.add_product(axis, &previous, &mut weight);
                            }
                        }
                        for k in 0..outer {
                            weighted(&weight, &source[k * width + col], &mut result[index(k)]);
                        }
                    }
                }
            }
        }
    }
}
