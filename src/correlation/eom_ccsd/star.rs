//! Closed-shell EOM-EE-CCSD* of Stanton and Gauss, J. Chem. Phys. 103,
//! 1064 (1995), <https://doi.org/10.1063/1.469817>. For an isolated
//! state, E* = E_CCSD + ω + Δ, with Δ from Eqs. 15–18 in T. Zhao
//! and D. A. Matthews, JCTC 20, 7948 (2024), 10.1021/acs.jctc.4c00752.
//! No ground-state (T) energy is added. A star denotes this particular
//! noniterative correction. Watts–Bartlett EOM-CCSD(T) and (T)(a)*
//! have different numerators and are not aliases here.
//!
//! The derivative below implements the two eigenvector response terms
//! of Eqs. 21–52 through projected linear solves. It uses no explicit
//! generalized inverse or finite differences. For B=A−ω+r l^T define
//! u = −B^−T (Δ_r−l r^T Δ_r), v = −B^−1 (Δ_l−r l^T Δ_l).
//! They satisfy u^T r = l^T v = 0. For a variation dA the correction
//! to the ordinary EOM derivative is
//!
//!   dΔ = Δ_p dp + Δ_T dT + (Δ_ω l + u)^T dA r + l^T dA v.
//!
//! The last product uses a mixed derivative of Ω, the penultimate one
//! adjusts the weight on A r. The resulting T partial belongs on the
//! right-hand side of the same singlet cluster Z equation as before.

mod blocks;
mod cube;
#[cfg(test)]
mod determinants;

use super::{
    equations::Model,
    jacobian::{self, System},
    spin::Space,
};
use crate::correlation::cc2::plan::{axpy, dot, Panels};
use anyhow::{ensure, Result};

/// Precomputed left root, adjusted sigma weight and remaining first
/// derivatives. These panels contain no second derivatives.
pub(super) struct Adjoint {
    pub left: Vec<f64>,
    pub error: f64,
    pub weight: Vec<f64>,
    pub seed: Panels,
}

/// Add the triples energy for a single right eigenvector. The left
/// partner is required even for energy-only spectra. A gradient only
/// differentiates the selected root, without a derivative of its index.
pub(super) fn correction(
    m: &mut Model,
    s: Space,
    eps: &[f64],
    w: f64,
    gap: Option<f64>,
    r: &[f64],
    tol: f64,
    derivative: bool,
) -> Result<(f64, Option<Adjoint>)> {
    let (left, error) = jacobian::left(m, s, eps, r, w, gap, tol)?;
    let (value, partials) = cube::evaluate(m, s, eps, w, &left, r, derivative)?;
    let Some(cube::Partials {
        l: mut dl,
        r: mut dr,
        mut seed,
        dw,
    }) = partials
    else {
        return Ok((value, None));
    };
    // Δ is exactly bilinear in the eigenvectors for fixed ω and T.
    // These identities test both spin metric factors and the 1/36.
    let check = |a: f64| (a - value).abs() <= 5e-10 * (1. + value.abs());
    ensure!(
        check(dot(&dl, &left)) && check(dot(&dr, r)),
        "inconsistent EOM-CCSD* triples normalization"
    );
    for a in [&mut dl, &mut dr] {
        for x in a {
            *x = -*x
        }
    }
    axpy(&mut dl, value, r);
    axpy(&mut dr, value, &left);
    let system = System {
        space: s,
        eps,
        shift: w,
        border: Some((r, &left)),
        tol,
    };
    let u = system.solve(m, &dr, true)?;
    let v = system.solve(m, &dl, false)?;
    ensure!(
        dot(&u, r).abs() < 100. * tol && dot(&left, &v).abs() < 100. * tol,
        "loss of EOM-CCSD* biorthogonal gauge"
    );
    m.add_bilinear(&mut seed, s, &left, &v)?;
    let mut weight = u;
    axpy(&mut weight, 1. + dw, &left);
    Ok((
        value,
        Some(Adjoint {
            left,
            error,
            weight,
            seed,
        }),
    ))
}

/// Upper bound for auxiliary X panels, the occupied-resolved triples
/// amplitudes and their density pullbacks. No triples stack is retained
/// for an energy-only run.
pub(super) fn workspace(s: Space, gradient: bool) -> u128 {
    let (o, v) = (s.o as u128, s.v as u128);
    let active = o * v;
    let panels = 140 * (active * v * v + active * active + active * o * o);
    let history = if gradient {
        2 * cube::count(s.o) as u128 * v.pow(3)
    } else {
        0
    };
    (if gradient { 2 } else { 1 }) * panels + history + 9 * v.pow(3) + 96 * s.len() as u128
}
