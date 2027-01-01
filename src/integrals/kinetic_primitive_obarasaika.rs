// integrals/kinetic_primitive_obarasaika.rs
//! Primitive kinetic energy integrals via Obara–Saika,
//! assembled as linear combinations of primitive overlap integrals.
//!
//! This version uses a small per-pair batching helper (build_overlap_block_for_kinetic)
//! to gather the seven required overlaps in one place. Later the helper’s
//! body could be replaced with a single optimized OS kernel that emits the whole block without recomputing
//! recurrences (Option A), without touching the public API here....but this is for later....
//!
//! Identities used (acting Laplacian on the ket with exponent β and angular momentum l2):
//!   ⟨ l1 | T | l2 ⟩ = β(2L2+3) S(l1,l2)
//!                    - 2β² [ S(l1,l2+2x) + S(l1,l2+2y) + S(l1,l2+2z) ]
//!                    - 1/2 [ l2x(l2x-1) S(l1,l2-2x) + l2y(l2y-1) S(l1,l2-2y) + l2z(l2z-1) S(l1,l2-2z) ]
//!
//! A symmetrized variant averages “act on ket” and “act on bra”.

use crate::integrals::overlap_primitive_hybride_obarasaika::overlap_prim_gau_obara_saika_hybride;

/// Compact container for the overlap block needed by kinetic.
/// Order: [ S0, S+2x, S+2y, S+2z, S-2x, S-2y, S-2z ].
#[derive(Clone, Copy, Debug, Default)]
struct OverlapBlock {
    s0: f64,
    sp: [f64; 3], // +2 along x,y,z
    sm: [f64; 3], // -2 along x,y,z (zeroed if index would go negative)
}

/// Build the 7-overlap block for a given primitive pair (l1, l2, alpha, beta, A, B).
/// Currently calls the overlap primitive 7 times; later you can replace the body with a
/// single optimized kernel that emits all seven from shared VRR/HRR intermediates.
#[inline]
fn build_overlap_block_for_kinetic(
    l1: &[isize; 3],
    l2: &[isize; 3],
    alpha: f64,
    beta: f64,
    a: &[f64; 3],
    b: &[f64; 3],
) -> OverlapBlock {
    let s0 = overlap_prim_gau_obara_saika_hybride(l1, l2, alpha, beta, a, b);

    // +2 shifts
    let spx =
        overlap_prim_gau_obara_saika_hybride(l1, &[l2[0] + 2, l2[1], l2[2]], alpha, beta, a, b);
    let spy =
        overlap_prim_gau_obara_saika_hybride(l1, &[l2[0], l2[1] + 2, l2[2]], alpha, beta, a, b);
    let spz =
        overlap_prim_gau_obara_saika_hybride(l1, &[l2[0], l2[1], l2[2] + 2], alpha, beta, a, b);

    // -2 shifts (guard against negatives)
    let smx = if l2[0] >= 2 {
        overlap_prim_gau_obara_saika_hybride(l1, &[l2[0] - 2, l2[1], l2[2]], alpha, beta, a, b)
    } else {
        0.0
    };
    let smy = if l2[1] >= 2 {
        overlap_prim_gau_obara_saika_hybride(l1, &[l2[0], l2[1] - 2, l2[2]], alpha, beta, a, b)
    } else {
        0.0
    };
    let smz = if l2[2] >= 2 {
        overlap_prim_gau_obara_saika_hybride(l1, &[l2[0], l2[1], l2[2] - 2], alpha, beta, a, b)
    } else {
        0.0
    };

    OverlapBlock {
        s0,
        sp: [spx, spy, spz],
        sm: [smx, smy, smz],
    }
}

/// Primitive kinetic, acting on the **ket** (β, l2).
#[inline]
pub fn kinetic_prim_gau_obara_saika(
    l1: &[isize; 3],
    l2: &[isize; 3],
    alpha: f64,
    beta: f64,
    a: &[f64; 3],
    b: &[f64; 3],
) -> f64 {
    let ob = build_overlap_block_for_kinetic(l1, l2, alpha, beta, a, b);

    let l2x = l2[0] as f64;
    let l2y = l2[1] as f64;
    let l2z = l2[2] as f64;
    let l2sum = l2x + l2y + l2z;

    beta * (2.0 * l2sum + 3.0) * ob.s0
        - 2.0 * beta * beta * (ob.sp[0] + ob.sp[1] + ob.sp[2])
        - 0.5
            * (l2x * (l2x - 1.0) * ob.sm[0]
                + l2y * (l2y - 1.0) * ob.sm[1]
                + l2z * (l2z - 1.0) * ob.sm[2])
}

/// Primitive kinetic, **symmetrized**: average of acting on ket (β,l2) and acting on bra (α,l1).
#[inline]
pub fn kinetic_prim_gau_obara_saika_sym(
    l1: &[isize; 3],
    l2: &[isize; 3],
    alpha: f64,
    beta: f64,
    a: &[f64; 3],
    b: &[f64; 3],
) -> f64 {
    // Act on ket
    let t_ket = kinetic_prim_gau_obara_saika(l1, l2, alpha, beta, a, b);

    // Act on bra: swap roles of (l1, alpha, A) and (l2, beta, B).
    // Reuse the same batching helper by swapping arguments.
    let ob_bra = {
        // build block where we shift the "bra" (now treated as ket by swapping)
        let s0 = overlap_prim_gau_obara_saika_hybride(l1, l2, alpha, beta, a, b);

        // +2 on l1 (equivalent to +2 on ket after swapping)
        let spx =
            overlap_prim_gau_obara_saika_hybride(&[l1[0] + 2, l1[1], l1[2]], l2, alpha, beta, a, b);
        let spy =
            overlap_prim_gau_obara_saika_hybride(&[l1[0], l1[1] + 2, l1[2]], l2, alpha, beta, a, b);
        let spz =
            overlap_prim_gau_obara_saika_hybride(&[l1[0], l1[1], l1[2] + 2], l2, alpha, beta, a, b);

        // -2 on l1 (guard)
        let smx = if l1[0] >= 2 {
            overlap_prim_gau_obara_saika_hybride(&[l1[0] - 2, l1[1], l1[2]], l2, alpha, beta, a, b)
        } else {
            0.0
        };
        let smy = if l1[1] >= 2 {
            overlap_prim_gau_obara_saika_hybride(&[l1[0], l1[1] - 2, l1[2]], l2, alpha, beta, a, b)
        } else {
            0.0
        };
        let smz = if l1[2] >= 2 {
            overlap_prim_gau_obara_saika_hybride(&[l1[0], l1[1], l1[2] - 2], l2, alpha, beta, a, b)
        } else {
            0.0
        };

        OverlapBlock {
            s0,
            sp: [spx, spy, spz],
            sm: [smx, smy, smz],
        }
    };

    let l1x = l1[0] as f64;
    let l1y = l1[1] as f64;
    let l1z = l1[2] as f64;
    let l1sum = l1x + l1y + l1z;

    let t_bra = alpha * (2.0 * l1sum + 3.0) * ob_bra.s0
        - 2.0 * alpha * alpha * (ob_bra.sp[0] + ob_bra.sp[1] + ob_bra.sp[2])
        - 0.5
            * (l1x * (l1x - 1.0) * ob_bra.sm[0]
                + l1y * (l1y - 1.0) * ob_bra.sm[1]
                + l1z * (l1z - 1.0) * ob_bra.sm[2]);

    0.5 * (t_ket + t_bra)
}
