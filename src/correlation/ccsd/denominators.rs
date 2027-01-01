//! Active orbital energy denominators of the CCSD Jacobi preconditioner.
//! The MP2 guess uses exactly these same denominators before the first
//! residual. Reject unresolved divisions before either solver uses them.

use anyhow::{ensure, Result};

/// Check D_ia = ε_i − ε_a and D_ijab = ε_i + ε_j − ε_a − ε_b, in Eh,
/// on occupied and virtual Fock diagonals in each active spin space.
/// Restricted spatial levels occur in both spin lists. Opposite spins may
/// use the same spatial orbital. A same-spin double must have distinct
/// holes and distinct particles, even for exactly degenerate levels.
///
/// Use the MP2 absolute floor plus the same allowance for rounding as the
/// triples check. Four-term sums can lose precision under cancellation
/// and must be representable before division. Preserve the sign and value
/// of every resolved denominator. This is a numerical guard, without a
/// level shift or a presumption that inverted occupations are physical.
pub(crate) fn check_amplitude_denominators(
    occupied: [&[f64]; 2],
    virtuals: [&[f64]; 2],
) -> Result<()> {
    let mut scale = 0.0f64;
    for &x in occupied.iter().chain(&virtuals).copied().flatten() {
        ensure!(
            x.is_finite() && x.abs() <= f64::MAX / 8.0,
            "CCSD cannot form finite denominators from orbital energy {x:e} Eh"
        );
        scale = scale.max(x.abs());
    }
    let floor = 1e-12 + 32.0 * f64::EPSILON * scale;
    let mut positive = false;
    let mut negative = false;
    for (s, spin) in ["alpha", "beta"].into_iter().enumerate() {
        for &i in occupied[s] {
            for &a in virtuals[s] {
                let d = i - a;
                ensure!(
                    d.abs() > floor,
                    "singular or near-zero CCSD singles denominator in {spin}, D = {d:.12e} Eh, numerical floor = {floor:.12e} Eh"
                );
                positive |= d > 0.0;
                negative |= d < 0.0;
            }
        }
    }

    // For ordinary gapped occupations both gaps in every D_ijab have
    // the same sign. The single-gap test then bounds all double gaps.
    if !(positive && negative) {
        return Ok(());
    }

    // Opposite signs can cancel in the interior. For each i,j,a, binary
    // search the sorted virtual list for b ≈ i+j−a. Only the neighbours
    // of that point matter. Sorting copies preserves all MO assignments.
    let sorted = virtuals.map(|v| {
        let mut values = v.to_vec();
        values.sort_unstable_by(f64::total_cmp);
        values
    });
    for (s, t, spin) in [
        (0, 0, "alpha-alpha"),
        (1, 1, "beta-beta"),
        (0, 1, "alpha-beta"),
    ] {
        for (i, &ei) in occupied[s].iter().enumerate() {
            for (j, &ej) in occupied[t].iter().enumerate() {
                if s == t && j >= i {
                    continue;
                }
                for (a, &ea) in sorted[s].iter().enumerate() {
                    let target = ei + ej - ea;
                    let candidates = &sorted[t];
                    let cut = candidates.partition_point(|&eb| eb < target);
                    // The nearest candidate on either side may be the
                    // same-spin orbital a. Include one more on both sides.
                    for b in cut.saturating_sub(2)..(cut + 2).min(candidates.len()) {
                        if s == t && b == a {
                            continue;
                        }
                        let d = target - candidates[b];
                        ensure!(
                            d.abs() > floor,
                            "singular or near-zero CCSD doubles denominator in {spin}, D = {d:.12e} Eh, numerical floor = {floor:.12e} Eh"
                        );
                    }
                }
            }
        }
    }
    Ok(())
}
