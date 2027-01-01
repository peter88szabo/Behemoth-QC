//! Smooth burial: how much of a tessera survives, and how that changes when
//! the atoms move.
//!
//! The cavity is a union of atomic spheres, and a surface point on atom `A`
//! counts only in so far as it lies outside every *other* sphere. Deciding
//! that with a hard test -- in or out -- makes the surface area, and with it
//! the energy, jump as atoms move. The jump is small but it is a
//! discontinuity, and a discontinuous energy has no gradient at all where it
//! matters: a geometry optimisation stalls on it and a dynamics trajectory
//! conserves nothing across it.
//!
//! So burial is graded instead. Each tessera carries a weight in `[0, 1]`,
//! the product over all other atoms of a switching function that goes
//! smoothly from zero well inside a sphere to one well outside it, and the
//! tessera's area is scaled by that weight. The idea is York and Karplus's
//! (*J. Phys. Chem. A* **103**, 11060 (1999)); the particular function here is
//! the quintic smoothstep
//!
//! ```text
//! s(t) = t^3 (6 t^2 - 15 t + 10),   t = (d - R + w) / 2w  clamped to [0, 1]
//! ```
//!
//! which is `C^2` -- its value and first derivative vanish at both ends, so
//! the energy is twice differentiable and the gradient has no kinks. A cubic
//! smoothstep would give a continuous gradient but a discontinuous Hessian,
//! which a quasi-Newton optimiser notices.
//!
//! The width `w` is a fraction of each sphere's radius rather than an
//! absolute length, so the switching region scales with the atom: a hydrogen
//! and an iodine get switching shells of proportionate thickness rather than
//! the same one.

/// Fraction of a sphere radius over which burial is switched on.
///
/// The shell runs from `R(1 - w)` to `R(1 + w)`. Ten per cent is wide enough
/// that a tessera takes several optimisation steps to cross it -- which is
/// what makes the energy smooth in practice and not merely in principle --
/// and narrow enough that the switched surface still follows the union of
/// spheres closely.
pub const DEFAULT_SWITCHING_WIDTH: f64 = 0.10;

/// `s(d)` and `ds/dd` for one sphere of radius `radius` at distance `d`.
///
/// Zero for `d <= R(1-w)` (buried), one for `d >= R(1+w)` (exposed), quintic
/// in between.
#[inline]
pub fn switch_and_derivative(d: f64, radius: f64, width: f64) -> (f64, f64) {
    let half = radius * width;
    let lower = radius - half;
    let upper = radius + half;
    if d <= lower {
        return (0.0, 0.0);
    }
    if d >= upper {
        return (1.0, 0.0);
    }
    let span = upper - lower;
    let t = (d - lower) / span;
    let t2 = t * t;
    let value = t2 * t * (t * (6.0 * t - 15.0) + 10.0);
    // ds/dt = 30 t^2 (t - 1)^2, and dt/dd = 1/span.
    let derivative = 30.0 * t2 * (t - 1.0) * (t - 1.0) / span;
    (value, derivative)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The switch must be exactly zero and one outside the shell, and its
    /// derivative must vanish at both ends -- that vanishing is what makes
    /// the energy smooth where a tessera appears or disappears.
    #[test]
    fn the_switch_is_flat_outside_the_shell_and_smooth_at_its_ends() {
        let (radius, width) = (2.0, 0.1);
        let (lower, upper) = (radius * (1.0 - width), radius * (1.0 + width));
        assert_eq!(switch_and_derivative(lower - 0.5, radius, width), (0.0, 0.0));
        assert_eq!(switch_and_derivative(upper + 0.5, radius, width), (1.0, 0.0));
        for (d, expected) in [(lower, 0.0), (upper, 1.0)] {
            let (value, derivative) = switch_and_derivative(d + 1e-12, radius, width);
            assert!((value - expected).abs() < 1e-9, "at {d} the switch is {value}, not {expected}");
            assert!(derivative.abs() < 1e-6, "the derivative must vanish at the shell edge, got {derivative}");
        }
        // Halfway is a half, by the symmetry of the quintic.
        let (mid, _) = switch_and_derivative(radius, radius, width);
        assert!((mid - 0.5).abs() < 1e-12);
    }

    /// The analytic derivative must match finite differences everywhere in
    /// the shell. Every cavity gradient rests on this one function.
    #[test]
    fn the_switch_derivative_matches_finite_differences() {
        let (radius, width) = (3.2, 0.12);
        let h = 1e-7;
        for step in 1..200 {
            let d = radius * (1.0 - width) + step as f64 * radius * 2.0 * width / 200.0;
            let (_, analytic) = switch_and_derivative(d, radius, width);
            let (plus, _) = switch_and_derivative(d + h, radius, width);
            let (minus, _) = switch_and_derivative(d - h, radius, width);
            let numeric = (plus - minus) / (2.0 * h);
            assert!(
                (analytic - numeric).abs() < 1e-5 * (1.0 + analytic.abs()),
                "at d={d}: analytic {analytic}, numeric {numeric}"
            );
        }
    }

    /// The switch must rise monotonically: a tessera cannot become more
    /// buried by moving further out.
    #[test]
    fn the_switch_is_monotonic() {
        let (radius, width) = (1.7, 0.1);
        let mut previous = -1.0;
        for step in 0..=100 {
            let d = radius * (1.0 - width) + step as f64 * radius * 2.0 * width / 100.0;
            let (value, derivative) = switch_and_derivative(d, radius, width);
            assert!(value >= previous - 1e-12, "the switch fell from {previous} to {value}");
            assert!(derivative >= -1e-12, "the derivative went negative: {derivative}");
            previous = value;
        }
    }
}
