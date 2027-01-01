//! The interface every CASSCF orbital solver implements.
//!
//! What the solvers disagree about is small: given the gradient and a curvature
//! estimate, which direction to move. Everything around that -- the trust
//! radius, the line search, the CI re-solve, the convergence test -- is the
//! same work whichever one is chosen, and lives once in the driver.
//!
//! Keeping the boundary this narrow is what makes a new solver one file rather
//! than a rewrite, which matters because the right choice is genuinely
//! system-dependent: a dense quasi-Newton update is excellent while the
//! parameter count is small and useless once it is large, and the reverse is
//! true of methods that never form the matrix at all.

/// A rule for turning a gradient into a search direction.
pub trait OrbitalStep {
    /// The search direction, in the packed rotation parameters.
    ///
    /// `curvature` is the analytic orbital-Hessian diagonal at the current
    /// orbitals, already floored to be strictly positive. It is recomputed by
    /// the driver every cycle, so an implementation may rely on it being
    /// current rather than a starting guess.
    ///
    /// The returned vector points downhill; the driver scales it.
    fn direction(&mut self, gradient: &[f64], curvature: &[f64]) -> Vec<f64>;

    /// Record an accepted step and the gradient change it produced.
    ///
    /// Called once per accepted macro-iteration, after the new gradient is
    /// known. Implementations that keep no history ignore it.
    fn record(&mut self, _step: &[f64], _gradient_change: &[f64]) {}

    /// Name for the convergence banner.
    fn name(&self) -> &'static str;
}

pub(super) fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}
