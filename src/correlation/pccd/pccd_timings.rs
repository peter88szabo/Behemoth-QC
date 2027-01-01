//! Where a pCCD calculation spent its time.
//!
//! Carried on every pCCD result and printed by default, as every method in
//! Behemoth is. pCCD is unusual in that its correlation treatment is cheaper
//! than MP2's -- the amplitudes are `O x V`, not `O^2 V^2`, and the residual
//! is `O(O^2 V + O V^2)` -- so essentially all of a Stage 1 run is the integral
//! transform. Reporting a total alone would hide that inversion and make the
//! amplitude solver look like the thing to optimise when it never is.

/// Per-stage wall times for a pCCD calculation.
///
/// Stages a given route does not have stay zero and are skipped when printing.
#[derive(Clone, Copy, Debug, Default)]
pub struct PccdTimings {
    /// Transforming two-electron integrals into the molecular-orbital basis
    /// and slicing out the five diagonal-pair arrays.
    pub integral_transform: f64,
    /// The `t` amplitude iterations, DIIS extrapolation included. Under
    /// orbital optimisation this accumulates over every macro-iteration and
    /// every line-search trial, each of which is a full amplitude solve --
    /// the line search is usually the largest single cost in an optimisation,
    /// and attributing it anywhere else would hide that.
    pub amplitudes: f64,
    /// The Lambda (`z`) amplitude iterations.
    pub multipliers: f64,
    /// Building the `N^3` gradient integrals and contracting the gradient.
    pub orbital_gradient: f64,
    pub total: f64,
}

impl PccdTimings {
    fn percentage(&self, part: f64) -> f64 {
        if self.total > 0.0 {
            100.0 * part / self.total
        } else {
            0.0
        }
    }

    pub fn report(&self) {
        println!();
        println!("  pCCD timing breakdown");
        for (label, value) in [
            ("Integral transform", self.integral_transform),
            ("t amplitudes", self.amplitudes),
            ("Lambda amplitudes", self.multipliers),
            ("Orbital gradient", self.orbital_gradient),
        ] {
            if value > 0.0 {
                println!(
                    "    {label:<34} {value:>9.3} s  ({:>5.1}%)",
                    self.percentage(value)
                );
            }
        }
        println!("    {:<34} {:>9.3} s", "Total", self.total);
    }
}
