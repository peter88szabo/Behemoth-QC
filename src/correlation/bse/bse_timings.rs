//! Where a Bethe-Salpeter calculation spent its time.
//!
//! Carried on the result and printed by default, as every method in Behemoth
//! is. BSE's cost is dominated by whichever of two `nS^3` diagonalisations is
//! larger -- the RPA screening inside GW, or the BSE matrix itself -- and the
//! kernel between them is `n_occ^2 n_virt^2 nS`, which overtakes both as the
//! virtual space grows. A total alone hides which one to attack.

/// Per-stage wall times for a Bethe-Salpeter calculation.
///
/// The GW stage is reported as one number here; its own breakdown is on the
/// `G0W0Result` this carries alongside it.
#[derive(Clone, Copy, Debug, Default)]
pub struct BseTimings {
    /// The whole underlying G0W0, screening and quasiparticle solve included.
    pub gw: f64,
    /// Contracting the static screened kernel from `rho` and `Om`.
    pub static_kernel: f64,
    /// Assembling the `A` matrices, integral blocks included.
    pub matrix_build: f64,
    /// Diagonalising them, once per spin channel requested.
    pub diagonalisation: f64,
    /// The first-order dynamical correction, when requested. One `nS x nS`
    /// kernel build per root, so it scales with the roots asked for where
    /// nothing else in BSE does.
    pub dynamical: f64,
    pub total: f64,
}

impl BseTimings {
    fn percentage(&self, part: f64) -> f64 {
        if self.total > 0.0 {
            100.0 * part / self.total
        } else {
            0.0
        }
    }

    pub fn report(&self) {
        println!();
        println!("  BSE timing breakdown");
        for (label, value) in [
            ("Underlying G0W0", self.gw),
            ("Static screened kernel", self.static_kernel),
            ("A matrix build", self.matrix_build),
            ("Diagonalisation", self.diagonalisation),
            ("Dynamical correction", self.dynamical),
        ] {
            if value > 0.0 {
                println!(
                    "    {label:<38}{value:>7.3} s  ({:>5.1}%)",
                    self.percentage(value)
                );
            }
        }
        println!("    {:<38}{:>7.3} s", "Total", self.total);
    }
}
