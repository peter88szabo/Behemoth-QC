//! Where a GW calculation spent its time.
//!
//! Carried on every GW result and printed by default. A quasiparticle
//! calculation has half a dozen stages with wildly different scaling -- the
//! integral transform is `N^4`ish, the particle-hole diagonalisation is
//! `nS^3`, the excitation densities are `n^2 nS` in memory, the self-energy is
//! a sum over poles and the quasiparticle solve is a handful of function
//! evaluations. Which one dominates changes completely between a small
//! molecule and a large one, and between the spectral and contour routes.
//!
//! Reporting only a total makes that invisible, and turns every performance
//! question into a re-instrumentation exercise.

/// Per-stage wall times for a GW calculation.
///
/// Stages a given route does not have stay zero and are skipped when printing.
/// A zero is information: the contour route genuinely has no particle-hole
/// diagonalisation, and the spectral route genuinely has no frequency
/// quadrature.
#[derive(Clone, Copy, Debug, Default)]
pub struct GwTimings {
    /// Building the `Sig_x - v_xc` correction. Kohn-Sham references only.
    pub exchange_correlation_correction: f64,
    /// Transforming two-electron integrals into the molecular-orbital basis,
    /// or building the three-index factors on the contour route.
    pub integral_transform: f64,
    /// Building and solving the particle-hole problem. Spectral route only.
    pub screening: f64,
    /// Contracting `rho(p,q,m)`. Spectral route only, and the stage that
    /// usually decides whether a calculation fits in memory.
    pub excitation_density: f64,
    /// The imaginary-frequency sweep: `chi0` plus one Cholesky per point.
    /// Contour route only.
    pub quadrature: f64,
    /// Evaluating `Sig_c` and `Z` on the mean-field energies.
    pub self_energy: f64,
    /// Solving the quasiparticle equation for every orbital.
    pub quasiparticle: f64,
    pub total: f64,
}

impl GwTimings {
    fn percentage(&self, part: f64) -> f64 {
        if self.total > 0.0 {
            100.0 * part / self.total
        } else {
            0.0
        }
    }

    pub fn report(&self) {
        println!();
        println!("  GW timing breakdown");
        for (label, value) in [
            ("Sig_x - v_xc correction", self.exchange_correlation_correction),
            ("Integral transform", self.integral_transform),
            ("Screening (build + diagonalise)", self.screening),
            ("Excitation densities", self.excitation_density),
            ("Imaginary-frequency quadrature", self.quadrature),
            ("Self-energy on the diagonal", self.self_energy),
            ("Quasiparticle equation", self.quasiparticle),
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
