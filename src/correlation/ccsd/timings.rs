//! Where a CCSD calculation spent its time.
//!
//! Carried on every result and printed by default. The iteration terms are
//! split the way their costs scale -- the particle-particle ladder
//! (`o^2 v^4`), the ring and t1-ovvv products (`o^3 v^3`) and everything else
//! (`o^4 v^2`, `o^2 v^3` and below) -- because a wall time alone cannot say
//! whether the iteration count or the cost of one iteration needs the work.

/// Per-stage wall times for a CCSD calculation, in seconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct CcsdTimings {
    /// MO integral blocks, the packed ladder integrals included.
    pub integral_transform: f64,
    /// `sum_cd (ac|bd) tau_ij^cd` over packed symmetric/antisymmetric pairs.
    pub ladder: f64,
    /// The `o^3 v^3` products: two ring intermediates, their two
    /// applications and the t1-dressed ovvv-tau term.
    pub ring_terms: f64,
    /// All other residual terms and the permuted copies between products.
    pub other_terms: f64,
    /// DIIS extrapolation and the energy.
    pub diis: f64,
    /// The (T) correction.
    pub triples: f64,
    /// MP2 starting amplitudes and their energy (iteration 0).
    pub mp2: f64,
    /// (T) split, seconds summed over workers: GEMMs, assembling W from
    /// the GEMM outputs, and the r3 energy contraction.
    pub triples_worker_seconds: [f64; 3],
    /// Number of amplitude updates.
    pub iterations: usize,
    pub total: f64,
}

impl CcsdTimings {
    fn percentage(&self, part: f64) -> f64 {
        if self.total > 0.0 {
            100.0 * part / self.total
        } else {
            0.0
        }
    }

    /// Seconds of all amplitude updates (residual, DIIS, energy).
    pub fn iteration_seconds(&self) -> f64 {
        self.ladder + self.ring_terms + self.other_terms + self.diis
    }

    /// Seconds of one amplitude update on average.
    pub fn seconds_per_iteration(&self) -> f64 {
        if self.iterations == 0 {
            return 0.0;
        }
        (self.ladder + self.ring_terms + self.other_terms + self.diis) / self.iterations as f64
    }

    pub fn report(&self) {
        println!();
        println!("  CCSD timing breakdown");
        for (label, value) in [
            ("Integral transform", self.integral_transform),
            ("MP2 start (iteration 0)", self.mp2),
            ("Ladder (packed tau+/-)", self.ladder),
            ("Ring + ovvv-tau (o^3 v^3)", self.ring_terms),
            ("Other residual terms", self.other_terms),
            ("DIIS + energy", self.diis),
            ("(T) correction", self.triples),
        ] {
            if value > 0.0 {
                println!("    {label:<34} {value:>9.3} s  ({:>5.1}%)", self.percentage(value));
            }
        }
        if self.triples > 0.0 {
            for (label, value) in [
                ("  (T) GEMMs", self.triples_worker_seconds[0]),
                ("  (T) W assembly", self.triples_worker_seconds[1]),
                ("  (T) energy", self.triples_worker_seconds[2]),
            ] {
                println!("    {label:<34} {value:>9.3} s  (summed over workers)");
            }
        }
        println!(
            "    {:<34} {:>9.1} ms  ({} iterations)",
            "Per iteration",
            1.0e3 * self.seconds_per_iteration(),
            self.iterations
        );
        println!("    {:<34} {:>9.3} s", "Total", self.total);
    }
}
