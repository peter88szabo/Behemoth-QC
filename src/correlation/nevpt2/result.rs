//! The SC-NEVPT2 result.

/// Independent directions retained by canonical orthogonalization of one
/// active-space metric, before summation over its external indices.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MetricRank {
    pub retained: usize,
    pub functions: usize,
}

/// One of the eight perturber classes.
#[derive(Debug, Clone)]
pub struct ClassEnergy {
    /// PySCF-style label (`Sijrs`, `Srsi`, `Sijr`, `Srs`, `Sij`, `Sir`, `Sr`, `Si`).
    pub label: &'static str,
    /// Angeli's label, e.g. `(0)`, `(-1)'`.
    pub class: &'static str,
    pub energy: f64,
    /// Present for the seven PC classes with an active overlap matrix.
    /// The MP2-like Sijrs class and ordinary SC classes have no such metric.
    pub pc_metric: Option<MetricRank>,
    pub seconds: f64,
    /// QD-NEVPT2: this class's coupling to each bra root (empty otherwise).
    pub couplings: Vec<f64>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct NevptTimings {
    /// Per-root Fock build and canonicalisation (zero on the single-state path).
    pub canonicalisation_seconds: f64,
    /// QD-NEVPT2: transition densities to the bra roots.
    pub transition_seconds: f64,
    pub factor_seconds: f64,
    pub density_seconds: f64,
    pub class_seconds: f64,
    pub wall_seconds: f64,
}

#[derive(Debug, Clone)]
pub struct NevptResult {
    /// The CI root (0 = lowest) this correction belongs to.
    pub root: usize,
    pub classes: Vec<ClassEnergy>,
    /// Sum of the eight class energies.
    pub correlation_energy: f64,
    /// The CASSCF/CASCI energy of the root.
    pub reference_energy: f64,
    pub total_energy: f64,
    /// Number of three-index vectors used.
    pub factor_rank: usize,
    pub timings: NevptTimings,
}
