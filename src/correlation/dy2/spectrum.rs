/// Outcome of the quasiparticle root search for one orbital.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RootStatus {
    /// Frozen orbital: no root is solved because its shift is never used.
    Frozen,

    /// Outside the dressed set: this orbital deliberately keeps its
    /// Hartree-Fock energy, as in the occupied-only `DY2-occ` variant.
    Undressed,

    /// One-shot Dyson map, evaluated once at the Hartree-Fock energy.
    OneShot,

    /// Nonlinear root converged with the undamped fixed-point iteration alone.
    Converged,

    /// Nonlinear root converged only after finite-damping continuation.
    ConvergedAfterContinuation,
}

impl RootStatus {
    /// Returns the short label printed in the per-orbital diagnostic table.
    pub fn label(self) -> &'static str {
        match self {
            Self::Frozen => "frozen",
            Self::Undressed => "undressed",
            Self::OneShot => "one-shot",
            Self::Converged => "converged",
            Self::ConvergedAfterContinuation => "continued",
        }
    }
}

/// Correlation-dressed one-particle spectrum and its root diagnostics.
///
/// Every vector is indexed by spatial molecular orbital and has one entry per
/// orbital of the reference, so an index is directly comparable with the
/// Hartree-Fock orbital list. Frozen orbitals carry their Hartree-Fock energy,
/// a zero shift, and `RootStatus::Frozen`.
#[derive(Debug, Clone)]
pub struct QuasiparticleSpectrum {
    /// Canonical Hartree-Fock orbital energies in Hartree.
    pub hartree_fock_energies: Vec<f64>,

    /// Correlation-dressed one-particle energies in Hartree.
    pub quasiparticle_energies: Vec<f64>,

    /// Difference between the dressed and the Hartree-Fock energy in Hartree.
    pub shifts: Vec<f64>,

    /// Dyson residual at the reported root, evaluated without damping.
    ///
    /// This is an independent convergence test: it is recomputed from the
    /// converged energies rather than inherited from the iteration.
    pub residuals: Vec<f64>,

    /// Quasiparticle weights, reported as a diagnostic only.
    ///
    /// These weights are never multiplied into the correlation energy because no
    /// such factor appears in the DY2 or MP2-MP2 energy definition.
    pub z_factors: Vec<f64>,

    /// Distance from each root to the nearest self-energy pole in Hartree.
    pub nearest_pole_distances: Vec<f64>,

    /// Fixed-point pass at which each root first satisfied both tolerances.
    pub converged_at_iteration: Vec<usize>,

    /// Per-orbital root-search outcome.
    pub status: Vec<RootStatus>,

    /// Number of orbitals excluded from correlation at the bottom of the spectrum.
    pub frozen_occupied_orbitals: usize,

    /// Index of the first orbital that carries a solved quasiparticle root.
    pub first_dressed_orbital: usize,

    /// Number of orbitals that carry a solved quasiparticle root.
    pub dressed_orbitals: usize,

    /// Number of doubly occupied spatial orbitals in the reference.
    pub occupied_orbitals: usize,

    /// Total number of undamped self-energy passes performed.
    pub self_energy_passes: usize,

    /// Number of finite-damping continuation stages that were actually used.
    pub continuation_stages: usize,
}

impl QuasiparticleSpectrum {
    /// Returns the index range of orbitals that carry a solved root.
    pub fn root_range(&self) -> std::ops::Range<usize> {
        self.first_dressed_orbital..self.first_dressed_orbital + self.dressed_orbitals
    }

    /// Returns the Hartree-Fock highest-occupied to lowest-virtual gap in Hartree.
    pub fn hartree_fock_gap(&self) -> f64 {
        self.hartree_fock_energies[self.occupied_orbitals]
            - self.hartree_fock_energies[self.occupied_orbitals - 1]
    }

    /// Returns the dressed highest-occupied to lowest-virtual gap in Hartree.
    ///
    /// Both methods keep the Hartree-Fock orbitals, so the frontier orbitals are
    /// still identified by their reference occupation rather than by re-sorting
    /// the dressed spectrum.
    pub fn quasiparticle_gap(&self) -> f64 {
        self.quasiparticle_energies[self.occupied_orbitals]
            - self.quasiparticle_energies[self.occupied_orbitals - 1]
    }

    /// Returns the largest absolute Dyson residual over all solved roots.
    pub fn largest_residual(&self) -> f64 {
        self.root_range()
            .map(|orbital| self.residuals[orbital].abs())
            .fold(0.0, f64::max)
    }

    /// Returns the most negative and most positive shift over all solved roots.
    pub fn shift_extrema(&self) -> (f64, f64) {
        let mut smallest = f64::INFINITY;
        let mut largest = f64::NEG_INFINITY;
        for orbital in self.root_range() {
            smallest = smallest.min(self.shifts[orbital]);
            largest = largest.max(self.shifts[orbital]);
        }
        (smallest, largest)
    }

    /// Lists solved roots lying closer to a pole than the supplied minimum.
    pub fn pole_adjacent_orbitals(&self, minimum_pole_distance: f64) -> Vec<usize> {
        self.root_range()
            .filter(|orbital| self.nearest_pole_distances[*orbital] < minimum_pole_distance)
            .collect()
    }

    /// Lists solved roots whose quasiparticle weight is below the threshold.
    pub fn low_weight_orbitals(&self, low_z_warning: f64) -> Vec<usize> {
        self.root_range()
            .filter(|orbital| self.z_factors[*orbital] < low_z_warning)
            .collect()
    }
}
