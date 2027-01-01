//! Results of a UNOSLGPT2 calculation.

/// One geminal of the SLG reference.
#[derive(Clone, Debug)]
pub struct GeminalReport {
    /// UNO occupations of the subspace orbitals (`1 + lambda`, `1 - lambda`
    /// for a split pair; 2 for a doubly occupied orbital).
    pub occupations: Vec<f64>,
    /// Corresponding-orbital overlap `lambda` of the UHF pair.
    pub overlap: f64,
    /// SLG parameters of Eq. 10 of the paper (degrees); zero for a
    /// doubly occupied orbital. `delta` is the singlet-triplet mixing angle.
    pub gamma_degrees: f64,
    pub delta_degrees: f64,
    /// UHF values of the same parameters (Eq. 11), degrees.
    pub gamma_uhf_degrees: f64,
    pub delta_uhf_degrees: f64,
    /// Weight of the open-shell singlet `(i j + j i)/sqrt2` in the geminal.
    pub open_singlet_weight: f64,
    /// `E_mu,0`, Eh.
    pub energy: f64,
    pub triplet_root: bool,
}

/// Second-order contributions by excitation class, Eh.
#[derive(Clone, Debug, Default)]
pub struct SecondOrderParts {
    /// Categories II-IV (no electron in the virtual space).
    pub static_part: f64,
    /// One electron in the virtual space (identical for V1 and V2).
    pub one_virtual: f64,
    /// Two electrons in the virtual space, one-electron V partitioning.
    pub two_virtual_v1: Option<f64>,
    /// Two electrons in the virtual space, two-electron V partitioning.
    pub two_virtual_v2: Option<f64>,
    /// Energy by case label, Eh.
    pub by_case: Vec<(String, f64)>,
    /// Smallest |denominator| met, Eh (intruder diagnostic).
    pub smallest_denominator: f64,
}

#[derive(Clone, Debug)]
pub struct UnoslgptResult {
    pub uhf_energy: f64,
    pub uhf_spin_squared: f64,
    pub nuclear_repulsion_energy: f64,
    /// Total SLG energy (with nuclear repulsion).
    pub slg_energy: f64,
    pub slg_spin_squared: f64,
    /// `E^(0) = sum_mu E_mu,0` (electronic).
    pub zero_order_energy: f64,
    pub second_order: SecondOrderParts,
    /// `E_SLG + E2(static)`.
    pub static_energy: f64,
    /// `E_SLG + E2` with the V1 partitioning, if evaluated.
    pub total_energy_v1: Option<f64>,
    /// `E_SLG + E2` with the V2 partitioning, if evaluated.
    pub total_energy_v2: Option<f64>,
    pub geminals: Vec<GeminalReport>,
    pub split_pairs: usize,
    pub geminal_orbitals: usize,
    pub virtual_orbitals: usize,
    pub slg_iterations: usize,
    pub triplet: bool,
    pub wall_seconds: f64,
}
