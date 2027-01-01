//! Results of a ring-series analysis.

use super::exchange::ExchangeAnalysis;

/// The static diagnostic and the large-order amplitude.
#[derive(Clone, Debug)]
pub struct StaticDiagnostic {
    /// `rho = ||Q(0)||_2 = rho(K_0)`; the radius is `R = 1 / rho`.
    pub rho: f64,
    /// Eigenvalues of `Q(0)` within the degeneracy tolerance of `rho`.
    pub degeneracy: usize,
    /// The largest eigenvalue below the leading cluster.
    pub next_eigenvalue: f64,
    /// `c_k` of the leading cluster: eigenvalues of `X^T Q3 X / rho`.
    pub curvature: Vec<f64>,
    /// `sum_k 1 / (4 sqrt(pi c_k))`: the limit of `|E^(m)| R^m m^(3/2)`.
    pub amplitude: f64,
    /// `(eigenvalue, amplitude)` of each component of the leading clusters,
    /// for the multi-mode estimate `sum_k A_k rho_k^m m^(-3/2)`.
    pub modes: Vec<(f64, f64)>,
}

/// Grid convergence of the sweep, from a second sweep with twice the points.
#[derive(Clone, Copy, Debug)]
pub struct GridCheck {
    pub points: usize,
    pub change_e_drpa: f64,
    pub change_u_c: f64,
    /// Relative change of `E^(M)` at the highest order.
    pub relative_change_highest_order: f64,
}

#[derive(Clone, Debug)]
pub struct RatioTests {
    /// `|E^(m)/E^(m-1)|` never decreases (positive-moment property).
    pub monotone: bool,
    /// First order whose ratio exceeds one: certifies divergence.
    pub first_ratio_above_one: Option<usize>,
    /// Domb-Sykes extrapolation of the ratios over the last third of the
    /// orders: `rho` and the exponent `gamma` (1/2 for a square root).
    pub rho_domb_sykes: f64,
    pub exponent: f64,
    /// `|E^(m)| R^m m^(3/2) / A` at selected orders (tends to 1).
    pub amplitude_ratio: Vec<(usize, f64)>,
    /// The same against the multi-mode estimate.
    pub amplitude_ratio_multimode: Vec<(usize, f64)>,
    pub last_ratio: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct MomentBounds {
    pub e2: f64,
    pub e3: f64,
    /// Positive-moment (Stieltjes) bounds from `E^(2)`, `E^(3)` and `rho`.
    pub lower: f64,
    pub upper: f64,
    /// `E^(2) <= E_dRPA <= g(rho) E^(2)` with `g(x) = 2 (x - ln(1+x)) / x^2`.
    pub g_rho: f64,
    pub satisfied: bool,
    /// `E_dRPA / E^(2)`.
    pub eta: f64,
}

/// Conformally mapped partial sums at full coupling.
#[derive(Clone, Debug)]
pub struct ConformalSums {
    pub w1: f64,
    /// `(n, mapped partial sum through order n)`.
    pub sums: Vec<(usize, f64)>,
    /// `(n, bound on the change of the sum from the grid-check change of the
    /// coefficients)`, when the grid was checked.
    pub input_error_bound: Vec<(usize, f64)>,
}

#[derive(Clone, Debug)]
pub struct SoftMode {
    /// Coupling where the lowest `Omega^2` of the scaled dRPA problem
    /// vanishes; the prediction is `-R`.
    pub lambda_zero: f64,
    /// `(lambda, lowest Omega^2)` along the scan.
    pub scan: Vec<(f64, f64)>,
}

/// Quadrature-free checks on the dense transition-space matrices.
#[derive(Clone, Debug, Default)]
pub struct DenseChecks {
    /// `(sum Omega - tr A) / 2`.
    pub e_drpa_plasmon: Option<f64>,
    /// `E^(2) = -1/2 sum V^2 / (D_p + D_q)`.
    pub e2_dense: Option<f64>,
    /// `E^(m)` from the ring-CCD recursion, `m = 2..`.
    pub recursion: Vec<f64>,
    /// `E^(m)` from the explicit transition-cycle sums with the Hurwitz gap
    /// kernel, `m = 2..` (indices 0 and 1 unused; empty when not requested).
    pub cycle_sums: Vec<f64>,
}

/// Wall seconds per stage.
#[derive(Clone, Copy, Debug, Default)]
pub struct RingSeriesTimings {
    pub factors: f64,
    pub static_diagnostic: f64,
    pub frequency_sweep: f64,
    pub grid_check: f64,
    pub dense: f64,
    pub recursion: f64,
    pub cycle_sums: f64,
    pub soft_mode: f64,
    pub conformal: f64,
    /// Particle-hole exchange analysis including factors, stability spectra, phRPAx series.
    pub exchange: f64,
    pub total: f64,
}

#[derive(Clone, Debug)]
pub struct RingSeriesAnalysis {
    pub transitions: usize,
    pub auxiliaries: usize,
    pub smallest_gap: f64,
    pub static_diagnostic: StaticDiagnostic,
    /// `E^(m) / rho^m`, indexed by `m` (entries 0 and 1 are zero).
    pub scaled: Vec<f64>,
    /// ACFD trace-log energy from the same sweep.
    pub e_drpa: f64,
    /// The same by explicit coupling-strength integration.
    pub e_drpa_coupling: f64,
    /// Galitskii-Migdal correlation energy: the coupling integrand at `l = 1`.
    pub u_c: f64,
    /// `U_c` minus a central difference of `E(l)` at `l = 1`.
    pub u_c_check: f64,
    /// `E(l)` at a few couplings, `-0.99 R` to `1.5`.
    pub energy_of_coupling: Vec<(f64, f64)>,
    pub grid_check: Option<GridCheck>,
    pub ratios: RatioTests,
    pub bounds: MomentBounds,
    pub conformal: ConformalSums,
    pub soft_mode: Option<SoftMode>,
    pub dense: DenseChecks,
    /// The exchange analysis, for a Hartree-Fock reference.
    pub exchange: Option<ExchangeAnalysis>,
    pub timings: RingSeriesTimings,
}

impl RingSeriesAnalysis {
    pub fn rho(&self) -> f64 {
        self.static_diagnostic.rho
    }

    /// `E^(m)` itself (finite only while `rho^m` is representable).
    pub fn coefficient(&self, m: usize) -> f64 {
        self.scaled[m] * self.rho().powi(m as i32)
    }
}
