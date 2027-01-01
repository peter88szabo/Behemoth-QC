//! Fixed-geometry ionization-potential tuning of LC-omegaPBE.
//!
//! J²(omega) = [epsilon_H(N,omega) + E(N-1,omega) - E(N,omega)]².
//! Each trial contains two independently converged SCFs at the same geometry,
//! basis and quadrature. This enforces an approximate IP theorem; it is not a
//! fit to experimental ionization energies or a universal energy improvement.
//! Only the N/N-1 objective is implemented here, avoiding an implicit unbound
//! anion. See Refaely-Abramson, Baer and Kronik, PRB 84, 075144 (2011).

use super::functionals::LibxcHybridGga;
use super::{DftTwoElectronMode, RksOptions};
use crate::molecule::Molecule;
use anyhow::{ensure, Context, Result};

/// Summary of one independently converged state (all energies in Hartree).
#[derive(Clone, Debug, serde::Serialize)]
pub struct State {
    pub charge: isize,
    pub multiplicity: usize,
    pub energy: f64,
    pub homo: f64,
    pub spin_squared: f64,
    pub iterations: usize,
}

/// One trial, retained even when a later point is better. Omega is bohr^-1;
/// the IP residual is Hartree and its squared objective is Hartree².
#[derive(Clone, Debug, serde::Serialize)]
pub struct Trial {
    pub omega: f64,
    pub neutral: State,
    pub cation: State,
    pub ionization_energy: f64,
    pub residual: f64,
    pub objective: f64,
}

#[derive(Clone, Debug)]
pub struct TuningOptions {
    pub omega_min: f64,
    pub omega_max: f64,
    /// Resolution in bohr^-1, not an energy convergence threshold.
    pub omega_tolerance: f64,
    pub scan_points: usize,
    pub max_evaluations: usize,
    /// Explicit N-1 spin state; do not guess the open-shell ion's multiplicity.
    pub cation_multiplicity: usize,
    /// Preserve the user's restricted/unrestricted choice for the N state.
    pub unrestricted: bool,
}

impl Default for TuningOptions {
    fn default() -> Self {
        Self {
            omega_min: 0.05,
            omega_max: 0.8,
            omega_tolerance: 1e-3,
            scan_points: 7,
            max_evaluations: 32,
            cation_multiplicity: 2,
            unrestricted: false,
        }
    }
}

/// Stopping reason for minimization of the IP residual squared.
/// Only a resolved interior minimum is eligible for the energy ledger.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TuningStatus {
    Converged,
    BoundaryMinimum,
    EvaluationLimit,
    ResolutionLimit,
    MinimumOutsideBracket,
}

/// The best sampled point remains useful for diagnostics on failure.
/// Consult `ensure_converged` before using it as a tuned parameter.
#[derive(Clone, Debug, serde::Serialize)]
pub struct TuningResult {
    pub best: Trial,
    pub trials: Vec<Trial>,
    pub bracket: [f64; 2],
    pub converged: bool,
    /// Within one requested resolution of either initial endpoint.
    pub boundary_minimum: bool,
    pub status: TuningStatus,
}

impl TuningResult {
    /// Distinguish a physically unbracketed optimum from running out
    /// of SCF evaluations or floating-point resolution in ω (bohr⁻¹).
    pub fn ensure_converged(&self) -> Result<()> {
        match self.status {
            TuningStatus::Converged if self.converged && !self.boundary_minimum => Ok(()),
            TuningStatus::BoundaryMinimum => anyhow::bail!(
                "IP tuning minimum at the search boundary near ω = {:.12} bohr^-1. Widen the interval and inspect the state identities",
                self.best.omega
            ),
            TuningStatus::EvaluationLimit => anyhow::bail!("IP tuning reached its evaluation limit"),
            TuningStatus::ResolutionLimit => anyhow::bail!(
                "IP tuning has insufficient floating-point resolution in [{:.17e}, {:.17e}] bohr^-1. Increase the omega tolerance",
                self.bracket[0], self.bracket[1]
            ),
            TuningStatus::MinimumOutsideBracket => anyhow::bail!(
                "the lowest sampled IP objective lies outside the final bracket. Inspect state crossings and refine the scan"
            ),
            _ => anyhow::bail!("inconsistent IP tuning status"),
        }
    }
}

/// Enforce the physical input contract before any SCF or integral build.
/// This initial tuning model uses isolated molecular LC-wPBE and exact ERIs.
fn validate_scf(o: &RksOptions) -> Result<()> {
    o.validate()?;
    ensure!(
        matches!(o.two_electron_mode, DftTwoElectronMode::Exact),
        "LC-omegaPBE tuning currently requires exact ERIs"
    );
    let c = &o.molecular_corrections;
    ensure!(
        !c.chg
            && c.d3.is_none()
            && c.d4.is_none()
            && c.gcp.is_none()
            && o.nonlocal_correlation.is_none(),
        "LC-omegaPBE tuning excludes nonlocal/dispersion/composite corrections"
    );
    ensure!(
        o.initial_density.is_none()
            && o.initial_alpha_density.is_none()
            && o.initial_beta_density.is_none(),
        "LC-omegaPBE tuning requires independent SCF initial guesses"
    );
    Ok(())
}

/// Run a user-specified omega using the very same constructor as tuning.
/// Singlets may use either RKS or UKS; non-singlets require UKS. The HOMO is
/// the largest OCCUPIED eigenvalue, since overlap tracking may reorder levels.
pub fn state(m: &Molecule, o: &RksOptions, omega: f64, unrestricted: bool) -> Result<State> {
    validate_scf(o)?;
    ensure!(
        unrestricted || m.multi == 1,
        "restricted LC-omegaPBE requires a singlet"
    );
    let mut m = m.clone();
    let f = LibxcHybridGga::lc_wpbe_with_omega(omega)?;
    let kernel = f.range_separation().context("missing LC-wPBE kernel")?;
    let label = format!("LC-omegaPBE (omega={omega:.10} bohr^-1)");
    let result = if unrestricted {
        let r = super::uks::scf::unrestricted_kohn_sham_range_separated_gga(
            &mut m, o, f, &label, kernel,
        )?;
        ensure!(
            r.converged && r.embedding.is_none(),
            "tuning requires converged, unembedded KS states"
        );
        let homo = r
            .alpha_orbital_energies
            .iter()
            .take(r.alpha_electrons)
            .chain(r.beta_orbital_energies.iter().take(r.beta_electrons))
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        State {
            charge: m.charge,
            multiplicity: m.multi,
            energy: r.total_energy,
            homo,
            spin_squared: r.spin_squared,
            iterations: r.iterations,
        }
    } else {
        let r = super::rks::scf::restricted_kohn_sham_range_separated_gga(
            &mut m, o, f, &label, kernel,
        )?;
        ensure!(
            r.converged && r.embedding.is_none(),
            "tuning requires converged, unembedded KS states"
        );
        let homo = r
            .orbital_energies
            .iter()
            .take(r.occupied_orbitals)
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        State {
            charge: m.charge,
            multiplicity: m.multi,
            energy: r.total_energy,
            homo,
            spin_squared: 0.0,
            iterations: r.iterations,
        }
    };
    ensure!(
        result.energy.is_finite() && result.homo.is_finite(),
        "nonfinite tuned KS state"
    );
    Ok(result)
}

/// Evaluate the vertical IP residual at one omega. A positive electron count
/// is required for both states; zero-electron ions need a separate energy path.
pub fn trial(m: &Molecule, o: &RksOptions, options: &TuningOptions, omega: f64) -> Result<Trial> {
    let electrons = m.electron_count()?;
    ensure!(
        electrons >= 2,
        "IP tuning currently requires at least two electrons"
    );
    // N_alpha-N_beta=M-1, N_alpha+N_beta=N. Check both spin
    // assignments before doing either SCF, including integer parity.
    for (n, multiplicity) in [
        (electrons, m.multi),
        (electrons - 1, options.cation_multiplicity),
    ] {
        ensure!(
            multiplicity > 0 && multiplicity - 1 <= n && (n - (multiplicity - 1)) % 2 == 0,
            "IP tuning electron count {n} is incompatible with multiplicity {multiplicity}"
        );
    }
    let neutral = state(m, o, omega, options.unrestricted)?;
    let mut ion = m.clone();
    ion.charge = ion
        .charge
        .checked_add(1)
        .context("cation charge overflow")?;
    ion.multi = options.cation_multiplicity;
    let cation = state(&ion, o, omega, ion.multi != 1 || options.unrestricted)?;
    let ionization_energy = cation.energy - neutral.energy;
    let residual = neutral.homo + ionization_energy;
    ensure!(
        ionization_energy > 0.0,
        "tuning N state is not bound against vertical ionization"
    );
    ensure!(
        (residual * residual).is_finite(),
        "non-finite IP tuning objective"
    );
    Ok(Trial {
        omega,
        neutral,
        cation,
        ionization_energy,
        residual,
        objective: residual * residual,
    })
}

/// Bounded scalar minimization with an initial coarse scan. A scan reduces
/// sensitivity to a poor initial bracket but cannot prove a global minimum
/// across state crossings. Failed SCFs abort rather than becoming arbitrary
/// penalty values. Previously evaluated omega values are cached exactly.
pub fn tune(m: &Molecule, o: &RksOptions, options: &TuningOptions) -> Result<TuningResult> {
    validate_scf(o)?;
    minimize(options, |omega| {
        let t =
            trial(m, o, options, omega).with_context(|| format!("LC-wPBE trial omega={omega}"))?;
        if o.verbosity > 0 {
            println!(
                "IP tuning: omega={:.8}  E(N)={:.12}  E(N-1)={:.12}  HOMO={:.10}  J²={:.6e}",
                t.omega, t.neutral.energy, t.cation.energy, t.neutral.homo, t.objective
            );
        }
        Ok(t)
    })
}

/// Minimize J² (Eh²) on a positive ω interval (bohr⁻¹). Separate the
/// scalar search from the two SCFs per point so representability and
/// budget limits can be tested independently of SCF noise. Every golden
/// step requires ordered, distinct interior abscissae and a smaller
/// interval. A cache hit alone cannot provide evidence of progress.
pub(super) fn minimize(
    options: &TuningOptions,
    mut run: impl FnMut(f64) -> Result<Trial>,
) -> Result<TuningResult> {
    ensure!(
        options.omega_min.is_finite()
            && options.omega_min > 0.0
            && options.omega_max.is_finite()
            && options.omega_max > options.omega_min
            && options.omega_tolerance.is_finite()
            && options.omega_tolerance > 0.0
            && options.omega_tolerance < options.omega_max - options.omega_min,
        "tuning requires 0 < omega_min < omega_max and a smaller positive tolerance"
    );
    ensure!(
        (3..=101).contains(&options.scan_points)
            && options.max_evaluations >= options.scan_points + 2
            && options.max_evaluations <= 1000,
        "tuning requires 3..101 scan points and scan_points+2..1000 evaluations"
    );
    let mut trials = Vec::new();
    let mut evaluate = |omega: f64, trials: &mut Vec<Trial>| -> Result<f64> {
        if let Some(t) = trials.iter().find(|t| t.omega == omega) {
            return Ok(t.objective);
        }
        ensure!(
            trials.len() < options.max_evaluations,
            "IP tuning trial budget exhausted"
        );
        let t = run(omega)?;
        ensure!(
            t.omega == omega && t.objective.is_finite() && t.objective >= 0.0,
            "invalid IP objective at ω = {omega}"
        );
        let value = t.objective;
        trials.push(t);
        Ok(value)
    };
    let width = options.omega_max - options.omega_min;
    for i in 0..options.scan_points {
        // Form the fraction first to avoid overflow. Pin both endpoints
        // exactly even if several intermediate values round together.
        let omega = if i + 1 == options.scan_points {
            options.omega_max
        } else {
            let fraction = i as f64 / (options.scan_points - 1) as f64;
            (options.omega_min + width * fraction).min(options.omega_max)
        };
        evaluate(omega, &mut trials)?;
    }
    let best_index = trials
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.objective.total_cmp(&b.1.objective))
        .unwrap()
        .0;
    let mut a = trials[best_index.saturating_sub(1)].omega;
    let mut b = trials[(best_index + 1).min(trials.len() - 1)].omega;
    let ratio = (5f64.sqrt() - 1.0) / 2.0;
    let mut x = b - ratio * (b - a);
    let mut y = a + ratio * (b - a);
    let mut resolution_limit = false;
    while b - a > options.omega_tolerance && trials.len() < options.max_evaluations {
        if !(a < x && x < y && y < b) {
            resolution_limit = true;
            break;
        }
        // Two evaluations fit on the first step by construction. Each
        // subsequent pair reuses one exact coordinate from its predecessor.
        let fx = evaluate(x, &mut trials)?;
        let fy = evaluate(y, &mut trials)?;
        let previous_width = b - a;
        if fx <= fy {
            b = y;
            y = x;
            x = b - ratio * (b - a);
        } else {
            a = x;
            x = y;
            y = a + ratio * (b - a);
        }
        if b - a >= previous_width {
            resolution_limit = true;
            break;
        }
    }
    let best = trials
        .iter()
        .min_by(|a, b| a.objective.total_cmp(&b.objective))
        .unwrap()
        .clone();
    let boundary_minimum = (best.omega - options.omega_min).abs() <= options.omega_tolerance
        || (best.omega - options.omega_max).abs() <= options.omega_tolerance;
    let status = if resolution_limit {
        TuningStatus::ResolutionLimit
    } else if b - a > options.omega_tolerance {
        TuningStatus::EvaluationLimit
    } else if boundary_minimum {
        TuningStatus::BoundaryMinimum
    } else if best.omega < a || best.omega > b {
        TuningStatus::MinimumOutsideBracket
    } else {
        TuningStatus::Converged
    };
    Ok(TuningResult {
        best,
        trials,
        bracket: [a, b],
        converged: status == TuningStatus::Converged,
        boundary_minimum,
        status,
    })
}
