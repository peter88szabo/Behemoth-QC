//! Optional, continuously refreshed SCF response model. Implements variants
//! D1, B, C, D2, E2 and the explicitly heuristic E1 comparator.
//!
//! Coordinates are Frobenius-isometric packed orthonormal trial Focks (Eh).
//! Only actual matching trial/rebuilt pairs are observations. A fresh-prior
//! rolling fit avoids double counting and covariance transport between bases.
//! The covariance is m-by-m, never an AO-pair-by-AO-pair matrix; full residual
//! outputs are retained. Cov(vec L)=C tensor Omega, trace(Omega)=1.

use anyhow::{bail, Result};
use ndarray::Array2;
use std::collections::VecDeque;

use crate::numeric::linalg::{dot, gauss_jordan_solve};

#[path = "kalman_diis_variants.rs"]
mod variants;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KalmanDiisMode {
    /// Numerical DIIS comparator only: no response model or observations.
    ScaledDiis,
    Shadow,
    Diis,
    Response,
    RiskDiis,
    Inverse,
    Coefficients,
    DirectionBank,
}

impl KalmanDiisMode {
    pub fn parse(value: &str) -> Result<Self> {
        match value.to_ascii_lowercase().as_str() {
            "scaled-diis" => Ok(Self::ScaledDiis),
            "shadow" => Ok(Self::Shadow),
            "diis" | "d1" => Ok(Self::Diis),
            "response" | "b" => Ok(Self::Response),
            "risk-diis" | "e1" => Ok(Self::RiskDiis),
            "inverse" | "c" => Ok(Self::Inverse),
            "coefficients" | "e2" => Ok(Self::Coefficients),
            "bank" | "d2" => Ok(Self::DirectionBank),
            _ => bail!("Kalman mode must be shadow, diis, response, risk-diis, inverse, coefficients, bank, or scaled-diis"),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::ScaledDiis => "scaled-diis",
            Self::Shadow => "shadow",
            Self::Diis => "diis",
            Self::Response => "response",
            Self::RiskDiis => "risk-diis",
            Self::Inverse => "inverse",
            Self::Coefficients => "coefficients",
            Self::DirectionBank => "bank",
        }
    }
    /// Every controller, including passive controls, uses the same rebuilt
    /// physical residual test. Retained for callers querying the SCF contract.
    pub fn requires_raw_stationarity(self) -> bool {
        true
    }
}

#[derive(Clone, Debug)]
pub struct KalmanDiisOptions {
    pub mode: KalmanDiisMode,
    pub warmup: usize,
    pub history: usize,
    pub rank: usize,
    /// Standard deviation of the isotropic response-action prior.
    pub prior: f64,
    /// Absolute norm floor for secant discrepancy, in Eh.
    pub noise_floor: f64,
    /// sigma^2 = floor^2 + nonlinearity^2 * ||s||^4.
    pub nonlinearity: f64,
    pub risk: f64,
    pub alpha_max: f64,
    /// Trust radius in the packed orthonormal Fock metric, in Eh.
    pub trust_radius: f64,
    /// Relative diagonal penalty for the empirical E1 comparator.
    pub ridge: f64,
    /// Optional Gram scaling of the ordinary DIIS proposal; separate ablation.
    pub scale_diis: bool,
    /// Inverse-response baseline B0=-beta I; bank fixed-point step beta*r.
    pub beta: f64,
    /// Center E2's fresh Gaussian prior on transported previous coefficients.
    pub carry_coefficients: bool,
    pub diagnostics: bool,
}

impl Default for KalmanDiisOptions {
    fn default() -> Self {
        Self {
            mode: KalmanDiisMode::Diis,
            warmup: 3,
            history: 8,
            rank: 8,
            prior: 1.0,
            noise_floor: 1e-10,
            nonlinearity: 0.1,
            risk: 1.0,
            alpha_max: 1.0,
            trust_radius: 10.0,
            ridge: 1e-3,
            scale_diis: false,
            beta: 1.0,
            carry_coefficients: false,
            diagnostics: false,
        }
    }
}

impl KalmanDiisOptions {
    /// CLI/input syntax: diis,history=8,prior=0.3,alpha=1.
    pub fn parse(specification: &str) -> Result<Self> {
        let mut parts = specification.split(',');
        let mut options = Self {
            mode: KalmanDiisMode::parse(parts.next().unwrap_or("").trim())?,
            ..Self::default()
        };
        for entry in parts {
            let Some((key, value)) = entry.trim().split_once('=') else {
                bail!("Kalman parameters require key=value: {entry}");
            };
            match key.trim() {
                "warmup" => options.warmup = value.trim().parse()?,
                "history" => options.history = value.trim().parse()?,
                "rank" => options.rank = value.trim().parse()?,
                "prior" => options.prior = value.trim().parse()?,
                "floor" => options.noise_floor = value.trim().parse()?,
                "nonlinearity" => options.nonlinearity = value.trim().parse()?,
                "risk" => options.risk = value.trim().parse()?,
                "alpha" => options.alpha_max = value.trim().parse()?,
                "trust" => options.trust_radius = value.trim().parse()?,
                "ridge" => options.ridge = value.trim().parse()?,
                "beta" => options.beta = value.trim().parse()?,
                "carry" => {
                    options.carry_coefficients = match value.trim() {
                        "1" | "true" => true,
                        "0" | "false" => false,
                        _ => bail!("Kalman carry must be 0 or 1"),
                    }
                }
                "scale" => {
                    options.scale_diis = match value.trim() {
                        "1" | "true" => true,
                        "0" | "false" => false,
                        _ => bail!("Kalman scale must be 0 or 1"),
                    }
                }
                _ => bail!("unknown Kalman parameter {key}"),
            }
        }
        options.validate()?;
        Ok(options)
    }
    pub fn validate(&self) -> Result<()> {
        if !(2..=32).contains(&self.history)
            || !(1..=32).contains(&self.rank)
            || self.warmup < 2
            || self.warmup > self.history + 1
        {
            bail!("Kalman history must be 2..32, rank 1..32, and warmup 2..history+1");
        }
        for (name, value) in [
            ("prior", self.prior),
            ("noise floor", self.noise_floor),
            ("alpha cap", self.alpha_max),
            ("trust radius", self.trust_radius),
            ("beta", self.beta),
        ] {
            if !value.is_finite() || value <= 0.0 || value > 1e6 {
                bail!("Kalman {name} must be finite, positive and at most 1e6");
            }
        }
        for (name, value) in [
            ("nonlinearity", self.nonlinearity),
            ("risk", self.risk),
            ("ridge", self.ridge),
        ] {
            if !value.is_finite() || value < 0.0 || value > 1e6 {
                bail!("Kalman {name} must be finite and in [0,1e6]");
            }
        }
        Ok(())
    }
}

#[derive(Clone)]
struct Evaluation {
    id: usize,
    x: Vec<f64>,
    r: Vec<f64>,
}
struct Prediction {
    expected: Vec<f64>,
    before: f64,
    predicted_reduction: f64,
}

pub struct KalmanDiis {
    options: KalmanDiisOptions,
    history: VecDeque<Evaluation>,
    epoch: Option<u64>,
    pending: Option<Prediction>,
    relative_innovation: f64,
    inverse_pending: Option<f64>,
    trust_scale: f64,
}

pub struct KalmanProposal {
    /// Displacement from the last ACTUALLY diagonalized trial Fock.
    pub displacement: Vec<f64>,
    /// Some(alpha) means an exact affine step toward the supplied DIIS Fock.
    pub diis_fraction: Option<f64>,
}

impl KalmanDiis {
    pub fn new(options: KalmanDiisOptions) -> Result<Self> {
        options.validate()?;
        Ok(Self {
            options,
            history: VecDeque::new(),
            epoch: None,
            pending: None,
            relative_innovation: 1.0,
            inverse_pending: None,
            trust_scale: 1.0,
        })
    }
    pub fn mode(&self) -> KalmanDiisMode {
        self.options.mode
    }
    pub fn uses_model(&self) -> bool {
        !matches!(
            self.mode(),
            KalmanDiisMode::ScaledDiis | KalmanDiisMode::Coefficients
        )
    }
    pub fn scales_diis(&self) -> bool {
        self.options.scale_diis || self.mode() == KalmanDiisMode::ScaledDiis
    }
    pub fn is_ready(&self) -> bool {
        self.history.len() >= self.options.warmup
    }
    pub fn reset(&mut self) {
        self.history.clear();
        self.pending = None;
        self.epoch = None;
        self.relative_innovation = 1.0;
        self.inverse_pending = None;
        self.trust_scale = 1.0;
    }
    pub fn current_trial(&self) -> Option<&[f64]> {
        self.history.back().map(|point| point.x.as_slice())
    }
    /// E1 is an empirical commutator-DIIS penalty, not an exact likelihood.
    pub fn relative_ridge(&self) -> f64 {
        self.options.ridge * self.relative_innovation.clamp(0.05, 10.0)
    }
    pub fn observe_actual(
        &mut self,
        id: usize,
        epoch: u64,
        trial: Vec<f64>,
        rebuilt: Vec<f64>,
        stationarity: f64,
    ) -> Result<()> {
        if trial.is_empty()
            || trial.len() != rebuilt.len()
            || trial.iter().chain(&rebuilt).any(|x| !x.is_finite())
        {
            bail!("Kalman observation requires matching finite nonempty trial/rebuilt Focks");
        }
        if self.epoch.is_some_and(|old| old != epoch) {
            self.reset();
        }
        if let Some(previous) = self.history.back() {
            if id <= previous.id || trial.len() != previous.x.len() {
                bail!("Kalman observations must have increasing IDs and fixed dimensions within an epoch");
            }
        }
        self.epoch = Some(epoch);
        let r = difference(&rebuilt, &trial);
        if let Some(before) = self.inverse_pending.take() {
            let after = norm2(&r);
            if after > 1.2 * before {
                self.trust_scale = (0.5 * self.trust_scale).max(1e-6);
            } else if after < 0.25 * before {
                self.trust_scale = (1.5 * self.trust_scale).min(1.0);
            }
            if self.options.diagnostics {
                eprintln!(
                    "KALMAN_SCF {}",
                    serde_json::json!({"phase":"actual", "mode":"inverse",
                    "iteration":id, "map_norm":after.sqrt(), "stationarity":stationarity,
                    "actual_reduction":0.5*(before-after), "trust_scale":self.trust_scale})
                );
            }
        }
        if let Some(prediction) = self.pending.take() {
            let innovation = norm2(&difference(&r, &prediction.expected));
            self.relative_innovation = innovation / norm2(&r).max(self.options.noise_floor.powi(2));
            if self.options.diagnostics {
                eprintln!(
                    "KALMAN_SCF {}",
                    serde_json::json!({"phase":"actual", "iteration":id,
                    "map_norm":norm2(&r).sqrt(), "stationarity":stationarity,
                    "innovation_norm":innovation.sqrt(), "relative_innovation":self.relative_innovation,
                    "actual_reduction":0.5*(prediction.before-norm2(&r)),
                    "predicted_reduction":prediction.predicted_reduction})
                );
            }
        }
        self.history.push_back(Evaluation { id, x: trial, r });
        while self.history.len() > self.options.history + 1 {
            self.history.pop_front();
        }
        Ok(())
    }

    /// Fit only actual observations. The candidate is a direction, never a datum.
    /// None leaves the established DIIS/fallback trajectory untouched.
    pub fn propose(&mut self, candidate: &[f64]) -> Option<KalmanProposal> {
        if !self.uses_model() {
            return None;
        }
        let started = std::time::Instant::now();
        let current = self.history.back()?;
        if self.history.len() < self.options.warmup
            || candidate.len() != current.x.len()
            || candidate.iter().any(|x| !x.is_finite())
        {
            return None;
        }
        let direction = difference(candidate, &current.x);
        if self.mode() == KalmanDiisMode::Inverse {
            let (step, variance, rank, pairs) = variants::inverse_step(
                &self.history,
                &self.options,
                self.options.trust_radius * self.trust_scale,
            )?;
            self.inverse_pending = Some(norm2(&current.r));
            if self.options.diagnostics {
                eprintln!(
                    "KALMAN_SCF {}",
                    serde_json::json!({"phase":"proposal", "mode":"inverse",
                    "iteration":current.id+1, "rank":rank, "pairs":pairs,
                    "step_norm":norm2(&step).sqrt(), "correction_variance":variance,
                    "model_seconds":started.elapsed().as_secs_f64()})
                );
            }
            return Some(KalmanProposal {
                displacement: step,
                diis_fraction: None,
            });
        }
        let model = ActionModel::fit(&self.history, &direction, &self.options)?;
        let (diis_action, diis_variance) = model.predict(&direction)?;
        let recommended_alpha = risk_alpha(
            &current.r,
            &diis_action,
            diis_variance,
            self.options.risk,
            self.options
                .alpha_max
                .min(self.options.trust_radius / norm2(&direction).sqrt().max(1e-30)),
        );
        let (step, fraction) = match self.options.mode {
            KalmanDiisMode::ScaledDiis | KalmanDiisMode::Coefficients | KalmanDiisMode::Inverse => {
                return None
            }
            KalmanDiisMode::Shadow | KalmanDiisMode::RiskDiis => (direction.clone(), Some(1.0)),
            KalmanDiisMode::Diis => {
                if recommended_alpha <= 1e-4 {
                    return None;
                }
                (
                    scaled(&direction, recommended_alpha),
                    Some(recommended_alpha),
                )
            }
            KalmanDiisMode::Response => (
                model.risk_step(&current.r, self.options.risk, self.options.trust_radius)?,
                None,
            ),
            KalmanDiisMode::DirectionBank => (
                variants::bank_step(&model, &current.r, &direction, &self.options)?,
                None,
            ),
        };
        let (action, variance) = model.predict(&step)?;
        let expected: Vec<_> = current.r.iter().zip(&action).map(|(r, a)| r + a).collect();
        let before = norm2(&current.r);
        let predicted = 0.5 * (before - norm2(&expected));
        if self.options.mode == KalmanDiisMode::Response && predicted <= 0.0 {
            return None;
        }
        if self.options.diagnostics {
            eprintln!(
                "KALMAN_SCF {}",
                serde_json::json!({"phase":"proposal", "iteration":current.id+1,
                "mode":self.options.mode.name(), "rank":model.basis.len(), "pairs":model.used_pairs,
                "alpha":fraction, "recommended_alpha":recommended_alpha,
                "step_norm":norm2(&step).sqrt(), "response_variance":variance,
                "predicted_reduction":predicted, "model_seconds":started.elapsed().as_secs_f64()})
            );
        }
        self.pending = Some(Prediction {
            expected,
            before,
            predicted_reduction: predicted,
        });
        if self.options.mode == KalmanDiisMode::Shadow {
            return None;
        }
        Some(KalmanProposal {
            displacement: step,
            diis_fraction: fraction,
        })
    }
}

struct ActionModel {
    basis: Vec<Vec<f64>>,
    actions: Vec<Vec<f64>>,
    covariance: Vec<Vec<f64>>,
    used_pairs: usize,
}

impl ActionModel {
    fn fit(
        history: &VecDeque<Evaluation>,
        direction: &[f64],
        options: &KalmanDiisOptions,
    ) -> Option<Self> {
        let mut basis = Vec::new();
        append_direction(&mut basis, direction, options.rank);
        if matches!(
            options.mode,
            KalmanDiisMode::Response | KalmanDiisMode::DirectionBank
        ) {
            append_direction(&mut basis, &history.back()?.r, options.rank);
        }
        let pairs: Vec<_> = history
            .iter()
            .zip(history.iter().skip(1))
            .map(|(old, new)| (difference(&new.x, &old.x), difference(&new.r, &old.r)))
            .collect();
        for (step, _) in pairs.iter().rev() {
            append_direction(&mut basis, step, options.rank);
        }
        let rank = basis.len();
        if rank == 0 {
            return None;
        }
        let actions = basis.iter().map(|v| scaled(v, -1.0)).collect();
        let covariance = (0..rank)
            .map(|i| {
                (0..rank)
                    .map(|j| if i == j { options.prior.powi(2) } else { 0.0 })
                    .collect()
            })
            .collect();
        let mut model = Self {
            basis,
            actions,
            covariance,
            used_pairs: 0,
        };
        for (step, change) in pairs {
            let amplitude = norm2(&step).sqrt();
            if amplitude <= 10.0 * options.noise_floor {
                continue;
            }
            let normalized = scaled(&step, amplitude.recip());
            let u = project(&model.basis, &normalized);
            // Explicitly discard poorly represented old secants. No invented
            // zero uncertainty for discarded input directions.
            if norm2(&difference(&normalized, &combine(&model.basis, &u))) > 1e-12 {
                continue;
            }
            let y = scaled(&change, amplitude.recip());
            // Rescaling both secant sides requires rescaling the variance too.
            let sigma2 = (options.noise_floor / amplitude).powi(2)
                + (options.nonlinearity * amplitude).powi(2);
            action_update(&mut model.actions, &mut model.covariance, &u, &y, sigma2)?;
            model.used_pairs += 1;
        }
        (model.used_pairs > 0).then_some(model)
    }
    fn predict(&self, step: &[f64]) -> Option<(Vec<f64>, f64)> {
        let coordinates = project(&self.basis, step);
        let missing = norm2(&difference(step, &combine(&self.basis, &coordinates)));
        if missing > 1e-12 * norm2(step).max(1e-30) {
            return None;
        }
        let variance = dot(&coordinates, &matvec(&self.covariance, &coordinates));
        if !variance.is_finite() || variance < -1e-12 * norm2(step).max(1e-30) {
            return None;
        }
        Some((combine(&self.actions, &coordinates), variance.max(0.0)))
    }
    fn risk_step(&self, residual: &[f64], risk: f64, radius: f64) -> Option<Vec<f64>> {
        let m = self.basis.len();
        let system: Vec<Vec<_>> = (0..m)
            .map(|i| {
                (0..m)
                    .map(|j| dot(&self.actions[i], &self.actions[j]) + risk * self.covariance[i][j])
                    .collect()
            })
            .collect();
        let rhs: Vec<_> = self.actions.iter().map(|v| -dot(v, residual)).collect();
        let scale = (0..m).map(|i| system[i][i].abs()).fold(1.0, f64::max);
        let solve = |mu: f64| {
            let mut matrix = system.clone();
            let mut right = rhs.clone();
            for i in 0..m {
                matrix[i][i] += mu;
            }
            let answer = gauss_jordan_solve(&mut matrix, &mut right).ok()?;
            answer.iter().all(|x| x.is_finite()).then_some(answer)
        };
        let mut high = scale * 1e-12;
        let mut a = solve(high)?;
        if norm2(&a).sqrt() > radius {
            let mut low = 0.0;
            for _ in 0..80 {
                low = high;
                high *= 2.0;
                a = solve(high)?;
                if norm2(&a).sqrt() <= radius {
                    break;
                }
            }
            if norm2(&a).sqrt() > radius {
                return None;
            }
            for _ in 0..32 {
                let mid = 0.5 * (low + high);
                let trial = solve(mid)?;
                if norm2(&trial).sqrt() > radius {
                    low = mid;
                } else {
                    high = mid;
                    a = trial;
                }
            }
        }
        Some(combine(&self.basis, &a))
    }
}

/// Matrix-normal Kalman mean and Joseph covariance update; small input space,
/// full output columns. Observation variance is the TOTAL output error norm.
fn action_update(
    actions: &mut [Vec<f64>],
    covariance: &mut Vec<Vec<f64>>,
    u: &[f64],
    y: &[f64],
    sigma2: f64,
) -> Option<()> {
    let m = u.len();
    let v = matvec(covariance, u);
    let denominator = sigma2 + dot(u, &v);
    if !denominator.is_finite() || denominator <= 0.0 {
        return None;
    }
    let gain = scaled(&v, denominator.recip());
    let innovation = difference(y, &combine(actions, u));
    for j in 0..m {
        for (value, &error) in actions[j].iter_mut().zip(&innovation) {
            *value += gain[j] * error;
        }
    }
    let h: Vec<Vec<_>> = (0..m)
        .map(|i| {
            (0..m)
                .map(|j| (if i == j { 1.0 } else { 0.0 }) - gain[i] * u[j])
                .collect()
        })
        .collect();
    let hc: Vec<Vec<_>> = (0..m)
        .map(|i| {
            (0..m)
                .map(|j| (0..m).map(|k| h[i][k] * covariance[k][j]).sum::<f64>())
                .collect()
        })
        .collect();
    let mut updated = vec![vec![0.0; m]; m];
    for i in 0..m {
        for j in 0..=i {
            let value =
                0.5 * (dot(&hc[i], &h[j]) + dot(&hc[j], &h[i])) + sigma2 * gain[i] * gain[j];
            if !value.is_finite() {
                return None;
            }
            updated[i][j] = value;
            updated[j][i] = value;
        }
    }
    *covariance = updated;
    Some(())
}

fn append_direction(basis: &mut Vec<Vec<f64>>, vector: &[f64], max_rank: usize) {
    if basis.len() >= max_rank {
        return;
    }
    let length = norm2(vector).sqrt();
    if !length.is_finite() || length <= 1e-30 {
        return;
    }
    let mut candidate = scaled(vector, length.recip());
    // Twice-reorthogonalized normalized directions retain late small steps.
    for _ in 0..2 {
        for column in basis.iter() {
            let overlap = dot(column, &candidate);
            for (x, u) in candidate.iter_mut().zip(column) {
                *x -= overlap * u;
            }
        }
    }
    let residual = norm2(&candidate).sqrt();
    if residual > 1e-8 {
        basis.push(scaled(&candidate, residual.recip()));
    }
}

fn risk_alpha(r: &[f64], action: &[f64], variance: f64, risk: f64, cap: f64) -> f64 {
    let denominator = norm2(action) + risk * variance;
    let numerator = -dot(r, action);
    if !denominator.is_finite() || denominator <= 0.0 || !numerator.is_finite() || numerator <= 0.0
    {
        return 0.0;
    }
    (numerator / denominator).clamp(0.0, cap)
}
fn norm2(x: &[f64]) -> f64 {
    dot(x, x)
}
fn difference(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a - b).collect()
}
fn scaled(x: &[f64], scale: f64) -> Vec<f64> {
    x.iter().map(|x| x * scale).collect()
}
fn project(columns: &[Vec<f64>], vector: &[f64]) -> Vec<f64> {
    columns.iter().map(|column| dot(column, vector)).collect()
}
fn matvec(matrix: &[Vec<f64>], vector: &[f64]) -> Vec<f64> {
    project(matrix, vector)
}
fn combine(columns: &[Vec<f64>], weights: &[f64]) -> Vec<f64> {
    let mut output = vec![0.0; columns.first().map_or(0, Vec::len)];
    for (column, &weight) in columns.iter().zip(weights) {
        for (out, &x) in output.iter_mut().zip(column) {
            *out += weight * x;
        }
    }
    output
}

/// Frobenius-isometric real symmetric packing: off-diagonal sqrt(2).
pub(crate) fn pack_fock(matrix: &Array2<f64>) -> Vec<f64> {
    let n = matrix.nrows();
    assert_eq!(matrix.ncols(), n);
    let mut packed = Vec::with_capacity(n * (n + 1) / 2);
    for i in 0..n {
        for j in 0..=i {
            packed.push(if i == j {
                matrix[(i, j)]
            } else {
                (matrix[(i, j)] + matrix[(j, i)]) / std::f64::consts::SQRT_2
            });
        }
    }
    packed
}
pub(crate) fn unpack_fock(packed: &[f64], n: usize) -> Array2<f64> {
    assert_eq!(packed.len(), n * (n + 1) / 2);
    let mut matrix = Array2::zeros((n, n));
    let mut k = 0;
    for i in 0..n {
        for j in 0..=i {
            let value = if i == j {
                packed[k]
            } else {
                packed[k] / std::f64::consts::SQRT_2
            };
            matrix[(i, j)] = value;
            matrix[(j, i)] = value;
            k += 1;
        }
    }
    matrix
}

#[cfg(test)]
#[path = "kalman_diis_tests.rs"]
mod tests;
