//! Super-CI with OpenMolcas's quasi-Newton correction (`QUNE`, the default).
//!
//! OpenMolcas `src/rasscf/qune.F90`. The super-CI step `x_SX` plays the part
//! of `-H0^{-1} BK`, re-evaluated at every point, and a BFGS inverse update in
//! product form accumulates the curvature the super-CI Hamiltonian misses:
//!
//! ```text
//! BK      = g/2                              the Brillouin vector
//! x_prov  = x_SX + sum_k [(a_k x_k + b_k y_k) s_k + b_k x_k v_k],
//!           x_k = -s_k.BK,  y_k = -v_k.BK
//! v       = x_QN(previous point) - x_prov    ~ H^{-1} (BK - BK_old)
//! X = s.y_BK,  Y = v.y_BK,  a = (1 + Y/X)/X,  b = -1/X
//! x_QN    = x_prov + (a x + b y) s + b x v   with the new pair (s, v)
//! ```
//!
//! where `s` is the step actually taken and `y_BK = BK - BK_old`. That is the
//! BFGS inverse update `H+ = H + (1 + y.Hy/s.y) ss^T/s.y - (s (Hy)^T + Hy s^T)/s.y`
//! applied to `-BK`.
//!
//! Rules kept from OpenMolcas `sxctl.F90`: the history is reset for the first
//! macro-iterations (`ITER <= 4`, which with OpenMolcas's CI-only first
//! iteration is the first three orbital steps) and whenever the super-CI step
//! has an element above 0.5, in which case the plain super-CI step is taken.
//! Safeguard from the end of `QUNE`: every quasi-Newton step is scaled by
//! `1 / (1 + 2 |x|)`. One departure: an energy rise resets the history
//! (OpenMolcas scales the next step by 0.7 instead; see `propose`).
//!
//! # The line analysis (`qune.F90` lines 91-166, 254-294)
//!
//! Before choosing a step, the energy along the previous one is fitted by a
//! cubic through `E(0)`, `E'(0)`, `E(1)`, `E'(1)`, with `E'(t) = 2 BK . s`:
//!
//! ```text
//! C2 = 3 dE - 2 E'(0) - E'(1),   C3 = -2 dE + E'(0) + E'(1)
//! t_min = (sqrt(C2^2 - 3 E'(0) C3) - C2) / (3 C3)   if |t_min - 1/2| < 0.9,
//!         else the better of t = -0.5 and t = 2.5
//! ```
//!
//! The quasi-Newton step is taken when `|t_min - 1| < 0.4`, when the predicted
//! line-search gain is below 1e-8, or after two line-search steps in a row.
//! Otherwise the predictions `E_LS = E(t_min) - E_now`, `E_QN = BK.x_QN / 2` and
//! `E_SX = BK.x_SX / 2` are compared and the lowest wins; a line-search step
//! moves to `t_min` along the previous step, `x = (t_min - 1) s`. This is what
//! stops the quasi-Newton step from bouncing between two sides of a valley:
//! without it, propenal CAS(6,6)/cc-pVDZ oscillated with `dE = +-3.5e-3` for a
//! hundred iterations. The BFGS pair is added on every call, as OpenMolcas
//! does ("I strongly mistrust the above analysis ... decide to update always").

use anyhow::Result;

use super::orbital_super_ci::SuperCiProblem;
use super::rotation_space::{dot, max_abs, norm};
use super::second_order_step::{
    AcceptancePolicy, HessianProduct, Proposal, SecondOrderStep, StepRequest,
};

/// Orbital steps taken as plain super-CI before the update starts.
const PURE_SUPER_CI_STEPS: usize = 3;
/// Super-CI steps with a larger element reset the history (OpenMolcas `Half`).
const RESET_ROTATION: f64 = 0.5;

struct Pair {
    step: Vec<f64>,
    inverse_change: Vec<f64>,
    alpha: f64,
    beta: f64,
}

/// Line-search steps allowed in a row before the quasi-Newton step is forced.
const MAX_LINE_SEARCHES: usize = 2;

/// Where along the previous step the fitted cubic has its minimum, and the
/// energy it predicts there.
fn cubic_minimum(start_energy: f64, start_slope: f64, end_energy: f64, end_slope: f64) -> (f64, f64) {
    let change = end_energy - start_energy;
    let c1 = start_slope;
    let c2 = 3.0 * change - 2.0 * start_slope - end_slope;
    let c3 = -2.0 * change + start_slope + end_slope;
    let energy_at = |t: f64| start_energy + c1 * t + c2 * t * t + c3 * t * t * t;
    let local = if c3.abs() > 1.0e-14 {
        let discriminant = c2 * c2 - 3.0 * c1 * c3;
        (discriminant >= 0.0).then(|| (discriminant.sqrt() - c2) / (3.0 * c3))
    } else if c2 > 0.0 {
        Some(-c1 / (2.0 * c2))
    } else {
        None
    };
    let t = match local {
        Some(t) if (t - 0.5).abs() < 0.9 => t,
        _ => {
            if energy_at(-0.5) < energy_at(2.5) {
                -0.5
            } else {
                2.5
            }
        }
    };
    (t, energy_at(t))
}

pub struct SuperCiQuasiNewton {
    iteration: usize,
    line_searches: usize,
    pairs: Vec<Pair>,
    /// `(BK, x_QN, energy)` at the previous point.
    previous: Option<(Vec<f64>, Vec<f64>, f64)>,
    last_step: Option<Vec<f64>>,
}

impl SuperCiQuasiNewton {
    pub fn new() -> Self {
        Self {
            iteration: 0,
            line_searches: 0,
            pairs: Vec::new(),
            previous: None,
            last_step: None,
        }
    }

    /// `x_SX + sum over the stored pairs`, the inverse applied to `-BK`.
    fn apply_updates(&self, base: &[f64], brillouin: &[f64]) -> Vec<f64> {
        let mut out = base.to_vec();
        for pair in &self.pairs {
            let x = -dot(&pair.step, brillouin);
            let y = -dot(&pair.inverse_change, brillouin);
            let along_step = pair.alpha * x + pair.beta * y;
            let along_change = pair.beta * x;
            for k in 0..out.len() {
                out[k] += along_step * pair.step[k] + along_change * pair.inverse_change[k];
            }
        }
        out
    }
}

impl Default for SuperCiQuasiNewton {
    fn default() -> Self {
        Self::new()
    }
}

impl SecondOrderStep for SuperCiQuasiNewton {
    fn propose(
        &mut self,
        request: &StepRequest,
        _hessian: &mut HessianProduct,
    ) -> Result<Proposal> {
        self.iteration += 1;
        let (super_ci, _) = SuperCiProblem::new(&request.context, request.gradient)?.solve()?;
        let brillouin: Vec<f64> = request.gradient.iter().map(|g| 0.5 * g).collect();
        let energy = request.context.energy;

        // A rise in energy means the accumulated curvature no longer describes
        // the surface. OpenMolcas only shrinks the next step (x0.7), which
        // cannot break a growing cycle: on formaldehyde SA(3)-CAS(4,3)/6-31G,
        // restarted off a saddle, it alternated two descents with an ever
        // larger ascent (+1.5e-3 ... +6.6e-3 Eh) for 100 iterations. Starting
        // the update afresh from a plain super-CI step (OpenMolcas's optional
        // HEURistic reset does the same periodically) converges there.
        let rose = self.previous.as_ref().is_some_and(|(_, _, e)| energy > *e);
        let plain = self.iteration <= PURE_SUPER_CI_STEPS
            || max_abs(&super_ci) > RESET_ROTATION
            || rose;
        let mut step = if plain {
            self.pairs.clear();
            self.previous = Some((brillouin.clone(), super_ci.clone(), energy));
            super_ci
        } else {
            let provisional = self.apply_updates(&super_ci, &brillouin);
            let mut quasi_newton = provisional.clone();
            if let (Some((old_brillouin, old_quasi_newton, _)), Some(taken)) =
                (&self.previous, &self.last_step)
            {
                let change: Vec<f64> = brillouin.iter().zip(old_brillouin).map(|(a, b)| a - b).collect();
                let inverse_change: Vec<f64> =
                    old_quasi_newton.iter().zip(&provisional).map(|(a, b)| a - b).collect();
                let x_dot = dot(taken, &change);
                if x_dot.abs() > 1.0e-14 {
                    let y_dot = dot(&inverse_change, &change);
                    let pair = Pair {
                        step: taken.clone(),
                        inverse_change,
                        alpha: (1.0 + y_dot / x_dot) / x_dot,
                        beta: -1.0 / x_dot,
                    };
                    let x = -dot(&pair.step, &brillouin);
                    let y = -dot(&pair.inverse_change, &brillouin);
                    for k in 0..quasi_newton.len() {
                        quasi_newton[k] += (pair.alpha * x + pair.beta * y) * pair.step[k]
                            + pair.beta * x * pair.inverse_change[k];
                    }
                    self.pairs.push(pair);
                }
            }
            // Line analysis along the step that led here.
            let mut chosen = quasi_newton.clone();
            if let (Some((old_brillouin, _, old_energy)), Some(taken)) = (&self.previous, &self.last_step) {
                let start_slope = 2.0 * dot(old_brillouin, taken);
                let end_slope = 2.0 * dot(&brillouin, taken);
                let (t_min, e_min) = cubic_minimum(*old_energy, start_slope, energy, end_slope);
                let predicted_line = e_min - energy;
                let line_is_fine = (t_min - 1.0).abs() < 0.4
                    || predicted_line.abs() < 1.0e-8
                    || self.line_searches >= MAX_LINE_SEARCHES;
                if line_is_fine {
                    self.line_searches = 0;
                } else {
                    let predicted_qn = 0.5 * dot(&brillouin, &quasi_newton);
                    let predicted_sx = 0.5 * dot(&brillouin, &super_ci);
                    if predicted_line < predicted_qn.min(predicted_sx) {
                        chosen = taken.iter().map(|s| (t_min - 1.0) * s).collect();
                        self.line_searches += 1;
                    } else {
                        self.line_searches = 0;
                        if predicted_sx < predicted_qn {
                            chosen = super_ci.clone();
                        }
                    }
                }
            }
            self.previous = Some((brillouin.clone(), quasi_newton, energy));
            chosen
        };
        if !plain {
            let scale = 1.0 / (1.0 + 2.0 * norm(&step));
            for value in &mut step {
                *value *= scale;
            }
        }
        Ok(Proposal {
            gradient_along_step: dot(request.gradient, &step),
            curvature_along_step: 0.0,
            on_boundary: false,
            step,
            policy: AcceptancePolicy::Unconditional,
        })
    }

    fn record(&mut self, step: &[f64], _gradient_change: &[f64]) {
        self.last_step = Some(step.to_vec());
    }

    fn name(&self) -> &'static str {
        "super-CI + quasi-Newton"
    }
}
