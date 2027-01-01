//! First-order search for a real two-state conical intersection.
//!
//! Use a linear
//! cone and minimum-norm normal step. The two rows are HALF the gradient
//! difference and the finite off-diagonal Hamiltonian derivative. This
//! generalizes the projected-force construction of Bearpark, Robb &
//! Schlegel, Chem. Phys. Lett. 223, 269 (1994), with a rank test, an
//! explicit linear constraint solve and backtracking. The electronic
//! caller supplies the complete derivatives, including the reference.
//! A stationary seam point still needs a constrained curvature check
//! before classification as a minimum.

use anyhow::{bail, ensure, Context, Result};
use ndarray::{Array1, Array2};

#[cfg(test)]
mod tests;

/// Local two-by-two real effective Hamiltonian. For adiabatic labels the
/// two constraint values are [(E2-E1)/2, 0]. A change of basis rotates
/// both these entries and the corresponding derivative rows together.
#[derive(Clone, Debug)]
pub struct BranchingModel {
    pub mean_eh: f64,
    pub mean_gradient: Vec<f64>,
    pub constraints_eh: [f64; 2],
    pub derivatives: [Vec<f64>; 2],
}

impl BranchingModel {
    /// Form the trace and traceless parts of the potential and its first
    /// derivatives in a local adiabatic frame. Energies are in hartree,
    /// gradients and the off-diagonal entry h are in hartree/bohr.
    pub fn from_adiabatic(energy: [f64; 2], gradient: [&[f64]; 2], h: &[f64]) -> Result<Self> {
        ensure!(
            gradient.iter().all(|v| v.len() == h.len()),
            "incomplete two-state gradient"
        );
        let combine = |sign: f64| {
            gradient[1]
                .iter()
                .zip(gradient[0])
                .map(|(b, a)| 0.5 * (b + sign * a))
                .collect()
        };
        Ok(Self {
            mean_eh: 0.5 * (energy[0] + energy[1]),
            mean_gradient: combine(1.),
            constraints_eh: [0.5 * (energy[1] - energy[0]), 0.],
            derivatives: [combine(-1.), h.to_vec()],
        })
    }
}

/// All thresholds use atomic units. The trust radius is a Euclidean
/// Cartesian length. The gap tolerance applies to the whole splitting.
#[derive(Debug, Clone)]
pub struct BranchingOptions {
    pub max_cycles: usize,
    pub gap_eh: f64,
    pub max_step: f64,
    pub rms_step: f64,
    pub max_gradient: f64,
    pub rms_gradient: f64,
    pub trust_bohr: f64,
    pub initial_inverse_hessian: f64,
    pub relative_rank: f64,
    pub minimum_slope: f64,
    pub max_backtracks: usize,
}

impl Default for BranchingOptions {
    fn default() -> Self {
        Self {
            max_cycles: 80,
            gap_eh: 1e-6,
            max_step: 1e-3,
            rms_step: 5e-4,
            max_gradient: 1e-4,
            rms_gradient: 5e-5,
            trust_bohr: 0.2,
            initial_inverse_hessian: 1.,
            relative_rank: 1e-5,
            minimum_slope: 1e-8,
            max_backtracks: 10,
        }
    }
}
impl BranchingOptions {
    /// Reject controls that could silently skip all work or accept a
    /// singular normal correction. Backtracking uses powers of two.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.max_cycles > 0
                && self.max_backtracks <= 40
                && self.relative_rank < 1.
                && [
                    self.gap_eh,
                    self.max_step,
                    self.rms_step,
                    self.max_gradient,
                    self.rms_gradient,
                    self.trust_bohr,
                    self.initial_inverse_hessian,
                    self.relative_rank,
                    self.minimum_slope
                ]
                .iter()
                .all(|v| v.is_finite() && *v > 0.),
            "invalid branching-plane controls"
        );
        Ok(())
    }
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
fn norm(x: &[f64]) -> f64 {
    dot(x, x).sqrt()
}
fn add(x: &mut [f64], alpha: f64, y: &[f64]) {
    for (v, s) in x.iter_mut().zip(y) {
        *v += alpha * s;
    }
}

/// Remove translations and instantaneous rotations in an unweighted
/// Cartesian metric. Twice-reorthogonalized columns handle linear cases
/// without privileging a laboratory axis.
#[derive(Debug)]
pub struct InternalProjector {
    rigid: Vec<Vec<f64>>,
    len: usize,
}

impl InternalProjector {
    /// Coordinates are atom-major xyz in bohr. The centroid is unweighted.
    pub fn new(x: &[f64]) -> Result<Self> {
        ensure!(
            x.len() >= 6 && x.len() % 3 == 0 && x.iter().all(|a| a.is_finite()),
            "expected finite 3N coordinates for at least two atoms"
        );
        let n = x.len() / 3;
        let mut center = [0.; 3];
        for r in x.chunks_exact(3) {
            add(&mut center, 1. / n as f64, r);
        }
        let mut p = Self {
            rigid: Vec::new(),
            len: x.len(),
        };
        let mut scale = 0.0_f64;
        for r in x.chunks_exact(3) {
            let mut radial = r.to_vec();
            add(&mut radial, -1., &center);
            scale = scale.max(norm(&radial));
        }
        ensure!(
            scale > 1e-12 && scale.is_finite(),
            "coincident centers in crossing search"
        );
        for axis in 0..6 {
            let mut v = vec![0.; x.len()];
            let (j, k) = ((axis + 1) % 3, (axis + 2) % 3);
            for (r, row) in x.chunks_exact(3).zip(v.chunks_exact_mut(3)) {
                if axis < 3 {
                    row[axis] = 1.;
                } else {
                    row[j] = -(r[k] - center[k]) / scale;
                    row[k] = (r[j] - center[j]) / scale;
                }
            }
            p.remove(&mut v);
            let d = norm(&v);
            if d > 1e-10 {
                for part in &mut v {
                    *part /= d;
                }
                p.rigid.push(v);
            }
        }
        Ok(p)
    }

    /// Internal dimension before the crossing constraints.
    pub fn dimension(&self) -> usize {
        self.len - self.rigid.len()
    }

    fn remove(&self, v: &mut [f64]) {
        for _ in 0..2 {
            for q in &self.rigid {
                let f = dot(q, v);
                add(v, -f, q);
            }
        }
    }

    /// Apply the projection to a displacement or gradient in place.
    pub fn apply(&self, v: &mut [f64]) -> Result<()> {
        ensure!(
            v.len() == self.len && v.iter().all(|s| s.is_finite()),
            "invalid crossing direction"
        );
        self.remove(v);
        Ok(())
    }
}

/// Geometry-dependent decomposition of a first-order Taylor model.
#[derive(Clone, Debug)]
pub struct BranchingPlane {
    pub gap_eh: f64,
    pub internal_dimension: usize,
    pub slopes: [f64; 2],
    pub axes: [Vec<f64>; 2],
    pub rows: [Vec<f64>; 2],
    pub normal_step: Vec<f64>,
    pub projected_gradient: Vec<f64>,
    pub mean_gradient: Vec<f64>,
    multiplier_norm: f64,
}

impl BranchingPlane {
    /// Diagonalize D D^T by a plane rotation. Use actual row norms
    /// instead of subtracting similar eigenvalues. The small remaining
    /// overlap is retained in the triangular normal solve. Never divide
    /// by the energy difference, including at a genuine double root.
    pub fn analyze(x: &[f64], model: &BranchingModel, o: &BranchingOptions) -> Result<Self> {
        o.validate()?;
        ensure!(
            model.mean_eh.is_finite() && model.constraints_eh.iter().all(|v| v.is_finite()),
            "non-finite two-state energies"
        );
        let p = InternalProjector::new(x)?;
        ensure!(p.dimension() >= 2, "fewer than two internal directions");
        let mut mean = model.mean_gradient.clone();
        let mut rows = model.derivatives.clone();
        p.apply(&mut mean)?;
        for r in &mut rows {
            p.apply(r)?;
        }
        let [g, h] = &rows;
        let angle = 0.5 * (2. * dot(g, h)).atan2(dot(g, g) - dot(h, h));
        let (s, c) = angle.sin_cos();
        let mix =
            |a: f64, b: f64| -> Vec<f64> { g.iter().zip(h).map(|(u, v)| a * u + b * v).collect() };
        let mut u = mix(c, s);
        let mut v = mix(-s, c);
        let l = norm(&u);
        ensure!(
            l >= o.minimum_slope,
            "unresolved branching plane, larger slope {l:.4e} Eh/bohr"
        );
        for xi in &mut u {
            *xi /= l;
        }
        let overlap = dot(&u, &v);
        add(&mut v, -overlap, &u);
        let k = norm(&v);
        ensure!(
            k >= o.minimum_slope.max(o.relative_rank * l),
            "rank-deficient branching plane, slopes {l:.4e} and {k:.4e} Eh/bohr"
        );
        for xi in &mut v {
            *xi /= k;
        }
        let [a, b] = model.constraints_eh;
        let nu = -(c * a + s * b) / l;
        let nv = (s * a - c * b - overlap * nu) / k;
        let mut normal_step = vec![0.; x.len()];
        add(&mut normal_step, nu, &u);
        add(&mut normal_step, nv, &v);
        let (a1, a2) = (dot(&u, &mean), dot(&v, &mean));
        let mut tang = mean.clone();
        add(&mut tang, -a1, &u);
        add(&mut tang, -a2, &v);
        let multiplier_norm = ((a1 - overlap * a2 / k) / l).hypot(a2 / k);
        ensure!(
            multiplier_norm.is_finite() && normal_step.iter().all(|v| v.is_finite()),
            "invalid branching-plane solve"
        );
        Ok(Self {
            gap_eh: 2. * a.hypot(b),
            internal_dimension: p.dimension(),
            slopes: [l, k],
            axes: [u, v],
            rows,
            normal_step,
            projected_gradient: tang,
            mean_gradient: mean,
            multiplier_norm,
        })
    }

    /// The perpendicular correction has priority. The BFGS tangent
    /// is reprojected because both the molecular frame and the branching
    /// plane move. The sum lies in a single trust ball.
    fn propose(&self, x: &[f64], h: &Array2<f64>, o: &BranchingOptions) -> Result<(Vec<f64>, f64)> {
        let r = o.trust_bohr;
        let mut n = self.normal_step.clone();
        let length = norm(&n);
        if length >= r {
            for v in &mut n {
                *v *= r / length;
            }
            return Ok((n, r / length));
        }
        let mut t = h
            .dot(&Array1::from_vec(self.projected_gradient.clone()))
            .to_vec();
        InternalProjector::new(x)?.apply(&mut t)?;
        for axis in &self.axes {
            let q = dot(&t, axis);
            add(&mut t, -q, axis);
        }
        if dot(&t, &self.projected_gradient) <= 0. {
            t = self
                .projected_gradient
                .iter()
                .map(|g| o.initial_inverse_hessian * g)
                .collect();
        }
        let cap = (r * r - length * length).max(0.).sqrt();
        let scale = if norm(&t) > cap { cap / norm(&t) } else { 1. };
        add(&mut n, -scale, &t);
        Ok((n, 1.))
    }
}

/// Accepted geometry and its measured residuals. The step is the next
/// proposal, so a converged geometry has been evaluated without taking
/// another electronic step.
#[derive(Clone, Debug)]
pub struct BranchingIteration {
    pub cycle: usize,
    pub coordinates: Vec<f64>,
    pub mean_eh: f64,
    pub plane: BranchingPlane,
    pub proposed_step: Vec<f64>,
    pub backtracks: usize,
    pub accepted_scale: f64,
    pub converged: bool,
}

/// Summary of a local search. Inspect `converged` and `message`. An
/// iteration limit or failed line search preserves its last accepted point.
#[derive(Debug)]
pub struct BranchingResult {
    pub point: BranchingIteration,
    pub evaluations: usize,
    pub message: String,
}

fn within(v: &[f64], largest: f64, rms: f64) -> bool {
    v.iter().all(|q| q.abs() <= largest) && norm(v) <= rms * (v.len() as f64).sqrt()
}

/// Inverse BFGS with the tangent residual as secant vector. The
/// projector varies and the field need not be conservative, so a weak
/// or negative secant cannot justify an indefinite inverse curvature.
fn update(h: &mut Array2<f64>, step: &[f64], delta: &[f64]) {
    let curvature = dot(step, delta);
    if curvature <= 1e-16_f64.max(1e-7 * norm(step) * norm(delta)) {
        return;
    }
    let z = h.dot(&Array1::from_vec(delta.to_vec())).to_vec();
    let w = 1. + dot(delta, &z) / curvature;
    for ((i, j), a) in h.indexed_iter_mut() {
        *a += (w * step[i] * step[j] - step[i] * z[j] - z[i] * step[j]) / curvature;
    }
}

/// Search a codimension-two seam. `evaluate` receives the last accepted
/// electronic anchor (None only for the first point) and returns the
/// local two-state model plus a candidate anchor. Only successful trials
/// that reduce the merit function replace the anchor. `observe` is called
/// exactly once at each committed point, including a failed last cycle.
///
/// The merit m + mu * norm(c) uses the current multiplier norm as a
/// lower bound on mu. With a normal step fraction f the directional
/// merit derivative is s.step - mu*f*norm(c). When inside the gap
/// tolerance we also allow tangential mean-energy descent that stays
/// feasible, avoiding a first-order penalty on higher-order normal drift.
/// A failed trial (e.g. ambiguous tracking) can only shrink the step.
pub fn optimize_branching_plane<A>(
    mut x: Vec<f64>,
    opts: BranchingOptions,
    mut evaluate: impl FnMut(&[f64], Option<&A>) -> Result<(BranchingModel, A)>,
    mut observe: impl FnMut(&BranchingIteration, &A) -> Result<()>,
) -> Result<BranchingResult> {
    opts.validate()?;
    ensure!(
        InternalProjector::new(&x)?.dimension() >= 2,
        "a conical search requires at least two internal degrees of freedom"
    );
    let (model, mut previous) = evaluate(&x, None).context("initial two-state surface")?;
    let mut plane = BranchingPlane::analyze(&x, &model, &opts)?;
    let mut mean = model.mean_eh;
    let mut evaluations = 1;
    let mut h = Array2::eye(x.len()) * opts.initial_inverse_hessian;
    let mut rejected = 0;
    let mut alpha = 0.;
    for cycle in 1..=opts.max_cycles {
        let (step, fraction) = plane.propose(&x, &h, &opts)?;
        let done = plane.gap_eh <= opts.gap_eh
            && within(
                &plane.projected_gradient,
                opts.max_gradient,
                opts.rms_gradient,
            )
            && within(&step, opts.max_step, opts.rms_step);
        let point = BranchingIteration {
            cycle,
            coordinates: x.clone(),
            mean_eh: mean,
            plane: plane.clone(),
            proposed_step: step.clone(),
            backtracks: rejected,
            accepted_scale: alpha,
            converged: done,
        };
        observe(&point, &previous)?;
        if done || cycle == opts.max_cycles {
            return Ok(BranchingResult {
                point,
                evaluations,
                message: if done {
                    "Converged first-order seam point".to_owned()
                } else {
                    "Maximum branching-plane cycles reached".to_owned()
                },
            });
        }
        let mu = 1.5 * plane.multiplier_norm + 0.5;
        let linear = dot(&plane.mean_gradient, &step);
        let slope = linear - mu * 0.5 * plane.gap_eh * fraction;
        ensure!(
            slope.is_finite() && slope < 0.,
            "no descending two-state merit direction"
        );
        let mut failure = String::new();
        let mut accepted = None;
        for backtrack in 0..=opts.max_backtracks {
            let z = 0.5_f64.powi(backtrack as i32);
            let mut candidate = x.clone();
            add(&mut candidate, z, &step);
            evaluations += 1;
            let trial = evaluate(&candidate, Some(&previous)).and_then(|(m, a)| {
                let p = BranchingPlane::analyze(&candidate, &m, &opts)?;
                ensure!(
                    p.internal_dimension == plane.internal_dimension,
                    "molecular geometry changed rotational rank"
                );
                Ok((m.mean_eh, a, p))
            });
            match trial {
                Ok((new_mean, anchor, new_plane)) => {
                    let de = new_mean - mean;
                    let delta = de + 0.5 * mu * (new_plane.gap_eh - plane.gap_eh);
                    let noise = 32. * f64::EPSILON * mean.abs().max(1.);
                    let feasible = plane.gap_eh <= opts.gap_eh && new_plane.gap_eh <= opts.gap_eh;
                    if delta <= 1e-4 * z * slope + noise
                        || (feasible && linear < 0. && de <= 1e-4 * z * linear + noise)
                    {
                        accepted = Some((candidate, new_mean, anchor, new_plane, z, backtrack));
                        break;
                    }
                    failure = format!("merit change {delta:.4e} Eh at scale {z:.5}");
                }
                Err(e) => failure = format!("trial scale {z:.5}, {e:#}"),
            }
        }
        let Some((new_x, new_mean, anchor, new_plane, z, backtrack)) = accepted else {
            return Ok(BranchingResult {
                point,
                evaluations,
                message: format!("No acceptable trial, {failure}"),
            });
        };
        let secant = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x - y).collect::<Vec<_>>();
        let dx = secant(&new_x, &x);
        let dg = secant(&new_plane.projected_gradient, &plane.projected_gradient);
        update(&mut h, &dx, &dg);
        x = new_x;
        plane = new_plane;
        mean = new_mean;
        previous = anchor;
        rejected = backtrack;
        alpha = z;
    }
    unreachable!("positive cycle count checked")
}
