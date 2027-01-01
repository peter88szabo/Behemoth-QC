//! Bound states of the radial Schrödinger equation on a logarithmic mesh.
//!
//! This is the primitive every native NAO comes from. Given a spherically
//! symmetric potential it returns the reduced radial function `u(r)` and its
//! eigenvalue for a requested angular momentum and radial node count:
//!
//! ```text
//! [ -1/2 d²/dr² + l(l+1)/(2r²) + v(r) ] u = eps u,      u ~ r^(l+1) as r -> 0.
//! ```
//!
//! # Why the equation is transformed
//!
//! A logarithmic mesh resolves the nuclear cusp without wasting points in the
//! tail, but it is not uniform in `r`, and Numerov needs a uniform variable.
//! Substituting `x = ln r` and `y = u / sqrt(r)` removes both the non-uniform
//! spacing and the first-derivative term that the `x` substitution would
//! otherwise introduce:
//!
//! ```text
//! d²y/dx² = [ (l + 1/2)² + 2 r² (v(r) - eps) ] y.
//! ```
//!
//! That is the pure `y'' = g y` form Numerov is built for, on a uniform `x`
//! grid, and `(l+1/2)²` absorbs the centrifugal term exactly because
//! `(l+1/2)² = l(l+1) + 1/4`.
//!
//! # Why the integration is inward *and* outward
//!
//! Integrating outward across the whole mesh is unstable: beyond the classical
//! turning point the growing and decaying solutions differ by many orders of
//! magnitude, and a hydrogen 1s on a 30-bohr mesh would need roughly `1e26`
//! of dynamic range. The solution is integrated outward to the turning point,
//! inward from the boundary to the same point, and the eigenvalue is the
//! energy at which the two logarithmic derivatives agree.
//!
//! # Boundary condition
//!
//! The outer boundary is a hard wall, `u(r_max) = 0`. That is exactly the
//! confinement condition a confined NAO needs, and a free atom is recovered by
//! placing the wall far enough out that the eigenvalue has converged. Smooth
//! confinement potentials are supplied through `v` itself.

use anyhow::{bail, Result};

/// A converged bound state.
#[derive(Clone, Debug)]
pub struct BoundState {
    /// Eigenvalue in Hartree.
    pub energy: f64,
    /// Reduced radial function `u(r)`, normalized so `integral u² dr = 1`.
    pub u: Vec<f64>,
    /// Radial nodes actually found, which must equal the request.
    pub nodes: usize,
    /// Bisection iterations used.
    pub iterations: usize,
}

/// Controls for the eigenvalue search.
#[derive(Clone, Copy, Debug)]
pub struct SolverOptions {
    /// Lowest energy considered.
    pub energy_low: f64,
    /// Highest energy considered.
    pub energy_high: f64,
    /// Absolute convergence on the eigenvalue, in Hartree.
    pub energy_tolerance: f64,
    /// Maximum bisection steps.
    pub max_iterations: usize,
}

impl Default for SolverOptions {
    fn default() -> Self {
        Self {
            energy_low: -5.0e3,
            energy_high: 5.0e2,
            energy_tolerance: 1.0e-12,
            max_iterations: 300,
        }
    }
}

/// Solves for the bound state with a given angular momentum and node count.
///
/// `radii` must be a uniformly logarithmic mesh and `potential` the spherically
/// symmetric `v(r)` sampled on it, confinement already included.
/// `nodes` is the radial node count, `n - l - 1` for a hydrogenic label.
pub fn solve_bound_state(
    radii: &[f64],
    potential: &[f64],
    angular_momentum: usize,
    nodes: usize,
    options: &SolverOptions,
) -> Result<BoundState> {
    if radii.len() != potential.len() {
        bail!(
            "radial solver got {} radii but {} potential values",
            radii.len(),
            potential.len()
        );
    }
    if radii.len() < 16 {
        bail!("radial solver needs at least sixteen mesh points");
    }
    if radii[0] <= 0.0 {
        bail!("radial solver needs strictly positive radii");
    }
    let step = (radii[1] / radii[0]).ln();
    if !(step > 0.0) || !step.is_finite() {
        bail!("radial solver needs a logarithmic mesh");
    }
    for window in radii.windows(2) {
        let local = (window[1] / window[0]).ln();
        if (local - step).abs() > 1.0e-9 * step {
            bail!("radial solver mesh is not uniformly logarithmic");
        }
    }
    if !(options.energy_high > options.energy_low) {
        bail!("radial solver energy bracket is empty");
    }

    // Effective nuclear charge near the origin, from v ~ -Z/r, used only to
    // start the outward integration one order more accurately.
    let effective_charge = (-potential[0] * radii[0]).max(0.0);

    let mut low = options.energy_low;
    let mut high = options.energy_high;
    let mut iterations = 0usize;
    let mut best: Option<(f64, Vec<f64>, usize)> = None;

    while iterations < options.max_iterations {
        iterations += 1;
        let energy = 0.5 * (low + high);
        let attempt = integrate(
            radii,
            potential,
            angular_momentum,
            energy,
            step,
            effective_charge,
        );

        match attempt {
            Shot::NoTurningPoint => {
                // Classically forbidden everywhere: the trial energy is below
                // the effective potential, so it is too low.
                low = energy;
            }
            Shot::Solved {
                found_nodes,
                mismatch,
                y,
            } => {
                if found_nodes > nodes {
                    high = energy;
                } else if found_nodes < nodes {
                    low = energy;
                } else {
                    // Correct node count: the mismatch is positive below the
                    // eigenvalue and negative above it, so a positive value
                    // raises the floor. See `integrate` for the derivation.
                    if mismatch > 0.0 {
                        low = energy;
                    } else {
                        high = energy;
                    }
                    best = Some((energy, y, found_nodes));
                }
            }
        }

        if high - low < options.energy_tolerance {
            break;
        }
    }

    let (energy, y, found_nodes) = match best {
        Some(result) => result,
        None => bail!(
            "no bound state with l={angular_momentum} and {nodes} nodes in [{}, {}]",
            options.energy_low,
            options.energy_high
        ),
    };

    // u = sqrt(r) y, then normalize with integral u^2 dr on the log mesh.
    let mut u: Vec<f64> = radii
        .iter()
        .zip(&y)
        .map(|(&r, &value)| r.sqrt() * value)
        .collect();
    normalize(&mut u, radii, step);
    // Fix the global sign so u is positive just outside the origin, which
    // makes generated basis functions reproducible rather than sign-random.
    if let Some(reference) = u.iter().find(|value| value.abs() > 1.0e-12) {
        if *reference < 0.0 {
            for value in u.iter_mut() {
                *value = -*value;
            }
        }
    }

    Ok(BoundState {
        energy,
        u,
        nodes: found_nodes,
        iterations,
    })
}

enum Shot {
    NoTurningPoint,
    Solved {
        found_nodes: usize,
        mismatch: f64,
        y: Vec<f64>,
    },
}

/// One outward/inward integration at a trial energy.
///
/// The sign of the returned mismatch follows from integrating `y'' = g y`
/// against `y` with a kink at the matching point `m`:
///
/// ```text
/// F(eps) = y_m (y'_out - y'_in) = integral (y')² dx + integral g y² dx,
/// dF/d eps = integral (dg/d eps) y² dx = -integral 2 r² y² dx  <  0.
/// ```
///
/// `F` therefore decreases through zero at the eigenvalue: it is **positive
/// below** the eigenvalue and negative above it. Dividing by `y_m` preserves
/// that sign while making the quantity scale-free. Verified numerically on
/// hydrogen, where the mismatch is `+6.3e-1` at `-0.6` Ha, `-1.2e-1` at
/// `-0.49` Ha, and `-9e-11` at the exact `-0.5` Ha.
fn integrate(
    radii: &[f64],
    potential: &[f64],
    angular_momentum: usize,
    energy: f64,
    step: f64,
    effective_charge: f64,
) -> Shot {
    let count = radii.len();
    let centrifugal = (angular_momentum as f64 + 0.5).powi(2);
    let g: Vec<f64> = radii
        .iter()
        .zip(potential)
        .map(|(&r, &v)| centrifugal + 2.0 * r * r * (v - energy))
        .collect();

    // Outermost classical turning point, where g last changes sign. Leave
    // room on both sides for the central differences used at the match.
    let turning = match (2..count - 3).rev().find(|&index| g[index] <= 0.0) {
        Some(index) => index,
        None => return Shot::NoTurningPoint,
    };

    let factor = step * step / 12.0;
    let denominator = |index: usize| 1.0 - factor * g[index];

    // --- outward, from the origin series u ~ r^(l+1) (1 - Z r/(l+1)) ---
    let mut outward = vec![0.0; count];
    let power = angular_momentum as f64 + 0.5;
    let correction = |r: f64| 1.0 - effective_charge * r / (angular_momentum as f64 + 1.0);
    outward[0] = radii[0].powf(power) * correction(radii[0]);
    outward[1] = radii[1].powf(power) * correction(radii[1]);

    let mut w_previous = denominator(0) * outward[0];
    let mut w_current = denominator(1) * outward[1];
    for index in 1..=turning {
        let w_next = 2.0 * w_current - w_previous + step * step * g[index] * outward[index];
        w_previous = w_current;
        w_current = w_next;
        outward[index + 1] = w_next / denominator(index + 1);

        // The classically forbidden region grows exponentially. Rescaling the
        // whole linear solution keeps it in range without changing any node.
        let magnitude = outward[index + 1].abs();
        if magnitude > 1.0e100 {
            let scale = 1.0e-100;
            for value in outward.iter_mut().take(index + 2) {
                *value *= scale;
            }
            w_previous *= scale;
            w_current *= scale;
        }
        if !outward[index + 1].is_finite() {
            return Shot::NoTurningPoint;
        }
    }

    // --- inward, from the hard wall u(r_max) = 0, down past the match ---
    let mut inward = vec![0.0; count];
    inward[count - 1] = 0.0;
    inward[count - 2] = 1.0e-20;

    let mut w_outer = denominator(count - 1) * inward[count - 1];
    let mut w_inner = denominator(count - 2) * inward[count - 2];
    for index in (turning - 1..=count - 3).rev() {
        let w_previous_in =
            2.0 * w_inner - w_outer + step * step * g[index + 1] * inward[index + 1];
        w_outer = w_inner;
        w_inner = w_previous_in;
        inward[index] = w_previous_in / denominator(index);

        let magnitude = inward[index].abs();
        if magnitude > 1.0e100 {
            let scale = 1.0e-100;
            for value in inward.iter_mut().skip(index) {
                *value *= scale;
            }
            w_outer *= scale;
            w_inner *= scale;
        }
        if !inward[index].is_finite() {
            return Shot::NoTurningPoint;
        }
    }

    if outward[turning] == 0.0 || inward[turning] == 0.0 {
        return Shot::NoTurningPoint;
    }

    // Scale the inward branch so the two agree at the matching point.
    let scale = outward[turning] / inward[turning];
    for value in inward.iter_mut() {
        *value *= scale;
    }

    // Central log-derivative mismatch, each derivative taken from its own
    // branch so the jump reflects the two boundary conditions.
    let derivative_out = (outward[turning + 1] - outward[turning - 1]) / (2.0 * step);
    let derivative_in = (inward[turning + 1] - inward[turning - 1]) / (2.0 * step);
    let mismatch = (derivative_out - derivative_in) / outward[turning];

    // Assemble the matched function: outward below the match, inward above.
    let mut y = outward;
    y[turning..].copy_from_slice(&inward[turning..]);

    // Count sign changes, ignoring the far tail where the values are pure
    // round-off and would register spurious nodes.
    let largest = y.iter().fold(0.0_f64, |best, value| best.max(value.abs()));
    let floor = largest * 1.0e-14;
    let mut found_nodes = 0usize;
    let mut previous_sign = 0.0_f64;
    for value in &y {
        if value.abs() <= floor {
            continue;
        }
        let sign = value.signum();
        if previous_sign != 0.0 && sign != previous_sign {
            found_nodes += 1;
        }
        previous_sign = sign;
    }

    Shot::Solved {
        found_nodes,
        mismatch,
        y,
    }
}

/// Normalizes `u` so that `integral u² dr = 1`, integrating on the log mesh.
fn normalize(u: &mut [f64], radii: &[f64], step: f64) {
    // integral u^2 dr = integral u^2 r dx on the uniform x mesh.
    let mut total = 0.0;
    for index in 0..u.len() {
        let weight = if index == 0 || index == u.len() - 1 {
            0.5
        } else {
            1.0
        };
        total += weight * u[index] * u[index] * radii[index];
    }
    total *= step;
    if total > 0.0 {
        let scale = total.sqrt().recip();
        for value in u.iter_mut() {
            *value *= scale;
        }
    }
}

/// Builds a uniformly logarithmic radial mesh.
pub fn logarithmic_mesh(first_radius: f64, outer_radius: f64, points: usize) -> Result<Vec<f64>> {
    if !(first_radius > 0.0) || !(outer_radius > first_radius) {
        bail!("logarithmic mesh needs 0 < first_radius < outer_radius");
    }
    if points < 16 {
        bail!("logarithmic mesh needs at least sixteen points");
    }
    let step = (outer_radius / first_radius).ln() / (points - 1) as f64;
    Ok((0..points)
        .map(|index| first_radius * (index as f64 * step).exp())
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Hydrogenic potential, whose spectrum is known exactly.
    fn coulomb(radii: &[f64], z: f64) -> Vec<f64> {
        radii.iter().map(|&r| -z / r).collect()
    }

    #[test]
    fn hydrogenic_eigenvalues_match_the_exact_spectrum() {
        // eps = -Z^2 / (2 n^2) for every (n, l).
        for z in [1.0_f64, 2.0, 6.0] {
            let mesh = logarithmic_mesh(1.0e-7 / z, 60.0 / z, 3000).unwrap();
            let potential = coulomb(&mesh, z);
            for (n, l) in [(1usize, 0usize), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2)] {
                let nodes = n - l - 1;
                let state =
                    solve_bound_state(&mesh, &potential, l, nodes, &SolverOptions::default())
                        .unwrap_or_else(|error| panic!("Z={z} n={n} l={l}: {error}"));
                let exact = -z * z / (2.0 * (n * n) as f64);
                assert_eq!(state.nodes, nodes, "Z={z} n={n} l={l} node count");
                assert!(
                    (state.energy - exact).abs() < 1.0e-6 * exact.abs().max(1.0),
                    "Z={z} n={n} l={l}: {} vs exact {exact}",
                    state.energy
                );
            }
        }
    }

    #[test]
    fn the_hydrogen_ground_state_radial_function_is_correct() {
        // u_1s(r) = 2 r exp(-r) for Z = 1, already normalized.
        let mesh = logarithmic_mesh(1.0e-7, 60.0, 4000).unwrap();
        let potential = coulomb(&mesh, 1.0);
        let state = solve_bound_state(&mesh, &potential, 0, 0, &SolverOptions::default()).unwrap();
        for (&r, &u) in mesh.iter().zip(&state.u) {
            if !(0.01..12.0).contains(&r) {
                continue;
            }
            let exact = 2.0 * r * (-r).exp();
            assert!(
                (u - exact).abs() < 1.0e-4 * exact.abs().max(1.0e-3),
                "u({r}) = {u}, exact {exact}"
            );
        }
    }

    #[test]
    fn the_returned_function_is_normalized_and_regular_at_the_origin() {
        let mesh = logarithmic_mesh(1.0e-7, 50.0, 3000).unwrap();
        let potential = coulomb(&mesh, 1.0);
        for (l, nodes) in [(0usize, 0usize), (0, 1), (1, 0), (2, 0)] {
            let state =
                solve_bound_state(&mesh, &potential, l, nodes, &SolverOptions::default()).unwrap();
            let step = (mesh[1] / mesh[0]).ln();
            let norm: f64 = state
                .u
                .iter()
                .zip(&mesh)
                .map(|(&u, &r)| u * u * r)
                .sum::<f64>()
                * step;
            assert!((norm - 1.0).abs() < 1.0e-6, "l={l} norm = {norm}");
            // u ~ r^(l+1), so it must vanish at the innermost point.
            assert!(state.u[0].abs() < 1.0e-5, "l={l} u(r_min) = {}", state.u[0]);
        }
    }

    #[test]
    fn node_counts_come_out_as_requested() {
        let mesh = logarithmic_mesh(1.0e-7, 80.0, 4000).unwrap();
        let potential = coulomb(&mesh, 1.0);
        for nodes in 0..=3usize {
            let state =
                solve_bound_state(&mesh, &potential, 0, nodes, &SolverOptions::default()).unwrap();
            assert_eq!(state.nodes, nodes);
            let exact = -1.0 / (2.0 * ((nodes + 1) * (nodes + 1)) as f64);
            assert!((state.energy - exact).abs() < 1.0e-6 * exact.abs());
        }
    }

    #[test]
    fn a_hard_wall_raises_the_energy_monotonically() {
        // Confinement is the whole point: squeezing the box must push the
        // level up, and strongly enough to become unbound.
        let mut previous = f64::NEG_INFINITY;
        for outer in [30.0_f64, 6.0, 3.0, 1.5, 1.0] {
            let mesh = logarithmic_mesh(1.0e-7, outer, 2500).unwrap();
            let potential = coulomb(&mesh, 1.0);
            let state =
                solve_bound_state(&mesh, &potential, 0, 0, &SolverOptions::default()).unwrap();
            assert!(
                state.energy > previous,
                "energy did not rise when the wall moved from the previous radius to {outer}"
            );
            previous = state.energy;
        }
        // A 1 bohr box pushes hydrogen's ground state above the free-atom value.
        assert!(previous > -0.5);
    }

    #[test]
    fn confined_functions_vanish_at_the_wall() {
        let mesh = logarithmic_mesh(1.0e-7, 4.0, 2000).unwrap();
        let potential = coulomb(&mesh, 1.0);
        let state = solve_bound_state(&mesh, &potential, 0, 0, &SolverOptions::default()).unwrap();
        let last = *state.u.last().unwrap();
        assert!(last.abs() < 1.0e-8, "u(r_max) = {last}");
    }

    #[test]
    fn rejects_malformed_input() {
        let mesh = logarithmic_mesh(1.0e-6, 20.0, 500).unwrap();
        let potential = coulomb(&mesh, 1.0);
        assert!(
            solve_bound_state(&mesh, &potential[..10], 0, 0, &SolverOptions::default()).is_err()
        );
        let linear: Vec<f64> = (1..=500).map(|i| i as f64 * 0.05).collect();
        assert!(solve_bound_state(&linear, &potential, 0, 0, &SolverOptions::default()).is_err());
        assert!(logarithmic_mesh(0.0, 10.0, 100).is_err());
        assert!(logarithmic_mesh(1.0, 0.5, 100).is_err());
    }
}
