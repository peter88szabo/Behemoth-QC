//! Open-shell G0W0 and evGW from the imaginary axis, for systems whose particle-hole
//! space is too large to diagonalise.
//!
//! With `z_q = mu_s + i w - eps_q` and `mu_s` in the gap of spin `s`,
//!
//! ```text
//! Sig_p(mu_s + i w) = -(1/pi) sum_q int_0^inf dv W~_pq(iv) z_q / (z_q^2 + v^2)
//! W~_pq(iv) = sum_PQ B_pq^P [(1 - chi0(iv))^-1 - 1]_PQ B_pq^Q
//! ```
//!
//! No pole of `G` is crossed, so `W` is never needed at a real frequency. The
//! integrand peaks at `v = w`; subtracting `W~_pq(iw)` there and adding its
//! analytic integral `(pi/2) sgn(Re z_q) W~_pq(iw)` removes the peak. A Pade
//! approximant through a subset of the quadrature points then continues each
//! diagonal element to the real axis.
//!
//! The continuation is accurate for valence orbitals and less so for deep core
//! and high virtual orbitals; the spectral self-energy is the reference.

use std::time::Instant;

use anyhow::{bail, ensure, Result};
use ndarray::Array2;
use rayon::prelude::*;

use super::evgw::{EvGwIteration, EvGwOptions};
use super::evgw_satellites::{stalled, SatelliteScissor};
use super::evgw_unrestricted::frontier;
use super::g0w0::ExchangeCorrelationShift;
use super::imaginary_quadrature::{ImaginaryQuadrature, ImaginaryQuadratureOptions};
use super::orbital_window::OrbitalWindow;
use super::quasiparticle::{
    no_static_shift, solve_quasiparticle_equation_seeded, QuasiparticleEnergies, QuasiparticleOptions,
};
use super::reference::{GwReference, GwSpin};
use super::screening_imaginary::ImaginaryAxisScreening;
use super::self_energy::FrequencyDependentSelfEnergy;
use crate::integrals::ri_jk::InCoreRiJk;
use crate::integrals::ri_to_mo::whitened_pair_factors;
use crate::numeric::memory::default_max_memory_mb;
use crate::solver::diis::Diis;

/// Highest imaginary frequency (hartree) and number of points of the fit.
const FIT_RANGE: f64 = 4.0;
const FIT_POINTS: usize = 16;
/// evGW is converged when the orbitals this close (hartree) to the middle of
/// the reference gap are. The continuation of orbitals further away changes by
/// some 10 meV from cycle to cycle, with no visible effect on the others.
const CONVERGED_RANGE: f64 = 0.5;
/// Orbitals transformed together.
const BATCH: usize = 24;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Complex {
    re: f64,
    im: f64,
}

impl Complex {
    const ONE: Self = Self { re: 1.0, im: 0.0 };

    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    fn plus(self, other: Self) -> Self {
        Self::new(self.re + other.re, self.im + other.im)
    }

    fn minus(self, other: Self) -> Self {
        Self::new(self.re - other.re, self.im - other.im)
    }

    fn times(self, other: Self) -> Self {
        Self::new(
            self.re * other.re - self.im * other.im,
            self.re * other.im + self.im * other.re,
        )
    }

    fn over(self, other: Self) -> Self {
        let norm = other.re * other.re + other.im * other.im;
        let product = self.times(Self::new(other.re, -other.im));
        Self::new(product.re / norm, product.im / norm)
    }
}

/// Thiele's continued fraction through `(z_k, f_k)`.
#[derive(Clone, Debug)]
struct Pade {
    nodes: Vec<Complex>,
    coefficients: Vec<Complex>,
}

impl Pade {
    fn new(nodes: Vec<Complex>, mut values: Vec<Complex>) -> Self {
        let mut coefficients = Vec::with_capacity(nodes.len());
        for k in 0..nodes.len() {
            let a = values[k];
            coefficients.push(a);
            // The fraction ends when the remainder vanishes.
            if a.re.hypot(a.im) < 1e-14 {
                break;
            }
            for j in k + 1..nodes.len() {
                let distance = nodes[j].minus(nodes[k]);
                values[j] = a.minus(values[j]).over(distance.times(values[j]));
            }
        }
        Self { nodes, coefficients }
    }

    fn value(&self, z: Complex) -> Complex {
        let mut tail = Complex::ONE;
        for k in (1..self.coefficients.len()).rev() {
            let step = self.coefficients[k].times(z.minus(self.nodes[k - 1]));
            tail = Complex::ONE.plus(step.over(tail));
        }
        self.coefficients[0].over(tail)
    }
}

/// `Sig_c` of one spin, continued to real energies.
struct ContinuedSelfEnergy {
    energies: Vec<f64>,
    midgap: f64,
    fits: Vec<Pade>,
}

impl FrequencyDependentSelfEnergy for ContinuedSelfEnergy {
    fn correlation(&self, orbital: usize, frequency: f64) -> f64 {
        self.fits[orbital].value(Complex::new(frequency - self.midgap, 0.0)).re
    }

    fn correlation_derivative(&self, orbital: usize, frequency: f64) -> f64 {
        const STEP: f64 = 1e-4;
        (self.correlation(orbital, frequency + STEP) - self.correlation(orbital, frequency - STEP))
            / (2.0 * STEP)
    }

    fn mean_field_energy(&self, orbital: usize) -> f64 {
        self.energies[orbital]
    }

    fn orbitals(&self) -> usize {
        self.energies.len()
    }
}

/// Quadrature points used by the fit: evenly spread below [`FIT_RANGE`].
fn fit_points(quadrature: &ImaginaryQuadrature) -> Vec<usize> {
    let available = quadrature.frequencies.iter().filter(|w| **w < FIT_RANGE).count();
    let count = FIT_POINTS.min(available);
    (0..count).map(|k| k * (available - 1) / (count - 1).max(1)).collect()
}

/// `Sig_p(mu + i w_k)` from `W~_pq(i v)`, given as `(q, v)`.
fn on_imaginary_axis(
    screened: &Array2<f64>,
    offsets: &[f64],
    quadrature: &ImaginaryQuadrature,
    points: &[usize],
) -> Vec<Complex> {
    points
        .iter()
        .map(|&k| {
            let w = quadrature.frequencies[k];
            let mut sigma = Complex::new(0.0, 0.0);
            for (offset, row) in offsets.iter().zip(screened.rows()) {
                let z = Complex::new(*offset, w);
                let square = z.times(z);
                let peak = row[k];
                let mut sum = Complex::new(0.0, 0.0);
                for (j, value) in row.iter().enumerate().filter(|(j, _)| *j != k) {
                    let v = quadrature.frequencies[j];
                    let weight = quadrature.weights[j] * (value - peak);
                    let kernel = z.over(square.plus(Complex::new(v * v, 0.0)));
                    sum = sum.plus(Complex::new(weight * kernel.re, weight * kernel.im));
                }
                sigma.re -= sum.re / std::f64::consts::PI + 0.5 * offset.signum() * peak;
                sigma.im -= sum.im / std::f64::consts::PI;
            }
            sigma
        })
        .collect()
}

/// The imaginary-frequency grid, the reference and `Sig_x - v_xc`: all that a
/// GW cycle needs besides the energies in `G` and `W`.
struct ContinuationSolver<'a> {
    provider: &'a InCoreRiJk,
    reference: &'a GwReference,
    windows: &'a [OrbitalWindow; 2],
    static_shift: [Vec<f64>; 2],
    options: &'a QuasiparticleOptions,
    quadrature: ImaginaryQuadrature,
    points: Vec<usize>,
}

/// `W~(iv)` on the grid, and the direct-RPA correlation energy.
struct GridScreening {
    interactions: Vec<Array2<f64>>,
    correlation_energy: f64,
}

fn profile(stage: &str, start: Instant) {
    if std::env::var_os("BEHEMOTH_PROFILE_GW").is_some() {
        eprintln!("GW_PROFILE {stage} {:.2} s", start.elapsed().as_secs_f64());
    }
}

impl<'a> ContinuationSolver<'a> {
    fn new(
        provider: &'a InCoreRiJk,
        reference: &'a GwReference,
        windows: &'a [OrbitalWindow; 2],
        shift: &ExchangeCorrelationShift,
        options: &'a QuasiparticleOptions,
        quadrature: &ImaginaryQuadratureOptions,
    ) -> Result<Self> {
        ensure!(reference.spin == GwSpin::Unrestricted, "this GW route needs an open shell");
        let quadrature = ImaginaryQuadrature::new(quadrature)?;
        let points = fit_points(&quadrature);
        ensure!(points.len() > 3, "the imaginary-frequency grid is too small for the continuation");
        let mut static_shift = [Vec::new(), Vec::new()];
        for (spin, target) in static_shift.iter_mut().enumerate() {
            let n = windows[spin].active_orbital_count();
            *target = match shift {
                ExchangeCorrelationShift::PerSpinOrbital(values) => values[spin].clone(),
                ExchangeCorrelationShift::NotNeeded if !reference.is_kohn_sham => {
                    no_static_shift(n)
                }
                _ => bail!("the reference needs a Sig_x - v_xc correction for each spin"),
            };
            ensure!(target.len() == n, "the Sig_x - v_xc correction has the wrong length");
        }
        Ok(Self { provider, reference, windows, static_shift, options, quadrature, points })
    }

    /// `W~` from the particle-hole gaps of `energies`.
    fn screening(&self, energies: &[Vec<f64>; 2]) -> Result<GridScreening> {
        let start = Instant::now();
        let reference = GwReference { orbital_energies: energies.clone(), ..self.reference.clone() };
        let screening = ImaginaryAxisScreening::new(self.provider, &reference, self.windows)?;
        profile("particle_hole_factors", start);
        let start = Instant::now();
        let mut correlation_energy = 0.0;
        let mut interactions = Vec::with_capacity(self.quadrature.len());
        for (w, weight) in self.quadrature.frequencies.iter().zip(&self.quadrature.weights) {
            let at = screening.at_frequency(*w)?;
            correlation_energy += weight * (at.log_determinant + at.polarisability_trace)
                / (2.0 * std::f64::consts::PI);
            interactions.push(at.correlation);
        }
        profile(&format!("screening_at_{}_frequencies", self.quadrature.len()), start);
        Ok(GridScreening { interactions, correlation_energy })
    }

    /// Quasiparticle energies of one spin with the poles of `G` at `poles`.
    /// The equation is solved around the reference energies.
    fn quasiparticles(
        &self,
        spin: usize,
        screening: &GridScreening,
        poles: &[f64],
        seed: Option<&[f64]>,
    ) -> Result<QuasiparticleEnergies> {
        let window = &self.windows[spin];
        let active = window.active_orbitals();
        let n = active.len();
        let poles = &poles[active.clone()];
        let occupied = window.active_occupied_count();
        ensure!(occupied > 0 && occupied < n, "spin {spin} has no gap for the continuation");
        let highest = poles[..occupied].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let lowest = poles[occupied..].iter().copied().fold(f64::INFINITY, f64::min);
        ensure!(lowest > highest, "the spin-{spin} gap is not positive");
        let midgap = 0.5 * (highest + lowest);

        // `W~_pq(iv)` is symmetric in p and q.
        let start = Instant::now();
        let frequencies = self.quadrature.len();
        let mut screened = vec![Array2::<f64>::zeros((n, frequencies)); n];
        for start in (0..n).step_by(BATCH) {
            let end = (start + BATCH).min(n);
            let left = active.start + start..active.start + end;
            let right = active.start + start..active.end;
            let pairs = whitened_pair_factors(
                self.provider,
                &self.reference.coefficients[spin],
                &left,
                &right,
                default_max_memory_mb(),
            )?;
            for (v, interaction) in screening.interactions.iter().enumerate() {
                let contracted = pairs.dot(interaction);
                let diagonal: Vec<f64> = (0..pairs.nrows())
                    .into_par_iter()
                    .map(|row| contracted.row(row).dot(&pairs.row(row)))
                    .collect();
                for (row, value) in diagonal.into_iter().enumerate() {
                    let (p, q) = (start + row / right.len(), start + row % right.len());
                    screened[p][(q, v)] = value;
                    screened[q][(p, v)] = value;
                }
            }
        }
        profile(&format!("self_energy_integrals_spin_{spin}"), start);

        let offsets: Vec<f64> = poles.iter().map(|e| midgap - e).collect();
        let fits = screened
            .par_iter()
            .map(|screened| {
                let values = on_imaginary_axis(screened, &offsets, &self.quadrature, &self.points);
                let nodes = self
                    .points
                    .iter()
                    .map(|&k| Complex::new(0.0, self.quadrature.frequencies[k]))
                    .collect();
                Pade::new(nodes, values)
            })
            .collect();
        let energies = self.reference.orbital_energies[spin][active].to_vec();
        solve_quasiparticle_equation_seeded(
            &ContinuedSelfEnergy { energies, midgap, fits },
            &self.static_shift[spin],
            self.options,
            seed,
        )
    }
}

/// One-shot GW energies of both spins without the particle-hole spectrum.
pub fn unrestricted_g0w0_continuation(
    provider: &InCoreRiJk,
    reference: &GwReference,
    windows: &[OrbitalWindow; 2],
    shift: &ExchangeCorrelationShift,
    options: &QuasiparticleOptions,
    quadrature: &ImaginaryQuadratureOptions,
) -> Result<[QuasiparticleEnergies; 2]> {
    let _clock = crate::correlation::gw::clock::GwClock::start();
    let solver =
        ContinuationSolver::new(provider, reference, windows, shift, options, quadrature)?;
    let energies = &reference.orbital_energies;
    let screening = solver.screening(energies)?;
    Ok([
        solver.quasiparticles(0, &screening, &energies[0], None)?,
        solver.quasiparticles(1, &screening, &energies[1], None)?,
    ])
}

/// What evGW from the imaginary axis produces.
#[derive(Clone, Debug)]
pub struct ContinuedEvGwResult {
    pub quasiparticle: [QuasiparticleEnergies; 2],
    pub converged: bool,
    pub history: Vec<EvGwIteration>,
}

/// Eigenvalue-self-consistent GW without the particle-hole spectrum: the
/// iteration of [`super::evgw_unrestricted::unrestricted_evgw`] with the
/// self-energy of [`unrestricted_g0w0_continuation`].
pub fn unrestricted_evgw_continuation(
    provider: &InCoreRiJk,
    reference: &GwReference,
    windows: &[OrbitalWindow; 2],
    shift: &ExchangeCorrelationShift,
    options: &QuasiparticleOptions,
    quadrature: &ImaginaryQuadratureOptions,
    evgw: &EvGwOptions,
) -> Result<ContinuedEvGwResult> {
    let _clock = crate::correlation::gw::clock::GwClock::start();
    ensure!(evgw.max_iterations > 0, "evGW needs at least one cycle");
    let solver =
        ContinuationSolver::new(provider, reference, windows, shift, options, quadrature)?;
    let active = [0, 1].map(|spin| windows[spin].active_orbitals());
    let mut current = reference.orbital_energies.clone();
    let mut seeds = [0, 1].map(|spin| current[spin][active[spin].clone()].to_vec());
    let mut satellites =
        [0, 1].map(|spin| SatelliteScissor::new(windows[spin].active_orbital_count()));
    let mut scissor_engaged = false;
    let mut diis = Diis::new(evgw.diis_vectors.max(1));
    let mut history: Vec<EvGwIteration> = Vec::new();
    let mut screening: Option<GridScreening> = None;
    let edge = |spin: usize, orbital: usize| reference.orbital_energies[spin][orbital];
    let highest = edge(0, reference.occupied[0] - 1).max(edge(1, reference.occupied[1] - 1));
    let lowest = edge(0, reference.occupied[0]).min(edge(1, reference.occupied[1]));
    let middle = 0.5 * (highest + lowest);
    println!(
        "  evGW convergence is judged on the orbitals within {:.1} eV of the gap",
        CONVERGED_RANGE * 27.211_386_245_988
    );
    loop {
        let start = Instant::now();
        let iteration = history.len() + 1;
        // evGW0 keeps the screening of the first cycle.
        if screening.is_none() || !evgw.frozen_screening {
            screening = None;
            screening = Some(solver.screening(&current)?);
        }
        let screening = screening.as_ref().expect("the screening was just built");

        let mut satellite_count = 0;
        let mut updated = Vec::new();
        let mut errors = Vec::new();
        let mut solve = |spin: usize| -> Result<QuasiparticleEnergies> {
            let mut solved =
                solver.quasiparticles(spin, screening, &current[spin], Some(&seeds[spin]))?;
            if scissor_engaged {
                satellite_count += satellites[spin].apply(
                    &mut solved,
                    &reference.orbital_energies[spin][active[spin].clone()],
                    windows[spin].active_occupied_count(),
                    evgw.satellite_weight,
                );
            }
            seeds[spin] = solved.energies.clone();
            for (energy, orbital) in solved.energies.iter().zip(active[spin].clone()) {
                let judged = (edge(spin, orbital) - middle).abs() < CONVERGED_RANGE;
                updated.push(*energy);
                errors.push(if judged { energy - current[spin][orbital] } else { 0.0 });
            }
            Ok(solved)
        };
        let quasiparticle = [solve(0)?, solve(1)?];

        let max_change = errors.iter().fold(0.0_f64, |largest, error| largest.max(error.abs()));
        let (homo, lumo) = frontier(&quasiparticle, windows);
        let step = EvGwIteration {
            iteration,
            max_change,
            homo,
            lumo,
            rpa_correlation_energy: screening.correlation_energy,
            satellites: satellite_count,
        };
        step.print_progress(
            if evgw.frozen_screening { "evGW0 (imaginary axis)" } else { "evGW (imaginary axis)" },
            "max|dE_QP|",
            evgw.max_iterations,
            evgw.convergence,
            start.elapsed().as_secs_f64(),
        );
        history.push(step);
        let converged = max_change <= evgw.convergence;
        if converged || iteration == evgw.max_iterations {
            return Ok(ContinuedEvGwResult { quasiparticle, converged, history });
        }
        if !scissor_engaged && evgw.satellite_weight > 0.0 && stalled(&history) {
            scissor_engaged = true;
            diis.clear();
            super::evgw::announce_satellite_scissor(iteration, evgw.satellite_weight);
        }

        // Both spins are one fixed-point problem, so they share the DIIS.
        let next = if evgw.diis_vectors > 1 {
            diis.push(updated.clone(), errors);
            diis.extrapolate().unwrap_or(updated)
        } else {
            updated
        };
        let (alpha, beta) = next.split_at(active[0].len());
        current[0][active[0].clone()].copy_from_slice(alpha);
        current[1][active[1].clone()].copy_from_slice(beta);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pade_reproduces_a_rational_function() {
        let f = |z: Complex| {
            let a = Complex::new(0.3, 0.0).over(z.minus(Complex::new(1.2, 0.0)));
            a.plus(Complex::new(0.7, 0.0).over(z.plus(Complex::new(0.8, 0.0))))
        };
        let nodes: Vec<Complex> = (1..7).map(|k| Complex::new(0.0, 0.2 * k as f64)).collect();
        let fit = Pade::new(nodes.clone(), nodes.iter().map(|z| f(*z)).collect());
        for x in [-0.3, 0.1, 0.5] {
            let z = Complex::new(x, 0.0);
            assert!((fit.value(z).re - f(z).re).abs() < 1e-8);
        }
    }
}
