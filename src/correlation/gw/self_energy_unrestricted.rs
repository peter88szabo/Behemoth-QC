//! The correlation self-energy of one spin channel of an open-shell reference.
//!
//! ```text
//! Sig_c^s(p,w) = sum_{i in s, m} rho^s(p,i,m)^2 / (w - eps_i^s + Om_m)
//!              + sum_{a in s, m} rho^s(p,a,m)^2 / (w - eps_a^s - Om_m)
//! ```
//!
//! Identical to the restricted expression with the factor of two removed: the
//! two was the sum over the spin of the intermediate state, and that sum is
//! now inside `rho`, which spans every excitation of both channels. The
//! summed-over orbital `i` or `a`, by contrast, belongs to the *same* spin as
//! `p`, because `G` is diagonal in spin.
//!
//! # One channel at a time, on purpose
//!
//! This implements [`FrequencyDependentSelfEnergy`] for a single spin, so the
//! quasiparticle solvers -- linearised, Newton and the MolGW-style spectral
//! scan -- work on an open-shell reference without a line changing. Solving
//! the two channels is then two calls, not a new solver.

use anyhow::{ensure, Result};
use ndarray::Array3;
use rayon::prelude::*;

use super::orbital_window::OrbitalWindow;
use super::self_energy::{
    amplitude_scale, ensure_finite, FrequencyDependentSelfEnergy, SelfEnergyDiagonal,
};

/// The spectral self-energy of one spin channel.
pub struct UnrestrictedSpectralSelfEnergy<'a> {
    spin: usize,
    orbital_energies: &'a [f64],
    /// The quasiparticle equation's inhomogeneity, held apart from the poles
    /// of `G`; see [`super::self_energy::SpectralSelfEnergy`] for why
    /// eigenvalue self-consistency needs the two separated.
    base_energies: &'a [f64],
    window: &'a OrbitalWindow,
    excitations: &'a [f64],
    density: &'a Array3<f64>,
    broadening: f64,
    /// Amplitudes at or below this are numerical zeros; see
    /// [`super::self_energy::AMPLITUDE_FLOOR`]. The open-shell screening is
    /// where this matters most, because its dark `(aa - bb)` states sit
    /// exactly on the denominators they would otherwise divide by zero.
    amplitude_floor: f64,
}

impl<'a> UnrestrictedSpectralSelfEnergy<'a> {
    pub fn new(
        spin: usize,
        orbital_energies: &'a [f64],
        window: &'a OrbitalWindow,
        excitations: &'a [f64],
        density: &'a Array3<f64>,
        broadening: f64,
    ) -> Result<Self> {
        ensure!(spin < 2, "an open-shell self-energy has two spin channels");
        ensure!(
            orbital_energies.len() == window.total_orbitals(),
            "spin channel {spin} was given {} orbital energies for {} orbitals",
            orbital_energies.len(),
            window.total_orbitals()
        );
        let orbitals = window.active_orbital_count();
        ensure!(
            density.dim() == (orbitals, orbitals, excitations.len()),
            "the excitation density of spin {spin} is {:?} but this window and spectrum need {:?}",
            density.dim(),
            (orbitals, orbitals, excitations.len())
        );
        ensure!(
            broadening >= 0.0,
            "the self-energy broadening must not be negative, got {broadening}"
        );
        Ok(Self {
            spin,
            orbital_energies,
            base_energies: orbital_energies,
            window,
            excitations,
            density,
            broadening,
            amplitude_floor: amplitude_scale(density),
        })
    }

    /// [`Self::new`] with the quasiparticle equation's base held separately
    /// from the poles of `G`, which is what eigenvalue self-consistency needs.
    #[allow(clippy::too_many_arguments)]
    pub fn with_base_energies(
        spin: usize,
        orbital_energies: &'a [f64],
        base_energies: &'a [f64],
        window: &'a OrbitalWindow,
        excitations: &'a [f64],
        density: &'a Array3<f64>,
        broadening: f64,
    ) -> Result<Self> {
        ensure!(
            base_energies.len() == orbital_energies.len(),
            "the spin-{spin} self-energy was given {} base energies against {} orbital energies",
            base_energies.len(),
            orbital_energies.len()
        );
        let mut built =
            Self::new(spin, orbital_energies, window, excitations, density, broadening)?;
        built.base_energies = base_energies;
        Ok(built)
    }

    fn energy(&self, local: usize) -> f64 {
        self.orbital_energies[self.window.active_orbitals().start + local]
    }

    fn occupied(&self) -> usize {
        self.window.active_occupied_count()
    }

    /// The self-energy and renormalisation on the mean-field energies.
    pub fn diagonal(&self) -> Result<SelfEnergyDiagonal> {
        let orbitals = self.window.active_orbital_count();
        let evaluated: Vec<(f64, f64)> = (0..orbitals)
            .into_par_iter()
            .map(|orbital| {
                let frequency = self.energy(orbital);
                (
                    self.correlation(orbital, frequency),
                    self.correlation_derivative(orbital, frequency),
                )
            })
            .collect();

        let correlation: Vec<f64> = evaluated.iter().map(|(value, _)| *value).collect();
        ensure_finite(&correlation, "correlation self-energy")?;
        let renormalisation: Vec<f64> = evaluated
            .iter()
            .map(|(_, derivative)| 1.0 / (1.0 - derivative))
            .collect();
        ensure_finite(&renormalisation, "renormalisation factor")?;

        let galitskii_migdal = self.galitskii_migdal_energy();
        ensure!(
            galitskii_migdal.is_finite(),
            "the Galitskii-Migdal correlation energy of spin {} came out as {galitskii_migdal}",
            self.spin
        );
        Ok(SelfEnergyDiagonal {
            correlation,
            renormalisation,
            galitskii_migdal,
        })
    }

    /// This channel's share of the Galitskii-Migdal correlation energy.
    ///
    /// The restricted expression carries four; here it is one, and the two
    /// channels are summed by the caller.
    pub fn galitskii_migdal_energy(&self) -> f64 {
        let occupied = self.occupied();
        let orbitals = self.window.active_orbital_count();
        let eta_squared = self.broadening * self.broadening;
        -self
            .excitations
            .par_iter()
            .enumerate()
            .map(|(m, excitation)| {
                let mut partial = 0.0;
                for a in occupied..orbitals {
                    let energy_a = self.energy(a);
                    for i in 0..occupied {
                        let gap = energy_a - self.energy(i) + excitation;
                        let denominator = gap * gap + eta_squared;
                        let amplitude = self.density[(a, i, m)];
                        if denominator == 0.0 {
                            if amplitude.abs() > self.amplitude_floor {
                                return f64::NAN;
                            }
                            continue;
                        }
                        partial += amplitude * amplitude * gap / denominator;
                    }
                }
                partial
            })
            .sum::<f64>()
    }
}

impl FrequencyDependentSelfEnergy for UnrestrictedSpectralSelfEnergy<'_> {
    fn correlation(&self, orbital: usize, frequency: f64) -> f64 {
        let occupied = self.occupied();
        let orbitals = self.window.active_orbital_count();
        let eta_squared = self.broadening * self.broadening;
        let mut sigma = 0.0;
        for q in 0..orbitals {
            let sign = if q < occupied { 1.0 } else { -1.0 };
            let energy_q = self.energy(q);
            for (m, excitation) in self.excitations.iter().enumerate() {
                let gap = frequency - energy_q + sign * excitation;
                let denominator = gap * gap + eta_squared;
                let amplitude = self.density[(orbital, q, m)];
                if denominator == 0.0 {
                    if amplitude.abs() > self.amplitude_floor {
                        return f64::NAN;
                    }
                    continue;
                }
                sigma += amplitude * amplitude * gap / denominator;
            }
        }
        sigma
    }

    fn correlation_derivative(&self, orbital: usize, frequency: f64) -> f64 {
        let occupied = self.occupied();
        let orbitals = self.window.active_orbital_count();
        let eta_squared = self.broadening * self.broadening;
        let mut derivative = 0.0;
        for q in 0..orbitals {
            let sign = if q < occupied { 1.0 } else { -1.0 };
            let energy_q = self.energy(q);
            for (m, excitation) in self.excitations.iter().enumerate() {
                let gap = frequency - energy_q + sign * excitation;
                let denominator = gap * gap + eta_squared;
                let amplitude = self.density[(orbital, q, m)];
                if denominator == 0.0 {
                    if amplitude.abs() > self.amplitude_floor {
                        return f64::NAN;
                    }
                    continue;
                }
                derivative -= amplitude * amplitude * (gap * gap - eta_squared)
                    / (denominator * denominator);
            }
        }
        derivative
    }

    fn mean_field_energy(&self, orbital: usize) -> f64 {
        self.base_energies[self.window.active_orbitals().start + orbital]
    }

    fn orbitals(&self) -> usize {
        self.window.active_orbital_count()
    }
}
