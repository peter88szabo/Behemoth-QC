//! The GW correlation self-energy, as a sum over the screening's poles.
//!
//! ```text
//! Sig_c(p,w) = sum_{i,m} 2 rho(p,i,m)^2 / (w - eps_i + Om_m)
//!            + sum_{a,m} 2 rho(p,a,m)^2 / (w - eps_a - Om_m)
//! ```
//!
//! with each denominator regularised by an imaginary broadening `eta`, so that
//! what is actually evaluated is `eps / (eps^2 + eta^2)` -- the real part of
//! `1/(eps + i eta)`.
//!
//! # The trait, and why it is not an abstraction for its own sake
//!
//! Everything downstream of this file -- the quasiparticle equation, the
//! renormalisation factor, the eventual self-consistency -- needs only two
//! numbers per orbital and frequency: `Sig_c(p,w)` and `dSig_c/dw`. It does
//! **not** need to know that they came from a spectral sum.
//!
//! Stage 2 replaces the spectral sum with a contour-deformation quadrature
//! that never forms `rho` or `Om` at all. If the quasiparticle solver reached
//! into a pole list, that replacement would mean rewriting it. Behind
//! [`FrequencyDependentSelfEnergy`] it means adding one file.
//!
//! # Broadening
//!
//! `eta` defaults to zero, matching QuAcK, which is exact when no pole sits at
//! the evaluation frequency and produces a non-finite result when one does.
//! That case is detected and reported rather than returned: a NaN quasiparticle
//! energy that survives into a spectrum is far worse than a refusal naming the
//! orbital.

use anyhow::{bail, ensure, Result};
use ndarray::Array3;
use rayon::prelude::*;

use super::orbital_window::OrbitalWindow;

/// QuAcK's default: no broadening at all.
pub const DEFAULT_BROADENING: f64 = 0.0;

/// How each pole term `2 rho^2 f(D)`, `D = w - eps_q +- Om_m`, of the diagonal
/// self-energy is regularised.
///
/// The unregularised `f(D) = 1/D` makes every quasiparticle root jump branch
/// when a pole of `Sig_c` crosses it (an intruder state). The SRG form leaves
/// `f` within an exponentially small correction of `1/D` away from the pole
/// and sends it smoothly to zero at the pole, so `Sig_c(p, w)` and every
/// quasiparticle energy become smooth functions of the nuclear geometry.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum SelfEnergyRegularisation {
    /// `f(D) = D / (D^2 + eta^2)` with the G0W0 broadening `eta` (0 by
    /// default: no regularisation).
    #[default]
    None,
    /// The similarity-renormalisation-group form of Marie and Loos (JCTC 19,
    /// 3943, 2023), QuAcK's `RGW_SRG_Re_SigC`:
    ///
    /// ```text
    /// f(D) = (1 - exp(-2 s D^2)) / D
    /// ```
    ///
    /// The correction to `1/D` is `exp(-2 s D^2)/D`, exponentially small once
    /// `|D| >> 1/sqrt(2 s)` (0.86 eV for QuAcK's `s = 500`). QuAcK's Newton
    /// slope omits the derivative of the exponential; here `f'` is exact, which
    /// changes only the printed `Z`, not the root.
    Srg { flow: f64 },
}

impl SelfEnergyRegularisation {
    /// `f(D)`, `f'(D)`, `f''(D)`; `eta` is the G0W0 broadening, used only by
    /// [`Self::None`].
    #[inline]
    pub fn propagator(&self, gap: f64, eta: f64) -> (f64, f64, f64) {
        match *self {
            Self::None => broadened_propagator(gap, eta * eta),
            Self::Srg { flow } => srg_propagator(gap, 2.0 * flow),
        }
    }

    /// Whether `f` is finite everywhere (no pole can make it diverge).
    pub fn is_regular(&self, eta: f64) -> bool {
        match *self {
            Self::None => eta > 0.0,
            Self::Srg { .. } => true,
        }
    }

    /// Rejects a non-positive flow.
    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::None => Ok(()),
            Self::Srg { flow } => {
                ensure!(flow > 0.0 && flow.is_finite(), "the SRG flow parameter must be positive, got {flow}");
                Ok(())
            }
        }
    }
}

/// `g/(g^2+eta^2)` and its first two derivatives.
#[inline]
fn broadened_propagator(gap: f64, eta_squared: f64) -> (f64, f64, f64) {
    let denominator = gap * gap + eta_squared;
    let value = gap / denominator;
    let first = (eta_squared - gap * gap) / (denominator * denominator);
    let second = 2.0 * gap * (gap * gap - 3.0 * eta_squared) / (denominator * denominator * denominator);
    (value, first, second)
}

/// `(1 - e^{-a g^2})/g` (`a = 2 s`) and its first two derivatives.
///
/// The closed forms cancel catastrophically near `g = 0` (the second
/// derivative is a difference of `1/g` terms), so below `a g^2 = 0.5` the
/// Taylor series `f = sum_k (-1)^{k+1} a^k g^{2k-1} / k!` is summed instead.
#[inline]
fn srg_propagator(gap: f64, a: f64) -> (f64, f64, f64) {
    let y = a * gap * gap;
    if y < 0.5 {
        // f = sum_k c_k g^{2k-1}, c_k = (-1)^{k+1} a^k / k!;  y < 0.5 makes
        // 18 terms exact to round-off.
        let g2 = gap * gap;
        let (mut value, mut first, mut second) = (0.0, 0.0, 0.0);
        let mut t = a; // c_k g^{2k-2}, k = 1
        let mut r = -0.5 * a * a; // c_k g^{2k-4}, k = 2
        for k in 1..=18 {
            let kf = k as f64;
            value += t * gap;
            first += t * (2.0 * kf - 1.0);
            t *= -a * g2 / (kf + 1.0);
            if k >= 2 {
                second += r * (2.0 * kf - 1.0) * (2.0 * kf - 2.0) * gap;
                r *= -a * g2 / (kf + 1.0);
            }
        }
        return (value, first, second);
    }
    let decay = (-y).exp();
    let one_minus = -(-y).exp_m1();
    let value = one_minus / gap;
    let first = 2.0 * a * decay - one_minus / (gap * gap);
    let second = -4.0 * a * a * gap * decay - 2.0 * a * decay / gap + 2.0 * one_minus / (gap * gap * gap);
    (value, first, second)
}

/// Relative size below which an excitation amplitude counts as zero.
///
/// A pole of `Sig_c` can land exactly on an evaluation frequency, and whether
/// that is a divergence or nothing at all depends on whether the amplitude
/// sitting on it vanishes. Analytically it often does exactly: the open-shell
/// screening contains dark `(aa - bb)` states whose two contributions to `rho`
/// cancel identically for a closed-shell determinant, and whose excitation
/// energies are precisely the orbital-energy differences that make the
/// denominator vanish.
///
/// Numerically that cancellation leaves round-off, not zero, so an exact
/// `!= 0.0` test reports a divergence where there is none. The comparison is
/// therefore made relative to the largest amplitude in the problem: below this
/// fraction of it, an amplitude carries no physics and cannot make a finite
/// contribution through any denominator.
pub(super) const AMPLITUDE_FLOOR: f64 = 1.0e-10;

/// The largest amplitude in an excitation density, used to scale the floor.
pub(super) fn amplitude_scale(density: &Array3<f64>) -> f64 {
    density
        .iter()
        .fold(0.0f64, |largest, value| largest.max(value.abs()))
        * AMPLITUDE_FLOOR
}


/// Supplies a diagonal correlation self-energy at an arbitrary frequency.
///
/// Implemented here by the spectral sum; in Stage 2 by contour deformation.
pub trait FrequencyDependentSelfEnergy {
    /// `Sig_c(p, w)` for the active orbital `p`, counted from the bottom of
    /// the active window.
    fn correlation(&self, orbital: usize, frequency: f64) -> f64;

    /// `dSig_c/dw` at the same point.
    fn correlation_derivative(&self, orbital: usize, frequency: f64) -> f64;

    /// The mean-field energy of an active orbital, which the quasiparticle
    /// equation needs as its starting point and its inhomogeneity.
    fn mean_field_energy(&self, orbital: usize) -> f64;

    /// How many active orbitals receive a quasiparticle energy.
    fn orbitals(&self) -> usize;
}

/// The spectral (Stage 1) self-energy.
pub struct SpectralSelfEnergy<'a> {
    orbital_energies: &'a [f64],
    /// The energies the quasiparticle equation uses as its inhomogeneity.
    ///
    /// # Why this is not always `orbital_energies`
    ///
    /// One-shot GW evaluates everything on the same mean-field spectrum, so
    /// the two coincide and [`Self::new`] points them at one array.
    /// Eigenvalue-self-consistent GW does not: it solves
    ///
    /// ```text
    /// e_p^QP = e_p^ref + Sig_c(p, e_p^QP; e^old, W[e^old])
    /// ```
    ///
    /// where the **poles** of `G` move with the iteration while the base
    /// `e_p^ref` stays at the reference. Collapsing the two would iterate the
    /// inhomogeneity as well, which converges to something else entirely --
    /// each cycle would add the self-energy on top of the previous cycle's
    /// answer rather than replacing it.
    base_energies: &'a [f64],
    window: &'a OrbitalWindow,
    excitations: &'a [f64],
    density: &'a Array3<f64>,
    broadening: f64,
    /// The pole-term kernel; [`SelfEnergyRegularisation::None`] is the
    /// broadened `1/D` above.
    regularisation: SelfEnergyRegularisation,
    /// Amplitudes at or below this are numerical zeros; see
    /// [`AMPLITUDE_FLOOR`].
    amplitude_floor: f64,
}

/// The self-energy evaluated on the mean-field orbital energies.
#[derive(Clone, Debug)]
pub struct SelfEnergyDiagonal {
    /// `Sig_c(p)` at `w = eps_p`, one per active orbital.
    pub correlation: Vec<f64>,
    /// `Z(p) = 1 / (1 - dSig_c/dw)`, the linearisation weight.
    ///
    /// Bounded in `(0,1]` for the unbroadened self-energy, where
    /// `dSig_c/dw = -sum 2 rho^2 / eps^2` is negative term by term. A non-zero
    /// broadening can lift it **above one**: within `eta` of a pole the factor
    /// `(eps^2 - eta^2)` changes sign. That is an artefact of the Lorentzian
    /// regularisation rather than a spectral weight, and it is one reason to
    /// prefer `eta = 0` unless a pole actually forces otherwise.
    pub renormalisation: Vec<f64>,
    /// The Galitskii-Migdal correlation energy.
    pub galitskii_migdal: f64,
}

impl<'a> SpectralSelfEnergy<'a> {
    pub fn new(
        orbital_energies: &'a [f64],
        window: &'a OrbitalWindow,
        excitations: &'a [f64],
        density: &'a Array3<f64>,
        broadening: f64,
    ) -> Result<Self> {
        ensure!(
            orbital_energies.len() == window.total_orbitals(),
            "the self-energy was given {} orbital energies for {} orbitals",
            orbital_energies.len(),
            window.total_orbitals()
        );
        let orbitals = window.active_orbital_count();
        ensure!(
            density.dim() == (orbitals, orbitals, excitations.len()),
            "the excitation density is {:?} but this window and spectrum need {:?}",
            density.dim(),
            (orbitals, orbitals, excitations.len())
        );
        ensure!(
            broadening >= 0.0,
            "the self-energy broadening must not be negative, got {broadening}"
        );
        Ok(Self {
            orbital_energies,
            base_energies: orbital_energies,
            window,
            excitations,
            density,
            broadening,
            regularisation: SelfEnergyRegularisation::None,
            amplitude_floor: amplitude_scale(density),
        })
    }

    /// The same self-energy with each pole term regularised by `regularisation`.
    pub fn with_regularisation(mut self, regularisation: SelfEnergyRegularisation) -> Result<Self> {
        regularisation.validate()?;
        self.regularisation = regularisation;
        Ok(self)
    }

    /// `Sig_c(p, w)` and `dSig_c/dw` with a regularised kernel (finite
    /// everywhere, so no pole test is needed).
    fn regularised(&self, orbital: usize, frequency: f64) -> (f64, f64) {
        let occupied = self.occupied();
        let orbitals = self.window.active_orbital_count();
        let (mut sigma, mut slope) = (0.0, 0.0);
        for q in 0..orbitals {
            let sign = if q < occupied { 1.0 } else { -1.0 };
            let energy_q = self.energy(q);
            for (m, excitation) in self.excitations.iter().enumerate() {
                let amplitude = self.density[(orbital, q, m)];
                let (f, f1, _) =
                    self.regularisation.propagator(frequency - energy_q + sign * excitation, self.broadening);
                sigma += 2.0 * amplitude * amplitude * f;
                slope += 2.0 * amplitude * amplitude * f1;
            }
        }
        (sigma, slope)
    }

    /// [`Self::new`] with the quasiparticle equation's base held separately
    /// from the poles of `G`, which is what eigenvalue self-consistency needs.
    pub fn with_base_energies(
        orbital_energies: &'a [f64],
        base_energies: &'a [f64],
        window: &'a OrbitalWindow,
        excitations: &'a [f64],
        density: &'a Array3<f64>,
        broadening: f64,
    ) -> Result<Self> {
        ensure!(
            base_energies.len() == orbital_energies.len(),
            "the self-energy was given {} base energies against {} orbital energies",
            base_energies.len(),
            orbital_energies.len()
        );
        let mut built = Self::new(orbital_energies, window, excitations, density, broadening)?;
        built.base_energies = base_energies;
        Ok(built)
    }

    /// Active orbital `local` in the full orbital list.
    fn energy(&self, local: usize) -> f64 {
        self.orbital_energies[self.window.active_orbitals().start + local]
    }

    /// Where the occupied block ends and the virtual block begins, in local
    /// indices.
    fn occupied(&self) -> usize {
        self.window.active_occupied_count()
    }

    /// Evaluates the self-energy and its derivative on the mean-field
    /// energies, which is where the linearised quasiparticle equation sits.
    ///
    /// Parallel over orbitals rather than over poles: the quasiparticle solver
    /// calls the pointwise form one orbital at a time, so keeping the
    /// parallelism at this level means the two paths never nest.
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
            "the Galitskii-Migdal correlation energy came out as {galitskii_migdal}; a screening              pole coincides with a particle-hole gap, so the self-energy needs a non-zero              broadening"
        );
        Ok(SelfEnergyDiagonal {
            correlation,
            renormalisation,
            galitskii_migdal,
        })
    }

    /// The Galitskii-Migdal correlation energy.
    ///
    /// Note the factor of four rather than two: this is a sum over both spin
    /// orientations of a closed shell, where the self-energy above carries one.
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
                        partial += 4.0 * amplitude * amplitude * gap / denominator;
                    }
                }
                partial
            })
            .sum::<f64>()
    }
}

impl FrequencyDependentSelfEnergy for SpectralSelfEnergy<'_> {
    fn correlation(&self, orbital: usize, frequency: f64) -> f64 {
        if self.regularisation != SelfEnergyRegularisation::None {
            return self.regularised(orbital, frequency).0;
        }
        let occupied = self.occupied();
        let orbitals = self.window.active_orbital_count();
        let eta_squared = self.broadening * self.broadening;
        let mut sigma = 0.0;
        // The two branches differ only in the sign of `Om`: an occupied pole
        // lies below the frequency, a virtual one above.
        for q in 0..orbitals {
            let sign = if q < occupied { 1.0 } else { -1.0 };
            let energy_q = self.energy(q);
            for (m, excitation) in self.excitations.iter().enumerate() {
                let gap = frequency - energy_q + sign * excitation;
                let denominator = gap * gap + eta_squared;
                let amplitude = self.density[(orbital, q, m)];
                if denominator == 0.0 {
                    // A pole exactly at the evaluation frequency. With no
                    // amplitude on it there is nothing to diverge -- `0/0`
                    // would otherwise turn a perfectly well-defined zero
                    // coupling into a NaN. With amplitude, the divergence is
                    // real and must survive to `ensure_finite`.
                    if amplitude.abs() > self.amplitude_floor {
                        return f64::NAN;
                    }
                    continue;
                }
                sigma += 2.0 * amplitude * amplitude * gap / denominator;
            }
        }
        sigma
    }

    fn correlation_derivative(&self, orbital: usize, frequency: f64) -> f64 {
        if self.regularisation != SelfEnergyRegularisation::None {
            return self.regularised(orbital, frequency).1;
        }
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
                derivative -= 2.0 * amplitude * amplitude * (gap * gap - eta_squared)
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

/// Helper kept out of the hot loops: names the offending orbital.
pub(super) fn ensure_finite(values: &[f64], what: &str) -> Result<()> {
    for (orbital, value) in values.iter().enumerate() {
        if !value.is_finite() {
            bail!(
                "the {what} of active orbital {orbital} came out as {value}, which means a \
                 screening pole sits exactly at the evaluation frequency; give the self-energy \
                 a non-zero broadening to move off it"
            );
        }
    }
    ensure!(!values.is_empty(), "the {what} covers no orbitals");
    Ok(())
}

/// `Ec^GM` from the occupied-virtual block of the excitation density alone.
///
/// ```text
/// Ec^GM = -factor sum_{i,a,m} rho(i,a,m)^2 (eps_a - eps_i + Om_m)
///                             / [ (eps_a - eps_i + Om_m)^2 + eta^2 ]
/// ```
///
/// `factor` is four for a closed shell and one per spin channel otherwise --
/// the same convention the diagonal self-energy uses.
///
/// Separate from [`SpectralSelfEnergy::galitskii_migdal_energy`] because that
/// one takes the full `rho(p,q,m)`, which a total energy never needs. Building
/// the full density for this sum costs an integral transform and a stored
/// array that are each an order of magnitude larger than the block actually
/// read.
pub fn galitskii_migdal_from_occupied_virtual(
    density: &Array3<f64>,
    excitations: &[f64],
    orbital_energies: &[f64],
    window: &OrbitalWindow,
    broadening: f64,
    factor: f64,
) -> Result<f64> {
    galitskii_migdal_sum(
        density,
        excitations,
        orbital_energies,
        window,
        broadening,
        factor,
        |_| true,
    )
}

/// How much of [`galitskii_migdal_from_occupied_virtual`] came from screening
/// poles at negative frequency.
///
/// # Why this is worth knowing separately
///
/// A negative `Om_m` means the screening's response problem had a root below
/// zero, so `W` has a pole on the wrong side of the real axis and the
/// interaction is not a physical screened interaction. That does not
/// necessarily spoil the energy: a triplet-like root of an *unrestricted*
/// spin-conserved manifold has opposite-sign alpha and beta amplitudes, so its
/// excitation density cancels between spins and it contributes exactly zero.
/// Warning on the eigenvalue alone would therefore cry wolf on every
/// open-shell run. Warning on this quantity does not: it is zero precisely
/// when the bad pole is harmless.
pub fn galitskii_migdal_negative_pole_contribution(
    density: &Array3<f64>,
    excitations: &[f64],
    orbital_energies: &[f64],
    window: &OrbitalWindow,
    broadening: f64,
    factor: f64,
) -> Result<f64> {
    galitskii_migdal_sum(
        density,
        excitations,
        orbital_energies,
        window,
        broadening,
        factor,
        |excitation| excitation < 0.0,
    )
}

/// The shared sum, over whichever screening roots `include` accepts.
fn galitskii_migdal_sum(
    density: &Array3<f64>,
    excitations: &[f64],
    orbital_energies: &[f64],
    window: &OrbitalWindow,
    broadening: f64,
    factor: f64,
    include: impl Fn(f64) -> bool + Sync,
) -> Result<f64> {
    let occupied = window.active_occupied_count();
    let virtuals = window.active_virtual_count();
    ensure!(
        density.dim() == (occupied, virtuals, excitations.len()),
        "the occupied-virtual excitation density is {:?} but this window and spectrum need {:?}",
        density.dim(),
        (occupied, virtuals, excitations.len())
    );
    let start = window.active_orbitals().start;
    let eta_squared = broadening * broadening;
    let floor = amplitude_scale(density);

    let total: f64 = excitations
        .par_iter()
        .enumerate()
        .map(|(m, excitation)| {
            if !include(*excitation) {
                return 0.0;
            }
            let mut partial = 0.0;
            for i in 0..occupied {
                let occupied_energy = orbital_energies[start + i];
                for a in 0..virtuals {
                    let gap =
                        orbital_energies[start + occupied + a] - occupied_energy + excitation;
                    let denominator = gap * gap + eta_squared;
                    let amplitude = density[(i, a, m)];
                    if denominator == 0.0 {
                        if amplitude.abs() > floor {
                            return f64::NAN;
                        }
                        continue;
                    }
                    partial += factor * amplitude * amplitude * gap / denominator;
                }
            }
            partial
        })
        .sum();
    Ok(-total)
}
