//! Settings for two-surface electric-dipole spectra and static Raman.
//! No external calculation or implicit job file is part of a library request.

use super::{Calculation, Method, Spin, SpinChannel, Task};
use crate::molecule::Molecule;
use anyhow::{ensure, Context, Result};

/// Level of vibrational analysis in an adiabatic calculation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum VibrationalAnalysis {
    /// Electronic absorption, minimum-to-minimum gap and emission.
    #[default]
    Off,
    /// Two projected Hessians and the harmonic 0-0 energy.
    ZeroPoint,
    /// The zero-point analysis plus absorption and fluorescence.
    Bands,
}

/// Stick spectra use the initial vibrational ground level. The independent
/// time-domain calculation uses Boltzmann populations within each initial well.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum BandSolver {
    #[default]
    Sticks,
    Correlation,
    Both,
}

/// Configuration for a selected ordinary TDDFT/TDA root. Supplied geometry
/// strings use the same ångström XYZ convention as `Calculation::xyz`.
/// The static Raman task requires only a ground-state reference.
#[derive(Clone, Debug)]
pub struct SpectroscopyOptions {
    pub vibrations: VibrationalAnalysis,
    pub optimize_ground: bool,
    pub optimize_excited: bool,
    pub excited_guess: Option<String>,
    /// Compare transition densities with the fixed initial reference.
    pub follow_overlap: bool,
    pub herzberg_teller: bool,
    pub static_raman: bool,
    pub solver: BandSolver,
    /// Maximum total occupation over all final modes, including zero.
    pub max_quanta: usize,
    /// Hard upper bound on the number of unpruned harmonic configurations.
    pub max_states: usize,
    pub laser_ev: Vec<f64>,
    pub hwhm_ev: Option<f64>,
    pub temperature_k: f64,
    pub gaussian_cm1: f64,
    pub half_span_cm1: Option<f64>,
    /// Central Cartesian difference step for excited curvature and optical slopes.
    pub step_bohr: f64,
    /// Opt in to centered differences of analytical forces and transition moments.
    /// The ground-state Hessian independently uses its own capability checks.
    pub numerical_response: bool,
    /// Mass-weighted mode step in atomic units for static Raman tensors.
    pub mode_step_au: f64,
    /// Symmetric static electric field step for the dipole response.
    pub field_au: f64,
}
impl Default for SpectroscopyOptions {
    fn default() -> Self {
        Self {
            vibrations: VibrationalAnalysis::Off,
            optimize_ground: true,
            optimize_excited: true,
            excited_guess: None,
            follow_overlap: true,
            herzberg_teller: false,
            static_raman: false,
            solver: BandSolver::Sticks,
            max_quanta: 6,
            max_states: 200_000,
            laser_ev: vec![],
            hwhm_ev: None,
            temperature_k: 0.,
            gaussian_cm1: 50.,
            half_span_cm1: None,
            step_bohr: 0.002,
            numerical_response: false,
            mode_step_au: 0.2,
            field_au: 1e-4,
        }
    }
}

impl Task {
    /// Distinguish two-surface requests from a single vertical spectrum.
    pub fn is_spectroscopy(self) -> bool {
        matches!(
            self,
            Self::Adiabatic | Self::Vibronic | Self::Raman | Self::ResonanceRaman
        )
    }
}

impl Calculation {
    /// The task keyword is a shorthand. The same combined job can be
    /// requested with `Adiabatic` and explicit vibrational controls.
    pub fn spectroscopy_options(&self) -> SpectroscopyOptions {
        let mut s = self.spectroscopy.clone().unwrap_or_default();
        match self.task {
            Task::Vibronic | Task::ResonanceRaman => s.vibrations = VibrationalAnalysis::Bands,
            Task::Raman => {
                s.static_raman = true;
                s.optimize_excited = false;
            }
            _ => {}
        }
        s
    }

    /// Check file-independent chemistry and resource constraints before
    /// paying for either minimum. A fixed endpoint is still tested for
    /// stationarity and real vibrational modes when its Hessian is built.
    pub(super) fn check_spectroscopy(&self, m: &Molecule) -> Result<()> {
        if !self.task.is_spectroscopy() {
            ensure!(
                self.spectroscopy.is_none(),
                "spectroscopy settings require a spectroscopy task"
            );
            return Ok(());
        }
        let s = self.spectroscopy_options();
        let static_only = self.task == Task::Raman;
        ensure!(
            m.natoms >= 2 && m.atom.iter().all(|a| !a.ghost),
            "spectroscopy requires at least two massive atoms and no ghosts"
        );
        ensure!(
            self.reference() == Spin::Restricted
                && self.multiplicity == 1
                && self.control.solvent.is_none(),
            "spectroscopy requires a closed-shell singlet ground reference in vacuum"
        );
        ensure!(
            self.control.relax.is_none(),
            "use the ground and excited geometry controls in @adiabatic"
        );
        if static_only {
            ensure!(
                self.excitations.is_none()
                    && matches!(self.method, Method::Dft(_) | Method::HartreeFock),
                "Raman requires a ground-state HF or Kohn-Sham method without a response keyword"
            );
            ensure!(
                s.vibrations == VibrationalAnalysis::Off && s.excited_guess.is_none(),
                "Raman uses only a ground-state structure"
            );
        } else {
            ensure!(
                matches!(self.method, Method::Dft(_)),
                "two-surface spectroscopy requires an ordinary Kohn-Sham functional"
            );
            let x = self
                .excitations
                .as_ref()
                .context("choose TDDFT or TDA for spectroscopy")?;
            ensure!(
                x.target.is_some()
                    && matches!(x.channel, SpinChannel::Singlet | SpinChannel::Triplet),
                "select one singlet or triplet root for two-surface spectroscopy"
            );
            // A restricted triplet has an energy surface and nuclear overlaps.
            // Electric dipole intensities and their nuclear derivatives vanish
            // between different spin manifolds in the spin-free Hamiltonian.
            if x.channel == SpinChannel::Triplet {
                ensure!(!s.herzberg_teller,
                    "spin-free triplets have no electric Herzberg-Teller intensity. Set herzberg_teller = off for Franck-Condon probabilities");
                ensure!(
                    self.task != Task::ResonanceRaman && s.laser_ev.is_empty() && !s.static_raman,
                    "Raman requires a singlet channel. Request ground-state Raman separately"
                );
                ensure!(s.solver == BandSolver::Sticks,
                    "use solver = sticks for spin-free triplet Franck-Condon probabilities. The thermal solver computes electric intensities");
            }
            ensure!(
                s.optimize_excited || s.excited_guess.is_some(),
                "excited = input requires excited_guess"
            );
            if let Some(text) = &s.excited_guess {
                self.excited_geometry(m, text)?;
            }
        }
        let band = s.vibrations == VibrationalAnalysis::Bands;
        let rr = !s.laser_ev.is_empty();
        ensure!(
            band || (!s.herzberg_teller && !rr && s.solver == BandSolver::Sticks),
            "optical bands require Vibronic, ResonanceRaman or vibrations = spectra"
        );
        ensure!(
            !s.static_raman || static_only || band,
            "static_raman requires a band calculation or Raman"
        );
        ensure!(
            self.task != Task::ResonanceRaman || rr,
            "ResonanceRaman requires laser_ev and hwhm_ev"
        );
        ensure!(
            rr == s.hwhm_ev.is_some(),
            "specify laser_ev and hwhm_ev together"
        );
        ensure!(s.solver!=BandSolver::Correlation||!rr,"resonance Raman requires the stick ladder, use solver = both for thermal profiles as well");
        ensure!(
            s.max_states > 0 && s.max_quanta < s.max_states,
            "max_states must exceed max_quanta"
        );
        if band && s.solver != BandSolver::Correlation {
            let xyz = m.xyz.as_flattened();
            let d = xyz.len()
                - if crate::molecule::detect_linear(xyz, 1e-6) {
                    5
                } else {
                    6
                };
            self.check_ladder(d, &s)?;
        }
        let positive = |x: f64| x.is_finite() && x > 0.;
        ensure!(
            s.laser_ev.iter().copied().all(positive) && s.hwhm_ev.is_none_or(positive),
            "laser energies and the homogeneous half-width must be positive in eV"
        );
        ensure!(
            positive(s.step_bohr) && positive(s.mode_step_au) && positive(s.field_au),
            "all displacement and field steps must be finite and positive"
        );
        ensure!(
            s.temperature_k.is_finite()
                && s.temperature_k >= 0.
                && positive(s.gaussian_cm1)
                && s.half_span_cm1.is_none_or(positive),
            "invalid vibrational temperature or correlation grid width"
        );
        ensure!(
            s.solver != BandSolver::Sticks || (s.temperature_k == 0. && s.half_span_cm1.is_none()),
            "finite temperature and a spectral window require solver = correlation or both"
        );
        Ok(())
    }

    /// Budget two sets of stick records, their occupation labels and the
    /// simultaneous recurrence. A linearity change during optimization may
    /// change the number of modes, so repeat the check at the minimum.
    pub(super) fn check_ladder(&self, d: usize, s: &SpectroscopyOptions) -> Result<()> {
        s.check_state_budget(d, self.control.memory_mb as u128)
    }

    /// Parse the second structure with the same basis map. Never assume
    /// that two XYZ files with equal atom counts have matching atom order.
    pub(super) fn excited_geometry(&self, m: &Molecule, text: &str) -> Result<Molecule> {
        let mut job = self.clone();
        job.task = Task::Gradient;
        job.spectroscopy = None;
        job.xyz = text.into();
        let guess = job.prepare().context("invalid excited-state XYZ")?;
        ensure!(
            m.natoms == guess.natoms
                && m.mass == guess.mass
                && m.atom
                    .iter()
                    .zip(&guess.atom)
                    .all(|(a, b)| a.element == b.element),
            "excited_guess must have identical atoms in the same order"
        );
        Ok(guess)
    }
}

impl SpectroscopyOptions {
    /// Bound both optical ladders before materializing any occupations.
    /// The archive reader and the electronic job share this check.
    pub(super) fn check_state_budget(&self, modes: usize, memory_mb: u128) -> Result<()> {
        let count =
            crate::normalmode::vibronic::state_count(modes, self.max_quanta, self.max_states)?;
        let per_line = std::mem::size_of::<super::SpectralLine>() as u128
            + self.max_quanta as u128 * std::mem::size_of::<usize>() as u128;
        let bytes = (count as u128) * (2 * per_line + 8);
        ensure!(
            bytes <= memory_mb * 1_048_576,
            "two stick ladders of {count} states could exceed {memory_mb} MiB. Reduce max_quanta or request only the correlation profile"
        );
        Ok(())
    }
}
