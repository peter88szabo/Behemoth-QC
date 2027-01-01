//! Absorption and emission spectra with vibronic structure, assembled from
//! the two optimised surfaces.
//!
//! Everything needed for this existed separately -- excited-state
//! optimisation, excited-state frequencies, Franck-Condon analysis, the
//! vibronic band shape -- and nothing joined them. This does the joining, and
//! the joining is where the quantities experiment actually reports live: the
//! 0-0 energy, the Stokes shift, and the band shapes on both sides.
//!
//! # The four energies, which are all different
//!
//! A single excited state has four energies that are routinely confused:
//!
//! ```text
//! vertical absorption   E_exc(R_gnd) - E_gnd(R_gnd)    what a TDDFT single point gives
//! vertical emission     E_exc(R_exc) - E_gnd(R_exc)    the fluorescence maximum
//! adiabatic             E_exc(R_exc) - E_gnd(R_gnd)    minimum to minimum
//! 0-0                   adiabatic + ZPE_exc - ZPE_gnd  what experiment reports
//! ```
//!
//! They are ordered `vertical emission < adiabatic < vertical absorption`, and
//! the 0-0 sits just below the adiabatic because excitation almost always
//! weakens bonds and so lowers the zero-point energy. A paper comparing a
//! computed *vertical* excitation against a measured 0-0 band is comparing two
//! different quantities, and the difference is a few tenths of an eV.
//!
//! # The Stokes shift needs two reorganisation energies, not one
//!
//! The separation between the absorption and emission maxima is
//!
//! ```text
//! Stokes shift = lambda_gnd + lambda_exc
//! ```
//!
//! where `lambda_gnd` is the relaxation of the *ground* state after vertical
//! emission and `lambda_exc` the relaxation of the *excited* state after
//! vertical absorption. The single-surface model in
//! [`crate::normalmode::vibronic::band_shape`] assumes the two surfaces share
//! their curvature, in which case the two are equal and the shift is
//! `2 lambda` -- which is where that factor of two comes from. Computing both
//! separately, as here, is what makes the assumption checkable rather than
//! hidden: [`VibronicSpectra::mirror_symmetry`] reports how far apart they are.
//!
//! # Which gradient goes with which modes
//!
//! The Franck-Condon displacement always projects the gradient of the *final*
//! state, evaluated at the *initial* state's geometry, onto the *initial*
//! state's normal modes. So the two sides use opposite pairings:
//!
//! | | modes | gradient |
//! |---|---|---|
//! | Absorption | ground state, at `R_gnd` | excited state, at `R_gnd` |
//! | Emission | excited state, at `R_exc` | ground state, at `R_exc` |
//!
//! Getting this backwards produces a plausible-looking spectrum with the wrong
//! vibrational structure, which is why the input type names each field by both
//! the state and the geometry rather than by "initial" and "final".

use anyhow::{ensure, Result};
use ndarray::Array2;

use crate::normalmode::vibronic::{
    franck_condon_activity, vibronic_band, BandKind, FranckCondonAnalysis, VibronicBand,
};

const HARTREE_TO_EV: f64 = 27.211_386_245_988;
const CM1_TO_AU: f64 = 4.556_335_252_913_159e-6;

/// How finely the vibronic bands are evaluated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BandOptions {
    /// Energy grid spacing in cm^-1. Should sit well below the smallest active
    /// vibrational frequency or the progressions blur together.
    pub resolution_cm1: f64,
    /// Quanta retained per mode. Needs to exceed the largest Huang-Rhys factor
    /// comfortably, since that is where the Poisson distribution peaks.
    pub maximum_quanta: usize,
}

impl Default for BandOptions {
    fn default() -> Self {
        Self {
            resolution_cm1: 10.0,
            maximum_quanta: 12,
        }
    }
}

/// Everything the assembly needs, named by state *and* geometry so the two
/// pairings cannot be swapped by accident.
pub struct SpectrumInput<'a> {
    /// Ground-state normal modes at the ground-state minimum, Cartesian
    /// columns normalised so `sum_i m_i L_ik^2 = 1`.
    pub ground_modes: &'a Array2<f64>,
    /// Their frequencies in cm^-1.
    pub ground_frequencies_cm1: &'a [f64],
    /// Which ground-state modes are genuine vibrations.
    pub ground_vibrations: &'a [usize],
    /// Excited-state normal modes at the excited-state minimum.
    pub excited_modes: &'a Array2<f64>,
    pub excited_frequencies_cm1: &'a [f64],
    pub excited_vibrations: &'a [usize],
    /// The **excited** state's Cartesian gradient at the **ground**
    /// geometry, flattened. Drives absorption.
    pub excited_gradient_at_ground: &'a [f64],
    /// The **ground** state's Cartesian gradient at the **excited**
    /// geometry, flattened. Drives emission.
    pub ground_gradient_at_excited: &'a [f64],
    pub masses_amu: &'a [f64],
    /// `E_exc(R_gnd) - E_gnd(R_gnd)`, hartree.
    pub vertical_absorption: f64,
    /// `E_exc(R_exc) - E_gnd(R_exc)`, hartree.
    pub vertical_emission: f64,
    /// `E_exc(R_exc) - E_gnd(R_gnd)`, hartree.
    pub adiabatic_energy: f64,
    /// Zero-point energies of the two surfaces in hartree, when frequencies
    /// were computed. `None` leaves the 0-0 energy unreported rather than
    /// guessed.
    pub ground_zero_point: Option<f64>,
    pub excited_zero_point: Option<f64>,
}

/// The assembled picture of one electronic transition.
pub struct VibronicSpectra {
    pub vertical_absorption: f64,
    pub vertical_emission: f64,
    pub adiabatic_energy: f64,
    /// `adiabatic + ZPE_exc - ZPE_gnd`, when both zero-point energies were
    /// supplied. This is the quantity experiment reports as the 0-0 band.
    pub zero_zero_energy: Option<f64>,
    /// Relaxation of the excited state after vertical absorption, hartree.
    ///
    /// Taken from the energies, `vertical absorption - adiabatic`, where it is
    /// exact: it is a difference of two points on one surface and needs no
    /// harmonic assumption at all.
    pub excited_reorganisation: f64,
    /// Relaxation of the ground state after vertical emission, hartree:
    /// `adiabatic - vertical emission`, exact for the same reason.
    pub ground_reorganisation: f64,
    /// The same two quantities as the Franck-Condon analyses reconstruct them,
    /// by projecting a gradient onto a mode set.
    ///
    /// These carry the **vertical-gradient** approximation: projecting the
    /// final state's gradient onto the initial state's modes implicitly gives
    /// the final surface the initial surface's curvature. Where the two
    /// surfaces really do have similar force constants the harmonic and exact
    /// values agree; where they do not, the harmonic one is wrong by the ratio
    /// of the curvatures, and that is worth seeing rather than hiding.
    ///
    /// [`VibronicSpectra::harmonic_discrepancy`] turns the comparison into one
    /// number.
    pub excited_reorganisation_harmonic: f64,
    pub ground_reorganisation_harmonic: f64,
    /// `vertical_absorption - vertical_emission`, hartree.
    pub stokes_shift: f64,
    pub absorption: VibronicBand,
    pub emission: VibronicBand,
    /// The Franck-Condon analysis behind each band, for per-mode inspection.
    pub absorption_activity: FranckCondonAnalysis,
    pub emission_activity: FranckCondonAnalysis,
}

impl VibronicSpectra {
    /// The Stokes shift in electron-volts.
    pub fn stokes_shift_ev(&self) -> f64 {
        self.stokes_shift * HARTREE_TO_EV
    }

    /// The Stokes shift in cm^-1, which is how it is usually tabulated.
    pub fn stokes_shift_cm1(&self) -> f64 {
        self.stokes_shift / CM1_TO_AU
    }

    /// How equal the two reorganisation energies are, as
    /// `|lambda_exc - lambda_gnd| / (lambda_exc + lambda_gnd)`.
    ///
    /// Zero means the two surfaces have the same curvature along the displaced
    /// modes, which is exactly the condition for absorption and emission to be
    /// mirror images and for the single-surface `Stokes = 2 lambda` shortcut to
    /// hold. Values approaching one mean the excited surface is shaped quite
    /// differently and a mirror-image analysis of this transition would
    /// mislead.
    pub fn mirror_symmetry(&self) -> f64 {
        let total = self.excited_reorganisation + self.ground_reorganisation;
        if total <= 0.0 {
            return 0.0;
        }
        (self.excited_reorganisation - self.ground_reorganisation).abs() / total
    }

    /// The sum of the two reorganisation energies, which equals the Stokes
    /// shift identically now that both come from the energies.
    pub fn reorganisation_sum(&self) -> f64 {
        self.excited_reorganisation + self.ground_reorganisation
    }

    /// How far the harmonic reconstruction of the reorganisation energies
    /// falls from the exact ones, as a fraction of their sum.
    ///
    /// This is the vertical-gradient approximation's own error, measured
    /// rather than assumed. Small means the two surfaces have similar
    /// curvature along the displaced modes and the vibronic band shapes --
    /// which *are* built harmonically -- can be trusted. Large means the band
    /// shapes inherit that error even though the energies above do not.
    pub fn harmonic_discrepancy(&self) -> f64 {
        let exact = self.reorganisation_sum();
        if exact <= 0.0 {
            return 0.0;
        }
        let harmonic = self.excited_reorganisation_harmonic + self.ground_reorganisation_harmonic;
        (harmonic - exact).abs() / exact
    }

    /// Absorption and emission maxima in nanometres, the form a spectroscopist
    /// reads.
    pub fn maxima_nanometres(&self) -> (Option<f64>, Option<f64>) {
        let to_nm = |energy: f64| {
            let ev = energy * HARTREE_TO_EV;
            if ev > 0.0 {
                Some(1239.841_984_332_002_6 / ev)
            } else {
                None
            }
        };
        (
            self.absorption.maximum().and_then(to_nm),
            self.emission.maximum().and_then(to_nm),
        )
    }
}

/// Assembles both vibronic bands and the energies that go with them.
///
/// Pure arithmetic over quantities already computed, so it can be exercised
/// without any electronic structure at all -- which is what its tests do.
pub fn vibronic_spectra(input: &SpectrumInput<'_>, options: BandOptions) -> Result<VibronicSpectra> {
    ensure!(
        input.vertical_absorption > 0.0 && input.vertical_emission > 0.0,
        "both vertical energies must be positive; emission below zero means the excited surface \
         has fallen under the ground state, where this analysis does not apply"
    );
    ensure!(
        input.vertical_absorption >= input.adiabatic_energy,
        "the vertical absorption ({}) must not lie below the adiabatic energy ({}); the excited \
         geometry would then be higher than the Franck-Condon point",
        input.vertical_absorption,
        input.adiabatic_energy
    );
    ensure!(
        input.adiabatic_energy >= input.vertical_emission,
        "the adiabatic energy ({}) must not lie below the vertical emission ({})",
        input.adiabatic_energy,
        input.vertical_emission
    );

    // Absorption: ground-state modes, excited-state gradient, both at the
    // ground-state geometry.
    let absorption_activity = franck_condon_activity(
        input.ground_modes,
        input.ground_frequencies_cm1,
        input.excited_gradient_at_ground,
        input.masses_amu,
        input.ground_vibrations,
    )?;
    // Emission: excited-state modes, ground-state gradient, both at the
    // excited-state geometry.
    let emission_activity = franck_condon_activity(
        input.excited_modes,
        input.excited_frequencies_cm1,
        input.ground_gradient_at_excited,
        input.masses_amu,
        input.excited_vibrations,
    )?;

    // The exact reorganisation energies are differences of two points on one
    // surface, so they need no harmonic assumption. The harmonic
    // reconstructions come from the Franck-Condon analyses and are kept beside
    // them as the approximation's own error bar.
    let excited_reorganisation = input.vertical_absorption - input.adiabatic_energy;
    let ground_reorganisation = input.adiabatic_energy - input.vertical_emission;
    let excited_reorganisation_harmonic = absorption_activity.reorganisation_cm1 * CM1_TO_AU;
    let ground_reorganisation_harmonic = emission_activity.reorganisation_cm1 * CM1_TO_AU;

    let mut absorption = vibronic_band(
        &absorption_activity,
        input.vertical_absorption,
        BandKind::Absorption,
        options.resolution_cm1,
        options.maximum_quanta,
    )?;
    // This legacy displaced-oscillator model takes the vertical
    // absorption of a symmetric pair as its input for either band.
    // Use the physical vertical gaps and the *same* independently
    // computed origin on both sides after building each progression.
    let mut emission = vibronic_band(
        &emission_activity,
        input.adiabatic_energy + ground_reorganisation_harmonic,
        BandKind::Emission,
        options.resolution_cm1,
        options.maximum_quanta,
    )?;

    let zero_zero_energy = match (input.ground_zero_point, input.excited_zero_point) {
        (Some(ground), Some(excited)) => Some(input.adiabatic_energy + excited - ground),
        _ => None,
    };

    let origin = zero_zero_energy.unwrap_or(input.adiabatic_energy);
    ensure!(origin.is_finite() && origin > 0., "invalid vibronic origin");
    for (band, vertical) in [(&mut absorption, input.vertical_absorption), (&mut emission,input.vertical_emission)] {
        let shift = origin - band.zero_zero_energy;
        for (energy, _) in &mut band.profile {
            *energy += shift;
        }
        band.zero_zero_energy = origin;
        band.vertical_energy = vertical;
    }
    Ok(VibronicSpectra {
        vertical_absorption: input.vertical_absorption,
        vertical_emission: input.vertical_emission,
        adiabatic_energy: input.adiabatic_energy,
        zero_zero_energy,
        excited_reorganisation,
        ground_reorganisation,
        excited_reorganisation_harmonic,
        ground_reorganisation_harmonic,
        stokes_shift: input.vertical_absorption - input.vertical_emission,
        absorption,
        emission,
        absorption_activity,
        emission_activity,
    })
}

/// A compact report of the transition, in the units each quantity is usually
/// quoted in.
pub fn format_spectra(spectra: &VibronicSpectra) -> String {
    use std::fmt::Write;
    let mut text = String::new();
    let ev = |value: f64| value * HARTREE_TO_EV;
    let nm = |value: f64| {
        let e = ev(value);
        if e > 0.0 {
            format!("{:.1} nm", 1239.841_984_332_002_6 / e)
        } else {
            "-".to_string()
        }
    };

    let _ = writeln!(text, "Vibronic analysis of one electronic transition");
    let _ = writeln!(
        text,
        "  Vertical absorption : {:>10.4} eV   ({})",
        ev(spectra.vertical_absorption),
        nm(spectra.vertical_absorption)
    );
    let _ = writeln!(
        text,
        "  Vertical emission   : {:>10.4} eV   ({})",
        ev(spectra.vertical_emission),
        nm(spectra.vertical_emission)
    );
    let _ = writeln!(
        text,
        "  Adiabatic           : {:>10.4} eV",
        ev(spectra.adiabatic_energy)
    );
    match spectra.zero_zero_energy {
        Some(value) => {
            let _ = writeln!(
                text,
                "  0-0 energy          : {:>10.4} eV   (zero-point corrected; comparable with \
                 experiment)",
                ev(value)
            );
        }
        None => {
            let _ = writeln!(
                text,
                "  0-0 energy          :          -   (needs zero-point energies from both \
                 surfaces)"
            );
        }
    }
    let _ = writeln!(
        text,
        "  Stokes shift        : {:>10.4} eV   ({:.0} cm-1)",
        spectra.stokes_shift_ev(),
        spectra.stokes_shift_cm1()
    );
    let _ = writeln!(
        text,
        "  Reorganisation      : excited {:.4} eV, ground {:.4} eV, sum {:.4} eV",
        ev(spectra.excited_reorganisation),
        ev(spectra.ground_reorganisation),
        ev(spectra.reorganisation_sum())
    );
    let _ = writeln!(
        text,
        "  Mirror symmetry     : {:>10.3}   (0 = perfect mirror image)",
        spectra.mirror_symmetry()
    );
    let _ = writeln!(
        text,
        "  Harmonic error      : {:>10.3}   (vertical-gradient model vs the exact energies)",
        spectra.harmonic_discrepancy()
    );
    let (absorption_nm, emission_nm) = spectra.maxima_nanometres();
    let _ = writeln!(
        text,
        "  Band maxima         : absorption {}, emission {}",
        absorption_nm.map_or("-".to_string(), |v| format!("{v:.1} nm")),
        emission_nm.map_or("-".to_string(), |v| format!("{v:.1} nm"))
    );

    let _ = writeln!(text);
    let _ = writeln!(
        text,
        "  Most active emission modes (by Huang-Rhys factor)"
    );
    let mut modes: Vec<_> = spectra.emission_activity.modes.iter().collect();
    modes.sort_by(|a, b| b.huang_rhys.total_cmp(&a.huang_rhys));
    for mode in modes.iter().take(5) {
        let _ = writeln!(
            text,
            "    {:>8.1} cm-1   S = {:>8.4}   lambda = {:>8.1} cm-1",
            mode.frequency_cm1, mode.huang_rhys, mode.reorganisation_cm1
        );
    }
    text
}
