//! One-shot G0W0 from a restricted reference.
//!
//! Wires the four stages together:
//!
//! ```text
//! screening  ->  excitation density  ->  self-energy  ->  quasiparticle equation
//!    W(Om)            rho(p,q,m)          Sig_c(p,w)            e^QP
//! ```
//!
//! and nothing else. Every piece of physics lives in the file named after it;
//! what this file owns is the order, the plumbing, and the two refusals below.
//!
//! # `Sig_x - v_xc`, and why it is not optional
//!
//! A Hartree-Fock reference already carries the exact exchange self-energy in
//! its orbital energies, so `e^QP = eps + Sig_c`. A Kohn-Sham reference does
//! not: its orbital energies carry `v_xc` instead, and the difference has to be
//! put back.
//!
//! Getting this wrong moves every quasiparticle energy by several
//! electronvolts and produces a perfectly plausible-looking spectrum. QuAcK
//! never has to worry about it -- its GW references are all Hartree-Fock, and
//! `RG0W0.f90` contains no mention of `Vxc`. Behemoth's most useful starting
//! points are Kohn-Sham, so the shift is a required argument of an enum type
//! rather than a slice that could be left as zeros.

use std::time::Instant;

use anyhow::{bail, ensure, Result};
use ndarray::Array3;

use super::excitation_density::excitation_density_split;
use super::gw_timings::GwTimings;
use super::integrals::GwIntegrals;
use super::orbital_window::OrbitalWindow;
use super::orbital_windows::GwOrbitalWindows;
use super::quasiparticle::{
    no_static_shift, solve_quasiparticle_equation, QuasiparticleEnergies, QuasiparticleOptions,
};
use super::reference::{GwReference, GwSpin};
use super::screening::{direct_rpa_screening, ScreeningOptions};
use super::self_energy::{
    SelfEnergyDiagonal, SelfEnergyRegularisation, SpectralSelfEnergy, DEFAULT_BROADENING,
};

/// The `Sig_x - v_xc` correction a Kohn-Sham starting point needs.
#[derive(Clone, Debug)]
pub enum ExchangeCorrelationShift {
    /// A Hartree-Fock reference: its exchange already *is* `Sig_x`.
    NotNeeded,
    /// A Kohn-Sham reference: `Sig_x(p) - v_xc(p)` per active orbital.
    PerOrbital(Vec<f64>),
    /// An open-shell Kohn-Sham reference: the same, per spin channel.
    ///
    /// Separate from `PerOrbital` rather than a `Vec` of them because the two
    /// drivers accept different ones, and a restricted driver silently taking
    /// the alpha channel of an open-shell correction is exactly the kind of
    /// mistake this enum exists to prevent.
    PerSpinOrbital([Vec<f64>; 2]),
}

/// Everything a one-shot GW calculation can be told.
#[derive(Clone, Copy, Debug)]
pub struct G0W0Options {
    pub screening: ScreeningOptions,
    /// The `eta` regularising the self-energy denominators.
    pub broadening: f64,
    /// SRG or corrected-shift regularisation of the pole terms of `Sig_c`
    /// (restricted spectral G0W0 and evGW); `None` keeps `1/D` with `eta`.
    pub regularisation: SelfEnergyRegularisation,
    pub quasiparticle: QuasiparticleOptions,
    /// Keep `rho(p,q,m)` on the result instead of dropping it.
    ///
    /// Off by default because `rho` is `n_orb^2 nS` and is the largest array a
    /// GW calculation holds -- 42 MB on propanal/cc-pVDZ, 598 MB at cc-pVTZ --
    /// and nothing in GW itself needs it once the self-energy is built. A
    /// Bethe-Salpeter calculation does: its static kernel reads the
    /// occupied-occupied and virtual-virtual blocks that GW never touches, and
    /// recomputing them would mean repeating the whole screening.
    pub retain_excitation_densities: bool,
}

impl Default for G0W0Options {
    fn default() -> Self {
        Self {
            screening: ScreeningOptions::default(),
            broadening: DEFAULT_BROADENING,
            regularisation: SelfEnergyRegularisation::None,
            quasiparticle: QuasiparticleOptions::default(),
            retain_excitation_densities: false,
        }
    }
}

/// What a one-shot GW calculation produces.
#[derive(Clone, Debug)]
pub struct G0W0Result {
    pub quasiparticle: QuasiparticleEnergies,
    /// The direct-RPA correlation energy of the screening.
    pub rpa_correlation_energy: f64,
    /// The Galitskii-Migdal correlation energy of the self-energy.
    pub galitskii_migdal_energy: f64,
    /// `Sig_c` and `Z` on the mean-field energies.
    pub self_energy: SelfEnergyDiagonal,
    /// The screening's excitation spectrum.
    pub excitations: Vec<f64>,
    /// `rho(p,q,m)`, present only when
    /// [`G0W0Options::retain_excitation_densities`] asked for it.
    pub excitation_densities: Option<Array3<f64>>,
    pub window: OrbitalWindow,
    /// The window the screening was built in, which a BSE kernel is indexed
    /// in and which may be narrower than [`Self::window`].
    pub screening_window: OrbitalWindow,
    /// Where the time went, reported by default.
    pub timings: GwTimings,
}

impl G0W0Result {
    /// Local index of the highest occupied active orbital.
    fn homo_index(&self) -> usize {
        self.window.active_occupied_count() - 1
    }

    pub fn homo(&self) -> f64 {
        self.quasiparticle.energies[self.homo_index()]
    }

    pub fn lumo(&self) -> f64 {
        self.quasiparticle.energies[self.homo_index() + 1]
    }

    /// The fundamental gap, which is what GW is usually run to obtain.
    pub fn gap(&self) -> f64 {
        self.lumo() - self.homo()
    }

    /// Koopmans' theorem applied to the quasiparticle energies.
    pub fn ionisation_potential(&self) -> f64 {
        -self.homo()
    }

    pub fn electron_affinity(&self) -> f64 {
        -self.lumo()
    }
}

/// Runs one-shot GW on a restricted reference.
pub fn restricted_g0w0(
    integrals: &dyn GwIntegrals,
    reference: &GwReference,
    window: &OrbitalWindow,
    shift: &ExchangeCorrelationShift,
    options: &G0W0Options,
) -> Result<G0W0Result> {
    restricted_g0w0_split(
        integrals,
        reference,
        &GwOrbitalWindows::shared(*window),
        shift,
        options,
    )
}

/// [`restricted_g0w0`] with the Green's function and screening windows
/// truncated independently, as MolGW's `nvirtualg` against `nvirtualw`.
///
/// The `W` window sizes the particle-hole problem and therefore `chi_0`, `A`,
/// `B` and `X+Y`; the `G` window sizes the `q` sum in `Sig_c` and decides
/// which orbitals come back with a quasiparticle energy. Narrowing `W` alone
/// is the cheap approximation: `rho` falls linearly and the screening matrices
/// quadratically, while every orbital still gets an `e_QP`.
pub fn restricted_g0w0_split(
    integrals: &dyn GwIntegrals,
    reference: &GwReference,
    windows: &GwOrbitalWindows,
    shift: &ExchangeCorrelationShift,
    options: &G0W0Options,
) -> Result<G0W0Result> {
    Ok(restricted_g0w0_with_modes(integrals, reference, windows, shift, options)?.0)
}

/// Return the ordinary spectral result and the dimensionless (X+Y)[m,ia]
/// which generated its rho[p,q,m]. A downstream density response can use these modes to
/// contract a non-diagonal interaction in the W window. Moving it out costs
/// no copy. The public GW entry point drops it immediately as before.
pub(crate) fn restricted_g0w0_with_modes(
    integrals: &dyn GwIntegrals,
    reference: &GwReference,
    windows: &GwOrbitalWindows,
    shift: &ExchangeCorrelationShift,
    options: &G0W0Options,
) -> Result<(G0W0Result, ndarray::Array2<f64>)> {
    let _clock = crate::correlation::gw::clock::GwClock::start();
    let window = windows.green();
    ensure!(
        reference.spin == GwSpin::Restricted,
        "the restricted G0W0 driver needs a closed-shell reference; an open-shell one has two \
         independent spin channels and belongs in the unrestricted driver"
    );
    ensure!(
        window.total_orbitals() == reference.orbitals(),
        "the orbital window covers {} orbitals but the reference has {}",
        window.total_orbitals(),
        reference.orbitals()
    );

    let orbital_energies = &reference.orbital_energies[0];
    let static_shift = match shift {
        ExchangeCorrelationShift::NotNeeded => {
            if reference.is_kohn_sham {
                bail!(
                    "this is a Kohn-Sham reference, so its orbital energies carry v_xc rather \
                     than the exchange self-energy; running GW without the Sig_x - v_xc \
                     correction would shift every quasiparticle energy by several \
                     electronvolts without failing"
                );
            }
            no_static_shift(window.active_orbital_count())
        }
        ExchangeCorrelationShift::PerOrbital(values) => {
            ensure!(
                values.len() == window.active_orbital_count(),
                "the Sig_x - v_xc correction covers {} orbitals but the active window has {}",
                values.len(),
                window.active_orbital_count()
            );
            values.clone()
        }
        ExchangeCorrelationShift::PerSpinOrbital(_) => bail!(
            "a per-spin Sig_x - v_xc correction belongs to the unrestricted driver; the \
             restricted one has a single channel"
        ),
    };

    let overall = Instant::now();
    let mut timings = GwTimings::default();

    // Stage 1: the screening, which defines W.
    let stage = Instant::now();
    let screening =
        direct_rpa_screening(integrals, orbital_energies, windows.screening(), 0, &options.screening)?;
    timings.screening = stage.elapsed().as_secs_f64();

    // Stage 2: how strongly each excitation couples each orbital pair.
    let stage = Instant::now();
    let density = excitation_density_split(integrals, windows, &screening.x_plus_y, 0)?;
    timings.excitation_density = stage.elapsed().as_secs_f64();

    // Stage 3: the self-energy those couplings produce.
    let stage = Instant::now();
    let spectral = SpectralSelfEnergy::new(
        orbital_energies,
        window,
        &screening.excitations,
        &density,
        options.broadening,
    )?
    .with_regularisation(options.regularisation)?;
    let self_energy = spectral.diagonal()?;
    timings.self_energy = stage.elapsed().as_secs_f64();

    // Stage 4: where the quasiparticle peaks actually sit.
    let stage = Instant::now();
    let quasiparticle =
        solve_quasiparticle_equation(&spectral, &static_shift, &options.quasiparticle)?;
    timings.quasiparticle = stage.elapsed().as_secs_f64();
    timings.total = overall.elapsed().as_secs_f64();

    let result = G0W0Result {
        excitation_densities: if options.retain_excitation_densities {
            Some(density)
        } else {
            None
        },
        screening_window: *windows.screening(),
        quasiparticle,
        rpa_correlation_energy: screening.correlation_energy,
        galitskii_migdal_energy: self_energy.galitskii_migdal,
        self_energy,
        excitations: screening.excitations,
        window: window.clone(),
        timings,
    };
    Ok((result, screening.x_plus_y))
}
