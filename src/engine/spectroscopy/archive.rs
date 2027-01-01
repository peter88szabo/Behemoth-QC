//! Spectral convergence studies at fixed electronic structure. No reference,
//! root assignment, modes, energy or potential parameters can be changed.

mod reader;

use self::reader::{Archive, Vertex};
use super::bands::BandCalculation;
use super::EV;
use crate::engine::{BandSolver, OpticalBand, SpectroscopyOptions, SpinChannel, StokesLine};
use crate::normalmode::vibronic::{BandKind, Coverage};
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    archive: PathBuf,
    directory: PathBuf,
    solver: Option<String>,
    expansion: Option<String>,
    max_quanta: Option<usize>,
    max_states: Option<usize>,
    temperature_k: Option<f64>,
    gaussian_cm1: Option<f64>,
    half_span_cm1: Option<f64>,
    write_sticks: Option<bool>,
    herzberg_teller: Option<bool>,
    laser_ev: Option<Vec<f64>>,
    hwhm_ev: Option<f64>,
}

/// Validated input for an independent spectral replay. The requested output
/// directory is only used by the executable. Library calls create no files.
pub struct VibronicReplay {
    pub directory: PathBuf,
    source: PathBuf,
    data: Archive,
    options: SpectroscopyOptions,
    final_geometry: bool,
    write_sticks: bool,
}

/// Results use the same units and spectral records as an electronic job.
/// The underlying frequencies, amplitudes and electronic gap stay fixed.
#[derive(Serialize)]
pub struct ReplayedSpectrum {
    pub archive: PathBuf,
    pub method: String,
    pub basis: serde_json::Value,
    pub channel: SpinChannel,
    pub zero_zero_ev: f64,
    pub origin_fc: f64,
    pub solver: &'static str,
    pub expansion: &'static str,
    pub herzberg_teller: bool,
    pub max_quanta: Option<usize>,
    pub max_states: Option<usize>,
    pub temperature_k: f64,
    pub gaussian_cm1: Option<f64>,
    pub half_span_cm1: Option<f64>,
    pub laser_ev: Vec<f64>,
    pub hwhm_ev: Option<f64>,
    pub write_sticks: bool,
    pub absorption: OpticalBand,
    pub emission: OpticalBand,
    pub intermediate_coverage: Option<Coverage>,
    pub resonance_raman: Vec<StokesLine>,
    pub warnings: Vec<String>,
}

impl VibronicReplay {
    /// Resolve both paths beside the TOML control file. Validate the archived
    /// optical model and both spectra before allowing any filesystem output.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let base = path.parent().unwrap_or_else(|| Path::new("."));
        let job: Settings = toml::from_str(&std::fs::read_to_string(path)?)?;
        let source = base.join(&job.archive);
        let directory = base.join(&job.directory);
        let mut data =
            reader::load(&source).with_context(|| format!("reading {}", source.display()))?;
        let final_geometry = match job.expansion.as_deref().unwrap_or(&data.expansion) {
            "initial" => false,
            "final" => true,
            _ => bail!("expansion must be initial or final"),
        };
        let solver = match job.solver.as_deref().unwrap_or("sticks") {
            "sticks" => BandSolver::Sticks,
            "correlation" => BandSolver::Correlation,
            "both" => BandSolver::Both,
            _ => bail!("solver must be sticks, correlation or both"),
        };
        let sticks = solver != BandSolver::Correlation;
        let thermal = solver != BandSolver::Sticks;
        let ht = job
            .herzberg_teller
            .unwrap_or(data.absorption.slopes.is_some());
        ensure!(
            !ht || data.absorption.slopes.is_some(),
            "requested Herzberg-Teller slopes are absent from this archive"
        );
        ensure!(
            data.spin == SpinChannel::Singlet || (!thermal && job.laser_ev.is_none()),
            "spin-free triplets support only Franck-Condon sticks"
        );
        ensure!(
            sticks == job.max_quanta.is_some(),
            "specify max_quanta only for sticks or both, where it is required"
        );
        ensure!(
            sticks
                || (job.max_states.is_none()
                    && job.write_sticks != Some(true)
                    && job.laser_ev.is_none()),
            "max_states, write_sticks and resonance Raman require a stick ladder"
        );
        ensure!(
            thermal == job.gaussian_cm1.is_some(),
            "specify gaussian_cm1 for correlation or both. Omit it for sticks"
        );
        ensure!(
            thermal || (job.temperature_k.is_none() && job.half_span_cm1.is_none()),
            "temperature and spectral window require correlation or both"
        );
        ensure!(
            job.laser_ev.is_some() == job.hwhm_ev.is_some(),
            "specify laser_ev and hwhm_ev together"
        );
        let positive = |x: f64| x.is_finite() && x > 0.;
        ensure!(
            job.laser_ev
                .as_ref()
                .is_none_or(|v| !v.is_empty() && v.iter().copied().all(positive))
                && job.hwhm_ev.is_none_or(positive),
            "laser energies and widths must be positive in eV"
        );
        ensure!(
            job.temperature_k.is_none_or(|x| x.is_finite() && x >= 0.)
                && job.gaussian_cm1.is_none_or(positive)
                && job.half_span_cm1.is_none_or(positive),
            "invalid temperature or spectral widths"
        );
        let options = SpectroscopyOptions {
            solver,
            herzberg_teller: ht,
            max_quanta: job.max_quanta.unwrap_or(0),
            max_states: job.max_states.unwrap_or(200_000),
            laser_ev: job.laser_ev.unwrap_or_default(),
            hwhm_ev: job.hwhm_ev,
            temperature_k: job.temperature_k.unwrap_or(0.),
            gaussian_cm1: job.gaussian_cm1.unwrap_or(50.),
            half_span_cm1: job.half_span_cm1,
            ..SpectroscopyOptions::default()
        };
        if sticks {
            options.check_state_budget(data.map.initial_cm1.len(), 4096)?;
        }
        // A final-well HT expansion also shifts the dipole at the origin.
        // Pull the whole affine function back to the initial dimensionless
        // modes. Dropping HT must happen *before* this transformation.
        if !ht {
            data.absorption.slopes = None;
            data.emission.slopes = None;
        }
        if final_geometry {
            std::mem::swap(&mut data.absorption, &mut data.emission);
            for (kind, vertex) in [
                (BandKind::Absorption, &mut data.absorption),
                (BandKind::Emission, &mut data.emission),
            ] {
                if let Some(slopes) = vertex.slopes.as_ref() {
                    let (dipole, transformed) =
                        data.map.from_final_modes(kind, vertex.dipole, slopes)?;
                    *vertex = Vertex {
                        dipole,
                        slopes: Some(transformed),
                    };
                }
            }
        }
        Ok(Self {
            directory,
            source,
            data,
            options,
            final_geometry,
            write_sticks: sticks && job.write_sticks.unwrap_or(true),
        })
    }

    /// Recompute the cold ladder, thermal profile and/or Stokes lines from
    /// saved data alone. The origin remains in hartree until output in eV.
    pub fn run(&self) -> Result<ReplayedSpectrum> {
        let d = &self.data;
        let o = &self.options;
        let mut warnings = Vec::new();
        let calc = BandCalculation {
            map: &d.map,
            origin: d.origin,
            options: o,
        };
        let mut a = calc.spectrum(
            BandKind::Absorption,
            d.absorption.dipole,
            d.absorption.slopes.clone(),
            &mut warnings,
        )?;
        let mut b = calc.spectrum(
            BandKind::Emission,
            d.emission.dipole,
            d.emission.slopes.clone(),
            &mut warnings,
        )?;
        if !self.write_sticks {
            a.band.sticks.clear();
            b.band.sticks.clear();
        }
        let sticks = o.solver != BandSolver::Correlation;
        Ok(ReplayedSpectrum {
            archive: self.source.clone(),
            method: d.method.clone(),
            basis: d.basis.clone(),
            channel: d.spin,
            zero_zero_ev: d.origin * EV,
            origin_fc: d.map.origin_amplitude.powi(2),
            solver: match o.solver {
                BandSolver::Sticks => "sticks",
                BandSolver::Correlation => "correlation",
                BandSolver::Both => "both",
            },
            expansion: if self.final_geometry {
                "final"
            } else {
                "initial"
            },
            herzberg_teller: o.herzberg_teller,
            max_quanta: sticks.then_some(o.max_quanta),
            max_states: sticks.then_some(o.max_states),
            temperature_k: o.temperature_k,
            gaussian_cm1: (o.solver != BandSolver::Sticks).then_some(o.gaussian_cm1),
            half_span_cm1: o.half_span_cm1,
            laser_ev: o.laser_ev.clone(),
            hwhm_ev: o.hwhm_ev,
            write_sticks: self.write_sticks,
            absorption: a.band,
            emission: b.band,
            intermediate_coverage: a.coverage,
            resonance_raman: a.raman,
            warnings,
        })
    }
}
