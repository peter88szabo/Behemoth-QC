//! Recover only harmonic data and signed local optical vertices. Typed
//! deserialization skips potentially large stick lists, Hessians and profiles.

use super::super::EV;
use crate::engine::SpinChannel;
use crate::normalmode::vibronic::{Duschinsky, HarmonicMap};
use anyhow::{bail, ensure, Context, Result};
use ndarray::Array2;
use serde::Deserialize;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

#[derive(Deserialize)]
struct Record {
    method: String,
    #[serde(alias = "orbital_basis")]
    basis: serde_json::Value,
    spectroscopy: Option<Native>,
    ground: Option<LegacyWell>,
    excited: Option<LegacyWell>,
    electronic: Option<LegacyElectronic>,
    duschinsky: Option<Transform>,
    expansion: Option<String>,
    local_vertices: Option<Endpoints>,
    absorption: Option<LegacyBand>,
    emission: Option<LegacyBand>,
}

#[derive(Deserialize)]
struct Native {
    // Older engine archives predate the triplet input and are singlets.
    channel: Option<String>,
    ground: Well,
    excited: Well,
    adiabatic_ev: f64,
    zero_zero_ev: f64,
    duschinsky: Transform,
    absorption: Vertex,
    emission: Vertex,
}

#[derive(Deserialize)]
struct Well {
    frequencies_cm1: Vec<f64>,
    zero_point_hartree: f64,
    energy_hartree: f64,
}

#[derive(Deserialize)]
struct LegacyWell {
    name: Option<String>,
    modes: Vec<Mode>,
}

#[derive(Deserialize)]
struct Mode {
    mode: usize,
    #[serde(rename = "frequency_cm-1")]
    frequency: f64,
}

#[derive(Deserialize)]
struct LegacyElectronic {
    energies: Gaps,
}
#[derive(Deserialize)]
struct Gaps {
    adiabatic: Energy,
    zero_zero: Energy,
}
#[derive(Deserialize)]
struct Energy {
    eh: f64,
}

#[derive(Deserialize)]
struct Transform {
    rows: Option<String>,
    columns: Option<String>,
    #[serde(alias = "J")]
    matrix: Vec<Vec<f64>>,
    #[serde(alias = "K_dimensionless")]
    displacement: Vec<f64>,
    origin_fc: f64,
}

#[derive(Deserialize)]
struct LegacyBand {
    vertex: LegacyVertex,
}
#[derive(Deserialize)]
struct Endpoints {
    ground: LegacyVertex,
    excited: LegacyVertex,
}
#[derive(Deserialize)]
struct LegacyVertex {
    model: String,
    dipole_au: Option<[f64; 3]>,
    dimensionless_derivatives: Option<Vec<[f64; 3]>>,
}

/// The constant and the slopes at one well belong to the same electronic
/// phase. They can be used together or reduced to a Condon-only expansion.
#[derive(Deserialize)]
pub(super) struct Vertex {
    #[serde(rename = "transition_dipole_au")]
    pub dipole: [f64; 3],
    #[serde(rename = "derivatives_au")]
    pub slopes: Option<Vec<[f64; 3]>>,
}

impl LegacyVertex {
    fn into_vertex(self, spin: SpinChannel) -> Result<Vertex> {
        match (self.model.as_str(), spin) {
            ("electric Condon" | "electric FC+HT", SpinChannel::Singlet) => {
                let slopes = self.dimensionless_derivatives;
                ensure!(
                    slopes.is_some() == (self.model == "electric FC+HT"),
                    "inconsistent archived Herzberg-Teller model"
                );
                Ok(Vertex {
                    dipole: self.dipole_au.context("missing archived dipole")?,
                    slopes,
                })
            }
            ("spin forbidden", SpinChannel::Triplet) => {
                ensure!(
                    self.dimensionless_derivatives.is_none()
                        && self.dipole_au.is_none_or(|d| d == [0.; 3]),
                    "invalid spin-free triplet vertex"
                );
                Ok(Vertex { dipole: [0.; 3], slopes: None })
            }
            _ => bail!("expected a singlet electric or spin-free triplet archive with consistent state labels"),
        }
    }
}

impl LegacyWell {
    fn frequencies(self) -> Result<Vec<f64>> {
        self.modes
            .into_iter()
            .enumerate()
            .map(|(i, m)| {
                ensure!(
                    m.mode == i + 1,
                    "invalid mode ordering at position {}",
                    i + 1
                );
                Ok(m.frequency)
            })
            .collect()
    }
}

/// Small, checked representation of two wells. The signed map has excited
/// rows and ground columns. Energies are in hartree and frequencies in cm⁻¹.
pub(super) struct Archive {
    pub method: String,
    pub basis: serde_json::Value,
    pub spin: SpinChannel,
    pub map: HarmonicMap,
    pub origin: f64,
    pub absorption: Vertex,
    pub emission: Vertex,
    pub expansion: String,
}

fn check_manifest(file: &Path) -> Result<()> {
    let path = file.with_file_name("adiabatic_status.json");
    if path.try_exists()? {
        let v: serde_json::Value = serde_json::from_reader(File::open(&path)?)?;
        let name = file
            .file_name()
            .and_then(|x| x.to_str())
            .context("invalid archive path")?;
        ensure!(
            v["task"] == "adiabatic"
                && v["status"] == "complete"
                && v["outputs"]
                    .as_array()
                    .is_some_and(|files| files.iter().any(|f| f == name)),
            "incomplete adiabatic result or unlisted archive in {}",
            path.display()
        );
    }
    Ok(())
}

pub(super) fn load(file: &Path) -> Result<Archive> {
    check_manifest(file)?;
    let v: Record = serde_json::from_reader(BufReader::new(File::open(file)?))
        .context("expected a two-surface Vibronic archive with both bands")?;
    let (ground, excited, d, spin, adiabatic, origin, a, b, cm) = if let Some(x) = v.spectroscopy {
        let spin = match x.channel.as_deref().unwrap_or("Singlet") {
            "Singlet" => SpinChannel::Singlet,
            "Triplet" => SpinChannel::Triplet,
            _ => bail!("unsupported archived spin channel"),
        };
        let cm = crate::normalmode::thermofuncs::freqs_au_to_cm1(&[1.])[0];
        for well in [&x.ground, &x.excited] {
            ensure!(
                (well.zero_point_hartree - 0.5 * well.frequencies_cm1.iter().sum::<f64>() / cm)
                    .abs()
                    < 1e-10,
                "inconsistent archived zero-point energy"
            );
        }
        ensure!(
            (x.excited.energy_hartree - x.ground.energy_hartree - x.adiabatic_ev / EV).abs() < 1e-9,
            "inconsistent archived adiabatic gap"
        );
        (
            x.ground.frequencies_cm1,
            x.excited.frequencies_cm1,
            x.duschinsky,
            spin,
            x.adiabatic_ev / EV,
            x.zero_zero_ev / EV,
            x.absorption,
            x.emission,
            cm,
        )
    } else {
        let g = v.ground.context("missing ground well")?;
        let e = v.excited.context("missing excited well")?;
        let spin = match e.name.as_deref().and_then(|n| n.chars().next()) {
            Some('S') => SpinChannel::Singlet,
            Some('T') => SpinChannel::Triplet,
            _ => bail!("invalid excited-state label"),
        };
        let d = v.duschinsky.context("missing signed transformation")?;
        ensure!(
            d.rows.as_deref() == Some("excited") && d.columns.as_deref() == Some("ground"),
            "expected excited rows and ground columns"
        );
        let (a, b) = if let Some(ends) = v.local_vertices {
            (ends.ground, ends.excited)
        } else {
            ensure!(
                v.expansion.as_deref().unwrap_or("initial") == "initial",
                "final expansion requires both local vertices"
            );
            (
                v.absorption.context("missing absorption vertex")?.vertex,
                v.emission.context("missing emission vertex")?.vertex,
            )
        };
        let energies = v.electronic.context("missing electronic results")?.energies;
        (
            g.frequencies()?,
            e.frequencies()?,
            d,
            spin,
            energies.adiabatic.eh,
            energies.zero_zero.eh,
            a.into_vertex(spin)?,
            b.into_vertex(spin)?,
            219_474.631_363_20,
        )
    };
    let n = ground.len();
    ensure!(
        n > 0
            && n == excited.len()
            && n == d.matrix.len()
            && n == d.displacement.len()
            && d.matrix.iter().all(|r| r.len() == n),
        "invalid archived mode dimensions"
    );
    ensure!(
        ground
            .iter()
            .chain(&excited)
            .all(|&w| w.is_finite() && w > 0.),
        "replay needs positive harmonic frequencies"
    );
    for vertex in [&a, &b] {
        ensure!(
            vertex.slopes.as_ref().is_none_or(|s| s.len() == n),
            "archived slopes disagree with mode count"
        );
        ensure!(
            spin == SpinChannel::Singlet || (vertex.dipole == [0.; 3] && vertex.slopes.is_none()),
            "nonzero electric response on a spin-free triplet"
        );
    }
    ensure!(
        a.slopes.is_some() == b.slopes.is_some(),
        "inconsistent archived optical models"
    );
    let delta = (excited.iter().sum::<f64>() - ground.iter().sum::<f64>()) * 0.5 / cm;
    ensure!(
        origin > 0. && (adiabatic + delta - origin).abs() < 1e-10,
        "inconsistent harmonic 0-0 energy"
    );
    let map = HarmonicMap::from_duschinsky(&Duschinsky {
        rotation: Array2::from_shape_vec((n, n), d.matrix.into_iter().flatten().collect())?,
        displacement: d.displacement,
        rows: (0..n).collect(),
        columns: (0..n).collect(),
        row_frequencies_cm1: excited,
        column_frequencies_cm1: ground,
    })?;
    ensure!(
        (0.0..=1.0000000001).contains(&d.origin_fc)
            && (map.origin_amplitude.powi(2) - d.origin_fc).abs() <= 1e-10 * d.origin_fc.max(1e-20),
        "Duschinsky data disagree with the archived origin overlap"
    );
    Ok(Archive {
        method: v.method,
        basis: v.basis,
        spin,
        map,
        origin,
        absorption: a,
        emission: b,
        expansion: v.expansion.unwrap_or_else(|| "initial".into()),
    })
}
