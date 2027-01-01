//! Physical electrode boundaries and iterative controls for `@negf`.

use super::calculation_input::{indices, integer, number, TransportMethod};
use super::electrostatics::PoissonGrid;
use anyhow::{bail, ensure, Context, Result};
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub(crate) const KEYS: &[&str] = &[
    "poisson_shape",
    "poisson_spacing_bohr",
    "poisson_origin_bohr",
    "electrode_axis",
    "tip_face",
    "boundary_file",
    "xc_response",
    "scf_max_iterations",
    "scf_density_tolerance",
    "scf_hamiltonian_tolerance_ev",
    "scf_current_tolerance_microampere",
    "mixing",
    "mixing_fraction",
    "pulay_history",
    "poisson_absolute_tolerance",
    "poisson_relative_tolerance",
    "poisson_max_iterations",
    "gw_active_orbitals",
    "gw_auxiliary_basis",
    "gw_max_iterations",
    "gw_mixing",
    "gw_self_energy_tolerance_ev",
    "gw_density_tolerance",
    "gw_current_tolerance_microampere",
    "gw_continuity_tolerance_microampere",
    "gw_spectral_sum_tolerance",
];

/// Explicit box and boundary model. The two electrode faces lie normal to
/// `axis`; side-face values interpolate linearly unless a complete boundary
/// file is supplied. Every boundary value is an ELECTRON energy change in eV.
#[derive(Clone, Debug, Serialize)]
pub struct OpenInput {
    pub shape: [usize; 3],
    pub spacing_bohr: [f64; 3],
    pub origin_bohr: [f64; 3],
    pub axis: usize,
    pub tip_upper: bool,
    pub boundary_file: Option<PathBuf>,
    pub frozen_xc: bool,
    pub max_iterations: usize,
    pub density_tolerance: f64,
    pub hamiltonian_tolerance_ev: f64,
    pub current_tolerance_microampere: f64,
    pub pulay: bool,
    pub mixing_fraction: f64,
    pub pulay_history: usize,
    pub poisson_absolute_tolerance: f64,
    pub poisson_relative_tolerance: f64,
    pub poisson_max_iterations: usize,
    pub gw: Option<GwInput>,
}

/// Fixed real alpha-reference MO span used for BOTH collinear GW channels.
/// Orbital numbers are one based; the span never rotates during transport SCF.
#[derive(Clone, Debug, Serialize)]
pub struct GwInput {
    pub active_orbitals: Vec<usize>,
    pub auxiliary_basis: String,
    pub max_iterations: usize,
    pub mixing: f64,
    pub self_energy_tolerance_ev: f64,
    pub density_tolerance: f64,
    pub current_tolerance_microampere: f64,
    pub continuity_tolerance_microampere: f64,
    pub spectral_sum_tolerance: f64,
}

/// Exactly three finite values, accepting commas or whitespace. A scalar
/// spacing is allowed and applies to all axes; origins always need three.
fn triple(e: &BTreeMap<String, String>, key: &str, scalar: bool) -> Result<[f64; 3]> {
    let values = e
        .get(key)
        .with_context(|| format!("@negf requires {key} for self-consistent electrostatics"))?
        .split(|c: char| c.is_whitespace() || c == ',')
        .filter(|s| !s.is_empty())
        .map(str::parse::<f64>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "nonfinite @negf {key}"
    );
    match values.as_slice() {
        [v] if scalar => Ok([*v; 3]),
        [a, b, c] => Ok([*a, *b, *c]),
        _ => bail!("@negf {key} requires three values"),
    }
}

impl OpenInput {
    /// Validate geometry and convergence controls before the molecular SCF.
    /// Required box/axis/face settings prevent an implicit electrode geometry.
    pub fn from_entries(
        e: &BTreeMap<String, String>,
        path: &Path,
        method: TransportMethod,
    ) -> Result<Self> {
        let shape = triple(e, "poisson_shape", false)?;
        ensure!(
            shape
                .iter()
                .all(|v| *v >= 3.0 && *v <= 4_000_000.0 && v.fract() == 0.0),
            "poisson_shape requires integer node counts >=3"
        );
        let axis = match e
            .get("electrode_axis")
            .context("@negf requires electrode_axis=x|y|z")?
            .to_ascii_lowercase()
            .as_str()
        {
            "x" => 0,
            "y" => 1,
            "z" => 2,
            _ => bail!("electrode_axis must be x, y or z"),
        };
        let tip_upper = match e
            .get("tip_face")
            .context("@negf requires tip_face=upper|lower")?
            .to_ascii_lowercase()
            .as_str()
        {
            "upper" => true,
            "lower" => false,
            _ => bail!("tip_face must be upper or lower"),
        };
        let frozen_xc = match e
            .get("xc_response")
            .map_or("semilocal", String::as_str)
            .to_ascii_lowercase()
            .as_str()
        {
            "frozen" => true,
            "semilocal" => false,
            _ => bail!("xc_response must be semilocal or frozen"),
        };
        let pulay = match e
            .get("mixing")
            .map_or("pulay", String::as_str)
            .to_ascii_lowercase()
            .as_str()
        {
            "linear" => false,
            "pulay" => true,
            _ => bail!("mixing must be linear or pulay"),
        };
        let gw = if method == TransportMethod::Gw {
            let active_orbitals = indices(
                e.get("gw_active_orbitals")
                    .context("@negf gw requires an explicit gw_active_orbitals selection")?,
                "gw_active_orbitals",
            )?;
            let settings = GwInput {
                active_orbitals,
                auxiliary_basis: e
                    .get("gw_auxiliary_basis")
                    .cloned()
                    .unwrap_or_else(|| "def2-universal-jkfit".into()),
                max_iterations: integer(e, "gw_max_iterations", 150)?,
                mixing: number(e, "gw_mixing", Some(0.3))?,
                self_energy_tolerance_ev: number(e, "gw_self_energy_tolerance_ev", Some(1e-6))?,
                density_tolerance: number(e, "gw_density_tolerance", Some(1e-8))?,
                current_tolerance_microampere: number(
                    e,
                    "gw_current_tolerance_microampere",
                    Some(1e-6),
                )?,
                continuity_tolerance_microampere: number(
                    e,
                    "gw_continuity_tolerance_microampere",
                    Some(1e-6),
                )?,
                spectral_sum_tolerance: number(e, "gw_spectral_sum_tolerance", Some(0.03))?,
            };
            ensure!(
                settings.max_iterations > 0
                    && settings.mixing > 0.0
                    && settings.mixing <= 1.0
                    && [
                        settings.self_energy_tolerance_ev,
                        settings.density_tolerance,
                        settings.current_tolerance_microampere,
                        settings.continuity_tolerance_microampere,
                        settings.spectral_sum_tolerance
                    ]
                    .iter()
                    .all(|v| *v > 0.0),
                "invalid @negf GW convergence controls"
            );
            Some(settings)
        } else {
            ensure!(
                !e.keys().any(|k| k.starts_with("gw_")),
                "GW settings require @negf method=gw"
            );
            None
        };
        let out = Self {
            shape: shape.map(|v| v as usize),
            spacing_bohr: triple(e, "poisson_spacing_bohr", true)?,
            origin_bohr: triple(e, "poisson_origin_bohr", false)?,
            axis,
            tip_upper,
            boundary_file: e
                .get("boundary_file")
                .map(|s| path.parent().unwrap_or(Path::new(".")).join(s)),
            frozen_xc,
            max_iterations: integer(e, "scf_max_iterations", 100)?,
            density_tolerance: number(e, "scf_density_tolerance", Some(1e-7))?,
            hamiltonian_tolerance_ev: number(e, "scf_hamiltonian_tolerance_ev", Some(1e-6))?,
            current_tolerance_microampere: number(
                e,
                "scf_current_tolerance_microampere",
                Some(1e-6),
            )?,
            pulay,
            mixing_fraction: number(e, "mixing_fraction", Some(0.2))?,
            pulay_history: integer(e, "pulay_history", 6)?,
            poisson_absolute_tolerance: number(e, "poisson_absolute_tolerance", Some(1e-12))?,
            poisson_relative_tolerance: number(e, "poisson_relative_tolerance", Some(1e-10))?,
            poisson_max_iterations: integer(e, "poisson_max_iterations", 20000)?,
            gw,
        };
        out.grid().len()?;
        ensure!(
            out.max_iterations > 0
                && out.poisson_max_iterations > 0
                && out.mixing_fraction > 0.0
                && out.mixing_fraction <= 1.0
                && (2..=30).contains(&out.pulay_history),
            "invalid @negf open-SCF iterations/mixing"
        );
        ensure!(
            [
                out.density_tolerance,
                out.hamiltonian_tolerance_ev,
                out.current_tolerance_microampere,
                out.poisson_absolute_tolerance
            ]
            .iter()
            .all(|v| *v > 0.0)
                && out.poisson_relative_tolerance >= 0.0,
            "invalid @negf SCF/Poisson tolerances"
        );
        Ok(out)
    }
    /// Construct the validated Cartesian grid, in bohr, with x index fastest.
    pub fn grid(&self) -> PoissonGrid {
        PoissonGrid {
            shape: self.shape,
            spacing: self.spacing_bohr,
            origin: self.origin_bohr,
        }
    }
    /// Build electron-energy boundary changes in hartree for this bias. A
    /// boundary file supplies one x-fastest JSON vector IN eV at this bias;
    /// it is added to the linear electrode drop and can represent a fixed gate.
    pub fn boundary(&self, shifts_ev: [f64; 2]) -> Result<Vec<f64>> {
        let grid = self.grid();
        let n = grid.len()?;
        let axis = self.axis;
        let shifts = if self.tip_upper {
            [shifts_ev[1], shifts_ev[0]]
        } else {
            shifts_ev
        };
        let mut values: Vec<_> = (0..n)
            .map(|i| {
                let t = (grid.coordinate(i)[axis] - grid.origin[axis])
                    / (grid.spacing[axis] * (grid.shape[axis] - 1) as f64);
                ((1.0 - t) * shifts[0] + t * shifts[1]) / super::observables::HARTREE_TO_EV
            })
            .collect();
        if let Some(path) = &self.boundary_file {
            let extra: Vec<f64> = serde_json::from_str(&std::fs::read_to_string(path)?)?;
            ensure!(
                extra.len() == n && extra.iter().all(|v| v.is_finite()),
                "boundary_file must contain one finite eV value per Poisson grid node"
            );
            for (v, gate) in values.iter_mut().zip(extra) {
                *v += gate / super::observables::HARTREE_TO_EV;
            }
        }
        Ok(values)
    }
}
