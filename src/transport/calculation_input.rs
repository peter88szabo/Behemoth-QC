//! The normal Behemoth `@negf` calculation section. Energy suffixes are explicit:
//! eV for Hamiltonian parameters, volts for bias, kelvin for temperature and
//! bohr for the electrostatic mesh. Atom/AO selections in text are ONE based.

use anyhow::{bail, ensure, Context, Result};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// Treatment of the open device. The molecular SCF supplies the starting
/// reference; open SCF and GW subsequently determine its charge from reservoirs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TransportMethod {
    Frozen,
    SelfConsistent,
    Gw,
}

/// Native AO selection, or a full principal-layer contact exported as JSON.
/// Width is the full broadening Gamma, not the imaginary half-width of Sigma.
#[derive(Clone, Debug, Serialize)]
pub struct ContactSettings {
    pub atoms: Vec<usize>,
    pub aos: Vec<usize>,
    pub width_ev: Option<f64>,
    pub shift_ev: f64,
    pub file: Option<PathBuf>,
    pub orbitals: String,
    /// One-based native indices after optional atom/angular selection.
    pub resolved_aos: Option<Vec<usize>>,
}

/// Complete input for an input-file-driven transport calculation. Fermi energy
/// is required in the absolute energy gauge of the reference AO Hamiltonian.
/// Biases change mu_tip=EF+partition*V and mu_sample=EF-(1-partition)*V (eV).
/// Frozen mode keeps the device Hamiltonian fixed; self-consistent modes also
/// apply the explicitly configured electrode electrostatic boundary conditions.
#[derive(Clone, Debug, Serialize)]
pub struct NegfInput {
    pub method: TransportMethod,
    pub fermi_energy_ev: f64,
    pub biases_volt: Vec<f64>,
    pub voltage_partition: f64,
    pub temperature_kelvin: f64,
    pub contacts: [ContactSettings; 2],
    /// Spectrum and quadrature bounds relative to the zero-bias Fermi energy.
    pub energy_min_ev: f64,
    pub energy_max_ev: f64,
    pub energy_points: usize,
    pub eta_ev: f64,
    pub negative_width_tolerance_ev: f64,
    pub overlap_floor: f64,
    pub pole_order: usize,
    /// Zero-based lead index, selected by its name in the text input.
    pub reference_lead: usize,
    pub integration_absolute_tolerance: f64,
    pub integration_relative_tolerance: f64,
    pub output: PathBuf,
    pub open: Option<super::open_input::OpenInput>,
}

/// Whitespace/comma-separated lists deliberately accept `1-4, 7` for contact
/// selection. Duplicate indices are rejected because a duplicated channel
/// must never silently increase a contact's physical broadening.
pub(crate) fn indices(text: &str, name: &str) -> Result<Vec<usize>> {
    let mut result = BTreeSet::new();
    for token in text
        .split(|c: char| c.is_whitespace() || c == ',')
        .filter(|s| !s.is_empty())
    {
        let parts: Vec<_> = token.split('-').collect();
        ensure!(parts.len() <= 2, "invalid {name} selection `{token}`");
        let first = parts[0]
            .parse::<usize>()
            .with_context(|| format!("invalid {name} index"))?;
        let last = if parts.len() == 2 {
            parts[1].parse::<usize>()?
        } else {
            first
        };
        ensure!(
            first > 0 && last >= first && last - first < 1_000_000,
            "{name} uses positive, increasing one-based indices"
        );
        for i in first..=last {
            ensure!(result.insert(i), "duplicate {name} index {i}");
        }
    }
    ensure!(!result.is_empty(), "empty {name} selection");
    Ok(result.into_iter().collect())
}

/// Parse a finite numeric value with a diagnostic naming its input key.
pub(crate) fn number(
    entries: &BTreeMap<String, String>,
    name: &str,
    default: Option<f64>,
) -> Result<f64> {
    let value = match entries.get(name) {
        Some(s) => s
            .parse::<f64>()
            .with_context(|| format!("@negf {name} must be a number"))?,
        None => default.with_context(|| format!("@negf requires {name}"))?,
    };
    ensure!(value.is_finite(), "@negf {name} must be finite");
    Ok(value)
}

/// Read an integer without accepting fractional values or silently truncating.
pub(crate) fn integer(
    entries: &BTreeMap<String, String>,
    name: &str,
    default: usize,
) -> Result<usize> {
    entries.get(name).map_or(Ok(default), |s| {
        s.parse()
            .with_context(|| format!("@negf {name} must be an integer"))
    })
}

/// Resolve one physical contact. Files contain a `ContactModel` in eV and must
/// use the reference's complete AO ordering. Relative file names are relative
/// to the input file; output paths remain relative to the calculation directory.
fn contact(
    entries: &BTreeMap<String, String>,
    prefix: &str,
    input_path: &Path,
) -> Result<ContactSettings> {
    let atom_key = format!("{prefix}_atoms");
    let ao_key = format!("{prefix}_aos");
    let atoms = entries
        .get(&atom_key)
        .map(|s| indices(s, &atom_key))
        .transpose()?
        .unwrap_or_default();
    let aos = entries
        .get(&ao_key)
        .map(|s| indices(s, &ao_key))
        .transpose()?
        .unwrap_or_default();
    let file = entries
        .get(&format!("{prefix}_file"))
        .map(|s| input_path.parent().unwrap_or(Path::new(".")).join(s));
    let width_key = format!("{prefix}_width_ev");
    let width_ev = entries
        .get(&width_key)
        .map(|_| number(entries, &width_key, None))
        .transpose()?;
    let shift_key = format!("{prefix}_shift_ev");
    let shift_ev = number(entries, &shift_key, Some(0.0))?;
    let orbital_key = format!("{prefix}_orbitals");
    let orbitals = entries
        .get(&orbital_key)
        .map_or("all", String::as_str)
        .to_ascii_lowercase();
    ensure!(
        ["all", "s", "p", "px", "py", "pz", "d", "f"].contains(&orbitals.as_str()),
        "{orbital_key} must be all, s, p, px, py, pz, d or f"
    );
    ensure!(
        orbitals == "all" || !atoms.is_empty(),
        "{orbital_key} angular filtering requires an atom selection"
    );
    if file.is_some() {
        ensure!(
            atoms.is_empty()
                && aos.is_empty()
                && width_ev.is_none()
                && !entries.contains_key(&shift_key),
            "{prefix}_file cannot be combined with wide-band selections, width or shift"
        );
    } else {
        ensure!(
            atoms.is_empty() != aos.is_empty(),
            "supply exactly one of {atom_key} or {ao_key}"
        );
        ensure!(
            width_ev.is_some_and(|v| v > 0.0),
            "@negf requires positive {width_key} (full Gamma)"
        );
    }
    Ok(ContactSettings {
        atoms,
        aos,
        width_ev,
        shift_ev,
        file,
        orbitals,
        resolved_aos: None,
    })
}

impl NegfInput {
    /// Validate the complete section before any molecular calculation starts.
    /// Unknown keys are errors, preventing an unnoticed misspelling from
    /// switching a physical approximation or numerical convergence threshold.
    pub fn from_entries(entries: &BTreeMap<String, String>, input_path: &Path) -> Result<Self> {
        const KEYS: &[&str] = &[
            "method",
            "fermi_energy_ev",
            "biases_volt",
            "voltage_partition",
            "temperature_kelvin",
            "tip_atoms",
            "tip_aos",
            "tip_width_ev",
            "tip_shift_ev",
            "tip_file",
            "sample_atoms",
            "sample_aos",
            "sample_width_ev",
            "sample_shift_ev",
            "sample_file",
            "energy_min_ev",
            "energy_max_ev",
            "energy_points",
            "eta_ev",
            "negative_width_tolerance_ev",
            "overlap_floor",
            "pole_order",
            "reference_lead",
            "integration_absolute_tolerance",
            "integration_relative_tolerance",
            "output",
        ];
        for key in entries.keys() {
            ensure!(
                KEYS.contains(&key.as_str())
                    || super::open_input::KEYS.contains(&key.as_str())
                    || ["tip_orbitals", "sample_orbitals"].contains(&key.as_str()),
                "unknown @negf keyword `{key}`"
            );
        }
        let method = match entries
            .get("method")
            .map_or("frozen", String::as_str)
            .to_ascii_lowercase()
            .as_str()
        {
            "frozen" => TransportMethod::Frozen,
            "self_consistent" | "scf" => TransportMethod::SelfConsistent,
            "gw" => TransportMethod::Gw,
            other => bail!("unknown @negf method `{other}`; use frozen, self_consistent or gw"),
        };
        let biases_volt: Vec<f64> = entries
            .get("biases_volt")
            .map_or("0", String::as_str)
            .split(|c: char| c.is_whitespace() || c == ',')
            .filter(|s| !s.is_empty())
            .map(|s| s.parse::<f64>().context("invalid @negf biases_volt"))
            .collect::<Result<_>>()?;
        ensure!(
            !biases_volt.is_empty() && biases_volt.iter().all(|v| v.is_finite()),
            "biases_volt must contain finite values"
        );
        let reference_lead = match entries
            .get("reference_lead")
            .map_or("sample", String::as_str)
            .to_ascii_lowercase()
            .as_str()
        {
            "tip" => 0,
            "sample" => 1,
            _ => bail!("reference_lead must be tip or sample"),
        };
        let open = if method == TransportMethod::Frozen {
            ensure!(
                !entries
                    .keys()
                    .any(|k| super::open_input::KEYS.contains(&k.as_str())),
                "Poisson, open-SCF and GW settings require method=self_consistent or gw"
            );
            None
        } else {
            Some(super::open_input::OpenInput::from_entries(
                entries, input_path, method,
            )?)
        };
        let default_output = format!(
            "{}_negf.json",
            input_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("calculation")
        );
        let result = Self {
            method,
            fermi_energy_ev: number(entries, "fermi_energy_ev", None)?,
            biases_volt,
            voltage_partition: number(entries, "voltage_partition", Some(0.5))?,
            temperature_kelvin: number(entries, "temperature_kelvin", Some(300.0))?,
            contacts: [
                contact(entries, "tip", input_path)?,
                contact(entries, "sample", input_path)?,
            ],
            energy_min_ev: number(entries, "energy_min_ev", Some(-5.0))?,
            energy_max_ev: number(entries, "energy_max_ev", Some(5.0))?,
            energy_points: integer(entries, "energy_points", 401)?,
            eta_ev: number(entries, "eta_ev", Some(1e-8))?,
            negative_width_tolerance_ev: number(
                entries,
                "negative_width_tolerance_ev",
                Some(1e-8),
            )?,
            overlap_floor: number(entries, "overlap_floor", Some(1e-10))?,
            pole_order: integer(entries, "pole_order", 128)?,
            reference_lead,
            integration_absolute_tolerance: number(
                entries,
                "integration_absolute_tolerance",
                Some(1e-10),
            )?,
            integration_relative_tolerance: number(
                entries,
                "integration_relative_tolerance",
                Some(1e-8),
            )?,
            output: entries
                .get("output")
                .map_or_else(|| PathBuf::from(default_output), PathBuf::from),
            open,
        };
        ensure!(
            (0.0..=1.0).contains(&result.voltage_partition),
            "voltage_partition must lie in [0,1]"
        );
        ensure!(result.temperature_kelvin > 0.0, "pole density requires temperature_kelvin > 0; converge toward zero temperature explicitly");
        ensure!(
            result.energy_min_ev < result.energy_max_ev
                && (2..=100_000).contains(&result.energy_points),
            "invalid @negf spectral energy grid"
        );
        ensure!(
            result.eta_ev > 0.0
                && result.negative_width_tolerance_ev >= 0.0
                && result.overlap_floor >= 0.0
                && (1..=4096).contains(&result.pole_order),
            "invalid @negf regulator, overlap cutoff or pole order"
        );
        ensure!(
            result.integration_absolute_tolerance > 0.0
                && result.integration_relative_tolerance >= 0.0,
            "invalid @negf quadrature tolerances"
        );
        ensure!(
            !result.output.as_os_str().is_empty(),
            "@negf output path is empty"
        );
        if result.method == TransportMethod::Gw {
            ensure!((3..=8001).contains(&result.energy_points),"dense GW requires 3..8001 electron-energy points (the transfer mesh has 2N-1 points)");
        }
        Ok(result)
    }
}
