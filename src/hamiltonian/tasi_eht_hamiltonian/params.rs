//! TASI parameter types and the parameter-file reader.
//!
//! Everything here describes *inputs*: the atom- and shell-resolved fitted
//! constants, the bond table, the dispersion block, and the two enums that
//! select a model variant. No integrals and no energy expressions live here.

use std::collections::HashMap;

use anyhow::{bail, Context, Result};
use serde::Deserialize;

use crate::dispersion::ts_pair::disperison_damping_models::{TsDampingKind, TsDampingParameters};

/// How the short-range repulsion is resolved.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TasiRepulsionKind {
    /// One `delta` and `phi` per atom type, as in Tasi and Mizukami Eq. (12).
    #[default]
    AtomResolved,
    /// One `delta` and `phi` per atomic shell — the TASI1 model.
    ///
    /// A strict generalisation: with degenerate shell parameters it reproduces
    /// [`TasiRepulsionKind::AtomResolved`] exactly. See [`shell_repulsion`].
    ShellResolved,
}

/// Which atomic-orbital basis the TASI model is evaluated in.
///
/// The parameters are the same either way; only the integrals differ.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TasiBasisKind {
    /// Exact Slater orbitals via [`crate::integrals::slater_ao`]. The default,
    /// and what `method = tasi` selects.
    #[default]
    Slater,
    /// The historical path: an STO-3G expansion rescaled to each shell's Slater
    /// exponent, reachable as `method = gtasi`. Requires a Gaussian basis set to
    /// be loaded; the Slater path does not.
    Gaussian,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TasiShellParams {
    pub zeta: f64,
    pub ionization: f64,
    /// Shell-resolved repulsion range, TASI1 only.
    ///
    /// Absent means "use the atom-level `delta`", which makes TASI1 reduce
    /// exactly to TASI; see [`shell_repulsion`].
    #[serde(default)]
    pub delta: Option<f64>,
    /// Shell-resolved repulsion exponent, TASI1 only. Falls back to the
    /// atom-level `phi`.
    #[serde(default)]
    pub phi: Option<f64>,
    /// Overrides the shell's electron weight in the repulsion sum.
    ///
    /// The default is the free-atom occupancy, whose shell sum is the nuclear
    /// charge. Overriding it breaks that identity and so breaks the exact
    /// reduction to TASI.
    #[serde(default)]
    pub repulsion_weight: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TasiAtomParams {
    pub label: String, // e.g. "H", "C(sp3)"
    #[serde(default)]
    pub zeta_1s: f64,
    #[serde(default)]
    pub i_1s: f64,
    #[serde(default)]
    pub zeta_2s: f64,
    #[serde(default)]
    pub i_2s: f64,
    #[serde(default)]
    pub zeta_2p: f64,
    #[serde(default)]
    pub i_2p: f64,
    pub delta: f64,
    pub phi: f64,
    #[serde(default)]
    pub shells: HashMap<String, TasiShellParams>,
    /// Damped embedding hardness in Hartree; defaults to GFN1 element hardness.
    #[serde(default)]
    pub embedding_hardness: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TasiBondParams {
    pub kappa: f64,
    pub r: f64,
    pub beta: f64,
}

#[derive(Debug, Clone)]
pub struct TasiEhtParams {
    /// Basis the model is evaluated in. Not read from the parameter file; the
    /// driver sets it from the requested method after loading.
    pub basis_kind: TasiBasisKind,
    /// How the short-range repulsion is resolved. Set from the method, not the
    /// parameter file: `tasi1` selects shell resolution.
    pub repulsion_kind: TasiRepulsionKind,
    pub atoms: HashMap<String, TasiAtomParams>,
    pub bonds: HashMap<(String, String), TasiBondParams>, // symmetric key
    pub dispersion: Option<TasiDispersionParams>,
}

#[derive(Debug, Deserialize)]
struct TasiJsonParams {
    atoms: HashMap<String, TasiAtomParams>,
    bonds: Vec<TasiJsonBond>,
    #[serde(default)]
    dispersion: Option<TasiDispersionParams>,
}

#[derive(Debug, Deserialize)]
struct TasiJsonBond {
    a: String,
    b: String,
    kappa: f64,
    r: f64,
    beta: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TasiDispersionParams {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_tasi_dispersion_model")]
    pub damping_model: String,
    #[serde(default = "default_tasi_ts_s_r")]
    pub ts_s_r: f64,
    #[serde(default = "default_tasi_ts_d")]
    pub ts_d: f64,
    #[serde(default = "default_tasi_dispersion_s6")]
    pub s6: f64,
}

impl TasiDispersionParams {
    pub fn ts_pair_damping_parameters(&self) -> Result<TsDampingParameters> {
        let kind = TsDampingKind::from_label(&self.damping_model)?;
        Ok(TsDampingParameters::new(kind, self.ts_s_r, self.ts_d).with_s6(self.s6))
    }
}

pub(crate) fn default_tasi_dispersion_model() -> String {
    "fermi".to_string()
}

pub(crate) fn default_tasi_ts_s_r() -> f64 {
    1.0
}

pub(crate) fn default_tasi_ts_d() -> f64 {
    20.0
}

pub(crate) fn default_tasi_dispersion_s6() -> f64 {
    1.0
}

///
/// Used by the parameter parser so the parameter file can contain inline documentation.
pub(crate) fn strip_comments(line: &str) -> String {
    line.split('#').next().unwrap_or("").trim().to_string()
}

/// Symmetric bond key helper (order-independent).
pub(crate) fn bond_key(a: &str, b: &str) -> (String, String) {
    if a <= b {
        (a.to_string(), b.to_string())
    } else {
        (b.to_string(), a.to_string())
    }
}

impl TasiEhtParams {
    /// Load SEOEM parameters from `parameters/tasi_eht_parameters.dat`.
    ///
    /// Equations implemented:
    /// - Atomic diagonal terms use Eq. (9): `Hµµ = -Iµ`.
    /// - Distance-dependent scaling for off-diagonals uses Eq. (11):
    ///   `Kµν(RAB) = κµν · exp( -Rµν · RAB^{βµν} )`.
    /// - Two-body repulsion uses Eq. (12):
    ///   `EAB = (ZA ZB / RAB) · exp( -(δA+δB) · RAB^{(φA+φB)} )`.
    pub fn default_json_path() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("parameters")
            .join("tasi_chonclsf_parameters.json")
    }

    pub fn from_default_json_file() -> Result<Self> {
        Self::parse_json(include_str!("../../../parameters/tasi_chonclsf_parameters.json"), "bundled TASI parameters")
    }

    pub fn from_file(path: &str) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read Tasi parameters from `{path}`"))?;
        let lines = raw
            .lines()
            .map(strip_comments)
            .filter(|l| !l.is_empty())
            .collect::<Vec<_>>();

        let mut atoms: HashMap<String, TasiAtomParams> = HashMap::new();
        let mut bonds: HashMap<(String, String), TasiBondParams> = HashMap::new();

        for (lineno, line) in lines.iter().enumerate() {
            let parts = line.split_whitespace().collect::<Vec<_>>();
            if parts.is_empty() {
                continue;
            }

            match parts[0] {
                "ATOM" => {
                    if parts.len() != 10 {
                        bail!(
                            "tasi_eht_parameters.dat:{}: expected 10 fields for ATOM, got {}",
                            lineno + 1,
                            parts.len()
                        );
                    }
                    let label = parts[1].to_string();
                    let zeta_1s = parts[2].parse::<f64>()?;
                    let i_1s = parts[3].parse::<f64>()?;
                    let zeta_2s = parts[4].parse::<f64>()?;
                    let i_2s = parts[5].parse::<f64>()?;
                    let zeta_2p = parts[6].parse::<f64>()?;
                    let i_2p = parts[7].parse::<f64>()?;
                    let delta = parts[8].parse::<f64>()?;
                    let phi = parts[9].parse::<f64>()?;
                    let mut shells = HashMap::new();
                    insert_shell(&mut shells, "1s", zeta_1s, i_1s);
                    insert_shell(&mut shells, "2s", zeta_2s, i_2s);
                    insert_shell(&mut shells, "2p", zeta_2p, i_2p);
                    atoms.insert(
                        label.clone(),
                        TasiAtomParams {
                            label,
                            zeta_1s,
                            i_1s,
                            zeta_2s,
                            i_2s,
                            zeta_2p,
                            i_2p,
                            delta,
                            phi,
                            shells,
                            embedding_hardness: None,
                        },
                    );
                }
                "BOND" => {
                    if parts.len() != 6 {
                        bail!(
                            "tasi_eht_parameters.dat:{}: expected 6 fields for BOND, got {}",
                            lineno + 1,
                            parts.len()
                        );
                    }
                    let a = parts[1];
                    let b = parts[2];
                    let kappa = parts[3].parse::<f64>()?;
                    let r = parts[4].parse::<f64>()?;
                    let beta = parts[5].parse::<f64>()?;
                    bonds.insert(bond_key(a, b), TasiBondParams { kappa, r, beta });
                }
                other => {
                    bail!(
                        "tasi_eht_parameters.dat:{}: unexpected record type `{other}` (expected ATOM or BOND)",
                        lineno + 1
                    );
                }
            }
        }

        Ok(Self {
            basis_kind: TasiBasisKind::default(),
            repulsion_kind: TasiRepulsionKind::default(),
            atoms,
            bonds,
            dispersion: None,
        })
    }

    /// Load extended Tasi parameters from JSON.
    ///
    /// JSON uses generic atom labels as keys and an explicit shell map, for example
    /// `atoms.C.shells["2p"] = { "zeta": ..., "ionization": ... }`.
    pub fn from_json_file(path: &str) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read Tasi JSON parameters from `{path}`"))?;
        Self::parse_json(&raw,path)
    }

    /// The packaged and user-provided parameter sets follow one parser.
    fn parse_json(raw:&str,path:&str)->Result<Self> {
        let parsed: TasiJsonParams = serde_json::from_str(raw)
            .with_context(|| format!("failed to parse Tasi JSON parameters from `{path}`"))?;

        let mut atoms = parsed.atoms;
        for (key, atom) in atoms.iter_mut() {
            if atom.label.is_empty() {
                atom.label = key.clone();
            }
            normalize_shell_keys(atom);
        }

        let mut bonds = HashMap::new();
        for b in parsed.bonds {
            bonds.insert(
                bond_key(&b.a, &b.b),
                TasiBondParams {
                    kappa: b.kappa,
                    r: b.r,
                    beta: b.beta,
                },
            );
        }

        Ok(Self {
            basis_kind: TasiBasisKind::default(),
            repulsion_kind: TasiRepulsionKind::default(),
            atoms,
            bonds,
            dispersion: parsed.dispersion,
        })
    }
}

pub(crate) fn insert_shell(
    shells: &mut HashMap<String, TasiShellParams>,
    label: &str,
    zeta: f64,
    ionization: f64,
) {
    if zeta > 0.0 && ionization > 0.0 {
        shells.insert(
            label.to_string(),
            TasiShellParams {
                zeta,
                ionization,
                // The .dat format predates shell-resolved repulsion, so these
                // fall back to the atom-level values.
                delta: None,
                phi: None,
                repulsion_weight: None,
            },
        );
    }
}

pub(crate) fn normalize_shell_keys(atom: &mut TasiAtomParams) {
    let mut normalized = HashMap::new();
    for (key, val) in atom.shells.drain() {
        normalized.insert(key.to_ascii_lowercase(), val);
    }
    atom.shells = normalized;
    insert_shell(&mut atom.shells, "1s", atom.zeta_1s, atom.i_1s);
    insert_shell(&mut atom.shells, "2s", atom.zeta_2s, atom.i_2s);
    insert_shell(&mut atom.shells, "2p", atom.zeta_2p, atom.i_2p);
}

/// Euclidean inter-center distance `RAB` in bohr.
///
/// Working equation:
/// `RAB = ||RA - RB||₂`.

/// Map a chemical element label to the **SEOEM atom type label** used in the parameter file.
///
/// Notes:
/// - The 1998 paper provides parameters for aliphatic alkanes only (H and C(sp3)).
/// - This mapping is therefore intentionally minimal for now.
pub(crate) fn atom_type_label(element: &str, params: &TasiEhtParams) -> Result<String> {
    if params.atoms.contains_key(element) {
        return Ok(element.to_string());
    }
    if element == "C" && params.atoms.contains_key("C(sp3)") {
        return Ok("C(sp3)".to_string());
    }
    bail!("Tasi-SEOEM parameters not available for element `{element}`")
}
