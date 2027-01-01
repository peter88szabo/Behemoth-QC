//! Parameter parsing and storage for the xTB implementations in this crate.
//!
//! The fixed GFN1 D3 dispersion table is compiled into the executable. All
//! Hamiltonian, repulsion, basis, shell, element, and pair parameters are read
//! from editable JSON, with a compiled snapshot when the source checkout is
//! unavailable (for example, in an installed Python wheel).

use super::gfn1_baked_params as baked;
use anyhow::{anyhow, bail, Context, Result};
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct XtbParams {
    pub bohr_to_ang: f64,
    pub ang_to_bohr: f64,
    pub ev_per_hartree: f64,
    pub nattyp: usize,
    pub atlabs: Vec<String>,
    pub maxrefcn: usize,
    pub nrefcn: Vec<usize>,
    pub refcn: Vec<f64>, // [maxrefcn][nattyp]
    pub refc6: Vec<f64>, // packed triangular element pairs, then [jref][iref]
    pub zeff: Vec<f64>,
    pub alpha: Vec<f64>,
    pub sqrt_qa: Vec<f64>,
    pub rcov_disp: Vec<f64>, // scaled, bohr
    pub at_gamma: Vec<f64>,
    pub kllp: [[f64; 6]; 6], // shell types 1=s, 2=s', 3=p, 4=d, 5=f, 6=g
    pub kf: f64,
    pub a1: f64,
    pub a2: f64,
    pub s6: f64,
    pub s8: f64,
    pub kcn: f64,
    pub kl: f64,
    pub kab_hh: f64,
    pub kab_nh: f64,
    pub pair_param: Vec<f64>,
    pub k_en: f64,
    pub basis: Vec<Vec<ShellTemplate>>, // [nattyp][shells]
}

#[derive(Debug, Clone)]
pub struct ShellTemplate {
    pub attyp: usize,
    pub shtyp: usize, // 1=s, 2=s', 3=p, 4=d, 5=f, 6=g
    pub nprsh: usize,
    pub n0: i32,
    pub zeta: Vec<f64>,
    pub djk: Vec<f64>,
    pub ha: f64, // hartree
    pub k_cn: f64,
    pub k_poly: f64,
    pub en: f64,
    pub rcov: f64, // bohr
    pub eta_sc: f64,
    pub gamma: f64,
    pub valence: bool,
}

#[derive(Debug, Deserialize)]
struct Gfn1JsonParams {
    global_parameters: Gfn1JsonGlobals,
    pair_parameters: Vec<Vec<f64>>,
    elements: Vec<Gfn1JsonElement>,
}

#[derive(Debug, Deserialize)]
struct Gfn1JsonGlobals {
    ks: f64,
    kp: f64,
    kd: f64,
    #[serde(default)]
    kf: Option<f64>,
    ksp: f64,
    kdiff: f64,
    kexp: f64,
}

#[derive(Debug, Deserialize)]
struct Gfn1JsonElement {
    #[serde(rename = "Z")]
    z: usize,
    symbol: String,
    gam: Option<f64>,
    gam3: Option<f64>,
    repa: Option<f64>,
    repb: Option<f64>,
    shells: Vec<Gfn1JsonShell>,
}

#[derive(Debug, Deserialize)]
struct Gfn1JsonShell {
    #[serde(default = "default_true")]
    valence: bool,
    shtyp: usize,
    nprimitives: usize,
    level_ev: f64,
    gaussian_exponents: Vec<f64>,
    contraction_coefficients: Vec<f64>,
    n0: i32,
    eta_sc: f64,
    k_cn: f64,
    k_poly: f64,
    en: f64,
    rcov_bohr: f64,
}

pub(crate) fn refcn_idx(maxrefcn: usize, nattyp: usize, i: usize, at: usize) -> usize {
    i * nattyp + at
}

/// Flat index helper for the symmetric `refc6[i,j,a,b]` table.
///
/// Element pairs are triangular-packed with the larger atom type first. Within
/// a pair the layout is `[jref][iref]`, matching the inner-loop order used by
/// the dispersion energy. Reversing the atom order also reverses the reference
/// indices, as in upstream xTB's `get_c6`.
pub(crate) fn refc6_idx(
    maxrefcn: usize,
    nattyp: usize,
    i: usize,
    j: usize,
    a: usize,
    b: usize,
) -> usize {
    debug_assert!(a < nattyp && b < nattyp);
    let (hi, lo, canonical_i, canonical_j) = if a >= b { (a, b, i, j) } else { (b, a, j, i) };
    let pair = hi * (hi + 1) / 2 + lo;
    (pair * maxrefcn + canonical_j) * maxrefcn + canonical_i
}

/// Parse all whitespace-separated floats from a line; non-floats are ignored.
fn parse_f64s(line: &str) -> Vec<f64> {
    line.split_whitespace()
        .filter_map(|t| t.parse::<f64>().ok())
        .collect()
}

/// Parse all whitespace-separated integers (`isize`) from a line; non-ints are ignored.
fn parse_isizes(line: &str) -> Vec<isize> {
    line.split_whitespace()
        .filter_map(|t| t.parse::<isize>().ok())
        .collect()
}

/// Remove `# ...` comments and trim.
fn strip_comments(line: &str) -> String {
    line.split('#').next().unwrap_or("").trim().to_string()
}

fn default_true() -> bool {
    true
}

impl XtbParams {
    /// The published GFN1 parameters travel with the crate. An explicit
    /// override is available separately through from_gfn1_json_file.
    pub fn from_default_gfn1_json_file() -> Result<Self> {
        Self::from_gfn1_json_str(include_str!(
            "../../../parameters/xtb/gfn1_behemoth_parameters.json"
        ))
    }

    #[cfg(test)]
    fn from_default_path_or_embedded(path: &Path) -> Result<Self> {
        match std::fs::read_to_string(path) {
            Ok(raw) => Self::from_gfn1_json_str(&raw)
                .with_context(|| format!("failed to parse {}", path.display())),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                Self::from_gfn1_json_str(include_str!(
                    "../../../parameters/xtb/gfn1_behemoth_parameters.json"
                ))
            }
            Err(error) => Err(error).with_context(|| format!("failed to read {}", path.display())),
        }
    }

    /// Load a caller-supplied legacy compact H/C/N/O GFN1-xTB file.
    ///
    /// The file is parsed in the same logical order as `ReadParams`
    /// Important unit conventions:
    /// - Geometry in the code is handled in bohr; the file provides `bohr_to_ang` and `ev_per_hartree`.
    /// - Shell onsite energies `HA` are given in eV and converted to Hartree via `HA / ev_per_hartree`.
    ///
    /// Key parsed blocks in the legacy text format:
    /// - Repulsion: `kf`, `alpha`, `Zeff`
    /// - Dispersion: `a1`, `a2`, `s6`, `s8`, `kCN`, `kL`, `QA`, `RcovDisp`, `refCN`, `refC6`
    /// - Basis: two shells per atom type; `(zeta, djk)` are read as-is (they already include normalization)
    /// - Hamiltonian: `KABHH`, `KABNH`, `kll'`, electronegativities, `kEN`, `RcovPi`, `Gamma`, shell params
    pub fn from_file(path: &str) -> Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        let lines = raw
            .lines()
            .map(strip_comments)
            .filter(|l| !l.is_empty())
            .collect::<Vec<_>>();

        let mut k = 0usize;
        fn next<'a>(lines: &'a [String], k: &mut usize) -> Result<&'a str> {
            if *k >= lines.len() {
                bail!("xtb_parameters.dat: unexpected end of file");
            }
            let s = lines[*k].as_str();
            *k += 1;
            Ok(s)
        }

        let bohr_to_ang = next(&lines, &mut k)?.parse::<f64>()?;
        let ang_to_bohr = 1.0 / bohr_to_ang;
        let ev_per_hartree = next(&lines, &mut k)?.parse::<f64>()?;
        let nattyp = next(&lines, &mut k)?.parse::<usize>()?;
        let atlabs = next(&lines, &mut k)?
            .split_whitespace()
            .map(|s| s.to_string())
            .collect::<Vec<_>>();
        if atlabs.len() != nattyp {
            bail!(
                "xtb_parameters.dat: expected {} atom labels, got {}",
                nattyp,
                atlabs.len()
            );
        }

        let kf = next(&lines, &mut k)?.parse::<f64>()?;
        let alpha = {
            let v = parse_f64s(next(&lines, &mut k)?);
            if v.len() != nattyp {
                bail!("alpha: expected {} values, got {}", nattyp, v.len());
            }
            v
        };
        let zeff = {
            let v = parse_f64s(next(&lines, &mut k)?);
            if v.len() != nattyp {
                bail!("zeff: expected {} values, got {}", nattyp, v.len());
            }
            v
        };

        let a_line = parse_f64s(next(&lines, &mut k)?);
        if a_line.len() != 6 {
            bail!(
                "dispersion header: expected 6 floats (a1 a2 s6 s8 kCN kL), got {}",
                a_line.len()
            );
        }
        let a1 = a_line[0];
        let a2 = a_line[1];
        let s6 = a_line[2];
        let s8 = a_line[3];
        let kcn = a_line[4];
        let kl = a_line[5];

        let sqrt_qa = {
            let v = parse_f64s(next(&lines, &mut k)?);
            if v.len() != nattyp {
                bail!("QA: expected {} values, got {}", nattyp, v.len());
            }
            v.into_iter().map(|x| x.sqrt()).collect::<Vec<_>>()
        };

        let rcov_disp = {
            let v = parse_f64s(next(&lines, &mut k)?);
            if v.len() != nattyp {
                bail!("RcovDisp: expected {} values, got {}", nattyp, v.len());
            }
            v.into_iter()
                .map(|x| x * (4.0 / 3.0) * ang_to_bohr)
                .collect::<Vec<_>>()
        };

        let maxrefcn = next(&lines, &mut k)?.parse::<usize>()?;
        let nrefcn = {
            let v = parse_isizes(next(&lines, &mut k)?);
            if v.len() != nattyp {
                bail!("nrefCN: expected {} ints, got {}", nattyp, v.len());
            }
            v.into_iter().map(|x| x as usize).collect::<Vec<_>>()
        };

        let mut refcn = vec![0.0f64; maxrefcn * nattyp];
        for at in 0..nattyp {
            let vals = parse_f64s(next(&lines, &mut k)?);
            for i in 0..nrefcn[at] {
                refcn[refcn_idx(maxrefcn, nattyp, i, at)] = *vals.get(i).unwrap_or(&0.0);
            }
        }

        let mut refc6 = vec![0.0f64; maxrefcn * maxrefcn * nattyp * (nattyp + 1) / 2];
        let npairs = nattyp * (nattyp + 1) / 2;
        for _ in 0..npairs {
            let header = next(&lines, &mut k)?;
            let hdr = header.split_whitespace().collect::<Vec<_>>();
            if hdr.len() < 2 {
                bail!("refc6 header line malformed: {header}");
            }
            let at1 = hdr[0].parse::<usize>()? - 1;
            let at2 = hdr[1].parse::<usize>()? - 1;

            for i in 0..nrefcn[at1] {
                let row = parse_f64s(next(&lines, &mut k)?);
                for j in 0..nrefcn[at2] {
                    let v = *row.get(j).ok_or_else(|| {
                        anyhow!("refc6 row too short for pair {}-{}", at1 + 1, at2 + 1)
                    })?;
                    refc6[refc6_idx(maxrefcn, nattyp, i, j, at1, at2)] = v;
                }
            }
        }

        // Basis: 2 shells per atom type
        let mut basis_zeta: Vec<[Vec<f64>; 2]> = Vec::with_capacity(nattyp);
        let mut basis_djk: Vec<[Vec<f64>; 2]> = Vec::with_capacity(nattyp);
        let mut basis_shtyp: Vec<[usize; 2]> = Vec::with_capacity(nattyp);
        let mut basis_npr: Vec<[usize; 2]> = Vec::with_capacity(nattyp);

        // The file lists shells sequentially by atom type, 2 shells each.
        for _ in 0..(2 * nattyp) {
            let head = next(&lines, &mut k)?;
            let ints = parse_isizes(head);
            if ints.len() < 3 {
                bail!("basis shell header malformed: {head}");
            }
            let at = (ints[0] as isize - 1) as usize;
            let shtyp = ints[1] as usize;
            let npr = ints[2] as usize;
            let zeta = parse_f64s(next(&lines, &mut k)?);
            let djk = parse_f64s(next(&lines, &mut k)?);
            if zeta.len() < npr || djk.len() < npr {
                bail!(
                    "basis shell: expected {npr} zetas/djks, got {}/{}",
                    zeta.len(),
                    djk.len()
                );
            }

            while basis_zeta.len() <= at {
                basis_zeta.push([Vec::new(), Vec::new()]);
                basis_djk.push([Vec::new(), Vec::new()]);
                basis_shtyp.push([0usize, 0usize]);
                basis_npr.push([0usize, 0usize]);
            }
            let slot = if basis_npr[at][0] == 0 { 0 } else { 1 };
            basis_shtyp[at][slot] = shtyp;
            basis_npr[at][slot] = npr;
            basis_zeta[at][slot] = zeta[..npr].to_vec();
            basis_djk[at][slot] = djk[..npr].to_vec();
        }

        let kab_line = parse_f64s(next(&lines, &mut k)?);
        if kab_line.len() < 2 {
            bail!("KAB line: expected 2 floats, got {}", kab_line.len());
        }
        let kab_hh = kab_line[0];
        let kab_nh = kab_line[1];

        let nkllp = next(&lines, &mut k)?.parse::<usize>()?;
        let mut kllp = [[0.0f64; 6]; 6];
        for _ in 0..nkllp {
            let row = parse_f64s(next(&lines, &mut k)?);
            if row.len() < 3 {
                bail!("kllp row malformed");
            }
            let i = row[0] as usize;
            let j = row[1] as usize;
            let v = row[2];
            if i == 0 || i > 6 || j == 0 || j > 6 {
                bail!("kllp indices out of range: {i},{j}");
            }
            kllp[i - 1][j - 1] = v;
            kllp[j - 1][i - 1] = v;
        }

        let elecnegs = {
            let v = parse_f64s(next(&lines, &mut k)?);
            if v.len() != nattyp {
                bail!(
                    "electronegativities: expected {} values, got {}",
                    nattyp,
                    v.len()
                );
            }
            v
        };
        let k_en = next(&lines, &mut k)?.parse::<f64>()?;

        let rcov_pia = {
            let v = parse_f64s(next(&lines, &mut k)?);
            if v.len() != nattyp {
                bail!("RcovPi: expected {} values, got {}", nattyp, v.len());
            }
            v.into_iter().map(|x| x * ang_to_bohr).collect::<Vec<_>>()
        };

        let at_gamma = {
            let v = parse_f64s(next(&lines, &mut k)?);
            if v.len() != nattyp {
                bail!("Gamma: expected {} values, got {}", nattyp, v.len());
            }
            v
        };

        // Shell properties: 2 lines per atom type, with (at, shtyp, n0, eta, HA[eV], kpoly)
        let mut sh_n0 = vec![[0i32; 2]; nattyp];
        let mut sh_eta = vec![[0.0f64; 2]; nattyp];
        let mut sh_ha = vec![[0.0f64; 2]; nattyp];
        let mut sh_kpoly = vec![[0.0f64; 2]; nattyp];
        for _ in 0..nattyp {
            for slot in 0..2 {
                let row = next(&lines, &mut k)?;
                let toks = row.split_whitespace().collect::<Vec<_>>();
                if toks.len() < 6 {
                    bail!("shell property row malformed: {row}");
                }
                let at = toks[0].parse::<usize>()? - 1;
                let _shtyp = toks[1].parse::<usize>()?;
                sh_n0[at][slot] = toks[2].parse::<i32>()?;
                sh_eta[at][slot] = toks[3].parse::<f64>()?;
                sh_ha[at][slot] = toks[4].parse::<f64>()? / ev_per_hartree;
                sh_kpoly[at][slot] = toks[5].parse::<f64>()?;
            }
        }

        let kcnvals = {
            let v = parse_f64s(next(&lines, &mut k)?);
            if v.len() < 3 {
                bail!("kCN values: expected 3 floats, got {}", v.len());
            }
            [v[0], v[1], v[2]]
        };

        let mut basis = Vec::with_capacity(nattyp);
        for at in 0..nattyp {
            let make_shell = |slot: usize| -> Result<ShellTemplate> {
                let shtyp = basis_shtyp
                    .get(at)
                    .and_then(|x| x.get(slot))
                    .copied()
                    .unwrap_or(0);
                if shtyp == 0 {
                    bail!("missing basis shell for atom type {}", at + 1);
                }
                let k_cn = *kcnvals
                    .get(shtyp - 1)
                    .ok_or_else(|| anyhow!("kCN missing for shtyp={shtyp}"))?;
                Ok(ShellTemplate {
                    attyp: at,
                    shtyp,
                    nprsh: basis_npr[at][slot],
                    n0: sh_n0[at][slot],
                    zeta: basis_zeta[at][slot].clone(),
                    djk: basis_djk[at][slot].clone(),
                    ha: sh_ha[at][slot],
                    k_cn,
                    k_poly: sh_kpoly[at][slot],
                    en: elecnegs[at],
                    rcov: rcov_pia[at],
                    eta_sc: sh_eta[at][slot],
                    gamma: at_gamma[at],
                    valence: shtyp != 2,
                })
            };

            basis.push(vec![make_shell(0)?, make_shell(1)?]);
        }

        let pair_param = vec![1.0_f64; nattyp * nattyp];

        Ok(Self {
            bohr_to_ang,
            ang_to_bohr,
            ev_per_hartree,
            nattyp,
            atlabs,
            maxrefcn,
            nrefcn,
            refcn,
            refc6,
            zeff,
            alpha,
            sqrt_qa,
            rcov_disp,
            at_gamma,
            kllp,
            kf,
            a1,
            a2,
            s6,
            s8,
            kcn,
            kl,
            kab_hh,
            kab_nh,
            pair_param,
            k_en,
            basis,
        })
    }

    /// Load editable all-element GFN1-xTB parameters and attach the fixed,
    /// compiled D3 dispersion data. Any `dispersion` object present in a caller-
    /// supplied JSON file is intentionally ignored.
    pub fn from_gfn1_json_file(path: &str) -> Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        Self::from_gfn1_json_str(&raw)
    }

    /// Parse Hamiltonian, basis and repulsion parameters from JSON text and
    /// attach the fixed compiled D3 data. File and embedded defaults share this
    /// conversion so their energy units, basis normalization and dispersion
    /// conventions cannot drift. JSON orbital energies are converted from eV
    /// to Hartree and molecular coordinates use bohr internally.
    pub fn from_gfn1_json_str(raw: &str) -> Result<Self> {
        let json: Gfn1JsonParams = serde_json::from_str(raw)?;
        let bohr_to_ang = 0.5291772109;
        let ang_to_bohr = 1.0 / bohr_to_ang;
        let ev_per_hartree = 27.21138505;
        let nattyp = json.elements.len();
        if nattyp == 0 {
            bail!("GFN1 JSON parameter file contains no elements");
        }
        if nattyp != baked::NATTYP {
            bail!(
                "GFN1 JSON element count does not match baked dispersion: expected {}, got {}",
                baked::NATTYP,
                nattyp
            );
        }
        let maxrefcn = baked::MAXREFCN;
        let nrefcn = baked::NREFCN.to_vec();
        let refcn = baked::REFCN.to_vec();
        let refc6 = baked::REFC6_PACKED.to_vec();
        let rcov_disp = baked::RCOV_DISP.to_vec();
        let sqrt_qa = baked::SQRT_QA.to_vec();

        let mut atlabs = Vec::with_capacity(nattyp);
        let mut alpha = Vec::with_capacity(nattyp);
        let mut zeff = Vec::with_capacity(nattyp);
        let mut at_gamma = Vec::with_capacity(nattyp);
        let mut basis = Vec::with_capacity(nattyp);

        for (idx, element) in json.elements.iter().enumerate() {
            if element.z != idx + 1 {
                bail!(
                    "GFN1 JSON elements must be ordered by Z; expected {}, got {}",
                    idx + 1,
                    element.z
                );
            }
            atlabs.push(element.symbol.clone());
            alpha.push(element.repa.unwrap_or(0.0));
            zeff.push(element.repb.unwrap_or(element.z as f64));
            at_gamma.push(0.1 * element.gam3.unwrap_or(0.0));

            let mut shells = Vec::with_capacity(element.shells.len());
            for shell in &element.shells {
                if shell.shtyp == 0 || shell.shtyp > 6 {
                    bail!("GFN1 JSON shell type out of range: {}", shell.shtyp);
                }
                if shell.gaussian_exponents.len() != shell.nprimitives
                    || shell.contraction_coefficients.len() != shell.nprimitives
                {
                    bail!(
                        "GFN1 JSON shell primitive count mismatch for {} shell type {}",
                        element.symbol,
                        shell.shtyp
                    );
                }
                shells.push(ShellTemplate {
                    attyp: idx,
                    shtyp: shell.shtyp,
                    nprsh: shell.nprimitives,
                    n0: shell.n0,
                    zeta: shell.gaussian_exponents.clone(),
                    djk: shell.contraction_coefficients.clone(),
                    ha: shell.level_ev / ev_per_hartree,
                    k_cn: shell.k_cn,
                    k_poly: shell.k_poly,
                    en: shell.en,
                    rcov: shell.rcov_bohr,
                    eta_sc: shell.eta_sc,
                    gamma: 0.1 * element.gam3.unwrap_or(0.0),
                    valence: shell.valence,
                });
            }
            if shells.is_empty() {
                bail!("GFN1 JSON element {} has no shells", element.symbol);
            }
            basis.push(shells);
        }

        let mut kllp = [[0.0f64; 6]; 6];
        let shell_k = [
            json.global_parameters.ks,
            json.global_parameters.kdiff,
            json.global_parameters.kp,
            json.global_parameters.kd,
            json.global_parameters
                .kf
                .unwrap_or(json.global_parameters.kd),
            json.global_parameters
                .kf
                .unwrap_or(json.global_parameters.kd),
        ];
        for i in 0..6 {
            for j in 0..6 {
                kllp[i][j] = 0.5 * (shell_k[i] + shell_k[j]);
            }
        }
        kllp[0][2] = json.global_parameters.ksp;
        kllp[2][0] = json.global_parameters.ksp;

        let pair_param = pair_param_from_json(&json.pair_parameters, nattyp)?;

        Ok(Self {
            bohr_to_ang,
            ang_to_bohr,
            ev_per_hartree,
            nattyp,
            atlabs,
            maxrefcn,
            nrefcn,
            refcn,
            refc6,
            zeff,
            alpha,
            sqrt_qa,
            rcov_disp,
            at_gamma,
            kllp,
            kf: json.global_parameters.kexp,
            a1: baked::A1,
            a2: baked::A2,
            s6: 1.0,
            s8: baked::S8,
            kcn: 16.0,
            kl: 4.0,
            kab_hh: 0.96,
            kab_nh: 1.04,
            pair_param,
            k_en: -0.007,
            basis,
        })
    }

    /// Map an element label (e.g. `"C"`) to the atom-type index used by `xtb_parameters.dat`.
    pub fn attyp_from_label(&self, label: &str) -> Result<usize> {
        self.atlabs
            .iter()
            .position(|x| x == label)
            .ok_or_else(|| anyhow!("unsupported element {label} for this xtb_parameters.dat"))
    }
}

#[cfg(test)]
#[path = "params_portability_tests.rs"]
mod portability_tests;

fn pair_param_from_json(pair_parameters: &[Vec<f64>], nattyp: usize) -> Result<Vec<f64>> {
    if pair_parameters.len() != nattyp {
        bail!(
            "GFN1 JSON pair_parameters row count mismatch: expected {}, got {}",
            nattyp,
            pair_parameters.len()
        );
    }
    let mut pair_param = Vec::with_capacity(nattyp * nattyp);
    for (row_idx, row) in pair_parameters.iter().enumerate() {
        if row.len() != nattyp {
            bail!(
                "GFN1 JSON pair_parameters column count mismatch in row {}: expected {}, got {}",
                row_idx + 1,
                nattyp,
                row.len()
            );
        }
        pair_param.extend(row.iter().copied());
    }
    Ok(pair_param)
}

#[cfg(test)]
mod tests {
    use super::XtbParams;

    fn assert_f64_slices_bit_equal(label: &str, left: &[f64], right: &[f64]) {
        assert_eq!(left.len(), right.len(), "{label} length");
        for (idx, (a, b)) in left.iter().zip(right).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{label}[{idx}]");
        }
    }

    #[test]
    fn editable_default_matches_non_dispersion_fields_in_full_source() {
        let path = format!(
            "{}/parameters/xtb/gfn1_behemoth_expanded.json",
            env!("CARGO_MANIFEST_DIR")
        );
        let baked = XtbParams::from_default_gfn1_json_file()
            .expect("load editable default GFN1 parameters");
        let json = XtbParams::from_gfn1_json_file(&path).expect("load generated GFN1 JSON");

        assert_eq!(baked.nattyp, json.nattyp);
        assert_eq!(baked.atlabs, json.atlabs);
        assert_eq!(baked.maxrefcn, json.maxrefcn);
        assert_eq!(baked.nrefcn, json.nrefcn);
        assert_f64_slices_bit_equal("refcn", &baked.refcn, &json.refcn);
        assert_f64_slices_bit_equal("refc6", &baked.refc6, &json.refc6);
        assert_f64_slices_bit_equal("zeff", &baked.zeff, &json.zeff);
        assert_f64_slices_bit_equal("alpha", &baked.alpha, &json.alpha);
        assert_f64_slices_bit_equal("sqrt_qa", &baked.sqrt_qa, &json.sqrt_qa);
        assert_f64_slices_bit_equal("rcov_disp", &baked.rcov_disp, &json.rcov_disp);
        assert_f64_slices_bit_equal("at_gamma", &baked.at_gamma, &json.at_gamma);
        assert_f64_slices_bit_equal("pair_param", &baked.pair_param, &json.pair_param);

        for (label, a, b) in [
            ("bohr_to_ang", baked.bohr_to_ang, json.bohr_to_ang),
            ("ang_to_bohr", baked.ang_to_bohr, json.ang_to_bohr),
            ("ev_per_hartree", baked.ev_per_hartree, json.ev_per_hartree),
            ("kf", baked.kf, json.kf),
            ("a1", baked.a1, json.a1),
            ("a2", baked.a2, json.a2),
            ("s6", baked.s6, json.s6),
            ("s8", baked.s8, json.s8),
            ("kcn", baked.kcn, json.kcn),
            ("kl", baked.kl, json.kl),
            ("kab_hh", baked.kab_hh, json.kab_hh),
            ("kab_nh", baked.kab_nh, json.kab_nh),
            ("k_en", baked.k_en, json.k_en),
        ] {
            assert_eq!(a.to_bits(), b.to_bits(), "{label}");
        }
        for i in 0..6 {
            assert_f64_slices_bit_equal("kllp row", &baked.kllp[i], &json.kllp[i]);
        }

        assert_eq!(baked.basis.len(), json.basis.len());
        for (at, (baked_shells, json_shells)) in baked.basis.iter().zip(&json.basis).enumerate() {
            assert_eq!(baked_shells.len(), json_shells.len(), "basis[{at}]");
            for (shell_idx, (a, b)) in baked_shells.iter().zip(json_shells).enumerate() {
                let label = format!("basis[{at}][{shell_idx}]");
                assert_eq!(a.attyp, b.attyp, "{label}.attyp");
                assert_eq!(a.shtyp, b.shtyp, "{label}.shtyp");
                assert_eq!(a.nprsh, b.nprsh, "{label}.nprsh");
                assert_eq!(a.n0, b.n0, "{label}.n0");
                assert_eq!(a.valence, b.valence, "{label}.valence");
                assert_f64_slices_bit_equal(&format!("{label}.zeta"), &a.zeta, &b.zeta);
                assert_f64_slices_bit_equal(&format!("{label}.djk"), &a.djk, &b.djk);
                for (field, av, bv) in [
                    ("ha", a.ha, b.ha),
                    ("k_cn", a.k_cn, b.k_cn),
                    ("k_poly", a.k_poly, b.k_poly),
                    ("en", a.en, b.en),
                    ("rcov", a.rcov, b.rcov),
                    ("eta_sc", a.eta_sc, b.eta_sc),
                    ("gamma", a.gamma, b.gamma),
                ] {
                    assert_eq!(av.to_bits(), bv.to_bits(), "{label}.{field}");
                }
            }
        }
    }

    #[test]
    fn load_generated_gfn1_json_params() {
        let path = format!(
            "{}/parameters/xtb/gfn1_behemoth_expanded.json",
            env!("CARGO_MANIFEST_DIR")
        );
        let params = XtbParams::from_gfn1_json_file(&path).expect("load generated GFN1 JSON");
        assert_eq!(params.nattyp, 86);
        assert_eq!(params.atlabs[0], "H");
        assert_eq!(params.atlabs[5], "C");
        assert_eq!(params.atlabs[85], "Rn");
        assert!(params.basis[0].iter().any(|sh| sh.shtyp == 2));
        assert!(params.basis.iter().flatten().any(|sh| sh.shtyp == 4));
        assert_eq!(params.maxrefcn, 5);
        assert_eq!(params.nrefcn[0], 2);
        assert_eq!(params.s6, 1.0);
        assert_eq!(params.s8, 2.4);
        assert!(params.sqrt_qa[0] > 0.0);
        assert!(params.refc6[super::refc6_idx(params.maxrefcn, params.nattyp, 0, 0, 0, 0)] > 0.0);
        assert_eq!(params.at_gamma[0], 0.0);
        assert!((params.at_gamma[5] - 0.1053856).abs() < 1.0e-12);
        assert!((params.at_gamma[6] - 0.0042507).abs() < 1.0e-12);
        assert!((params.at_gamma[7] + 0.0005102).abs() < 1.0e-12);
        let b = params.attyp_from_label("B").unwrap();
        let p = params.attyp_from_label("P").unwrap();
        assert!((params.pair_param[p * params.nattyp + b] - 0.97).abs() < 1.0e-12);
    }
}
