//! External point-charge embedding for xTB Hamiltonians.
//!
//! This module implements the xTB-style damped point-charge embedding. Point
//! charges are stored in bohr and atomic charge units. The external-file reader
//! accepts coordinates in Angstrom and converts them at input time.

use anyhow::{anyhow, bail, Result};
use ndarray::Array2;

use super::core::{shell_ao_count, XtbMol};
use super::gfn1::qshg_idx;
use super::params::XtbParams;

pub const BOHR_TO_ANGSTROM: f64 = 0.529_177_210_903;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PointChargeEmbeddingMode {
    XtbDamped,
}

#[derive(Debug, Clone, PartialEq)]
pub enum PointChargeHardness {
    Numeric(f64),
    Element(String),
    DefaultPointCharge,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExternalPointCharge {
    pub charge: f64,
    pub position_bohr: [f64; 3],
    pub hardness: PointChargeHardness,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PointChargeEmbedding {
    pub mode: PointChargeEmbeddingMode,
    pub charges: Vec<ExternalPointCharge>,
    pub pcgrad_path: Option<String>,
}

#[derive(Debug, Clone)]
pub(super) struct ResolvedDampedPointCharge {
    charge: f64,
    position_bohr: [f64; 3],
    eta: f64,
}

#[derive(Debug, Clone)]
pub(super) struct XtbDampedEmbedding {
    point_charges: Vec<ResolvedDampedPointCharge>,
    vpc_shell: Vec<f64>,
}

impl PointChargeEmbedding {
    pub fn xtb_damped(charges: Vec<ExternalPointCharge>) -> Self {
        Self {
            mode: PointChargeEmbeddingMode::XtbDamped,
            charges,
            pcgrad_path: None,
        }
    }

    pub fn with_pcgrad_path(mut self, path: impl Into<String>) -> Self {
        self.pcgrad_path = Some(path.into());
        self
    }

    pub(crate) fn validate(&self) -> Result<()> {
        for (i, pc) in self.charges.iter().enumerate() {
            if !pc.charge.is_finite() || pc.position_bohr.iter().any(|x| !x.is_finite()) {
                bail!("point charge {} must have finite charge and coordinates", i + 1);
            }
            if let PointChargeHardness::Numeric(eta) = pc.hardness {
                if !eta.is_finite() || eta <= 0.0 {
                    bail!("point charge {} hardness must be finite and positive", i + 1);
                }
            }
        }
        Ok(())
    }

    pub fn from_external_point_charge_file(path: &str) -> Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        let mut lines = raw
            .lines()
            .map(|line| line.split('#').next().unwrap_or("").trim())
            .filter(|line| !line.is_empty());
        let nline = lines
            .next()
            .ok_or_else(|| anyhow!("empty point-charge file {path}"))?;
        let ncharges = nline
            .split_whitespace()
            .next()
            .ok_or_else(|| anyhow!("missing point-charge count in {path}"))?
            .parse::<usize>()?;

        let mut charges = Vec::with_capacity(ncharges);
        for idx in 0..ncharges {
            let line = lines.next().ok_or_else(|| {
                anyhow!("point-charge file {path} ended before charge {}", idx + 1)
            })?;
            let parts = line.split_whitespace().collect::<Vec<_>>();
            if !(4..=5).contains(&parts.len()) {
                bail!(
                    "point-charge line {} in {path} has {} columns; expected 4 or 5",
                    idx + 2,
                    parts.len()
                );
            }
            let charge = parts[0].parse::<f64>()?;
            let x = parts[1].parse::<f64>()? / BOHR_TO_ANGSTROM;
            let y = parts[2].parse::<f64>()? / BOHR_TO_ANGSTROM;
            let z = parts[3].parse::<f64>()? / BOHR_TO_ANGSTROM;
            let hardness = if let Some(raw_hardness) = parts.get(4) {
                raw_hardness
                    .parse::<f64>()
                    .map(PointChargeHardness::Numeric)
                    .unwrap_or_else(|_| PointChargeHardness::Element((*raw_hardness).to_string()))
            } else {
                PointChargeHardness::DefaultPointCharge
            };
            charges.push(ExternalPointCharge {
                charge,
                position_bohr: [x, y, z],
                hardness,
            });
        }
        if lines.next().is_some() {
            bail!("point-charge file {path} has more rows than its declared count");
        }
        let embedding = Self::xtb_damped(charges);
        embedding.validate()?;
        Ok(embedding)
    }
}

pub(super) fn prepare_xtb_damped_embedding(
    mol: &XtbMol,
    params: &XtbParams,
    embedding: Option<&PointChargeEmbedding>,
) -> Result<Option<XtbDampedEmbedding>> {
    let Some(embedding) = embedding else {
        return Ok(None);
    };
    match embedding.mode {
        PointChargeEmbeddingMode::XtbDamped => {}
    }
    embedding.validate()?;

    let mut point_charges = Vec::with_capacity(embedding.charges.len());
    for pc in &embedding.charges {
        point_charges.push(ResolvedDampedPointCharge {
            charge: pc.charge,
            position_bohr: pc.position_bohr,
            eta: resolve_point_charge_hardness(params, &pc.hardness)?,
        });
    }

    let mut vpc_shell = vec![0.0_f64; mol.nshell];
    for (shell_idx, shell) in mol.shells.iter().enumerate() {
        for pc in &point_charges {
            let gamma = gfn1_pcem_gamma(
                mol.x_bohr[shell.atom],
                pc.position_bohr,
                shell.eta_sc,
                pc.eta,
            );
            vpc_shell[shell_idx] += pc.charge * gamma;
        }
    }

    Ok(Some(XtbDampedEmbedding {
        point_charges,
        vpc_shell,
    }))
}

pub(super) fn apply_xtb_damped_hamiltonian(
    h: &mut Array2<f64>,
    mol: &XtbMol,
    smat: &Array2<f64>,
    embedding: Option<&XtbDampedEmbedding>,
) {
    let Some(embedding) = embedding else {
        return;
    };
    for i in 0..mol.nshell {
        let sh1 = &mol.shells[i];
        let a1 = sh1.aosh;
        let n1 = shell_ao_count(sh1.shtyp);
        for j in i..mol.nshell {
            let sh2 = &mol.shells[j];
            let a2 = sh2.aosh;
            let n2 = shell_ao_count(sh2.shtyp);
            let shift = -0.5 * (embedding.vpc_shell[i] + embedding.vpc_shell[j]);
            for mu in 0..n1 {
                for nu in 0..n2 {
                    let ii = a1 + mu;
                    let jj = a2 + nu;
                    let value = h[(ii, jj)] + smat[(ii, jj)] * shift;
                    h[(ii, jj)] = value;
                    h[(jj, ii)] = value;
                }
            }
        }
    }
}

pub(super) fn xtb_damped_core_energy(mol: &XtbMol, embedding: Option<&XtbDampedEmbedding>) -> f64 {
    let Some(embedding) = embedding else {
        return 0.0;
    };
    mol.shells
        .iter()
        .zip(embedding.vpc_shell.iter())
        .map(|(shell, v)| shell.n0 as f64 * v)
        .sum()
}

pub(super) fn xtb_damped_embedding_energy(
    qsh: &[f64],
    embedding: Option<&XtbDampedEmbedding>,
) -> f64 {
    let Some(embedding) = embedding else {
        return 0.0;
    };
    qsh.iter()
        .zip(embedding.vpc_shell.iter())
        .map(|(q, v)| q * v)
        .sum()
}

pub(super) fn xtb_damped_qm_gradient(
    mol: &XtbMol,
    smat: &[Vec<f64>],
    pmat: &[Vec<f64>],
    qsh: &[f64],
    grad: &mut [f64],
    embedding: Option<&XtbDampedEmbedding>,
) -> Result<()> {
    let Some(embedding) = embedding else {
        return Ok(());
    };
    let nx = mol.nat * 3;
    let mut qshg = vec![0.0_f64; mol.nshell * nx];
    xtb_damped_charge_pulay_gradient(mol, smat, pmat, &embedding.vpc_shell, grad, &mut qshg)?;

    for (shell_idx, shell) in mol.shells.iter().enumerate() {
        for pc in &embedding.point_charges {
            let r = displacement(mol.x_bohr[shell.atom], pc.position_bohr);
            let damp = gfn1_pcem_gamma_deriv_prefactor(r, shell.eta_sc, pc.eta);
            for k in 0..3 {
                grad[3 * shell.atom + k] -= qsh[shell_idx] * pc.charge * r[k] * damp;
            }
        }
    }
    Ok(())
}

pub(super) fn xtb_damped_point_charge_gradient(
    mol: &XtbMol,
    qsh: &[f64],
    embedding: Option<&XtbDampedEmbedding>,
) -> Vec<[f64; 3]> {
    let Some(embedding) = embedding else {
        return Vec::new();
    };
    let mut gradients = vec![[0.0_f64; 3]; embedding.point_charges.len()];
    for (pc_idx, pc) in embedding.point_charges.iter().enumerate() {
        for (shell_idx, shell) in mol.shells.iter().enumerate() {
            let r = displacement(mol.x_bohr[shell.atom], pc.position_bohr);
            let damp = gfn1_pcem_gamma_deriv_prefactor(r, shell.eta_sc, pc.eta);
            for k in 0..3 {
                gradients[pc_idx][k] += pc.charge * qsh[shell_idx] * r[k] * damp;
            }
        }
    }
    gradients
}

pub fn write_external_point_charge_gradient(path: &str, gradients: &[[f64; 3]]) -> Result<()> {
    let mut out = String::new();
    out.push_str(&format!("{}\n", gradients.len()));
    for g in gradients {
        out.push_str(&format!(
            "{:22.14e} {:22.14e} {:22.14e}\n",
            g[0], g[1], g[2]
        ));
    }
    std::fs::write(path, out)?;
    Ok(())
}

fn xtb_damped_charge_pulay_gradient(
    mol: &XtbMol,
    _smat: &[Vec<f64>],
    pmat: &[Vec<f64>],
    vpc_shell: &[f64],
    grad: &mut [f64],
    qshg: &mut [f64],
) -> Result<()> {
    let nx = mol.nat * 3;
    for i in 0..mol.nshell {
        let sh1 = &mol.shells[i];
        let a1 = sh1.aosh;
        let n1 = shell_ao_count(sh1.shtyp);
        let at1 = sh1.atom;
        let c1 = mol.x_bohr[at1];
        for j in (i + 1)..mol.nshell {
            let sh2 = &mol.shells[j];
            let at2 = sh2.atom;
            if at1 == at2 {
                continue;
            }
            let a2 = sh2.aosh;
            let n2 = shell_ao_count(sh2.shtyp);
            let c2 = mol.x_bohr[at2];

            for mu in 0..n1 {
                let mu_idx = a1 + mu;
                for nu in 0..n2 {
                    let nu_idx = a2 + nu;
                    let (_sval, d_a, d_b) =
                        super::core::overlap_shell_sao_value_and_grad(sh1, mu, &c1, sh2, nu, &c2);
                    let p = pmat[mu_idx][nu_idx];
                    for k in 0..3 {
                        let coord1 = 3 * at1 + k;
                        let coord2 = 3 * at2 + k;
                        let fac1 = p * d_a[k];
                        let fac2 = p * d_b[k];
                        qshg[qshg_idx(nx, i, coord1)] -= fac1;
                        qshg[qshg_idx(nx, j, coord1)] -= fac1;
                        qshg[qshg_idx(nx, i, coord2)] -= fac2;
                        qshg[qshg_idx(nx, j, coord2)] -= fac2;
                    }
                }
            }
        }
    }

    for shell in 0..mol.nshell {
        for coord in 0..nx {
            grad[coord] += vpc_shell[shell] * qshg[qshg_idx(nx, shell, coord)];
        }
    }
    Ok(())
}

pub(crate) fn resolve_point_charge_hardness(
    params: &XtbParams,
    hardness: &PointChargeHardness,
) -> Result<f64> {
    match hardness {
        PointChargeHardness::Numeric(value) => {
            if !value.is_finite() || *value <= 0.0 {
                bail!("point-charge hardness must be positive, got {value}");
            }
            Ok(*value)
        }
        PointChargeHardness::Element(label) => {
            let attyp = params.attyp_from_label(label)?;
            params
                .basis
                .get(attyp)
                .and_then(|shells| shells.first())
                .map(|shell| shell.eta_sc)
                .ok_or_else(|| anyhow!("no hardness available for point-charge element {label}"))
        }
        PointChargeHardness::DefaultPointCharge => params
            .attyp_from_label("N")
            .ok()
            .and_then(|attyp| params.basis.get(attyp))
            .and_then(|shells| shells.first())
            .map(|shell| shell.eta_sc)
            .ok_or_else(|| anyhow!("no default nitrogen hardness available for point charges")),
    }
}

fn displacement(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [left[0] - right[0], left[1] - right[1], left[2] - right[2]]
}

pub(crate) fn gfn1_pcem_gamma(atom: [f64; 3], pc: [f64; 3], eta_shell: f64, eta_pc: f64) -> f64 {
    let r = displacement(atom, pc);
    let xj = 2.0 / (1.0 / eta_shell + 1.0 / eta_pc);
    1.0 / (r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + 1.0 / (xj * xj)).sqrt()
}

pub(crate) fn gfn1_pcem_gamma_deriv_prefactor(r: [f64; 3], eta_shell: f64, eta_pc: f64) -> f64 {
    let xj = 2.0 / (1.0 / eta_shell + 1.0 / eta_pc);
    (r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + 1.0 / (xj * xj)).powf(-1.5)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semiempirical_point_charge_input_rejects_invalid_values_and_counts() {
        let path = std::env::temp_dir().join(format!("behemoth_invalid_pcem_{}.pc", std::process::id()));
        for text in ["1
NaN 0 0 0
", "1
0.2 inf 0 0
", "1
0.2 0 0 0 -1
", "1
0.2 0 0 0 NaN
", "0
0.2 0 0 0
", "2
0.2 0 0 0
", "1
0.2 0 0 0 N extra
"] {
            std::fs::write(&path, text).unwrap();
            assert!(PointChargeEmbedding::from_external_point_charge_file(&path.to_string_lossy()).is_err(), "accepted {text}");
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn parses_external_point_charge_file_angstrom_to_bohr() {
        let path = "/tmp/behemoth_test_pointcharges.pc";
        std::fs::write(
            path,
            "2
0.5 0.529177210903 0.0 0.0
-0.2 0.0 0.0 1.058354421806 99
",
        )
        .unwrap();

        let embedding = PointChargeEmbedding::from_external_point_charge_file(path).unwrap();
        assert_eq!(embedding.charges.len(), 2);
        assert!((embedding.charges[0].position_bohr[0] - 1.0).abs() < 1.0e-12);
        assert!((embedding.charges[1].position_bohr[2] - 2.0).abs() < 1.0e-12);
        assert_eq!(
            embedding.charges[0].hardness,
            PointChargeHardness::DefaultPointCharge
        );
        assert_eq!(
            embedding.charges[1].hardness,
            PointChargeHardness::Numeric(99.0)
        );
    }
}
