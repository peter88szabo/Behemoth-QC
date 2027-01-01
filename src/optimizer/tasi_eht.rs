//! Tasi SEOEM (EHMO-ASED) objective for the geometry optimizer.
//!
//! Uses analytic gradients from `tasi_eht_energy_gradient`.

use anyhow::{bail, Result};

use crate::hamiltonian::tasi_eht_hamiltonian::TasiEhtParams;
use crate::molecule::Molecule;
use crate::optimizer::internal_coords::ConnectivityModel;

use super::traits::Objective;
#[derive(Debug)]
pub struct TasiEhtObjective {
    pub mol: Molecule,
    pub params: TasiEhtParams,
}

impl TasiEhtObjective {
    pub fn new(mol: Molecule, params: TasiEhtParams) -> Result<Self> {
        for atom in &mol.atom {
            let direct = params.atoms.contains_key(&atom.element);
            let carbon_fallback = atom.element == "C" && params.atoms.contains_key("C(sp3)");
            if !direct && !carbon_fallback {
                bail!("Tasi objective does not support element `{}`", atom.element);
            }
        }
        Ok(Self { mol, params })
    }

    pub fn x0(&self) -> Vec<f64> {
        let mut x = Vec::with_capacity(3 * self.mol.natoms);
        for c in &self.mol.xyz {
            x.push(c[0]);
            x.push(c[1]);
            x.push(c[2]);
        }
        x
    }

    pub fn element_labels(&self) -> Vec<String> {
        self.mol.atom.iter().map(|a| a.element.clone()).collect()
    }

    pub fn masses_amu(&self) -> Vec<f64> {
        self.mol.mass.clone()
    }

    pub fn connectivity_model(&self) -> Result<ConnectivityModel> {
        let rcov_disp = self
            .mol
            .atom
            .iter()
            .map(|atom| covalent_radius_bohr(&atom.element))
            .collect::<Result<Vec<_>>>()?;
        Ok(ConnectivityModel {
            rcov_disp,
            kcn: 7.5,
            facmin: 0.45,
        })
    }

    fn set_x(&mut self, x: &[f64]) -> Result<()> {
        if x.len() != 3 * self.mol.natoms {
            bail!(
                "TasiEhtObjective: x length mismatch: x={} expected={}",
                x.len(),
                3 * self.mol.natoms
            );
        }
        for i in 0..self.mol.natoms {
            let k = 3 * i;
            let c = [x[k], x[k + 1], x[k + 2]];
            self.mol.xyz[i] = c;
            self.mol.atom[i].coord = c;
        }
        Ok(())
    }
}

impl Objective for TasiEhtObjective {
    fn energy(&mut self, x: &[f64]) -> Result<f64> {
        self.set_x(x)?;
        let res = self.mol.tasi_eht_energy(&self.params, 1e-10)?;
        Ok(res.e_tot)
    }

    fn gradient(&mut self, x: &[f64], grad: &mut [f64]) -> Result<()> {
        let _ = self.energy_gradient(x, grad)?;
        Ok(())
    }

    fn energy_gradient(&mut self, x: &[f64], grad: &mut [f64]) -> Result<f64> {
        if grad.len() != x.len() {
            bail!(
                "TasiEhtObjective: gradient length mismatch: grad={} expected={}",
                grad.len(),
                x.len()
            );
        }
        self.set_x(x)?;
        let (res, g) = self.mol.tasi_eht_energy_gradient(&self.params, 1e-10)?;
        grad.copy_from_slice(&g);
        Ok(res.e_tot)
    }
}

fn covalent_radius_bohr(element: &str) -> Result<f64> {
    let ang = match element {
        "H" => 0.31,
        "C" => 0.76,
        "N" => 0.71,
        "O" => 0.66,
        "F" => 0.57,
        "S" => 1.05,
        "Cl" => 1.02,
        other => bail!("Tasi connectivity radius is not available for element `{other}`"),
    };
    Ok(ang / 0.529_177_210_903)
}
