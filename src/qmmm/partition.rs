//! Index bookkeeping between the full geometry, the QM subset, and the
//! classical solvent molecules. Built once and validated; the provider only reads it.

use anyhow::{bail, Result};

use super::solvent::SolventModel;

#[derive(Debug, Clone)]
pub struct QmmmPartition {
    elements: Vec<String>,
    qm_atoms: Vec<usize>,
    solvent: SolventModel,
}

impl QmmmPartition {
    /// Every atom must be either QM or part of exactly one solvent molecule,
    /// and the two sets must not overlap. Nothing is left classical but
    /// outside the solvent model: that would need its own force field, which
    /// this engine does not have.
    pub fn new(elements: Vec<String>, qm_atoms: Vec<usize>, solvent: SolventModel) -> Result<Self> {
        let natoms = elements.len();
        let mut role = vec![0u8; natoms];
        for &i in &qm_atoms {
            if i >= natoms {
                bail!("QM atom index {i} is outside the {natoms}-atom geometry");
            }
            if role[i] != 0 {
                bail!("QM atom {i} is listed twice");
            }
            role[i] = 1;
        }
        for &i in &solvent.atoms() {
            if role[i] == 1 {
                bail!("atom {i} is both a QM atom and a solvent atom");
            }
            role[i] = 2;
        }
        if let Some(i) = role.iter().position(|&r| r == 0) {
            bail!("atom {i} ({}) belongs neither to the QM region nor to a solvent molecule", elements[i]);
        }
        Ok(Self { elements, qm_atoms, solvent })
    }

    pub fn natoms(&self) -> usize {
        self.elements.len()
    }
    pub fn elements(&self) -> &[String] {
        &self.elements
    }
    pub fn qm_atoms(&self) -> &[usize] {
        &self.qm_atoms
    }
    pub fn solvent(&self) -> &SolventModel {
        &self.solvent
    }
    /// Solvent atoms in the order their point charges are handed to the QM
    /// method, so the returned site gradient scatters back by position.
    pub fn charge_sites(&self) -> Vec<usize> {
        self.solvent.charge_sites().into_iter().map(|(atom, _)| atom).collect()
    }

    /// Image each solvent molecule as a single unit about the QM centroid.
    /// Both the flat input coordinates and the returned per-atom translations
    /// are in bohr. The lead site selects the image, just as in MD wrapping.
    /// For a cubic cell, t = −L round((r_lead − R_QM) / L) by component,
    /// using the same half-box rule as `PeriodicCell::minimum_image`.
    /// A frame must contain intact solvent molecules in partition order.
    /// The caller supplies template-ordered sites, including uncharged sites.
    pub(crate) fn solvent_image_shifts(
        &self,
        x: &[f64],
        cell_length: Option<f64>,
        sites: &[(usize, f64)],
    ) -> Vec<[f64; 3]> {
        let mut shifts = vec![[0.0; 3]; self.natoms()];
        let Some(length) = cell_length else {
            return shifts;
        };
        if self.qm_atoms.is_empty() || sites.is_empty() {
            return shifts;
        }
        let mut centre = [0.0; 3];
        for &i in &self.qm_atoms {
            for axis in 0..3 {
                centre[axis] += x[3 * i + axis];
            }
        }
        let inverse = 1.0 / self.qm_atoms.len() as f64;
        centre.iter_mut().for_each(|c| *c *= inverse);
        for molecule in sites.chunks(self.solvent.atoms_per_molecule()) {
            let lead = molecule[0].0;
            let shift = std::array::from_fn(|axis| {
                let d = x[3 * lead + axis] - centre[axis];
                -length * (d / length).round()
            });
            for &(i, _) in molecule {
                shifts[i] = shift;
            }
        }
        shifts
    }

    /// The same charge, image and gradient ordering for MD, replayed
    /// properties and spectra. This finite set of images omits the rest
    /// of the periodic lattice. Solvent–solvent Ewald terms are separate.
    pub(crate) fn embedding_sites(
        &self,
        x: &[f64],
        cell_length: Option<f64>,
    ) -> Vec<(f64, [f64; 3])> {
        let sites = self.solvent.charge_sites();
        let shifts = self.solvent_image_shifts(x, cell_length, &sites);
        sites
            .into_iter()
            .map(|(i, q)| {
                (
                    q,
                    std::array::from_fn(|axis| x[3 * i + axis] + shifts[i][axis]),
                )
            })
            .collect()
    }
}
