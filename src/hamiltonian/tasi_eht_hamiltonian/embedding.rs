//! GFN1-style damped Mulliken embedding adapted to TASI's all-electron basis.
//! This is a Behemoth extension, not a parameterization from the TASI paper.
use anyhow::Result;
use ndarray::Array2;

use super::{atom_type_label, TasiEhtParams};
use crate::hamiltonian::xtb_hamiltonian::embedding_point_charge::{
    gfn1_pcem_gamma, gfn1_pcem_gamma_deriv_prefactor, resolve_point_charge_hardness,
};
use crate::hamiltonian::xtb_hamiltonian::{PointChargeHardness, XtbParams};
use crate::molecule::Molecule;

pub(super) struct TasiEmbedding {
    pub potential: Vec<f64>,
    pub core_energy: f64,
    // dV_A/dR_A, resolved separately for each MM site.
    derivatives: Vec<Vec<[f64; 3]>>,
    nsites: usize,
}

impl TasiEmbedding {
    pub fn prepare(mol: &Molecule, params: &TasiEhtParams) -> Result<Option<Self>> {
        let Some(environment) = mol.method.point_charge_embedding.as_ref() else {
            return Ok(None);
        };
        environment.validate()?;
        let gfn1 = XtbParams::from_default_gfn1_json_file()?;
        let mm_hardness = environment
            .charges
            .iter()
            .map(|pc| resolve_point_charge_hardness(&gfn1, &pc.hardness))
            .collect::<Result<Vec<_>>>()?;
        let nsites = environment.charges.len();
        let mut potential = vec![0.0; mol.atom.len()];
        let mut derivatives = vec![vec![[0.0; 3]; nsites]; mol.atom.len()];
        let mut core_energy = 0.0;
        for (a, atom) in mol.atom.iter().enumerate() {
            let label = atom_type_label(&atom.element, params)?;
            let hardness = params.atoms[&label]
                .embedding_hardness
                .map(PointChargeHardness::Numeric)
                .unwrap_or_else(|| PointChargeHardness::Element(atom.element.clone()));
            let eta = resolve_point_charge_hardness(&gfn1, &hardness)?;
            for (i, pc) in environment.charges.iter().enumerate() {
                potential[a] +=
                    pc.charge * gfn1_pcem_gamma(atom.coord, pc.position_bohr, eta, mm_hardness[i]);
                let r = std::array::from_fn(|k| atom.coord[k] - pc.position_bohr[k]);
                let prefactor =
                    -pc.charge * gfn1_pcem_gamma_deriv_prefactor(r, eta, mm_hardness[i]);
                derivatives[a][i] = r.map(|x| x * prefactor);
            }
            core_energy += atom.nproton as f64 * potential[a];
        }
        Ok(Some(Self {
            potential,
            core_energy,
            derivatives,
            nsites,
        }))
    }

    /// `ao_to_atom` maps each AO index to the atom it sits on.
    ///
    /// Passed in rather than read from `mol.ao_data_flat`, because the Slater
    /// engine builds its own AO list from the parameter file and that list is
    /// longer than the Gaussian one whenever a shell has no STO-3G counterpart
    /// (sulfur and chlorine `3d`).
    pub fn apply(
        &self,
        ao_to_atom: &[usize],
        overlap: &Array2<f64>,
        hamiltonian: &mut Array2<f64>,
    ) {
        for ((mu, nu), h) in hamiltonian.indexed_iter_mut() {
            *h -= 0.5
                * overlap[(mu, nu)]
                * (self.potential[ao_to_atom[mu]] + self.potential[ao_to_atom[nu]]);
        }
    }

    /// Explicit field-position derivatives. For post-SCF dispersion the density
    /// includes its response matrix; the nuclear reference remains full Z.
    /// The overlap derivative is contracted in the host gradient loop.
    pub fn position_gradients(
        &self,
        mol: &Molecule,
        ao_to_atom: &[usize],
        density: &Array2<f64>,
        overlap: &Array2<f64>,
    ) -> (Vec<f64>, Vec<[f64; 3]>) {
        let mut charge = mol
            .atom
            .iter()
            .map(|a| a.nproton as f64)
            .collect::<Vec<_>>();
        for ((mu, nu), &p) in density.indexed_iter() {
            charge[ao_to_atom[mu]] -= p * overlap[(mu, nu)];
        }
        let mut qm = vec![0.0; 3 * mol.atom.len()];
        let mut mm = vec![[0.0; 3]; self.nsites];
        for (a, row) in self.derivatives.iter().enumerate() {
            for (i, d) in row.iter().enumerate() {
                for k in 0..3 {
                    let value = charge[a] * d[k];
                    qm[3 * a + k] += value;
                    mm[i][k] -= value;
                }
            }
        }
        (qm, mm)
    }
}
