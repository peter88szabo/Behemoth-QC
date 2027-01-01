//! Adapter: use the crate’s **GFN1-xTB** implementation as an optimizer `Objective`.
//!
//! The objective now provides analytic gradients, but you can still wrap it with
//! `optimizer::FiniteDifference` to benchmark the analytic derivatives against
//! numerical ones.
//!
//! Usage sketch:
//! ```ignore
//! use Behemoth::hamiltonian::xtb_hamiltonian::XtbParams;
//! use Behemoth::optimizer::{FiniteDifference, GeomOptOptions, geom_opt_internal_bfgs};
//! use Behemoth::optimizer::internal_coords::ConnectivityModel;
//! use Behemoth::optimizer::xtb_gfn1::XtbGfn1Objective;
//!
//! let mut obj = XtbGfn1Objective::new(molecule, xtb_params);
//! let conn = obj.connectivity_model()?;
//! let x0 = obj.x0();
//!
//! let mut fd = FiniteDifference::new(&mut obj, 1e-4);
//! let res = geom_opt_internal_bfgs(x0, conn, &mut fd, GeomOptOptions::default())?;
//! println!("E = {}", res.energy);
//! ```

use anyhow::{bail, Result};

use crate::hamiltonian::xtb_hamiltonian::{
    gfn1_energy_closed_shell, gfn1_energy_gradient_closed_shell, gfn1_energy_gradient_rohf,
    gfn1_energy_gradient_spin_separated_charge_uhf, gfn1_energy_gradient_total_charge_uhf,
    XtbParams,
};
use crate::molecule::{Molecule, ScfMixer};
use crate::optimizer::internal_coords::ConnectivityModel;
use crate::optimizer::traits::Objective;

/// `Objective` wrapper for the crate’s GFN1-xTB implementation.
#[derive(Debug)]
pub struct XtbGfn1Objective {
    mol: Molecule,
    params: XtbParams,
    uhf_mode: Option<UhfMode>,
}

#[derive(Debug, Clone, Copy)]
enum UhfMode {
    SpinSeparatedCharge,
    TotalCharge,
}

impl XtbGfn1Objective {
    /// Create a new GFN1-xTB objective from an existing `Molecule`.
    ///
    /// Notes:
    /// - Coordinates in `Molecule` are assumed to be **bohr** (as used throughout this crate).
    /// - `mol.multi == 1` uses closed-shell; `mol.multi > 1` uses ROHF for energy/gradient.
    pub fn new(mol: Molecule, params: XtbParams) -> Self {
        Self {
            mol,
            params,
            uhf_mode: None,
        }
    }

    /// Create a new GFN1-xTB objective using spin-separated-charge UHF.
    pub fn new_uhf(mol: Molecule, params: XtbParams) -> Self {
        Self {
            mol,
            params,
            uhf_mode: Some(UhfMode::SpinSeparatedCharge),
        }
    }

    /// Create a new GFN1-xTB objective using total-charge UHF.
    pub fn new_total_charge_uhf(mol: Molecule, params: XtbParams) -> Self {
        Self {
            mol,
            params,
            uhf_mode: Some(UhfMode::TotalCharge),
        }
    }

    /// Set the SCF mixer used by this objective.
    pub fn set_scf_mixer(&mut self, mixer: ScfMixer) -> &mut Self {
        self.mol.method.scf_mixer = mixer;
        self
    }

    /// Set the maximum DIIS history length used by this objective.
    pub fn set_diis_max(&mut self, max_vecs: usize) -> &mut Self {
        self.mol.method.diis_max = max_vecs;
        self
    }

    /// Set the SCF electronic-energy convergence threshold.
    pub fn set_scf_energy_threshold(&mut self, threshold: f64) -> &mut Self {
        self.mol.method.scf_energy_threshold = threshold;
        self
    }

    /// Set the SCF charge RMS convergence threshold.
    pub fn set_scf_charge_threshold(&mut self, threshold: f64) -> &mut Self {
        self.mol.method.scf_charge_threshold = threshold;
        self
    }

    /// Set the normal xTB charge damping new-charge weight.
    pub fn set_scf_damping(&mut self, damping: f64) -> &mut Self {
        self.mol.method.scf_damping = damping;
        self
    }

    /// Set the emergency xTB charge damping used by retrying drivers.
    pub fn set_emergency_scf_damping(&mut self, damping: f64) -> &mut Self {
        self.mol.method.emergency_scf_damping = damping;
        self
    }

    /// Set the virtual-orbital level shift used by iterative xTB SCF diagonalizations.
    pub fn set_level_shift(&mut self, shift: f64) -> &mut Self {
        self.mol.method.level_shift = shift;
        self
    }

    /// Set the electronic temperature used for Fermi occupations.
    pub fn set_elec_temp(&mut self, temp_k: f64) -> &mut Self {
        self.mol.method.elec_temp = temp_k;
        self
    }

    /// Set the maximum number of SCF cycles used by this objective.
    pub fn set_max_scf_cycles(&mut self, cycles: usize) -> &mut Self {
        self.mol.method.max_scf_cycles = cycles;
        self
    }

    /// Set the Broyden beta used when the SCF mixer is Broyden.
    pub fn set_broyden_beta(&mut self, beta: f64) -> &mut Self {
        self.mol.method.broyden_beta = beta;
        self
    }

    /// Return the optimizer’s coordinate vector `x` (bohr) for the current geometry.
    pub fn x0(&self) -> Vec<f64> {
        let mut x = Vec::with_capacity(3 * self.mol.natoms);
        for c in &self.mol.xyz {
            x.push(c[0]);
            x.push(c[1]);
            x.push(c[2]);
        }
        x
    }

    /// Element labels for the current molecule, in atom order.
    pub fn element_labels(&self) -> Vec<String> {
        self.mol.atom.iter().map(|a| a.element.clone()).collect()
    }

    /// Atomic masses in amu, in atom order.
    pub fn masses_amu(&self) -> Vec<f64> {
        self.mol.mass.clone()
    }

    /// Build the connectivity model.
    pub fn connectivity_model(&self) -> Result<ConnectivityModel> {
        let nat = self.mol.natoms;
        let mut rcov_disp = Vec::with_capacity(nat);
        for atom in &self.mol.atom {
            let t = self.params.attyp_from_label(&atom.element)?;
            rcov_disp.push(self.params.rcov_disp[t]);
        }
        Ok(ConnectivityModel {
            rcov_disp,
            kcn: self.params.kcn,
            facmin: 0.6,
        })
    }

    fn set_x(&mut self, x: &[f64]) -> Result<()> {
        if x.len() != 3 * self.mol.natoms {
            bail!(
                "XtbGfn1Objective: x length mismatch: x={} expected={}",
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

impl Objective for XtbGfn1Objective {
    fn energy(&mut self, x: &[f64]) -> Result<f64> {
        self.set_x(x)?;
        let e = if self.mol.multi > 1 {
            let (e, _g) = match self.uhf_mode {
                Some(UhfMode::SpinSeparatedCharge) => {
                    gfn1_energy_gradient_spin_separated_charge_uhf(&self.mol, &self.params, 0)?
                }
                Some(UhfMode::TotalCharge) => {
                    gfn1_energy_gradient_total_charge_uhf(&self.mol, &self.params, 0)?
                }
                None => gfn1_energy_gradient_rohf(&self.mol, &self.params, 0)?,
            };
            e
        } else {
            gfn1_energy_closed_shell(&self.mol, &self.params, 0)?
        };
        Ok(e.total_free_energy_or_internal())
    }

    fn gradient(&mut self, x: &[f64], grad: &mut [f64]) -> Result<()> {
        let _ = self.energy_gradient(x, grad)?;
        Ok(())
    }

    fn energy_gradient(&mut self, x: &[f64], grad: &mut [f64]) -> Result<f64> {
        if grad.len() != x.len() {
            bail!(
                "XtbGfn1Objective: gradient length mismatch: grad={} expected={}",
                grad.len(),
                x.len()
            );
        }
        self.set_x(x)?;
        let (e, g) = if self.mol.multi > 1 {
            match self.uhf_mode {
                Some(UhfMode::SpinSeparatedCharge) => {
                    gfn1_energy_gradient_spin_separated_charge_uhf(&self.mol, &self.params, 0)?
                }
                Some(UhfMode::TotalCharge) => {
                    gfn1_energy_gradient_total_charge_uhf(&self.mol, &self.params, 0)?
                }
                None => gfn1_energy_gradient_rohf(&self.mol, &self.params, 0)?,
            }
        } else {
            gfn1_energy_gradient_closed_shell(&self.mol, &self.params, 0)?
        };
        grad.copy_from_slice(&g);
        Ok(e.total_free_energy_or_internal())
    }
}
