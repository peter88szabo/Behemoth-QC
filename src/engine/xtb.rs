//! GFN1 uses the built-in valence basis and element parameters.

use super::{Calculation, CalculationResult, Spin, Task};
use crate::hamiltonian::xtb_hamiltonian::{SpinPol, XtbParams};
use crate::molecule::{MethodModel, Molecule};
use anyhow::{ensure, Result};

impl Calculation {
    pub(super) fn xtb_spin(&self) -> SpinPol {
        match self.reference() {
            Spin::Restricted => SpinPol::Rhf,
            Spin::RestrictedOpenShell => SpinPol::Rohf,
            Spin::Unrestricted if self.control.xtb_total_charge => SpinPol::TotalChargeUhf,
            Spin::Unrestricted => SpinPol::Uhf,
            Spin::Auto => unreachable!(),
        }
    }

    pub(super) fn xtb(&self, m: &mut Molecule, task: Task) -> Result<CalculationResult> {
        let c = &self.control;
        if let Some(n) = c.max_iterations {
            m.method.max_scf_cycles = n
        }
        if let Some(v) = c.energy_tolerance {
            m.method.scf_energy_threshold = v
        }
        if let Some(v) = c.density_tolerance {
            m.method.scf_charge_threshold = v
        }
        let mut r = CalculationResult::empty(self, m)?;
        let params = XtbParams::from_default_gfn1_json_file()?;
        let runner = m
            .method(MethodModel::XtbGfn1(params))
            .set_spinpol(self.xtb_spin())
            .verbosity(0);
        let x = if task == Task::Gradient {
            let (x, g) = runner.get_xtb_energy_gradient()?;
            r.gradient(&g)?;
            x
        } else {
            runner.get_xtb_energy()?
        };
        ensure!(
            x.scf_report.converged,
            "GFN1 charge iterations did not converge"
        );
        r.energy_hartree = if task == Task::Gradient {
            x.total_free_energy_or_internal()
        } else {
            x.e_total
        };
        r.scf_cycles = Some(x.scf_iterations);
        Ok(r)
    }
}
