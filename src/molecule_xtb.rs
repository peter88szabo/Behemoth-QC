use anyhow::Result;

use crate::hamiltonian::xtb_hamiltonian::{
    gfn1_energy_closed_shell, gfn1_energy_gradient_closed_shell, XtbEnergy, XtbParams,
};
use crate::molecule::{DiisError, InitialGuess, Molecule, ScfMixer};
use crate::optimizer::xtb_gfn1::XtbGfn1Objective;
use crate::optimizer::{geom_opt_internal_bfgs, GeomOptOptions, GeomOptResult};

pub struct XtbRunner<'a> {
    mol: &'a mut Molecule,
    params: XtbParams,
    verbosity: u8,
}

impl<'a> XtbRunner<'a> {
    pub fn set_diis(mut self, enabled: bool) -> Self {
        self.mol.method.use_diis = enabled;
        self
    }

    pub fn set_diis_max(mut self, max_vecs: usize) -> Self {
        self.mol.method.diis_max = max_vecs;
        self
    }

    pub fn set_level_shift(mut self, shift: f64) -> Self {
        self.mol.method.level_shift = shift;
        self
    }

    pub fn set_diis_damping(mut self, damping: f64) -> Self {
        self.mol.method.diis_damping = damping;
        self
    }

    pub fn set_diis_error(mut self, error: DiisError) -> Self {
        self.mol.method.diis_error = error;
        self
    }

    pub fn set_scf_mixer(mut self, mixer: ScfMixer) -> Self {
        self.mol.method.scf_mixer = mixer;
        self
    }

    pub fn set_atom_multipoles(mut self, enabled: bool) -> Self {
        self.mol.method.xtb_atom_multipoles = enabled;
        self
    }

    pub fn set_dipole_matrices(mut self, enabled: bool) -> Self {
        self.mol.method.xtb_dipole_matrices = enabled;
        self
    }

    pub fn set_broyden_beta(mut self, beta: f64) -> Self {
        self.mol.method.broyden_beta = beta;
        self
    }

    pub fn set_elec_temp(mut self, temp_k: f64) -> Self {
        self.mol.method.elec_temp = temp_k;
        self
    }

    pub fn set_initial_guess(mut self, guess: InitialGuess) -> Self {
        self.mol.method.initial_guess = guess;
        self
    }

    pub fn verbosity(mut self, verbosity: u8) -> Self {
        self.verbosity = verbosity;
        self
    }

    pub fn energy(self) -> Result<XtbEnergy> {
        gfn1_energy_closed_shell(self.mol, &self.params, self.verbosity)
    }

    pub fn energy_gradient(self) -> Result<(XtbEnergy, Vec<f64>)> {
        gfn1_energy_gradient_closed_shell(self.mol, &self.params, self.verbosity)
    }

    pub fn optimize(self, opts: GeomOptOptions) -> Result<GeomOptResult> {
        let mut obj = XtbGfn1Objective::new(self.mol.clone(), self.params.clone());
        let conn = obj.connectivity_model()?;
        let x0 = obj.x0();
        let res = geom_opt_internal_bfgs(x0, conn, &mut obj, opts)?;
        for i in 0..self.mol.natoms {
            let k = 3 * i;
            let c = [res.x[k], res.x[k + 1], res.x[k + 2]];
            self.mol.xyz[i] = c;
            self.mol.atom[i].coord = c;
        }
        Ok(res)
    }
}

impl Molecule {
    pub fn run_xtb(&mut self, params: XtbParams) -> XtbRunner<'_> {
        self.method.diis_error = DiisError::ChargeResidual;
        XtbRunner {
            mol: self,
            params,
            verbosity: 0,
        }
    }
}
