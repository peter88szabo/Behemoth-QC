//! Electrostatic equilibrium C-PCM and COSMO surfaces.

use super::{Calculation, CalculationResult, Method, Spin, Task};
use crate::hamiltonian::hartree_fock::*;
use crate::molecule::Molecule;
use crate::solvation::{self, ContinuumSolvation, CpcmOptions, PolarizableContinuum, Scaling};
use anyhow::{bail, ensure, Result};
use ndarray::Array2;

struct ScfData {
    energy: f64,
    density: Array2<f64>,
    cycles: usize,
    gradient: Option<Vec<[f64; 3]>>,
}

impl Calculation {
    fn continuum(&self) -> Result<CpcmOptions> {
        let raw = self.control.solvent.as_deref().unwrap_or("water");
        let (model, solvent) = raw.split_once('/').unwrap_or(("cpcm", raw));
        let scaling = match model.to_ascii_lowercase().as_str() {
            "cosmo" => Scaling::Cosmo,
            "cpcm" | "c-pcm" => Scaling::CPcm,
            _ => bail!("unknown continuum model {model}"),
        };
        let epsilon = match solvent.parse::<f64>() {
            Ok(x) => x,
            Err(_) => solvation::cpcm::dielectric_constant(solvent)?,
        };
        ensure!(
            epsilon.is_finite() && epsilon > 1.0,
            "solvent permittivity must exceed one"
        );
        Ok(CpcmOptions {
            epsilon,
            scaling,
            ..Default::default()
        })
    }

    pub(super) fn validate_solvent(&self) -> Result<()> {
        self.continuum()?;
        ensure!(
            matches!(self.method, Method::HartreeFock | Method::Dft(_))
                && self.method.fixed_basis().is_none()
                && self.reference() != Spin::RestrictedOpenShell,
            "continuum solvents require ordinary HF or KS references"
        );
        ensure!(
            self.excitations.is_none() && !self.control.dipole && !self.control.orbitals,
            "request a ground-state energy or derivative for a solvated system"
        );
        Ok(())
    }

    fn solvent_scf(&self, m: &mut Molecule, gradient: bool) -> Result<ScfData> {
        macro_rules! evaluate {
            ($energy:expr, $gradient:expr, $field:ident) => {{
                let (s, g) = if gradient {
                    let r = $gradient?;
                    (r.$field, Some(r.gradient))
                } else {
                    ($energy?, None)
                };
                ensure!(s.converged, "solvent SCF did not converge");
                Ok(ScfData {
                    energy: s.total_energy,
                    density: s.density,
                    cycles: s.iterations,
                    gradient: g,
                })
            }};
        }
        let u = self.reference() == Spin::Unrestricted;
        #[cfg(feature = "libxc")]
        if self.method.uses_dft() {
            let opt = self.ks_options(m)?;
            let spec = self.ks_spec();
            if u {
                return evaluate!(
                    m.density_functional_unrestricted_libxc(&opt, spec),
                    m.density_functional_unrestricted_libxc_gradient(&opt, spec),
                    uks
                );
            }
            return evaluate!(
                m.density_functional_closed_shell_libxc(&opt, spec),
                m.density_functional_closed_shell_libxc_gradient(&opt, spec),
                rks
            );
        }
        let opt = self.hf_options();
        if u {
            return evaluate!(
                unrestricted_hartree_fock(m, &opt),
                unrestricted_hartree_fock_gradient(m, &opt),
                uhf
            );
        }
        evaluate!(
            restricted_hartree_fock(m, &opt),
            restricted_hartree_fock_gradient(m, &opt),
            rhf
        )
    }

    pub(super) fn solvated(&self, m: &mut Molecule, task: Task) -> Result<CalculationResult> {
        let mut r = CalculationResult::empty(self, m)?;
        let o = self.continuum()?;
        let sol = ContinuumSolvation::new(m, o.clone())?;
        let rep = RhfBasisRepresentation::Spherical;
        let model = match o.scaling {
            Scaling::CPcm => "C-PCM",
            Scaling::Cosmo => "COSMO",
        };
        let mut cycles = 0;
        let out = sol.solve(m, rep, |work, env| {
            solvation::install(
                work,
                env,
                PolarizableContinuum {
                    model,
                    epsilon: o.epsilon,
                },
            );
            let s = self.solvent_scf(work, false)?;
            cycles += s.cycles;
            Ok((s.energy, s.density))
        })?;
        ensure!(out.converged, "surface charges did not converge");
        r.energy_hartree = out.free_energy;
        if task == Task::Gradient {
            let mut work = m.clone();
            let field = sol.environment(&out.charges)?;
            solvation::install(
                &mut work,
                Some(&field),
                PolarizableContinuum {
                    model,
                    epsilon: o.epsilon,
                },
            );
            let mut s = self.solvent_scf(&mut work, true)?;
            cycles += s.cycles;
            let surface = sol.gradient(&mut work, rep, &s.density, &out.charges)?;
            let mut g = s.gradient.take().expect("gradient requested");
            for (v, d) in g.iter_mut().zip(surface) {
                for k in 0..3 {
                    v[k] += d[k]
                }
            }
            r.gradient_hartree_per_bohr = Some(g);
        }
        r.scf_cycles = Some(cycles);
        Ok(r)
    }
}
