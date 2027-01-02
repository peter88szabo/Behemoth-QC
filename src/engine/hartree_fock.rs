//! Restricted, open-shell and unrestricted Hartree–Fock drivers.
//! Geometry-only corrections are added once to the total surface.

use super::{Calculation, CalculationResult, Method, Spin, Task};
use crate::dispersion::{evaluate_molecular_corrections, molecular_correction_hessian};
use crate::hamiltonian::hartree_fock::*;
use crate::molecule::Molecule;
use crate::properties::dipolemoment::ab_initio_dipole_moment;
use anyhow::{ensure, Result};
use ndarray::Array2;

impl Calculation {
    pub(super) fn hf_options(&self) -> RhfOptions {
        let c = &self.control;
        let mut o = RhfOptions {
            basis_representation: RhfBasisRepresentation::Spherical,
            eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
            two_electron_mode: if self.fitted() {
                HartreeFockTwoElectronMode::Rijk(self.jk_options())
            } else {
                HartreeFockTwoElectronMode::Exact
            },
            use_integral_direct_fock: c.direct,
            rijk_start_for_direct: c.ri_jk != Some(false),
            retain_ao_eri_tensor: !self.fitted()
                && !c.direct
                && (self.excitations.is_some()
                    // RHF already keeps symmetry-packed AO integrals.
                    // Conventional closed-shell MP2 consumes these directly.
                    // A second dense array of n^4 doubles would dominate RAM.
                    || (matches!(self.method, Method::Mp2 { fitted: false })
                        && self.reference() != Spin::Restricted)
                    || matches!(
                        self.method,
                        Method::Ccsd { fitted: false, .. } | Method::DirectRpa
                    )),
            scf_direct_minimisation_fallback: true,
            max_memory_mb: c.memory_mb,
            verbosity: 0,
            ..Default::default()
        };
        if let Some(acc) = c.accelerator {
            o.scf_accelerator = acc;
            o.use_diis = matches!(
                acc,
                crate::solver::restricted_scf::ScfAcceleratorKind::Diis
                    | crate::solver::restricted_scf::ScfAcceleratorKind::AdaptiveDiis
            );
        }
        if let Some(n) = c.diis_subspace {
            o.diis_subspace = n;
        }
        if let Some(d) = c.damping {
            o.density_damping = d;
        }
        if let Some(v) = c.max_iterations {
            o.max_iterations = v
        }
        if let Some(v) = c.energy_tolerance {
            o.energy_tolerance = v
        }
        if let Some(v) = c.density_tolerance {
            o.density_tolerance = v
        }
        if let Some(v) = c.orbital_tolerance {
            o.orbital_gradient_tolerance = v
        }
        o
    }

    pub(super) fn dipole(
        &self,
        m: &mut Molecule,
        result: &mut CalculationResult,
        a: &Array2<f64>,
        b: Option<&Array2<f64>>,
    ) -> Result<()> {
        if self.control.dipole {
            // The restricted density contains two electrons per occupied MO.
            let half;
            let (alpha, beta) = if let Some(b) = b {
                (a, b)
            } else {
                half = a * 0.5;
                (&half, &half)
            };
            result.dipole_au = Some(
                ab_initio_dipole_moment(m, RhfBasisRepresentation::Spherical, alpha, beta)?
                    .mu_total,
            );
        }
        Ok(())
    }

    pub(super) fn hf(&self, m: &mut Molecule, task: Task) -> Result<CalculationResult> {
        let options = self.hf_options();
        let corrections = self.corrections(m)?;
        let delta = evaluate_molecular_corrections(m, &corrections)?;
        if task == Task::Hessian {
            let mut h = match self.reference() {
                Spin::Restricted => restricted_hartree_fock_hessian(m, &options)?,
                Spin::Unrestricted => unrestricted_hartree_fock_hessian(m, &options)?,
                Spin::RestrictedOpenShell => {
                    restricted_open_shell_hartree_fock_hessian(m, &options)?
                }
                Spin::Auto => unreachable!(),
            };
            h.hessian += &molecular_correction_hessian(m, &corrections)?;
            h.total_energy += delta.energy;
            return self.hessian_result(m, h);
        }
        let mut result = CalculationResult::empty(self, m)?;
        let (energy, iterations, converged) = match self.reference() {
            Spin::Restricted => {
                let scf = if task == Task::Gradient {
                    let g = restricted_hartree_fock_gradient(m, &options)?;
                    result.gradient_hartree_per_bohr = Some(g.gradient);
                    g.rhf
                } else {
                    restricted_hartree_fock(m, &options)?
                };
                if self.control.orbitals {
                    result.orbital_block(
                        "restricted",
                        scf.occupied_orbitals,
                        &scf.orbital_energies,
                        &scf.molecular_orbitals,
                    );
                }
                self.dipole(m, &mut result, &scf.density, None)?;
                (scf.total_energy, scf.iterations, scf.converged)
            }
            Spin::Unrestricted => {
                let scf = if task == Task::Gradient {
                    let g = unrestricted_hartree_fock_gradient(m, &options)?;
                    result.gradient_hartree_per_bohr = Some(g.gradient);
                    g.uhf
                } else {
                    unrestricted_hartree_fock(m, &options)?
                };
                if self.control.orbitals {
                    result.orbital_block(
                        "alpha",
                        scf.alpha_electrons,
                        &scf.alpha_orbital_energies,
                        &scf.alpha_molecular_orbitals,
                    );
                    result.orbital_block(
                        "beta",
                        scf.beta_electrons,
                        &scf.beta_orbital_energies,
                        &scf.beta_molecular_orbitals,
                    );
                }
                self.dipole(m, &mut result, &scf.alpha_density, Some(&scf.beta_density))?;
                (scf.total_energy, scf.iterations, scf.converged)
            }
            Spin::RestrictedOpenShell => {
                let scf = if task == Task::Gradient {
                    let g = restricted_open_shell_hartree_fock_gradient(m, &options)?;
                    result.gradient_hartree_per_bohr = Some(g.gradient);
                    g.rohf
                } else {
                    restricted_open_shell_hartree_fock(m, &options)?
                };
                self.dipole(m, &mut result, &scf.alpha_density, Some(&scf.beta_density))?;
                (scf.total_energy, scf.iterations, scf.converged)
            }
            Spin::Auto => unreachable!(),
        };
        ensure!(
            converged,
            "Hartree–Fock did not converge after {iterations} cycles"
        );
        result.energy_hartree = energy + delta.energy;
        result.scf_cycles = Some(iterations);
        if let Some(g) = result.gradient_hartree_per_bohr.as_mut() {
            for (row, d) in g.iter_mut().zip(delta.gradient) {
                for axis in 0..3 {
                    row[axis] += d[axis]
                }
            }
        }
        Ok(result)
    }
}
