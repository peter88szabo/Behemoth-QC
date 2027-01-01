//! Converting a Cartesian Hessian into mass-weighted molecular vibrations.
//! A requested numerical force constant is the central difference of analytic
//! gradients, with a fixed basis, step in bohr and atom ordering.

use super::{
    geometry::set_coords, results::rows, Calculation, CalculationResult, Method, Task,
    Thermochemistry, Vibrations,
};
use crate::correlation::mp2::Pt2Hessian;
use crate::hamiltonian::hartree_fock::HfHessianResult;
use crate::molecule::{detect_linear, Molecule};
use crate::normalmode::{fd_hessian, ir_intensity, normal_modes, thermofuncs};
use anyhow::{ensure, Context, Result};
use ndarray::Array2;

impl Calculation {
    pub(super) fn hessian_result(
        &self,
        m: &Molecule,
        h: HfHessianResult,
    ) -> Result<CalculationResult> {
        let mut r = CalculationResult::empty(self, m)?;
        r.energy_hartree = h.total_energy;
        self.force_constants(m, &mut r, &h.hessian, Some(&h.dipole_derivatives))?;
        Ok(r)
    }

    pub(super) fn pt_hessian(
        &self,
        m: &Molecule,
        r: &mut CalculationResult,
        h: Pt2Hessian,
    ) -> Result<()> {
        r.energy_hartree = h.energy.total;
        r.reference_energy_hartree = Some(h.energy.reference);
        self.force_constants(m, r, &h.hessian, Some(&h.dipole_derivatives))
    }

    /// A single selector for standalone jobs and for the ground surface of
    /// spectroscopy. Only a capability check or an explicit user choice can
    /// select gradient differences. Never hide an analytical solver error.
    pub(super) fn ground_force_constants(&self, m: &mut Molecule) -> Result<CalculationResult> {
        if let Some(reason) = self.difference_reason(m)? {
            return self.numerical_force_constants(m, reason);
        }
        self.single(m, Task::Hessian)
    }

    /// Check capabilities before a single evaluation. A convergence failure
    /// in an analytical driver must be reported directly to the caller.
    pub(super) fn difference_reason(&self, m: &Molecule) -> Result<Option<String>> {
        if self.control.numerical_hessian {
            return Ok(Some("explicit request".into()));
        }
        if self.excitations.is_some() {
            return self.excited_difference_reason(m);
        }
        if matches!(self.method, Method::Gfn1Xtb) {
            return Ok(Some("GFN1-xTB gradient differences".into()));
        }
        if self.control.solvent.is_some() {
            return Ok(Some("continuum gradient differences".into()));
        }
        #[cfg(feature = "libxc")]
        match self.method {
            Method::Dft(_) => {
                let options = self.ks_options(m)?;
                if let Err(e) = crate::correlation::dft::hessian::check_libxc_hessian_model(
                    m,
                    &options,
                    self.ks_spec(),
                ) {
                    return Ok(Some(e.to_string()));
                }
            }
            Method::DoubleHybrid(method) if !method.supports_analytical_hessian()? => {
                return Ok(Some(
                    "the selected functional lacks a required derivative".into(),
                ))
            }
            _ => {}
        }
        Ok(None)
    }

    pub(super) fn numerical_force_constants(
        &self,
        m: &mut Molecule,
        reason: String,
    ) -> Result<CalculationResult> {
        let mut r = self.single(m, Task::Gradient)?;
        let xyz = m.xyz.as_flattened().to_vec();
        let mut displaced = m.clone();
        let h = fd_hessian::numerical_hessian_from_gradients(
            &xyz,
            self.control.displacement_bohr,
            0,
            |x| {
                set_coords(&mut displaced, x)?;
                self.single(&mut displaced, Task::Gradient)?.flat_gradient()
            },
        )?;
        r.warnings.push(format!(
            "Numerical Hessian ({reason}), step {} bohr",
            self.control.displacement_bohr
        ));
        self.force_constants(m, &mut r, &h, None)?;
        Ok(r)
    }

    /// Differentiate the *molecular* dipole along each retained normal mode.
    /// The zero-field reference density alone misses orbital relaxation for
    /// second-order methods. Reuse the relaxed density from their gradients.
    fn numerical_ir(&self, m: &Molecule, modes: &Array2<f64>) -> Result<Vec<f64>> {
        let coords = m.xyz.as_flattened();
        let step = ir_intensity::DEFAULT_IR_FD_STEP_Q;
        if matches!(self.method, Method::Gfn1Xtb) {
            let params =
                crate::hamiltonian::xtb_hamiltonian::XtbParams::from_default_gfn1_json_file()?;
            return ir_intensity::ir_intensities_fd_xtb(
                m,
                &params,
                self.xtb_spin(),
                coords,
                modes,
                step,
                0,
            );
        }
        let mut job = self.clone();
        job.control.dipole = true;
        job.task = match job.method {
            _ if job.excitations.is_some() => Task::Gradient,
            Method::Mp2 { .. } | Method::DoubleHybrid(_) => Task::Gradient,
            _ => Task::Energy,
        };
        let mut displaced = m.clone();
        ir_intensity::ir_intensities_fd(coords, modes, step, |x| {
            set_coords(&mut displaced, x)?;
            job.single(&mut displaced, job.task)?
                .dipole_au
                .context("missing dipole for a displaced geometry")
        })
    }

    pub(super) fn force_constants(
        &self,
        m: &Molecule,
        r: &mut CalculationResult,
        h: &Array2<f64>,
        dipole: Option<&Array2<f64>>,
    ) -> Result<()> {
        ensure!(
            h.dim() == (3 * m.natoms, 3 * m.natoms) && h.iter().all(|v| v.is_finite()),
            "invalid molecular Hessian"
        );
        r.hessian_hartree_per_bohr2 = Some(rows(h));
        r.hessian_kind = Some(
            if dipole.is_some() {
                "analytical"
            } else {
                "numerical"
            }
            .into(),
        );
        if self.task != Task::Frequencies {
            return Ok(());
        }
        let xyz = m.xyz.as_flattened();
        let linear = detect_linear(xyz, 1.0e-6);
        let nm = normal_modes(&m.mass, h, linear, xyz)?;
        // Projection leaves five or six null vectors. Remove precisely those
        // vectors, retaining genuine negative modes on a saddle point.
        let mut indices: Vec<_> = (0..xyz.len()).collect();
        indices.sort_by(|&i, &j| {
            nm.frequencies_au[i]
                .abs()
                .total_cmp(&nm.frequencies_au[j].abs())
        });
        indices.drain(..if linear { 5 } else { 6 });
        indices.sort_unstable();
        let pick = |v: &[f64]| indices.iter().map(|&i| v[i]).collect::<Vec<_>>();
        let all_frequencies = thermofuncs::freqs_au_to_cm1(&nm.frequencies_au);
        let frequencies = pick(&all_frequencies);
        let modes = indices
            .iter()
            .map(|&i| nm.modes.column(i).to_vec())
            .collect();
        let ir = if let Some(j) = dipole {
            Some(pick(&ir_intensity::ir_intensities_analytic(&nm.modes, j)?))
        } else if self.control.solvent.is_some() {
            r.warnings
                .push("Continuum IR intensities are unavailable".into());
            None
        } else {
            let physical = nm.modes.select(ndarray::Axis(1), &indices);
            Some(self.numerical_ir(m, &physical)?)
        };
        let zpe = indices
            .iter()
            .map(|&i| nm.frequencies_au[i].max(0.) * 0.5)
            .sum();
        if frequencies.iter().any(|f| *f < -5.0) {
            r.warnings
                .push("Imaginary modes excluded from the zero point and thermal sums".into());
        }
        let c = &self.control;
        let thermo = if c.thermochemistry {
            let positive = nm
                .positive_indices
                .iter()
                .map(|&i| all_frequencies[i])
                .collect::<Vec<_>>();
            let brot = thermofuncs::brot_from_coords(&m.xyz, &m.mass);
            // The rigid-rotor partition function is divided by sigma. Inferring
            // it here, after any optimization, adds RT ln(sigma) to G relative
            // to sigma = 1 without changing the vibrational eigenvalues.
            let sigma = match c.rotational_symmetry {
                0 => crate::normalmode::inertia::rotational_symmetry_number(&m.xyz, &m.mass),
                explicit => explicit,
            };
            let t = thermofuncs::eval_thermo(
                &positive,
                &brot,
                sigma as f64,
                m.mass.iter().sum(),
                self.multiplicity as f64,
                c.temperature_k,
                c.pressure_pa,
                c.qrrho_cutoff_cm1,
            );
            Some(Thermochemistry {
                rotational_symmetry: sigma,
                qrrho_cutoff_cm1: c.qrrho_cutoff_cm1,
                temperature_k: c.temperature_k,
                pressure_pa: c.pressure_pa,
                enthalpy_correction_hartree: t.htot,
                gibbs_correction_hartree: t.gtot,
                entropy_j_mol_k: t.stot * 2_625_499.639,
            })
        } else {
            None
        };
        r.vibrations = Some(Vibrations {
            frequencies_cm1: frequencies,
            modes,
            zero_point_hartree: zpe,
            ir_intensities_km_mol: ir,
            thermochemistry: thermo,
        });
        Ok(())
    }
}
