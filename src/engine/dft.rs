//! Kohn–Sham and ground-state double-hybrid job handling.
//! The JK and perturbative fits are selected independently so that disabling
//! one never changes the Hamiltonian used by the other.

use super::{method::normalize, Calculation, CalculationResult, Method, Spin, Task};
use crate::correlation::dft::{
    functionals::libxc_semilocal_family, named_libxc_method, range_separated_methods,
    DftTwoElectronMode, RksOptions,
};
use crate::correlation::double_hybrid as dh;
use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfEriAlgorithm};
use crate::molecule::Molecule;
use anyhow::{ensure, Result};

impl Calculation {
    pub(super) fn ks_spec(&self) -> &str {
        let f = self.method.name();
        if normalize(f) == "pbeh3c" {
            return "pbeh-3c";
        }
        named_libxc_method(f).unwrap_or(f)
    }

    /// Only the response has this restriction. Ground-state jobs retain
    /// their ordinary JK policy. Check the assembled functional so raw
    /// LibXC names and short method names follow the same path.
    pub(super) fn response_needs_exact_exchange(&self) -> bool {
        use crate::correlation::dft::functionals::{
            LibxcAssembledMgga, LibxcHybridGga, LibxcSemilocalFamily::*,
        };
        if !matches!(self.method, Method::Dft(_)) {
            return false;
        }
        let spec = self.ks_spec();
        match libxc_semilocal_family(spec) {
            Ok(HybridGga) => {
                LibxcHybridGga::new_for_scf(spec).is_ok_and(|f| f.range_separation().is_some())
            }
            Ok(HybridMgga) => {
                LibxcAssembledMgga::for_response(spec).is_ok_and(|(_, _, range)| range.is_some())
            }
            // Invalid functionals are diagnosed by validate_xc.
            _ => false,
        }
    }

    pub(super) fn ks_options(&self, m: &Molecule) -> Result<RksOptions> {
        let c = &self.control;
        let mut o = RksOptions {
            basis_representation: RhfBasisRepresentation::Spherical,
            eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
            two_electron_mode: if self.fitted() {
                DftTwoElectronMode::Rijk(self.reference_jk_options(m))
            } else {
                DftTwoElectronMode::Exact
            },
            use_integral_direct_fock: c.direct,
            rijk_start_for_direct: c.ri_jk != Some(false),
            max_memory_mb: c.memory_mb,
            grid: c.grid.clone(),
            grid_response: true,
            scf_direct_minimisation_fallback: true,
            molecular_corrections: self.corrections(m)?,
            functional_display_name: Some(self.method.name().to_owned()),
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
        if let Some(grid) = &c.nonlocal_grid {
            o.nonlocal.grid = grid.clone();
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
        if let Some(recipe) = range_separated_methods::resolve(self.method.name()) {
            recipe.configure(&mut o)?;
        }
        Ok(o)
    }

    pub(super) fn validate_dft(&self, m: &Molecule) -> Result<()> {
        self.ks_options(m)?.validate()?;
        if let Method::DoubleHybrid(_) = self.method {
            ensure!(
                self.reference() == Spin::Restricted || !self.fitted(),
                "UKS double hybrids need NoRIJK for their SCF. The PT2 fit remains available"
            );
            self.pair_auxiliary(m)?;
        } else {
            // Validate explicit LibXC expressions in the same parser used by
            // the SCF. The PBEh-3c composite has a separate implementation.
            let spec = self.ks_spec();
            if spec == "pbeh-3c" {
                ensure!(
                    self.excitations.is_none() || self.task == Task::Energy,
                    "PBEh-3c supports vertical spectra but lacks the third derivative for excited-state forces"
                );
                crate::correlation::dft::functionals::Pbeh3cGga::new()?;
            } else {
                self.validate_xc(spec)?;
            }
        }
        Ok(())
    }

    /// Plain GGA evaluation has no separate nonlocal integrator. A GGA
    /// that also declares VV10 therefore returns a semilocal approximation.
    /// This does not apply to the dedicated nonlocal hybrid SCF adapters.
    pub(super) fn note_xc_approximation(&self, result: &mut CalculationResult) -> Result<()> {
        use crate::correlation::dft::functionals::{LibxcAssembledGga, LibxcSemilocalFamily};
        if !matches!(self.method, Method::Dft(_)) {
            return Ok(());
        }
        let spec = self.ks_spec();
        if spec != "pbeh-3c" && matches!(libxc_semilocal_family(spec)?, LibxcSemilocalFamily::Gga) {
            if let LibxcAssembledGga::Single(f) = LibxcAssembledGga::parse(spec)? {
                if f.vv10_parameters()?.is_some() {
                    result.warnings.push(format!("{spec} uses the semilocal LibXC part only. The nonlocal VV10 energy and its derivatives are omitted."));
                }
            }
        }
        Ok(())
    }

    /// Require the same LibXC assembly and derivative order as the requested
    /// calculation. A ground-state Hessian needs the kernel. A TDDFT gradient
    /// also differentiates that kernel, which some functionals cannot supply.
    fn validate_xc(&self, spec: &str) -> Result<()> {
        use crate::correlation::dft::functionals::{
            GgaThirdDerivativeFunctional, LdaThirdDerivativeFunctional, LibxcAssembledGga,
            LibxcAssembledHybridMgga, LibxcAssembledLda, LibxcAssembledMgga, LibxcHybridGga,
            LibxcSemilocalFamily::*, MggaThirdDerivativeFunctional,
        };
        let response = self.excitations.is_some();
        ensure!(
            !(response && self.control.direct),
            "TDDFT and TDA need retained integrals. Omit `direct_scf` in @scf"
        );
        // The conventional range-separated response contracts separate
        // short- and long-range tensors. A full-range JK fit cannot replace
        // them. Check the actual LibXC coefficients, including raw XC IDs.
        let check_kernel = |range: bool| -> Result<()> {
            ensure!(
                !(range && self.control.direct),
                "range-separated exchange needs stored or fitted integrals. Omit `direct_scf` in @scf"
            );
            ensure!(
                !(response && range && self.fitted()),
                "range-separated TDDFT and TDA need exact response integrals. Use NoRIJK and integrals = exact"
            );
            Ok(())
        };
        let kxc = match libxc_semilocal_family(spec)? {
            Lda => match LibxcAssembledLda::parse(spec)? {
                LibxcAssembledLda::Single(f) => f.supports_third_derivatives(),
                LibxcAssembledLda::Pair(f) => f.supports_third_derivatives(),
            },
            Gga => match LibxcAssembledGga::parse(spec)? {
                // The plain GGA driver uses the semilocal LibXC part for
                // both the ground state and its response. Flag any omitted
                // VV10 contribution in the result (including JSON).
                LibxcAssembledGga::Single(f) => f.supports_third_derivatives(),
                LibxcAssembledGga::Pair(f) => f.supports_third_derivatives(),
            },
            HybridGga => {
                let f = LibxcHybridGga::new_for_scf(spec)?;
                check_kernel(f.range_separation().is_some())?;
                ensure!(
                    !response || f.vv10_parameters()?.is_none(),
                    "nonlocal response unavailable for {spec}"
                );
                f.supports_third_derivatives()
            }
            HybridMgga if !response => {
                LibxcAssembledHybridMgga::parse_for_scf(spec)?;
                return Ok(());
            }
            Mgga | HybridMgga => {
                let (f, _, range) = LibxcAssembledMgga::for_response(spec)?;
                check_kernel(range.is_some())?;
                if self.reference() == Spin::Unrestricted {
                    f.supports_third_derivatives()
                } else {
                    f.supports_restricted_third_derivatives()
                }
            }
        };
        ensure!(
            !response || self.task == Task::Energy || kxc,
            "a state gradient needs third XC derivatives (KXC), unavailable for {spec}. Use a vertical energy or a different functional"
        );
        Ok(())
    }

    pub(super) fn ks(&self, m: &mut Molecule, task: Task) -> Result<CalculationResult> {
        let o = self.ks_options(m)?;
        let spec = self.ks_spec();
        let u = self.reference() == Spin::Unrestricted;
        if task == Task::Hessian {
            let h = if u {
                m.density_functional_unrestricted_libxc_hessian(&o, spec)?
            } else {
                m.density_functional_closed_shell_libxc_hessian(&o, spec)?
            };
            return self.hessian_result(m, h);
        }
        let mut result = CalculationResult::empty(self, m)?;
        let pbeh = spec == "pbeh-3c";
        let (energy, iterations, points, converged) = if u {
            let scf = if task == Task::Gradient {
                let g = if pbeh {
                    m.density_functional_unrestricted_pbeh_3c_gradient(&o)?
                } else {
                    m.density_functional_unrestricted_libxc_gradient(&o, spec)?
                };
                result.gradient_hartree_per_bohr = Some(g.gradient);
                g.uks
            } else if pbeh {
                m.density_functional_unrestricted_pbeh_3c(&o)?
            } else {
                m.density_functional_unrestricted_libxc(&o, spec)?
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
            (
                scf.total_energy,
                scf.iterations,
                scf.grid_points,
                scf.converged,
            )
        } else {
            let scf = if task == Task::Gradient {
                let g = if pbeh {
                    m.density_functional_closed_shell_pbeh_3c_gradient(&o)?
                } else {
                    m.density_functional_closed_shell_libxc_gradient(&o, spec)?
                };
                result.gradient_hartree_per_bohr = Some(g.gradient);
                g.rks
            } else if pbeh {
                m.density_functional_closed_shell_pbeh_3c(&o)?
            } else {
                m.density_functional_closed_shell_libxc(&o, spec)?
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
            (
                scf.total_energy,
                scf.iterations,
                scf.grid_points,
                scf.converged,
            )
        };
        ensure!(
            converged,
            "Kohn–Sham SCF did not converge after {iterations} cycles"
        );
        result.energy_hartree = energy;
        result.scf_cycles = Some(iterations);
        result.grid_points = Some(points);
        Ok(result)
    }

    pub(super) fn dh(
        &self,
        m: &mut Molecule,
        task: Task,
        method: dh::DoubleHybridMethod,
    ) -> Result<CalculationResult> {
        let o = self.ks_options(m)?;
        let mut result = CalculationResult::empty(self, m)?;
        // Preserve the resolved PT2 space also in gradient and Hessian
        // results. The SCF electron count includes these occupied pairs.
        let (_, beta) = m.spin_partition(result.electrons)?;
        result.frozen_occupied_orbitals = Some(self.control.frozen_core.frozen_occupied(m, beta)?);
        let pt = dh::DoubleHybridOptions {
            frozen_core: self.control.frozen_core,
            ..Default::default()
        };
        let u = self.reference() == Spin::Unrestricted;
        let basis = self.pair_auxiliary(m)?;
        if basis.is_none()
            && self
                .control
                .correlation_basis
                .as_deref()
                .is_none_or(|b| b.trim().eq_ignore_ascii_case("auto"))
        {
            result.warnings.push(
                "No complete matching RI auxiliary basis for PT2. Using conventional pair integrals for the whole molecule. Specify aux in @double_hybrid to require a fit.".into(),
            );
        }
        let aux = basis.as_deref();
        if task == Task::Energy {
            let (e, cycles, points) = if u {
                let r = dh::unrestricted_with_aux(m, method, &o, &pt, aux)?;
                (r.energy, r.reference.iterations, r.reference.grid_points)
            } else {
                let r = dh::restricted_with_aux(m, method, &o, &pt, aux)?;
                (r.energy, r.reference.iterations, r.reference.grid_points)
            };
            result.energy_hartree = e.total_energy;
            result.reference_energy_hartree = Some(e.reference_energy);
            result.scf_cycles = Some(cycles);
            result.grid_points = Some(points);
        } else {
            let solver = dh::DoubleHybridReference::new_with_aux(m, method, &o, &pt, u, aux)?;
            // Report the SCF that generated the differentiated orbitals.
            // These counts exclude the subsequent orbital response solve.
            let (cycles, points) = match solver.scf() {
                dh::DoubleHybridScf::Restricted(s) => (s.iterations, s.grid_points),
                dh::DoubleHybridScf::Unrestricted(s) => (s.iterations, s.grid_points),
            };
            result.scf_cycles = Some(cycles);
            result.grid_points = Some(points);
            if task == Task::Gradient {
                let g = solver.gradient(m)?;
                self.pt_gradient(m, &mut result, g)?;
            } else {
                let h = solver.hessian(m)?;
                self.pt_hessian(m, &mut result, h)?;
            }
        }
        result.correlation_basis = basis;
        Ok(result)
    }
}
