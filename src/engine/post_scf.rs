//! Single-reference perturbation and coupled-cluster jobs.
//! Every post-SCF driver checks the reference convergence and orbital window.
//! Explicit RI requests fail when a complete fitting domain is unavailable.

use super::{Calculation, CalculationResult, Method, Spin, Task};
use crate::correlation::{ccsd, double_hybrid, mp2, ri_mp2, uccsd, ump2};
use crate::hamiltonian::hartree_fock::*;
use crate::integrals::cholesky_eri::{direct::cholesky_direct, from_ri::ri_correlation_factors};
use crate::molecule::Molecule;
use anyhow::{ensure, Context, Result};

impl Calculation {
    pub(super) fn pt_gradient(
        &self,
        m: &mut Molecule,
        result: &mut CalculationResult,
        g: mp2::Pt2Gradient,
    ) -> Result<()> {
        if self.control.dipole {
            let alpha = g
                .relaxed_density
                .first()
                .context("missing relaxed PT2 density")?;
            self.dipole(m, result, alpha, g.relaxed_density.get(1))?;
        }
        result.energy_hartree = g.energy.total;
        result.reference_energy_hartree = Some(g.energy.reference);
        result.gradient_hartree_per_bohr = Some(g.gradient);
        Ok(())
    }

    pub(super) fn pair_auxiliary(&self, m: &Molecule) -> Result<Option<String>> {
        let fit = double_hybrid::resolve_pair_auxiliary(
            Some(self.control.correlation_basis.as_deref().unwrap_or("auto")),
            m.atom.iter().map(|a| a.basis.name.as_str()),
            m.atom.iter().map(|a| a.element.as_str()),
        )?;
        if let Some(name) = &fit {
            // An automatic mixed-basis fit names one basis for each
            // centre. Its encoded list is not itself a basis filename.
            if let Some(encoded) = name.strip_prefix("atomwise:") {
                ensure!(
                    encoded.split('|').count() == m.atom.len(),
                    "the PT2 fitting basis must cover every centre"
                );
                for (basis, atom) in encoded.split('|').zip(&m.atom) {
                    crate::basis::require_fit(
                        basis,
                        "correlation",
                        std::iter::once(atom.element.as_str()),
                    )?;
                }
            } else {
                crate::basis::require_fit(
                    name,
                    "correlation",
                    m.atom.iter().map(|a| a.element.as_str()),
                )?;
            }
        } else {
            ensure!(
                matches!(self.method, Method::DoubleHybrid(_)),
                "no matching RI correlation basis, specify a correlation fitting basis"
            );
        }
        Ok(fit)
    }

    pub(super) fn correlated(&self, m: &mut Molecule, task: Task) -> Result<CalculationResult> {
        let mut r = CalculationResult::empty(self, m)?;
        let o = self.hf_options();
        let mut memory = o.max_memory_mb;
        if matches!(
            self.method,
            Method::Mp2 { fitted: true } | Method::Ccsd { fitted: true, .. }
        ) {
            r.correlation_basis = self.pair_auxiliary(m)?;
        }
        let (_, beta) = m.spin_partition(r.electrons)?;
        let frozen = self.control.frozen_core.frozen_occupied(m, beta)?;
        r.frozen_occupied_orbitals = Some(frozen);
        let mut options = mp2::Mp2Options {
            frozen_occupied_orbitals: frozen,
            max_memory_mb: memory,
            verbosity: 0,
            ..Default::default()
        };
        if self.reference() == Spin::Restricted {
            let mut hf = restricted_hartree_fock(m, &o)?;
            ensure!(hf.converged, "restricted reference did not converge");
            r.scf_cycles = Some(hf.iterations);
            r.reference_energy_hartree = Some(hf.total_energy);
            let aux = r.correlation_basis.clone();
            // The gradient owns its entire PT2 memory plan. In particular
            // it releases the temporary bare integrals on an RI-JK reference
            // before allocating their packed derivative. Building them here
            // would retain them and charge their storage twice.
            if matches!(self.method, Method::Mp2 { .. }) && task == Task::Gradient && self.fitted()
            {
                let g = mp2::derivatives::closed_shell_rijk_mp2_gradient(
                    m,
                    &hf,
                    &o,
                    &options,
                    aux.as_deref(),
                )?;
                self.pt_gradient(m, &mut r, g)?;
                return Ok(r);
            }
            if aux.is_none() && hf.packed_ao_electron_repulsion_integrals.is_none() {
                let (eri, available) =
                    conventional_eris_after_rijk(m, &o, hf.molecular_orbitals.nrows())?;
                hf.packed_ao_electron_repulsion_integrals = Some(eri);
                // Only energy-only transforms take a scratch allowance.
                // Derivatives count the retained HF tensor in their own plan.
                if task == Task::Energy {
                    memory = available;
                    options.max_memory_mb = available;
                }
            }
            match self.method {
                Method::Ccsd { triples, .. } => {
                    let cc = ccsd::CcsdOptions {
                        max_memory_mb: memory,
                        frozen_occupied_orbitals: frozen,
                        perturbative_triples: triples,
                        verbosity: 0,
                        ..Default::default()
                    };
                    let t = if let Some(aux) = aux {
                        let factors = ri_correlation_factors(m, &aux, o.basis_representation)?;
                        ccsd::closed_shell_ccsd_factors(&hf, &factors, &cc)?
                    } else {
                        ccsd::closed_shell_ccsd(&hf, &cc)?
                    };
                    ensure!(t.converged, "CCSD amplitudes did not converge");
                    r.energy_hartree = t.total_energy
                        + if triples {
                            t.triples_correction.context("missing triples energy")?
                        } else {
                            0.
                        };
                }
                Method::DirectRpa => {
                    r.energy_hartree =
                        hf.total_energy + super::ring::direct_rpa(&hf, frozen, memory)?;
                }
                Method::Mp2 { .. } => {
                    let grad = mp2::Mp2GradientOptions {
                        eri_algorithm: o.eri_algorithm,
                        eri_screening_tolerance: o.eri_screening_tolerance,
                        eri_shell_screening: o.eri_shell_screening,
                        verbosity: 0,
                        ..Default::default()
                    };
                    if let Some(auxiliary_basis) = aux {
                        let pt = ri_mp2::RiMp2Options {
                            auxiliary_basis,
                            max_memory_mb: memory,
                            frozen_core: self.control.frozen_core.into(),
                            verbosity: 0,
                            ..Default::default()
                        };
                        if task == Task::Hessian {
                            let h =
                                ri_mp2::closed_shell_frozen_core_ri_mp2_hessian(m, &hf, &o, &pt)?;
                            self.pt_hessian(m, &mut r, h)?;
                        } else if task == Task::Gradient {
                            let g = ri_mp2::closed_shell_frozen_core_ri_mp2_gradient(
                                m, &hf, &pt, &grad,
                            )?
                            .mp2_gradient;
                            self.dipole(m, &mut r, &g.relaxed_density, None)?;
                            r.energy_hartree = g.mp2.total_energy;
                            r.gradient_hartree_per_bohr = Some(g.gradient);
                        } else {
                            r.energy_hartree =
                                ri_mp2::closed_shell_frozen_core_ri_mp2(m, &hf, &pt)?
                                    .mp2
                                    .total_energy;
                        }
                    } else if task == Task::Hessian {
                        let h = mp2::closed_shell_mp2_hessian(m, &hf, &o, &options)?;
                        self.pt_hessian(m, &mut r, h)?;
                    } else if task == Task::Gradient {
                        let g = mp2::closed_shell_mp2_gradient(m, &hf, &options, &grad)?;
                        self.dipole(m, &mut r, &g.relaxed_density, None)?;
                        r.energy_hartree = g.mp2.total_energy;
                        r.gradient_hartree_per_bohr = Some(g.gradient);
                    } else {
                        r.energy_hartree = mp2::closed_shell_mp2(&hf, &options)?.total_energy;
                    }
                }
                _ => unreachable!(),
            }
        } else if let Method::Ccsd { triples, .. } = self.method {
            let (ref_, cycles) = if self.reference() == Spin::RestrictedOpenShell {
                let v = restricted_open_shell_hartree_fock(m, &o)?;
                (uccsd::OpenShellReference::from_rohf(&v), v.iterations)
            } else {
                let v = unrestricted_hartree_fock(m, &o)?;
                if triples && v.converged {
                    r.warnings.push(uccsd::uhf_triples_warning(&v));
                }
                (uccsd::OpenShellReference::from_uhf(&v), v.iterations)
            };
            ensure!(ref_.converged, "open-shell reference did not converge");
            r.scf_cycles = Some(cycles);
            r.reference_energy_hartree = Some(ref_.total_energy);
            let factors = if let Some(aux) = &r.correlation_basis {
                ri_correlation_factors(m, aux, o.basis_representation)?
            } else {
                // UCCSD contracts pair factors, including in the conventional limit.
                cholesky_direct(m, &o, 1e-10)?
            };
            let opts = uccsd::UccsdOptions {
                max_memory_mb: memory,
                frozen_occupied_orbitals: frozen,
                triples,
                verbosity: 0,
                ..Default::default()
            };
            let cc = uccsd::unrestricted_ccsd(&ref_, &factors, &opts)?;
            ensure!(cc.converged, "open-shell CCSD amplitudes did not converge");
            r.energy_hartree = cc.total_energy
                + if triples {
                    cc.triples.context("missing triples energy")?.energy
                } else {
                    0.
                };
        } else {
            let hf = unrestricted_hartree_fock(m, &o)?;
            ensure!(hf.converged, "unrestricted reference did not converge");
            r.scf_cycles = Some(hf.iterations);
            r.reference_energy_hartree = Some(hf.total_energy);
            let pt = ump2::UmpOptions {
                frozen_alpha_occupied_orbitals: frozen,
                frozen_beta_occupied_orbitals: frozen,
                verbosity: 0,
                max_memory_mb: memory,
                ..Default::default()
            };
            match (task, r.correlation_basis.as_deref()) {
                (Task::Gradient, aux) => {
                    let g = if let Some(aux) = aux {
                        ri_mp2::unrestricted_ri_mp2_gradient(m, &hf, &o, &pt, aux)?
                    } else {
                        ump2::unrestricted_mp2_gradient(m, &hf, &o, &pt)?
                    };
                    self.pt_gradient(m, &mut r, g)?;
                }
                (Task::Hessian, aux) => {
                    let h = if let Some(aux) = aux {
                        ri_mp2::unrestricted_ri_mp2_hessian(m, &hf, &o, &pt, aux)?
                    } else {
                        ump2::unrestricted_mp2_hessian(m, &hf, &o, &pt)?
                    };
                    self.pt_hessian(m, &mut r, h)?;
                }
                (_, Some(aux)) => {
                    r.energy_hartree = ri_mp2::unrestricted_ri_mp2(m, &hf, &pt, aux)?
                        .ump2
                        .total_energy
                }
                (_, None) => {
                    // UMP2 charges the packed tensor itself. Only use the
                    // auxiliary builder's preflight, keeping the total limit.
                    let (ao, _) =
                        conventional_eris_after_rijk(m, &o, hf.alpha_molecular_orbitals.nrows())?;
                    r.energy_hartree = ump2::unrestricted_mp2(&hf, &ao, &pt)?.total_energy;
                }
            }
        }
        Ok(r)
    }
}
