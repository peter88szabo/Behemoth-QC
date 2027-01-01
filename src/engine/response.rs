//! Vertical spin-adapted CIS, TDHF, TDA and TDDFT. The fitted and
//! conventional forms use the same reference and response convention.

use super::{Calculation, CalculationResult, Excitation, Method, Spin, SpinChannel, Task};
use crate::hamiltonian::hartree_fock::restricted_hartree_fock;
use crate::hamiltonian::tddft::*;
use crate::molecule::Molecule;
use anyhow::{bail, ensure, Context, Result};

const HARTREE_TO_EV: f64 = 27.211_386_245_988;

impl Excitation {
    fn new(root: usize, oe: f64, osc: f64, dip: [f64; 3]) -> Result<Self> {
        ensure!(
            oe.is_finite() && osc.is_finite() && dip.iter().all(|v| v.is_finite()),
            "invalid response for root {root}"
        );
        Ok(Self {
            root,
            energy_hartree: oe,
            energy_ev: oe * HARTREE_TO_EV,
            oscillator_strength: osc,
            transition_dipole_au: dip,
        })
    }
}

impl Calculation {
    pub(super) fn response_options(&self) -> Result<ExactResponseOptions> {
        let x = self
            .excitations
            .as_ref()
            .context("missing excitation settings")?;
        let source = if self.fitted() {
            ResponseIntegralSource::Fitted {
                auxiliary_basis: self.jk_options().auxiliary_basis_name,
            }
        } else {
            ResponseIntegralSource::Exact
        };
        let mut opts = ExactResponseOptions {
            response_mode: if x.tda {
                ExactResponseMode::Tda
            } else {
                ExactResponseMode::Coupled
            },
            spin_channel: match x.channel {
                SpinChannel::Singlet => ExactSpinChannel::Singlet,
                SpinChannel::Triplet => ExactSpinChannel::Triplet,
                SpinChannel::Unrestricted => ExactSpinChannel::Unrestricted,
            },
            solver: x.solver,
            number_of_roots: Some(x.roots),
            integral_source: source,
            max_memory_mb: self.control.memory_mb,
            ..Default::default()
        };
        if let Some(tol) = x.tolerance {
            ensure!(
                tol.is_finite() && tol > 0.,
                "response tolerance must be positive"
            );
            opts.davidson_tolerance = tol;
        }
        if self.task != Task::Energy {
            opts.validate_gradient_solver()?
        }
        Ok(opts)
    }

    pub(super) fn spectrum(&self, m: &mut Molecule, task: Task) -> Result<CalculationResult> {
        let x = self
            .excitations
            .as_ref()
            .context("missing excitation settings")?;
        let opt = self.response_options()?;
        let mut r = CalculationResult::empty(self, m)?;
        let (base, cycles, spectrum) = if matches!(self.method, Method::HartreeFock) {
            let mut s = restricted_hartree_fock(m, &self.hf_options())?;
            ensure!(s.converged, "TDHF requires converged HF orbitals");
            if !self.fitted() && s.packed_ao_electron_repulsion_integrals.is_none() {
                let (eri, _) = crate::hamiltonian::hartree_fock::conventional_eris_after_rijk(
                    m,
                    &self.hf_options(),
                    s.molecular_orbitals.nrows(),
                )?;
                s.packed_ao_electron_repulsion_integrals = Some(eri);
            }
            (s.total_energy, s.iterations, tdhf_from_rhf(m, &s, opt)?)
        } else {
            #[cfg(feature = "libxc")]
            {
                if task == Task::Gradient {
                    return self.state_gradient(m, opt);
                }
                if matches!(task, Task::Hessian | Task::Frequencies) {
                    return self.state_force_constants(m, opt);
                }
                self.td_spectrum(m, opt, &mut r)?
            }
            #[cfg(not(feature = "libxc"))]
            bail!("TDDFT requires the libxc feature")
        };
        let n = spectrum.excitation_energies.len();
        ensure!(n > 0, "empty response spectrum");
        if n < x.roots {
            r.warnings
                .push(format!("requested {} roots, obtained {n}", x.roots))
        }
        for (i, &e) in spectrum
            .excitation_energies
            .iter()
            .take(x.roots)
            .enumerate()
        {
            let osc = spectrum
                .oscillator_strengths
                .as_ref()
                .and_then(|v| v.get(i))
                .copied()
                .unwrap_or(0.);
            let dip = spectrum
                .transition_dipoles
                .as_ref()
                .and_then(|v| v.get(i))
                .copied()
                .unwrap_or([0.; 3]);
            r.excitations.push(Excitation::new(i + 1, e, osc, dip)?)
        }
        r.reference_energy_hartree = Some(base);
        r.scf_cycles = Some(cycles);
        r.energy_hartree = base
            + match x.target {
                Some(k) => {
                    r.excitations
                        .get(k - 1)
                        .context("target outside solved root window")?
                        .energy_hartree
                }
                None => 0.,
            };
        Ok(r)
    }

    #[cfg(feature = "libxc")]
    pub(super) fn state_gradient(
        &self,
        m: &mut Molecule,
        opt: ExactResponseOptions,
    ) -> Result<CalculationResult> {
        let mut r = CalculationResult::empty(self, m)?;
        let root = r
            .target_root
            .context("choose a target for a state gradient")?;
        let o = self.ks_options(m)?;
        let aux = self.jk_options().auxiliary_basis_name;
        let spec = self.ks_spec();
        macro_rules! evaluate {
            ($run:ident) => {{
                let g = $run(m, &o, &opt, spec, &aux, root - 1)?;
                // A fixed-density-overlap search may have changed the root.
                // The driver counts from zero, the user-facing result from one.
                let selected = g.root + 1;
                r.target_root = Some(selected);
                r.reference_energy_hartree = Some(g.ground_state_energy);
                r.energy_hartree = g.ground_state_energy + g.excitation_energy;
                r.dipole_au = Some(g.dipole.excited_state);
                r.gradient_hartree_per_bohr = Some(g.total);
                r.excitations.push(Excitation::new(
                    selected,
                    g.excitation_energy,
                    g.oscillator_strength,
                    g.transition_dipole,
                )?);
            }};
        }
        if self.reference() == Spin::Unrestricted {
            evaluate!(unrestricted_kohn_sham_excited_state_gradient);
        } else {
            evaluate!(restricted_kohn_sham_excited_state_gradient);
        }
        Ok(r)
    }

    /// A missing response kernel is a reason for a numerical fallback.
    /// A failed solve on a supported surface must remain an error.
    pub(super) fn excited_difference_reason(&self, m: &Molecule) -> Result<Option<String>> {
        #[cfg(feature = "libxc")]
        {
            let settings = self.ks_options(m)?;
            let response = self.response_options()?;
            Ok(
                check_excited_state_hessian(m, &settings, &response, self.ks_spec())
                    .err()
                    .map(|e| e.to_string()),
            )
        }
        #[cfg(not(feature = "libxc"))]
        {
            let _ = m;
            bail!("a TDDFT state Hessian needs Libxc")
        }
    }

    /// State-independent empirical curvature belongs to the total surface
    /// exactly once. The coupled electronic equations return its electronic part.
    #[cfg(feature = "libxc")]
    pub(super) fn complete_state_curvature(
        &self,
        m: &Molecule,
        h: &mut ndarray::Array2<f64>,
    ) -> Result<()> {
        let c = self.corrections(m)?;
        if c != Default::default() {
            *h += &crate::dispersion::molecular_correction_hessian(m, &c)?;
        }
        Ok(())
    }

    #[cfg(feature = "libxc")]
    fn state_force_constants(
        &self,
        m: &mut Molecule,
        response: ExactResponseOptions,
    ) -> Result<CalculationResult> {
        let mut r = CalculationResult::empty(self, m)?;
        let root = r.target_root.context("state Hessian requires a target")? - 1;
        let scf = self.ks_options(m)?;
        macro_rules! evaluate {
            ($run:ident) => {{
                let mut state = $run(m, &scf, &response, self.ks_spec(), root, true)?;
                let g = state.gradient;
                ensure!(g.root == root, "selected state changed in Hessian response");
                r.reference_energy_hartree = Some(g.ground_state_energy);
                r.energy_hartree = g.ground_state_energy + g.excitation_energy;
                r.dipole_au = Some(g.dipole.excited_state);
                r.gradient_hartree_per_bohr = Some(g.total);
                r.excitations.push(Excitation::new(
                    root + 1,
                    g.excitation_energy,
                    g.oscillator_strength,
                    g.transition_dipole,
                )?);
                self.complete_state_curvature(m, &mut state.hessian)?;
                self.force_constants(
                    m,
                    &mut r,
                    &state.hessian,
                    Some(
                        state
                            .dipole_derivatives
                            .as_ref()
                            .context("missing relaxed state dipole response")?,
                    ),
                )?;
            }};
        }
        if self.reference() == Spin::Unrestricted {
            evaluate!(unrestricted_kohn_sham_excited_state_hessian);
        } else {
            evaluate!(restricted_kohn_sham_excited_state_hessian);
        }
        Ok(r)
    }

    #[cfg(feature = "libxc")]
    fn td_spectrum(
        &self,
        m: &mut Molecule,
        opt: ExactResponseOptions,
        r: &mut CalculationResult,
    ) -> Result<(f64, usize, ExactResponseResult)> {
        use crate::correlation::dft::functionals::{
            libxc_semilocal_family, LibxcAssembledGga, LibxcAssembledLda, LibxcSemilocalFamily::*,
        };
        let spec = self.ks_spec();
        let scf = self.ks_options(m)?;
        if spec == "pbeh-3c" {
            // The reparametrized PBE kernel must be evaluated using the
            // same coefficients and exchange fraction as the composite
            // SCF. The density-independent terms affect its reference
            // energy but do not enter the vertical response matrices.
            let kernel = crate::correlation::dft::functionals::Pbeh3cGga::new()?;
            if self.reference() == Spin::Unrestricted {
                let s = m.density_functional_unrestricted_pbeh_3c(&scf)?;
                ensure!(s.converged, "TDDFT requires converged UKS orbitals");
                r.grid_points = Some(s.grid_points);
                let e = unrestricted_hybrid_gga_tddft_from_uks_with_functional(
                    m,
                    &s,
                    &scf,
                    kernel,
                    s.exact_exchange_fraction,
                    opt,
                )?;
                return Ok((s.total_energy, s.iterations, e));
            }
            let s = m.density_functional_closed_shell_pbeh_3c(&scf)?;
            ensure!(s.converged, "TDDFT requires converged RKS orbitals");
            r.grid_points = Some(s.grid_points);
            let e = hybrid_gga_tddft_from_rks_with_functional(
                m,
                &s,
                &scf,
                kernel,
                s.exact_exchange_fraction,
                opt,
            )?;
            return Ok((s.total_energy, s.iterations, e));
        }
        let family = libxc_semilocal_family(spec)?;
        if self.reference() == Spin::Unrestricted {
            let s = m.density_functional_unrestricted_libxc(&scf, spec)?;
            ensure!(s.converged, "TDDFT requires converged UKS orbitals");
            r.grid_points = Some(s.grid_points);
            let e = match family {
                Lda => unrestricted_lda_tddft_from_uks_with_functional(
                    m,
                    &s,
                    &scf,
                    LibxcAssembledLda::parse(spec)?,
                    opt,
                )?,
                Gga => unrestricted_gga_tddft_from_uks(m, &s, &scf, spec, opt)?,
                HybridGga => unrestricted_hybrid_gga_tddft_from_uks(m, &s, &scf, spec, opt)?,
                Mgga => unrestricted_mgga_tddft_from_uks(m, &s, &scf, spec, opt)?,
                HybridMgga => unrestricted_hybrid_mgga_tddft_from_uks(m, &s, &scf, spec, opt)?,
            };
            Ok((s.total_energy, s.iterations, e))
        } else {
            let s = m.density_functional_closed_shell_libxc(&scf, spec)?;
            ensure!(s.converged, "TDDFT requires converged RKS orbitals");
            r.grid_points = Some(s.grid_points);
            let e = match family {
                Lda => lda_tddft_from_rks_with_functional(
                    m,
                    &s,
                    &scf,
                    LibxcAssembledLda::parse(spec)?,
                    opt,
                )?,
                Gga => gga_tddft_from_rks_with_functional(
                    m,
                    &s,
                    &scf,
                    LibxcAssembledGga::parse(spec)?,
                    opt,
                )?,
                HybridGga => hybrid_gga_tddft_from_rks(m, &s, &scf, spec, opt)?,
                Mgga => mgga_tddft_from_rks(m, &s, &scf, spec, opt)?,
                HybridMgga => hybrid_mgga_tddft_from_rks(m, &s, &scf, spec, opt)?,
            };
            Ok((s.total_energy, s.iterations, e))
        }
    }
}
