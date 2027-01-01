//! Single-process electronic relaxation and harmonic spectroscopy.
//!
//! The reference energy used at each end is the one used to construct the
//! selected-state excitation. Optics, gradients and frequencies therefore
//! refer to the same SCF approximation and basis. The ordinary gradient path
//! is used throughout. No second electronic solver or disk restart is needed.

pub(super) mod archive;
mod bands;
mod modes;

use super::{
    geometry::set_coords, Calculation, CalculationResult, Excitation, SpectroscopicSurface,
    SpectroscopyOptions, SpectroscopyResult, SpinChannel, Task, VibrationalAnalysis,
};
use crate::correlation::dft::TrajectoryGridFreeze;
use crate::hamiltonian::tddft::root_following::{RootFollowing, SharedRootFollowing};
use crate::molecule::Molecule;
use crate::normalmode::vibronic::{align_geometry, franck_condon_activity, BandKind};
use anyhow::{ensure, Context, Result};
use modes::Modes;

const EV: f64 = 27.211_386_245_988;

/// A reference for one geometry path or one finite-difference stencil.
/// Searching a window rather than sorting by oscillator strength also
/// handles a dark transition. A true crossing may require more states.
struct Tracked<'a> {
    job: &'a Calculation,
    tracker: Option<SharedRootFollowing>,
}

impl<'a> Tracked<'a> {
    fn new(job: &'a Calculation, follow: bool) -> Result<Self> {
        job.excitations.as_ref().context("missing state settings")?;
        Ok(Self {
            job,
            tracker: follow.then(RootFollowing::shared),
        })
    }
    fn overlap(&self) -> Result<Option<f64>> {
        self.tracker
            .as_ref()
            .map(|t| {
                let x = t
                    .lock()
                    .map_err(|_| anyhow::anyhow!("state tracker unavailable"))?;
                x.last_selection
                    .map(|pair| pair.1)
                    .context("missing selected root")
            })
            .transpose()
    }

    /// The same response eigenvector supplies the transition charge and
    /// the length-gauge moment. Multiply by sign(<D_ref,D>) before forming
    /// differences. Oscillator strengths and the nuclear forces are invariant.
    #[cfg(feature = "libxc")]
    fn evaluate(&self, m: &mut Molecule) -> Result<CalculationResult> {
        let mut opt = self.job.response_options()?;
        opt.root_following = self.tracker.clone();
        let tol = opt.davidson_tolerance.min(1e-10);
        opt.davidson_tolerance = tol;
        opt.gradient_response_tolerance = opt.gradient_response_tolerance.min(tol);
        opt.zvector_tolerance = opt.zvector_tolerance.min(tol);
        let mut r = self.job.state_gradient(m, opt)?;
        if self
            .job
            .excitations
            .as_ref()
            .is_some_and(|x| x.channel == SpinChannel::Triplet)
        {
            let t = transition(&r)?;
            ensure!(
                t.transition_dipole_au == [0.; 3] && t.oscillator_strength == 0.,
                "unexpected electric intensity for a spin-free triplet"
            );
        }
        if let Some(t) = &self.tracker {
            let state = t
                .lock()
                .map_err(|_| anyhow::anyhow!("state tracker unavailable"))?;
            let k = state
                .last_selection
                .context("response solver did not record a root")?
                .0;
            ensure!(
                r.target_root == Some(k + 1),
                "inconsistent selected-state label"
            );
            let x = r
                .excitations
                .first_mut()
                .context("missing transition moment")?;
            x.transition_dipole_au = x.transition_dipole_au.map(|v| state.phase * v);
        }
        ensure!(
            r.energy_hartree.is_finite() && r.flat_gradient()?.iter().all(|v| v.is_finite()),
            "nonfinite selected-state result"
        );
        Ok(r)
    }
    #[cfg(not(feature = "libxc"))]
    fn evaluate(&self, _: &mut Molecule) -> Result<CalculationResult> {
        anyhow::bail!(
            "{} needs the libxc feature for TDDFT spectroscopy",
            self.job.method.name()
        )
    }
}

fn transition(r: &CalculationResult) -> Result<&Excitation> {
    r.excitations.first().context("missing selected transition")
}

impl SpectroscopyResult {
    /// Set all two-surface quantities to absent until a second endpoint
    /// has actually been evaluated. In particular Raman alone has no gap.
    fn initial(ground: SpectroscopicSurface) -> Self {
        Self {
            channel: None,
            ground,
            excited: None,
            initial_transition: None,
            final_overlap: None,
            vertical_absorption_ev: None,
            vertical_emission_ev: None,
            adiabatic_ev: None,
            zero_zero_ev: None,
            ground_deformation_ev: None,
            excited_relaxation_ev: None,
            duschinsky: None,
            vertical_gradient: None,
            absorption: None,
            emission: None,
            resonance_raman: Vec::new(),
            intermediate_coverage: None,
            static_raman: Vec::new(),
        }
    }
    /// ΔE_ad = EI(RI) - E0(R0). Its separation from absorption is the
    /// excited-state relaxation. Its separation from emission is the cost
    /// of distorting S0. Both identities hold even at supplied endpoints.
    fn electronic(
        &mut self,
        initial: &CalculationResult,
        end: &CalculationResult,
        overlap: Option<f64>,
        optimized: bool,
    ) -> Result<()> {
        let start = transition(initial)?;
        let last = transition(end)?;
        let e0 = self.ground.energy_hartree;
        let e1 = end.energy_hartree;
        let reference = initial
            .reference_energy_hartree
            .context("missing initial SCF energy")?;
        ensure!(
            (e0 - reference).abs() < 2e-6,
            "the ground and excited calculations use different references at R0"
        );
        self.initial_transition = Some(start.clone());
        self.final_overlap = overlap;
        self.vertical_absorption_ev = Some(start.energy_ev);
        self.vertical_emission_ev = Some(last.energy_ev);
        self.adiabatic_ev = Some(EV * (e1 - e0));
        self.excited_relaxation_ev = Some(EV * (initial.energy_hartree - e1));
        self.ground_deformation_ev = Some(
            EV * (end
                .reference_energy_hartree
                .context("missing final SCF energy")?
                - e0),
        );
        self.excited = Some(SpectroscopicSurface::geometry(end, optimized)?);
        Ok(())
    }
}

impl Calculation {
    /// Resolve once for both the derivative plan and the actual job.
    fn spectroscopy_jobs(&self) -> (Self, Self) {
        let mut excited = self.clone();
        excited.task = Task::Gradient;
        excited.spectroscopy = None;
        // A ground calculation without the response keyword could otherwise
        // change the default integral route for range-separated exchange.
        excited.control.ri_jk = Some(self.fitted());
        let c = &mut excited.control;
        c.gradient_tolerance.get_or_insert(1e-5);
        // Keep SCF truncation error below the finite-difference noise floor.
        for (setting, tol) in [
            (&mut c.energy_tolerance, 1e-12),
            (&mut c.density_tolerance, 1e-10),
            (&mut c.orbital_tolerance, 1e-10),
        ] {
            *setting = Some(setting.unwrap_or(tol).min(tol));
        }
        let mut ground = excited.clone();
        ground.excitations = None;
        (ground, excited)
    }

    /// Check the derivative routes for a requested job without starting SCF.
    /// This also runs normal input validation. The returned descriptions are
    /// for display. Inspect the result's hessian_kind fields after execution.
    pub fn derivative_plan(&self) -> Result<Vec<String>> {
        let m = self.prepare()?;
        let mut notes = Vec::new();
        if self.task.is_spectroscopy() {
            let options = self.spectroscopy_options();
            let (mut ground, excited) = self.spectroscopy_jobs();
            if self
                .excitations
                .as_ref()
                .is_some_and(|x| x.channel == SpinChannel::Triplet)
            {
                notes.push("Spin-free triplet    electric transition intensity is zero".into());
            }
            notes.push(if self.task == Task::Raman {
                "Ground-state gradient    analytical".into()
            } else {
                "Ground and selected-state gradients    analytical".into()
            });
            if options.vibrations != VibrationalAnalysis::Off || options.static_raman {
                ground.task = Task::Hessian;
                notes.push(ground.ground_derivative_note(&m)?);
            }
            let reason = excited.optical_difference_reason(&m, &options)?;
            notes.extend(self.optical_notes(&options, reason.as_deref()));
        } else if matches!(self.task, Task::Hessian | Task::Frequencies) {
            if self.excitations.is_some() {
                notes.push(match self.difference_reason(&m)? {
                    Some(reason) => format!(
                        "Excited-state Hessian    numerical ({reason}), step {} bohr",
                        self.control.displacement_bohr
                    ),
                    None => "Excited-state Hessian    analytical".into(),
                });
            } else {
                notes.push(self.ground_derivative_note(&m)?);
            }
        }
        Ok(notes)
    }

    fn ground_derivative_note(&self, m: &Molecule) -> Result<String> {
        Ok(if let Some(reason) = self.difference_reason(m)? {
            format!(
                "Ground-state Hessian    numerical ({reason}), step {} bohr",
                self.control.displacement_bohr
            )
        } else {
            "Ground-state Hessian    analytical".into()
        })
    }

    fn optical_difference_reason(
        &self,
        m: &Molecule,
        s: &SpectroscopyOptions,
    ) -> Result<Option<String>> {
        if s.vibrations == VibrationalAnalysis::Off {
            return Ok(None);
        }
        if s.numerical_response {
            return Ok(Some("explicit request".into()));
        }
        self.excited_difference_reason(m)
    }

    fn optical_notes(&self, s: &SpectroscopyOptions, reason: Option<&str>) -> Vec<String> {
        let mut notes = Vec::new();
        if s.vibrations != VibrationalAnalysis::Off {
            if let Some(why) = reason {
                notes.push(format!("Excited-state Hessian    numerical differences of analytical gradients ({why}), step {} bohr",s.step_bohr));
            } else {
                notes.push("Excited-state Hessian    analytical".into());
            }
        }
        if s.herzberg_teller {
            notes.push(if reason.is_none() {
                "Transition dipole derivatives    analytical".into()
            } else {
                format!(
                    "Transition dipole derivatives    numerical differences, step {} bohr",
                    s.step_bohr
                )
            });
        }
        if s.static_raman {
            notes.push(if self.task!=Task::Raman && reason.is_none() {"Static Raman    analytical polarizability derivatives".into()} else {
                format!("Static Raman    numerical dipole response, field {} au, mode displacement {} au",s.field_au,s.mode_step_au)
            });
        }
        notes
    }

    /// Execute within the caller's thread, memory and BLAS guards. Never
    /// recursively acquire the global calculation lock. Rebuild the grid
    /// at each converged geometry and freeze it for all its displacements.
    pub(super) fn run_spectroscopy(&self, m: &mut Molecule) -> Result<CalculationResult> {
        let options = self.spectroscopy_options();
        let vibration = options.vibrations != VibrationalAnalysis::Off;
        let bands = options.vibrations == VibrationalAnalysis::Bands;
        let (ground, excited) = self.spectroscopy_jobs();
        if options.optimize_ground {
            let mut relaxation = ground.clone();
            relaxation.task = Task::Optimize;
            relaxation.optimize(m).context("ground-state relaxation")?;
        }
        let grid = TrajectoryGridFreeze::engage();
        let mut g = ground
            .single(m, Task::Gradient)
            .context("ground endpoint")?;
        let reason = excited.optical_difference_reason(m, &options)?;
        let analytical = reason.is_none();
        if !analytical || self.task == Task::Raman {
            g.warnings
                .extend(self.optical_notes(&options, reason.as_deref()));
        }
        let mut result = SpectroscopyResult::initial(SpectroscopicSurface::geometry(
            &g,
            options.optimize_ground,
        )?);
        result.channel = self.excitations.as_ref().map(|x| x.channel);
        let gm = if vibration || options.static_raman {
            let modes = Modes::ground(&ground, m, &mut result.ground, &mut g.warnings)
                .context("ground-state frequencies")?;
            if options.static_raman && (self.task == Task::Raman || !analytical) {
                result.static_raman = bands::static_raman(&ground, m, &modes, &options)
                    .context("static Raman activities")?;
            }
            Some(modes)
        } else {
            None
        };
        if self.task == Task::Raman {
            g.task = self.task;
            g.spectroscopy = Some(result);
            return Ok(g);
        }

        let tracker = Tracked::new(&excited, options.follow_overlap)?;
        let start = tracker.evaluate(m).context("vertical absorption")?;
        if bands {
            let modes = gm.as_ref().context("missing ground modes")?;
            if options.solver != super::BandSolver::Correlation {
                self.check_ladder(modes.raw.positive_indices.len(), &options)?;
            }
            // At a supplied minimum a residual force need not vanish exactly.
            // Use the gradient of the excitation for the short-time estimate.
            let diff: Vec<_> = start
                .flat_gradient()?
                .into_iter()
                .zip(g.flat_gradient()?)
                .map(|(x, y)| x - y)
                .collect();
            result.vertical_gradient = Some(franck_condon_activity(
                &modes.raw.modes,
                &modes.cm,
                &diff,
                &m.mass,
                &modes.raw.positive_indices,
            )?);
        }
        // The analytical endpoint response supplies both the electric
        // transition slopes and the static Raman tensors in the same solve.
        let absorption_slopes =
            if bands && analytical && (options.herzberg_teller || options.static_raman) {
                let at = modes::analytical(
                    &excited,
                    m,
                    &start,
                    options.herzberg_teller,
                    options.static_raman,
                )
                .context("analytical optical response at ground minimum")?;
                if options.static_raman {
                    result.static_raman = bands::project_raman(
                        gm.as_ref().context("missing ground modes")?,
                        &at.polarizability.context("missing Raman response")?,
                    )?;
                }
                at.slopes
            } else if bands && options.herzberg_teller {
                modes::differences(&excited, m, &start, options.step_bohr, false, true)
                    .context("absorption dipole slopes")?
                    .1
            } else {
                None
            };
        drop(grid);

        let mut ri = if let Some(text) = &options.excited_guess {
            let mut trial = self.excited_geometry(m, text)?;
            let x = align_geometry(trial.xyz.as_flattened(), m.xyz.as_flattened(), &m.mass)?;
            set_coords(&mut trial, &x)?;
            trial
        } else {
            m.clone()
        };
        if options.optimize_excited {
            let mut relaxation = excited.clone();
            relaxation.task = Task::Optimize;
            relaxation
                .optimize_with(&mut ri, |trial| tracker.evaluate(trial))
                .context("excited-state relaxation")?;
        }
        let _grid = TrajectoryGridFreeze::engage();
        let mut end = tracker.evaluate(&mut ri).context("vertical emission")?;
        end.task = self.task;
        end.warnings.extend(g.warnings);
        result.electronic(&start, &end, tracker.overlap()?, options.optimize_excited)?;
        if !options.follow_overlap {
            end.warnings.push("Between minima the root is selected by energy rank. Verify state character. Optical displacements still use local overlap tracking.".into());
        }
        if vibration {
            let well = result
                .excited
                .as_mut()
                .context("missing excited endpoint")?;
            well.check_minimum("excited")?;
            let slopes = bands && options.herzberg_teller;
            let (h, j) = if analytical {
                let at = modes::analytical(&excited, &mut ri, &end, slopes, false)
                    .context("analytical excited-state curvature")?;
                (at.hessian, at.slopes)
            } else {
                let (h, j) =
                    modes::differences(&excited, &ri, &end, options.step_bohr, true, slopes)
                        .context("numerical excited-state curvature")?;
                (h.context("missing excited Hessian")?, j)
            };
            let em = Modes::from_hessian(
                &ri,
                &h,
                well,
                if analytical {
                    "analytical"
                } else {
                    "numerical"
                },
            )
            .context("excited-state frequencies")?;
            let gap = well.energy_hartree - result.ground.energy_hartree
                + well.zero_point_hartree.context("missing excited ZPE")?
                - result
                    .ground
                    .zero_point_hartree
                    .context("missing ground ZPE")?;
            result.zero_zero_ev = Some(gap * EV);
            if bands {
                ensure!(
                    gap > 0. && gap.is_finite(),
                    "nonpositive harmonic transition origin"
                );
                let ground_modes = gm.as_ref().context("missing ground modes")?;
                let map = bands::harmonic_map(ground_modes, &em, m, &ri, &mut result)?;
                let spectra = bands::BandCalculation {
                    map: &map,
                    origin: gap,
                    options: &options,
                };
                spectra.evaluate(
                    BandKind::Absorption,
                    ground_modes,
                    transition(&start)?,
                    absorption_slopes.as_ref(),
                    &mut result,
                    &mut end.warnings,
                )?;
                spectra.evaluate(
                    BandKind::Emission,
                    &em,
                    end.excitations
                        .first()
                        .context("missing emission transition")?,
                    j.as_ref(),
                    &mut result,
                    &mut end.warnings,
                )?;
            }
        }
        end.spectroscopy = Some(result);
        Ok(end)
    }
}
