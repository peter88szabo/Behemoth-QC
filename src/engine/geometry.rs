//! Fallible preparation of molecular data. No SCF is performed during input
//! validation. In particular, occupations are checked after scalar ECP setup.

use super::{Calculation, Method, Spin, SpinChannel, Task};
use crate::correlation::rijk::RiJkOptions;
use crate::molecule::Molecule;
use anyhow::{bail, ensure, Context, Result};

impl Calculation {
    /// Resolve the fitting domain once for the reference and the response.
    pub(super) fn jk_options(&self) -> RiJkOptions {
        let mut options = RiJkOptions::default();
        if let Some(name) = &self.control.jk_basis {
            options.auxiliary_basis_name = name.to_ascii_lowercase();
        }
        options
    }

    /// Match the native double-hybrid reference for energy, gradients,
    /// Hessians and output metadata. Only change the automatic JK choice.
    /// A named JK fit or a change to the correlation fit must be respected
    /// independently. Keep other methods on their original basis policies.
    pub(super) fn reference_jk_options(&self, m: &Molecule) -> RiJkOptions {
        if !matches!(self.method, Method::DoubleHybrid(_))
            || self
                .control
                .jk_basis
                .as_deref()
                .is_some_and(|b| !b.eq_ignore_ascii_case("auto"))
        {
            return self.jk_options();
        }
        let mut automatic = RiJkOptions::default();
        if let Some(first) = m.atom.first() {
            let preferred = RiJkOptions::preferred_basis(&first.basis.name);
            if preferred != automatic.auxiliary_basis_name
                && m.atom
                    .iter()
                    .all(|atom| RiJkOptions::preferred_basis(&atom.basis.name) == preferred)
                && crate::utils::read_basis::auxiliary_covers(
                    preferred,
                    m.atom.iter().map(|atom| atom.element.as_str()),
                )
            {
                automatic.auxiliary_basis_name = preferred.to_owned();
            }
        }
        automatic
    }

    /// Check the request independently of the executable. This also resolves
    /// basis entries, charge, spin and the embedded scalar core potentials.
    pub fn validate(&self) -> Result<()> {
        self.prepare().map(|_| ())
    }

    pub(super) fn prepare(&self) -> Result<Molecule> {
        let c = &self.control;
        ensure!(
            c.damping.is_none_or(|v| (0.0..1.0).contains(&v)),
            "damping must be between zero and one (exclusive upper limit)"
        );
        ensure!(
            c.diis_subspace.is_none_or(|n| n >= 2),
            "DIIS needs at least two vectors"
        );
        if self.method.uses_dft() {
            c.grid.validate()?;
        }
        if let Some(g) = &c.nonlocal_grid {
            g.validate()?;
        }
        if let Some(a) = c.relax {
            ensure!(
                matches!(a, Task::Optimize | Task::TransitionState)
                    && matches!(self.task, Task::Hessian | Task::Frequencies),
                "invalid job sequence"
            );
        }
        ensure!(c.irc_steps > 0, "IRC step limit must be positive");
        ensure!(
            c.threads > 0 && c.threads <= 4096,
            "nproc must be between 1 and 4096"
        );
        ensure!(
            c.memory_mb > 0 && c.memory_mb.checked_mul(1048576).is_some(),
            "invalid memory budget in MiB"
        );
        ensure!(
            self.charge.unsigned_abs() < i32::MAX as usize,
            "charge is out of range"
        );
        ensure!(self.multiplicity > 0, "multiplicity must be positive");
        ensure!(
            c.max_iterations != Some(0) && c.optimization_steps > 0,
            "iteration limits must be positive"
        );
        for x in [
            c.energy_tolerance,
            c.density_tolerance,
            c.orbital_tolerance,
            c.gradient_tolerance,
            Some(c.displacement_bohr),
            Some(c.temperature_k),
            Some(c.pressure_pa),
        ]
        .into_iter()
        .flatten()
        {
            ensure!(
                x > 0. && x.is_finite(),
                "thresholds, step, temperature and pressure must be positive and finite"
            );
        }
        ensure!(
            c.qrrho_cutoff_cm1.is_finite() && c.qrrho_cutoff_cm1 >= 0.,
            "qRRHO cutoff must be finite and nonnegative"
        );
        ensure!(
            !c.thermochemistry || self.task == Task::Frequencies,
            "thermochemistry requires Freq"
        );
        ensure!(
            !c.numerical_hessian || matches!(self.task, Task::Hessian | Task::Frequencies),
            "a numerical Hessian requires NumHessian or NumFreq"
        );
        ensure!(
            !c.direct || !self.fitted(),
            "DirectSCF and RIJK specify different SCF algorithms"
        );
        ensure!(
            c.jk_basis.is_none() || self.fitted(),
            "a JK basis requires a fitted SCF"
        );
        let mut m = Molecule::try_new(&self.xyz)?
            .charge(self.charge)
            .multi(self.multiplicity);
        for (i, a) in m.atom.iter().enumerate() {
            for b in &m.atom[..i] {
                ensure!(
                    a.coord
                        .iter()
                        .zip(b.coord)
                        .map(|(x, y)| (x - y).powi(2))
                        .sum::<f64>()
                        > 1e-14,
                    "coincident centers near atom {}",
                    i + 1
                );
            }
        }
        let xtb = matches!(self.method, Method::Gfn1Xtb);
        ensure!(
            !c.xtb_total_charge || (xtb && self.reference() == Spin::Unrestricted),
            "total-charge UHF requires unrestricted GFN1-xTB"
        );
        if xtb {
            ensure!(self.basis.is_empty(), "GFN1-xTB has its own basis");
            ensure!(
                !self.fitted()
                    && !c.direct
                    && c.dispersion.is_none()
                    && c.gcp.is_none()
                    && c.solvent.is_none(),
                "GFN1-xTB requires its built-in Hamiltonian settings"
            );
            ensure!(
                !m.atom.iter().any(|a| a.ghost),
                "GFN1-xTB does not support ghosts"
            );
        } else {
            let names = match self.method.fixed_basis() {
                Some(name) => {
                    ensure!(
                        self.basis.iter().all(|n| n.eq_ignore_ascii_case(name)),
                        "{} uses the fixed basis {name}",
                        self.method.name()
                    );
                    ensure!(
                        c.dispersion.is_none() && c.gcp.is_none(),
                        "a composite already defines its corrections"
                    );
                    vec![name.to_owned(); m.natoms]
                }
                None if self.basis.len() == 1 => vec![self.basis[0].clone(); m.natoms],
                None => {
                    ensure!(
                        self.basis.len() == m.natoms,
                        "supply an orbital basis for each atom"
                    );
                    self.basis.clone()
                }
            };
            m = m.basis_by_atom(&names)?;
        }
        let ne = m.electron_count()?;
        ensure!(ne > 0, "the molecule has no explicit electrons");
        let (alpha, _) = m.spin_partition(ne)?;
        if !xtb {
            ensure!(
                alpha <= m.atom.iter().map(|a| a.nao).sum(),
                "more occupied orbitals than basis functions"
            );
        }
        if self.fitted() {
            let name = self.reference_jk_options(&m).auxiliary_basis_name;
            crate::basis::require_fit(
                &name,
                "JK fitting",
                m.atom.iter().map(|a| a.element.as_str()),
            )?;
        }
        if matches!(
            self.method,
            Method::Mp2 { .. } | Method::Ccsd { .. } | Method::DirectRpa | Method::DoubleHybrid(_)
        ) {
            let (_, beta) = m.spin_partition(ne)?;
            c.frozen_core.frozen_occupied(&m, beta)?;
        }
        let spin = self.reference();
        if let Method::Mp2 { fitted } = self.method {
            // The RI-UMP2 energy routine and both UMP2 derivative routines
            // require conventional UHF orbitals. Do not silently drop RI-JK.
            if spin == Spin::Unrestricted && (fitted || self.task != Task::Energy) {
                ensure!(
                    !self.fitted(),
                    "RI-UMP2 and unrestricted MP2 derivatives require a conventional UHF reference. Use NoRIJK. The correlation fit is independent"
                );
            }
        }
        ensure!(
            !c.orbitals || spin != Spin::RestrictedOpenShell,
            "ROHF has no unique canonical orbital energies"
        );
        if matches!(
            self.method,
            Method::Mp2 { fitted: true } | Method::Ccsd { fitted: true, .. }
        ) {
            self.pair_auxiliary(&m)?;
        }
        ensure!(
            spin != Spin::Restricted || self.multiplicity == 1,
            "restricted closed shells require multiplicity 1"
        );
        if spin == Spin::RestrictedOpenShell {
            ensure!(
                matches!(
                    self.method,
                    Method::HartreeFock | Method::Ccsd { .. } | Method::Gfn1Xtb
                ),
                "ROHF is unavailable for {}",
                self.method.name()
            );
        }
        if matches!(
            self.task,
            Task::Frequencies | Task::Irc | Task::TransitionState
        ) {
            ensure!(
                m.natoms >= 2 && !m.atom.iter().any(|a| a.ghost),
                "this task requires at least two massive atoms and no ghosts"
            );
        }
        self.check_spectroscopy(&m)?;
        if let Some(response) = &self.excitations {
            ensure!(
                !matches!(self.method, Method::HartreeFock) || spin == Spin::Restricted,
                "CIS and TDHF require a closed shell"
            );
            self.response_options()?;
            ensure!(
                matches!(self.method, Method::Dft(_) | Method::HartreeFock),
                "linear response requires HF or an ordinary Kohn-Sham reference"
            );
            ensure!(response.roots != 0, "roots must be positive");
            ensure!(
                spin != Spin::RestrictedOpenShell,
                "use UKS for open-shell spectra"
            );
            ensure!(
                (spin == Spin::Unrestricted) == (response.channel == SpinChannel::Unrestricted),
                "incompatible reference and excitation spin channel"
            );
            if let Some(root) = response.target {
                ensure!(
                    root > 0 && root <= response.roots,
                    "target must lie in 1..={}",
                    response.roots
                );
            }
            if self.task != Task::Energy {
                ensure!(
                    response.target.is_some() && self.method.uses_dft(),
                    "excited-state forces require a selected TDDFT or TDA root"
                );
                ensure!(
                    matches!(self.task, Task::Gradient | Task::Optimize | Task::Hessian | Task::Frequencies)
                        || self.task.is_spectroscopy(),
                    "the selected state supports gradients, Hessians, frequencies, optimization and spectroscopy"
                );
            }
        }
        if matches!(self.method, Method::Ccsd { .. } | Method::DirectRpa) {
            ensure!(
                self.task == Task::Energy,
                "{} supports single points",
                self.method.name()
            );
        }
        if matches!(self.method, Method::DirectRpa) {
            ensure!(
                spin == Spin::Restricted,
                "direct RPA requires a closed shell"
            );
        }
        if !matches!(
            self.method,
            Method::Mp2 { fitted: true }
                | Method::Ccsd { fitted: true, .. }
                | Method::DoubleHybrid(_)
        ) {
            ensure!(
                c.correlation_basis.is_none(),
                "a correlation fit is unavailable for this model"
            );
        }
        if !self.method.uses_dft() && !xtb {
            self.hf_options().validate()?;
        }
        if self.method.uses_dft() {
            #[cfg(feature = "libxc")]
            self.validate_dft(&m)?;
            #[cfg(not(feature = "libxc"))]
            bail!("DFT requires the libxc feature");
        } else {
            ensure!(
                c.dispersion.is_none() && c.gcp.is_none(),
                "use an explicit composite or DFT method for empirical corrections"
            );
        }
        if c.solvent.is_some() {
            self.validate_solvent()?;
        }
        if c.dipole || c.orbitals {
            ensure!(
                matches!(self.method, Method::Dft(_) | Method::HartreeFock)
                    && self.task == Task::Energy
                    && self.excitations.is_none(),
                "request SCF properties in a ground-state single point"
            );
        }
        Ok(m)
    }
}

/// Update both coordinate stores used by the integral and optimization layers.
/// Values and steps are in bohr, in atom/x/y/z order.
pub(super) fn set_coords(m: &mut Molecule, coords: &[f64]) -> Result<()> {
    ensure!(
        coords.len() == 3 * m.natoms && coords.iter().all(|r| r.is_finite()),
        "invalid Cartesian coordinates"
    );
    for (i, xyz) in coords.chunks_exact(3).enumerate() {
        let p = [xyz[0], xyz[1], xyz[2]];
        m.atom[i].coord = p;
        m.xyz[i] = p;
    }
    Ok(())
}
