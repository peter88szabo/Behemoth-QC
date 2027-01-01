//! The self-consistent reaction field.
//!
//! The surface charges depend on the solute potential, which depends on the
//! density, which responds to the surface charges: the three must be solved
//! together. That is done here as an outer loop around the ordinary SCF --
//! converge the wavefunction in a fixed field of surface charges, rebuild the
//! charges from the converged density, repeat until the charges stop moving.
//!
//! Doing it this way rather than inside the SCF iteration is a deliberate
//! first choice. The surface charges are ordinary point charges, so every
//! electronic-structure method that already accepts a
//! [`PointChargeEnvironment`] gains solvation with no change to its SCF
//! driver, and the same code serves HF, every DFT functional and the xTB
//! Hamiltonians. The cost is several complete SCF runs instead of one;
//! folding the update into the SCF iteration is the obvious optimization and
//! changes no result, only the time.
//!
//! # Energy bookkeeping
//!
//! An SCF run in the field of the surface charges returns
//!
//! ```text
//! E_scf = E_0[rho] + V_NN + V . q
//! ```
//!
//! because the embedding adds the *whole* solute-charge interaction. The free
//! energy wanted is
//!
//! ```text
//! G = E_0[rho] + V_NN + (1/2) V . q  =  E_scf - (1/2) V . q
//! ```
//!
//! At finite outer tolerance, use the actual applied charges q rather
//! than inserting a different field after the SCF. The variational free
//! energy includes the surface work qᵀ S q/(2f). Since S q = −f V_in,
//! this work is −V_inᵀ q/2, even before V_out has reached V_in. This
//! identity also avoids division by zero for vacuum. At stationarity it
//! reduces to the usual half-interaction expression above. Cavitation and
//! dispersion are outside this electrostatic model.

use anyhow::{bail, ensure, Result};
use ndarray::Array2;

use crate::embedding::{LengthUnit, PointCharge, PointChargeEnvironment};
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;

use super::cavity::Cavity;
use super::conductor::{ConductorSolver, Scaling};
use super::potential::solute_potential;
use super::radii::bondi_radius;

/// Dielectric constants at 298 K of the solvents this code otherwise models
/// explicitly, so a continuum run and an explicit-droplet run can be set up
/// for the same liquid.
#[rustfmt::skip]
const DIELECTRIC: &[(&str, f64)] = &[
    ("water", 78.39), ("methanol", 32.61), ("ethanol", 24.85),
    ("propan-1-ol", 20.52), ("propan-2-ol", 19.26), ("2-methylpropan-2-ol", 12.47),
    ("acetone", 20.49), ("butanone", 18.25), ("acetaldehyde", 21.0), ("propanal", 18.5),
    ("acetonitrile", 35.69), ("dimethyl-sulfoxide", 46.83),
    ("dimethyl-ether", 5.02), ("ethyl-methyl-ether", 4.34), ("diethyl-ether", 4.24),
    ("tetrahydrofuran", 7.43), ("dichloromethane", 8.93), ("chloroform", 4.71),
    ("benzene", 2.27), ("toluene", 2.37), ("cyclohexane", 2.02), ("hexane", 1.88),
    ("acetic-acid", 6.25), ("phenol", 12.4), ("vacuum", 1.0),
];

/// Dielectric constant of a named solvent at 298 K.
pub fn dielectric_constant(solvent: &str) -> Result<f64> {
    let key = solvent.trim().to_ascii_lowercase().replace([' ', '_'], "-");
    match DIELECTRIC.iter().find(|(name, _)| *name == key) {
        Some(&(_, eps)) => Ok(eps),
        None => {
            let known: Vec<&str> = DIELECTRIC.iter().map(|(n, _)| *n).collect();
            bail!("no tabulated dielectric constant for `{solvent}`; give one explicitly, or use one of: {}", known.join(", "))
        }
    }
}

#[derive(Clone, Debug)]
pub struct CpcmOptions {
    /// Static dielectric constant of the solvent.
    pub epsilon: f64,
    /// Which conductor scaling to apply.
    pub scaling: Scaling,
    /// Lebedev points per atomic sphere before burial is applied.
    pub points_per_sphere: usize,
    /// Factor applied to the Bondi radii.
    pub radius_scale: f64,
    /// Width of the burial switching shell, as a fraction of each sphere's
    /// radius. Zero cuts tesserae hard, which is marginally cheaper and has
    /// **no usable gradient**: the energy steps as tesserae appear and
    /// vanish. Anything positive grades the burial smoothly; see
    /// [`crate::solvation::switching`].
    pub switching_width: f64,
    /// Outer self-consistency limit.
    pub max_iterations: usize,
    /// Maximum changes in free and polarization energy per step, Eh.
    pub energy_tolerance: f64,
    /// Maximum absolute change of an individual surface charge, e.
    pub charge_tolerance: f64,
    /// Maximum change in solute potential at a tessera, Eh/e.
    pub potential_tolerance: f64,
    pub verbosity: u8,
}

impl Default for CpcmOptions {
    fn default() -> Self {
        Self {
            epsilon: 78.39,
            scaling: Scaling::CPcm,
            points_per_sphere: 302,
            radius_scale: 1.2,
            switching_width: crate::solvation::switching::DEFAULT_SWITCHING_WIDTH,
            max_iterations: 25,
            energy_tolerance: 1.0e-8,
            charge_tolerance: 1.0e-8,
            potential_tolerance: 1.0e-7,
            verbosity: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ContinuumResult {
    /// Variational solution free energy in Eh at the returned density
    /// and the surface charges actually supplied to the last SCF.
    pub free_energy: f64,
    /// Last SCF total energy in Eh, including the full field interaction.
    pub scf_energy_in_field: f64,
    /// Interaction plus surface work in Eh. At stationarity this is Vᵀq/2.
    pub polarization_energy: f64,
    /// Sum of the surface charges.
    pub total_surface_charge: f64,
    pub tesserae: usize,
    pub surface_area: f64,
    pub outer_iterations: usize,
    /// Actual last SCF input charges, in tessera order, e.
    pub charges: Vec<f64>,
    /// Total AO density returned by that SCF.
    pub density: Array2<f64>,
    /// Maximum |q(P_out) − q_applied| per tessera, e.
    pub charge_residual: f64,
    /// Maximum |V(P_out) − V(P_in)| per tessera, Eh/e.
    pub potential_residual: f64,
    /// Absolute change of the equilibrium polarization functional, Eh.
    pub polarization_change: f64,
    /// Absolute change of G between two embedded solves, Eh. Unavailable
    /// when the iteration budget only allowed a single embedded solve.
    pub free_energy_change: Option<f64>,
    /// A failed last iterate is diagnostic only.
    pub converged: bool,
}

impl ContinuumResult {
    /// Production consumers require a stationary field before publishing
    /// energies or evaluating derivatives of the solute plus continuum.
    pub fn ensure_converged(&self) -> Result<()> {
        ensure!(self.converged,
            "the continuum reaction field did not converge in {} outer iterations (max |dq| {:.3e} e, max |dV| {:.3e} Eh/e, |dEpol| {:.3e} Eh, |dG| {} Eh)",
            self.outer_iterations, self.charge_residual, self.potential_residual,
            self.polarization_change, self.free_energy_change.map_or_else(|| "unavailable".into(), |v| format!("{v:.3e}")));
        Ok(())
    }
}

/// One conductor solution at fixed solute density. Potential and charges
/// are always carried together so their half-interaction cannot be stale.
struct Surface {
    potential: Vec<f64>,
    charges: Vec<f64>,
    polarization: f64,
}

/// Infinity norm of a surface-vector difference in its original units.
/// Reject a changed tessera count and non-finite arithmetic explicitly.
fn max_difference(left: &[f64], right: &[f64]) -> Result<f64> {
    ensure!(
        left.len() == right.len(),
        "inconsistent continuum surface dimensions"
    );
    let mut largest = 0.0_f64;
    for (a, b) in left.iter().zip(right) {
        let delta = (a - b).abs();
        ensure!(delta.is_finite(), "non-finite reaction field residual");
        largest = largest.max(delta);
    }
    Ok(largest)
}

/// A prepared cavity and its conductor solver for one geometry.
pub struct ContinuumSolvation {
    cavity: Cavity,
    solver: ConductorSolver,
    options: CpcmOptions,
}

impl ContinuumSolvation {
    /// Builds the cavity from the molecule's own geometry and Bondi radii.
    pub fn new(molecule: &Molecule, options: CpcmOptions) -> Result<Self> {
        ensure!(
            options.epsilon.is_finite() && options.epsilon >= 1.0,
            "the dielectric constant must be finite and at least one"
        );
        ensure!(
            options.radius_scale.is_finite() && options.radius_scale > 0.0,
            "the cavity radius scale must be finite and positive"
        );
        ensure!(
            options.switching_width.is_finite() && options.switching_width >= 0.0,
            "invalid cavity switching width"
        );
        ensure!(
            options.max_iterations > 0,
            "the continuum needs a positive outer iteration limit"
        );
        for (name, value) in [
            ("energy", options.energy_tolerance),
            ("charge", options.charge_tolerance),
            ("potential", options.potential_tolerance),
        ] {
            ensure!(
                value.is_finite() && value > 0.0,
                "continuum {name} tolerance must be finite and positive"
            );
        }
        let centres: Vec<[f64; 3]> = molecule.atom.iter().map(|a| a.coord).collect();
        let radii: Vec<f64> = molecule
            .atom
            .iter()
            .map(|a| Ok(bondi_radius(&a.element)? * options.radius_scale))
            .collect::<Result<_>>()?;
        let cavity = if options.switching_width > 0.0 {
            Cavity::build_smooth(
                &centres,
                &radii,
                options.points_per_sphere,
                options.switching_width,
            )?
        } else {
            Cavity::build(&centres, &radii, options.points_per_sphere)?
        };
        let solver = ConductorSolver::new(&cavity, options.epsilon, options.scaling)?;
        Ok(Self {
            cavity,
            solver,
            options,
        })
    }

    /// The conductor solver, for tests that need to reproduce the ground-state
    /// charge construction without going through the whole SCF loop.
    #[cfg(test)]
    pub(crate) fn solver_for_tests(&self) -> &ConductorSolver {
        &self.solver
    }

    /// Static dielectric and conductor scaling used for both the outer
    /// equilibrium and the reaction of the solvent to a transition density.
    pub(crate) fn dielectric_model(&self) -> (f64, Scaling) {
        (self.options.epsilon, self.options.scaling)
    }

    /// The continuum marker and response kernel must use exactly the
    /// dielectric and scaling used to build this conductor.
    pub(crate) fn check_model(&self, epsilon: f64, scaling: Scaling) -> Result<()> {
        ensure!(
            self.dielectric_model() == (epsilon, scaling),
            "continuum model does not match the prepared dielectric and scaling"
        );
        Ok(())
    }

    /// Build the complete tessera potential (Eh/e), induced charges (e)
    /// and the stationary polarization functional for one density (Eh).
    fn surface(
        &self,
        molecule: &mut Molecule,
        representation: RhfBasisRepresentation,
        density: &Array2<f64>,
        points: &[[f64; 3]],
    ) -> Result<Surface> {
        ensure!(
            density.iter().all(|v| v.is_finite()),
            "non-finite continuum SCF density"
        );
        let potential = solute_potential(molecule, density, representation, points)?;
        ensure!(
            potential.iter().all(|v| v.is_finite()),
            "non-finite solute potential"
        );
        let charges = self.solver.charges(&potential)?;
        let polarization = ConductorSolver::energy(&potential, &charges);
        ensure!(polarization.is_finite(), "non-finite polarization energy");
        Ok(Surface {
            potential,
            charges,
            polarization,
        })
    }

    /// Compare a repeated gradient calculation in the same fixed field
    /// with the electronic solution used for the free energy (both Eh).
    /// A change of SCF solution must not be hidden by replacing its energy.
    pub fn check_field_energy(&self, result: &ContinuumResult, repeated: f64) -> Result<()> {
        result.ensure_converged()?;
        let error = (repeated - result.scf_energy_in_field).abs();
        ensure!(
            error <= self.options.energy_tolerance,
            "the gradient SCF changed the energy in the converged field by {error:.3e} Eh"
        );
        Ok(())
    }

    /// The conductor scaling `f(eps)` in use.
    pub fn conductor_scale(&self) -> f64 {
        self.solver.scale()
    }

    /// The charges a given potential at the tesserae would induce.
    ///
    /// Exposed so a response or excited-state calculation can ask what field a
    /// density other than the ground state's would produce, without rebuilding
    /// the conductor solver.
    pub fn charges_from_potential(&self, potential: &[f64]) -> Result<Vec<f64>> {
        self.solver.charges(potential)
    }

    pub fn cavity(&self) -> &Cavity {
        &self.cavity
    }

    /// The surface charges as an embedding environment, for handing to any
    /// method that accepts point charges.
    pub fn environment(&self, charges: &[f64]) -> Result<PointChargeEnvironment> {
        ensure!(
            charges.len() == self.cavity.len(),
            "one charge per tessera is required"
        );
        Ok(PointChargeEnvironment::new(
            self.cavity
                .tesserae
                .iter()
                .zip(charges)
                .map(|(t, &q)| PointCharge::new(q, t.position, LengthUnit::Bohr))
                .collect::<Result<Vec<_>>>()?,
        ))
    }

    /// The solvation terms of the nuclear gradient.
    ///
    /// Returns exactly what an ordinary point-charge-embedded SCF gradient
    /// does **not** already contain, so the caller adds the two:
    ///
    /// ```text
    /// dG/dR_A = [SCF gradient, tesserae held fixed]_A + (what this returns)_A
    /// ```
    ///
    /// Two terms are missing from that SCF gradient. The tesserae ride their
    /// own atoms, so the force on each surface charge has to be handed back
    /// to the atom carrying it; and the conductor matrix itself deforms,
    /// because the tesserae move and their switched areas change.
    ///
    /// Nothing here accounts for `drho/dR` or `dq/dR`, and nothing needs to:
    /// the free energy is stationary with respect to both, so their
    /// derivatives drop out of the total. That is what makes an analytic
    /// solvation gradient cheap rather than a second self-consistency
    /// problem.
    ///
    /// Requires a smoothly switched cavity. With a hard cut the energy is
    /// discontinuous in the nuclear coordinates and no gradient of it exists,
    /// so this refuses rather than returning a number that looks plausible.
    pub fn gradient(
        &self,
        molecule: &mut Molecule,
        representation: RhfBasisRepresentation,
        density: &Array2<f64>,
        charges: &[f64],
    ) -> Result<Vec<[f64; 3]>> {
        ensure!(
            self.options.switching_width > 0.0,
            "a solvation gradient needs a smoothly switched cavity; set `switching_width` above \
             zero (the hard-cut surface is discontinuous in the nuclear coordinates and has no \
             gradient)"
        );
        ensure!(
            charges.len() == self.cavity.len(),
            "one charge per tessera is required"
        );
        // A gradient callback can re-run the SCF, or an API caller can
        // supply a stale density. Stationarity is required for the terms
        // proportional to dq/dR to drop out of the nuclear derivative.
        let points: Vec<_> = self.cavity.tesserae.iter().map(|t| t.position).collect();
        let actual = self.surface(molecule, representation, density, &points)?;
        let residual = max_difference(charges, &actual.charges)?;
        ensure!(
            residual <= self.options.charge_tolerance,
            "continuum gradient density and applied field disagree (max |dq| {residual:.3e} e)"
        );
        // A weakly polarizable medium or a tiny tessera can give a
        // small charge change even when the underlying potential moved.
        // Recover the potential that generated this exact input field.
        let applied = self.solver.applied_potential(charges)?;
        let dv = max_difference(&applied, &actual.potential)?;
        ensure!(
            dv <= self.options.potential_tolerance,
            "continuum gradient density and applied field disagree (max |dV| {dv:.3e} Eh/e)"
        );
        let atoms = molecule.atom.len();

        // The force on each surface charge, from the same machinery that
        // serves `--pcgrad`; its `point_charge_gradient` is `q_i dV_i/dr_i`.
        let environment = self.environment(charges)?;
        let prepared = crate::embedding::PreparedGaussianEmbedding::new(
            molecule,
            &environment,
            representation,
        )?;
        let embedding = prepared.gradient(density)?;
        let mut gradient = super::gradient::project_tessera_forces(
            &self.cavity,
            &embedding.point_charge_gradient,
            atoms,
        )?;

        // ...and the deformation of the conductor matrix.
        let surface = super::gradient::conductor_matrix_gradient(
            &self.cavity,
            charges,
            super::conductor::SurfaceElements::Gaussian,
            self.solver.scale(),
            atoms,
        )?;
        for (total, term) in gradient.iter_mut().zip(&surface) {
            for axis in 0..3 {
                total[axis] += term[axis];
            }
        }
        Ok(gradient)
    }

    /// Runs the reaction field to self-consistency.
    ///
    /// `scf` is handed the current surface-charge environment (`None` on the
    /// first pass, which is the gas-phase reference) and must return the SCF
    /// total energy together with the converged total AO density in
    /// `representation`. The low-level result includes the last iterate
    /// on exhaustion. Call `ContinuumResult::ensure_converged` before using
    /// it as a physical state. A failed iteration restores the original
    /// embedding and marker even if the callback installed a trial field.
    pub fn solve<F>(
        &self,
        molecule: &mut Molecule,
        representation: RhfBasisRepresentation,
        scf: F,
    ) -> Result<ContinuumResult>
    where
        F: FnMut(&mut Molecule, Option<&PointChargeEnvironment>) -> Result<(f64, Array2<f64>)>,
    {
        let previous_field = molecule.method.coulomb_embedding.clone();
        let previous_marker = molecule.method.polarizable_continuum.clone();
        let result = self.iterate(molecule, representation, scf);
        if !matches!(&result, Ok(state) if state.converged) {
            molecule.method.coulomb_embedding = previous_field;
            molecule.method.polarizable_continuum = previous_marker;
        }
        result
    }

    /// A fixed-point pass maps the applied field to a converged density
    /// and then to a candidate field. Only a *subsequent* SCF may use
    /// the candidate. A small scalar energy change alone can hide a
    /// redistribution of equal and opposite charges over the cavity.
    fn iterate<F>(
        &self,
        molecule: &mut Molecule,
        representation: RhfBasisRepresentation,
        mut scf: F,
    ) -> Result<ContinuumResult>
    where
        F: FnMut(&mut Molecule, Option<&PointChargeEnvironment>) -> Result<(f64, Array2<f64>)>,
    {
        let points: Vec<_> = self.cavity.tesserae.iter().map(|t| t.position).collect();
        let (gas_energy, initial_density) = scf(molecule, None)?;
        ensure!(gas_energy.is_finite(), "non-finite vacuum SCF energy");
        let mut applied = self.surface(molecule, representation, &initial_density, &points)?;
        let mut previous_free: Option<f64> = None;
        for iteration in 1..=self.options.max_iterations {
            let environment = self.environment(&applied.charges)?;
            let (energy, density) = scf(molecule, Some(&environment))?;
            ensure!(
                energy.is_finite(),
                "non-finite SCF energy in the reaction field"
            );
            let candidate = self.surface(molecule, representation, &density, &points)?;
            let charge_residual = max_difference(&candidate.charges, &applied.charges)?;
            let potential_residual = max_difference(&candidate.potential, &applied.potential)?;
            let polarization_change = (candidate.polarization - applied.polarization).abs();

            // The returned energy includes V_outᵀ q_applied. Add the
            // positive work of forming q_applied, −V_inᵀ q_applied / 2.
            let free_energy = energy - applied.polarization;
            let interaction = 2.0 * ConductorSolver::energy(&candidate.potential, &applied.charges);
            let polarization_energy = interaction - applied.polarization;
            let free_energy_change = previous_free.map(|last| (free_energy - last).abs());
            ensure!(
                free_energy.is_finite()
                    && polarization_energy.is_finite()
                    && polarization_change.is_finite()
                    && free_energy_change.iter().all(|v| v.is_finite()),
                "non-finite continuum energy or energy change"
            );
            let converged = free_energy_change.is_some_and(|d| d <= self.options.energy_tolerance)
                && polarization_change <= self.options.energy_tolerance
                && charge_residual <= self.options.charge_tolerance
                && potential_residual <= self.options.potential_tolerance;
            if self.options.verbosity > 0 {
                let delta =
                    free_energy_change.map_or_else(|| "first".into(), |d| format!("{d:.2e}"));
                println!("  CPCM {iteration:>3}  G {free_energy:>16.10} Eh  |dG| {delta}  |dEpol| {polarization_change:.2e} Eh  max |dq| {charge_residual:.2e} e  max |dV| {potential_residual:.2e} Eh/e");
            }
            if converged || iteration == self.options.max_iterations {
                return Ok(ContinuumResult {
                    free_energy,
                    scf_energy_in_field: energy,
                    polarization_energy,
                    total_surface_charge: applied.charges.iter().sum(),
                    tesserae: self.cavity.len(),
                    surface_area: self.cavity.surface_area(),
                    outer_iterations: iteration,
                    charges: applied.charges,
                    density,
                    charge_residual,
                    potential_residual,
                    polarization_change,
                    free_energy_change,
                    converged,
                });
            }
            previous_free = Some(free_energy);
            applied = candidate;
        }
        bail!("invalid continuum iteration budget")
    }
}
