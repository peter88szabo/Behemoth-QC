//! Variable-cell relaxation: atoms and lattice together.
//!
//! # Fractional coordinates, not Cartesian
//!
//! The atomic variables are fractional. A cell step then carries the molecules
//! with it, instead of shearing the cell through them and leaving every atom
//! badly placed; for a molecular crystal that is the difference between
//! converging in tens of cycles and not converging. It also makes the cell
//! gradient simple, because the virial is already the strain derivative at
//! fixed fractional coordinates -- see [`super::stress`].
//!
//! # Symmetric strain, not nine cell components
//!
//! The cell variables are the six independent components of a symmetric strain
//! measured from the starting cell, `h(e) = (1 + eps(e)) h0`. Optimizing all
//! nine components of `h` instead would add three directions -- rigid
//! rotations of the cell -- along which the energy is exactly flat. A
//! quasi-Newton method has no curvature to work with there, and the inverse
//! Hessian grows without bound in those directions.
//!
//! # Two convergence criteria, not one
//!
//! Force is hartree per bohr and stress is hartree per bohr cubed. They are
//! different physical quantities with different meaningful magnitudes, so they
//! are tested separately. Folding them into a single RMS over the variable
//! vector -- which is what happens if a Cartesian optimizer is handed this
//! problem unchanged -- means whichever has the larger numbers decides
//! convergence for both.
//!
//! # Pressure
//!
//! With an external pressure the objective is the enthalpy `H = E + p V`. The
//! energy alone has its minimum at zero stress; the enthalpy has its minimum at
//! a stress that balances `p`, which is what a compressed crystal means.

use anyhow::{bail, Result};

use super::energy::mesh_for;
use super::gradient::periodic_tasi_gradient;
use super::options::PeriodicTasiOptions;
use super::stress::{
    cartesian_from_fractional, cell_gradient_fixed_fractional, fractional_from_cartesian, invert,
    pressure_from_virial, stress_from_virial,
};
use crate::hamiltonian::tasi_eht_hamiltonian::TasiEhtParams;
use crate::molecule::Molecule;
use crate::numeric::lattice::{determinant, Lattice};

/// Voigt order: `xx, yy, zz, yz, xz, xy`.
const VOIGT: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)];

/// What is allowed to move.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RelaxationMode {
    /// Atoms and cell together.
    #[default]
    AtomsAndCell,
    /// Atoms only, at fixed cell.
    AtomsOnly,
    /// Cell only, at fixed fractional coordinates.
    CellOnly,
}

/// Settings for a variable-cell relaxation.
#[derive(Debug, Clone, Copy)]
pub struct CellOptimizationOptions {
    pub mode: RelaxationMode,
    pub max_cycles: usize,
    /// Largest tolerated force component, hartree per bohr.
    pub force_threshold: f64,
    /// Largest tolerated stress component, hartree per bohr cubed.
    pub stress_threshold: f64,
    /// Tolerated energy change between cycles, hartree.
    pub energy_threshold: f64,
    /// External pressure, hartree per bohr cubed. Minimizes `E + p V`.
    pub external_pressure: f64,
    /// Largest fractional-coordinate change in one step.
    pub max_fractional_step: f64,
    /// Largest strain component change in one step.
    pub max_strain_step: f64,
    pub verbosity: u8,
}

impl Default for CellOptimizationOptions {
    fn default() -> Self {
        Self {
            mode: RelaxationMode::AtomsAndCell,
            max_cycles: 200,
            force_threshold: 3.0e-4,
            // About 0.03 GPa, the scale below which a lattice constant has
            // stopped moving meaningfully for a semiempirical model.
            stress_threshold: 1.0e-6,
            energy_threshold: 1.0e-7,
            external_pressure: 0.0,
            max_fractional_step: 0.05,
            max_strain_step: 0.02,
            verbosity: 1,
        }
    }
}

/// The outcome of a relaxation.
#[derive(Debug, Clone)]
pub struct CellOptimizationResult {
    /// The relaxed geometry, coordinates in bohr.
    pub molecule: Molecule,
    /// The relaxed cell.
    pub lattice: Lattice,
    pub energy: f64,
    /// `E + p V`, equal to the energy when no pressure was applied.
    pub enthalpy: f64,
    pub volume: f64,
    pub cycles: usize,
    pub converged: bool,
    pub max_force: f64,
    pub max_stress: f64,
    pub pressure: f64,
}

/// The strain matrix for a Voigt vector.
fn strain_matrix(voigt: &[f64; 6]) -> [[f64; 3]; 3] {
    let mut strain = [[0.0; 3]; 3];
    for (index, (row, column)) in VOIGT.iter().enumerate() {
        strain[*row][*column] = voigt[index];
        strain[*column][*row] = voigt[index];
    }
    strain
}

/// `(1 + eps) h0`.
fn strained_lattice(reference: &Lattice, voigt: &[f64; 6]) -> Lattice {
    let strain = strain_matrix(voigt);
    let mut out = [[0.0; 3]; 3];
    for vector in 0..3 {
        for axis in 0..3 {
            out[vector][axis] = reference[vector][axis];
            for component in 0..3 {
                out[vector][axis] += strain[axis][component] * reference[vector][component];
            }
        }
    }
    out
}

/// Contract a matrix with `d eps / d e_k`, giving the six Voigt derivatives.
///
/// The off-diagonal components pick up both halves of the symmetric pair,
/// which is what makes this the derivative with respect to an *independent*
/// shear rather than half of one.
fn voigt_derivative(matrix: &[[f64; 3]; 3]) -> [f64; 6] {
    let mut out = [0.0; 6];
    for (index, (row, column)) in VOIGT.iter().enumerate() {
        out[index] = if row == column {
            matrix[*row][*column]
        } else {
            matrix[*row][*column] + matrix[*column][*row]
        };
    }
    out
}

/// One point of the relaxation: geometry, energy and both gradients.
struct Evaluation {
    molecule: Molecule,
    lattice: Lattice,
    energy: f64,
    enthalpy: f64,
    volume: f64,
    /// `dH/df`, three per atom.
    fractional_gradient: Vec<f64>,
    /// `dH/de`, Voigt.
    strain_gradient: [f64; 6],
    max_force: f64,
    max_stress: f64,
    pressure: f64,
    /// Basis functions that survived the orthogonalization.
    retained_orbitals: usize,
}

/// Evaluate at fractional coordinates `fractional` and strain `voigt`.
fn evaluate(
    template: &Molecule,
    params: &TasiEhtParams,
    options: &PeriodicTasiOptions,
    reference: &Lattice,
    fractional: &[f64],
    voigt: &[f64; 6],
    external_pressure: f64,
    tol: f64,
) -> Result<Evaluation> {
    let lattice = strained_lattice(reference, voigt);
    let volume = determinant(&lattice).abs();
    if volume < 1.0e-6 {
        bail!("the cell collapsed during relaxation (volume {volume:.3e} bohr^3)");
    }

    let mut molecule = template.clone();
    for atom in 0..molecule.atom.len() {
        let coordinates = [
            fractional[3 * atom],
            fractional[3 * atom + 1],
            fractional[3 * atom + 2],
        ];
        let position = cartesian_from_fractional(&coordinates, &lattice);
        molecule.atom[atom].coord = position;
        molecule.xyz[atom] = position;
    }

    // Nuclei this close share a basis function for all practical purposes: the
    // minimal-basis overlap goes to one, the metric becomes numerically
    // singular, and the Loewdin transform amplifies the near-null direction by
    // 1/sqrt(lambda). The "energy" that comes back is then arbitrarily
    // negative, and a line search reading only that number will chase it. No
    // real bond is anywhere near this short, so refusing here costs nothing.
    const MINIMUM_SEPARATION: f64 = 0.7;
    for left in 0..molecule.atom.len() {
        for right in (left + 1)..molecule.atom.len() {
            let separation = (0..3)
                .map(|axis| {
                    (molecule.atom[left].coord[axis] - molecule.atom[right].coord[axis]).powi(2)
                })
                .sum::<f64>()
                .sqrt();
            if separation < MINIMUM_SEPARATION {
                bail!(
                    "atoms {left} and {right} are {separation:.3} bohr apart, inside the                      {MINIMUM_SEPARATION} bohr floor where the minimal basis is linearly dependent"
                );
            }
        }
    }

    let mut scaled = *options;
    scaled.lattice = lattice;
    let result = periodic_tasi_gradient(&molecule, params, &scaled, tol)?;

    // dH/df_ij = sum_a g_ia h_ja, with the enthalpy's volume term independent
    // of the fractional coordinates.
    let mut fractional_gradient = vec![0.0; fractional.len()];
    for atom in 0..molecule.atom.len() {
        for vector in 0..3 {
            let mut value = 0.0;
            for axis in 0..3 {
                value += result.gradient[3 * atom + axis] * lattice[vector][axis];
            }
            fractional_gradient[3 * atom + vector] = value;
        }
    }

    // dH/de: the virial mapped back onto the *reference* cell, plus p dV/de.
    let cell_gradient = cell_gradient_fixed_fractional(&result.virial, &lattice)
        .ok_or_else(|| anyhow::anyhow!("singular cell during relaxation"))?;
    let mut mapped = [[0.0f64; 3]; 3];
    for axis in 0..3 {
        for component in 0..3 {
            for vector in 0..3 {
                mapped[axis][component] +=
                    cell_gradient[vector][axis] * reference[vector][component];
            }
        }
    }
    if external_pressure != 0.0 {
        // dV/d eps_ab = V [(1 + eps)^-1]_ba, so the volume term contracts the
        // same way as the energy term does.
        let strain = strain_matrix(voigt);
        let mut deformation = [[0.0f64; 3]; 3];
        for axis in 0..3 {
            for component in 0..3 {
                deformation[axis][component] =
                    strain[axis][component] + if axis == component { 1.0 } else { 0.0 };
            }
        }
        let inverse = invert(&deformation)
            .ok_or_else(|| anyhow::anyhow!("degenerate strain during relaxation"))?;
        for axis in 0..3 {
            for component in 0..3 {
                mapped[axis][component] += external_pressure * volume * inverse[component][axis];
            }
        }
    }
    let strain_gradient = voigt_derivative(&mapped);

    let stress = stress_from_virial(&result.virial, &lattice);
    let max_force = result
        .gradient
        .iter()
        .fold(0.0_f64, |worst, value| worst.max(value.abs()));
    let max_stress = stress
        .iter()
        .flat_map(|row| row.iter())
        .fold(0.0_f64, |worst, value| worst.max(value.abs()));

    Ok(Evaluation {
        molecule,
        lattice,
        energy: result.energy.e_tot,
        enthalpy: result.energy.e_tot + external_pressure * volume,
        volume,
        fractional_gradient,
        strain_gradient,
        max_force,
        max_stress,
        pressure: pressure_from_virial(&result.virial, &lattice),
        retained_orbitals: result.energy.retained_orbitals,
    })
}

/// Relax a periodic cell.
///
/// `mol` carries the contents of one cell and `options.lattice` the starting
/// cell. `tol` is the eigensolver's linear-dependence threshold.
pub fn optimize_cell(
    mol: &Molecule,
    params: &TasiEhtParams,
    options: &PeriodicTasiOptions,
    settings: &CellOptimizationOptions,
    tol: f64,
) -> Result<CellOptimizationResult> {
    let atoms = mol.atom.len();
    let reference = options.lattice;

    let mut fractional = vec![0.0; 3 * atoms];
    for atom in 0..atoms {
        let coordinates = fractional_from_cartesian(mol.atom[atom].coord, &reference)
            .ok_or_else(|| anyhow::anyhow!("the starting cell is singular"))?;
        fractional[3 * atom..3 * atom + 3].copy_from_slice(&coordinates);
    }
    let mut voigt = [0.0f64; 6];

    let relax_atoms = settings.mode != RelaxationMode::CellOnly;
    let relax_cell = settings.mode != RelaxationMode::AtomsOnly;
    let dimension = if relax_atoms { 3 * atoms } else { 0 } + if relax_cell { 6 } else { 0 };
    if dimension == 0 {
        bail!("nothing to relax: both atoms and cell are frozen");
    }

    // Pack the active variables' gradients into one vector for the update.
    let pack = |evaluation: &Evaluation| -> Vec<f64> {
        let mut out = Vec::with_capacity(dimension);
        if relax_atoms {
            out.extend_from_slice(&evaluation.fractional_gradient);
        }
        if relax_cell {
            out.extend_from_slice(&evaluation.strain_gradient);
        }
        out
    };

    if settings.verbosity > 0 {
        let mesh = mesh_for(options)?;
        println!();
        println!("Variable-cell relaxation");
        println!(
            "  Mode:      {}",
            match settings.mode {
                RelaxationMode::AtomsAndCell => "atoms and cell",
                RelaxationMode::AtomsOnly => "atoms only, cell frozen",
                RelaxationMode::CellOnly => "cell only, fractional coordinates frozen",
            }
        );
        println!(
            "  Sampling:  {} k-point(s)",
            mesh.points.len()
        );
        println!(
            "  Converged when max|force| < {:.1e} Eh/bohr and max|stress| < {:.1e} Eh/bohr^3",
            settings.force_threshold, settings.stress_threshold
        );
        if settings.external_pressure != 0.0 {
            println!(
                "  External pressure: {:.6} Eh/bohr^3 ({:.3} GPa); minimizing E + pV",
                settings.external_pressure,
                settings.external_pressure * 29421.0265
            );
        }
        println!();
        println!("  cycle        enthalpy        dH       max|F|     max|sigma|      volume");
    }

    let mut current = evaluate(
        mol,
        params,
        options,
        &reference,
        &fractional,
        &voigt,
        settings.external_pressure,
        tol,
    )?;
    // A diagonal starting inverse Hessian. The atomic block is scaled by the
    // squared cell size because a fractional coordinate is dimensionless and
    // its curvature carries that factor; the cell block by the volume, which
    // is what turns a stress into an energy.
    let cell_scale: f64 = (0..3)
        .map(|vector| {
            (0..3)
                .map(|axis| reference[vector][axis].powi(2))
                .sum::<f64>()
        })
        .sum::<f64>()
        / 3.0;
    let mut inverse_hessian = vec![0.0; dimension * dimension];
    for index in 0..dimension {
        let curvature = if relax_atoms && index < 3 * atoms {
            0.5 * cell_scale
        } else {
            2.0 * current.volume
        };
        inverse_hessian[index * dimension + index] = 1.0 / curvature;
    }

    let starting_orbitals = current.retained_orbitals;
    let mut gradient = pack(&current);
    let mut converged = false;
    let mut cycles = 0;

    for cycle in 1..=settings.max_cycles {
        cycles = cycle;
        if settings.verbosity > 0 {
            println!(
                "  {:5}  {:16.10}  {:>9}  {:.3e}   {:.3e}   {:10.3}",
                cycle - 1,
                current.enthalpy,
                "-",
                current.max_force,
                current.max_stress,
                current.volume
            );
        }
        let force_ok = !relax_atoms || current.max_force < settings.force_threshold;
        let stress_ok = !relax_cell || current.max_stress < settings.stress_threshold;
        if force_ok && stress_ok {
            converged = true;
            break;
        }

        // Quasi-Newton direction.
        let mut direction = vec![0.0; dimension];
        for row in 0..dimension {
            for column in 0..dimension {
                direction[row] -= inverse_hessian[row * dimension + column] * gradient[column];
            }
        }
        // Downhill check: a lost-positive-definite Hessian falls back to
        // steepest descent rather than walking uphill.
        let slope: f64 = direction
            .iter()
            .zip(&gradient)
            .map(|(step, value)| step * value)
            .sum();
        if slope >= 0.0 {
            for (index, value) in gradient.iter().enumerate() {
                let curvature = if relax_atoms && index < 3 * atoms {
                    0.5 * cell_scale
                } else {
                    2.0 * current.volume
                };
                direction[index] = -value / curvature;
            }
        }

        // Independent step caps: a fractional coordinate and a strain are not
        // the same kind of number, so one limit for both would either let the
        // cell run away or crawl the atoms.
        let mut scale = 1.0_f64;
        if relax_atoms {
            let worst = direction[..3 * atoms]
                .iter()
                .fold(0.0_f64, |worst, value| worst.max(value.abs()));
            if worst > settings.max_fractional_step {
                scale = scale.min(settings.max_fractional_step / worst);
            }
        }
        if relax_cell {
            let offset = if relax_atoms { 3 * atoms } else { 0 };
            let worst = direction[offset..]
                .iter()
                .fold(0.0_f64, |worst, value| worst.max(value.abs()));
            if worst > settings.max_strain_step {
                scale = scale.min(settings.max_strain_step / worst);
            }
        }

        // Backtracking until the enthalpy actually decreases.
        let mut accepted: Option<Evaluation> = None;
        let mut step = vec![0.0; dimension];
        for _ in 0..12 {
            for (index, value) in direction.iter().enumerate() {
                step[index] = scale * value;
            }
            let mut trial_fractional = fractional.clone();
            let mut trial_voigt = voigt;
            if relax_atoms {
                for index in 0..3 * atoms {
                    trial_fractional[index] += step[index];
                }
            }
            if relax_cell {
                let offset = if relax_atoms { 3 * atoms } else { 0 };
                for index in 0..6 {
                    trial_voigt[index] += step[offset + index];
                }
            }
            match evaluate(
                mol,
                params,
                options,
                &reference,
                &trial_fractional,
                &trial_voigt,
                settings.external_pressure,
                tol,
            ) {
                // A step that loses basis functions is rejected even if its
                // "energy" is lower. Once the overlap goes linearly dependent
                // the calculation is in a smaller basis than the one it is
                // being compared against, so the comparison is meaningless --
                // and because the dropped directions are the ones with the
                // smallest overlap eigenvalues, the spurious energy is
                // typically *much* lower, which is exactly what a line search
                // that only looks at the number will chase.
                Ok(trial)
                    if trial.retained_orbitals >= starting_orbitals
                        && trial.energy.is_finite()
                        && trial.enthalpy <= current.enthalpy =>
                {
                    fractional = trial_fractional;
                    voigt = trial_voigt;
                    accepted = Some(trial);
                    break;
                }
                _ => scale *= 0.5,
            }
        }
        let Some(next) = accepted else {
            if settings.verbosity > 0 {
                println!(
                    "  no acceptable step found (enthalpy would rise, or the basis would \
                     collapse from {starting_orbitals} functions); stopping"
                );
            }
            break;
        };

        let change = next.enthalpy - current.enthalpy;
        let next_gradient = pack(&next);
        // BFGS update of the inverse Hessian.
        let displacement = step.clone();
        let difference: Vec<f64> = next_gradient
            .iter()
            .zip(&gradient)
            .map(|(after, before)| after - before)
            .collect();
        let curvature: f64 = displacement
            .iter()
            .zip(&difference)
            .map(|(s, y)| s * y)
            .sum();
        if curvature > 1.0e-12 {
            let mut hy = vec![0.0; dimension];
            for row in 0..dimension {
                for column in 0..dimension {
                    hy[row] += inverse_hessian[row * dimension + column] * difference[column];
                }
            }
            let yhy: f64 = difference.iter().zip(&hy).map(|(y, v)| y * v).sum();
            let factor = (curvature + yhy) / (curvature * curvature);
            for row in 0..dimension {
                for column in 0..dimension {
                    inverse_hessian[row * dimension + column] += factor
                        * displacement[row]
                        * displacement[column]
                        - (hy[row] * displacement[column] + displacement[row] * hy[column])
                            / curvature;
                }
            }
        }

        current = next;
        gradient = next_gradient;

        let force_ok = !relax_atoms || current.max_force < settings.force_threshold;
        let stress_ok = !relax_cell || current.max_stress < settings.stress_threshold;
        if force_ok && stress_ok && change.abs() < settings.energy_threshold {
            converged = true;
            cycles = cycle;
            break;
        }
    }

    if settings.verbosity > 0 {
        println!(
            "  {:5}  {:16.10}  {:>9}  {:.3e}   {:.3e}   {:10.3}   {}",
            cycles,
            current.enthalpy,
            "final",
            current.max_force,
            current.max_stress,
            current.volume,
            if converged { "CONVERGED" } else { "NOT CONVERGED" }
        );
    }

    Ok(CellOptimizationResult {
        molecule: current.molecule,
        lattice: current.lattice,
        energy: current.energy,
        enthalpy: current.enthalpy,
        volume: current.volume,
        cycles,
        converged,
        max_force: current.max_force,
        max_stress: current.max_stress,
        pressure: current.pressure,
    })
}
