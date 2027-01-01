//! Variational fragment charge/spin constraints with an outer multiplier solve.
//! The inner KS functional is `E[D]`+sum lambda_k (`N_k[D]`-target_k). The reported
//! constrained energy is the physical `E[D]`, with no fictitious potential term.
//! Gradients and diabatic couplings are not supplied by this energy solver.
use super::constraint_weights;
pub use super::constraint_weights::{ConstraintKind, FragmentConstraint};
#[cfg(feature = "libxc")]
use super::finite_temperature::FiniteTemperatureResult;
use super::RksOptions;
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::molecule::Molecule;
use crate::numeric::linalg::{Backend, LinAlg};
use anyhow::{ensure, Context, Result};
use ndarray::{Array1, Array2};

#[derive(Clone, Debug)]
pub struct ConstrainedOptions {
    pub constraints: Vec<FragmentConstraint>,
    pub population_tolerance: f64,
    pub max_iterations: usize,
    /// Central difference step in Hartree for dN/dlambda.
    pub response_step: f64,
    pub maximum_multiplier_step: f64,
}

impl Default for ConstrainedOptions {
    fn default() -> Self {
        Self {
            constraints: Vec::new(),
            population_tolerance: 1e-7,
            max_iterations: 20,
            response_step: 1e-3,
            maximum_multiplier_step: 0.25,
        }
    }
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct ConstraintIteration {
    pub iteration: usize,
    pub multipliers: Vec<f64>,
    pub populations: Vec<f64>,
    pub maximum_residual: f64,
    pub physical_energy: f64,
}

#[derive(Clone, Debug)]
pub struct ConstrainedResult {
    pub energy: f64,
    pub achieved: Vec<f64>,
    pub multipliers: Vec<f64>,
    pub history: Vec<ConstraintIteration>,
    pub density: [Array2<f64>; 2],
}

/// Solve an independent set of at most eight Löwdin constraints. Every
/// response/line-search evaluation fully reconverges KS, so the outer residual
/// is not mistaken for inner electronic convergence. The finite-difference
/// susceptibility is symmetrized; singular/nonnegative response directions
/// are rejected rather than regularized into an arbitrary multiplier.
#[cfg(feature = "libxc")]
pub fn run(
    m: &mut Molecule,
    o: &RksOptions,
    spec: &str,
    settings: &ConstrainedOptions,
    restricted: bool,
) -> Result<ConstrainedResult> {
    let count = settings.constraints.len();
    ensure!(
        count > 0 && count <= 8,
        "constrained DFT supports one to eight independent constraints"
    );
    ensure!(
        settings.population_tolerance.is_finite()
            && settings.population_tolerance > 0.0
            && settings.max_iterations > 0
            && settings.response_step.is_finite()
            && settings.response_step > 0.0
            && settings.maximum_multiplier_step.is_finite()
            && settings.maximum_multiplier_step > 0.0,
        "invalid constrained-DFT convergence/response settings"
    );
    ensure!(
        !restricted
            || settings
                .constraints
                .iter()
                .all(|c| matches!(c.kind, ConstraintKind::Charge)),
        "spin constraints require UKS; RKS enforces equal spin densities"
    );
    m.flatten_atom_orbital_info_for_hamiltonian();
    let spherical = o.basis_representation == RhfBasisRepresentation::Spherical;
    let cartesian = m.build_overlap_matrix();
    let overlap = if spherical {
        MolecularSphericalBasis::new(m).transform_operator(&cartesian)?
    } else {
        cartesian
    };
    let weights = constraint_weights::prepare(m, &overlap, spherical, &settings.constraints)?;
    let n = overlap.nrows();
    let mut inner = o.clone();
    inner.verbosity = 0;
    inner.energy_tolerance = inner.energy_tolerance.min(1e-11);
    inner.density_tolerance = inner.density_tolerance.min(1e-9);
    inner.orbital_gradient_tolerance = inner.orbital_gradient_tolerance.min(1e-9);
    let evaluate = |m: &mut Molecule, lambda: &[f64]| -> Result<FiniteTemperatureResult> {
        let mut potential = [Array2::<f64>::zeros((n, n)), Array2::<f64>::zeros((n, n))];
        for (c, &l) in weights.iter().zip(lambda) {
            for s in 0..2 {
                potential[s].scaled_add(l, &c.weights[s]);
            }
        }
        super::finite_temperature::run_with_potential(
            m,
            &inner,
            spec,
            0.0,
            restricted,
            Some(&potential),
        )
    };
    let populations = |state: &FiniteTemperatureResult| {
        weights
            .iter()
            .map(|w| w.population(&state.density))
            .collect::<Vec<_>>()
    };
    let residual = |p: &[f64]| {
        p.iter()
            .zip(&weights)
            .map(|(p, w)| p - w.target)
            .collect::<Vec<_>>()
    };
    let norm = |r: &[f64]| r.iter().map(|v| v * v).sum::<f64>();
    let mut lambda = vec![0.0; count];
    let mut state = evaluate(m, &lambda)?;
    let mut history = Vec::new();
    for iteration in 0..=settings.max_iterations {
        let p = populations(&state);
        let r = residual(&p);
        let maximum = r.iter().map(|v| v.abs()).fold(0.0, f64::max);
        if o.verbosity > 0 {
            println!("cDFT {iteration:3}: E={:.12} Eh, constraint residual={maximum:.3e}, lambda={lambda:?}",state.internal_energy);
        }
        history.push(ConstraintIteration {
            iteration,
            multipliers: lambda.clone(),
            populations: p.clone(),
            maximum_residual: maximum,
            physical_energy: state.internal_energy,
        });
        if maximum < settings.population_tolerance {
            m.energy = state.internal_energy;
            return Ok(ConstrainedResult {
                energy: state.internal_energy,
                achieved: weights.iter().zip(p).map(|(w, p)| w.reported(p)).collect(),
                multipliers: lambda,
                history,
                density: state.density,
            });
        }
        ensure!(
            iteration < settings.max_iterations,
            "constrained DFT did not reach its population tolerance; final residual {maximum:.3e}"
        );
        let mut jacobian = Array2::<f64>::zeros((count, count));
        for column in 0..count {
            let mut plus = lambda.clone();
            plus[column] += settings.response_step;
            let mut minus = lambda.clone();
            minus[column] -= settings.response_step;
            let upper = populations(
                &evaluate(m, &plus).context("positive constraint response SCF failed")?,
            );
            let lower = populations(
                &evaluate(m, &minus).context("negative constraint response SCF failed")?,
            );
            for row in 0..count {
                jacobian[(row, column)] =
                    (upper[row] - lower[row]) / (2.0 * settings.response_step);
            }
        }
        let symmetric = (&jacobian + &jacobian.t()) * 0.5;
        let (values, vectors) = LinAlg::new(Backend::Auto)?.eigh(&symmetric)?;
        let scale = values.iter().map(|v| v.abs()).fold(0.0, f64::max);
        ensure!(scale>1e-9 && values.iter().all(|&v|v < -(1e-9_f64).max(1e-8*scale)),
            "constraint susceptibility is singular or not negative definite; target may be unreachable or the SCF branch unstable");
        let projected = vectors.t().dot(&Array1::from_vec(r.clone()));
        let mut step = vectors.dot(&Array1::from_iter(
            projected.iter().zip(&values).map(|(r, j)| -r / j),
        ));
        let largest = step.iter().map(|v| v.abs()).fold(0.0, f64::max);
        if largest > settings.maximum_multiplier_step {
            step *= settings.maximum_multiplier_step / largest;
        }
        let mut accepted = None;
        for backtrack in 0..8 {
            let factor = 0.5_f64.powi(backtrack);
            let trial: Vec<f64> = lambda
                .iter()
                .zip(&step)
                .map(|(l, s)| l + factor * s)
                .collect();
            if let Ok(candidate) = evaluate(m, &trial) {
                if norm(&residual(&populations(&candidate))) < norm(&r) {
                    accepted = Some((trial, candidate));
                    break;
                }
            }
        }
        let (next,next_state)=accepted.context("constraint multiplier line search failed; no converged step reduced the population residual")?;
        lambda = next;
        state = next_state;
    }
    unreachable!("outer loop exits with convergence or an explicit error")
}
