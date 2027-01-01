//! Shared SCF initial-density and orbital root-following utilities.
//!
//! Restart wavefunctions are reduced to alpha and beta AO densities. This
//! representation lets RHF, ROHF, and UHF consume one another's converged
//! results without introducing dependencies between their iteration loops.

use anyhow::{bail, Result};
use ndarray::Array2;

use crate::lowdin_gendiag::diag_in_orthonormal_basis_with_linalg;
use crate::numeric::linalg::{Backend, LinAlg};

use super::super::initial_guess::build_initial_density;
use super::super::options::{RhfBasisRepresentation, RhfInitialGuess, RhfOptions};
use crate::molecule::Molecule;

/// Alpha and beta AO densities supplied to a new SCF calculation.
#[derive(Debug, Clone)]
pub(super) struct SpinResolvedRestart {
    pub(super) basis_representation: RhfBasisRepresentation,
    pub(super) alpha_density: Array2<f64>,
    pub(super) beta_density: Array2<f64>,
}

impl SpinResolvedRestart {
    /// Constructs restart data from already validated spin densities.
    pub(super) fn new(
        basis_representation: RhfBasisRepresentation,
        alpha_density: Array2<f64>,
        beta_density: Array2<f64>,
    ) -> Self {
        Self {
            basis_representation,
            alpha_density,
            beta_density,
        }
    }

    /// Checks AO representation, dimensions, symmetry, and electron traces.
    pub(super) fn validate_for(
        &self,
        requested_representation: RhfBasisRepresentation,
        overlap: &Array2<f64>,
        alpha_electrons: usize,
        beta_electrons: usize,
    ) -> Result<()> {
        let n = overlap.nrows();
        if overlap.ncols() != n
            || self.alpha_density.dim() != (n, n)
            || self.beta_density.dim() != (n, n)
        {
            bail!("SCF restart AO dimensions do not match the target calculation");
        }
        if self.basis_representation != requested_representation {
            bail!(
                "SCF restart uses {} functions but the target requests {} functions",
                self.basis_representation.name(),
                requested_representation.name()
            );
        }
        validate_symmetric(&self.alpha_density, "alpha")?;
        validate_symmetric(&self.beta_density, "beta")?;
        let alpha_trace = metric_trace(&self.alpha_density, overlap);
        let beta_trace = metric_trace(&self.beta_density, overlap);
        if (alpha_trace - alpha_electrons as f64).abs() > 1.0e-5
            || (beta_trace - beta_electrons as f64).abs() > 1.0e-5
        {
            bail!(
                "SCF restart contains {:.8} alpha and {:.8} beta electrons; target requires {} and {}",
                alpha_trace,
                beta_trace,
                alpha_electrons,
                beta_electrons
            );
        }
        Ok(())
    }
}

/// Converts a common-orbital RHF or ROHF result into target spin densities.
pub(super) fn restart_from_common_orbitals(
    basis_representation: RhfBasisRepresentation,
    orbitals: &Array2<f64>,
    alpha_electrons: usize,
    beta_electrons: usize,
) -> Result<SpinResolvedRestart> {
    Ok(SpinResolvedRestart::new(
        basis_representation,
        one_spin_density_from_orbitals(orbitals, alpha_electrons)?,
        one_spin_density_from_orbitals(orbitals, beta_electrons)?,
    ))
}

/// Converts independent UHF orbitals into target alpha and beta densities.
pub(super) fn restart_from_spin_orbitals(
    basis_representation: RhfBasisRepresentation,
    alpha_orbitals: &Array2<f64>,
    beta_orbitals: &Array2<f64>,
    alpha_electrons: usize,
    beta_electrons: usize,
) -> Result<SpinResolvedRestart> {
    if alpha_orbitals.dim() != beta_orbitals.dim() {
        bail!("source UHF alpha and beta orbital dimensions are inconsistent");
    }
    Ok(SpinResolvedRestart::new(
        basis_representation,
        one_spin_density_from_orbitals(alpha_orbitals, alpha_electrons)?,
        one_spin_density_from_orbitals(beta_orbitals, beta_electrons)?,
    ))
}

/// Builds a spin-resolved open-shell guess using the configured RHF generator.
///
/// SAD, projected minimal-basis, and extended-Huckel densities can contain
/// fractional atomic occupations. Their total density is divided between the
/// two spin channels in the requested electron ratio. Each spin trace is then
/// corrected in the AO metric to remove projection roundoff.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_spin_resolved_initial_density(
    molecule: &Molecule,
    overlap: &Array2<f64>,
    core_hamiltonian: &Array2<f64>,
    orthogonalizer: &Array2<f64>,
    alpha_electrons: usize,
    beta_electrons: usize,
    options: &RhfOptions,
) -> Result<(Array2<f64>, Array2<f64>)> {
    let electron_count = alpha_electrons + beta_electrons;
    // The closed-shell core guess fills N/2 pairs and is identically zero
    // for N=1. Occupy the lowest core orbital in the requested spin channel
    // directly instead; its AO-metric trace is one, with an empty other spin.
    // Preserve an explicitly supplied total density's higher priority.
    if electron_count == 1
        && options.initial_guess == RhfInitialGuess::CoreHamiltonian
        && options.initial_density.is_none()
    {
        let algebra = LinAlg::new(Backend::Auto)?;
        let (_, orbitals) = diag_in_orthonormal_basis_with_linalg(
            &algebra, core_hamiltonian, orthogonalizer, 1,
        )?;
        return Ok((
            one_spin_density_from_orbitals(&orbitals, alpha_electrons)?,
            one_spin_density_from_orbitals(&orbitals, beta_electrons)?,
        ));
    }
    let total = build_initial_density(
        molecule,
        overlap,
        core_hamiltonian,
        orthogonalizer,
        electron_count,
        options,
    )?;
    split_total_density(&total, overlap, alpha_electrons, beta_electrons)
}

/// Divides a total density into spin channels with exact AO-metric traces.
pub(crate) fn split_total_density(
    total: &Array2<f64>,
    overlap: &Array2<f64>,
    alpha_electrons: usize,
    beta_electrons: usize,
) -> Result<(Array2<f64>, Array2<f64>)> {
    let electrons = alpha_electrons + beta_electrons;
    if electrons == 0 {
        bail!("an SCF initial density requires at least one electron");
    }
    if total.dim() != overlap.dim() || overlap.nrows() != overlap.ncols() {
        bail!("initial density and overlap dimensions are inconsistent");
    }
    let total_trace = metric_trace(total, overlap);
    if !total_trace.is_finite() || total_trace <= 0.0 {
        bail!("initial density has a nonpositive AO-metric electron trace");
    }
    let mut alpha = total * (alpha_electrons as f64 / total_trace);
    let mut beta = total * (beta_electrons as f64 / total_trace);
    renormalize_metric_trace(&mut alpha, overlap, alpha_electrons)?;
    renormalize_metric_trace(&mut beta, overlap, beta_electrons)?;
    Ok((alpha, beta))
}

/// Returns a complete metric-orthonormal orbital set ordered by decreasing
/// natural occupation of the supplied density.
pub(crate) fn natural_orbitals(
    linalg: &LinAlg,
    density: &Array2<f64>,
    overlap: &Array2<f64>,
    orthogonalizer: &Array2<f64>,
) -> Result<Array2<f64>> {
    if density.dim() != overlap.dim() || overlap.dim() != orthogonalizer.dim() {
        bail!("natural-orbital construction received inconsistent dimensions");
    }
    let metric_density = overlap.dot(density).dot(overlap);
    let negative_metric_density = -metric_density;
    let (_, orbitals) =
        diag_in_orthonormal_basis_with_linalg(linalg, &negative_metric_density, orthogonalizer, 1)?;
    Ok(orbitals)
}

/// Reorders candidate orbitals by maximum occupied-subspace overlap.
///
/// Occupied candidates are selected by their total squared overlap with the
/// previous occupied space. The remaining virtual orbitals retain their
/// eigenvalue order. Greedy one-to-one matching then fixes occupied ordering
/// and signs, which prevents frontier swaps from scrambling DIIS histories.
pub(crate) fn follow_occupied_subspace_with_order(
    previous: &Array2<f64>,
    candidates: &Array2<f64>,
    overlap: &Array2<f64>,
    occupied: usize,
) -> Result<(Array2<f64>, Vec<usize>)> {
    if previous.dim() != candidates.dim()
        || overlap.dim() != (previous.nrows(), previous.nrows())
        || occupied > previous.ncols()
    {
        bail!("orbital root following received inconsistent dimensions");
    }
    if occupied == 0 {
        return Ok((candidates.clone(), (0..candidates.ncols()).collect()));
    }
    let metric_overlap = previous.t().dot(overlap).dot(candidates);
    let mut candidate_scores = (0..candidates.ncols())
        .map(|candidate| {
            let score = (0..occupied)
                .map(|old| metric_overlap[(old, candidate)].powi(2))
                .sum::<f64>();
            (candidate, score)
        })
        .collect::<Vec<_>>();
    candidate_scores.sort_by(|left, right| right.1.total_cmp(&left.1));
    let selected = candidate_scores
        .iter()
        .take(occupied)
        .map(|&(candidate, _)| candidate)
        .collect::<Vec<_>>();
    let mut used = vec![false; candidates.ncols()];
    let mut reordered = Array2::<f64>::zeros(candidates.dim());
    let mut order = Vec::with_capacity(candidates.ncols());

    for old in 0..occupied {
        let mut best = None;
        for &candidate in &selected {
            if used[candidate] {
                continue;
            }
            let magnitude = metric_overlap[(old, candidate)].abs();
            if best.map(|(_, value)| magnitude > value).unwrap_or(true) {
                best = Some((candidate, magnitude));
            }
        }
        let (candidate, _) = best.expect("an unused occupied candidate exists");
        used[candidate] = true;
        order.push(candidate);
        let sign = if metric_overlap[(old, candidate)] < 0.0 {
            -1.0
        } else {
            1.0
        };
        reordered
            .column_mut(old)
            .assign(&(&candidates.column(candidate) * sign));
    }

    let mut output = occupied;
    for candidate in 0..candidates.ncols() {
        if !used[candidate] {
            order.push(candidate);
            reordered
                .column_mut(output)
                .assign(&candidates.column(candidate));
            output += 1;
        }
    }
    Ok((reordered, order))
}

/// Forms a one-spin density from the first occupied orbitals.
pub(super) fn one_spin_density_from_orbitals(
    orbitals: &Array2<f64>,
    occupied: usize,
) -> Result<Array2<f64>> {
    if occupied > orbitals.ncols() {
        bail!("restart occupation exceeds the number of source orbitals");
    }
    let occupied_block = orbitals.slice(ndarray::s![.., 0..occupied]);
    Ok(occupied_block.dot(&occupied_block.t()))
}

/// Evaluates trace P S for a possibly nonorthogonal AO basis.
pub(super) fn metric_trace(density: &Array2<f64>, overlap: &Array2<f64>) -> f64 {
    density
        .iter()
        .zip(overlap.t().iter())
        .map(|(&density_value, &overlap_value)| density_value * overlap_value)
        .sum()
}

fn renormalize_metric_trace(
    density: &mut Array2<f64>,
    overlap: &Array2<f64>,
    electrons: usize,
) -> Result<()> {
    if electrons == 0 {
        density.fill(0.0);
        return Ok(());
    }
    let trace = metric_trace(density, overlap);
    if !trace.is_finite() || trace <= 0.0 {
        bail!("spin density has a nonpositive AO-metric electron trace");
    }
    *density *= electrons as f64 / trace;
    Ok(())
}

fn validate_symmetric(matrix: &Array2<f64>, label: &str) -> Result<()> {
    for row in 0..matrix.nrows() {
        for column in 0..row {
            if (matrix[(row, column)] - matrix[(column, row)]).abs() > 1.0e-10 {
                bail!("{label} SCF restart density is not symmetric");
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    #[test]
    fn spin_split_preserves_requested_metric_traces() {
        let density = array![[1.2, 0.1], [0.1, 0.8]];
        let overlap = array![[1.0, 0.2], [0.2, 1.0]];
        let (alpha, beta) = split_total_density(&density, &overlap, 3, 1).unwrap();
        assert!((metric_trace(&alpha, &overlap) - 3.0).abs() < 1.0e-12);
        assert!((metric_trace(&beta, &overlap) - 1.0).abs() < 1.0e-12);
    }

    #[test]
    fn root_following_retains_the_previous_occupied_character() {
        let previous = array![[1.0, 0.0], [0.0, 1.0]];
        let candidates = array![[0.0, 1.0], [1.0, 0.0]];
        let overlap = Array2::eye(2);
        let (followed, order) =
            follow_occupied_subspace_with_order(&previous, &candidates, &overlap, 1).unwrap();
        assert!((followed[(0, 0)] - 1.0).abs() < 1.0e-14);
        assert_eq!(order, vec![1, 0]);
    }
}
