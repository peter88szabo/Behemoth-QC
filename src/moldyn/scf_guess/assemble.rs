//! Turning a predicted matrix into a starting density.
//!
//! Whatever the history extrapolated, the SCF wants one thing per spin
//! channel: an AO density to start from. This is where the three targets stop
//! differing.
//!
//! The work here is the reason prediction happens inside the SCF rather than
//! in the dynamics driver. Two of the three targets need the *current*
//! overlap and orthogonaliser, which only exist once the new geometry's
//! integrals have been built.

use super::dense::cholesky_lower;
use super::snapshot::{GuessTarget, Snapshot};
use crate::lowdin_gendiag::diag_in_orthonormal_basis_with_linalg;
use anyhow::{ensure, Context, Result};
use ndarray::Array2;

/// How one spin channel is occupied at the current geometry.
///
/// Belongs to the calculation being started, not to the stored history: the
/// electron count can legitimately be whatever the caller says while the
/// stored matrices stay the same shape.
#[derive(Clone, Copy, Debug)]
pub struct ChannelSpec {
    /// Number of occupied orbitals in this channel.
    pub occupied: usize,
    /// Electrons per occupied orbital: `2.0` restricted, `1.0` unrestricted.
    pub occupancy: f64,
}

impl ChannelSpec {
    /// The single channel of a closed-shell calculation.
    pub fn restricted(occupied: usize) -> Self {
        Self { occupied, occupancy: 2.0 }
    }

    /// One spin channel of an open-shell calculation.
    pub fn unrestricted(occupied: usize) -> Self {
        Self { occupied, occupancy: 1.0 }
    }
}

/// What the current geometry can tell the prediction.
#[derive(Clone, Copy, Debug)]
pub struct GuessContext<'a> {
    /// The AO overlap at the current geometry.
    pub overlap: &'a Array2<f64>,
    /// The Loewdin orthogonaliser for the current overlap.
    pub orthogonalizer: &'a Array2<f64>,
    /// One entry per spin channel, in the order the history stores them.
    pub channels: &'a [ChannelSpec],
}

/// The linear combination of one channel's stored matrices, before any
/// conversion.
///
/// For orbitals this is where the gauge problem is dealt with: each stored
/// set is projected onto the newest one, `C_i (C_i^T S_i C_1)`, before it is
/// weighted. Without that the sets may differ by an arbitrary unitary
/// rotation within the occupied space, and the combination is meaningless
/// even when every step is perfectly converged.
pub(super) fn combine(
    target: GuessTarget,
    channel: usize,
    coefficients: &[f64],
    snapshots: &[Snapshot],
) -> Result<Array2<f64>> {
    ensure!(!coefficients.is_empty(), "no coefficients to combine with");
    ensure!(
        snapshots.len() >= coefficients.len(),
        "{} coefficients but only {} stored steps",
        coefficients.len(),
        snapshots.len()
    );

    let reference = snapshots[0]
        .channel(channel)
        .and_then(|matrices| matrices.matrix(target))
        .with_context(|| {
            format!("the newest step stored no {} for spin channel {channel}", target.name())
        })?;
    let mut accumulated = Array2::<f64>::zeros(reference.raw_dim());

    for (index, &weight) in coefficients.iter().enumerate() {
        let snapshot = &snapshots[index];
        let matrix = snapshot
            .channel(channel)
            .and_then(|matrices| matrices.matrix(target))
            .with_context(|| {
                format!("step {index} stored no {} for spin channel {channel}", target.name())
            })?;
        ensure!(
            matrix.dim() == reference.dim(),
            "step {index} channel {channel} has dimension {:?} but the newest step has {:?}",
            matrix.dim(),
            reference.dim()
        );

        match target {
            GuessTarget::Orbitals => {
                let overlap = snapshot.overlap.as_ref().with_context(|| {
                    format!("step {index} stored no overlap, so its orbitals cannot be projected")
                })?;
                accumulated = accumulated + project_onto(matrix, overlap, reference) * weight;
            }
            GuessTarget::AlignedOrbitals => {
                let overlap = snapshot.overlap.as_ref().with_context(|| {
                    format!("step {index} stored no overlap, so its orbitals cannot be aligned")
                })?;
                let aligned = super::aligned::align(matrix, overlap, reference)
                    .with_context(|| format!("failed to align the orbitals of step {index}"))?;
                accumulated = accumulated + aligned * weight;
            }
            GuessTarget::Density | GuessTarget::Fock => {
                accumulated = accumulated + matrix * weight;
            }
        }
    }
    Ok(accumulated)
}

/// `C_i (C_i^T S_i C_ref)`: the reference orbitals expressed in step `i`'s
/// occupied space, which fixes the gauge of `C_i` against the reference.
fn project_onto(
    orbitals: &Array2<f64>,
    overlap: &Array2<f64>,
    reference: &Array2<f64>,
) -> Array2<f64> {
    let overlap_reference = overlap.dot(reference);
    let inner = orbitals.t().dot(&overlap_reference);
    orbitals.dot(&inner)
}

/// Converts one channel's predicted matrix into that channel's starting
/// density.
pub(super) fn to_density(
    target: GuessTarget,
    predicted: Array2<f64>,
    overlap: &Array2<f64>,
    orthogonalizer: &Array2<f64>,
    spec: ChannelSpec,
) -> Result<Array2<f64>> {
    match target {
        // Already a density. Not idempotent, and it does not need to be: it
        // is a starting point and the first SCF iteration repairs it.
        GuessTarget::Density => Ok(predicted),

        // Diagonalising in the current basis gives an idempotent density with
        // exactly the right electron count -- neither of which a directly
        // extrapolated density can promise. This is Pulay and Fogarasi's
        // argument for the Fock matrix.
        GuessTarget::Fock => {
            let linalg = crate::numeric::linalg::LinAlg::new(crate::numeric::linalg::Backend::Auto)
                .context("failed to initialise linear algebra for the predicted Fock matrix")?;
            let (_, orbitals) =
                diag_in_orthonormal_basis_with_linalg(&linalg, &predicted, orthogonalizer, 1)
                    .context("failed to diagonalise the extrapolated Fock matrix")?;
            occupied_density(&orbitals, spec.occupied, spec.occupancy)
        }

        // The predicted orbitals span roughly the right space but are no
        // longer orthonormal -- neither the projection nor the weighted sum
        // preserves that. Re-orthonormalising against the *current* overlap
        // is what makes this target follow the basis as it moves with the
        // atoms, and it is the step the other two targets have no equivalent
        // of.
        GuessTarget::Orbitals | GuessTarget::AlignedOrbitals => {
            let mut orbitals = predicted;
            orthonormalize_against(&mut orbitals, overlap)?;
            let occupied = orbitals.ncols().min(spec.occupied.max(orbitals.ncols()));
            occupied_density(&orbitals, occupied, spec.occupancy)
        }
    }
}

/// Makes the columns orthonormal in the metric of `overlap`, in place.
///
/// `C' = C L^-T` where `C^T S C = L L^T`, so `C'^T S C' = I`. This is the
/// Cholesky route CP2K uses; it is cheaper than a symmetric orthogonalisation
/// and, unlike one, cannot silently rotate the orbitals into a different
/// order.
fn orthonormalize_against(orbitals: &mut Array2<f64>, overlap: &Array2<f64>) -> Result<()> {
    let columns = orbitals.ncols();
    ensure!(columns > 0, "there are no orbitals to orthonormalise");
    ensure!(
        overlap.nrows() == orbitals.nrows(),
        "the predicted orbitals have {} rows but the current overlap has {}",
        orbitals.nrows(),
        overlap.nrows()
    );

    let metric = orbitals.t().dot(&overlap.dot(&*orbitals));
    let mut factor: Vec<Vec<f64>> = (0..columns)
        .map(|i| (0..columns).map(|j| metric[(i, j)]).collect())
        .collect();
    cholesky_lower(&mut factor)?;

    // Each row of C solves L y = x by forward substitution, which is
    // C' = C L^-T written one row at a time.
    for mut row in orbitals.rows_mut() {
        let mut solved = vec![0.0; columns];
        for i in 0..columns {
            let sum: f64 = (0..i).map(|k| factor[i][k] * solved[k]).sum();
            solved[i] = (row[i] - sum) / factor[i][i];
        }
        for (target, value) in row.iter_mut().zip(&solved) {
            *target = *value;
        }
    }
    Ok(())
}

/// `P = occupancy * sum_occ C C^T`.
///
/// `occupancy` is two for a restricted total density and one for a single
/// spin channel -- the whole difference between the closed- and open-shell
/// conventions, in one factor.
fn occupied_density(orbitals: &Array2<f64>, occupied: usize, occupancy: f64) -> Result<Array2<f64>> {
    let available = orbitals.ncols();
    ensure!(
        occupied <= available,
        "cannot occupy {occupied} orbitals when only {available} were predicted"
    );
    let block = orbitals.slice(ndarray::s![.., ..occupied]);
    Ok(block.dot(&block.t()) * occupancy)
}

#[cfg(test)]
mod tests {
    use super::super::snapshot::ChannelMatrices;
    use super::*;
    use ndarray::array;

    /// Orthonormalisation must actually produce `C^T S C = I`, or every
    /// orbital-target prediction carries the wrong electron count.
    #[test]
    fn orthonormalisation_satisfies_the_metric() {
        let overlap = array![[1.0, 0.25, 0.1], [0.25, 1.0, 0.3], [0.1, 0.3, 1.0]];
        let mut orbitals = array![[1.0, 0.2], [0.3, 1.0], [0.1, 0.4]];
        orthonormalize_against(&mut orbitals, &overlap).unwrap();
        let metric = orbitals.t().dot(&overlap.dot(&orbitals));
        for i in 0..2 {
            for j in 0..2 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (metric[(i, j)] - expected).abs() < 1e-10,
                    "C^T S C is not the identity: {metric:?}"
                );
            }
        }
    }

    /// Projecting a set onto itself must leave it alone -- the projector is
    /// idempotent on its own span, and if this fails the gauge fixing is
    /// actively corrupting converged orbitals.
    #[test]
    fn projecting_a_set_onto_itself_is_the_identity() {
        let overlap = array![[1.0, 0.2], [0.2, 1.0]];
        let mut orbitals = array![[1.0], [0.0]];
        orthonormalize_against(&mut orbitals, &overlap).unwrap();
        let projected = project_onto(&orbitals, &overlap, &orbitals);
        for (a, b) in projected.iter().zip(orbitals.iter()) {
            assert!((a - b).abs() < 1e-10, "{projected:?} vs {orbitals:?}");
        }
    }

    /// The density from orthonormal orbitals must be idempotent in the
    /// overlap metric and carry the right electron count -- `P S P = 2 P`
    /// restricted, `P S P = P` for one spin channel. The occupancy factor is
    /// the only difference, so both are checked.
    #[test]
    fn the_orbital_density_is_idempotent_at_either_occupancy() {
        let overlap = array![[1.0, 0.25, 0.1], [0.25, 1.0, 0.3], [0.1, 0.3, 1.0]];
        let orthogonalizer = Array2::<f64>::eye(3);
        for (occupancy, electrons) in [(2.0, 4.0), (1.0, 2.0)] {
            let predicted = array![[1.0, 0.2], [0.3, 1.0], [0.1, 0.4]];
            let spec = ChannelSpec { occupied: 2, occupancy };
            let density =
                to_density(GuessTarget::Orbitals, predicted, &overlap, &orthogonalizer, spec)
                    .unwrap();

            let counted = density.dot(&overlap).diag().sum();
            assert!(
                (counted - electrons).abs() < 1e-10,
                "occupancy {occupancy}: {counted} electrons, expected {electrons}"
            );
            let psp = density.dot(&overlap).dot(&density);
            for (a, b) in psp.iter().zip(density.iter()) {
                assert!((a - occupancy * b).abs() < 1e-9, "P S P != {occupancy} P");
            }
        }
    }

    /// A weighted combination with the coefficients of a stationary history
    /// must return that same matrix, for whichever channel is asked for.
    #[test]
    fn a_stationary_history_combines_to_itself_per_channel() {
        let alpha = array![[1.0, 0.2], [0.2, 0.8]];
        let beta = array![[0.5, 0.1], [0.1, 0.4]];
        let snapshots: Vec<Snapshot> = (0..3)
            .map(|_| {
                Snapshot::unrestricted(
                    ChannelMatrices { density: Some(alpha.clone()), ..Default::default() },
                    ChannelMatrices { density: Some(beta.clone()), ..Default::default() },
                    None,
                )
            })
            .collect();
        for (channel, expected) in [(0usize, &alpha), (1, &beta)] {
            let combined =
                combine(GuessTarget::Density, channel, &[3.0, -3.0, 1.0], &snapshots).unwrap();
            for (a, b) in combined.iter().zip(expected.iter()) {
                assert!((a - b).abs() < 1e-10, "channel {channel}: {combined:?} vs {expected:?}");
            }
        }
    }

    /// The two channels must not be mixed: a history where alpha and beta
    /// differ has to keep them apart, which a single-matrix implementation
    /// would silently fail to do.
    #[test]
    fn the_channels_stay_separate() {
        let alpha = array![[2.0, 0.0], [0.0, 0.0]];
        let beta = array![[0.0, 0.0], [0.0, 1.0]];
        let snapshots = vec![Snapshot::unrestricted(
            ChannelMatrices { density: Some(alpha.clone()), ..Default::default() },
            ChannelMatrices { density: Some(beta.clone()), ..Default::default() },
            None,
        )];
        let a = combine(GuessTarget::Density, 0, &[1.0], &snapshots).unwrap();
        let b = combine(GuessTarget::Density, 1, &[1.0], &snapshots).unwrap();
        assert!((a[(0, 0)] - 2.0).abs() < 1e-12 && a[(1, 1)].abs() < 1e-12, "alpha leaked: {a:?}");
        assert!((b[(1, 1)] - 1.0).abs() < 1e-12 && b[(0, 0)].abs() < 1e-12, "beta leaked: {b:?}");
    }
}
