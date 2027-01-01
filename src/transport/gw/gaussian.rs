//! Reuse Behemoth's RI-JK integral transform for a fixed Gaussian active space.

use super::super::algebra::{eigh, metric_power, Matrix};
use super::Interaction;
use crate::correlation::ri_mp2::factors::transform_three_center_block;
use crate::integrals::ri_jk::InCoreRiJk;
use crate::molecule::Molecule;
use crate::reference::OrbitalReference;
use anyhow::{ensure, Context, Result};
use ndarray::Array2;

/// Projection from the orthonormal device plus its matching whitened Coulomb
/// vertices. One fixed real alpha-reference MO span is used for both spins.
pub struct GaussianActiveSpace {
    pub projection: Matrix,
    pub interaction: Interaction,
}

/// Transform and whiten the existing three-centre integrals, with no occupied
/// pair screening. A Gram eigendecomposition compresses redundant auxiliary
/// channels within the active pair space while preserving their Coulomb tensor
/// to relative eigenvalue cutoff 1e-12. This is a fixed preparation, not an
/// iteration-dependent rotation of the interaction or orbital subspace.
pub fn gaussian_active_space(
    molecule: &Molecule,
    reference: &OrbitalReference<'_>,
    orbitals: &[usize],
    auxiliary_basis: &str,
    max_memory_mb: usize,
    overlap_floor: f64,
) -> Result<GaussianActiveSpace> {
    let n = reference.overlap.nrows();
    let a = orbitals.len();
    ensure!(
        a > 0
            && a <= 22
            && orbitals
                .iter()
                .all(|&i| i > 0 && i <= reference.alpha.coefficients.ncols()),
        "dense molecular GW requires 1..22 explicitly selected valid active orbitals"
    );
    let coefficients = Array2::from_shape_fn((n, a), |(i, j)| {
        reference.alpha.coefficients[(i, orbitals[j] - 1)]
    });
    let overlap = reference.overlap.mapv(|v| v.into());
    let projection =
        metric_power(&overlap, 0.5, overlap_floor)?.dot(&coefficients.mapv(|v| v.into()));
    let provider = InCoreRiJk::with_memory_budget_and_pair_cutoff(
        molecule,
        auxiliary_basis,
        reference
            .basis_representation
            .context("GW requires a Gaussian AO representation")?,
        max_memory_mb,
        0.0,
    )?;
    let all: Vec<_> = (0..a).collect();
    let raw = transform_three_center_block(
        &provider.three_center,
        &coefficients,
        &all,
        &all,
        max_memory_mb,
    )?;
    let whitened = provider.metric.whiten_rows(&raw)?;
    let gram = whitened.dot(&whitened.t()).mapv(|v| v.into());
    let (values, vectors) = eigh(&gram)?;
    let maximum = *values.last().unwrap();
    ensure!(
        maximum > 0.0 && values[0] >= -1e-10 * maximum,
        "active fitted Coulomb tensor is not positive semidefinite"
    );
    let vertices: Vec<_> = values
        .iter()
        .enumerate()
        .filter(|(_, v)| **v > 1e-12 * maximum)
        .map(|(q, &value)| {
            Matrix::from_shape_fn((a, a), |(i, j)| vectors[(i * a + j, q)] * value.sqrt())
        })
        .collect();
    println!(
        "  GW fixed active space: {a} orbitals; {} fitted Coulomb channels -> {} active channels",
        provider.metric_rank(),
        vertices.len()
    );
    Ok(GaussianActiveSpace {
        projection,
        interaction: Interaction::new(vertices)?,
    })
}
