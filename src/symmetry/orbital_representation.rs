//! Representation matrices of orbitals under the labelling operations.
//!
//! `D_pq(R) = <psi_p | R psi_q> = int psi_p(r) psi_q(R^-1 r) dr`, by
//! quadrature on a molecular (Becke) grid: the AO values at the points and at
//! their images `R^-1 r = c + M^T (r - c)` give
//! `B(R)_mn = sum_g w_g chi_m(r_g) chi_n(R^-1 r_g)` and `D(R) = C^T B(R) C`.
//! Both factors are combinations of functions on the same atoms (R permutes
//! equivalent atoms), so the Becke partition integrates them as accurately
//! as an overlap, and no basis-ordering or normalization convention enters.
//! The identity gives the quadrature overlap `C^T S C`, whose distance from
//! the unit matrix is reported as the quadrature error.
//!
//! For orbitals of a symmetric potential, `D(R)` is block diagonal over the
//! degenerate sets and orthogonal; its trace over a set is the character.

use anyhow::{ensure, Result};
use ndarray::{Array2, ArrayView2, Axis};

use super::geometry::{sub, transpose_vector};
use super::labelling::LabellingGroup;
use crate::correlation::dft::{GridLevel, MolecularGrid, MolecularGridBatch, MolecularGridOptions, PreparedAoBasis};
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;

/// Points per quadrature batch.
const BATCH: usize = 2048;

/// `D(R)` for each probe operation of the labelling group (same order).
#[derive(Clone, Debug)]
pub struct OrbitalRepresentation {
    pub matrices: Vec<Array2<f64>>,
    /// `max |C^T S C - 1|` on the grid.
    pub quadrature_error: f64,
}

/// `D(R)` of the orbitals `coefficients` (AO x orbital) under the probe
/// operations of `group`, on the Economy grid.
pub fn orbital_representation(
    molecule: &Molecule,
    representation: RhfBasisRepresentation,
    coefficients: ArrayView2<f64>,
    group: &LabellingGroup,
) -> Result<OrbitalRepresentation> {
    let basis = PreparedAoBasis::new(molecule, representation)?;
    let grid = MolecularGrid::build(molecule, &MolecularGridOptions::from_level(GridLevel::Economy))?;
    let nao = coefficients.nrows();
    let mut ao_matrices = vec![Array2::<f64>::zeros((nao, nao)); group.operations.len()];
    let center = group.center;
    for start in (0..grid.len()).step_by(BATCH) {
        let batch = grid.batch(start..(start + BATCH).min(grid.len()));
        let values = basis.evaluate_batch(batch);
        ensure!(values.nrows() == nao, "{} AOs on the grid for {nao} orbital coefficients", values.nrows());
        let weights = ndarray::ArrayView1::from(batch.weights);
        let weighted = &values * &weights.insert_axis(Axis(0));
        for (operation, accumulated) in group.operations.iter().zip(ao_matrices.iter_mut()) {
            let images: Vec<[f64; 3]> = (0..batch.len())
                .map(|g| {
                    let r = transpose_vector(&operation.matrix, sub(batch.point(g), center));
                    [r[0] + center[0], r[1] + center[1], r[2] + center[2]]
                })
                .collect();
            let x: Vec<f64> = images.iter().map(|p| p[0]).collect();
            let y: Vec<f64> = images.iter().map(|p| p[1]).collect();
            let z: Vec<f64> = images.iter().map(|p| p[2]).collect();
            let moved = MolecularGridBatch { x: &x, y: &y, z: &z, weights: batch.weights, owners: batch.owners };
            let image_values = basis.evaluate_batch(moved);
            *accumulated += &weighted.dot(&image_values.t());
        }
    }
    let matrices: Vec<Array2<f64>> = ao_matrices.iter().map(|b| coefficients.t().dot(b).dot(&coefficients)).collect();
    let quadrature_error = matrices[0].indexed_iter().map(|((p, q), v)| (v - f64::from(u8::from(p == q))).abs()).fold(0.0, f64::max);
    Ok(OrbitalRepresentation { matrices, quadrature_error })
}
