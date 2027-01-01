//! Contracted nuclear derivative of the actual finite-mesh Hartree energy.
//!
//! With q = W(rho-rho0), Q = A q and Phi = K Q, differentiate
//! E_H = Q.Phi/2 + sum W(rho-rho0/2)v0. The adjoint Phi gives both
//! deposition derivatives without another Poisson solve. Original FFT size
//! and spacing are locally constant; the selected box origin moves. This is
//! a piecewise analytic derivative, not a promise of smooth MD forces across
//! Lagrange-cell boundaries or changes of the original FFT dimension.

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use crate::numeric::blas_threads::SingleThreadedBlas;
use anyhow::{ensure, Result};
use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;

use super::super::{
    eval::{evaluate_batch, GridAoCache},
    grid::partition_derivative::ParentPartitionGradient,
    tolerances::NaoTolerances,
    xc::density::batch_density,
    NaoBasis, NaoGrid,
};
use super::fft_hartree::{FftAssignment, FftMeshOrigin};
use super::free_atom::FreeAtomSuperposition;

/// Plain numerical force data; deliberately contains no FFTW plans.
#[derive(Clone, Debug)]
pub struct FftGradientContext {
    reference: FreeAtomSuperposition,
    rho0: Vec<f64>,
    v0: Vec<f64>,
    /// (A^T Phi, spatial derivative of A^T at fixed Phi, active stencil) per point.
    field: Vec<(f64, [f64; 3], bool)>,
    grid_signature: u64,
    /// Original (uncropped) convolution discretization, for FD diagnostics.
    pub mesh_center: [f64; 3],
    pub original_dimension: usize,
    pub spacing: f64,
    pub origin: FftMeshOrigin,
    pub assignment: FftAssignment,
    pub(crate) gradient_cache_budget_bytes: usize,
    /// SCF cutoff and its existing immutable AO cache. Retained only when a
    /// separate Hessian cache would not fit; no second AO allocation is made.
    pub(crate) energy_ao_cache: Option<(f64, Arc<GridAoCache>)>,
}

impl FftGradientContext {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        reference: FreeAtomSuperposition,
        rho0: Vec<f64>,
        v0: Vec<f64>,
        field: Vec<(f64, [f64; 3], bool)>,
        grid: &NaoGrid,
        mesh_center: [f64; 3],
        original_dimension: usize,
        spacing: f64,
        origin: FftMeshOrigin,
        assignment: FftAssignment,
        gradient_cache_budget_bytes: usize,
    ) -> Self {
        Self {
            reference,
            rho0,
            v0,
            field,
            grid_signature: grid_signature(grid),
            mesh_center,
            original_dimension,
            spacing,
            origin,
            assignment,
            gradient_cache_budget_bytes,
            energy_ao_cache: None,
        }
    }

    /// dE_H/dR at fixed AO density matrix, with moving SSF quadrature,
    /// atom-centred basis/reference functions, and the actual FFT origin.
    /// Inputs must describe the state used to create this context.
    pub fn gradient(
        &self,
        basis: &NaoBasis,
        grid: &NaoGrid,
        centers: &[[f64; 3]],
        density: ArrayView2<'_, f64>,
        tolerances: &NaoTolerances,
    ) -> Result<Array2<f64>> {
        self.gradient_cached(basis, grid, centers, density, tolerances, None)
    }

    pub(crate) fn gradient_cached(
        &self,
        basis: &NaoBasis,
        grid: &NaoGrid,
        centers: &[[f64; 3]],
        density: ArrayView2<'_, f64>,
        tolerances: &NaoTolerances,
        cache: Option<&GridAoCache>,
    ) -> Result<Array2<f64>> {
        ensure!(
            centers == self.reference.centers(),
            "FFT gradient reference geometry mismatch"
        );
        ensure!(
            grid.len() == self.field.len() && grid_signature(grid) == self.grid_signature,
            "FFT gradient needs the identical molecular grid used by the energy"
        );
        ensure!(
            density.dim() == (basis.orbital_count(), basis.orbital_count()),
            "FFT gradient density dimension mismatch"
        );
        ensure!(
            basis
                .shells()
                .iter()
                .all(|s| centers.get(s.atom_index) == Some(&s.center)),
            "FFT gradient AO/reference center mismatch"
        );
        let energy_cache = self
            .energy_ao_cache
            .as_ref()
            .filter(|(cutoff, values)| {
                *cutoff == tolerances.orbital_value
                    && values.order() >= super::super::eval::DerivativeOrder::Gradient
            })
            .map(|(_, values)| values.as_ref());
        if cache.is_none()
            && energy_cache.is_some()
            && std::env::var_os("BEHEMOTH_NAO_PROFILE").is_some()
        {
            eprintln!("NAO FFT Hartree gradient reuses SCF AO cache");
        }
        let cache = cache.or(energy_cache);
        let atom_count = centers.len();
        let atom_of_orbital = basis.atom_of_orbital();

        // Each worker contracts directly into atom-by-three storage. Collect
        // indexed batches, then merge in grid order for reproducible sums.
        let _blas = SingleThreadedBlas::acquire();
        let parts: Vec<_> = grid
            .batches()
            .par_iter()
            .enumerate()
            .map_init(|| ParentPartitionGradient::new(centers), |partition, (batch_index, batch)| {
                let mut out = Array2::<f64>::zeros((atom_count, 3));
                let mut origin = [0.0; 3];
                let points = &grid.points()[batch.start..batch.end];
                let fresh;
                let values = if let Some(cache) = cache {
                    cache.batch(batch_index)
                } else {
                    fresh = evaluate_batch(basis, points, batch, tolerances.orbital_value, true);
                    &fresh
                };
                let rho = batch_density(&values, density, true);
                for (p, &point) in points.iter().enumerate() {
                    let g = batch.start + p;
                    let parent = grid.parent_atom()[g] as usize;
                    let weight = grid.weights()[g];
                    let rho0 = self.rho0[g];
                    let v0 = self.v0[g];
                    let (vd, grad_assignment, active_stencil) = self.field[g];
                    let r = rho.density[p];
                    if self.assignment == FftAssignment::Lagrange && atom_count > 1
                        && active_stencil && weight * (r - rho0) != 0.0 {
                        let half_length = 0.5 * self.original_dimension as f64 * self.spacing;
                        for a in 0..3 {
                            let x = (point[a] - self.mesh_center[a] + half_length) / self.spacing;
                            ensure!((x - x.round()).abs() > 1e-10,
                                "FFT Lagrange assignment has an active point on a cell boundary (axis {a}); a unique nuclear gradient is not guaranteed. Use --nao-fft-assignment hermite for BOTH energy and gradient");
                        }
                    }
                    let weight_coefficient = (r - rho0) * vd + (r - 0.5 * rho0) * v0;
                    let scale = grid.raw_weights()[g] * weight_coefficient;
                    if scale != 0.0 {
                        let derivatives = partition.evaluate(point, parent);
                        for atom in 0..atom_count {
                            for a in 0..3 {
                                out[(atom, a)] += scale * derivatives[atom][a];
                            }
                        }
                    }

                    // AO-center and molecular-point motion in d rho.
                    let density_scale = weight * (vd + v0);
                    for local in 0..values.orbital_count() {
                        let atom = atom_of_orbital[values.active_orbitals[local]];
                        let factor =
                            2.0 * density_scale * rho.contracted_at(local, p, points.len());
                        for a in 0..3 {
                            out[(atom, a)] -= factor * values.gradient_column(a, local)[p];
                        }
                    }
                    for a in 0..3 {
                        out[(parent, a)] += density_scale * rho.gradient[a][p];
                    }

                    // Both rho0 AND v0 move, including the reference-energy
                    // subtraction. These terms survive even where AO rows vanish.
                    let ref_density_scale = -weight * (vd + 0.5 * v0);
                    let ref_potential_scale = weight * (r - 0.5 * rho0);
                    if ref_density_scale != 0.0 || ref_potential_scale != 0.0 {
                        for atom in 0..atom_count {
                            if atom == parent {
                                continue;
                            }
                            let (dr, dv) = self.reference.atom_gradients(atom, point);
                            for a in 0..3 {
                                let term = ref_density_scale * dr[a] + ref_potential_scale * dv[a];
                                out[(parent, a)] += term;
                                out[(atom, a)] -= term;
                            }
                        }
                    }

                    // dA at fixed node potential: point-parent motion minus
                    // bounding-box-center motion. Compact crop shifts cancel.
                    for a in 0..3 {
                        let term = weight * (r - rho0) * grad_assignment[a];
                        out[(parent, a)] += term;
                        origin[a] -= term;
                    }
                }
                Ok((out, origin))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut gradient = Array2::<f64>::zeros((atom_count, 3));
        let mut origin = [0.0; 3];
        for (part, shift) in parts {
            gradient += &part;
            for a in 0..3 {
                origin[a] += shift[a];
            }
        }
        match self.origin {
            FftMeshOrigin::BoundingBox => add_origin_derivative(centers, origin, &mut gradient)?,
            FftMeshOrigin::Centroid => {
                for atom in 0..atom_count {
                    for a in 0..3 {
                        gradient[(atom, a)] += origin[a] / atom_count as f64;
                    }
                }
            }
        }
        Ok(gradient)
    }
}

/// Bounding-box center derivative; ties between different extrema can be
/// genuine kinks. Do not silently choose an arbitrary atom/subgradient.
fn add_origin_derivative(
    centers: &[[f64; 3]],
    origin: [f64; 3],
    gradient: &mut Array2<f64>,
) -> Result<()> {
    for a in 0..3 {
        let lo = centers.iter().map(|c| c[a]).fold(f64::INFINITY, f64::min);
        let hi = centers
            .iter()
            .map(|c| c[a])
            .fold(f64::NEG_INFINITY, f64::max);
        let low: Vec<_> = centers
            .iter()
            .enumerate()
            .filter_map(|(i, c)| (c[a] == lo).then_some(i))
            .collect();
        let high: Vec<_> = centers
            .iter()
            .enumerate()
            .filter_map(|(i, c)| (c[a] == hi).then_some(i))
            .collect();
        // For two atoms, min(x,y)+max(x,y)=x+y even at a tie.
        let ambiguous = centers.len() > 2 && (low.len() > 1 || high.len() > 1);
        ensure!(!ambiguous || origin[a].abs() < 1e-10,
            "FFT bounding-box origin has tied extrema on axis {a} and a nonzero energy derivative ({:.3e} Eh/bohr); the energy is not differentiable here. Use --nao-fft-origin centroid for BOTH energy and gradient, or a nonsingular orientation and recheck the finite-mesh energy", origin[a]);
        for list in [&low, &high] {
            for &atom in list.iter() {
                gradient[(atom, a)] += 0.5 * origin[a] / list.len() as f64;
            }
        }
    }
    Ok(())
}

fn grid_signature(grid: &NaoGrid) -> u64 {
    let mut hash = std::collections::hash_map::DefaultHasher::new();
    for (g, point) in grid.points().iter().enumerate() {
        for x in point {
            x.to_bits().hash(&mut hash);
        }
        grid.weights()[g].to_bits().hash(&mut hash);
        grid.raw_weights()[g].to_bits().hash(&mut hash);
        grid.parent_atom()[g].hash(&mut hash);
    }
    hash.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_origin_ties_are_not_silently_differentiated() {
        let centers = [[0.0, 0.0, 0.0], [0.0, 1.0, 1.0], [1.0, 2.0, 2.0]];
        let mut gradient = Array2::zeros((3, 3));
        assert!(add_origin_derivative(&centers, [1e-3, 0.0, 0.0], &mut gradient).is_err());
        assert!(add_origin_derivative(&centers, [0.0, 0.0, 0.0], &mut gradient).is_ok());
        let mut diatomic = Array2::zeros((2, 3));
        add_origin_derivative(&centers[..2], [2.0; 3], &mut diatomic).unwrap();
        assert!(diatomic.iter().all(|v| (*v - 1.0).abs() < 1e-15));
    }
}
