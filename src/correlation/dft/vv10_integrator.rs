//! Molecular VV10 integration on an explicitly separate, unpruned grid.
//! AO values are evaluated in bounded batches twice: once for descriptors,
//! once for the potential matrix. Only O(N_grid) descriptors are retained.
use super::{
    ao_grid::PreparedAoBasis,
    molecular_grid::{GridPruning, MolecularGrid, MolecularGridOptions},
    vv10::{self, Vv10Parameters, Vv10Point},
};
use crate::{hamiltonian::hartree_fock::RhfBasisRepresentation, molecule::Molecule};
use anyhow::{ensure, Context, Result};
use ndarray::Array2;

/// Nonlocal quadrature configuration. Turning VV10 off is appropriate only
/// for a published replacement recipe such as wB97X-D3(BJ), not wB97X-V.
#[derive(Clone, Debug)]
pub struct NonlocalOptions {
    pub enabled: bool,
    pub grid: MolecularGridOptions,
}
impl Default for NonlocalOptions {
    fn default() -> Self {
        let mut grid = MolecularGridOptions::default();
        grid.radial_points = 50;
        grid.angular_points = 110;
        grid.pruning = GridPruning::None;
        Self {
            enabled: true,
            grid,
        }
    }
}

pub struct PreparedVv10 {
    pub(super) basis: PreparedAoBasis,
    pub(super) grid: MolecularGrid,
    pub(super) parameters: Vv10Parameters,
    pub reserved_bytes: usize,
}

/// The independent VV10 grid can use different pruning and atomic
/// radii from the semilocal grid. Store the actual angular orders as
/// well as the requested options for reuse of a saved SCF determinant.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Vv10Reference {
    parameters: Vv10Parameters,
    options: MolecularGridOptions,
    orders: std::sync::Arc<[usize]>,
}

impl Vv10Reference {
    /// Record the physical nonlocal model and the realized grid before
    /// releasing the SCF integrator. Only angular-order metadata is shared.
    pub fn capture(options: &NonlocalOptions, prepared: Option<&PreparedVv10>) -> Option<Self> {
        prepared.map(|v| Self {
            parameters: v.parameters,
            options: options.grid.clone(),
            orders: v.grid.angular_orders.clone(),
        })
    }

    /// Prepare the same independent nonlocal quadrature for a gradient or
    /// Hessian. Reject a different recipe, including a dropped VV10 term.
    pub fn rebuild(
        stored: Option<&Self>,
        mol: &Molecule,
        options: &super::RksOptions,
        params: Option<Vv10Parameters>,
    ) -> Result<Option<PreparedVv10>> {
        ensure!(
            stored.map(|v| v.parameters) == params,
            "VV10 parameters differ from the SCF reference"
        );
        let Some(reference) = stored else {
            return Ok(None);
        };
        ensure!(
            options.grid_response
                && options.nonlocal.enabled
                && options.nonlocal.grid == reference.options,
            "VV10 derivatives require the original moving nonlocal grid"
        );
        let nl = PreparedVv10::new(
            mol,
            options.basis_representation,
            &options.nonlocal,
            reference.parameters,
            options.max_memory_mb.saturating_mul(1024 * 1024),
        )?;
        ensure!(
            nl.grid.angular_orders == reference.orders,
            "VV10 angular grid differs from the SCF reference"
        );
        Ok(Some(nl))
    }
}

impl PreparedVv10 {
    /// Prepare geometry and quadrature; reserve all NLC descriptors, two AO
    /// batches, matrix products and the returned potential within max_bytes.
    /// The caller subtracts this reservation from the semilocal cache budget.
    pub fn new(
        molecule: &Molecule,
        representation: RhfBasisRepresentation,
        options: &NonlocalOptions,
        parameters: Vv10Parameters,
        max_bytes: usize,
    ) -> Result<Self> {
        parameters.validate()?;
        let basis = PreparedAoBasis::new(molecule, representation)?;
        let grid = MolecularGrid::build(molecule, &options.grid)?;
        let n = basis.number_of_aos();
        let ao_bytes = n
            .checked_mul(8 * 256)
            .and_then(|b| {
                n.checked_mul(n)
                    .and_then(|n2| n2.checked_mul(4))
                    .and_then(|m| b.checked_add(m))
            })
            .and_then(|b| b.checked_mul(8))
            .context("VV10 AO workspace size overflow")?;
        let reserved_bytes = grid
            .weights()
            .len()
            .checked_mul(256)
            .and_then(|b| b.checked_add(ao_bytes))
            .and_then(|b| b.checked_add(8 * 1024 * 1024))
            .context("VV10 memory estimate overflow")?;
        ensure!(
            reserved_bytes < max_bytes,
            "VV10 quadrature/workspace exceed the remaining memory budget"
        );
        Ok(Self {
            basis,
            grid,
            parameters,
            reserved_bytes,
        })
    }

    /// Integrate E_nl and its derivative with respect to the AO density P.
    /// n=phi^T P phi and grad n=2*(grad phi)^T P phi for symmetric P.
    /// V_mu,nu=int[vrho*phi_mu*phi_nu + 2*vsigma*grad n .
    /// (grad phi_mu*phi_nu+phi_mu*grad phi_nu)]. The total-density operator
    /// is added identically to alpha and beta Fock matrices in UKS.
    pub fn integrate(&self, density: &Array2<f64>) -> Result<(f64, Array2<f64>)> {
        let (points, gradients) = self.descriptors(density)?;
        let values = vv10::evaluate(&points, self.parameters)?;
        let energy = points
            .iter()
            .zip(&values)
            .map(|(p, v)| p.weight * p.density * v.exc)
            .sum();
        let matrix = self.potential_matrix(&points, &gradients, &values);
        Ok((energy, matrix))
    }

    /// Spin-summed descriptors in the original quadrature order, shared
    /// by the energy, potential and analytical nuclear derivative.
    pub(super) fn descriptors(
        &self,
        density: &Array2<f64>,
    ) -> Result<(Vec<Vv10Point>, Vec<[f64; 3]>)> {
        let n = self.basis.number_of_aos();
        ensure!(
            density.dim() == (n, n),
            "VV10 AO density dimension mismatch"
        );
        let count = self.grid.weights().len();
        let mut points = Vec::with_capacity(count);
        let mut gradients = Vec::with_capacity(count);
        for start in (0..count).step_by(256) {
            let end = (start + 256).min(count);
            let ao = self
                .basis
                .evaluate_batch_with_gradient(self.grid.batch(start..end));
            let product = density.dot(&ao.values);
            for k in 0..end - start {
                let rho = (0..n)
                    .map(|a| ao.values[(a, k)] * product[(a, k)])
                    .sum::<f64>();
                let gradient: [f64; 3] = std::array::from_fn(|axis| {
                    2.0 * (0..n)
                        .map(|a| ao.gradient[axis][(a, k)] * product[(a, k)])
                        .sum::<f64>()
                });
                points.push(Vv10Point {
                    position: self.grid.point(start + k),
                    weight: self.grid.weights()[start + k],
                    density: rho,
                    sigma: gradient.iter().map(|x| x * x).sum(),
                });
                gradients.push(gradient);
            }
        }
        Ok((points, gradients))
    }

    /// Return the symmetric total-density matrix derivative in hartree.
    fn potential_matrix(
        &self,
        points: &[Vv10Point],
        gradients: &[[f64; 3]],
        values: &[vv10::Vv10Potential],
    ) -> Array2<f64> {
        let n = self.basis.number_of_aos();
        let count = points.len();
        let mut matrix = Array2::zeros((n, n));
        for start in (0..count).step_by(256) {
            let end = (start + 256).min(count);
            let ao = self
                .basis
                .evaluate_batch_with_gradient(self.grid.batch(start..end));
            let mut scaled = Array2::zeros(ao.values.dim());
            for k in 0..end - start {
                let p = start + k;
                let v = values[p];
                let weight = points[p].weight;
                for mu in 0..n {
                    scaled[(mu, k)] = weight
                        * (0.5 * v.vrho * ao.values[(mu, k)]
                            + 2.0
                                * v.vsigma
                                * (0..3)
                                    .map(|axis| gradients[p][axis] * ao.gradient[axis][(mu, k)])
                                    .sum::<f64>());
                }
            }
            let half = scaled.dot(&ao.values.t());
            matrix += &half;
            matrix += &half.t();
        }
        matrix
    }
}
