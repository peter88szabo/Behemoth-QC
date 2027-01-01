//! Adapter from complex open-system densities to semilocal Gaussian KS builds.

use super::algebra::{hermitian, Matrix};
use super::electrostatics::{
    density_on_grid, harmonic_boundary_correction, project_potential, solve_dirichlet, PoissonGrid,
    PoissonOptions,
};
use crate::correlation::dft::{MolecularGridBatch, PreparedAoBasis, SpinXcIntegrationResult};
use anyhow::{ensure, Result};
use ndarray::Array2;

/// Sample the SAME normalized Cartesian/spherical Gaussians used by Behemoth's
/// molecular XC and integral code. The returned shape is (grid points,AOs),
/// which is the transpose of the DFT batch interface. The temporary batches
/// are bounded; the full reference grid is capped at 200 million AO values.
pub fn sample_gaussian_grid(basis: &PreparedAoBasis, grid: &PoissonGrid) -> Result<Array2<f64>> {
    let points = grid.len()?;
    let aos = basis.ao_atom_indices().len();
    ensure!(
        aos > 0 && points.checked_mul(aos).map_or(false, |n| n <= 200_000_000),
        "Gaussian electrostatic grid is too large for this dense reference implementation"
    );
    let mut values = Array2::zeros((points, aos));
    for start in (0..points).step_by(4096) {
        let end = (start + 4096).min(points);
        let coords: Vec<_> = (start..end).map(|i| grid.coordinate(i)).collect();
        let x: Vec<_> = coords.iter().map(|r| r[0]).collect();
        let y: Vec<_> = coords.iter().map(|r| r[1]).collect();
        let z: Vec<_> = coords.iter().map(|r| r[2]).collect();
        let weights = vec![1.0; end - start];
        let owners = vec![0; end - start];
        let batch = basis.evaluate_batch(MolecularGridBatch {
            x: &x,
            y: &y,
            z: &z,
            weights: &weights,
            owners: &owners,
        });
        values
            .slice_mut(ndarray::s![start..end, ..])
            .assign(&batch.t());
    }
    Ok(values)
}

/// Full-Poisson construction H=H0+U[delta n]+vxc[n]-vxc[n0], at fixed nuclei.
/// H0/n0 must be a consistently aligned open equilibrium reference (an isolated
/// reference can initialize a separate zero-bias contact equilibration).
/// The XC callback can directly call a prepared LDA/GGA integrator's
/// `integrate_unrestricted`; it must return potentials in identical AO order.
pub struct GridMeanField<F> {
    reference_h: [Matrix; 2],
    reference_p: [Matrix; 2],
    reference_xc: [Matrix; 2],
    grid: PoissonGrid,
    ao: Array2<f64>,
    boundary: Vec<f64>,
    options: PoissonOptions,
    xc: F,
    /// Discrete Poisson residual from the most recent Hamiltonian build.
    pub last_poisson_residual: f64,
}

impl<F> GridMeanField<F>
where
    F: FnMut(&Array2<f64>, &Array2<f64>) -> Result<SpinXcIntegrationResult>,
{
    /// Cache reference XC and AO values. Boundary values are changes in
    /// ELECTRON potential energy (hartree), so U_tip-U_sample=+e V. Grid faces,
    /// electrostatic screening buffers and their physical alignment are explicit.
    pub fn new(
        reference_h: [Matrix; 2],
        reference_p: [Matrix; 2],
        grid: PoissonGrid,
        ao: Array2<f64>,
        boundary: Vec<f64>,
        options: PoissonOptions,
        mut xc: F,
    ) -> Result<Self> {
        let n = grid.len()?;
        for a in reference_h.iter().chain(reference_p.iter()) {
            hermitian(a, "mean-field reference matrix")?;
            ensure!(
                a.dim() == reference_h[0].dim(),
                "mean-field matrix shapes differ"
            );
        }
        ensure!(
            ao.dim() == (n, reference_h[0].nrows())
                && boundary.len() == n
                && ao.iter().chain(&boundary).all(|v| v.is_finite()),
            "invalid electrostatic AO grid or boundary"
        );
        let initial = xc(
            &reference_p[0].mapv(|v| v.re),
            &reference_p[1].mapv(|v| v.re),
        )?;
        let reference_xc = [
            initial.alpha_xc_matrix.mapv(|v| v.into()),
            initial.beta_xc_matrix.mapv(|v| v.into()),
        ];
        for v in &reference_xc {
            hermitian(v, "reference XC")?;
            ensure!(v.dim() == reference_h[0].dim(), "XC matrix shape mismatch");
        }
        Ok(Self {
            reference_h,
            reference_p,
            reference_xc,
            grid,
            ao,
            boundary,
            options,
            xc,
            last_poisson_residual: f64::INFINITY,
        })
    }

    /// Rebuild from complex per-spin coefficients without refilling orbitals.
    /// Only Re(P_alpha+P_beta) enters the local charge; both complex densities
    /// remain in the transport SCF state. The full electrostatic change replaces
    /// J[delta P], so a second Coulomb rebuild must NOT be added here.
    pub fn build(&mut self, density: &[Matrix; 2]) -> Result<[Matrix; 2]> {
        for p in density {
            hermitian(p, "open mean-field density")?;
            ensure!(
                p.dim() == self.reference_p[0].dim(),
                "density shape mismatch"
            );
        }
        let delta = &density[0] + &density[1] - &self.reference_p[0] - &self.reference_p[1];
        let source = density_on_grid(&self.ao, &delta)?;
        let poisson = solve_dirichlet(&self.grid, &source, &self.boundary, self.options)?;
        self.last_poisson_residual = poisson.residual_rms;
        let electrostatic = project_potential(&self.grid, &self.ao, &poisson.potential)?;
        let xc = (self.xc)(&density[0].mapv(|v| v.re), &density[1].mapv(|v| v.re))?;
        let potentials = [xc.alpha_xc_matrix, xc.beta_xc_matrix];
        let mut h = self.reference_h.clone();
        for spin in 0..2 {
            let v = potentials[spin].mapv(|x| x.into());
            hermitian(&v, "updated XC potential")?;
            ensure!(v.dim() == h[spin].dim(), "updated XC shape mismatch");
            h[spin] = &h[spin] + &electrostatic + v - &self.reference_xc[spin];
        }
        Ok(h)
    }
}

/// Alternative corrected-Coulomb path. Supply J[delta P] and boundary values
/// of the matching free-space source (exact or RI-J). Add only the harmonic
/// boundary correction to that molecular Coulomb matrix. This leaves the
/// choice of auxiliary fit and free-potential evaluation with the integral
/// engine, ensuring they use exactly the same source and normalization.
pub fn corrected_coulomb_matrix(
    grid: &PoissonGrid,
    ao: &Array2<f64>,
    coulomb_difference: &Matrix,
    free_potential: &[f64],
    target_boundary: &[f64],
    options: PoissonOptions,
) -> Result<Matrix> {
    hermitian(coulomb_difference, "Coulomb difference matrix")?;
    let harmonic = harmonic_boundary_correction(grid, free_potential, target_boundary, options)?;
    let correction = project_potential(grid, ao, &harmonic.potential)?;
    ensure!(
        correction.dim() == coulomb_difference.dim(),
        "Coulomb/AO projection shape mismatch"
    );
    Ok(coulomb_difference + correction)
}

/// Reuse the NAO engine's partitioned multipole/radial Poisson potentials for
/// electrode electrostatics. Both Delley solutions must use the SAME basis,
/// geometry, free-atom reference and multipole controls: subtracting them gives
/// the free-space potential of delta n without a second free-atom contribution.
///
/// `coulomb_difference` is the matching NAO J[n]-J[n0] in hartree. `ao` samples
/// those same NAOs on the boundary-correction mesh, in (point,AO) order. Only
/// the source-free solution with boundary U_target-(u_free[n]-u_free[n0]) is
/// added. The existing radial solver supplies the charge response; the new
/// Cartesian solver supplies the electrode boundary, without double counting J.
pub fn corrected_nao_coulomb_matrix(
    grid: &PoissonGrid,
    ao: &Array2<f64>,
    coulomb_difference: &Matrix,
    reference: &crate::integrals::nao_engine::hartree::DelleyHartree,
    updated: &crate::integrals::nao_engine::hartree::DelleyHartree,
    target_boundary: &[f64],
    options: PoissonOptions,
) -> Result<Matrix> {
    let free_potential: Vec<_> = (0..grid.len()?)
        .map(|i| {
            let r = grid.coordinate(i);
            updated.potential_at(r) - reference.potential_at(r)
        })
        .collect();
    corrected_coulomb_matrix(
        grid,
        ao,
        coulomb_difference,
        &free_potential,
        target_boundary,
        options,
    )
}
