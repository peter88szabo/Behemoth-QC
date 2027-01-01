//! Open-boundary electrostatics for fixed nuclei, in atomic units.
//!
//! The source is electron NUMBER difference density delta n. Electron potential
//! energy satisfies Laplacian(u)=-4 pi delta n; a positive source is repulsive.
//! All six faces are explicit Dirichlet boundaries. No periodicity, metallic
//! alignment, gate voltage or vacuum boundary condition is guessed.

use super::algebra::{hermitian, Matrix};
use anyhow::{bail, ensure, Result};
use ndarray::Array2;

/// Uniform Cartesian grid, x index fastest, lengths and origin in bohr.
#[derive(Clone, Debug)]
pub struct PoissonGrid {
    pub shape: [usize; 3],
    pub spacing: [f64; 3],
    pub origin: [f64; 3],
}
impl PoissonGrid {
    /// Validate dimensions and guard allocation overflow. The explicit point
    /// cap keeps this dense reference discretization below modest memory use.
    pub fn len(&self) -> Result<usize> {
        ensure!(
            self.shape.iter().all(|&n| n >= 3)
                && self.spacing.iter().all(|&v| v.is_finite() && v > 0.0)
                && self.origin.iter().all(|v| v.is_finite()),
            "invalid Poisson grid"
        );
        let n = self
            .shape
            .iter()
            .try_fold(1usize, |a, &b| a.checked_mul(b))
            .ok_or_else(|| anyhow::anyhow!("Poisson grid size overflow"))?;
        ensure!(
            n <= 4_000_000,
            "Poisson reference grid exceeds four million nodes; refine the domain strategy"
        );
        Ok(n)
    }
    /// Flatten grid coordinates in x-fastest order.
    pub fn index(&self, x: usize, y: usize, z: usize) -> usize {
        x + self.shape[0] * (y + self.shape[1] * z)
    }
    /// Grid coordinate in bohr for a validated node index.
    pub fn coordinate(&self, index: usize) -> [f64; 3] {
        let x = index % self.shape[0];
        let y = (index / self.shape[0]) % self.shape[1];
        let z = index / (self.shape[0] * self.shape[1]);
        [
            self.origin[0] + x as f64 * self.spacing[0],
            self.origin[1] + y as f64 * self.spacing[1],
            self.origin[2] + z as f64 * self.spacing[2],
        ]
    }
    /// Whether a node lies on any prescribed exterior boundary.
    fn boundary(&self, i: usize) -> bool {
        let x = i % self.shape[0];
        let y = (i / self.shape[0]) % self.shape[1];
        let z = i / (self.shape[0] * self.shape[1]);
        x == 0
            || x + 1 == self.shape[0]
            || y == 0
            || y + 1 == self.shape[1]
            || z == 0
            || z + 1 == self.shape[2]
    }
    /// Apply the positive interior operator -Laplacian with zero boundary
    /// values. Boundary source terms are supplied separately in the RHS.
    fn apply(&self, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; x.len()];
        let offsets = [1, self.shape[0], self.shape[0] * self.shape[1]];
        for i in 0..x.len() {
            if !self.boundary(i) {
                for axis in 0..3 {
                    out[i] += (2.0 * x[i] - x[i - offsets[axis]] - x[i + offsets[axis]])
                        / self.spacing[axis].powi(2);
                }
            }
        }
        out
    }
}

/// Poisson convergence in the discrete equation; discretization and finite-box
/// error must be checked by grid/domain refinement independently.
#[derive(Clone, Copy, Debug)]
pub struct PoissonOptions {
    pub absolute_tolerance: f64,
    pub relative_tolerance: f64,
    pub max_iterations: usize,
}
impl Default for PoissonOptions {
    fn default() -> Self {
        Self {
            absolute_tolerance: 1e-12,
            relative_tolerance: 1e-10,
            max_iterations: 20_000,
        }
    }
}
/// Electron potential energy in hartree and the verified interior residual.
#[derive(Debug)]
pub struct PoissonResult {
    pub potential: Vec<f64>,
    pub iterations: usize,
    pub residual_rms: f64,
}

/// Solve -Laplacian(u)=4 pi delta_n with prescribed boundary electron energies.
/// `boundary_values` has one entry per grid node, but only exterior entries
/// are used; a single value at each corner prevents conflicting face values.
/// Conjugate gradients act on the symmetric positive interior operator. Failed
/// convergence is an error, never a silently accepted electrostatic field.
pub fn solve_dirichlet(
    grid: &PoissonGrid,
    difference_density: &[f64],
    boundary_values: &[f64],
    options: PoissonOptions,
) -> Result<PoissonResult> {
    let n = grid.len()?;
    ensure!(
        difference_density.len() == n
            && boundary_values.len() == n
            && difference_density
                .iter()
                .chain(boundary_values)
                .all(|v| v.is_finite()),
        "Poisson data shape/values invalid"
    );
    ensure!(
        options.absolute_tolerance.is_finite()
            && options.absolute_tolerance > 0.0
            && options.relative_tolerance.is_finite()
            && options.relative_tolerance >= 0.0
            && options.max_iterations > 0,
        "invalid Poisson convergence settings"
    );
    let mut rhs = vec![0.0; n];
    let offsets = [1, grid.shape[0], grid.shape[0] * grid.shape[1]];
    let mut interior = 0;
    for i in 0..n {
        if !grid.boundary(i) {
            interior += 1;
            rhs[i] = 4.0 * std::f64::consts::PI * difference_density[i];
            for axis in 0..3 {
                for j in [i - offsets[axis], i + offsets[axis]] {
                    if grid.boundary(j) {
                        rhs[i] += boundary_values[j] / grid.spacing[axis].powi(2);
                    }
                }
            }
        }
    }
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let mut x = vec![0.0; n];
    let mut r = rhs.clone();
    let mut p = r.clone();
    let mut rr = dot(&r, &r);
    let target = options.absolute_tolerance * (interior as f64).sqrt()
        + options.relative_tolerance * rr.sqrt();
    for iteration in 0..=options.max_iterations {
        if rr.sqrt() <= target {
            // Verify against the original stencil, not only the recursively
            // updated CG residual, which may drift through roundoff.
            let ax = grid.apply(&x);
            let residual = rhs
                .iter()
                .zip(&ax)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt();
            ensure!(
                residual <= target * 1.1,
                "Poisson true residual failed verification"
            );
            for i in 0..n {
                if grid.boundary(i) {
                    x[i] = boundary_values[i];
                }
            }
            return Ok(PoissonResult {
                potential: x,
                iterations: iteration,
                residual_rms: residual / (interior as f64).sqrt(),
            });
        }
        if iteration == options.max_iterations {
            break;
        }
        let ap = grid.apply(&p);
        let pap = dot(&p, &ap);
        ensure!(
            pap.is_finite() && pap > 0.0,
            "Poisson CG lost positive definiteness"
        );
        let alpha = rr / pap;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        let next = dot(&r, &r);
        let beta = next / rr;
        for i in 0..n {
            p[i] = r[i] + beta * p[i];
        }
        rr = next;
    }
    bail!(
        "Poisson solver failed after {} iterations; residual RMS {:.3e}",
        options.max_iterations,
        (rr / interior as f64).sqrt()
    )
}

/// Harmonic correction to a free-space Coulomb potential: Laplacian(u_h)=0
/// with u_h=target-u_free on every boundary. Add its AO projection to J[delta P]
/// exactly once. This is the alternative to the full-Poisson construction;
/// do not add a full Poisson Hartree matrix to an existing molecular J build.
pub fn harmonic_boundary_correction(
    grid: &PoissonGrid,
    free_potential: &[f64],
    targets: &[f64],
    options: PoissonOptions,
) -> Result<PoissonResult> {
    let n = grid.len()?;
    ensure!(
        free_potential.len() == n && targets.len() == n,
        "boundary correction shape mismatch"
    );
    let boundary: Vec<_> = targets
        .iter()
        .zip(free_potential)
        .map(|(t, f)| t - f)
        .collect();
    solve_dirichlet(grid, &vec![0.0; n], &boundary, options)
}

/// Real-space electron number density for real Gaussian AOs; AO values are
/// (points, orbitals). For Hermitian P the imaginary antisymmetric part cancels
/// from n(r), but must remain in P for transport. Spin sum before calling.
pub fn density_on_grid(ao: &Array2<f64>, density: &Matrix) -> Result<Vec<f64>> {
    hermitian(density, "grid density")?;
    ensure!(
        ao.ncols() == density.nrows() && ao.iter().all(|x| x.is_finite()),
        "AO grid/density dimensions or values invalid"
    );
    let real = density.mapv(|v| v.re);
    let product = ao.dot(&real);
    Ok(ao
        .rows()
        .into_iter()
        .zip(product.rows())
        .map(|(a, b)| a.iter().zip(b).map(|(x, y)| x * y).sum())
        .collect())
}

/// AO matrix integral chi_mu u chi_nu using a 3D trapezoidal volume rule.
/// The grid must resolve Gaussian cores/tails and use the exact SCF AO
/// normalization. This projection does not add kinetic, ionic or XC terms.
pub fn project_potential(
    grid: &PoissonGrid,
    ao: &Array2<f64>,
    potential: &[f64],
) -> Result<Matrix> {
    let n = grid.len()?;
    ensure!(
        ao.nrows() == n
            && ao.ncols() > 0
            && potential.len() == n
            && ao.iter().chain(potential).all(|v| v.is_finite()),
        "potential projection input invalid"
    );
    let mut weighted = ao.clone();
    let volume: f64 = grid.spacing.iter().product();
    for i in 0..n {
        let coords = [
            i % grid.shape[0],
            (i / grid.shape[0]) % grid.shape[1],
            i / (grid.shape[0] * grid.shape[1]),
        ];
        let mut weight = volume * potential[i];
        for a in 0..3 {
            if coords[a] == 0 || coords[a] + 1 == grid.shape[a] {
                weight *= 0.5;
            }
        }
        weighted.row_mut(i).mapv_inplace(|v| v * weight);
    }
    Ok(ao.t().dot(&weighted).mapv(|v| v.into()))
}
