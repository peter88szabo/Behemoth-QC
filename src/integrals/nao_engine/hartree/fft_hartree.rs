//! Variational particle-mesh Hartree on the existing molecular quadrature.
//! Deposit W*(rho-rho0) with cubic interpolation; gather the potential with
//! the exact transpose. The fixed spherical reference handles core charge.
//! E_H = 1/2 <delta rho,K delta rho> + <rho,v0> - 1/2 <rho0,v0>.
//! Consequently dE_H/dD is precisely the returned J, even on a finite mesh.
//! Mesh spacing and isolated-box padding remain explicit accuracy parameters.
use super::super::generation::{atomic_scf::hartree_potential, logarithmic_mesh};
use super::super::xc::density::batch_density;
use super::super::{
    eval::{BatchValues, GridAoCache},
    scf::AtomicOccupations,
    NaoBasis, NaoGrid,
};
use super::{fft_poisson::IsolatedFftPoisson, FreeAtomRadial, FreeAtomSuperposition};
use crate::numeric::tensor_contractions::{row_major_matrix_product, symmetric_rank_k_update};
use anyhow::{ensure, Context, Result};
use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;

// Disjoint x slabs avoid atomics and per-worker copies of the entire mesh.
// Cubic stencils touch at most two slabs; bins retain molecular-point order.
const DEPOSIT_SLAB_PLANES: usize = 8;

/// Origin of the isolated box. The legacy bounding-box center is retained
/// by default; the centroid moves smoothly even at tied atomic extrema.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FftMeshOrigin {
    #[default]
    BoundingBox,
    Centroid,
}

/// Shared interpolation for deposition, gathering, and their derivative.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FftAssignment {
    /// Legacy order-four Lagrange stencil; only C0 at cell boundaries.
    #[default]
    Lagrange,
    /// Interpolating cubic Hermite (Catmull-Rom, centered node slopes), C1.
    /// Same four nodes; a separately converged discretization.
    Hermite,
}

#[derive(Clone, Copy, Debug)]
pub struct FftHartreeOptions {
    pub spacing: f64,
    /// Multiplicative padding beyond the geometrically required isolated box.
    pub padding: f64,
    /// Memory target in MiB. The RKS driver accounts for its grid, energy
    /// AO cache, SCF work and optional RI-K before assigning a sub-budget
    /// to this provider. Direct callers must reserve their own arrays.
    pub max_memory_mb: usize,
    pub origin: FftMeshOrigin,
    pub assignment: FftAssignment,
}
impl Default for FftHartreeOptions {
    fn default() -> Self {
        Self {
            spacing: 0.4,
            padding: 1.05,
            max_memory_mb: 1024,
            origin: FftMeshOrigin::BoundingBox,
            assignment: FftAssignment::Lagrange,
        }
    }
}

#[derive(Clone)]
struct Stencil {
    base: [usize; 3],
    weights: [[f64; 4]; 3],
}

/// Four-point Lagrange weights and their derivatives in the unit cell.
/// These are not B-splines: the derivative can jump at a cell boundary.
fn cubic_weight_derivatives(t: f64) -> [f64; 4] {
    [
        -(3.0 * t * t - 6.0 * t + 2.0) / 6.0,
        (3.0 * t * t - 4.0 * t - 1.0) / 2.0,
        -(3.0 * t * t - 2.0 * t - 2.0) / 2.0,
        (3.0 * t * t - 1.0) / 6.0,
    ]
}
fn hermite_weights(t: f64) -> [f64; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3,
    ]
}

fn assignment_derivatives(t: f64, assignment: FftAssignment) -> [f64; 4] {
    match assignment {
        FftAssignment::Lagrange => cubic_weight_derivatives(t),
        FftAssignment::Hermite => [
            -0.5 + 2.0 * t - 1.5 * t * t,
            -5.0 * t + 4.5 * t * t,
            0.5 + 4.0 * t - 4.5 * t * t,
            -t + 1.5 * t * t,
        ],
    }
}

impl Stencil {
    #[cfg(test)]
    fn visit(&self, shape: [usize; 3], mut f: impl FnMut(usize, f64)) {
        for x in 0..4 {
            for y in 0..4 {
                for z in 0..4 {
                    f(
                        ((self.base[0] + x) * shape[1] + self.base[1] + y) * shape[2]
                            + self.base[2]
                            + z,
                        self.weights[0][x] * self.weights[1][y] * self.weights[2][z],
                    );
                }
            }
        }
    }

    /// Apply the separable rank-one stencil inside an exclusive x slab.
    /// Charge factors are formed once per x/y line, not once per mesh node.
    fn deposit(
        &self,
        shape: [usize; 3],
        first_x: usize,
        last_x: usize,
        slab: &mut [f64],
        charge: f64,
    ) {
        for x in 0..4 {
            let gx = self.base[0] + x;
            if gx < first_x || gx >= last_x {
                continue;
            }
            let cx = charge * self.weights[0][x];
            for y in 0..4 {
                let start =
                    ((gx - first_x) * shape[1] + self.base[1] + y) * shape[2] + self.base[2];
                let line = &mut slab[start..start + 4];
                let cxy = cx * self.weights[1][y];
                for z in 0..4 {
                    line[z] += cxy * self.weights[2][z];
                }
            }
        }
    }

    /// The same stencil's transpose, contracted z, then y, then x.
    fn gather(&self, shape: [usize; 3], nodes: &[f64]) -> f64 {
        let mut value = 0.0;
        for x in 0..4 {
            let mut plane = 0.0;
            for y in 0..4 {
                let start =
                    ((self.base[0] + x) * shape[1] + self.base[1] + y) * shape[2] + self.base[2];
                let line = &nodes[start..start + 4];
                let mut row = 0.0;
                for z in 0..4 {
                    row += self.weights[2][z] * line[z];
                }
                plane += self.weights[1][y] * row;
            }
            value += self.weights[0][x] * plane;
        }
        value
    }
}

pub struct FftHartree {
    solver: IsolatedFftPoisson,
    stencils: Vec<Option<Stencil>>,
    deposit_bins: Vec<Vec<usize>>,
    reference_density: Vec<f64>,
    reference_potential: Vec<f64>,
    reference_energy: f64,
    // Small geometry/radial metadata only; no extra per-point force fields
    // are allocated by the energy-only path.
    reference_atoms: FreeAtomSuperposition,
    mesh_center: [f64; 3],
    original_dimension: usize,
    spacing: f64,
    potential_ready: bool,
    origin: FftMeshOrigin,
    assignment: FftAssignment,
    size_boundary_margin: f64,
    gradient_cache_budget_bytes: usize,
}

/// Geometry-only plan. No mesh or AO buffers are allocated in this step.
struct MeshPlan {
    center: [f64; 3],
    support: f64,
    minimum_length: f64,
    dimension: usize,
    solver_bytes: usize,
    gradient_bytes: usize,
}

impl FftHartree {
    pub fn new(
        basis: &NaoBasis,
        grid: &NaoGrid,
        nuclei: &[([f64; 3], f64)],
        occupations: &AtomicOccupations,
        options: FftHartreeOptions,
    ) -> Result<Self> {
        Self::new_with_compaction(basis, grid, nuclei, occupations, options, true)
    }

    /// Check the geometry and all fixed FFT fields before the RKS driver
    /// builds its molecular AO cache. The exact support crop is determined
    /// later from stencils and free-atom densities. Its full and cropped
    /// transforms each check the residual peak bound before allocation.
    pub(crate) fn preflight(
        basis: &NaoBasis,
        grid: &NaoGrid,
        nuclei: &[([f64; 3], f64)],
        occupations: &AtomicOccupations,
        options: FftHartreeOptions,
    ) -> Result<()> {
        Self::mesh_plan(basis, grid, nuclei, occupations, options).map(|_| ())
    }

    /// The isolated convolution is unchanged. Deduct storage that coexists
    /// with the real buffer, spectrum, kernel and any temporary cosine octant.
    fn mesh_plan(
        basis: &NaoBasis,
        grid: &NaoGrid,
        nuclei: &[([f64; 3], f64)],
        occupations: &AtomicOccupations,
        options: FftHartreeOptions,
    ) -> Result<MeshPlan> {
        ensure!(
            options.spacing.is_finite()
                && options.spacing > 0.0
                && options.padding.is_finite()
                && options.padding >= 1.0,
            "invalid FFT spacing/padding"
        );
        ensure!(
            occupations.0.len() == basis.orbital_count(),
            "FFT reference occupation dimension mismatch"
        );
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for shell in basis.shells() {
            for axis in 0..3 {
                lo[axis] = lo[axis].min(shell.center[axis]);
                hi[axis] = hi[axis].max(shell.center[axis]);
            }
        }
        ensure!(
            !nuclei.is_empty() && !basis.shells().is_empty(),
            "FFT needs atoms and orbitals"
        );
        let center: [f64; 3] = match options.origin {
            FftMeshOrigin::BoundingBox => std::array::from_fn(|a| 0.5 * (lo[a] + hi[a])),
            FftMeshOrigin::Centroid => std::array::from_fn(|a| {
                nuclei.iter().map(|(c, _)| c[a]).sum::<f64>() / nuclei.len() as f64
            }),
        };
        let support = basis
            .shells()
            .iter()
            .map(|s| {
                s.r_cut()
                    + (0..3)
                        .map(|a| (s.center[a] - center[a]).powi(2))
                        .sum::<f64>()
                        .sqrt()
            })
            .fold(0.0, f64::max);
        // Two extra mesh intervals bound the cubic deposition support too.
        let minimum_length = 4.0 * (support + 2.0 * options.spacing) * options.padding;
        let requested = (minimum_length / options.spacing).ceil();
        ensure!(
            requested.is_finite() && requested >= 4.0 && requested < i32::MAX as f64,
            "FFT box dimension is outside the supported range"
        );
        let mut n = requested as usize;
        while !fast_size(n) {
            n += 1;
        }
        let budget = options
            .max_memory_mb
            .checked_mul(1024 * 1024)
            .context("FFT memory budget overflow")?;
        ensure!(n <= i32::MAX as usize, "FFT rounded dimension is too large");
        // Alongside each stencil, keep rho0, v0 and up to two slab indices.
        // The adjoint (value, Cartesian derivative, active flag) is larger
        // than the temporary pair of potential and energy arrays.
        let per_point = std::mem::size_of::<Option<Stencil>>()
            + 2 * std::mem::size_of::<usize>()
            + 2 * std::mem::size_of::<f64>()
            + std::mem::size_of::<(f64, [f64; 3], bool)>();
        // Each cropped width is rounded up from at most 2n−1. A power of
        // two always fits by 4n. Count bin headers and the initial histogram.
        let bins = n
            .checked_mul(4)
            .map(|w| w.div_ceil(DEPOSIT_SLAB_PLANES))
            .and_then(|b| {
                b.checked_mul(std::mem::size_of::<Vec<usize>>() + std::mem::size_of::<usize>())
            })
            .context("FFT slab index size overflow")?;
        // At most one radial reference per nucleus, each with a density
        // and potential on 2400 radii. Include transient radial Poisson arrays.
        let radial = nuclei
            .len()
            .checked_mul(2 * 2400 * 8 + 512)
            .and_then(|x| x.checked_add(16 * 2400 * 8))
            .context("FFT free-atom reference size overflow")?;
        let fixed = grid
            .len()
            .checked_mul(per_point)
            .and_then(|x| x.checked_add(bins))
            .and_then(|x| x.checked_add(radial))
            .context("FFT molecular-grid storage overflow")?;
        // The other half covers native planner/execution work and, once
        // plans are dropped, is the ceiling for an optional force cache.
        let solver_bytes = (budget / 2)
            .checked_sub(fixed)
            .filter(|&v| v > 0)
            .context("FFT molecular-grid fields exhaust the residual FFT memory budget")?;
        Ok(MeshPlan {
            center,
            support,
            minimum_length,
            dimension: n,
            solver_bytes,
            gradient_bytes: budget / 2,
        })
    }

    fn new_with_compaction(
        basis: &NaoBasis,
        grid: &NaoGrid,
        nuclei: &[([f64; 3], f64)],
        occupations: &AtomicOccupations,
        options: FftHartreeOptions,
        compact: bool,
    ) -> Result<Self> {
        let MeshPlan {
            center,
            support,
            minimum_length,
            dimension: n,
            solver_bytes,
            gradient_bytes,
        } = Self::mesh_plan(basis, grid, nuclei, occupations, options)?;
        let mut solver: Option<IsolatedFftPoisson> = None;
        let mut mark = std::time::Instant::now();
        let mut tick = || {
            let seconds = mark.elapsed().as_secs_f64();
            mark = std::time::Instant::now();
            seconds
        };
        let length = n as f64 * options.spacing;
        let mut stencils = Vec::with_capacity(grid.len());
        for &point in grid.points() {
            let r2 = (0..3).map(|a| (point[a] - center[a]).powi(2)).sum::<f64>();
            if r2 > support * support {
                stencils.push(None);
                continue;
            }
            let mut stencil = Stencil {
                base: [0; 3],
                weights: [[0.0; 4]; 3],
            };
            for axis in 0..3 {
                let position = (point[axis] - center[axis] + 0.5 * length) / options.spacing;
                let cell = position.floor() as usize;
                ensure!(
                    cell >= 1 && cell + 2 < n,
                    "FFT stencil exceeds isolated box"
                );
                stencil.base[axis] = cell - 1;
                let t = position - cell as f64;
                stencil.weights[axis] = match options.assignment {
                    FftAssignment::Hermite => hermite_weights(t),
                    FftAssignment::Lagrange => [
                        -t * (t - 1.0) * (t - 2.0) / 6.0,
                        (t + 1.0) * (t - 1.0) * (t - 2.0) / 2.0,
                        -(t + 1.0) * t * (t - 2.0) / 2.0,
                        (t + 1.0) * t * (t - 1.0) / 6.0,
                    ],
                };
            }
            stencils.push(Some(stencil));
        }
        if std::env::var_os("BEHEMOTH_NAO_AUDIT_GRID").is_some() {
            let mut low = [n; 3];
            let mut high = [0; 3];
            let mut points = 0usize;
            for (&point, stencil) in grid.points().iter().zip(&stencils) {
                let within_orbital_support = basis
                    .shells()
                    .iter()
                    .any(|s| s.distance_squared_to(point) < s.r_cut() * s.r_cut());
                if let Some(stencil) = stencil.as_ref().filter(|_| within_orbital_support) {
                    points += 1;
                    for axis in 0..3 {
                        low[axis] = low[axis].min(stencil.base[axis]);
                        high[axis] = high[axis].max(stencil.base[axis] + 3);
                    }
                }
            }
            let width: [usize; 3] = std::array::from_fn(|a| high[a].saturating_sub(low[a]) + 1);
            let padded: [usize; 3] = std::array::from_fn(|a| {
                let mut m = 2 * width[a] - 1;
                while !fast_size(m) {
                    m += 1;
                }
                m
            });
            eprintln!("NAO FFT support audit: {points} molecular points inside orbital cutoffs; node box {low:?}..={high:?}, width {width:?}; linear-convolution padding {padded:?} ({} nodes vs {})",
                padded.iter().product::<usize>(), n*n*n);
        }
        let stencil_seconds = tick();
        let centers: Vec<_> = nuclei.iter().map(|(c, _)| *c).collect();
        let numbers: Vec<_> = nuclei.iter().map(|(_, z)| *z as u32).collect();
        let mut distinct = Vec::new();
        for (atom, &z) in numbers.iter().enumerate() {
            if numbers[..atom].contains(&z) {
                continue;
            }
            let shells: Vec<_> = basis
                .shells()
                .iter()
                .filter(|s| s.atom_index == atom)
                .collect();
            let cutoff = shells.iter().map(|s| s.r_cut()).fold(0.0, f64::max);
            let radii = logarithmic_mesh(1e-7, cutoff, 2400)?;
            let density: Vec<_> = radii
                .iter()
                .map(|&r| {
                    shells
                        .iter()
                        .map(|s| {
                            let occ = occupations.0
                                [s.first_orbital..s.first_orbital + s.component_count()]
                                .iter()
                                .sum::<f64>();
                            occ * (s.shell.radial.eval_u(r).0 / r).powi(2)
                                / (4.0 * std::f64::consts::PI)
                        })
                        .sum()
                })
                .collect();
            let potential = hartree_potential(&radii, &density)?;
            distinct.push(FreeAtomRadial::new(z, &radii, &density, &potential)?);
        }
        let free = FreeAtomSuperposition::new(&centers, &numbers, distinct)?;
        let atomic_reference_seconds = tick();
        let reference_density: Vec<_> = grid
            .points()
            .par_iter()
            .map(|&p| free.density_at(p))
            .collect();
        let reference_density_seconds = tick();
        if compact {
            let mut low = [n; 3];
            let mut high = [0; 3];
            for ((&point, stencil), &rho0) in grid
                .points()
                .iter()
                .zip(&mut stencils)
                .zip(&reference_density)
            {
                // Exact compact support, not an amplitude screening threshold.
                // Include a roundoff margin on the geometric boundary and ANY
                // nonzero reference charge, even for unusual species recipes.
                let supported = rho0 != 0.0
                    || basis.shells().iter().any(|s| {
                        s.distance_squared_to(point)
                            <= s.r_cut() * s.r_cut() * (1.0 + 8.0 * f64::EPSILON)
                    });
                if !supported {
                    *stencil = None;
                }
                if let Some(s) = stencil {
                    for a in 0..3 {
                        low[a] = low[a].min(s.base[a]);
                        high[a] = high[a].max(s.base[a] + 3);
                    }
                }
            }
            if low.iter().all(|&v| v < n) {
                let width = std::array::from_fn(|a| high[a] - low[a] + 1);
                let direct = IsolatedFftPoisson::cropped_even(
                    n,
                    options.spacing,
                    width,
                    solver_bytes,
                )?;
                let cropped = match direct {
                    Some(direct) => Some(direct),
                    None => {
                        let mut original =
                            IsolatedFftPoisson::new(n, options.spacing, solver_bytes)?;
                        let cropped = original.cropped(width, solver_bytes)?;
                        solver = Some(original);
                        cropped
                    }
                };
                if let Some(mut cropped) = cropped {
                    for stencil in stencils.iter_mut().flatten() {
                        for a in 0..3 {
                            stencil.base[a] -= low[a];
                        }
                    }
                    let pruned = cropped.enable_support_pruning(width)?;
                    if std::env::var_os("BEHEMOTH_NAO_PROFILE").is_some() {
                        eprintln!("NAO FFT support-pruned solve: {pruned}");
                    }
                    eprintln!("NAO FFT exact support convolution: original {n}^3, node origin {low:?}, support {width:?}, transforms {:?}", cropped.dimensions());
                    solver = Some(cropped);
                }
            }
        }
        let solver = match solver {
            Some(solver) => solver,
            None => IsolatedFftPoisson::new(n, options.spacing, solver_bytes)?,
        };
        let compact_seconds = tick();
        let reference_potential: Vec<_> = grid
            .points()
            .par_iter()
            .map(|&p| free.potential_at(p))
            .collect();
        let reference_energy = (0..grid.len())
            .map(|g| 0.5 * grid.weights()[g] * reference_density[g] * reference_potential[g])
            .sum();
        let reference_potential_seconds = tick();
        eprintln!("NAO FFT mesh: {n}^3, spacing {:.6} bohr, box {:.6} bohr, cutoff {:.6} bohr, reference electrons {:.10}",
            options.spacing, length, length/2.0,
            reference_density.iter().zip(grid.weights()).map(|(r,w)| r*w).sum::<f64>());
        // Count first, then allocate exactly once. A four-point stencil
        // touches at most two eight-plane slabs. Growing every bin by push
        // and shrinking at the end could exceed the planned resident size.
        let mut counts = vec![0usize; solver.dimensions()[0].div_ceil(DEPOSIT_SLAB_PLANES)];
        let slab_range =
            |s: &Stencil| s.base[0] / DEPOSIT_SLAB_PLANES..=(s.base[0] + 3) / DEPOSIT_SLAB_PLANES;
        for s in stencils.iter().flatten() {
            for bin in slab_range(s) {
                counts[bin] += 1;
            }
        }
        let mut deposit_bins: Vec<Vec<usize>> =
            counts.into_iter().map(Vec::with_capacity).collect();
        for (g, stencil) in stencils.iter().enumerate() {
            if let Some(s) = stencil {
                for bin in slab_range(s) {
                    deposit_bins[bin].push(g);
                }
            }
        }
        let bin_seconds = tick();
        if std::env::var_os("BEHEMOTH_NAO_PROFILE").is_some() {
            eprintln!("NAO FFT setup fields: stencils {stencil_seconds:.6}s atomic_reference {atomic_reference_seconds:.6}s rho0 {reference_density_seconds:.6}s compact {compact_seconds:.6}s v0 {reference_potential_seconds:.6}s bins {bin_seconds:.6}s");
        }
        Ok(Self {
            solver,
            stencils,
            deposit_bins,
            reference_density,
            reference_potential,
            reference_energy,
            reference_atoms: free,
            mesh_center: center,
            original_dimension: n,
            spacing: options.spacing,
            potential_ready: false,
            origin: options.origin,
            assignment: options.assignment,
            size_boundary_margin: dimension_boundary_margin(minimum_length / options.spacing, n),
            gradient_cache_budget_bytes: gradient_bytes,
        })
    }

    /// Evaluate the local Hartree potential and its variational energy from
    /// an already evaluated molecular-grid density. GGA can reuse this source
    /// and integrate J + V_xc in a single matrix pass.
    pub fn potential(&mut self, grid: &NaoGrid, rho: &[f64]) -> Result<(Vec<f64>, f64)> {
        ensure!(
            grid.len() == self.stencils.len() && rho.len() == grid.len(),
            "FFT Hartree grid/density mismatch"
        );
        let shape = self.solver.dimensions();
        let profile = std::env::var_os("BEHEMOTH_NAO_PROFILE").is_some();
        let mut mark = profile.then(std::time::Instant::now);
        let mut elapsed = || {
            mark.as_mut().map_or(0.0, |previous| {
                let now = std::time::Instant::now();
                let seconds = now.duration_since(*previous).as_secs_f64();
                *previous = now;
                seconds
            })
        };
        self.solver.clear();
        let clear_seconds = elapsed();
        if rayon::current_num_threads() > 1 {
            let plane = shape[1] * shape[2];
            let stencils = &self.stencils;
            let bins = &self.deposit_bins;
            let reference = &self.reference_density;
            self.solver
                .nodes_mut()
                .par_chunks_mut(DEPOSIT_SLAB_PLANES * plane)
                .enumerate()
                .for_each(|(bin, slab)| {
                    let first_x = bin * DEPOSIT_SLAB_PLANES;
                    let last_x = first_x + slab.len() / plane;
                    for &g in &bins[bin] {
                        let s = stencils[g]
                            .as_ref()
                            .expect("only active stencils are binned");
                        let charge = grid.weights()[g] * (rho[g] - reference[g]);
                        s.deposit(shape, first_x, last_x, slab, charge);
                    }
                });
        } else {
            for (g, stencil) in self.stencils.iter().enumerate() {
                if let Some(stencil) = stencil {
                    let charge = grid.weights()[g] * (rho[g] - self.reference_density[g]);
                    stencil.deposit(shape, 0, shape[0], self.solver.nodes_mut(), charge);
                }
            }
        }
        let deposit_seconds = elapsed();
        self.solver.solve();
        self.potential_ready = true;
        let poisson_seconds = elapsed();
        let mut potential = self.reference_potential.clone();
        let mut energy_terms = vec![0.0; grid.len()];
        let nodes = self.solver.nodes();
        let stencils = &self.stencils;
        let reference_density = &self.reference_density;
        let reference_potential = &self.reference_potential;
        potential
            .par_iter_mut()
            .zip(&mut energy_terms)
            .enumerate()
            .for_each(|(g, (v, energy))| {
                let delta_v = stencils[g].as_ref().map_or(0.0, |s| s.gather(shape, nodes));
                *energy = grid.weights()[g]
                    * (rho[g] * reference_potential[g]
                        + 0.5 * (rho[g] - reference_density[g]) * delta_v);
                *v += delta_v;
            });
        // Same summation order at every core count.
        let energy = energy_terms
            .into_iter()
            .fold(-self.reference_energy, |sum, v| sum + v);
        let gather_seconds = elapsed();
        if profile {
            eprintln!("NAO FFT potential stages: clear {clear_seconds:.6}s deposit {deposit_seconds:.6}s poisson {poisson_seconds:.6}s gather {gather_seconds:.6}s");
        }
        Ok((potential, energy))
    }

    /// Retain force data from the last solved source, consuming FFTW plans
    /// rather than putting raw, non-cloneable plans into the SCF result.
    /// The caller must have solved for the converged density on this grid.
    pub fn into_gradient_context(
        self,
        grid: &NaoGrid,
    ) -> Result<super::fft_gradient::FftGradientContext> {
        ensure!(
            self.potential_ready,
            "FFT gradient needs a solved Hartree source"
        );
        ensure!(
            grid.len() == self.stencils.len(),
            "FFT gradient grid mismatch"
        );
        ensure!(self.size_boundary_margin > 1e-10,
            "FFT automatic mesh dimension is on a rounding boundary; a unique nuclear gradient is not guaranteed. Adjust padding consistently for energy and gradient and recheck displaced energies");
        let shape = self.solver.dimensions();
        let nodes = self.solver.nodes();
        let center = self.mesh_center;
        let spacing = self.spacing;
        let half_length = 0.5 * self.original_dimension as f64 * spacing;
        let assignment = self.assignment;
        eprintln!(
            "NAO FFT gradient mesh: original {}^3, center {:?} bohr, spacing {:.6} bohr, origin {:?}, assignment {:?}",
            self.original_dimension, center, spacing, self.origin, assignment
        );
        // Capture references separately: FFTW plan ownership is deliberately
        // not Send/Sync. Only immutable plain numerical slices cross workers.
        let fields: Vec<_> = self
            .stencils
            .par_iter()
            .zip(grid.points())
            .map(|(stencil, point)| {
                let mut value = 0.0;
                let mut gradient = [0.0; 3];
                if let Some(s) = stencil {
                    let derivatives: [[f64; 4]; 3] = std::array::from_fn(|a| {
                        let position = (point[a] - center[a] + half_length) / spacing;
                        assignment_derivatives(position - position.floor(), assignment)
                            .map(|v| v / spacing)
                    });
                    for x in 0..4 {
                        for y in 0..4 {
                            for z in 0..4 {
                                let v = nodes[((s.base[0] + x) * shape[1] + s.base[1] + y)
                                    * shape[2]
                                    + s.base[2]
                                    + z];
                                let w = [s.weights[0][x], s.weights[1][y], s.weights[2][z]];
                                value += w[0] * w[1] * w[2] * v;
                                gradient[0] += derivatives[0][x] * w[1] * w[2] * v;
                                gradient[1] += w[0] * derivatives[1][y] * w[2] * v;
                                gradient[2] += w[0] * w[1] * derivatives[2][z] * v;
                            }
                        }
                    }
                }
                (value, gradient, stencil.is_some())
            })
            .collect();
        Ok(super::fft_gradient::FftGradientContext::new(
            self.reference_atoms,
            self.reference_density,
            self.reference_potential,
            fields,
            grid,
            center,
            self.original_dimension,
            spacing,
            self.origin,
            assignment,
            self.gradient_cache_budget_bytes,
        ))
    }

    pub fn build(
        &mut self,
        basis: &NaoBasis,
        grid: &NaoGrid,
        cache: &GridAoCache,
        density: ArrayView2<'_, f64>,
        occupied: Option<ArrayView2<'_, f64>>,
    ) -> Result<(Array2<f64>, f64)> {
        ensure!(
            grid.len() == self.stencils.len(),
            "FFT Hartree grid mismatch"
        );
        let profile = std::env::var_os("BEHEMOTH_NAO_PROFILE").is_some();
        let start = profile.then(std::time::Instant::now);
        let mut rho = vec![0.0; grid.len()];
        for (batch_index, batch) in grid.batches().iter().enumerate() {
            let values = cache.batch(batch_index);
            let out = &mut rho[batch.start..batch.end];
            match occupied {
                Some(c) => occupied_density(values, c, out),
                None => out.copy_from_slice(&batch_density(values, density, false).density),
            }
        }
        let density_seconds = start.map_or(0.0, |s| s.elapsed().as_secs_f64());
        let (potential, energy) = self.potential(grid, &rho)?;
        let start = profile.then(std::time::Instant::now);
        let mut matrix = Array2::zeros((basis.orbital_count(), basis.orbital_count()));
        for (bi, batch) in grid.batches().iter().enumerate() {
            let values = cache.batch(bi);
            let active = values.orbital_count();
            if active == 0 {
                continue;
            }
            let weights: Vec<_> = (batch.start..batch.end)
                .map(|g| grid.weights()[g] * potential[g])
                .collect();
            let block = hartree_matrix_block(values, &weights)?;
            for a in 0..active {
                for b in 0..=a {
                    let i = values.active_orbitals[a];
                    let j = values.active_orbitals[b];
                    let v = 0.5 * (block[(a, b)] + block[(b, a)]);
                    matrix[(i, j)] += v;
                    if i != j {
                        matrix[(j, i)] += v;
                    }
                }
            }
        }
        let matrix_seconds = start.map_or(0.0, |s| s.elapsed().as_secs_f64());
        if profile {
            eprintln!("NAO FFT Hartree assembly: density {density_seconds:.6}s matrix {matrix_seconds:.6}s");
        }
        Ok((matrix, energy))
    }
}

/// J_batch = phi diag(w*v) phi^T. For nonnegative weights use A*A^T with
/// A=phi*sqrt(w*v), evaluating only one triangle with the existing SYRK helper.
/// Signed quadratures or negative interpolated potentials use the original
/// general product: never take sqrt of a negative weight or discard its sign.
fn hartree_matrix_block(values: &BatchValues, weights: &[f64]) -> Result<Array2<f64>> {
    let active = values.orbital_count();
    let points = values.point_count;
    ensure!(
        weights.len() == points,
        "FFT matrix weight dimension mismatch"
    );
    if active == 0 || points == 0 {
        return Ok(Array2::zeros((active, active)));
    }
    let phi = ArrayView2::from_shape((active, points), values.values.as_slice())?;
    let symmetric = weights.iter().all(|&w| w.is_finite() && w >= 0.0);
    let scales: Vec<_> = weights
        .iter()
        .map(|&w| if symmetric { w.sqrt() } else { w })
        .collect();
    // phi and its copy are standard row-major, as required by the SYRK helper.
    let mut weighted = phi.to_owned();
    for mut row in weighted.rows_mut() {
        for (value, &scale) in row.iter_mut().zip(&scales) {
            *value *= scale;
        }
    }
    if symmetric {
        let mut block = Array2::zeros((active, active));
        symmetric_rank_k_update(&weighted, 1.0, &mut block)?;
        Ok(block)
    } else {
        Ok(weighted.dot(&phi.t()))
    }
}

/// The Hartree source needs rho only: rho = 2 sum_i (C_occ^T phi)_i^2.
/// Do not form D*phi with a second matrix product: that intermediate is useful
/// for GGA/forces, but unused here. Keep their existing density API unchanged.
fn occupied_density(values: &BatchValues, occupied: ArrayView2<'_, f64>, rho: &mut [f64]) {
    let active = values.orbital_count();
    let points = values.point_count;
    let nocc = occupied.ncols();
    assert_eq!(rho.len(), points);
    assert!(values.active_orbitals.iter().all(|&i| i < occupied.nrows()));
    rho.fill(0.0);
    if active == 0 || points == 0 || nocc == 0 {
        return;
    }
    let mut coefficients = vec![0.0; nocc * active];
    for i in 0..nocc {
        for (local, &global) in values.active_orbitals.iter().enumerate() {
            coefficients[i * active + local] = occupied[(global, i)];
        }
    }
    let mut psi = vec![0.0; nocc * points];
    row_major_matrix_product(
        nocc,
        active,
        points,
        &coefficients,
        &values.values,
        &mut psi,
    );
    for orbital in psi.chunks_exact(points) {
        for (out, &value) in rho.iter_mut().zip(orbital) {
            *out += 2.0 * value * value;
        }
    }
}

fn dimension_boundary_margin(minimum_dimension: f64, dimension: usize) -> f64 {
    let previous = (8..dimension).rev().find(|&n| fast_size(n)).unwrap_or(0);
    (minimum_dimension - dimension as f64)
        .abs()
        .min((minimum_dimension - previous as f64).abs())
}

fn fast_size(mut n: usize) -> bool {
    if n < 8 {
        return false;
    }
    for factor in [2, 3, 5] {
        while n % factor == 0 {
            n /= factor;
        }
    }
    n == 1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrals::nao_engine::{
        eval::DerivativeOrder,
        grid::molecular_grid::NaoGridOptions,
        numerical_gaussian::{species_from_gaussian_shells, GaussianShellSpec, TabulationOptions},
    };

    #[test]
    fn fft_factorized_stencil_matches_direct_tensor_and_transpose() {
        let shape = [11, 9, 8];
        let plane = shape[1] * shape[2];
        let nodes: Vec<_> = (0..shape[0] * plane)
            .map(|i| (0.19 * i as f64).sin() - 0.3)
            .collect();
        for base in [[0, 0, 0], [3, 2, 1], [7, 5, 4]] {
            for weights in [
                [[0.0, 1.0, 0.0, 0.0]; 3],
                [
                    hermite_weights(0.13),
                    hermite_weights(0.57),
                    hermite_weights(0.91),
                ],
                [
                    [-0.1, 0.6, 0.7, -0.2],
                    [0.2, -0.3, 0.4, 0.5],
                    [0.3, 0.1, -0.9, 1.2],
                ],
            ] {
                let s = Stencil { base, weights };
                let mut direct_value = 0.0;
                s.visit(shape, |i, w| direct_value += w * nodes[i]);
                let gathered = s.gather(shape, &nodes);
                assert!((gathered - direct_value).abs() < 2e-13);
                for charge in [-1.37, 0.0, 2.71] {
                    let mut direct = vec![0.0; nodes.len()];
                    s.visit(shape, |i, w| direct[i] += w * charge);
                    for slab_planes in [1, 3, 8, 11] {
                        let mut factored = vec![0.0; nodes.len()];
                        for (bin, slab) in factored.chunks_mut(slab_planes * plane).enumerate() {
                            let first = bin * slab_planes;
                            s.deposit(shape, first, first + slab.len() / plane, slab, charge);
                        }
                        assert!(direct
                            .iter()
                            .zip(&factored)
                            .all(|(a, b)| (a - b).abs() < 2e-13));
                        let adjoint: f64 = nodes.iter().zip(&factored).map(|(v, q)| v * q).sum();
                        assert!((adjoint - charge * gathered).abs() < 2e-13);
                    }
                }
            }
        }
    }

    #[test]
    fn fft_gradient_rejects_automatic_mesh_size_boundaries() {
        let species = species_from_gaussian_shells(
            1,
            "mesh-boundary-oracle",
            &[GaussianShellSpec {
                angular_momentum: 0,
                exponents: vec![1.0],
                coefficients: vec![1.0],
            }],
            &TabulationOptions::default(),
        )
        .unwrap();
        let centers = [[-0.7, 0.0, 0.0], [0.7, 0.0, 0.0]];
        let basis = NaoBasis::new(&centers, &[species.clone(), species]).unwrap();
        let grid = NaoGrid::build(
            &centers,
            &[1, 1],
            &NaoGridOptions {
                radial_shells: 16,
                angular_exactness: 5,
                ..Default::default()
            }
            .covering(basis.shells().iter().map(|s| s.r_cut())),
        )
        .unwrap();
        let support = basis
            .shells()
            .iter()
            .map(|s| s.r_cut() + 0.7)
            .fold(0.0, f64::max);
        let minimum = 4.0 * (support + 2.0);
        let mut target = minimum.ceil() as usize;
        while !fast_size(target) {
            target += 1;
        }
        let padding = target as f64 / minimum;
        let run = |padding| {
            let mut fft = FftHartree::new(
                &basis,
                &grid,
                &[(centers[0], 1.0), (centers[1], 1.0)],
                &AtomicOccupations(vec![1.0, 1.0]),
                FftHartreeOptions {
                    spacing: 1.0,
                    padding,
                    max_memory_mb: 128,
                    ..Default::default()
                },
            )
            .unwrap();
            let n = fft.original_dimension;
            fft.potential(&grid, &vec![0.0; grid.len()]).unwrap();
            (n, fft.into_gradient_context(&grid))
        };
        let boundary = run(padding);
        assert!(boundary.1.is_err());
        let below = run(padding * (1.0 - 1e-6));
        let above = run(padding * (1.0 + 1e-6));
        assert!(
            below.0 < above.0,
            "the perturbed energy must change the original FFT size"
        );
        assert!(below.1.is_ok() && above.1.is_ok());
    }

    #[test]
    fn fft_cubic_weight_derivatives_are_exact_within_a_cell() {
        let weights = |t: f64| {
            [
                -t * (t - 1.0) * (t - 2.0) / 6.0,
                (t + 1.0) * (t - 1.0) * (t - 2.0) / 2.0,
                -(t + 1.0) * t * (t - 2.0) / 2.0,
                (t + 1.0) * t * (t - 1.0) / 6.0,
            ]
        };
        for t in [0.0, 0.17, 0.43, 0.99, 1.0] {
            let d = cubic_weight_derivatives(t);
            assert!(d.iter().sum::<f64>().abs() < 1e-15);
            assert!((weights(t).iter().sum::<f64>() - 1.0).abs() < 1e-15);
            for i in 0..4 {
                let fd = (weights(t + 1e-6)[i] - weights(t - 1e-6)[i]) / 2e-6;
                assert!((d[i] - fd).abs() < 2e-10);
            }
        }
        // An arbitrary node field is C0 but not C1 when the stencil shifts.
        let left: f64 = cubic_weight_derivatives(1.0)
            .iter()
            .zip([1.0, 4.0, 2.0, 8.0])
            .map(|(d, v)| d * v)
            .sum();
        let right: f64 = cubic_weight_derivatives(0.0)
            .iter()
            .zip([4.0, 2.0, 8.0, -3.0])
            .map(|(d, v)| d * v)
            .sum();
        assert!((left - right).abs() > 0.1);
    }

    #[test]
    fn fft_hermite_assignment_has_continuous_first_derivatives() {
        for t in [0.0, 0.17, 0.43, 0.99, 1.0] {
            let d = assignment_derivatives(t, FftAssignment::Hermite);
            assert!(d.iter().sum::<f64>().abs() < 2e-15);
            assert!((hermite_weights(t).iter().sum::<f64>() - 1.0).abs() < 1e-15);
            for i in 0..4 {
                let fd = (hermite_weights(t + 1e-6)[i] - hermite_weights(t - 1e-6)[i]) / 2e-6;
                assert!((d[i] - fd).abs() < 4e-10);
            }
        }
        let left = assignment_derivatives(1.0, FftAssignment::Hermite);
        let right = assignment_derivatives(0.0, FftAssignment::Hermite);
        assert_eq!(left[0], 0.0);
        assert_eq!(right[3], 0.0);
        assert_eq!(&left[1..], &right[..3]);
        assert_eq!(&hermite_weights(1.0)[1..], &hermite_weights(0.0)[..3]);
    }

    #[test]
    fn fft_fixed_density_nuclear_gradient_matches_displaced_energy() {
        for origin in [FftMeshOrigin::BoundingBox, FftMeshOrigin::Centroid] {
            for assignment in [FftAssignment::Lagrange, FftAssignment::Hermite] {
                fixed_density_nuclear_gradient_oracle(origin, assignment);
            }
        }
    }

    fn fixed_density_nuclear_gradient_oracle(origin: FftMeshOrigin, assignment: FftAssignment) {
        use crate::integrals::nao_engine::NaoTolerances;
        let species = species_from_gaussian_shells(
            1,
            "fft-force-oracle",
            &[
                GaussianShellSpec {
                    angular_momentum: 0,
                    exponents: vec![1.0],
                    coefficients: vec![1.0],
                },
                GaussianShellSpec {
                    angular_momentum: 1,
                    exponents: vec![0.7],
                    coefficients: vec![1.0],
                },
            ],
            &TabulationOptions::default(),
        )
        .unwrap();
        let centers = [
            [0.137, -0.243, 0.369],
            [1.211, 0.597, -0.443],
            [-0.763, 1.309, 0.881],
        ];
        let c = Array2::from_shape_fn((12, 2), |(i, j)| 0.29 * (0.37 * (2 * i + j) as f64).cos());
        let density = 2.0 * c.dot(&c.t());
        let run = |centers: &[[f64; 3]], compact: bool, gradient: bool| {
            let basis = NaoBasis::new(
                centers,
                &[species.clone(), species.clone(), species.clone()],
            )
            .unwrap();
            let grid = NaoGrid::build(
                centers,
                &[1, 1, 1],
                &NaoGridOptions {
                    radial_shells: 32,
                    angular_exactness: 11,
                    batch_size: 32,
                    ..Default::default()
                }
                .covering(basis.shells().iter().map(|s| s.r_cut())),
            )
            .unwrap();
            let cache = GridAoCache::build(&basis, &grid, 0.0, DerivativeOrder::Gradient);
            let nuclei: Vec<_> = centers.iter().map(|&c| (c, 1.0)).collect();
            let occ = AtomicOccupations([0.8, 0.05, 0.05, 0.05].repeat(3));
            let mut fft = FftHartree::new_with_compaction(
                &basis,
                &grid,
                &nuclei,
                &occ,
                FftHartreeOptions {
                    spacing: 0.8,
                    padding: 1.05,
                    max_memory_mb: 256,
                    origin,
                    assignment,
                },
                compact,
            )
            .unwrap();
            let n = fft.original_dimension;
            let (_, energy) = fft
                .build(&basis, &grid, &cache, density.view(), None)
                .unwrap();
            let derivative = gradient.then(|| {
                fft.into_gradient_context(&grid)
                    .unwrap()
                    .gradient(
                        &basis,
                        &grid,
                        centers,
                        density.view(),
                        &NaoTolerances {
                            orbital_value: 0.0,
                            ..Default::default()
                        },
                    )
                    .unwrap()
            });
            (energy, derivative, n)
        };
        let (energy, derivative, n) = run(&centers, true, true);
        let derivative = derivative.unwrap();
        let (full_e, full_g, full_n) = run(&centers, false, true);
        assert_eq!(n, full_n);
        assert!((energy - full_e).abs() < 3e-11);
        assert!(derivative
            .iter()
            .zip(full_g.unwrap().iter())
            .all(|(a, b)| (a - b).abs() < 5e-11));
        for a in 0..3 {
            assert!(derivative.column(a).sum().abs() < 3e-11);
        }
        for step in [1e-4, 1e-5] {
            let mut maximum = 0.0_f64;
            for atom in 0..3 {
                for axis in 0..3 {
                    let mut plus = centers;
                    let mut minus = centers;
                    plus[atom][axis] += step;
                    minus[atom][axis] -= step;
                    let ep = run(&plus, true, false);
                    let em = run(&minus, true, false);
                    assert_eq!(
                        (ep.2, em.2),
                        (n, n),
                        "FD crossed an original-mesh-size boundary"
                    );
                    let fd = (ep.0 - em.0) / (2.0 * step);
                    maximum = maximum.max((fd - derivative[(atom, axis)]).abs());
                    assert!(
                        (fd - derivative[(atom, axis)]).abs() < 1e-7,
                        "step={step} atom={atom} axis={axis}: FD={fd:.12e}, gradient={:.12e}",
                        derivative[(atom, axis)]
                    );
                }
            }
            eprintln!(
                "FFT fixed-D nuclear gradient ({origin:?}, {assignment:?}): step {step:.1e}, max error {maximum:.6e} Eh/bohr"
            );
        }
        for threads in [1, 4, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let (e, g, _) = pool.install(|| run(&centers, true, true));
            assert!((e - energy).abs() < 3e-11);
            assert!(derivative
                .iter()
                .zip(g.unwrap().iter())
                .all(|(a, b)| (a - b).abs() < 5e-11));
        }
        let shifted: Vec<_> = centers
            .iter()
            .map(|c| [c[0] + 0.213, c[1] - 0.157, c[2] + 0.321])
            .collect();
        assert!((run(&shifted, true, false).0 - energy).abs() < 3e-11);
    }
    #[test]
    fn fft_shared_gga_matches_separate_matrix_and_energy_derivative() {
        shared_gga_oracle();
    }

    #[test]
    fn fft_hermite_fock_is_the_energy_derivative_and_cell_boundary_forces_are_allowed() {
        shared_gga_oracle_with_assignment(FftAssignment::Hermite);
    }

    #[test]
    fn fft_rayon_one_four_eight_threads_agree() {
        let mut reference: Option<Vec<f64>> = None;
        for threads in [1, 4, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            // Construct/execute/drop each FFT solver inside its pool. Plans
            // and their raw buffers never cross threads through unsafe Send.
            let actual = pool.install(shared_gga_oracle);
            if let Some(expected) = &reference {
                assert_eq!(actual.len(), expected.len());
                for (&a, &b) in actual.iter().zip(expected) {
                    assert!(
                        (a - b).abs() < 3e-11 * b.abs().max(1.0),
                        "{threads} threads: {a} vs {b}"
                    );
                }
            } else {
                reference = Some(actual);
            }
        }
    }

    fn shared_gga_oracle() -> Vec<f64> {
        shared_gga_oracle_with_assignment(FftAssignment::Lagrange)
    }

    fn shared_gga_oracle_with_assignment(assignment: FftAssignment) -> Vec<f64> {
        use crate::correlation::dft::functionals::{Pbe, Svwn5};
        use crate::integrals::nao_engine::tolerances::NaoTolerances;
        use crate::integrals::nao_engine::xc::{GgaModel, LdaModel, NaoXcModel};
        let species = species_from_gaussian_shells(
            1,
            "shared-fft-oracle",
            &[
                GaussianShellSpec {
                    angular_momentum: 0,
                    exponents: vec![1.0],
                    coefficients: vec![1.0],
                },
                GaussianShellSpec {
                    angular_momentum: 1,
                    exponents: vec![0.7],
                    coefficients: vec![1.0],
                },
            ],
            &TabulationOptions::default(),
        )
        .unwrap();
        let centers = [[0.0, 0.0, -0.7], [0.0, 0.0, 0.7]];
        let basis = NaoBasis::new(&centers, &[species.clone(), species]).unwrap();
        let grid = NaoGrid::build(
            &centers,
            &[1, 1],
            &NaoGridOptions {
                radial_shells: 48,
                angular_exactness: 17,
                batch_size: 16,
                ..Default::default()
            }
            .covering(basis.shells().iter().map(|s| s.r_cut())),
        )
        .unwrap();
        let cache = GridAoCache::build(&basis, &grid, 0.0, DerivativeOrder::Gradient);
        let parallel_cache =
            GridAoCache::build_parallel(&basis, &grid, 0.0, DerivativeOrder::Gradient);
        for bi in 0..cache.batch_count() {
            let a = cache.batch(bi);
            let b = parallel_cache.batch(bi);
            assert_eq!(a.active_orbitals, b.active_orbitals);
            assert_eq!(a.values, b.values);
            assert_eq!(a.gradient_x, b.gradient_x);
            assert_eq!(a.gradient_y, b.gradient_y);
            assert_eq!(a.gradient_z, b.gradient_z);
        }
        let nuclei = [(centers[0], 1.0), (centers[1], 1.0)];
        let tol = NaoTolerances::default();
        let serial_stv = crate::integrals::nao_engine::one_electron::one_electron_matrices_cached(
            &basis,
            &grid,
            &nuclei,
            &tol,
            Some(&cache),
        )
        .unwrap();
        let parallel_stv =
            crate::integrals::nao_engine::one_electron::one_electron_matrices_cached_parallel(
                &basis,
                &grid,
                &nuclei,
                &tol,
                &parallel_cache,
            )
            .unwrap();
        for (a, b) in [
            (&serial_stv.0, &parallel_stv.0),
            (&serial_stv.1, &parallel_stv.1),
            (&serial_stv.2, &parallel_stv.2),
        ] {
            assert!(a.max_abs_difference(b) < 2e-12);
        }
        let mut snapshot = parallel_stv.0.to_dense();
        snapshot.extend(parallel_stv.1.to_dense());
        snapshot.extend(parallel_stv.2.to_dense());
        let mut hartree = FftHartree::new(
            &basis,
            &grid,
            &[(centers[0], 1.0), (centers[1], 1.0)],
            &AtomicOccupations(vec![0.8, 0.05, 0.05, 0.05, 0.8, 0.05, 0.05, 0.05]),
            FftHartreeOptions {
                spacing: 0.8,
                padding: 1.05,
                max_memory_mb: 256,
                assignment,
                ..Default::default()
            },
        )
        .unwrap();
        let c = Array2::from_shape_fn((8, 2), |(i, j)| 0.25 * (0.37 * (2 * i + j) as f64).cos());
        let mut full_hartree = FftHartree::new_with_compaction(
            &basis,
            &grid,
            &[(centers[0], 1.0), (centers[1], 1.0)],
            &AtomicOccupations(vec![0.8, 0.05, 0.05, 0.05, 0.8, 0.05, 0.05, 0.05]),
            FftHartreeOptions {
                spacing: 0.8,
                padding: 1.05,
                max_memory_mb: 256,
                assignment,
                ..Default::default()
            },
            false,
        )
        .unwrap();
        assert!(
            hartree.solver.dimensions().iter().product::<usize>()
                < full_hartree.solver.dimensions().iter().product::<usize>()
        );
        let density = 2.0 * c.dot(&c.t());
        let model = GgaModel::pure(Pbe::default());
        let tolerances = NaoTolerances::default();
        for occupied in [None, Some(c.view())] {
            let (j, eh) = hartree
                .build(&basis, &grid, &cache, density.view(), occupied)
                .unwrap();
            let (full_j, full_eh) = full_hartree
                .build(&basis, &grid, &cache, density.view(), occupied)
                .unwrap();
            assert!((eh - full_eh).abs() < 2e-11);
            for (&compact, &full) in j.iter().zip(full_j.iter()) {
                assert!((compact - full).abs() < 2e-11);
            }
            let xc = model
                .evaluate_cached(
                    &basis,
                    &grid,
                    density.view(),
                    occupied,
                    &tolerances,
                    Some(&cache),
                )
                .unwrap();
            let mut calls = 0;
            let combined = model
                .evaluate_with_local_potential_cached(
                    &basis,
                    &grid,
                    density.view(),
                    occupied,
                    &tolerances,
                    &cache,
                    &mut |rho| {
                        calls += 1;
                        hartree.potential(&grid, rho)
                    },
                )
                .unwrap()
                .unwrap();
            assert_eq!(calls, 1);
            snapshot.extend([
                combined.local_energy,
                combined.xc_energy,
                combined.integrated_electrons,
            ]);
            snapshot.extend(combined.matrix.iter().copied());
            assert!((combined.local_energy - eh).abs() < 2e-11);
            assert!((combined.xc_energy - xc.energy).abs() < 2e-13);
            assert!((combined.integrated_electrons - xc.integrated_electrons).abs() < 2e-13);
            for ((&actual, &a), &b) in combined.matrix.iter().zip(j.iter()).zip(xc.matrix.iter()) {
                assert!(
                    (actual - a - b).abs() < 2e-11,
                    "combined {actual} vs J {a} + XC {b}"
                );
            }
            let direction =
                Array2::from_shape_fn((8, 8), |(i, j)| 0.01 * ((i + j + 1) as f64).sin());
            let step = 1e-5;
            let mut energies = Vec::new();
            for sign in [-1.0, 1.0] {
                let d = &density + &(sign * step * &direction);
                let out = model
                    .evaluate_with_local_potential_cached(
                        &basis,
                        &grid,
                        d.view(),
                        None,
                        &tolerances,
                        &cache,
                        &mut |rho| hartree.potential(&grid, rho),
                    )
                    .unwrap()
                    .unwrap();
                energies.push(out.local_energy + out.xc_energy);
            }
            let fd = (energies[1] - energies[0]) / (2.0 * step);
            let exact: f64 = combined
                .matrix
                .iter()
                .zip(direction.iter())
                .map(|(v, d)| v * d)
                .sum();
            assert!(
                (fd - exact).abs() < 2e-8,
                "finite difference {fd} vs matrix derivative {exact}"
            );
        }
        let lda = LdaModel {
            functional: Svwn5::default(),
        };
        assert!(lda
            .evaluate_with_local_potential_cached(
                &basis,
                &grid,
                density.view(),
                None,
                &tolerances,
                &cache,
                &mut |_| panic!("unsupported family invoked provider")
            )
            .unwrap()
            .is_none());
        assert!(model
            .evaluate_with_local_potential_cached(
                &basis,
                &grid,
                density.view(),
                None,
                &tolerances,
                &cache,
                &mut |_| anyhow::bail!("provider failed")
            )
            .is_err());
        // Aligned H2 puts active molecular points exactly on cell faces.
        // Legacy Lagrange must refuse a possibly nonunique gradient; C1
        // Hermite remains valid, without changing the energy-only default.
        hartree
            .build(&basis, &grid, &cache, density.view(), None)
            .unwrap();
        let force = hartree.into_gradient_context(&grid).unwrap().gradient(
            &basis,
            &grid,
            &centers,
            density.view(),
            &tolerances,
        );
        assert_eq!(force.is_ok(), assignment == FftAssignment::Hermite);
        if let Ok(force) = force {
            snapshot.extend(force.iter().copied());
        }
        snapshot
    }
    #[test]
    fn fft_symmetric_and_signed_matrix_blocks_match_direct_quadrature() {
        let values = BatchValues {
            point_count: 5,
            active_orbitals: vec![0, 2, 5],
            values: (0..15).map(|i| (0.43 * i as f64).sin()).collect(),
            ..Default::default()
        };
        for weights in [
            [0.1, 0.0, 1.3, 2.0, 0.01],
            [-0.1, 0.0, 1.3, -2.0, 0.01],
            [-0.1, 0.0, -1.3, -2.0, -0.01],
            [0.0; 5],
        ] {
            let block = hartree_matrix_block(&values, &weights).unwrap();
            for a in 0..3 {
                for b in 0..3 {
                    let reference: f64 = (0..5)
                        .map(|g| weights[g] * values.column(a)[g] * values.column(b)[g])
                        .sum();
                    assert!((block[(a, b)] - reference).abs() < 2e-13 * reference.abs().max(1.0));
                }
            }
        }
        let empty = BatchValues::default();
        assert_eq!(hartree_matrix_block(&empty, &[]).unwrap().dim(), (0, 0));
    }

    #[test]
    fn fft_occupied_density_matches_matrix_for_screened_and_empty_batches() {
        for (points, active, nocc) in [
            (11, vec![0, 2, 5], 3),
            (0, vec![0, 2, 5], 3),
            (7, vec![], 3),
            (7, vec![1, 4], 0),
        ] {
            let values = BatchValues {
                point_count: points,
                values: (0..active.len() * points)
                    .map(|i| (0.73 * i as f64).cos())
                    .collect(),
                active_orbitals: active,
                ..Default::default()
            };
            let coefficients =
                Array2::from_shape_fn((6, 6), |(i, j)| (0.37 * (i * 6 + j) as f64).sin());
            // Non-contiguous occupied view, as well as a screened AO list.
            let occupied = coefficients.slice(ndarray::s![.., ..2*nocc;2]);
            let density = 2.0 * occupied.dot(&occupied.t());
            let reference = batch_density(&values, density.view(), false);
            let mut rho = vec![f64::NAN; points];
            occupied_density(&values, occupied, &mut rho);
            for (&actual, &expected) in rho.iter().zip(&reference.density) {
                assert!((actual - expected).abs() < 2e-13 * expected.abs().max(1.0));
            }
        }
    }

    #[test]
    fn fft_hartree_matrix_is_the_energy_derivative() {
        let species = species_from_gaussian_shells(
            1,
            "fft-oracle",
            &[GaussianShellSpec {
                angular_momentum: 0,
                exponents: vec![1.0],
                coefficients: vec![1.0],
            }],
            &TabulationOptions::default(),
        )
        .unwrap();
        let basis = NaoBasis::new(&[[0.0; 3]], &[species]).unwrap();
        let grid = NaoGrid::build(
            &[[0.0; 3]],
            &[1],
            &NaoGridOptions {
                radial_shells: 40,
                angular_exactness: 11,
                ..Default::default()
            }
            .covering([basis.shells()[0].r_cut()]),
        )
        .unwrap();
        let cache = GridAoCache::build(&basis, &grid, 0.0, DerivativeOrder::Value);
        let mut hartree = FftHartree::new(
            &basis,
            &grid,
            &[([0.0; 3], 1.0)],
            &AtomicOccupations(vec![1.0]),
            FftHartreeOptions {
                spacing: 0.6,
                padding: 1.05,
                max_memory_mb: 256,
                ..Default::default()
            },
        )
        .unwrap();
        let density = Array2::from_elem((1, 1), 1.7);
        let (j, energy) = hartree
            .build(&basis, &grid, &cache, density.view(), None)
            .unwrap();
        let occupied = Array2::from_elem((1, 1), 0.85_f64.sqrt());
        let (occupied_j, occupied_energy) = hartree
            .build(&basis, &grid, &cache, density.view(), Some(occupied.view()))
            .unwrap();
        assert!((occupied_energy - energy).abs() < 1e-11);
        assert!((occupied_j[(0, 0)] - j[(0, 0)]).abs() < 1e-11);
        let step = 1e-5;
        let plus = &density + step;
        let minus = &density - step;
        let (_, ep) = hartree
            .build(&basis, &grid, &cache, plus.view(), None)
            .unwrap();
        let (_, em) = hartree
            .build(&basis, &grid, &cache, minus.view(), None)
            .unwrap();
        let fd = (ep - em) / (2.0 * step);
        assert!(
            (fd - j[(0, 0)]).abs() < 1e-8,
            "finite difference {fd}, J {}",
            j[(0, 0)]
        );
    }
}
