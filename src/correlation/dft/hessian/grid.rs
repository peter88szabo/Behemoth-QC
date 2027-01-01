//! Blocked XC integration for stationary KS Hessians. Only AO spatial
//! derivatives on the current grid block are resident. In particular
//! there is no (3N)² × AO² derivative tensor or 3N separate SCF runs.
//!
//! The derivative of the projected potential with respect to the orbital
//! rotations is 2w ∑ W Zᵀ f Z. For small response spaces, form this once
//! with a matrix product per block. For large ones the Krylov solver
//! applies the same contraction in factored order.

use super::super::{
    partition::BeckeHessianScratch, BeckePartition, MolecularGrid, PreparedAoBasis, RksOptions,
};
use super::{
    functional::{Functional, Local},
    nonlocal::Nonlocal,
    point::{metric_blocks, Block, Nuclear},
};
use crate::hamiltonian::hartree_fock::hessian::{
    ks::{OrbitalAction, OrbitalKernel, XcBlocks, XcDerivatives},
    Reference,
};
use crate::molecule::Molecule;
use crate::numeric::{blas_threads::SingleThreadedBlas, tensor_contractions::row_major_gemm};
use anyhow::{ensure, Result};
use ndarray::Array2;
use rayon::prelude::*;
use std::ops::Range;

/// The same quadrature and basis used in the converged calculation. Grid
/// topology, including small-weight exclusions, is held fixed locally.
pub(super) struct Grid {
    basis: PreparedAoBasis,
    centers: Vec<usize>,
    partition: BeckePartition,
    grid: MolecularGrid,
    functional: Functional,
    nonlocal: Option<Nonlocal>,
    expected_xc: f64,
    workers: usize,
    block: usize,
    // Used by the operator-equivalence tests with the same SCF orbitals.
    #[cfg(test)]
    pub force_direct: bool,
}

/// One worker's accumulated contributions. Partial sums are combined in
/// order of the point ranges to avoid scheduling-dependent reductions.
struct Partial {
    energy: f64,
    nuclear: Nuclear,
    orbital: Option<Array2<f64>>,
}

impl Grid {
    /// Build atom ownership consistently for the orbitals and the Becke
    /// weights. Ghost basis centres keep their parent element's grid radius.
    pub fn new(
        mol: &Molecule,
        options: &RksOptions,
        grid: MolecularGrid,
        functional: Functional,
        expected_xc: f64,
        nonlocal: Option<Nonlocal>,
    ) -> Result<Self> {
        let basis = PreparedAoBasis::new(mol, options.basis_representation)?;
        let centers = basis.ao_atom_indices();
        let (coords, charges): (Vec<_>, Vec<_>) =
            mol.atom.iter().map(|a| (a.coord, a.grid_charge())).unzip();
        let partition = BeckePartition::new(&coords, &charges, options.grid.radius_adjustment)?;
        ensure!(
            !grid.is_empty() && expected_xc.is_finite(),
            "missing or invalid SCF grid for the KS Hessian"
        );
        Ok(Self {
            basis,
            centers,
            partition,
            grid,
            functional,
            nonlocal,
            expected_xc,
            workers: 1,
            block: 64,
            #[cfg(test)]
            force_direct: false,
        })
    }

    /// The grid and prepared basis coexist with the molecular derivatives.
    /// Include them in the reference storage before the integral preflight.
    pub fn storage(&self) -> Result<usize> {
        Ok(self
            .grid
            .storage_bytes()?
            .saturating_add(self.nonlocal.as_ref().map_or(0, Nonlocal::storage))
            .saturating_add(self.centers.len().saturating_mul(2048))
            .saturating_add(
                self.partition
                    .atom_count()
                    .saturating_pow(2)
                    .saturating_mul(16),
            ))
    }

    /// Choose block length, workers, and dense or streamed orbital products
    /// jointly. Reserve the (occupied,occupied) metric projections once.
    /// Nuclear scratch includes Becke pairs, MO jets and Cartesian kernels.
    fn plan(&mut self, r: &Reference, q: usize, available: usize) -> Result<(bool, usize)> {
        let d = (r.spins.len() * self.functional.stride()) as u128;
        let n = r.nao() as u128;
        let m = r.nrot as u128;
        let q = q as u128;
        let cap = available as u128;
        let metric = 8 * q * r.spins.iter().map(|s| (s.occ as u128).pow(2)).sum::<u128>();
        let fixed = 8 * (20 * q * q + 24 * q * n + 90 * q + 2 * q * m + 4 * n * n + 1024);
        let workers = rayon::current_num_threads().min(self.grid.len()).max(1);
        let allow_dense = m <= 1800 && 8 * m * m <= cap / 5;
        #[cfg(test)]
        let allow_dense = allow_dense && !self.force_direct;
        for dense in [true, false] {
            if dense && !allow_dense {
                continue;
            }
            // VV10 and semilocal integration share an orbital block and
            // one memory cap. A streamed solve revisits the VV10 points.
            let nlc = self
                .nonlocal
                .as_ref()
                .map_or(0, |nl| nl.workspace(r, q, dense));
            for block in [64usize, 32, 8, 1] {
                let per_point = 8 * (42 * n + 512 + if dense { 2 * d * m } else { 0 });
                let per_worker =
                    fixed + per_point * block as u128 + if dense { 8 * m * m } else { 8 * d * m };
                let max = cap.saturating_sub(metric + nlc) / per_worker;
                if max == 0 {
                    continue;
                }
                self.block = block;
                self.workers = workers.min(max as usize);
                let retained = if dense {
                    8 * m * m
                } else {
                    per_worker * self.workers as u128 + nlc
                };
                return Ok((dense, retained as usize));
            }
        }
        anyhow::bail!(
            "insufficient workspace for even one KS Hessian grid block ({} bytes available)",
            available
        )
    }

    /// Use contiguous, non-overlapping point ranges to share work without
    /// synchronization while forming each partial integral.
    fn range(&self, worker: usize) -> Range<usize> {
        self.grid.len() * worker / self.workers..self.grid.len() * (worker + 1) / self.workers
    }

    /// Integrate one range. The first- and second-order weight factors
    /// multiply the original radial-angular weight, never a division by
    /// the potentially vanishing final Becke fraction.
    fn partial(
        &self,
        r: &Reference,
        metric: &[Vec<Array2<f64>>],
        dense: bool,
        range: Range<usize>,
    ) -> Result<Partial> {
        let mut scratch = BeckeHessianScratch::new(self.partition.atom_count());
        let mut nuclear = Nuclear::new(r, 3 * self.partition.atom_count());
        let mut energy = 0.;
        let stride = self.functional.stride();
        let d = stride * r.spins.len();
        let m = r.nrot;
        let mut orbital = dense.then(|| Array2::<f64>::zeros((m, m)));
        let mut z = vec![0.; if dense { self.block * d * m } else { 0 }];
        let mut kz = vec![0.; z.len()];
        for start in (range.start..range.end).step_by(self.block) {
            let end = (start + self.block).min(range.end);
            let batch = self.grid.batch(start..end);
            let ao = self.basis.spatial_derivatives(batch, stride > 1);
            let mo = Block::new(r, stride, &ao.planes);
            let local = self.functional.evaluate(&mo.z, r.spins.len())?;
            for (p, l) in local.iter().enumerate() {
                let owner = batch.owners[p];
                let base = self.grid.base_weights()[start + p];
                let weight = batch.weights[p];
                let fraction =
                    self.partition
                        .owner_weight_hessian(batch.point(p), owner, &mut scratch);
                ensure!(
                    (weight - base * fraction).abs() <= 5e-13 * (1. + base.abs()),
                    "SCF and differentiated Becke partition differ at point {}",
                    start + p
                );
                energy += weight * l.energy;
                nuclear.accumulate(
                    r,
                    stride,
                    &self.centers,
                    metric,
                    &mo,
                    &ao,
                    p,
                    owner,
                    base,
                    weight,
                    &scratch,
                    l,
                );
                if dense && m != 0 {
                    let rows = p * d * m..(p + 1) * d * m;
                    mo.transitions(r, stride, p, &mut z[rows.clone()]);
                    apply_local(
                        l,
                        d,
                        m,
                        &z[rows.clone()],
                        &mut kz[rows],
                        2. * r.weight() * weight,
                    );
                }
            }
            if let Some(matrix) = &mut orbital {
                row_major_gemm(
                    true,
                    false,
                    m,
                    m,
                    (end - start) * d,
                    1.,
                    &z,
                    m,
                    &kz,
                    m,
                    1.,
                    matrix.as_slice_mut().unwrap(),
                    m,
                );
            }
        }
        Ok(Partial {
            energy,
            nuclear,
            orbital,
        })
    }
}

/// For a dense orbital calculation, form the right factor 2w W f Z.
/// The two spin channels interact through all mixed kernel entries.
#[inline]
pub(super) fn apply_local(local: &Local, d: usize, m: usize, z: &[f64], out: &mut [f64], scale: f64) {
    out.fill(0.);
    for i in 0..d {
        let target = &mut out[i * m..(i + 1) * m];
        for j in 0..d {
            let value = scale * local.f[i][j];
            if value == 0. {
                continue;
            }
            for (dst, src) in target.iter_mut().zip(&z[j * m..(j + 1) * m]) {
                *dst += value * src;
            }
        }
    }
}

impl XcDerivatives for Grid {
    /// Assemble all perturbations in a single pass, then release the
    /// point grid unless a matrix-free solve needs to revisit it.
    fn assemble(
        mut self: Box<Self>,
        r: &Reference,
        sx: &[Array2<f64>],
        available: usize,
    ) -> Result<XcBlocks> {
        ensure!(
            r.nao() == self.centers.len() && sx.len() == 3 * self.partition.atom_count(),
            "inconsistent orbital and grid dimensions in KS Hessian"
        );
        let (dense, retained_bytes) = self.plan(r, sx.len(), available)?;
        let _guard = SingleThreadedBlas::acquire();
        let metric = metric_blocks(r, sx);
        let mut parts = (0..self.workers)
            .into_par_iter()
            .map(|worker| self.partial(r, &metric, dense, self.range(worker)))
            .collect::<Result<Vec<_>>>()?
            .into_iter();
        let mut total = parts.next().unwrap();
        for part in parts {
            total.energy += part.energy;
            total.nuclear.explicit += &part.nuclear.explicit;
            total.nuclear.metric += &part.nuclear.metric;
            total.nuclear.rhs += &part.nuclear.rhs;
            if let (Some(a), Some(b)) = (&mut total.orbital, part.orbital) {
                *a += &b;
            }
        }
        // The determinant check bounds the difference between the density
        // used for the last SCF potential and the final orbital projector.
        ensure!((total.energy-self.expected_xc).abs()<=2e-8*(1.+self.expected_xc.abs()),
            "SCF and Hessian XC energies differ ({:.12} vs {:.12} Eh), check the functional, grid and SCF convergence",
            self.expected_xc,total.energy);
        if let Some(nl) = &mut self.nonlocal {
            nl.assemble(
                r,
                &self.centers,
                &metric,
                &mut total.nuclear,
                total.orbital.as_mut(),
            )?;
        }
        let orbital = if let Some(matrix) = total.orbital {
            ensure!(
                matrix.iter().all(|v| v.is_finite()),
                "nonfinite KS orbital kernel"
            );
            OrbitalKernel::Dense(matrix)
        } else {
            OrbitalKernel::Direct(self)
        };
        Ok(XcBlocks {
            explicit: total.nuclear.explicit,
            metric: total.nuclear.metric,
            rhs: total.nuclear.rhs,
            orbital,
            retained_bytes,
        })
    }
}

impl OrbitalAction for Grid {
    /// Contract Zᵀ f (Z x) one point at a time. This branch requires only
    /// ordinary MO values and gradients. Its storage is linear in the
    /// number of orbital rotations and independent of the number of points
    /// apart from the coordinates and weights of the original quadrature.
    fn apply(&self, r: &Reference, x: &[f64], out: &mut [f64]) -> Result<()> {
        let _guard = SingleThreadedBlas::acquire();
        let m = r.nrot;
        let stride = self.functional.stride();
        let d = stride * r.spins.len();
        let sums = (0..self.workers)
            .into_par_iter()
            .map(|worker| -> Result<Vec<f64>> {
                let range = self.range(worker);
                let mut sum = vec![0.; m];
                let mut z = vec![0.; d * m];
                for start in (range.start..range.end).step_by(self.block) {
                    let end = (start + self.block).min(range.end);
                    let batch = self.grid.batch(start..end);
                    let planes = if stride == 1 {
                        vec![self.basis.evaluate_batch(batch)]
                    } else {
                        let ao = self.basis.evaluate_batch_with_gradient(batch);
                        let mut a = vec![ao.values];
                        a.extend(ao.gradient);
                        a
                    };
                    let mo = Block::new(r, stride, &planes);
                    let local = self.functional.evaluate(&mo.z, r.spins.len())?;
                    for (p, l) in local.iter().enumerate() {
                        mo.transitions(r, stride, p, &mut z);
                        let mut v = [0.; 10];
                        for (t, row) in v.iter_mut().zip(z.chunks_exact(m)) {
                            *t = row.iter().zip(x).map(|(a, b)| a * b).sum();
                        }
                        for (k, row) in z.chunks_exact(m).enumerate() {
                            let fv = l.f[k][..d].iter().zip(v).map(|(a, b)| a * b).sum::<f64>();
                            let scale = 2. * r.weight() * batch.weights[p] * fv;
                            for (dst, src) in sum.iter_mut().zip(row) {
                                *dst += scale * src;
                            }
                        }
                    }
                }
                Ok(sum)
            })
            .collect::<Result<Vec<_>>>()?;
        for sum in sums {
            for (dst, value) in out.iter_mut().zip(sum) {
                *dst += value;
            }
        }
        if let Some(nl) = &self.nonlocal {
            nl.apply(r, x, out);
        }
        Ok(())
    }
}
