//! First derivative of the PBE correlation kernel with fixed cBSE amplitudes.
//! The spin-invariant chain rule is in functional/spin_response.rs.
//!
//! Per point, d is the density of one spin, q is the transition formed
//! with X+Y. Write J_s b=(b,s b), s=+1 or -1. The energy seed is
//! K = (J_s q)^T f_c''(J_+ d) (J_s q)/2. The half absorbs both factors
//! of 1/sqrt(2) in the spin-adapted transition. The GGA derivatives are
//! of the energy *per volume*. The two density arguments use the final
//! orbital frame even when the screened interaction uses the initial one.

use super::super::{
    ao_grid::AoSpatialDerivatives, partition::BeckeGradientScratch, BeckePartition, MolecularGrid,
    PreparedAoBasis, RksResult,
};
use super::{
    functional::{Descriptor, Local, ResponseXc, WeightedGga},
    point::{dot, first, potential, product, Jet},
};
use crate::molecule::Molecule;
use crate::numeric::{blas_threads::SingleThreadedBlas, memory::MemoryBudget};
use anyhow::{ensure, Result};
use ndarray::{linalg::general_mat_mul, Array2};
use rayon::prelude::*;
use std::ops::Range;

type Mat = Array2<f64>;
const WIDTH: usize = 96;

/// Only the selected optical state is retained. The symmetric matrix Z
/// is half of the sum of the forward transition and its transpose.
/// Diagonal occupations for d include frozen occupied orbitals.
pub(crate) struct OpticalGrid {
    grid: MolecularGrid,
    partition: BeckePartition,
    basis: PreparedAoBasis,
    centers: Vec<usize>,
    c: Mat,
    occ: usize,
    z: Mat,
    sign: f64,
    xc: ResponseXc,
    memory: usize,
}

/// Explicit nuclear gradient and coefficient of U in δC=CU at fixed
/// amplitudes. Units are Eh/bohr and Eh. The scalar is independently
/// compared to the projected vertical block to guard spin factors.
pub(crate) struct Force {
    pub rotation: Mat,
    pub explicit: Vec<[f64; 3]>,
    pub value: f64,
}

/// First partials with respect to the four Cartesian descriptors of
/// d and q. a = J_+^T k_c[J_s q,J_s q]/2 and t=J_s^T f_c J_s q.
struct First {
    value: f64,
    a: Jet,
    t: Jet,
}

/// A block stores MO jets u, Zu and their images in spin space.
/// Columns 4p..4p+4 contain value and the three electronic gradients.
struct Block {
    ao: AoSpatialDerivatives,
    u: Mat,
    zu: Mat,
    density: Vec<Descriptor>,
    transition: Vec<Descriptor>,
    local: Vec<Local>,
}

/// Gather one (value, gradient) quartet from a batched orbital panel.
#[inline]
fn get(a: &Mat, i: usize, p: usize) -> Jet {
    std::array::from_fn(|k| a[(i, 4 * p + k)])
}

/// Combine the spin rows after applying the fully polarized GGA
/// tensor. The opposite-spin invariant σ_ab occurs only once.
fn partials<const N: usize>(l: &Local, kq: &[[f64; N]; N], q: &Descriptor, s: f64) -> First {
    let a = std::array::from_fn(|i| (0..8).map(|j| 0.5 * (kq[i][j] + kq[4 + i][j]) * q[j]).sum());
    let t: Jet =
        std::array::from_fn(|i| (0..8).map(|j| (l.f[i][j] + s * l.f[4 + i][j]) * q[j]).sum());
    First {
        value: 0.5 * (0..4).map(|k| q[k] * t[k]).sum::<f64>(),
        a,
        t,
    }
}

/// Derivative in the orbital jets of a.d+t.q. The occupation and the
/// symmetric signed transition each have two identical orbital legs.
#[inline]
fn pullback(a: Jet, t: Jet, u: Jet, zu: Jet, occupied: bool) -> Jet {
    let v = if occupied { potential(&a, u) } else { [0.; 4] };
    let b = potential(&t, zu);
    std::array::from_fn(|k| 2. * (v[k] + b[k]))
}

impl OpticalGrid {
    /// Retain the actual vertical quadrature and initial basis provenance.
    /// No functional is selected from an exchange fraction or file label.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        mol: &Molecule,
        reference: &RksResult,
        c: &Mat,
        occ: usize,
        z: Mat,
        triplet: bool,
        max_memory_mb: usize,
    ) -> Result<Self> {
        let n = reference.molecular_orbitals.nrows();
        let grid = reference
            .gradient_reference
            .pbe_correlation_grid(mol, reference.basis_representation)?;
        ensure!(
            grid.len() == reference.grid_points,
            "cBSE force grid differs from RKS"
        );
        let basis = PreparedAoBasis::new(mol, reference.basis_representation)?;
        let centers = basis.ao_atom_indices();
        let partition =
            BeckePartition::for_molecule(mol, reference.gradient_reference.correlation_radii())?;
        ensure!(
            c.nrows() == n
                && c.ncols() == z.nrows()
                && z.is_square()
                && centers.len() == n
                && !grid.is_empty(),
            "incompatible orbital or grid dimensions in PBE optical response"
        );
        let pbe = WeightedGga::for_excitation("gga_c_pbe")?;
        ensure!(
            pbe.has_third(),
            "PBE optical forces require LibXC third derivatives"
        );
        let xc = ResponseXc::Gga(pbe);
        let budget = MemoryBudget::from_megabytes(max_memory_mb)?;
        let memory = budget
            .remaining_after(grid.storage_bytes()?)
            .saturating_sub(8 * (c.len() + z.len()));
        Ok(Self {
            grid,
            basis,
            partition,
            centers,
            c: c.clone(),
            occ,
            z,
            sign: if triplet { -1. } else { 1. },
            xc,
            memory,
        })
    }

    /// Allow one block of first-order quadrature scratch space per worker.
    fn ranges(&self, resident: usize) -> Result<Vec<Range<usize>>> {
        let n = self.c.nrows();
        let available = self.memory.saturating_sub(resident);
        let work = 8 * (WIDTH * (48 * n + 1450) + 6 * n * n);
        let blocks = self.grid.len().div_ceil(WIDTH);
        let workers = rayon::current_num_threads()
            .min(blocks)
            .min(available / work);
        ensure!(
            workers > 0,
            "insufficient memory for the optical PBE derivative quadrature"
        );
        Ok((0..workers)
            .map(|i| i * blocks / workers..(i + 1) * blocks / workers)
            .collect())
    }

    /// Build occupied and transition descriptors in Cartesian variables.
    /// Explicit orbital jets avoid differencing two nearly equal spin
    /// densities for a magnetic transition at a closed shell.
    fn block(&self, span: Range<usize>) -> Result<Block> {
        let len = span.len();
        let ao = self.basis.spatial_derivatives(self.grid.batch(span), false);
        let values = Mat::from_shape_fn((self.c.nrows(), 4 * len), |(i, j)| {
            ao.planes[j % 4][(i, j / 4)]
        });
        let u = self.c.t().dot(&values);
        let zu = self.z.dot(&u);
        let mut density = vec![[0.; 10]; len];
        let mut transition = density.clone();
        for p in 0..len {
            for i in 0..u.nrows() {
                let phi = get(&u, i, p);
                if i < self.occ {
                    let d = product(phi, phi);
                    for k in 0..4 {
                        density[p][k] += d[k];
                    }
                }
                let b = product(phi, get(&zu, i, p));
                for k in 0..4 {
                    transition[p][k] += b[k];
                }
            }
            for k in 0..4 {
                density[p][4 + k] = density[p][k];
                transition[p][4 + k] = self.sign * transition[p][k];
            }
        }
        let local = self.xc.local(&density, 2)?;
        Ok(Block {
            ao,
            u,
            zu,
            density,
            transition,
            local,
        })
    }

    /// Collect all orbital and explicit derivatives. In particular
    /// the Pulay coefficient is N=u (∂K/∂u)^T. The explicit term uses
    /// translations of the owner relative to each Gaussian centre.
    pub(crate) fn force(&self, resident: usize) -> Result<Force> {
        let atoms = self.partition.atom_count();
        let n = self.c.ncols();
        let empty = || Force {
            rotation: Mat::zeros((n, n)),
            explicit: vec![[0.; 3]; atoms],
            value: 0.,
        };
        let _guard = SingleThreadedBlas::acquire();
        let parts = self
            .ranges(resident)?
            .into_par_iter()
            .map(|range| -> Result<_> {
                let mut out = empty();
                let mut scratch = BeckeGradientScratch::new(atoms);
                let mut dw = vec![[0.; 3]; atoms];
                for index in range {
                    let start = index * WIDTH;
                    let span = start..(start + WIDTH).min(self.grid.len());
                    let points = self.grid.batch(span.clone());
                    let b = self.block(span)?;
                    let kq = self.xc.cubic(&b.density, &b.transition, 2)?;
                    let mut gu = Mat::zeros(b.u.dim());
                    for (p, l) in b.local.iter().enumerate() {
                        let a = partials(l, &kq[p], &b.transition[p], self.sign);
                        let w = points.weights[p];
                        out.value += w * a.value;
                        for i in 0..n {
                            let g =
                                pullback(a.a, a.t, get(&b.u, i, p), get(&b.zu, i, p), i < self.occ);
                            for k in 0..4 {
                                gu[(i, 4 * p + k)] = w * g[k];
                            }
                        }
                        let owner = points.owners[p];
                        let raw = self.grid.base_weights()[start + p];
                        let part = self.partition.owner_weight_gradient(
                            points.point(p),
                            owner,
                            &mut scratch,
                            &mut dw,
                        );
                        ensure!(
                            (w - raw * part).abs() <= 5e-13 * (1. + raw.abs()),
                            "PBE optical partition changed"
                        );
                        for (g, w1) in out.explicit.iter_mut().flatten().zip(dw.iter().flatten()) {
                            *g += raw * a.value * w1;
                        }
                    }
                    general_mat_mul(1., &b.u, &gu.t(), 1., &mut out.rotation);
                    let ga = self.c.dot(&gu);
                    for (i, &center) in self.centers.iter().enumerate() {
                        for (p, &owner) in points.owners.iter().enumerate() {
                            if owner == center {
                                continue;
                            }
                            let g = get(&ga, i, p);
                            for k in 0..3 {
                                let v = dot(g, first(&b.ao, (i, p), k, true));
                                out.explicit[owner][k] += v;
                                out.explicit[center][k] -= v;
                            }
                        }
                    }
                }
                Ok(out)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut sum = empty();
        for part in parts {
            sum.value += part.value;
            sum.rotation += &part.rotation;
            for (g, d) in sum
                .explicit
                .iter_mut()
                .flatten()
                .zip(part.explicit.iter().flatten())
            {
                *g += d;
            }
        }
        ensure!(
            sum.rotation
                .iter()
                .chain(sum.explicit.iter().flatten())
                .all(|v| v.is_finite()),
            "non-finite BSE optical gradient"
        );
        Ok(sum)
    }
}
