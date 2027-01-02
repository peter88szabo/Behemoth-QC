//! Semilocal terms for double hybrids and the excitation response.
//! The singlet Lagrangian shares the grid and orbital-response machinery.
//! It additionally uses the transition density and, for meta-GGAs, tau.
//! See excited.rs for its higher derivatives.
//!
//! The SCF density P and the signed PT2 correction D enter differently.
//! The stationary integrand is e(P) + e'(P)[D]. The adjoint and all
//! first-order orbital solves use e''(P). The Hessian adds exactly one
//! third derivative contracted with D. Using e(P+D) would incorrectly
//! introduce terms quadratic and higher in D even in a gradient.
//!
//! See Neese, Schwabe & Grimme, J. Chem. Phys. 126,
//! 124115 (2007), doi:10.1063/1.2712433 for the double-hybrid gradient.
//! The second-order extension here uses Cartesian GGA density variables,
//! moving-grid jets, and the same stationary amplitudes as MP2. For the
//! extra nonvariational terms in the distinct XYG3 family see Gu, Zhu &
//! Xu, J. Chem. Theory Comput. 17, 4860 (2021), doi:10.1021/acs.jctc.1c00457.
//! These methods use their own variational GGA including fixed-range B88.

mod charge_fields;
mod excited;
mod nuclear;
mod rotation;
use charge_fields::{CubicFields, Fields};
mod state_action;
mod transition;

use super::super::{
    functionals::GgaFunctional, orbital_response, rks::gradient_reference::FunctionalIdentity,
    BeckePartition, MolecularGrid, PreparedAoBasis, RksOptions, RksResult, UksResult,
};
use super::{
    functional::{Change, Descriptor, Local, ResponseXc, WeightedGga},
    grid::apply_local,
    point::Block,
};
use crate::correlation::mp2::derivatives::{Cubic, Xc, XcHessian};
use crate::hamiltonian::hartree_fock::hessian::Reference;
use crate::molecule::Molecule;
use crate::numeric::{
    blas_threads::SingleThreadedBlas,
    linalg::{Backend, LinAlg},
    memory::{packed_eri_bytes, MemoryBudget},
    tensor_contractions::row_major_gemm,
};
use anyhow::{ensure, Result};
use ndarray::Array2;
use rayon::prelude::*;
use std::ops::Range;

type Mat = Array2<f64>;
const BLOCK: usize = 64;

/// Cached values at one consecutive group of quadrature points. The larger
/// second and third AO derivatives are needed only once, in nuclear.rs.
#[derive(Clone)]
struct Batch {
    stride: usize,
    start: usize,
    // A ground-state PT2 Hessian stores empty planes between passes.
    // active_batch() materializes them before any AO contraction.
    planes: [Mat; 4],
    z: Vec<Descriptor>,
    local: Fields,
}

/// Quadrature data for the exact SCF functional, in the SCF AO basis.
/// Each worker owns a contiguous range of batches. Fixed-order reductions
/// ensure that scheduling does not change the result.
pub(crate) struct Pt2Grid {
    basis: PreparedAoBasis,
    centers: Vec<usize>,
    partition: BeckePartition,
    grid: MolecularGrid,
    functional: ResponseXc,
    l: LinAlg,
    spins: usize,
    workers: usize,
    batches: Vec<Batch>,
    // Restricted single-RHS gradients reuse MO planes in the iterative
    // action. These replace the AO cache within the same storage budget.
    orbital_planes: Vec<[Mat; 4]>,
}

/// Apply a point-local symmetric kernel to a Cartesian density direction.
/// Unused spin and kinetic-energy-density entries are identically zero.
#[inline]
fn action<const N: usize>(f: &[[f64; N]; N], d: &Descriptor, n: usize) -> Descriptor {
    let mut a = [0.; 10];
    for i in 0..n {
        for j in 0..n {
            a[i] += f[i][j] * d[j];
        }
    }
    a
}

/// Contract only the density variables present at a point.
#[inline]
fn inner(a: &Descriptor, b: &Descriptor, n: usize) -> f64 {
    (0..n).map(|k| a[k] * b[k]).sum()
}

impl Batch {
    /// The span in the original SCF grid, preserving even small quadrature weights.
    fn range(&self) -> Range<usize> {
        self.start..self.start + self.z.len()
    }

    /// Apply the linear AO-to-density map. Symmetric delta matrices need
    /// only one matrix multiply per spin and batch, since
    /// grad(phi^t delta phi) = 2 grad(phi)^t delta phi.
    fn descriptor<D: std::borrow::Borrow<Mat>>(&self, l: &LinAlg, delta: &[D]) -> Vec<Descriptor> {
        let mut out = vec![[0.; 10]; self.z.len()];
        for (s, p) in delta.iter().enumerate() {
            let p: &Mat = p.borrow();
            let y = l.matmul(p, &self.planes[0]);
            for i in 0..p.nrows() {
                for (j, a) in out.iter_mut().enumerate() {
                    let v = y[[i, j]];
                    a[self.stride * s] += self.planes[0][[i, j]] * v;
                    for k in 1..4 {
                        a[self.stride * s + k] += 2. * self.planes[k][[i, j]] * v;
                    }
                }
            }
            // Positive kinetic-energy density tau = (1/2) sum_k
            // (grad_k phi)^T P (grad_k phi), in bohr^-5. P includes
            // both spins. A transition/difference P may be indefinite.
            if self.stride == 5 {
                for grad in &self.planes[1..] {
                    let d = l.matmul(p, grad);
                    for i in 0..p.nrows() {
                        for (j, a) in out.iter_mut().enumerate() {
                            a[self.stride * s + 4] += 0.5 * d[(i, j)] * grad[(i, j)];
                        }
                    }
                }
            }
        }
        out
    }

    /// Pull back quadrature-weighted potentials by the transpose of the
    /// descriptor map. The two symmetric halves share one GEMM.
    fn project(&self, l: &LinAlg, pot: &[Descriptor], s: usize, v: &mut Mat) {
        let phi = &self.planes[0];
        let a = Mat::from_shape_fn(phi.dim(), |(i, p)| {
            let b = &pot[p][self.stride * s..self.stride * s + 4];
            0.5 * b[0] * phi[[i, p]] + (1..4).map(|k| b[k] * self.planes[k][[i, p]]).sum::<f64>()
        });
        let one = l.matmul_views(a.view(), phi.t());
        *v += &one;
        *v += &one.t();
        // Adjoint of the tau contraction above. The gradient-gradient
        // product is already symmetric, so add it just once.
        if self.stride == 5 {
            for grad in &self.planes[1..] {
                let a = Mat::from_shape_fn(grad.dim(), |(i, p)| {
                    0.5 * pot[p][self.stride * s + 4] * grad[(i, p)]
                });
                *v += &l.matmul_views(a.view(), grad.t());
            }
        }
    }
}

impl Pt2Grid {
    /// Pure GGA reference for a post-SCF orbital Hessian. The input
    /// driver uses the assembled LibXC type, while direct library callers
    /// may have used an explicit pair. Verify the complete identity of
    /// the actual wrapper, including parameters. Equality of display
    /// labels alone is insufficient. Neither branch accepts a scaled
    /// hybrid or a different functional with the same exchange fraction.
    #[cfg(feature = "libxc")]
    pub(crate) fn restricted_gga_pair<'a>(
        mol: &Molecule,
        o: &RksOptions,
        scf: &'a RksResult,
        x: &str,
        c: &str,
    ) -> Result<(Reference<'a>, Self)> {
        use super::super::functionals::{LibxcAssembledGga, LibxcGgaPair};
        let pair = LibxcGgaPair::new(x, c)?;
        let xc = WeightedGga::new((x, c), (1., 1.), true)?;
        if scf
            .gradient_reference
            .validate_functional(FunctionalIdentity::gga(&pair))
            .is_ok()
        {
            Self::restricted(mol, o, scf, &pair, 0., None, xc, true)
        } else {
            let assembled = LibxcAssembledGga::parse(&format!("{x}+{c}"))?;
            Self::restricted(mol, o, scf, &assembled, 0., None, xc, true)
        }
    }

    /// Construct the same stationary SCF action for a pure GGA pair or
    /// a LibXC global hybrid. The hybrid's semilocal part (including its
    /// built-in weights) supplies up to third density derivatives. Exact
    /// exchange acts separately in the canonical orbital equations.
    #[cfg(feature = "libxc")]
    pub(crate) fn restricted_post_scf<'a>(
        mol: &Molecule,
        o: &RksOptions,
        scf: &'a RksResult,
        spec: &str,
    ) -> Result<(Reference<'a>, Self)> {
        use super::super::functionals::LibxcHybridGga;
        if let Some((x, c)) = spec.split_once('+') {
            return Self::restricted_gga_pair(mol, o, scf, x.trim(), c.trim());
        }
        let hybrid = LibxcHybridGga::new(spec)?;
        let xc = WeightedGga::for_excitation(spec)?;
        ensure!(
            xc.has_third(),
            "analytical response requires LibXC third derivatives for {spec}"
        );
        Self::restricted(
            mol,
            o,
            scf,
            &hybrid,
            hybrid.exact_exchange_fraction(),
            None,
            xc,
            true,
        )
    }

    /// Verify the actual converged RKS determinant before borrowing its
    /// physical KS matrix. The pure SCF part excludes optional dispersion.
    pub(crate) fn restricted<'a>(
        mol: &Molecule,
        o: &RksOptions,
        scf: &'a RksResult,
        f: &impl GgaFunctional,
        ax: f64,
        range: Option<crate::integrals::range_separated::CoulombKernel>,
        xc: WeightedGga,
        hessian: bool,
    ) -> Result<(Reference<'a>, Self)> {
        Self::restricted_for_pt2(mol, o, scf, f, ax, range, xc, hessian, false, None)
    }

    /// Only the ground-state gradient uses a single adjoint and can
    /// discard dense orbital panels. An independent conventional PT2
    /// tensor on RI-JK must count against the budget before caching AOs.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn restricted_for_pt2<'a>(
        mol: &Molecule,
        o: &RksOptions,
        scf: &'a RksResult,
        f: &impl GgaFunctional,
        ax: f64,
        range: Option<crate::integrals::range_separated::CoulombKernel>,
        xc: WeightedGga,
        hessian: bool,
        single_rhs: bool,
        pairs: Option<&'a crate::molecule_integrals::PackedAoEri>,
    ) -> Result<(Reference<'a>, Self)> {
        ensure!(
            scf.converged
                && scf.basis_representation == o.basis_representation
                && scf.exact_exchange_fraction == ax
                && scf.range_separation == range
                && scf.embedding.is_none(),
            "incompatible RKS reference for double-hybrid derivatives"
        );
        scf.gradient_reference.validate(mol, o, ax, range)?;
        scf.gradient_reference
            .validate_functional(FunctionalIdentity::gga(f))?;
        let grid = MolecularGrid::build(mol, &o.grid)?;
        scf.gradient_reference.validate_topology(&grid)?;
        ensure!(
            grid.len() == scf.grid_points,
            "double-hybrid RKS grid has changed"
        );
        let mut r = orbital_response::restricted(mol, scf)?;
        r.packed = pairs.or(r.packed);
        let direct =
            single_rhs && !hessian && crate::correlation::mp2::derivatives::direct_xc_gradient(&r);
        let data = Self::new::<false>(
            mol,
            o,
            &mut r,
            grid,
            ResponseXc::Gga(xc),
            scf.xc_energy,
            hessian,
            direct,
            hessian && single_rhs,
        )?;
        Ok((r, data))
    }

    /// UKS has independent unit-occupation spin spaces. Both use a
    /// single polarized energy, including the mixed spin derivatives.
    pub(crate) fn unrestricted<'a>(
        mol: &Molecule,
        o: &RksOptions,
        scf: &'a UksResult,
        f: &impl GgaFunctional,
        ax: f64,
        range: Option<crate::integrals::range_separated::CoulombKernel>,
        xc: WeightedGga,
        hessian: bool,
    ) -> Result<(Reference<'a>, Self)> {
        ensure!(
            scf.converged
                && scf.basis_representation == o.basis_representation
                && scf.exact_exchange_fraction == ax
                && scf.range_separation == range
                && scf.embedding.is_none(),
            "incompatible UKS reference for double-hybrid derivatives"
        );
        let grid = MolecularGrid::build(mol, &o.grid)?;
        scf.gradient_reference.validate_hessian(
            mol,
            o,
            FunctionalIdentity::gga(f),
            &grid,
            ax,
            range,
        )?;
        ensure!(
            grid.len() == scf.grid_points,
            "double-hybrid UKS grid has changed"
        );
        let mut r = orbital_response::unrestricted(mol, scf)?;
        let direct = !hessian && crate::correlation::mp2::derivatives::direct_xc_gradient(&r);
        let data = Self::new::<false>(
            mol,
            o,
            &mut r,
            grid,
            ResponseXc::Gga(xc),
            scf.xc_energy,
            hessian,
            direct,
            hessian,
        )?;
        Ok((r, data))
    }

    /// Retain the grid, semilocal e,v,f, any cached AO planes and
    /// the dense orbital kernel in the same budget as PT2. Account also
    /// for the peak per-worker nuclear panels and contracted k[D].
    /// The singlet variant stores two restricted curvatures, one extra
    /// AO potential and a 4*nao by 4*nao grid projection per worker.
    fn new<const EXCITED: bool>(
        mol: &Molecule,
        o: &RksOptions,
        r: &mut Reference,
        grid: MolecularGrid,
        functional: ResponseXc,
        expected: f64,
        hessian: bool,
        matrix_free: bool,
        stream_ao: bool,
    ) -> Result<Self> {
        // The ground-state PT2 Hessian batches its response columns.
        // On a matrix-free RKS gradient retain the orbital values for
        // repeated applications and rebuild AOs on the few general passes.
        debug_assert!(!stream_ao || (hessian && !EXCITED && !matrix_free));
        let basis = PreparedAoBasis::new(mol, o.basis_representation)?;
        let centers = basis.ao_atom_indices();
        let (coords, charges): (Vec<_>, Vec<_>) =
            mol.atom.iter().map(|a| (a.coord, a.grid_charge())).unzip();
        let partition = BeckePartition::new(&coords, &charges, o.grid.radius_adjustment)?;
        let spins = r.spins.len();
        let stride = functional.stride();
        ensure!(
            stride == 4 || (EXCITED && spins <= 2),
            "invalid spin dimension in tau response"
        );
        ensure!(
            !grid.is_empty() && expected.is_finite() && centers.len() == r.nao(),
            "missing or invalid XC response quadrature"
        );
        let nb = grid.len().div_ceil(BLOCK);
        let n = r.nao() as u128;
        let m = r.nrot as u128;
        let q = (mol.atom.len() * 3 + 3) as u128;
        let ns = spins as u128;
        // Preserve the full spin/tau ABI on all general kernel paths.
        let charge_only = !EXCITED && spins == 1 && stride == 4;
        let size = Fields::item_bytes(charge_only)
            + std::mem::size_of::<Descriptor>()
            + if EXCITED && spins == 2 {
                2 * (2 * stride).pow(2) * std::mem::size_of::<f64>()
            } else if EXCITED && stride == 5 {
                std::mem::size_of::<super::functional::SingletChange<5>>()
            } else if EXCITED {
                std::mem::size_of::<super::functional::SingletChange<4>>()
            } else if hessian {
                CubicFields::item_bytes(charge_only)
            } else {
                0
            };
        // Only a dense XC build keeps a square orbital kernel. The
        // iterative action streams the same transition panels through
        // a bounded batch of trial vectors, one partial result per worker.
        let orbital = if matrix_free {
            m * Self::ACTION_WIDTH as u128
        } else {
            m * m
        };
        // In the streamed path one 4*BLOCK*n group lives in each
        // worker's existing scratch allowance, never 4*n*grid.len().
        let retained_planes = if stream_ao { 0 } else { 32 * n };
        let fixed = r.retained_bytes as u128
            + grid.storage_bytes()? as u128
            + grid.len() as u128 * (retained_planes + size as u128 + 32)
            + 8 * orbital
            + 2048 * n
            + 64 * q * q;
        let worker = 8
            * (orbital
                + BLOCK as u128
                    * (48 * n
                        + 2 * stride as u128
                            * ns
                            * m.max(if matrix_free {
                                Self::ACTION_WIDTH as u128
                            } else {
                                0
                            })
                        + 24 * q
                        + 512)
                + ns * n * n * if hessian { 2 * q + 8 } else { 6 }
                + 32 * q * q
                + 96 * q * n
                + if EXCITED {
                    // Tau retains all three AO gradient planes on both legs of
                    // each of four panels, each with 4*n rows.
                    let tau = if stride == 5 { 48 * n + 128 } else { 0 };
                    ns * (n * n * (q + 20) + BLOCK as u128 * (30 * n + 12 * q + 256 + tau))
                        + if spins == 2 { BLOCK as u128 * 1920 } else { 0 }
                } else {
                    0
                }
                + 2048);
        let cap = MemoryBudget::from_megabytes(o.max_memory_mb)?.max_bytes() as u128;
        // A fitted JK response with RI correlation uses no conventional
        // tensor. Borrowed tensors, including separate exact PT2 integrals,
        // still limit the workers. PT2 charges them once in its own plan.
        let fitted = matches!(
            o.two_electron_mode,
            super::super::DftTwoElectronMode::Rijk(_)
        );
        let packed = if (EXCITED || fitted) && r.packed.is_none() {
            0
        } else {
            packed_eri_bytes(r.nao()).unwrap_or(usize::MAX) as u128
        };
        let workers = rayon::current_num_threads()
            .min(nb)
            .min((cap.saturating_sub(fixed + packed) / worker) as usize);
        ensure!(
            workers > 0,
            "XC response needs at least {:.1} MiB including the SCF reference",
            (fixed + worker + packed) as f64 / 1048576.
        );
        r.retained_bytes = (fixed + worker * workers as u128) as usize;
        let _guard = SingleThreadedBlas::acquire();
        let cache_rotations =
            charge_only && matrix_free && !hessian && r.spins[0].c.ncols() == r.nao();
        let chunks: Vec<Vec<(Batch, Option<[Mat; 4]>)>> = (0..workers)
            .into_par_iter()
            .map(|w| -> Result<_> {
                (w * nb / workers..(w + 1) * nb / workers)
                    .map(|b| {
                        let start = b * BLOCK;
                        let batch = grid.batch(start..(start + BLOCK).min(grid.len()));
                        let ao = basis.evaluate_batch_with_gradient(batch);
                        let [x, y, z] = ao.gradient;
                        let planes = [ao.values, x, y, z];
                        let block = Block::new(r, stride, &planes);
                        let orbital = cache_rotations
                            .then(|| rotation::pack(block.restricted_jets(), r.nao(), batch.len()));
                        let z = block.z;
                        let local = Fields::new(functional.local(&z, spins)?, charge_only);
                        let planes = if stream_ao || cache_rotations {
                            std::array::from_fn(|_| Mat::zeros((0, 0)))
                        } else {
                            planes
                        };
                        Ok((
                            Batch {
                                stride,
                                start,
                                planes,
                                z,
                                local,
                            },
                            orbital,
                        ))
                    })
                    .collect()
            })
            .collect::<Result<_>>()?;
        let mut batches = Vec::with_capacity(nb);
        let mut orbital_planes = Vec::new();
        for (batch, orbital) in chunks.into_iter().flatten() {
            batches.push(batch);
            if let Some(planes) = orbital {
                orbital_planes.push(planes);
            }
        }
        let energy: f64 = batches
            .iter()
            .map(|b| {
                b.local
                    .full()
                    .iter()
                    .zip(&grid.weights()[b.range()])
                    .map(|(l, w)| l.energy * w)
                    .sum::<f64>()
            })
            .sum();
        ensure!(
            (energy - expected).abs() <= 2e-8 * (1. + expected.abs()),
            "XC response integral differs from the SCF ({energy:.12} vs {expected:.12} Eh)"
        );
        Ok(Self {
            basis,
            centers,
            partition,
            grid,
            functional,
            l: LinAlg::new(Backend::Auto)?,
            spins,
            workers,
            batches,
            orbital_planes,
        })
    }

    /// Rebuild one block of values and Cartesian AO gradients using
    /// the identical basis, coordinates and quadrature slice. Retain the
    /// density and all precomputed XC derivatives. A cached calculation
    /// returns a borrow, without allocating or copying the AO planes.
    fn active_batch<'b>(&self, b: &'b Batch) -> std::borrow::Cow<'b, Batch> {
        use std::borrow::Cow;
        if !b.planes[0].is_empty() {
            return Cow::Borrowed(b);
        }
        let ao = self
            .basis
            .evaluate_batch_with_gradient(self.grid.batch(b.range()));
        let [x, y, z] = ao.gradient;
        Cow::Owned(Batch {
            planes: [ao.values, x, y, z],
            ..b.clone()
        })
    }

    /// Return the consecutive batch indices owned by worker w.
    fn range(&self, w: usize) -> Range<usize> {
        w * self.batches.len() / self.workers..(w + 1) * self.batches.len() / self.workers
    }
}

impl Xc for Pt2Grid {
    /// Use the cached transition factors if the grid was prepared for
    /// the matrix-free restricted Z solve. All other paths use AO densities.
    fn apply_rotations(&self, r: &Reference, x: &[f64], out: &mut [f64]) -> bool {
        self.projected_rks(r, x, out)
    }

    /// Form sum_p 2 w_spin W_p Z_p^t f_p Z_p once. This matrix enters
    /// both the Z-vector and every nuclear and field CPKS solve.
    fn orbital(&self, r: &Reference) -> Result<Mat> {
        let m = r.nrot;
        let stride = self.functional.stride();
        let d = stride * self.spins;
        if m == 0 {
            return Ok(Mat::zeros((0, 0)));
        }
        let _guard = SingleThreadedBlas::acquire();
        let parts: Vec<_> = (0..self.workers)
            .into_par_iter()
            .map(|w| {
                let mut a = Mat::zeros((m, m));
                let mut z = vec![0.; BLOCK * d * m];
                let mut kz = vec![0.; z.len()];
                for b in &self.batches[self.range(w)] {
                    let b = self.active_batch(b);
                    let mo = Block::new(r, stride, &b.planes);
                    for (p, l) in b.local.full().iter().enumerate() {
                        let span = p * d * m..(p + 1) * d * m;
                        mo.transitions(r, stride, p, &mut z[span.clone()]);
                        apply_local(
                            l,
                            d,
                            m,
                            &z[span.clone()],
                            &mut kz[span],
                            2. * r.weight() * self.grid.weights()[b.start + p],
                        );
                    }
                    row_major_gemm(
                        true,
                        false,
                        m,
                        m,
                        b.z.len() * d,
                        1.,
                        &z,
                        m,
                        &kz,
                        m,
                        1.,
                        a.as_slice_mut().unwrap(),
                        m,
                    );
                }
                a
            })
            .collect();
        Ok(parts.into_iter().reduce(|a, b| a + b).unwrap())
    }

    fn response(&self, delta: &[Mat]) -> Result<Vec<Mat>> {
        self.response_refs(delta)
    }

    /// Nuclear and field columns share the same grid and SCF density.
    fn response_columns(&self, delta: &[Vec<Mat>]) -> Result<Vec<Vec<Mat>>> {
        self.response_panels(&delta.iter().map(Vec::as_slice).collect::<Vec<_>>())
    }

    /// Integrate the fixed-AO Lagrangian before orbital response.
    fn explicit(
        &self,
        r: &Reference,
        d: &[Mat],
        gradient: &mut [[f64; 3]],
        second: Option<XcHessian<'_>>,
    ) -> Result<Option<Box<dyn Cubic + '_>>> {
        self.nuclear(r, d, gradient, second)
    }
}

/// Pointwise k[D] is retained only until all P_X are known. D can be
/// indefinite. Never evaluate a density functional on D itself.
struct Third<'a> {
    data: &'a Pt2Grid,
    change: Vec<CubicFields>,
}

impl Cubic for Third<'_> {
    /// Complete the response-response part, including mixed
    /// nuclear/electric derivatives for the relaxed dipole Jacobian.
    fn add(&self, p: &[&[Mat]], h: &mut Mat) -> Result<()> {
        let g = self.data;
        let q = p.len();
        let n = 4 * g.spins;
        ensure!(
            h.dim() == (q, q),
            "invalid double-hybrid response curvature dimensions"
        );
        let _guard = SingleThreadedBlas::acquire();
        let parts: Vec<_> = (0..g.workers)
            .into_par_iter()
            .map(|w| {
                let mut out = Mat::zeros((q, q));
                for i in g.range(w) {
                    let b = g.active_batch(&g.batches[i]);
                    let z: Vec<_> = p.iter().map(|x| b.descriptor(&g.l, x)).collect();
                    for j in 0..b.z.len() {
                        let weight = g.grid.weights()[b.start + j];
                        for x in 0..q {
                            let a = self.change[i].apply(j, &z[x][j], n);
                            for y in 0..=x {
                                let v = weight * inner(&a, &z[y][j], n);
                                out[[x, y]] += v;
                                if x != y {
                                    out[[y, x]] += v;
                                }
                            }
                        }
                    }
                }
                out
            })
            .collect();
        for part in parts {
            *h += &part;
        }
        Ok(())
    }
}

impl Pt2Grid {
    /// Full AO action for a signed density change, including the blocks
    /// within occupied and virtual spaces needed by the doubles response.
    pub(crate) fn response_refs<D: std::borrow::Borrow<Mat> + Sync>(
        &self,
        delta: &[D],
    ) -> Result<Vec<Mat>> {
        let mut v = self.response_panels(&[delta])?;
        Ok(v.pop().expect("single XC response column"))
    }

    /// AO action in Eh per perturbation. Process all displacement
    /// densities for a point block while its four AO planes are live.
    /// The output and reduction order within a column are those of the
    /// scalar application. The per-worker spin matrices fit within
    /// the two nuclear derivative panels reserved in new().
    fn response_panels<D: std::borrow::Borrow<Mat> + Sync>(
        &self,
        delta: &[&[D]],
    ) -> Result<Vec<Vec<Mat>>> {
        let n = self.centers.len();
        ensure!(
            delta
                .iter()
                .all(|d| d.len() == self.spins && d.iter().all(|m| m.borrow().dim() == (n, n))),
            "response density has inconsistent spin or AO dimensions"
        );
        let _guard = SingleThreadedBlas::acquire();
        let zero = || vec![vec![Mat::zeros((n, n)); self.spins]; delta.len()];
        let parts: Vec<_> = (0..self.workers)
            .into_par_iter()
            .map(|w| {
                let mut out = zero();
                for b in &self.batches[self.range(w)] {
                    let b = self.active_batch(b);
                    for (&column, dest) in delta.iter().zip(&mut out) {
                        let mut z = b.descriptor(&self.l, column);
                        for (p, a) in z.iter_mut().enumerate() {
                            *a = b.local.apply(p, a, b.stride * self.spins);
                            for v in a.iter_mut() {
                                *v *= self.grid.weights()[b.start + p];
                            }
                        }
                        for (s, v) in dest.iter_mut().enumerate() {
                            b.project(&self.l, &z, s, v);
                        }
                    }
                }
                out
            })
            .collect();
        let mut total = zero();
        for part in parts {
            for (dst, col) in total.iter_mut().zip(part) {
                for (v, x) in dst.iter_mut().zip(col) {
                    *v += &x;
                }
            }
        }
        Ok(total)
    }
}
