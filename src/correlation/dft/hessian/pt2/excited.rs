//! Single-pass, fixed-AO derivatives of the spin-resolved excited-state
//! Lagrangian. See Liu & Liang, JCP 135, 184111 (2011) and the companion
//! analytical TDDFT note. The stationary scalar contains the linear and
//! quadratic semilocal terms, with both basis and weight response.

mod panels;

use super::super::{
    functional::SingletChange,
    point::{dot, first, potential, product, second, Jet},
};
use super::nuclear::{contract, jet, scatter};
use super::*;
use crate::correlation::dft::partition::BeckeHessianScratch;
use panels::Panels;

impl Pt2Grid {
    /// Reconstruct the frozen grid topology of the converged UKS gradient
    /// and reserve the spin-resolved derivative panels. The two density
    /// matrices have unit occupations and share the same molecular grid.
    pub(crate) fn spin_state<'a>(
        mol: &Molecule,
        o: &RksOptions,
        scf: &'a UksResult,
        spec: &str,
        response_bytes: usize,
        matrix_free: bool,
    ) -> Result<(Reference<'a>, Self)> {
        ensure!(
            scf.converged
                && scf.basis_representation == o.basis_representation
                && (scf.embedding.is_none() || mol.method.polarizable_continuum.is_some()),
            "incompatible UKS reference for a state Hessian"
        );
        let xc = ResponseXc::for_excitation(spec)?;
        ensure!(
            xc.has_spin_fourth(),
            "missing spin derivatives through fourth order for {spec}"
        );
        let grid = MolecularGrid::build(mol, &o.grid)?;
        let (functional, ax, range) = super::super::functional::Functional::parse(spec)?;
        scf.gradient_reference
            .validate_hessian(mol, o, functional.identity(), &grid, ax, range)?;
        ensure!(
            grid.len() == scf.grid_points,
            "UKS response quadrature changed"
        );
        let mut r = orbital_response::unrestricted(mol, scf)?;
        r.retained_bytes = r
            .retained_bytes
            .checked_add(response_bytes)
            .ok_or_else(|| anyhow::anyhow!("UKS Hessian memory overflow"))?;
        let data = Self::new::<true>(mol, o, &mut r, grid, xc, scf.xc_energy, true, matrix_free, false)?;
        Ok((r, data))
    }

    /// Build the same moving grid as the converged closed-shell SCF. The
    /// caller supplies the LibXC identity used for the root and reserves
    /// the dense orbital and state response storage (bytes).
    pub(crate) fn restricted_state<'a>(
        mol: &Molecule,
        o: &RksOptions,
        scf: &'a RksResult,
        spin_density: Option<&'a Mat>,
        spec: &str,
        response_bytes: usize,
        matrix_free: bool,
    ) -> Result<(Reference<'a>, Self)> {
        ensure!(
            scf.converged
                && scf.basis_representation == o.basis_representation
                && (scf.embedding.is_none() || mol.method.polarizable_continuum.is_some()),
            "incompatible RKS reference for a restricted Hessian"
        );
        let xc = ResponseXc::for_excitation(spec)?;
        ensure!(
            if spin_density.is_some() {
                xc.has_spin_fourth()
            } else {
                xc.has_fourth()
            },
            "analytical TDDFT Hessian requires XC derivatives through fourth order for {spec}"
        );
        scf.gradient_reference.validate(
            mol,
            o,
            scf.exact_exchange_fraction,
            scf.range_separation,
        )?;
        let grid = MolecularGrid::build(mol, &o.grid)?;
        scf.gradient_reference.validate_topology(&grid)?;
        ensure!(
            grid.len() == scf.grid_points,
            "restricted Hessian quadrature changed"
        );
        // A triplet excitation has a magnetic transition density,
        // even at an unpolarized reference. Lift the actual restricted
        // solution to identical unit-occupation spin blocks. Projection
        // into charge and spin sectors is done before the linear solves.
        let mut r = if let Some(one) = spin_density {
            use crate::hamiltonian::hartree_fock::hessian::Orbitals;
            let block = || Orbitals {
                c: &scf.molecular_orbitals,
                f: &scf.kohn_sham_matrix,
                p: one,
                occ: scf.occupied_orbitals,
            };
            let mut r = Reference::build(
                mol,
                &scf.overlap,
                &[block(), block()],
                false,
                scf.total_energy,
            )?;
            r.packed = scf.packed_ao_electron_repulsion_integrals.as_ref();
            r
        } else {
            orbital_response::restricted(mol, scf)?
        };
        r.retained_bytes = r
            .retained_bytes
            .checked_add(response_bytes)
            .ok_or_else(|| anyhow::anyhow!("restricted Hessian memory estimate overflow"))?;
        let data = Self::new::<true>(mol, o, &mut r, grid, xc, scf.xc_energy, true, matrix_free, false)?;
        Ok((r, data))
    }
}

/// Two small symmetric Cartesian kernels per point. After CPKS, one
/// traversal supplies both the higher-order scalar curvature and the
/// mixed density/transition potentials for all nuclear and field directions.
pub(crate) struct StateCurvature<'a> {
    grid: &'a Pt2Grid,
    changes: Changes,
}

/// Store compact matrices only for the descriptors present on this grid.
/// The const size also specializes all inner loops before parallelization.
enum Changes {
    Gga(Vec<Vec<SingletChange<4>>>),
    Tau(Vec<Vec<SingletChange<5>>>),
    Spin(Vec<Vec<SingletChange<8>>>),
    SpinTau(Vec<Vec<SingletChange<10>>>),
}

/// Accumulator for one consecutive range of quadrature batches. The
/// three sets of nuclear derivatives are respectively those of v, a, t
/// in the notation below. Fock-like quantities are in Eh/bohr.
struct Part<const N: usize, const S: usize> {
    central: [[Mat; 2]; S],
    h: Mat,
    first: [[Vec<Mat>; 3]; S],
    changes: Vec<Vec<SingletChange<N>>>,
}

/// Local stationary density e(D) + e'(D) P + e''(D)[Q,Q]/2. Using the
/// three linear arguments (D+P,D,Q), its first partials are respectively
/// v=e', a=e''P+e'''[Q,Q]/2 and t=e''Q. This change of variables lets
/// one AO derivative pass handle the linear and quadratic terms.
fn terms<const N: usize>(
    l: &Local,
    p: &Descriptor,
    q: &Descriptor,
    kq: &[[f64; N]; N],
) -> (f64, [[f64; N]; 3]) {
    let v = std::array::from_fn(|i| l.v[i]);
    let fq = action(&l.f, q, N);
    let fp = action(&l.f, p, N);
    let kqq = action(kq, q, N);
    let a = std::array::from_fn(|i| fp[i] + 0.5 * kqq[i]);
    let t = std::array::from_fn(|i| fq[i]);
    (
        l.energy + inner(&l.v, p, N) + 0.5 * inner(&fq, q, N),
        [v, a, t],
    )
}

/// Differentiate (v,a,t) with z_x=((D+P)_x,D_x,Q_x) at fixed AO matrices.
/// All changes here are those of the moving density map, without orbital
/// relaxation. In particular P_x is the difference of the first two slots.
#[inline]
fn potential_changes<const N: usize>(
    l: &Local,
    change: &SingletChange<N>,
    z: &[[f64; N]; 3],
) -> [[f64; N]; 3] {
    let [c, kq] = change;
    let mut out = [[0.; N]; 3];
    for i in 0..N {
        for j in 0..N {
            let f = l.f[i][j];
            out[0][i] += f * z[1][j];
            out[1][i] += f * (z[0][j] - z[1][j]) + c[i][j] * z[1][j] + kq[i][j] * z[2][j];
            out[2][i] += f * z[2][j] + kq[i][j] * z[1][j];
        }
    }
    out
}

/// Contract the three independent descriptor channels of a local gradient.
#[inline]
fn pair<const N: usize>(a: &[[f64; N]; 3], b: &[[f64; N]; 3]) -> f64 {
    (0..3)
        .map(|i| (0..N).map(|k| a[i][k] * b[i][k]).sum::<f64>())
        .sum()
}

impl Pt2Grid {
    /// Add explicit derivatives of all three density arguments in a
    /// single moving-grid pass. D, P, Q are symmetric AO matrices per spin
    /// or spin-summed for a restricted singlet. Output order [F, K[P]+k[Q,Q]/2, K[Q]] includes only
    /// the XC part at fixed AO matrices. Return the central [a,t] in Eh
    /// for the orbital frame. The two kernels needed after CPKS are
    /// contracted here, so neither four-index grid tensors nor duplicate
    /// derivative evaluations are needed. We use the stationary singlet
    /// functional in the accompanying TDDFT note and the two response
    /// channels of Liu & Liang, JCP 135, 184111 (2011), Eqs. (1)-(11).
    pub(crate) fn state_explicit<const S: usize>(
        &self,
        densities: [[&Mat; 3]; S],
        p: [&Mat; S],
        h: &mut Mat,
        first: [[&mut [Mat]; 3]; S],
    ) -> Result<([[Mat; 2]; S], StateCurvature<'_>)> {
        let (central, changes) = match (S, self.functional.stride()) {
            (1, 4) => {
                let (c, k) = self.state_fixed::<4, 4, S>(densities, p, h, first)?;
                (c, Changes::Gga(k))
            }
            (1, 5) => {
                let (c, k) = self.state_fixed::<5, 5, S>(densities, p, h, first)?;
                (c, Changes::Tau(k))
            }
            (2, 4) => {
                let (c, k) = self.state_fixed::<8, 4, S>(densities, p, h, first)?;
                (c, Changes::Spin(k))
            }
            (2, 5) => {
                let (c, k) = self.state_fixed::<10, 5, S>(densities, p, h, first)?;
                (c, Changes::SpinTau(k))
            }
            _ => anyhow::bail!("invalid excited-state density dimensions"),
        };
        Ok((
            central,
            StateCurvature {
                grid: self,
                changes,
            },
        ))
    }

    /// Reduce the worker contributions in grid order. The returned local
    /// curvature has one row/column per Cartesian density descriptor, with
    /// tau included for both ground and transition density variations.
    fn state_fixed<const N: usize, const D: usize, const S: usize>(
        &self,
        densities: [[&Mat; 3]; S],
        p: [&Mat; S],
        h: &mut Mat,
        mut first: [[&mut [Mat]; 3]; S],
    ) -> Result<([[Mat; 2]; S], Vec<Vec<SingletChange<N>>>)> {
        let n = self.centers.len();
        let nc = self.partition.atom_count() * 3;
        ensure!(
            self.spins == S
                && D == self.functional.stride()
                && N == S * D
                && densities
                    .iter()
                    .flatten()
                    .chain(&p)
                    .all(|a| a.dim() == (n, n))
                && h.dim() == (nc, nc)
                && first
                    .iter()
                    .flatten()
                    .all(|group| group.len() == nc && group.iter().all(|a| a.dim() == (n, n))),
            "invalid excited-state XC nuclear dimensions"
        );
        let _guard = SingleThreadedBlas::acquire();
        let parts: Vec<Part<N, S>> = (0..self.workers)
            .into_par_iter()
            .map(|w| self.state_partial::<N, D, S>(w, densities, p))
            .collect::<Result<_>>()?;
        let mut changes = Vec::with_capacity(self.batches.len());
        let mut central = std::array::from_fn(|_| [Mat::zeros((n, n)), Mat::zeros((n, n))]);
        for part in parts {
            for (dest, m) in central
                .iter_mut()
                .flatten()
                .zip(part.central.into_iter().flatten())
            {
                *dest += &m;
            }

            *h += &part.h;
            for (dest, group) in first
                .iter_mut()
                .flatten()
                .zip(part.first.into_iter().flatten())
            {
                for (a, b) in dest.iter_mut().zip(group) {
                    *a += &b;
                }
            }
            changes.extend(part.changes);
        }
        Ok((central, changes))
    }

    /// Assemble one worker's fixed-AO curvature in Eh/bohr². All nuclear
    /// terms are derivatives of the same SCF quadrature. Derivatives of
    /// normalized Becke weights multiply the unpartitioned base weight,
    /// avoiding division by a screening fraction near zero.
    fn state_partial<const N: usize, const D: usize, const S: usize>(
        &self,
        worker: usize,
        densities: [[&Mat; 3]; S],
        pmat: [&Mat; S],
    ) -> Result<Part<N, S>> {
        let atoms = self.partition.atom_count();
        let nc = 3 * atoms;
        let n = self.centers.len();
        let mut scratch = BeckeHessianScratch::new(atoms);
        let mut out = Part {
            central: std::array::from_fn(|_| [Mat::zeros((n, n)), Mat::zeros((n, n))]),
            h: Mat::zeros((nc, nc)),
            first: std::array::from_fn(|_| std::array::from_fn(|_| vec![Mat::zeros((n, n)); nc])),
            changes: Vec::new(),
        };
        let mut zx = vec![[[0.; N]; 3]; nc];
        let mut ux = vec![0.; nc];
        for b in &self.batches[self.range(worker)] {
            let points = self.grid.batch(b.range());
            let ao = self.basis.spatial_derivatives(points, true);
            let pd = b.descriptor(&self.l, &pmat);
            let qd = b.descriptor(&self.l, &densities.map(|d| d[2]));
            let change = self.functional.singlet_changes::<N>(&b.z, &pd, &qd)?;
            let projected = densities.map(|spin| spin.map(|m| contract(&self.l, m, &b.planes)));
            let mut pot: [Vec<Vec<Descriptor>>; 3] =
                std::array::from_fn(|_| vec![vec![[0.; 10]; b.z.len()]; nc]);
            let mut central = [vec![[0.; 10]; b.z.len()], vec![[0.; 10]; b.z.len()]];
            let mut panels = densities.map(|_| Panels::new::<D>(n, b.z.len()));
            for (p, l) in b.local.full().iter().enumerate() {
                let owner = points.owners[p];
                let o = 3 * owner;
                let base = self.grid.base_weights()[b.start + p];
                let w = points.weights[p];
                let fraction =
                    self.partition
                        .owner_weight_hessian(points.point(p), owner, &mut scratch);
                ensure!(
                    (w - base * fraction).abs() <= 5e-13 * (1. + base.abs()),
                    "singlet quadrature partition changed at point {}",
                    b.start + p
                );
                let (u, coeff) = terms(l, &pd[p], &qd[p], &change[p][1]);
                for j in 0..2 {
                    for k in 0..N {
                        central[j][p][k] = w * coeff[j + 1][k];
                    }
                }
                zx.fill([[0.; N]; 3]);
                // Two AO legs may carry only one spin each. Cross-spin
                // terms first enter when the local kernel acts on zx.
                for s in 0..S {
                    let one: [[f64; D]; 3] =
                        std::array::from_fn(|i| std::array::from_fn(|k| coeff[i][D * s + k]));
                    for (i, &atom) in self.centers.iter().enumerate() {
                        panels[s].set(i, 0, p, jet(&b.planes, i, p), w, &one);
                        if atom == owner {
                            continue;
                        }
                        let c = 3 * atom;
                        let up: [Jet; 3] = std::array::from_fn(|j| jet(&projected[s][j], i, p));
                        // Two derivatives on one AO. Symmetry of each fixed
                        // density gives a factor two. Only the sum of the three
                        // half-transformed potentials enters this contraction.
                        let mut sum = [0.; 4];
                        for j in 0..3 {
                            let v = potential(&one[j], up[j]);
                            for k in 0..4 {
                                sum[k] += v[k];
                            }
                        }
                        for x in 0..3 {
                            let du = first(&ao, (i, p), x, true);
                            panels[s].set(i, x + 1, p, du, w, &one);
                            for j in 0..3 {
                                let a = product(du, up[j]);
                                for k in 0..D {
                                    zx[o + x][j][s * D + k] += 2. * a[k];
                                    zx[c + x][j][s * D + k] -= 2. * a[k];
                                }
                            }
                            for y in 0..=x {
                                let v = 2. * w * dot(second(&ao, (i, p), x, y, true), sum);
                                scatter(&mut out.h, o, c, c, x, y, v);
                                if x != y {
                                    scatter(&mut out.h, o, c, c, y, x, v);
                                }
                            }
                        }
                    }
                }
                // Complete the pointwise product rule for the weight and
                // the local potentials. The AO-AO part is batched below.
                for x in 0..nc {
                    ux[x] = pair(&coeff, &zx[x]);
                    let wx = base * scratch.gradient[x];
                    let dv = potential_changes(l, &change[p], &zx[x]);
                    for j in 0..3 {
                        for i in 0..N {
                            pot[j][x][p][i] = wx * coeff[j][i] + w * dv[j][i];
                        }
                    }
                    for y in 0..=x {
                        let t = base * scratch.hessian[x * nc + y] * u
                            + wx * ux[y]
                            + base * scratch.gradient[y] * ux[x]
                            + w * pair(&dv, &zx[y]);
                        out.h[(x, y)] += t;
                        if x != y {
                            out.h[(y, x)] += t;
                        }
                    }
                }
            }
            for s in 0..S {
                for (coef, dest) in central.iter().zip(&mut out.central[s]) {
                    b.project(&self.l, coef, s, dest);
                }
                panels[s].project(
                    &self.l,
                    points.owners,
                    &self.centers,
                    densities[s],
                    &mut out.first[s],
                    &mut out.h,
                );
                for (group, derivatives) in pot.iter().zip(&mut out.first[s]) {
                    for (a, f) in group.iter().zip(derivatives) {
                        b.project(&self.l, a, s, f);
                    }
                }
            }
            out.changes.push(change);
        }
        Ok(out)
    }
}

impl StateCurvature<'_> {
    /// Complete C[D_x,D_y] and return projected k[Q,D_x] in one sweep,
    /// with C=k[P]+l[Q,Q]/2. D_x is now the actual change of the AO
    /// density matrix from the moving orbital frame. The inputs include
    /// electric-field directions for IR jobs. Only compact contracted
    /// kernels are retained across the orbital solve.
    /// Changes from the AO coefficient motion at each perturbation, and
    /// one projected K[Q,D_x] matrix per spin, evaluated in a single pass.
    pub(crate) fn project_changes<const S: usize>(
        self,
        dx: &[[&Mat; S]],
        h: &mut Mat,
    ) -> Result<[Vec<Mat>; S]> {
        match &self.changes {
            Changes::Gga(k) => self.complete_impl(k, dx, h),
            Changes::Tau(k) => self.complete_impl(k, dx, h),
            Changes::Spin(k) => self.complete_impl(k, dx, h),
            Changes::SpinTau(k) => self.complete_impl(k, dx, h),
        }
    }

    /// Use the same descriptor width for the CPKS density changes, the
    /// integrated potential and both contracted kernels (atomic units).
    fn complete_impl<const N: usize, const S: usize>(
        &self,
        changes: &[Vec<SingletChange<N>>],
        dx: &[[&Mat; S]],
        h: &mut Mat,
    ) -> Result<[Vec<Mat>; S]> {
        let g = self.grid;
        let n = g.centers.len();
        let q = dx.len();
        ensure!(
            g.spins == S && h.dim() == (q, q) && dx.iter().flatten().all(|a| a.dim() == (n, n)),
            "invalid singlet response curvature dimensions"
        );
        let _guard = SingleThreadedBlas::acquire();
        let parts: Vec<_> = (0..g.workers)
            .into_par_iter()
            .map(|w| {
                let mut curv = Mat::zeros((q, q));
                let mut mixed: [Vec<Mat>; S] = std::array::from_fn(|_| vec![Mat::zeros((n, n)); q]);
                for i in g.range(w) {
                    let b = &g.batches[i];
                    let z: Vec<_> = dx.iter().map(|m| b.descriptor(&g.l, m)).collect();
                    let mut pot = vec![[0.; 10]; b.z.len()];
                    for x in 0..q {
                        for (j, [c, kq]) in changes[i].iter().enumerate() {
                            let weight = g.grid.weights()[b.start + j];
                            let a = action(c, &z[x][j], N);
                            pot[j] = action(kq, &z[x][j], N);
                            for v in &mut pot[j][..N] {
                                *v *= weight;
                            }
                            for y in 0..=x {
                                let t = weight * inner(&a, &z[y][j], N);
                                curv[(x, y)] += t;
                                if x != y {
                                    curv[(y, x)] += t;
                                }
                            }
                        }
                        for s in 0..S {
                            b.project(&g.l, &pot, s, &mut mixed[s][x]);
                        }
                    }
                }
                (curv, mixed)
            })
            .collect();
        let mut out: [Vec<Mat>; S] = std::array::from_fn(|_| vec![Mat::zeros((n, n)); q]);
        for (c, m) in parts {
            *h += &c;
            for (v, t) in out.iter_mut().flatten().zip(m.into_iter().flatten()) {
                *v += &t;
            }
        }
        Ok(out)
    }
}
