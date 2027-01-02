//! Static reducible response to arbitrary real one-body perturbations.
//!
//! The second derivative of the stationary RHF-MP2 energy with respect to
//! external scalar potentials is chi, *including* the change of the RHF
//! orbitals (even the frozen ones).  No nuclear integrals are differentiated.
//! Compare the variational MP2 Hessian in Helgaker, Jørgensen and Handy,
//! Theor. Chim. Acta 76, 227 (1989), doi:10.1007/BF00532006.  This file
//! specializes that Lagrangian to a fixed AO basis.  For hundreds of fields
//! the two-electron orbital curvature can be built once, outside the loop.

use super::{
    assembly, orbitals, pairs, prepare_with_reserve, sym, Mat, Model, Mp2Options, Reference,
    RhfOptions, RhfResult, State,
};
use crate::molecule::Molecule;
use anyhow::{ensure, Result};
use ndarray::{s, ArrayView2};

/// Fully relaxed second derivatives for h(f) = h(0) + sum_X f_X O_X.
/// All quantities are in atomic units. For O_X=r_X the electronic dipole
/// polarizability is -chi. For Coulomb-orthonormal perturbations the
/// test-charge interaction is I+chi. The CPHF term is also returned on
/// its own to distinguish orbital relaxation from the second-order terms.
pub struct Mp2StaticResponse {
    pub chi: Mat,
    pub cphf: Mat,
    pub density: Mat,
    pub energy: super::Pt2Energy,
    pub z_residual: f64,
    pub cphf_residual: f64,
    pub cphf_asymmetry: f64,
}

/// Memory in bytes in addition to the ordinary stationary MP2 panels.
/// The largest history stores one *packed* positive-norm doubles vector
/// per field. Account for the field operators, MO changes, residuals,
/// and tiled AO exchange contractions before allocating the CPHF solver.
fn reserve(n: usize, o: usize, na: usize, q: usize) -> Result<usize> {
    let (n, o, na, q) = (n as u128, o as u128, na as u128, q as u128);
    let v = n - o;
    let m = na * v;
    let d = n * na + o * v;
    let size = q * (m * (m + 1) / 2 + 15 * n * n + 3 * d)
        + 12 * q * q
        + 3 * d * d
        + n * v * m
        + n * n * (4 * na * o + 160)
        + 6 * m * m;
    Ok(usize::try_from(8 * size)?)
}

/// Solve a set of fixed, symmetric AO perturbations with exact four-centre
/// RHF and MP2. Columns are independent external fields. Frozen orbitals
/// are omitted from the doubles sum but participate in orbital relaxation.
/// This routine does not use a fitted MP2 potential or a charge Dyson solve.
pub fn closed_shell_mp2_static_response(
    mol: &mut Molecule,
    rhf: &RhfResult,
    options: &RhfOptions,
    pt: &Mp2Options,
    fields: &[Mat],
) -> Result<Mp2StaticResponse> {
    pt.validate()?;
    let n = rhf.molecular_orbitals.nrows();
    let o = rhf.occupied_orbitals;
    let q = fields.len();
    let nf = pt.frozen_occupied_orbitals;
    ensure!(rhf.converged && nf<o && o<n, "Static MP2 response requires a converged, closed-shell reference with active electrons and virtual orbitals");
    ensure!(
        q > 0
            && fields.iter().all(|op| op.dim() == (n, n)
                && op.indexed_iter().all(|((i, j), &v)| v.is_finite()
                    && (op[(j, i)] - v).abs() <= 1.0e-10 * (1. + v.abs()))),
        "Static MP2 response needs finite symmetric one-body operators in the RHF AO basis"
    );
    let model = Model {
        xc: None,
        auxiliary: None,
        os: 1.,
        ss: 1.,
        ax: 1.,
        range: None,
        tol: pt.denominator_tolerance,
        memory: pt.max_memory_mb,
        frozen: vec![(0..nf).collect()],
    };
    let r = Reference::restricted(mol, rhf, options)?;
    let (state, mut ops) = prepare_with_reserve(
        mol,
        &r,
        options,
        &model,
        &[&rhf.orbital_energies],
        false,
        reserve(n, o, o - nf, q)?,
    )?;
    let zero = || vec![Mat::zeros((n, n)); q];
    let bare = orbitals::Bare {
        overlap: zero(),
        fock: vec![fields.to_vec()],
        kd: vec![zero()],
    };
    let (motions, _, cphf_residual) = orbitals::displacements(&r, &state.spins, &mut ops, &bare)?;
    // Form the CPHF susceptibility independently as Tr(O_X P_Y).
    // Check reciprocity *before* constructing the symmetric MP2 Hessian.
    let cap = |x: usize, a: &Mat, b: &mut Mat| {
        for (u, &w) in b.row_mut(x).iter_mut().zip(a) {
            *u = w;
        }
    };
    let mut ff = Mat::zeros((q, n * n));
    let mut pp = Mat::zeros((q, n * n));
    for (x, m) in motions.iter().enumerate() {
        cap(x, &fields[x], &mut ff);
        cap(x, &m.p[0], &mut pp);
    }
    let cphf = r.l.matmul_views(ff.view(), pp.t());
    drop(ff);
    drop(pp);
    let cphf_asymmetry = (&cphf - &cphf.t())
        .iter()
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    ensure!(
        cphf.iter().all(|v| v.is_finite()) && cphf_asymmetry < 1.0e-6,
        "CPHF response failed reciprocity ({cphf_asymmetry:.3e})"
    );
    let chi = curvature(&r, &state, &ops, &bare, &motions)?;
    ensure!(
        chi.iter().all(|v| v.is_finite()),
        "nonfinite Static MP2 response susceptibility"
    );
    Ok(Mp2StaticResponse {
        chi,
        cphf: sym(&cphf),
        density: state.total,
        energy: state.energy,
        z_residual: state.adj.residual,
        cphf_residual,
        cphf_asymmetry,
    })
}

/// Apply the square root of the restricted spin metric 4I - 2P_ab.
/// P_ab exchanges the two virtual labels. Its even and odd eigenspaces
/// have weights 2 and 6.  B_{ia,jb}=B_{jb,ia}, so multiplication by sqrt(2)
/// off the diagonal preserves the Frobenius norm when packing.  The
/// doubles contribution is then one negative Gram matrix in field space.
fn packed_driving(b: &Mat, v: usize, row: ndarray::ArrayViewMut1<'_, f64>) {
    let a = (2f64.sqrt() + 6f64.sqrt()) * 0.5;
    let d = (2f64.sqrt() - 6f64.sqrt()) * 0.5;
    let mut it = row.into_iter();
    for p in 0..b.nrows() {
        for t in 0..=p {
            let z = a * b[(p, t)] + d * b[(p / v * v + t % v, t / v * v + p % v)];
            *it.next().unwrap() = if p == t {
                z
            } else {
                z * std::f64::consts::SQRT_2
            };
        }
    }
}

/// For fixed basis fields the only changes of C_v are C_o U_ov.
/// Work in the coordinates (dC_{mu i}, U_{k a}) with active i, all occupied
/// k, and virtual a. The tensors below contract the first and second
/// derivatives of the transition densities without a four-index MO tensor.
struct OrbitalPairs {
    /// (mu a|jb), first occupied orbital not yet transformed.
    va: Mat,
    /// (ik|jb), with i active, k occupied.
    oo: Mat,
    /// Second derivative of H:(M^t g M) in the two sets of coordinates.
    k: Mat,
}

/// Restore one symmetric potential panel V_{mu nu,t} from packed AO
/// pair entries. There are no multiplicities in a one-body potential.
fn expand(n: usize, v: &Mat, mu: usize) -> Mat {
    let mut block = Mat::zeros((n, v.ncols()));
    for nu in 0..n {
        block.row_mut(nu).assign(&v.row(pairs::pair(mu, nu)));
    }
    block
}

impl OrbitalPairs {
    /// Build the fixed ERI part of the orbital Hessian. K has the blocks
    /// K_{i mu,j nu}=2 sum_ab H_{ia,jb}(mu a|nu b),
    /// K_{i mu,k a}=2 sum_jb H_{ib,ja}(mu b|jk) + sum_nu C_{nu k} J_{mu nu,ia},
    /// K_{k a,l b}=2 sum_ij H_{ia,jb}(ik|jl), J=2 g M H.
    /// The mixed J term differentiates both orbitals of one transition.
    fn build(r: &Reference, state: &State, ops: &orbitals::Response) -> Result<Self> {
        let panels = state
            .panels
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("static properties need explicit pair panels"))?;
        let s = &state.spins[0];
        let (n, o, v, h) = (s.n, s.o, s.nv, &state.doubles.h);
        let ni = s.active.len();
        let m = ni * v;
        let d = ni * n;
        let c = r.spins[0].c;
        let cv = c.slice(s![.., o..]);
        let co = c.slice(s![.., ..o]);
        let mut va = Mat::zeros((n, v * m));
        let mut oo = Mat::zeros((ni * o, m));
        let mut k = Mat::zeros((d + o * v, d + o * v));
        let mut b = Mat::zeros((pairs::pair(n, 0), ni * o));
        for mu in 0..n {
            let t = expand(n, &panels.potential, mu);
            let block = r.l.matmul_views(cv.t(), t.view());
            for a in 0..v {
                va.slice_mut(s![mu, a * m..(a + 1) * m])
                    .assign(&block.row(a));
            }
            let occ = r.l.matmul_views(co.t(), t.view());
            for (i, &oi) in s.active.iter().enumerate() {
                oo.slice_mut(s![i * o..(i + 1) * o, ..])
                    .scaled_add(c[(mu, oi)], &occ);
                for nu in 0..=mu {
                    let p = pairs::pair(mu, nu);
                    for l in 0..o {
                        b[(p, i * o + l)] = c[(mu, oi)] * c[(nu, l)]
                            + if mu == nu {
                                0.
                            } else {
                                c[(nu, oi)] * c[(mu, l)]
                            };
                    }
                }
            }
            let j =
                r.l.matmul_views(co.t(), expand(n, &panels.pair_gradient, mu).view());
            for i in 0..ni {
                for l in 0..o {
                    k.slice_mut(s![i * n + mu, d + l * v..d + (l + 1) * v])
                        .assign(&j.slice(s![l, i * v..(i + 1) * v]));
                }
            }
        }
        let pot = super::apply_pairs(r, ops, None, &b)?;
        let g = r.l.matmul_views(b.t(), pot.view());
        // A single GEMM evaluates all sum_jb H_{ib,ja}(mu b|jk) for
        // each active i by reshaping H to (j b,a).
        let mut vb = Mat::zeros((n * o, m));
        for mu in 0..n {
            let t = r.l.matmul_views(cv.t(), expand(n, &pot, mu).view());
            for l in 0..o {
                for j in 0..ni {
                    vb.slice_mut(s![mu * o + l, j * v..(j + 1) * v])
                        .assign(&t.column(j * o + l));
                }
            }
        }
        for i in 0..ni {
            let hx = Mat::from_shape_fn((m, v), |(jb, a)| h[(i * v + jb % v, jb / v * v + a)]);
            let t = r.l.matmul(&vb, &hx);
            for mu in 0..n {
                for l in 0..o {
                    k.slice_mut(s![i * n + mu, d + l * v..d + (l + 1) * v])
                        .scaled_add(2., &t.row(mu * o + l));
                }
            }
        }
        for ii in 0..d {
            for jj in d..k.ncols() {
                k[(jj, ii)] = k[(ii, jj)];
            }
        }
        let mut densities = Mat::zeros((n * n, ni * ni));
        for i in 0..ni {
            for j in 0..ni {
                let hij = h.slice(s![i * v..(i + 1) * v, j * v..(j + 1) * v]);
                let tmp = r.l.matmul_views(cv, hij);
                let density = r.l.matmul_views(tmp.view(), cv.t());
                for (u, &x) in densities.column_mut(i * ni + j).iter_mut().zip(&density) {
                    *u = x;
                }
                for l in 0..o {
                    for t in 0..o {
                        k.slice_mut(s![d + l * v..d + (l + 1) * v, d + t * v..d + (t + 1) * v])
                            .scaled_add(2. * g[(i * o + l, j * o + t)], &hij);
                    }
                }
            }
        }
        // Tile the exchange supermatrix. Neither its n^4 entries nor
        // a perturbed AO ERI array for any field need to be retained.
        let eri = ops.kernel.packed().ok_or_else(|| {
            anyhow::anyhow!("Static MP2 response needs the four-centre RHF integrals")
        })?;
        for start in (0..n * n).step_by(96) {
            let rows = (n * n - start).min(96);
            let block = Mat::from_shape_fn((rows, n * n), |(row, col)| {
                let x = start + row;
                eri.get_pair(pairs::pair(x / n, col / n), pairs::pair(x % n, col % n))
            });
            let y = r.l.matmul(&block, &densities);
            for row in 0..rows {
                let x = start + row;
                for i in 0..ni {
                    for j in 0..ni {
                        k[(i * n + x / n, j * n + x % n)] = 2. * y[(row, i * ni + j)];
                    }
                }
            }
        }
        Ok(Self { va, oo, k })
    }

    /// The change of one leg of (ia|jb) is dC_{mu i}(mu a|jb)
    /// + U_{ka}(ik|jb). Add its transpose for the other leg.
    fn change(&self, r: &Reference, dx: ArrayView2<'_, f64>, u: ArrayView2<'_, f64>) -> Mat {
        let (ni, o, v) = (dx.nrows(), u.nrows(), u.ncols());
        let m = ni * v;
        let x = r.l.matmul_views(dx, self.va.view());
        let mut z = Mat::zeros((m, m));
        for i in 0..ni {
            let b =
                r.l.matmul_views(u.t(), self.oo.slice(s![i * o..(i + 1) * o, ..]));
            let q = x.row(i);
            let mut rows = z.slice_mut(s![i * v..(i + 1) * v, ..]);
            rows.assign(&q.into_shape((v, m)).unwrap());
            rows += &b;
        }
        &z + &z.t()
    }
}

/// Assemble the orbital, fixed-doubles and amplitude-relaxation terms.
/// The Hessian is symmetric by construction. Check independent density
/// differences to detect a common sign or factor error in both triangles.
fn curvature(
    r: &Reference,
    state: &State,
    ops: &orbitals::Response,
    bare: &orbitals::Bare,
    motions: &[orbitals::Motion],
) -> Result<Mat> {
    let q = motions.len();
    let s = &state.spins[0];
    let (n, o, v, m) = (s.n, s.o, s.nv, s.len());
    let ni = s.active.len();
    let d = n * ni;
    let mut geo = Mat::zeros((q, d + o * v));
    let mut u = Mat::zeros((q, n * n));
    let mut w = Mat::zeros((q, n * n));
    let mut amps = Mat::zeros((q, m * (m + 1) / 2));
    let op = OrbitalPairs::build(r, state, ops)?;
    for (x, mi) in motions.iter().enumerate() {
        let rot = &mi.u[0];
        let weight = assembly::orbital_weight(r, &state.adj, bare, x, mi, 0);
        for (a, &z) in u.row_mut(x).iter_mut().zip(rot) {
            *a = z;
        }
        for (a, &z) in w.row_mut(x).iter_mut().zip(&weight) {
            *a = z;
        }
        let da =
            r.l.matmul_views(r.spins[0].c.view(), rot.slice(s![.., ..o]));
        for (i, &oi) in s.active.iter().enumerate() {
            geo.slice_mut(s![x, i * n..(i + 1) * n])
                .assign(&da.column(oi));
        }
        let dv = rot.slice(s![..o, o..]);
        for l in 0..o {
            geo.slice_mut(s![x, d + l * v..d + (l + 1) * v])
                .assign(&dv.row(l));
        }
        let occ = geo.slice(s![x, ..d]).into_shape((ni, n))?;
        let dg = op.change(r, occ, dv);
        let b = state.doubles.driving(r, &state.spins, &mi.fmo, dg);
        packed_driving(&b, v, amps.row_mut(x));
    }
    let wu = r.l.matmul_views(w.view(), u.t());
    let mut h = &wu + &wu.t();
    h += &r.l.matmul_views(r.l.matmul(&geo, &op.k).view(), geo.t());
    h -= &r.l.matmul_views(amps.view(), amps.t());
    Ok(sym(&h))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::correlation::mp2::closed_shell_mp2;
    use crate::hamiltonian::hartree_fock::restricted_hartree_fock;
    use crate::properties::dipolemoment::ao_dipole_matrices;

    /// A mixed field exercises the off-diagonal entries of the response.
    /// The reference is a fresh RHF and canonical MP2 energy at each sign.
    /// A spatially constant potential shifts all orbitals equally and its
    /// derivatives with respect to any second potential must vanish.
    #[test]
    fn mp2_static_response_matches_field_curvatures() -> Result<()> {
        let water = || {
            Molecule::new(
                "3
water
O 0.02 0.03 0.07
H 0.75 0.13 0.56
H -0.81 -0.11 0.53
",
            )
            .basis("6-31g")
        };
        let o = RhfOptions {
            energy_tolerance: 1e-13,
            density_tolerance: 1e-11,
            orbital_gradient_tolerance: 1e-11,
            max_memory_mb: 1024,
            eri_screening_tolerance: 0.,
            verbosity: 0,
            ..Default::default()
        };
        let mut m = water();
        let rhf = restricted_hartree_fock(&mut m, &o)?;
        let mut fields = ao_dipole_matrices(&mut m, o.basis_representation)?.to_vec();
        fields.push(rhf.overlap.clone());
        for nf in 0..=1 {
            let pt = Mp2Options {
                frozen_occupied_orbitals: nf,
                max_memory_mb: 1024,
                verbosity: 0,
                ..Default::default()
            };
            let res = closed_shell_mp2_static_response(&mut m, &rhf, &o, &pt, &fields)?;
            assert!(res.cphf_asymmetry < 1e-8);
            assert!(res.chi.row(3).iter().all(|z| z.abs() < 1e-8));
            let base = closed_shell_mp2(&rhf, &pt)?.total_energy;
            assert!((base - res.energy.total).abs() < 1e-9);
            for dir in [[1., 0., 0.], [0.2, 0.4, -0.7], [0., 0., 1.]] {
                let energies = |h: f64| -> Result<[f64; 2]> {
                    let mut v = water();
                    v.method.elec_field = dir.map(|u| h * u);
                    let ref1 = restricted_hartree_fock(&mut v, &o)?;
                    Ok([
                        ref1.total_energy,
                        closed_shell_mp2(&ref1, &pt)?.total_energy,
                    ])
                };
                let h = 2e-4;
                let plus = energies(h)?;
                let minus = energies(-h)?;
                for (idx, (ref0, chi)) in [(rhf.total_energy, &res.cphf), (base, &res.chi)]
                    .iter()
                    .enumerate()
                {
                    let finite = (plus[idx] + minus[idx] - 2. * ref0) / (h * h);
                    let mut direct = 0.;
                    for i in 0..3 {
                        for j in 0..3 {
                            direct += dir[i] * dir[j] * chi[(i, j)];
                        }
                    }
                    assert!(
                        (finite - direct).abs() < 2e-5,
                        "frozen={nf}, channel={idx}, analytic={direct}, finite={finite}"
                    );
                }
            }
        }
        Ok(())
    }
}
