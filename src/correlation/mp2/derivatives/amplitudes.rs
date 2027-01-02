//! Stationary doubles functional in a noncanonical, orthonormal MO frame.
//!
//! Use the orbital-invariant formulation of Pulay and Saebø, Theor. Chim.
//! Acta 69, 357 (1986), doi:10.1007/BF00526697, and the variational Hessian
//! of Helgaker, Jørgensen and Handy, Theor. Chim. Acta 76, 227 (1989),
//! doi:10.1007/BF00532006. Spin resolution follows Stanton, Gauss and
//! Bartlett, Chem. Phys. Lett. 195 (1992), doi:10.1016/0009-2614(92)86135-5.
//!
//! Use rows p=(spin,i,a), with active occupied i and virtual a, and the
//! positive gap convention d_p=eps_a-eps_i. In this basis G_pq=(ia|jb).
//! The doubles operator is D(T)=d T + T d^t, d=I_o ⊗ F_vv - F_oo^t ⊗ I_v.
//! Only at the base geometry is d diagonal. The stationary functional
//! ```text
//! L2 = <H,G> + <H,D(T)>/2,       H=A(T),    D(T)=-G
//! ```
//! uses a self-adjoint spin projector A including the spin-component
//! coefficients. Ordered alpha-beta and beta-alpha blocks are both present.
//! Its value is <H,G>/2. The density derivative is <H,D(dF)T>/2. Eliminating
//! T_X gives the Schur complement -<A(B_X),D^{-1} B_Y>, where
//! B_X=G_X+D(F_X)T with the fully moving MO Fock matrix. This construction
//! never divides by two occupied or two virtual orbital energies.

use super::{sym, Mat, Model, Reference, Spin};
use anyhow::{ensure, Result};
use ndarray::{s, Array2};

/// Canonical amplitudes, adjoints, and denominators in hartree. The two
/// energy components already include the requested OS and SS coefficients.
pub(super) struct Doubles {
    pub t: Mat,
    pub h: Mat,
    gap: Vec<f64>,
    pub os: f64,
    pub ss: f64,
}

/// Apply the spin projector to the symmetric, ordered pair matrix. In a
/// restricted calculation A=2[c_os I+c_ss(I-P_ab)]. An equal-spin UHF
/// block has A=c_ss(I-P_ab), while a mixed-spin block has A=c_os I.
/// Exchange of the virtual labels keeps all denominators unchanged.
fn project(spins: &[Spin], model: &Model, x: &Mat) -> Mat {
    let mut h = x * (if spins.len() == 1 { 2. } else { 1. } * model.os);
    for s in spins {
        let w = if spins.len() == 1 { 2. } else { 1. };
        for i in 0..s.active.len() {
            for j in 0..s.active.len() {
                let p = s.start + i * s.nv;
                let q = s.start + j * s.nv;
                for a in 0..s.nv {
                    for b in 0..s.nv {
                        let os = if spins.len() == 1 {
                            model.os * x[(p + a, q + b)]
                        } else {
                            0.
                        };
                        h[(p + a, q + b)] =
                            w * (os + model.ss * (x[(p + a, q + b)] - x[(p + b, q + a)]));
                    }
                }
            }
        }
    }
    h
}

impl Doubles {
    /// Solve the unperturbed canonical equation for both spin sectors.
    /// All active denominators must describe a gapped reference. An empty
    /// active space is a zero correction, including for a one-electron reference.
    pub fn new(spins: &[Spin], model: &Model, g: &Mat) -> Result<Self> {
        let mut gap = Vec::with_capacity(g.nrows());
        for s in spins {
            for &i in &s.active {
                for a in s.o..s.n {
                    gap.push(s.eps[a] - s.eps[i]);
                }
            }
        }
        ensure!(
            gap.iter().all(|d| d.is_finite() && 2. * d > model.tol),
            "PT2 derivatives need a finite positive active gap and denominators above {:.3e} Eh",
            model.tol
        );
        let t = Array2::from_shape_fn(g.dim(), |(p, q)| -g[(p, q)] / (gap[p] + gap[q]));
        let h = project(spins, model, &t);
        let total = 0.5 * super::dot(&h, g);
        let os = if spins.len() == 1 {
            model.os * super::dot(&t, g)
        } else {
            let b = spins[1].start;
            model.os
                * t.slice(s![..b, b..])
                    .iter()
                    .zip(g.slice(s![..b, b..]))
                    .map(|(x, y)| x * y)
                    .sum::<f64>()
        };
        ensure!(
            total.is_finite() && os.is_finite(),
            "non-finite PT2 response amplitudes"
        );
        Ok(Self {
            t,
            h,
            gap,
            os,
            ss: total - os,
        })
    }

    /// Differentiate the two Fock blocks in D. The two pair indices give
    /// identical contractions and cancel the half in L2. Only connected
    /// occupied and virtual blocks are present before solving the Z vector.
    pub fn densities(&self, r: &Reference, spins: &[Spin]) -> Vec<Mat> {
        spins
            .iter()
            .map(|s| {
                let mut d = Mat::zeros((s.n, s.n));
                if s.len() == 0 {
                    return d;
                }
                // Only two partial traces of H T^t enter the density.
                // Fuse the shared virtual and spectator pair indices for
                // D_ij; for D_ab contract each occupied slice directly.
                // Avoid both an (ov)^2 temporary and its O((ov)^3) build.
                let shape = (s.active.len(), s.nv * self.t.ncols());
                let h = self.h.slice(s![s.range(), ..]);
                let t = self.t.slice(s![s.range(), ..]);
                let occupied = r.l.matmul_views(
                    h.into_shape(shape).unwrap(),
                    t.into_shape(shape).unwrap().t(),
                );
                for (i, &oi) in s.active.iter().enumerate() {
                    for (j, &oj) in s.active.iter().enumerate() {
                        d[(oi, oj)] = -occupied[(i, j)];
                    }
                    let rows = i * s.nv..(i + 1) * s.nv;
                    let block =
                        r.l.matmul_views(h.slice(s![rows.clone(), ..]), t.slice(s![rows, ..]).t());
                    let mut virtuals = d.slice_mut(s![s.o.., s.o..]);
                    virtuals += &block;
                }
                sym(&d)
            })
            .collect()
    }

    /// Form B_X / sqrt(d_p+d_q) for one nuclear or field perturbation.
    /// Apply the two one-index Fock transforms as BLAS products. This
    /// includes intra-space couplings at degeneracies and costs O(N^5)
    /// per direction even when many virtual orbitals are retained.
    pub fn driving(&self, r: &Reference, spins: &[Spin], f: &[Mat], mut dg: Mat) -> Mat {
        let m = self.t.nrows();
        let mut left = Mat::zeros((m, m));
        for (s, fx) in spins.iter().zip(f) {
            if s.len() == 0 {
                continue;
            }
            let occ = Array2::from_shape_fn((s.active.len(), s.active.len()), |(i, j)| {
                fx[(s.active[j], s.active[i])]
            });
            let rows = self.t.slice(s![s.range(), ..]);
            let shift = r.l.matmul_views(
                occ.view(),
                rows.into_shape((s.active.len(), s.nv * m)).unwrap(),
            );
            for i in 0..s.active.len() {
                let p = s.start + i * s.nv;
                let mut block = r.l.matmul_views(
                    fx.slice(s![s.o.., s.o..]),
                    self.t.slice(s![p..p + s.nv, ..]),
                );
                block -= &shift.row(i).into_shape((s.nv, m)).unwrap();
                left.slice_mut(s![p..p + s.nv, ..]).assign(&block);
            }
        }
        dg += &left;
        dg += &left.t();
        for ((p, q), value) in dg.indexed_iter_mut() {
            *value /= (self.gap[p] + self.gap[q]).sqrt();
        }
        dg
    }

    /// One row of the amplitude Schur complement. B_X is symmetric
    /// under the simultaneous (spin,i,a) <-> (spin,j,b) interchange even
    /// for unequal alpha and beta spaces. Store its unique pairs only.
    /// Contract each off-diagonal entry with the sum of the two adjoint
    /// entries. The spin projector is self-adjoint and commutes with
    /// transposition, so this preserves signed same-spin coefficients,
    /// including negative values. The average removes roundoff in the two
    /// ways of forming the symmetric first-order integral.
    ///
    /// Electric perturbations follow the nuclear ones. Only the nuclear
    /// and nuclear-field blocks enter the Hessian and IR intensities.
    /// Discard each electric row after contracting it against nuclear B_Y.
    pub fn relax(
        spins: &[Spin],
        model: &Model,
        b: Mat,
        history: &mut Vec<Vec<f64>>,
        nuclear: bool,
    ) -> Vec<f64> {
        use rayon::prelude::*;
        let n = b.nrows();
        let size = n * (n + 1) / 2;
        let adjoint = project(spins, model, &b);
        let mut weight = Vec::with_capacity(size);
        let mut row = if nuclear {
            Vec::with_capacity(size)
        } else {
            Vec::new()
        };
        for i in 0..n {
            for j in 0..i {
                weight.push(-(adjoint[(i, j)] + adjoint[(j, i)]));
                if nuclear {
                    row.push(0.5 * (b[(i, j)] + b[(j, i)]));
                }
            }
            weight.push(-adjoint[(i, i)]);
            if nuclear {
                row.push(b[(i, i)]);
            }
        }
        drop((b, adjoint));
        if nuclear {
            history.push(row);
        }
        // Each scalar product has a fixed order independent of the team.
        let contract = |r: &Vec<f64>| {
            debug_assert_eq!(r.len(), weight.len());
            r.iter().zip(&weight).map(|(x, y)| x * y).sum()
        };
        if size.saturating_mul(history.len()) > 262144 {
            history.par_iter().map(contract).collect()
        } else {
            history.iter().map(contract).collect()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Compare the three Cartesian rows and all their mixed derivatives
    /// with the ordered-pair expression. Unequal spin blocks exercise the
    /// cross-spin factor of two. Negative c_ss excludes a square-root
    /// weighting of a potentially indefinite doubles functional.
    #[test]
    fn packed_doubles_matches_ordered_pairs_for_signed_and_sos_weights() {
        let spin = |start, o, nv| Spin {
            n: o + nv,
            o,
            nv,
            eps: vec![],
            frozen: vec![0],
            active: (1..o).collect(),
            start,
        };
        for spins in [vec![spin(0, 3, 3)], vec![spin(0, 3, 3), spin(6, 2, 4)]] {
            let n = spins.iter().map(Spin::len).sum::<usize>();
            let b: Vec<_> = (0..6)
                .map(|k| {
                    Mat::from_shape_fn((n, n), |(i, j)| {
                        (((k + 2) * (i + j + 3) + i * j) % 17) as f64 / 19. - 0.5
                    })
                })
                .collect();
            for ss in [-0.3, 0., 0.56] {
                let model = Model {
                    os: 0.71,
                    ss,
                    ax: 0.5,
                    range: None,
                    tol: 1e-10,
                    memory: 4096,
                    frozen: vec![vec![0]; spins.len()],
                    auxiliary: None,
                    xc: None,
                };
                let mut history = Vec::new();
                for (i, buf) in b.iter().enumerate() {
                    let actual = Doubles::relax(&spins, &model, buf.clone(), &mut history, i < 3);
                    assert_eq!(actual.len(), (i + 1).min(3));
                    assert_eq!(history.len(), actual.len());
                    let projected = project(&spins, &model, buf);
                    for (j, &got) in actual.iter().enumerate() {
                        let expect = -super::super::dot(&projected, &b[j]);
                        assert!(
                            (got - expect).abs() < 2e-13,
                            "row {i}, column {j}, ss {ss}: {got} vs {expect}"
                        );
                        assert_eq!(history[j].len(), n * (n + 1) / 2);
                    }
                }
            }
        }
    }
}
