//! Moving orthonormal MO frame for the stationary TDDFT Lagrangian.
//!
//! Use C(R) = C [C^T S(R) C]^(-1/2) exp(K(R)). The metric factor
//! multiplies the rotation on the left. With diagonal occupied/virtual
//! rotation blocks zero, this gauge requires no divisions by differences
//! between two occupied or two virtual eigenvalues. See the accompanying
//! TDDFT Hessian derivation, section on overlap and orbital transport.

use super::*;

/// Four AO or MO matrices ordered D, P, Q, R. The first three are
/// symmetric. Both R and its conjugate potential are antisymmetric.
pub(super) type Channels = [Mat; 4];

/// Frobenius inner product. The transpose in tr(A^T B) matters for R.
pub(super) fn dot(a: &Mat, b: &Mat) -> f64 {
    debug_assert_eq!(a.dim(), b.dim());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Contravariant transformation from MO density to AO density.
pub(super) fn ao(c: &Mat, m: &Mat) -> Mat {
    c.dot(m).dot(&c.t())
}

/// Covariant transformation from AO operator to the central MO frame.
pub(super) fn mo(c: &Mat, w: &Mat) -> Mat {
    c.t().dot(w).dot(c)
}

/// Symmetric (p) or antisymmetric (n) transition block from an ia array.
pub(super) fn transition(x: &Mat, sign: f64) -> Mat {
    let (o, v) = x.dim();
    let mut m = Mat::zeros((o + v, o + v));
    m.slice_mut(s![..o, o..]).assign(x);
    m.slice_mut(s![o.., ..o]).scaled_add(sign, &x.t());
    m
}

/// Central stationary matrices in the orthonormal reference basis.
/// g = sum_i W_i M_i^T gives the coefficient 2g of C^{-1} dC.
pub(super) struct Frame {
    pub m: Channels,
    pub w: Channels,
    pub g: Mat,
}

/// First changes in the frame and four AO densities at fixed p,n,Z.
/// Products with g and W cache all O(nao^3) work once per perturbation.
pub(super) struct Motion {
    pub a: Mat,
    pub changes: Channels,
    s: Mat,
    k: Mat,
    sg: Mat,
    kg: Mat,
    cross: Mat,
}

/// First AO density variation at fixed MO coefficients of the density.
pub(super) fn change(c: &Mat, a: &Mat, m: &Mat) -> Mat {
    ao(c, &(a.dot(m) + m.dot(&a.t())))
}

/// Differentiate a covariant operator in the moving frame. The first
/// argument is the central MO matrix, the second is the AO derivative.
pub(super) fn transport(c: &Mat, w: &Mat, wx: &Mat, a: &Mat) -> Mat {
    mo(c, wx) + a.t().dot(w) + w.dot(a)
}

impl Frame {
    /// Build the coefficient of the Pulay term in the stationary frame,
    /// g = sum W_i M_i^T, separately on each spin. Matrices D, P, Q and
    /// R are in the orthonormal MO basis and W carries energy units.
    pub fn from_channels(m: Channels, w: Channels) -> Self {
        let mut g = Mat::zeros(m[0].dim());
        for (u, v) in w.iter().zip(&m) {
            g += &u.dot(&v.t());
        }
        Self { m, w, g }
    }

    /// Build the full metric and occupied-virtual orbital tangent.
    /// Positive ia amplitudes mix virtual a into occupied i.
    pub fn motion(&self, c: &Mat, s: Mat, rot: &Mat) -> Motion {
        let k = transition(rot, -1.) * (-1.);
        let a = &k - &s * 0.5;
        let changes = std::array::from_fn(|i| change(c, &a, &self.m[i]));
        let mut cross = Mat::zeros(c.dim());
        for (w, m) in self.w.iter().zip(&self.m) {
            cross += &w.t().dot(&a).dot(m);
        }
        let sg = s.t().dot(&self.g);
        let kg = k.t().dot(&self.g);
        Motion {
            a,
            changes,
            s,
            k,
            sg,
            kg,
            cross,
        }
    }
}

/// Ordered part of sum_i W_i:M_i,xy. Add the value with x and y
/// interchanged. The explicit -S_xy/2 is already included by the
/// one-electron integral contraction with sym(g). No K_xy is needed
/// once the orbital Lagrangian is stationary.
pub(super) fn curvature(x: &Motion, y: &Motion) -> f64 {
    0.75 * dot(&x.sg, &y.s) - dot(&x.sg, &y.k) + dot(&x.kg, &y.k) + dot(&x.cross, &y.a)
}

/// The symmetric metric change of either spin induces potentials on
/// *both* spins. Solve all directions, including electric fields, with
/// one factorization in the independent occupied-virtual rotation space.
pub(super) fn cpks<const S: usize>(
    r: &Reference,
    frame: &[Frame; S],
    op: &Operators<'_>,
    plus: Option<&Mat>,
    overlap: &[Mat],
    fock: [&[Mat]; S],
) -> Result<(Vec<[Motion; S]>, f64, usize)> {
    let q = fock[0].len();
    let mut rhs = Mat::zeros((r.nrot, q));
    let mut metric = Vec::with_capacity(q);
    for x in 0..q {
        let sx = std::array::from_fn::<_, S, _>(|s| {
            let c = r.spins[s].c;
            overlap
                .get(x)
                .map_or_else(|| Mat::zeros((c.ncols(), c.ncols())), |v| mo(c, v))
        });
        let metric_change = sx.each_ref().map(|v| v * (-0.5));
        let mut bare = fock.map(|v| v[x].clone());
        if x < overlap.len() {
            let dx = std::array::from_fn::<_, S, _>(|s| {
                change(r.spins[s].c, &metric_change[s], &frame[s].m[0])
            });
            for (u, k) in bare.iter_mut().zip(op.kernel(dx.each_ref())?) {
                *u += &k;
            }
        }
        let mut offset = 0;
        for s in 0..S {
            let a = &r.spins[s];
            let f = transport(a.c, &frame[s].w[1], &bare[s], &metric_change[s]);
            for i in 0..a.occ {
                for j in a.occ..a.c.ncols() {
                    rhs[(offset, x)] = -f[(i, j)];
                    offset += 1;
                }
            }
        }
        metric.push(sx);
    }
    let (k, res, steps) = if let Some(plus) = plus {
        let (k, res) = if op.triplet {
            let even = response::Sector::Charge;
            let (k, d) = response::solve(
                &r.l,
                &even.matrix(plus),
                &even.project(rhs, r.nrot),
                "charge CPKS",
            )?;
            (even.expand(k), d)
        } else {
            response::solve(&r.l, plus, &rhs, "ground-state CPKS")?
        };
        (k, res, 0)
    } else {
        super::matrix_free::cpks(r, op, rhs)?
    };
    let motion = metric
        .into_iter()
        .enumerate()
        .map(|(x, sx)| {
            let mut offset = 0;
            std::array::from_fn(|s| {
                let a = &r.spins[s];
                let v = a.c.ncols() - a.occ;
                let rot = Mat::from_shape_fn((a.occ, v), |(i, j)| k[(offset + i * v + j, x)]);
                offset += rot.len();
                frame[s].motion(a.c, sx[s].clone(), &rot)
            })
        })
        .collect();
    Ok((motion, res, steps))
}
