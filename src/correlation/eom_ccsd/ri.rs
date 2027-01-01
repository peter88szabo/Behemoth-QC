//! Resolution of the identity for the active-space CCSD Hamiltonian.
//!
//! Use the density-fitting construction of C. Hättig, A. Hellweg and A. Köhn,
//! Mol. Phys. 104, 627 (2006), Eqs. 2–4. In chemists' notation
//!
//!   (pr|qs) ≃ sum_P X[pr,P] Y[qs,P],  X[pr,P]=(pr|P),  Y = X V^+.
//!
//! V is the Coulomb metric. Both legs are needed in the stationary graph.
//! The derivative of V^+ belongs to the common fitted orbital Lagrangian
//! (cc2::fit). The CCSD residual itself remains the complete polynomial.
//! See J. F. Stanton and R. J. Bartlett, JCP 98, 7029 (1993).
use super::{
    integrals::pair,
    tensor::{Builder, Tensor},
};
use crate::correlation::cc2::{
    driver::Fit,
    plan::{view, Id, Panels, RiLadder},
};
use crate::correlation::mp2::derivatives::canonical::ri::transform;
use crate::hamiltonian::hartree_fock::hessian::Reference;
use crate::integrals::{
    cholesky_eri::CholeskyFactors, ri_auxiliary_basis::RiAuxiliaryBasis,
    ri_metric::CoulombMetricFactor, ri_three_center::build_ri_coulomb_integrals,
};
use crate::molecule::Molecule;
use anyhow::{ensure, Result};
use ndarray::Array2;

/// One AO integral build supplies both programs. The ground solver reads
/// whitened AO factors. The response retains unwhitened MO factors so its
/// derivatives do not depend on a particular square-root gauge. The frozen
/// core enters the orbital adjoint even when it is absent from T and R.
pub(super) fn prepare(
    mol: &Molecule,
    r: &Reference,
    aux: RiAuxiliaryBasis,
) -> Result<(Fit, CholeskyFactors)> {
    let raw = build_ri_coulomb_integrals(mol, &aux, aux.representation())?;
    let metric = CoulombMetricFactor::factor(&raw.metric)?;
    let rows = raw.three_center.pair_matrix();
    ensure!(
        raw.three_center.number_of_aos() == r.nao(),
        "RI-EOM-CCSD AO representation mismatch"
    );
    let mut vectors = Array2::zeros((rows.nrows(), metric.rank()));
    metric.whiten_rows_into(rows, vectors.view_mut())?;
    let t = transform(r, rows, false);
    let factors = CholeskyFactors {
        number_of_aos: r.nao(),
        vectors,
        threshold: 0.,
        pivots: Vec::new(),
        auxiliary_basis: Some(aux.name().to_owned()),
    };
    Ok((Fit { aux, metric, t }, factors))
}

/// Indices of the ordered oo, ov and vv blocks in each integral factor.
/// The order of an AO pair inside each row is physically immaterial.
#[derive(Clone, Copy)]
pub(super) struct Factors {
    ids: [[Id; 3]; 2],
    o: usize,
    v: usize,
    pub k: usize,
}

impl Factors {
    /// Record the independent spatial inputs. Filling the panels waits for
    /// the in-core workspace check, including the derivative directions.
    pub fn record(b: &mut Builder, k: usize) -> Self {
        let (o, v) = (b.o, b.v);
        let ids = std::array::from_fn(|_| [o * o, o * v, v * v].map(|n| b.leaf(n * k, 4)));
        Self { ids, o, v, k }
    }

    /// Map an ordered product panel to packed active pair indices. The
    /// same map with accumulation accounts for both off-diagonal entries
    /// in an oo or vv block on the reverse sweep.
    fn rows(&self, block: usize) -> impl Iterator<Item = usize> {
        let (na, nb, a, b) = match block {
            0 => (self.o, self.o, 0, 0),
            1 => (self.o, self.v, 0, self.o),
            _ => (self.v, self.v, self.o, self.o),
        };
        (0..na).flat_map(move |i| (0..nb).map(move |j| pair(i + a, j + b)))
    }

    /// Expand the packed active factors or their total first variations.
    pub fn write(&self, data: &mut Panels, x: &Array2<f64>, y: &Array2<f64>) {
        for (ids, leg) in self.ids.iter().zip([x, y]) {
            for (block, &id) in ids.iter().enumerate() {
                let n = [self.o * self.o, self.o * self.v, self.v * self.v][block];
                let mut values = Vec::with_capacity(n * self.k);
                for p in self.rows(block) {
                    let row = leg.row(p);
                    if let Some(slice) = row.as_slice() {
                        values.extend_from_slice(slice);
                    } else {
                        values.extend(row.iter().copied());
                    }
                }
                data[id] = values;
            }
        }
    }

    /// Adjoint of the expansion. X and Y have different metric factors,
    /// so separate adjoints are required even at a symmetric geometry.
    pub fn weights(&self, data: &Panels) -> [Array2<f64>; 2] {
        let n = self.o + self.v;
        self.ids.map(|ids| {
            let mut out = Array2::zeros((n * (n + 1) / 2, self.k));
            for (block, &id) in ids.iter().enumerate() {
                if data[id].is_empty() {
                    continue;
                }
                let rows = data[id].chunks_exact(self.k);
                for (p, slice) in self.rows(block).zip(rows) {
                    for (dst, &x) in out.row_mut(p).iter_mut().zip(slice) {
                        *dst += x;
                    }
                }
            }
            out
        })
    }

    /// Index bits label p and r (or q and s), with 0 for occupied and
    /// 1 for virtual. Only the vo block requires a permutation.
    fn block(&self, b: &mut Builder, leg: usize, first: usize, second: usize) -> Id {
        let [oo, ov, vv] = self.ids[leg];
        match (first, second) {
            (0, 0) => oo,
            (0, 1) => ov,
            (1, 0) => b.perm(ov, [self.o, self.v, self.k, 1], [1, 0, 2, 3]),
            (1, 1) => vv,
            _ => unreachable!(),
        }
    }

    /// Build only requested (pr|qs) blocks with at least one occupied
    /// index. The subsequent spin assignment uses physicists' order pqrs.
    pub fn direct(&self, b: &mut Builder, mask: usize) -> Id {
        assert!(mask < 15);
        let bits: [usize; 4] = std::array::from_fn(|j| (mask >> (3 - j)) & 1);
        let [p, q, r, s] = bits.map(|i| [self.o, self.v][i]);
        let x = self.block(b, 0, bits[0], bits[2]);
        let y = self.block(b, 1, bits[1], bits[3]);
        let z = b.matmul(
            view(x, p * r, self.k),
            view(y, q * s, self.k).t(),
            [p * r, self.k, q * s],
            false,
            true,
        );
        b.perm(z, [p, r, q, s], [0, 2, 1, 3])
    }

    /// Contract the virtual singles shear as X[ac,P] (Y[bd,P] t[id]).
    /// The largest result is a three-virtual panel, even under response.
    pub fn shear(&self, b: &mut Builder, t: Id) -> Id {
        let (o, v, k) = (self.o, self.v, self.k);
        let x = self.ids[0][2];
        let y = b.perm(self.ids[1][2], [v, v, k, 1], [0, 2, 1, 3]);
        let z = b.matmul(
            view(y, v * k, v),
            view(t, o, v).t(),
            [v * k, v, o],
            false,
            true,
        );
        let z = b.perm(z, [v, k, o, 1], [0, 2, 1, 3]);
        let product = b.matmul(
            view(x, v * v, k),
            view(z, v * o, k).t(),
            [v * v, k, v * o],
            false,
            true,
        );
        b.perm(product, [v, v, v, o], [0, 2, 1, 3])
    }

    /// Spin conservation fixes c,d in (ac|bd) u[ij,cd]. Antisymmetry
    /// of u gives an identical exchange contribution after c,d exchange.
    pub fn particles(&self, b: &mut Builder, u: Tensor) -> Tensor {
        let mut y = b.blank("ijab");
        for spin in [0, 5, 15] {
            if b.singlet_only && spin != 5 {
                continue;
            }
            let out = b.ri_ladder(RiLadder {
                left: self.ids[0][2],
                right: self.ids[1][2],
                doubles: u.id(spin),
                v: self.v,
                holes: self.o * self.o,
                aux: self.k,
            });
            y.ids[spin] = Some(b.add(&[(2., out)]));
        }
        y
    }
}

/// Direct (ov|ov) and exchange (oo|vv) blocks for the CIS starting
/// vectors. Only O(o² v²) storage is needed. The triplet guess has no
/// Coulomb term. The EOM solver subsequently uses the entire Jacobian.
pub(super) fn guess_blocks(
    x: &Array2<f64>,
    y: &Array2<f64>,
    o: usize,
    v: usize,
    singlet: bool,
) -> (Option<Array2<f64>>, Array2<f64>) {
    let extract = |leg: &Array2<f64>, a: usize, b: usize, na: usize, nb: usize| {
        let ids: Vec<_> = (0..na)
            .flat_map(|i| (0..nb).map(move |j| pair(a + i, b + j)))
            .collect();
        leg.select(ndarray::Axis(0), &ids)
    };
    let direct = singlet.then(|| {
        let left = extract(x, 0, o, o, v);
        let right = extract(y, 0, o, o, v);
        left.dot(&right.t())
    });
    let left = extract(x, 0, 0, o, o);
    let right = extract(y, o, o, v, v);
    (direct, left.dot(&right.t()))
}
