//! Active two-electron integrals and the T1 similarity transformation.
//!
//! In normal order relative to RHF, t1 effects independent left/right
//! orbital shears L = 1 - t1 and R = 1 + t1 (t_ai in operator order).
//! The density used in normal ordering changes by t_ie. Consequently
//! fhat = L [f + sum_ie <p i || q e> t_ie] R. The four-index tensor
//! transforms with L on both bra and R on both ket indices. This is
//! algebraically equivalent to the singles part of exp(-T) H exp(T).
//! The shears are *not* symmetric orbital rotations.
//!
//! See J. F. Stanton and R. J. Bartlett, JCP 98, 7029 (1993),
//! DOI 10.1063/1.464746. Integral labels are active spatial indices
//! in chemists' notation in storage and spin-orbital physicists'
//! notation within the amplitude equations.

use super::packed::Virtuals;
use super::tensor::{Builder, Tensor};
use crate::correlation::cc2::plan::{Id, Panels};
use ndarray::Array2;

/// Virtual bits for each physicists' slot, ordered from left to right.
const FOUR: [&str; 16] = [
    "ijkl", "ijkd", "ijcl", "ijcd", "ibkl", "ibkd", "ibcl", "ibcd", "ajkl", "ajkd", "ajcl", "ajcd",
    "abkl", "abkd", "abcl", "abcd",
];
const TWO: [&str; 4] = ["ij", "ib", "aj", "ab"];

/// Spin-free input panels. Every slot records an active pair integral
/// or one block of the reference Fock matrix. F_ov vanishes along the
/// converged RHF branch including under nuclear and field displacements.
#[derive(Clone, Copy)]
pub(super) struct Inputs {
    pub oo: Id,
    pub vv: Id,
    pub eri: [Option<Id>; 16],
    pub packed: Option<Virtuals>,
    /// Alternative to the exact virtual-pair blocks. All integral inputs,
    /// including the occupied blocks, then come from the same two factors.
    pub fit: Option<super::ri::Factors>,
    pub o: usize,
    pub v: usize,
}

/// Triangular spatial MO pair index, zero based, occupied orbitals first.
pub(super) fn pair(i: usize, j: usize) -> usize {
    let p = i.max(j);
    p * (p + 1) / 2 + i.min(j)
}

impl Inputs {
    /// Each direct spin-free element has spatial value (p r | q s).
    /// Use exactly the same map for the adjoint so diagonal and
    /// symmetry-related integrals receive the proper multiplicity.
    fn entries(&self, mask: usize, mut take: impl FnMut(usize, usize, usize)) {
        let range = |bit| {
            if (mask & bit) == 0 {
                0..self.o
            } else {
                self.o..self.o + self.v
            }
        };
        let mut row = 0;
        for i in range(8) {
            for j in range(4) {
                for k in range(2) {
                    for l in range(1) {
                        take(row, pair(i, k), pair(j, l));
                        row += 1
                    }
                }
            }
        }
    }

    /// Set base values or a tangent from symmetric MO data. f includes
    /// the frozen orbitals, g is the packed active-pair matrix.
    pub fn write(&self, data: &mut Panels, frozen: usize, f: &Array2<f64>, g: &Array2<f64>) {
        self.write_legs(data, frozen, f, g, None)
    }

    /// The two RI inputs have shape (active pairs, auxiliary functions).
    /// The conventional input is instead the symmetric pair-pair matrix.
    pub fn write_legs(
        &self,
        data: &mut Panels,
        frozen: usize,
        f: &Array2<f64>,
        g: &Array2<f64>,
        right: Option<&Array2<f64>>,
    ) {
        for (i, n, start) in [
            (self.oo, self.o, frozen),
            (self.vv, self.v, frozen + self.o),
        ] {
            data[i] = (0..n * n)
                .map(|p| f[(start + p / n, start + p % n)])
                .collect()
        }
        if let Some(fit) = self.fit {
            fit.write(data, g, right.expect("missing inverse-metric RI factor"));
            return;
        }
        assert!(right.is_none());
        for (mask, x) in self.eri.iter().enumerate() {
            if let Some(id) = x {
                let nv = mask.count_ones();
                let mut a = Vec::with_capacity(self.v.pow(nv) * self.o.pow(4 - nv));
                self.entries(mask, |_, p, q| a.push(g[(p, q)]));
                data[*id] = a;
            }
        }
        if let Some(p) = self.packed {
            p.write(data, g);
        }
    }

    /// Pull back the F and ERI adjoints to symmetric matrices in the
    /// layout required by the orbital response. Symmetrization leaves
    /// their contractions with every physical displacement unchanged.
    pub fn weights(
        &self,
        data: &Panels,
        frozen: usize,
    ) -> (Array2<f64>, Array2<f64>, Option<Array2<f64>>) {
        let n = self.o + self.v;
        let pairs = n * (n + 1) / 2;
        let mut f = Array2::zeros((n + frozen, n + frozen));
        for (i, d, start) in [
            (self.oo, self.o, frozen),
            (self.vv, self.v, frozen + self.o),
        ] {
            for (p, &x) in data[i].iter().enumerate() {
                let (r, s) = (start + p / d, start + p % d);
                f[(r, s)] += 0.5 * x;
                f[(s, r)] += 0.5 * x;
            }
        }
        if let Some(fit) = self.fit {
            let [x, y] = fit.weights(data);
            return (f, x, Some(y));
        }
        let mut g = Array2::zeros((pairs, pairs));
        for (mask, id) in self.eri.iter().enumerate() {
            if let Some(i) = id.filter(|&x| !data[x].is_empty()) {
                self.entries(mask, |p, r, s| {
                    let x = 0.5 * data[i][p];
                    g[(r, s)] += x;
                    g[(s, r)] += x
                });
            }
        }
        if let Some(p) = self.packed {
            p.pullback(data, &mut g);
        }
        (f, g, None)
    }

    /// Both the compact pair and RI paths avoid an integral leaf with
    /// four independent virtual indices.
    pub fn compact(&self) -> bool {
        self.packed.is_some() || self.fit.is_some()
    }
}

/// Memoize bare and transformed Hamiltonian blocks. A mask labels
/// occupied (0) and virtual (1) orbitals in bra–ket index order.
pub(super) struct Hamiltonian {
    pub inputs: Inputs,
    pub t: Tensor,
    pub bare: [Option<Tensor>; 16],
    two: [Option<Tensor>; 16],
    one: [Option<Tensor>; 4],
}

impl Hamiltonian {
    /// Allocate symbolic leaves only. Actual data are supplied by the
    /// conventional transformation after the memory preflight.
    pub fn new(b: &mut Builder, t: Tensor) -> Self {
        let (o, v) = (b.o, b.v);
        let inputs = Inputs {
            oo: b.leaf(o * o, 4),
            vv: b.leaf(v * v, 4),
            eri: [None; 16],
            packed: None,
            fit: None,
            o,
            v,
        };
        Self {
            inputs,
            t,
            bare: [None; 16],
            two: [None; 16],
            one: [None; 4],
        }
    }

    /// One spatial integral block, shared by every allowed spin assignment.
    fn direct(&mut self, b: &mut Builder, mask: usize) -> Id {
        if let Some(fit) = self.inputs.fit {
            return *self.inputs.eri[mask].get_or_insert_with(|| fit.direct(b, mask));
        }
        let n = FOUR[mask]
            .bytes()
            .map(|x| if x >= b'i' { b.o } else { b.v })
            .product();
        *self.inputs.eri[mask].get_or_insert_with(|| b.leaf(n, 4))
    }

    /// <pq||rs> = δ_pr δ_qs (pr|qs) - δ_ps δ_qr (ps|qr), where
    /// Kronecker symbols act only on spin. All slots are real spatial MOs.
    pub fn g(&mut self, b: &mut Builder, mask: usize) -> Tensor {
        if let Some(x) = self.bare[mask] {
            return x;
        }
        let mut x = b.blank(FOUR[mask]);
        let dir = self.direct(b, mask);
        let rev = (mask & 12) | ((mask & 1) << 1) | ((mask & 2) >> 1);
        let ex = self.direct(b, rev);
        let d = std::array::from_fn(|r| if rev & (8 >> r) == 0 { b.o } else { b.v });
        let ex = b.perm(ex, d, [0, 1, 3, 2]);
        let both = b.add(&[(1., dir), (-1., ex)]);
        let minus = b.add(&[(-1., ex)]);
        for (s, id) in [
            (0, both),
            (5, dir),
            (6, minus),
            (9, minus),
            (10, dir),
            (15, both),
        ] {
            x.ids[s] = Some(id)
        }
        self.bare[mask] = Some(x);
        x
    }

    /// Apply one occupied/virtual shear at a time. A dummy occupied
    /// index on a bra replaces a virtual with -t. On a ket a virtual
    /// replaces an occupied with +t. Different slot operations commute.
    fn dressed(&mut self, b: &mut Builder, mask: usize, fock: bool, remaining: usize) -> Tensor {
        let labels: &[&str] = if fock { &TWO } else { &FOUR };
        let n = if fock { 2 } else { 4 };
        if remaining != 0 {
            // Eliminate virtual ket indices before introducing virtual
            // bra indices. The shears act on different axes and commute.
            // This recursion builds the innermost (rightmost) shear
            // first, avoiding any T-dependent v^4 array even in <ab||ij>.
            // Iterate in the opposite order if holes outnumber particles.
            let shift = if b.v >= b.o || self.inputs.compact() {
                remaining.ilog2()
            } else {
                remaining.trailing_zeros()
            };
            let bit = 1 << shift;
            let k = n - 1 - shift as usize;
            let alt = mask ^ bit;
            let base = self.dressed(b, mask, fock, remaining ^ bit);
            // Descending bit order leaves only a single ket shear when
            // the replacement would otherwise expose a bare <ab||cd>.
            if alt == 15 && !fock {
                if self.inputs.compact() {
                    assert_eq!(remaining, bit);
                    let add = Virtuals::singles(b, self.t, k, self.inputs.packed, self.inputs.fit);
                    return b.sum(&[(1., base), (1., add)]);
                }
            }
            let repl = self.dressed(b, alt, fock, remaining ^ bit);
            let left = k < n / 2;
            let t = if left {
                [labels[alt].as_bytes()[k], labels[mask].as_bytes()[k]]
            } else {
                [labels[mask].as_bytes()[k], labels[alt].as_bytes()[k]]
            };
            let add = b.mul(
                labels[mask],
                repl,
                labels[alt],
                self.t,
                std::str::from_utf8(&t).unwrap(),
            );
            return b.sum(&[(1., base), (if left { -1. } else { 1. }, add)]);
        }
        if !fock {
            return self.g(b, mask);
        }
        let g = self.g(b, ((mask & 2) << 2) | ((mask & 1) << 1) | 1);
        let ij = labels[mask].as_bytes();
        let indices = [ij[0], b'm', ij[1], b'e'];
        let density = b.mul(
            labels[mask],
            g,
            std::str::from_utf8(&indices).unwrap(),
            self.t,
            "me",
        );
        if mask == 1 || mask == 2 {
            return density;
        }
        let mut bare = b.blank(labels[mask]);
        let f = if mask == 0 {
            self.inputs.oo
        } else {
            self.inputs.vv
        };
        bare.ids[0] = Some(f);
        bare.ids[3] = Some(f);
        b.sum(&[(1., bare), (1., density)])
    }

    /// Fully transformed two-body block in the indicated orbital sectors.
    pub fn v(&mut self, b: &mut Builder, mask: usize) -> Tensor {
        if let Some(x) = self.two[mask] {
            return x;
        }
        let x = self.dressed(b, mask, false, mask ^ 3);
        self.two[mask] = Some(x);
        x
    }

    /// Fully transformed normal-ordered one-body block.
    pub fn f(&mut self, b: &mut Builder, mask: usize) -> Tensor {
        if let Some(x) = self.one[mask] {
            return x;
        }
        let x = self.dressed(b, mask, true, mask ^ 1);
        self.one[mask] = Some(x);
        x
    }
}
