//! Spin-resolved contractions for the EOM-CCSD residual.
//!
//! The notation follows antisymmetrized spin-orbital equations. An index
//! is occupied (i–n) or virtual (a–h). All spin sums are unrolled while
//! recording the tensor expressions, so the numerical work is on spatial
//! blocks with no forbidden spin entries. The contraction backend shared
//! with CC2 differentiates whole matrix operations, not individual floats.
//! No N_det by N_det array is formed here.

use crate::correlation::cc2::plan::{view, Id, PairMap, Plan, View};
use std::collections::HashMap;

/// A block id for each allowed spin string, read left to right with
/// α=0 and β=1. For example, 0101 denotes αβ→αβ.
#[derive(Clone, Copy, Debug)]
pub(super) struct Tensor {
    pub ids: [Option<Id>; 16],
    shape: [usize; 4],
    rank: usize,
}

impl Tensor {
    /// Extract the designated spin block. Used only for structurally
    /// allowed blocks fixed by the equations, never to select a root.
    pub fn id(self, spin: usize) -> Id {
        self.ids[spin].expect("missing allowed EOM spin block")
    }

    /// The nonzero spin components and their expression labels.
    fn entries(self) -> impl Iterator<Item = (usize, Id)> {
        self.ids
            .into_iter()
            .enumerate()
            .filter_map(|(s, i)| Some((s, i?)))
    }
}

/// A geometry-local expression builder. Input and intermediate sizes are
/// recorded without allocating their data so a job can be budgeted first.
pub(super) struct Builder {
    pub o: usize,
    pub v: usize,
    pub plan: Plan,
    pub sizes: Vec<usize>,
    /// Only the ordinary, restricted compact graph can identify spin-flip
    /// partners. Triplet response keeps the full set of spin inputs.
    pub singlet_only: bool,
    reorder: HashMap<(Id, [usize; 4], [usize; 4]), Id>,
    sums: HashMap<Vec<(u64, Id)>, Id>,
    products: HashMap<(Id, Id, usize, usize, usize, bool, bool), Id>,
}

/// Return the position of a unique free or contracted label.
fn pos(s: &[u8], c: u8) -> usize {
    s.iter()
        .position(|&x| x == c)
        .expect("unmatched tensor index")
}

/// Output axes in terms of input axes. Unit trailing dimensions keep
/// the internal permutation kernel common to rank two and four.
fn axes(from: &[u8], to: &[u8]) -> [usize; 4] {
    assert_eq!(from.len(), to.len());
    std::array::from_fn(|i| if i < to.len() { pos(from, to[i]) } else { i })
}

/// Reorder a spin mask in exactly the same way as spatial indices.
fn spin_axes(mask: usize, n: usize, p: [usize; 4]) -> usize {
    p[..n]
        .iter()
        .fold(0, |x, &j| 2 * x + ((mask >> (n - 1 - j)) & 1))
}

impl Builder {
    /// Construct a recorder for nonempty occupied and virtual spaces.
    pub fn new(o: usize, v: usize) -> Self {
        Self {
            o,
            v,
            plan: Plan::new(0.),
            sizes: vec![],
            singlet_only: false,
            reorder: HashMap::new(),
            sums: HashMap::new(),
            products: HashMap::new(),
        }
    }

    /// Check that every created panel was assigned exactly one size.
    fn keep(&mut self, id: Id, n: usize) -> Id {
        assert_eq!(self.sizes.len(), id);
        self.sizes.push(n);
        id
    }

    /// An independent input tensor, filled after the storage check.
    pub fn leaf(&mut self, n: usize, mask: u8) -> Id {
        let id = self.plan.input(Vec::new(), mask);
        self.keep(id, n)
    }

    /// Record a linear virtual-pair transform and its exact output size.
    pub fn pair_map(&mut self, x: Id, map: PairMap) -> Id {
        let id = self.plan.pair_map(x, map);
        self.keep(id, map.output(self.sizes[x]))
    }

    /// The matrix-free ladder preserves the shape of the doubles tensor.
    pub fn ri_ladder(&mut self, op: crate::correlation::cc2::plan::RiLadder) -> Id {
        let n = self.sizes[op.doubles];
        assert_eq!(n, op.holes * op.v * op.v);
        let id = self.plan.ri_ladder(op);
        self.keep(id, n)
    }

    /// Give an external residual block a unique seed even if two spin
    /// components share the same contraction on the restricted branch.
    pub fn output(&mut self, x: Id) -> Id {
        let id = self.plan.sum(&[(1., x)]);
        self.keep(id, self.sizes[x])
    }

    /// An empty spin tensor with dimensions determined by its index labels.
    pub fn blank(&self, idx: &str) -> Tensor {
        let labels = idx.as_bytes();
        assert!(labels.len() <= 4);
        Tensor {
            ids: [None; 16],
            rank: labels.len(),
            shape: std::array::from_fn(|i| match labels.get(i) {
                Some(b'a'..=b'h') => self.v,
                Some(b'i'..=b'n') => self.o,
                None => 1,
                _ => panic!("invalid orbital label"),
            }),
        }
    }

    /// Linear combination of equal-sized matrices. The order is kept
    /// fixed. Cache identical sums, including repeated exchange signs.
    pub fn add(&mut self, terms: &[(f64, Id)]) -> Id {
        if let [(1., a)] = terms {
            return *a;
        }
        let n = self.sizes[terms[0].1];
        assert!(terms.iter().all(|&(_, j)| self.sizes[j] == n));
        let key: Vec<_> = terms.iter().map(|(x, i)| (x.to_bits(), *i)).collect();
        if let Some(&j) = self.sums.get(&key) {
            return j;
        }
        let j = self.plan.sum(terms);
        self.sums.insert(key, j);
        self.keep(j, n)
    }

    /// Sum over components present in a given spin channel.
    pub fn sum(&mut self, terms: &[(f64, Tensor)]) -> Tensor {
        let mut y = terms[0].1;
        for (c, b) in terms {
            assert_eq!(b.rank, y.rank);
            assert_eq!(b.shape, y.shape);
            assert!(c.is_finite())
        }
        for s in 0..1 << y.rank {
            let lhs: Vec<_> = terms
                .iter()
                .filter_map(|(c, b)| Some((*c, b.ids[s]?)))
                .collect();
            y.ids[s] = if lhs.is_empty() {
                None
            } else {
                Some(self.add(&lhs))
            };
        }
        y
    }

    /// Reorder a single spatial panel. Reuse an existing transpose of
    /// the same primitive wherever several terms require it.
    pub fn perm(&mut self, id: Id, d: [usize; 4], p: [usize; 4]) -> Id {
        if p == [0, 1, 2, 3] {
            return id;
        }
        let key = (id, d, p);
        if let Some(&j) = self.reorder.get(&key) {
            return j;
        }
        let n = self.sizes[id];
        assert_eq!(n, d.iter().product::<usize>());
        let j = self.plan.perm(id, d, p);
        self.reorder.insert(key, j);
        self.keep(j, n)
    }

    /// Group the first occupied and the last two virtual labels for
    /// the triples contractions, i.e. (i,e,a,b) to (i,a,b,e).
    pub fn move_second_last(&mut self, b: Tensor) -> Tensor {
        let p = [0, 2, 3, 1];
        let mut y = b;
        y.shape = p.map(|k| b.shape[k]);
        for s in 0..16 {
            y.ids[spin_axes(s, 4, p)] = b.ids[s].map(|id| self.perm(id, b.shape, p))
        }
        y
    }

    /// Apply a permutation to every spin block and the spin labels.
    pub fn exchange(&mut self, b: Tensor, i: usize, j: usize) -> Tensor {
        let mut p = [0, 1, 2, 3];
        p.swap(i, j);
        let mut y = b;
        y.shape = p.map(|k| b.shape[k]);
        for s in 0..1 << b.rank {
            y.ids[spin_axes(s, b.rank, p)] = b.ids[s].map(|id| self.perm(id, b.shape, p));
        }
        y
    }

    /// Apply the unnormalized fermion permutation 1-P_ij.
    pub fn antisym(&mut self, x: Tensor, i: usize, j: usize) -> Tensor {
        let z = self.exchange(x, i, j);
        self.sum(&[(1., x), (-1., z)])
    }

    /// Matrix product of grouped indices. Multiplication by a transpose
    /// is handled by BLAS if the groups are already contiguous.
    pub fn matmul(&mut self, a: View, b: View, d: [usize; 3], ta: bool, tb: bool) -> Id {
        let [m, k, n] = d;
        let key = (a.id, b.id, m, k, n, ta, tb);
        if let Some(&i) = self.products.get(&key) {
            return i;
        }
        let id = self.plan.product(a, b);
        self.products.insert(key, id);
        self.keep(id, m * n)
    }

    /// Contract every common index and put the free indices in the
    /// specified order. Labels never repeat on a single operand. An
    /// empty output label is the full scalar product, cf. the energy.
    pub fn mul(&mut self, out: &str, a: Tensor, ia: &str, b: Tensor, ib: &str) -> Tensor {
        let check = |x: Tensor, l: &str| {
            assert_eq!(x.rank, l.len());
            assert_eq!(x.shape, self.blank(l).shape, "shape of {l}");
        };
        check(a, ia);
        check(b, ib);
        let (i, j) = (ia.as_bytes(), ib.as_bytes());
        let af: Vec<_> = i.iter().copied().filter(|x| !j.contains(x)).collect();
        let k: Vec<_> = i.iter().copied().filter(|x| j.contains(x)).collect();
        let bf: Vec<_> = j.iter().copied().filter(|x| !i.contains(x)).collect();
        let outer = [af.as_slice(), bf.as_slice()].concat();
        let p = axes(&outer, out.as_bytes());
        let mut y = self.blank(out);
        let dims = |idx: &[u8]| {
            idx.iter()
                .map(|&x| if x <= b'h' { self.v } else { self.o })
                .product::<usize>()
        };
        let (m, w, n) = (dims(&af), dims(&k), dims(&bf));
        let raw = std::array::from_fn(|r| {
            if r >= outer.len() {
                1
            } else if outer[r] <= b'h' {
                self.v
            } else {
                self.o
            }
        });
        let ta = (!k.is_empty() && !af.is_empty()) && i == [k.as_slice(), af.as_slice()].concat();
        let tb = (!k.is_empty() && !bf.is_empty()) && j == [bf.as_slice(), k.as_slice()].concat();
        let pa = axes(i, &[af.as_slice(), k.as_slice()].concat());
        let pb = axes(j, &[k.as_slice(), bf.as_slice()].concat());
        let mut terms: [Vec<_>; 16] = std::array::from_fn(|_| vec![]);
        let mask = (1usize << k.len()) - 1;
        for (s, ai) in a.entries() {
            let u = spin_axes(s, i.len(), pa);
            let va = if ta {
                view(ai, w, m).t()
            } else {
                view(self.perm(ai, a.shape, pa), m, w)
            };
            for (t, bi) in b.entries() {
                let z = spin_axes(t, j.len(), pb);
                if u & mask != z >> bf.len() {
                    continue;
                }
                let sector = spin_axes(
                    ((u >> k.len()) << bf.len()) + (z & ((1 << bf.len()) - 1)),
                    outer.len(),
                    p,
                );
                let vb = if tb {
                    view(bi, n, w).t()
                } else {
                    view(self.perm(bi, b.shape, pb), w, n)
                };
                let id = self.matmul(va, vb, [m, w, n], ta, tb);
                terms[sector].push((1., id))
            }
        }
        for (s, t) in terms.iter().enumerate() {
            if !t.is_empty() {
                let j = self.add(t);
                y.ids[s] = Some(self.perm(j, raw, p))
            }
        }
        y
    }
}
