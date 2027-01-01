//! Noniterative EOM-EE-CCSD* energy and its partial derivatives.
//!
//! T. Zhao and D. A. Matthews, J. Chem. Theory Comput. 20, 7948–7957
//! (2024), DOI 10.1021/acs.jctc.4c00752, Eqs. 15–23 and SI S1–S6.
//! One canonical occupied triple i<j<k at a time, α then β. Its three
//! virtual spins are chosen in the same order. Dividing by n_α! n_β!
//! for the surviving virtual permutations implements the full 1/36.
//! The energy needs only virtual cubes. A gradient retains triples
//! amplitudes for the off-diagonal occupied Fock derivative.

use super::super::{equations::Model, spin::Space};
use super::blocks::{Blocks, Term};
use crate::correlation::cc2::plan::{axpy, dot, permute, Panels};
use anyhow::{ensure, Result};
use ndarray::{linalg::general_mat_mul, ArrayView2, ArrayViewMut2};
use std::collections::BTreeMap;

/// Independent energy partials. l,r denote coefficients in the
/// orthonormal spin basis. The seed contains only primitive and T
/// derivatives. The derivative of the denominator with respect to the
/// excitation energy is stored separately.
pub(super) struct Partials {
    pub l: Vec<f64>,
    pub r: Vec<f64>,
    pub seed: Panels,
    pub dw: f64,
}

/// Number of strictly ordered occupied spin triples. The virtual block
/// contains all v^3 spatial triples for the specified spin ordering.
pub(super) fn count(o: usize) -> usize {
    let n = 2 * o;
    n * (n - 1) * (n - 2) / 6
}

/// The order of the axes of a cyclic numerator block required to
/// recover the original a,b,c layout. Even rotations add with + sign.
const ROT: [[usize; 4]; 3] = [[0, 1, 2, 3], [2, 0, 1, 3], [1, 2, 0, 3]];

/// Accumulate one virtual cube for fixed occupied indices. The
/// unnormalized three-term spin permutation acts on each side.
fn numerator(v: usize, terms: &[[Vec<Term>; 2]; 3], side: usize, data: &Panels) -> Vec<f64> {
    let mut total = Vec::new();
    let mut tmp = vec![0.; v * v * v];
    for (t, p) in terms.iter().zip(ROT) {
        tmp.fill(0.);
        for op in &t[side] {
            op.add(data, &mut tmp)
        }
        permute(&mut total, &tmp, [v, v, v, 1], p, false);
    }
    total
}

/// Apply the transpose cyclic permutations to a numerator weight
/// before differentiating the individual matrix contractions.
fn pullback(
    v: usize,
    terms: &[[Vec<Term>; 2]; 3],
    side: usize,
    data: &Panels,
    seed: &mut Panels,
    weight: &[f64],
) {
    let mut y = Vec::with_capacity(weight.len());
    for (t, p) in terms.iter().zip(ROT) {
        y.clear();
        permute(&mut y, weight, [v, v, v, 1], p, true);
        for op in &t[side] {
            op.back(data, seed, &y)
        }
    }
}

/// For D = ω + ∑ F_oo − ∑ F_vv, d(D^-1) = −D^-1 dD D^-1.
/// Thus the response of each virtual leg has a plus sign. All three
/// contractions are needed because the virtual spins can differ.
fn virtual_density(v: usize, l: &[f64], r: &[f64], vv: &mut [f64]) {
    let mut rho = ArrayViewMut2::from_shape((v, v), vv).unwrap();
    let a = ArrayView2::from_shape((v, v * v), l).unwrap();
    let b = ArrayView2::from_shape((v, v * v), r).unwrap();
    general_mat_mul(1., &a, &b.t(), 1., &mut rho);
    for (x, y) in l.chunks_exact(v * v).zip(r.chunks_exact(v * v)) {
        let a = ArrayView2::from_shape((v, v), x).unwrap();
        let b = ArrayView2::from_shape((v, v), y).unwrap();
        general_mat_mul(1., &a, &b.t(), 1., &mut rho);
    }
    let a = ArrayView2::from_shape((v * v, v), l).unwrap();
    let b = ArrayView2::from_shape((v * v, v), r).unwrap();
    general_mat_mul(1., &a.t(), &b, 1., &mut rho);
}

type Triples = BTreeMap<[usize; 3], (Vec<f64>, Vec<f64>)>;

/// Accumulate −L3 R3 in the active occupied space. Replace one
/// occupied spin-orbital, restore canonical occupied order, and include
/// the fermion sign. Repeated spin-orbital indices represent zero.
fn occupied_density(o: usize, history: &Triples, oo: &mut [f64]) {
    for (&ijk, (l, _)) in history {
        for slot in 0..3 {
            let i = ijk[slot] % o;
            let block = ijk[slot] / o * o;
            for j in 0..o {
                let mut occ = ijk;
                occ[slot] = block + j;
                let mut sign = 1.;
                for (a, b) in [(0, 1), (1, 2), (0, 1)] {
                    if occ[a] > occ[b] {
                        occ.swap(a, b);
                        sign = -sign
                    }
                }
                if occ[0] < occ[1] && occ[1] < occ[2] {
                    let (_, r) = &history[&occ];
                    oo[i * o + j] -= sign * dot(l, r);
                }
            }
        }
    }
}

/// Evaluate Eq. S6 at canonical orbitals. Use the same amplitudes for
/// the energy and derivative, never a fitted or clipped denominator.
/// Each stored L3 includes the remaining virtual multiplicity weight.
pub(super) fn evaluate(
    m: &mut Model,
    s: Space,
    eps: &[f64],
    w: f64,
    left: &[f64],
    right: &[f64],
    derivative: bool,
) -> Result<(f64, Option<Partials>)> {
    let start = m.plan.ops.len();
    let blocks = Blocks::record(m, s, left, right)?;
    let (o, v) = (s.o, s.v);
    let p = &m.plan;
    let mut seed = p.empty();
    let (mut value, mut dw) = (0., 0.);
    let mut hist = Triples::new();
    let mut vv = vec![0.; v * v];
    let mut oo = vec![0.; o * o];
    let mut eabc = Vec::with_capacity(v * v * v);
    for &a in &eps[o..] {
        for &b in &eps[o..] {
            for &c in &eps[o..] {
                eabc.push(a + b + c)
            }
        }
    }
    for i in 0..2 * o {
        for j in i + 1..2 * o {
            for k in j + 1..2 * o {
                let ijk = [i, j, k];
                let spins = ijk.map(|u| u / o);
                let scale = if spins[0] == spins[2] { 1. / 6. } else { 0.5 };
                let offset = w + eps[i % o] + eps[j % o] + eps[k % o];
                let terms = std::array::from_fn(|rot| {
                    let mut abc = spins;
                    abc.rotate_left(rot);
                    blocks.terms(ijk, abc)
                });
                let mut l = numerator(v, &terms, 0, &p.data);
                let mut r = numerator(v, &terms, 1, &p.data);
                for (z, &energy) in eabc.iter().enumerate() {
                    let d = offset - energy;
                    // Identically forbidden virtual repetitions have zero
                    // weight even where their nominal denominator vanishes.
                    let abc = [z / (v * v), z / v % v, z % v];
                    if (spins[0] == spins[1] && abc[0] == abc[1])
                        || (spins[1] == spins[2] && abc[1] == abc[2])
                        || (spins[0] == spins[2] && abc[0] == abc[2])
                    {
                        l[z] = 0.;
                        r[z] = 0.;
                        continue;
                    }
                    ensure!(
                        d.abs() > 1e-9 && d.is_finite(),
                        "EOM-CCSD* triples pole for occupied spin indices {ijk:?}, \
                         virtual indices {abc:?} (D={d:.3e} Eh)"
                    );
                    let u = scale * l[z];
                    r[z] /= d;
                    value += u * r[z];
                    l[z] = u / d;
                }
                if derivative {
                    dw -= dot(&l, &r);
                    virtual_density(v, &l, &r, &mut vv);
                    pullback(v, &terms, 1, &p.data, &mut seed, &l);
                    let mut weight = Vec::with_capacity(r.len());
                    axpy(&mut weight, scale, &r);
                    pullback(v, &terms, 0, &p.data, &mut seed, &weight);
                    hist.insert(ijk, (l, r));
                }
            }
        }
    }
    ensure!(value.is_finite(), "non-finite EOM-CCSD* correction");
    let partials = if derivative {
        occupied_density(o, &hist, &mut oo);
        drop(hist);
        axpy(&mut seed[m.inputs.oo], 1., &oo);
        axpy(&mut seed[m.inputs.vv], 1., &vv);
        let mut bar = p.reverse(seed, None)?;
        let l = s.project(blocks.l.read(&bar), false);
        let r = s.project(blocks.r.read(&bar), false);
        bar.truncate(start);
        for (u, op) in bar.iter_mut().zip(&p.ops) {
            if !matches!(op, crate::correlation::cc2::plan::Op::Leaf) {
                *u = vec![]
            }
        }
        Some(Partials {
            l,
            r,
            seed: bar,
            dw,
        })
    } else {
        None
    };
    m.plan.truncate(start);
    Ok((value, partials))
}
