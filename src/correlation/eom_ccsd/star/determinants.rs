//! Independent determinant evaluation of Zhao and Matthews, Eq. 15.
//! No spin-permutation tables, shared numerator or implicit 1/36.
//! A synthetic 6-electron problem has both all-like and mixed spin
//! triples and tests signs even where molecular symmetry would mask them.

use super::super::{equations::Model, integrals::pair, spin::Space, EomSpin};
use super::cube;
use ndarray::Array2;

const O: usize = 3;
const V: usize = 3;
const N: usize = O + V;
const SIZE: usize = 1 << (2 * N);
const REF: usize = (1 << O) - 1 + (((1 << O) - 1) << N);

/// Act on one determinant with a string in right-to-left order. The
/// parity is the number of occupied spin orbitals below the altered one.
fn act(d: usize, ket: f64, remove: &[usize], add: &[usize], out: &mut [f64]) {
    let (mut d, mut z) = (d, ket);
    for (&i, occupied) in remove
        .iter()
        .map(|i| (i, true))
        .chain(add.iter().map(|i| (i, false)))
    {
        let mask = 1 << i;
        if (d & mask != 0) != occupied {
            return;
        }
        if (d & (mask - 1)).count_ones() % 2 == 1 {
            z = -z
        }
        d ^= mask;
    }
    out[d] += z
}

/// Apply either singles or doubles directly. Ordered same-spin pairs
/// count each determinant only once. The mixed block is alpha-beta.
fn excite(b: &[Vec<f64>; 5], doubles: bool, x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.; SIZE];
    for (d, &c) in x.iter().enumerate().filter(|(_, z)| **z != 0.) {
        for s in 0..2 {
            for i in 0..O {
                for a in 0..V {
                    let (p, r) = (s * N + i, s * N + O + a);
                    if !doubles {
                        act(d, c * b[s][i * V + a], &[p], &[r], &mut y);
                        continue;
                    }
                    for t in s..2 {
                        for j in 0..O {
                            for e in 0..V {
                                let (q, u) = (t * N + j, t * N + O + e);
                                if p < q && r < u {
                                    let z = b[2 + s + t][((i * O + j) * V + a) * V + e];
                                    act(d, c * z, &[p, q], &[u, r], &mut y)
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    y
}

/// V = W - F_2e up to a scalar. The scalar never links L to triples
/// and cancels in the connected product. W counts unique unordered
/// antisymmetric pairs of spin orbitals.
fn fluctuation(g: &Array2<f64>, x: &[f64]) -> Vec<f64> {
    let a = |p: usize, q: usize, r: usize, s: usize| {
        if p / N == r / N && q / N == s / N {
            g[(pair(p % N, r % N), pair(q % N, s % N))]
        } else {
            0.
        }
    };
    let v = |p, q, r, s| a(p, q, r, s) - a(p, q, s, r);
    let mut y = vec![0.; SIZE];
    for (d, &c) in x.iter().enumerate().filter(|(_, z)| **z != 0.) {
        for r in 0..2 * N {
            if d & (1 << r) == 0 {
                continue;
            }
            for p in 0..2 * N {
                let f: f64 = (0..2 * N)
                    .filter(|i| i % N < O)
                    .map(|i| v(p, i, r, i))
                    .sum();
                act(d, -c * f, &[r], &[p], &mut y);
                for s in r + 1..2 * N {
                    if d & (1 << s) == 0 {
                        continue;
                    }
                    for q in p + 1..2 * N {
                        act(d, c * v(p, q, r, s), &[r, s], &[q, p], &mut y)
                    }
                }
            }
        }
    }
    y
}

/// Evaluate <0|L V|D> and <D| V R2 + [[V,T2],R1] |0> for every
/// unique triply excited determinant D in the full Fock space. The
/// two excitation operators commute. This form keeps connected terms
/// without referring to any of the production X intermediates.
#[test]
fn triples_from_fermion_strings() {
    let sample = |i: usize| ((i as f64 + 0.5) * 2.81461).sin() * 0.13;
    let vec = |n: usize, base: usize| (base..base + n).map(sample).collect::<Vec<_>>();
    let n = pair(N - 1, N - 1) + 1;
    let g = Array2::from_shape_fn((n, n), |(i, j)| sample(pair(i, j) + 35));
    let eps = [-2.1, -1.4, -0.6, 0.2, 0.7, 1.1];
    let w = 0.63;
    let ground = Space {
        o: O,
        v: V,
        spin: EomSpin::Singlet,
    };
    let t = ground.expand(&vec(ground.len(), 91), false);
    let mut zero = vec![0.; SIZE];
    zero[REF] = 1.;
    let potential = |u: &[f64]| fluctuation(&g, u);
    let t2 = |u: &[f64]| excite(&t, true, u);
    let mut m = Model::record(O, V);
    m.inputs
        .write(&mut m.plan.data, 0, &Array2::zeros((N, N)), &g);
    m.t.write(&mut m.plan.data, t.clone());
    m.plan.run(0..m.end, u8::MAX).unwrap();
    for spin in [EomSpin::Singlet, EomSpin::Triplet] {
        let s = Space { spin, ..ground };
        let (l, r) = (vec(s.len(), 13), vec(s.len(), 54));
        let (lb, rb) = (s.expand(&l, false), s.expand(&r, false));
        let r1 = |u: &[f64]| excite(&rb, false, u);
        let mut left = excite(&lb, false, &zero);
        for (u, z) in left.iter_mut().zip(excite(&lb, true, &zero)) {
            *u += z
        }
        let left = potential(&left);
        let mut right = potential(&excite(&rb, true, &zero));
        for (sign, v) in [
            (1., potential(&t2(&r1(&zero)))),
            (-1., t2(&potential(&r1(&zero)))),
            (-1., r1(&potential(&t2(&zero)))),
            (1., t2(&r1(&potential(&zero)))),
        ] {
            for (u, z) in right.iter_mut().zip(v) {
                *u += sign * z
            }
        }
        let mut expected = 0.;
        let mut same = 0.;
        for d in 0..SIZE {
            if (REF & !d).count_ones() != 3 || d.count_ones() != 6 {
                continue;
            }
            let delta: f64 = (0..2 * N)
                .map(|i| eps[i % N] * (((REF >> i) & 1) as f64 - ((d >> i) & 1) as f64))
                .sum();
            let e = left[d] * right[d] / (w + delta);
            expected += e;
            if [0, 3].contains(&(REF & !d & ((1 << N) - 1)).count_ones()) {
                same += e
            }
        }
        let (actual, _) = cube::evaluate(&mut m, s, &eps, w, &l, &r, false).unwrap();
        eprintln!("{spin:?} determinant triples {expected:.12} including same spin {same:.12}, production {actual:.12}");
        assert!(same.abs() > 1e-10 && expected.abs() > 1e-8);
        assert!((actual - expected).abs() < 2e-13);
    }
}
