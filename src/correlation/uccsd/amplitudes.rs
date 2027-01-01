//! Amplitude blocks of the unrestricted CCSD, the MP2 start, the energy and
//! the flat vector DIIS works on.
//!
//! `t1[s][i, a]`; `t2aa[i, j, a, b]` and `t2bb` antisymmetric in `i, j` and in
//! `a, b`; `t2ab[i, J, a, B]` with `i, a` alpha and `J, B` beta. Indices run
//! over the correlated orbitals of each spin. The same type holds residuals.

use ndarray::{Array2, Array4};

/// Coulomb integrals over the spin-conserving compound space `(i a)` of
/// both spins, `[(ia)_alpha ; (ia)_beta]`, used by the energy and the MP2
/// start.
pub(super) struct CompoundCoulomb<'a> {
    pub o: [usize; 2],
    pub v: [usize; 2],
    /// `(ia|jb)`, `[sc, sc]`.
    pub matrix: &'a Array2<f64>,
}

impl CompoundCoulomb<'_> {
    pub fn offset(&self, s: usize) -> usize {
        if s == 0 {
            0
        } else {
            self.o[0] * self.v[0]
        }
    }

    /// `(ia|jb)` with `i, a` of spin `s` and `j, b` of spin `t`.
    pub fn at(&self, s: usize, i: usize, a: usize, t: usize, j: usize, b: usize) -> f64 {
        self.matrix[[self.offset(s) + i * self.v[s] + a, self.offset(t) + j * self.v[t] + b]]
    }
}

#[derive(Clone, Debug)]
pub(super) struct Amplitudes {
    pub t1: [Array2<f64>; 2],
    pub t2aa: Array4<f64>,
    pub t2bb: Array4<f64>,
    pub t2ab: Array4<f64>,
}

impl Amplitudes {
    pub fn zeros(o: [usize; 2], v: [usize; 2]) -> Self {
        Self {
            t1: [Array2::zeros((o[0], v[0])), Array2::zeros((o[1], v[1]))],
            t2aa: Array4::zeros((o[0], o[0], v[0], v[0])),
            t2bb: Array4::zeros((o[1], o[1], v[1], v[1])),
            t2ab: Array4::zeros((o[0], o[1], v[0], v[1])),
        }
    }

    /// Unrestricted MP2 amplitudes plus `t1 = f_ia / D` (zero for UHF).
    /// `fock[s]` is the reference Fock matrix over the correlated orbitals
    /// of spin `s`, occupied first.
    pub fn mp2(coulomb: &CompoundCoulomb, fock: &[Array2<f64>; 2]) -> Self {
        let (o, v) = (coulomb.o, coulomb.v);
        let e = |s: usize, p: usize| fock[s][[p, p]];
        let mut t = Self::zeros(o, v);
        for s in 0..2 {
            for i in 0..o[s] {
                for a in 0..v[s] {
                    t.t1[s][[i, a]] = fock[s][[i, o[s] + a]] / (e(s, i) - e(s, o[s] + a));
                }
            }
        }
        for (s, block) in [(0usize, &mut t.t2aa), (1, &mut t.t2bb)] {
            for i in 0..o[s] {
                for j in 0..o[s] {
                    for a in 0..v[s] {
                        for b in 0..v[s] {
                            // Antisymmetry forbids repeated same-spin indices.
                            // The numerator vanishes identically. Its formal
                            // denominator need not be resolved or even nonzero.
                            if i == j || a == b {
                                continue;
                            }
                            let numerator = coulomb.at(s, i, a, s, j, b) - coulomb.at(s, i, b, s, j, a);
                            let denominator = e(s, i) + e(s, j) - e(s, o[s] + a) - e(s, o[s] + b);
                            block[[i, j, a, b]] = numerator / denominator;
                        }
                    }
                }
            }
        }
        for i in 0..o[0] {
            for j in 0..o[1] {
                for a in 0..v[0] {
                    for b in 0..v[1] {
                        let denominator = e(0, i) + e(1, j) - e(0, o[0] + a) - e(1, o[1] + b);
                        t.t2ab[[i, j, a, b]] = coulomb.at(0, i, a, 1, j, b) / denominator;
                    }
                }
            }
        }
        t
    }

    /// Correlation energy `sum f_ia t_ia + 1/4 <ij||ab> (t_ij^ab + 2 t_i^a t_j^b)`
    /// over the spin blocks, with the reference Fock matrix and integrals.
    pub fn energy(&self, coulomb: &CompoundCoulomb, fock: &[Array2<f64>; 2]) -> f64 {
        let (o, v) = (coulomb.o, coulomb.v);
        let mut energy = 0.0;
        for s in 0..2 {
            for i in 0..o[s] {
                for a in 0..v[s] {
                    energy += fock[s][[i, o[s] + a]] * self.t1[s][[i, a]];
                }
            }
        }
        for (s, block) in [(0usize, &self.t2aa), (1, &self.t2bb)] {
            let t1 = &self.t1[s];
            for i in 0..o[s] {
                for j in 0..o[s] {
                    for a in 0..v[s] {
                        for b in 0..v[s] {
                            let antisymmetric = coulomb.at(s, i, a, s, j, b) - coulomb.at(s, i, b, s, j, a);
                            energy += antisymmetric * (0.25 * block[[i, j, a, b]] + 0.5 * t1[[i, a]] * t1[[j, b]]);
                        }
                    }
                }
            }
        }
        for i in 0..o[0] {
            for j in 0..o[1] {
                for a in 0..v[0] {
                    for b in 0..v[1] {
                        energy += coulomb.at(0, i, a, 1, j, b) * (self.t2ab[[i, j, a, b]] + self.t1[0][[i, a]] * self.t1[1][[j, b]]);
                    }
                }
            }
        }
        energy
    }

    /// Flat vector: `t1` of both spins, the independent `i > j, a > b`
    /// elements of the same-spin blocks (scaled by 2, so that the vector norm
    /// equals the norm of the full antisymmetric tensors), then `t2ab`.
    pub fn to_vector(&self) -> Vec<f64> {
        let mut out: Vec<f64> = self.t1[0].iter().chain(self.t1[1].iter()).copied().collect();
        for block in [&self.t2aa, &self.t2bb] {
            let (o, _, v, _) = block.dim();
            for i in 0..o {
                for j in 0..i {
                    for a in 0..v {
                        for b in 0..a {
                            out.push(2.0 * block[[i, j, a, b]]);
                        }
                    }
                }
            }
        }
        out.extend(self.t2ab.iter().copied());
        out
    }

    /// Inverse of [`Self::to_vector`] into blocks of the shapes of `self`.
    pub fn from_vector(&self, vector: &[f64]) -> Self {
        let mut out = self.clone();
        let mut at = 0;
        for s in 0..2 {
            let len = out.t1[s].len();
            out.t1[s].as_slice_mut().unwrap().copy_from_slice(&vector[at..at + len]);
            at += len;
        }
        for block in [&mut out.t2aa, &mut out.t2bb] {
            let (o, _, v, _) = block.dim();
            block.fill(0.0);
            for i in 0..o {
                for j in 0..i {
                    for a in 0..v {
                        for b in 0..a {
                            let x = 0.5 * vector[at];
                            at += 1;
                            block[[i, j, a, b]] = x;
                            block[[j, i, a, b]] = -x;
                            block[[i, j, b, a]] = -x;
                            block[[j, i, b, a]] = x;
                        }
                    }
                }
            }
        }
        let len = out.t2ab.len();
        out.t2ab.as_slice_mut().unwrap().copy_from_slice(&vector[at..at + len]);
        out
    }
}
