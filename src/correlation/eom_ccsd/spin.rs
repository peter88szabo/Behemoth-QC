//! Spin-adapted, orthonormal determinant coordinates for neutral EOM-CCSD.
//!
//! Use the M_S = 0 member of each multiplet. The reference is closed-shell.
//! See J. F. Stanton and R. J. Bartlett, JCP 98, 7029 (1993),
//! DOI 10.1063/1.464746 for the biorthogonal EOM equations. The real
//! orthogonal change of basis below preserves <L|R> including the
//! 1/4 factor for each full same-spin doubles block. An even spin-flip
//! parity alone would leave unwanted quintets in the singlet equations.

use super::types::EomSpin;
use std::f64::consts::FRAC_1_SQRT_2 as C;

/// Dense spin blocks in order α, β, αα, αβ and ββ. The two like-spin
/// blocks carry both occupied and both virtual permutations. A mixed
/// block has the α electron first and contains each determinant once.
pub(super) type Blocks = [Vec<f64>; 5];

#[derive(Debug, Clone, Copy)]
pub(super) struct Space {
    pub o: usize,
    pub v: usize,
    pub spin: EomSpin,
}

impl Space {
    /// Number of spatial particle-hole pairs. Singles precede all doubles.
    pub fn singles(self) -> usize {
        self.o * self.v
    }

    /// The mixed sector contributes one symmetric or antisymmetric
    /// matrix on the particle-hole pairs. The odd sector additionally
    /// admits an independent like-spin triplet for four distinct labels.
    pub fn len(self) -> usize {
        let q = self.singles();
        q + match self.spin {
            EomSpin::Singlet => q * (q + 1) / 2,
            EomSpin::Triplet => {
                q * (q - 1) / 2 + self.o * (self.o - 1) / 2 * (self.v * (self.v - 1) / 2)
            }
        }
    }

    /// Jacobi denominators in Eh for a given occupied and virtual
    /// orbital spectrum. Each spin coupling shares the same bare gap.
    pub fn diagonal(self, eps: &[f64]) -> Vec<f64> {
        let mut d = Vec::with_capacity(self.len());
        let o = self.o;
        for i in 0..o {
            for a in 0..self.v {
                d.push(eps[o + a] - eps[i]);
            }
        }
        self.doubles(|_, _, _, _, i, j, a, b| d.push(eps[o + a] + eps[o + b] - eps[i] - eps[j]));
        d
    }

    /// Visit each symmetry-unique double and give its coefficients on
    /// the parity-adapted A = (iα jβ → aα bβ), B = (iα jβ → bα aβ)
    /// and C = (iα jα → aα bα) determinants. With four distinct labels
    /// a singlet has C = A - B. The two columns below span that plane,
    /// perpendicular to the quintet. Odd parity retains all three.
    #[inline]
    fn doubles(self, mut apply: impl FnMut(usize, f64, f64, f64, usize, usize, usize, usize)) {
        let mut k = self.singles();
        let even = self.spin == EomSpin::Singlet;
        let s = 1. / 6f64.sqrt();
        for i in 0..self.o {
            for j in i..self.o {
                for a in 0..self.v {
                    for b in a..self.v {
                        let mut add = |x, y, z| {
                            apply(k, x, y, z, i, j, a, b);
                            k += 1
                        };
                        if i == j && a == b {
                            if even {
                                add(1., 0., 0.)
                            }
                        } else if i == j || a == b {
                            add(1., 0., 0.)
                        } else if even {
                            add(C, C, 0.);
                            add(s, -s, 2. * s);
                        } else {
                            add(1., 0., 0.);
                            add(0., 1., 0.);
                            add(0., 0., 1.);
                        }
                    }
                }
            }
        }
        debug_assert_eq!(k, self.len());
    }

    /// Visit nonzeros of the expansion B. With dual=true visit M B,
    /// where M is the full spin-orbital determinant metric. This one
    /// table drives matched forward and transpose Jacobian products.
    fn entries(self, dual: bool, mut entry: impl FnMut(usize, usize, usize, f64)) {
        let sign = if self.spin == EomSpin::Singlet {
            1.
        } else {
            -1.
        };
        let index = |i, j, a, b| ((i * self.o + j) * self.v + a) * self.v + b;
        for k in 0..self.singles() {
            entry(k, 0, k, C);
            entry(k, 1, k, sign * C)
        }
        self.doubles(|k, x, y, z, i, j, a, b| {
            if x != 0. {
                let p = index(i, j, a, b);
                let q = index(j, i, b, a);
                if p == q {
                    entry(k, 3, p, x)
                } else {
                    entry(k, 3, p, C * x);
                    entry(k, 3, q, sign * C * x)
                }
            }
            if y != 0. {
                entry(k, 3, index(i, j, b, a), C * y);
                entry(k, 3, index(j, i, a, b), sign * C * y)
            }
            if z != 0. {
                let f = if dual { 0.25 } else { 1. };
                for (u, v, r) in [(i, j, 1.), (j, i, -1.)] {
                    for (e, h, t) in [(a, b, 1.), (b, a, -1.)] {
                        let row = index(u, v, e, h);
                        let w = f * z * C * r * t;
                        entry(k, 2, row, w);
                        entry(k, 4, row, w * sign)
                    }
                }
            }
        });
    }

    /// Expand an orthonormal vector to right amplitudes, or to the
    /// corresponding metric-weighted left seed for the adjoint sweep.
    pub fn expand(self, u: &[f64], dual: bool) -> Blocks {
        assert_eq!(u.len(), self.len());
        let q = self.singles();
        let mut b: Blocks = std::array::from_fn(|s| vec![0.; if s < 2 { q } else { q * q }]);
        self.entries(dual, |k, s, r, c| b[s][r] += c * u[k]);
        b
    }

    /// Project five spin blocks back into a pure spin sector. An empty
    /// derivative panel denotes a zero contribution.
    pub fn project(self, b: [&[f64]; 5], dual: bool) -> Vec<f64> {
        let mut x = vec![0.; self.len()];
        self.entries(dual, |k, s, r, c| {
            if !b[s].is_empty() {
                x[k] += c * b[s][r]
            }
        });
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Both spin projections are isometries in determinant space and
    /// mutually orthogonal, including repeated holes or particles.
    #[test]
    fn determinant_metric_and_total_spin() {
        for (o, v) in [(1, 1), (1, 4), (3, 1), (2, 3), (4, 5)] {
            for spin in [EomSpin::Singlet, EomSpin::Triplet] {
                let s = Space { o, v, spin };
                let r = (0..s.len())
                    .map(|i| (i as f64 + 0.25).cos())
                    .collect::<Vec<_>>();
                let d = s.expand(&r, false);
                let same = s.project(d.each_ref().map(Vec::as_slice), true);
                assert!(r.iter().zip(same).all(|(a, b)| (a - b).abs() < 2e-14));
                let other = Space {
                    spin: if spin == EomSpin::Singlet {
                        EomSpin::Triplet
                    } else {
                        EomSpin::Singlet
                    },
                    ..s
                };
                assert!(other
                    .project(d.each_ref().map(Vec::as_slice), true)
                    .iter()
                    .all(|x| x.abs() < 2e-14));
                if spin == EomSpin::Singlet {
                    for (row, &aa) in d[2].iter().enumerate() {
                        let base = row / (v * v) * (v * v);
                        let perm = base + (row % v) * v + (row / v) % v;
                        assert!((aa - d[3][row] + d[3][perm]).abs() < 2e-14)
                    }
                }
            }
        }
    }
}
