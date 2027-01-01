//! Closed-shell CC2 in the T1-transformed basis. See Christiansen, Koch
//! and Jørgensen, Chem. Phys. Lett. 243, 409 (1995), Eqs. (1),(4),(7),
//! Hättig and Weigend, JCP 113, 5154 (2000), Table I and Eqs. (11)-(15),
//! and Hättig and Hald, PCCP 4, 2111 (2002), Eqs. (14)-(19).
//! The RI singlet and triplet papers have DOIs 10.1063/1.1290013
//! and 10.1039/B110847F respectively.
//!
//! x_ia is a spatial singles amplitude. A double is an *ordered* pair
//! ia,jb without permutation factors, so that its singlet contraction is
//! 2 t_ia,jb - t_ib,ja. All energies and residuals are in hartree.
//! CC2 uses an unscaled, nonsymmetric Jacobian. ADC(2) shares only the
//! tensor representation and records its separate equations in adc2.

use super::plan::{view as m, Id, Plan, FIXED, R, T};
use super::types::{Cc2Spin, Theory};
use anyhow::{ensure, Result};
use ndarray::Array2;

/// Occupied and virtual counts after the frozen-core partition, and
/// number of columns in each two-electron integral factor.
#[derive(Clone, Copy)]
pub(in crate::correlation) struct Space {
    pub o: usize,
    pub v: usize,
    pub k: usize,
}

/// Packed *active* pair (pq), zero-based, in triangular order.
pub(in crate::correlation) fn pair(p: usize, q: usize) -> usize {
    let (a, b) = (p.max(q), p.min(q));
    a * (a + 1) / 2 + b
}

/// Blocks of an integral factor (pq|P). The first index varies slowest.
/// Left and right factors need not coincide, but their product must
/// represent the same symmetric interaction for every pair of indices.
#[derive(Clone, Copy)]
pub(in crate::correlation) struct Leg {
    pub ov: Id,
    pub vv: Id,
    pub oo: Id,
}
/// X_ca=(a^ c|P), Y_ki=(k i^|P). The hat on a particle subtracts the
/// occupied component, while the hat on a hole adds the virtual component.
#[derive(Clone, Copy)]
pub(in crate::correlation) struct Dressing {
    pub x: Id,
    pub y: Id,
}

/// Factored interaction for CC2 and fitted ADC, or the minimal exact
/// four-centre panels used in the conventional ADC equations.
#[derive(Clone, Copy)]
pub(in crate::correlation) enum Integrals {
    Factors(Leg, Leg),
    Direct(crate::correlation::adc2::Direct),
}

/// Labels of the independent orbital and correlation integral blocks.
#[derive(Clone, Copy)]
pub(in crate::correlation) struct Primitive {
    pub oo: Id,
    pub vv: Id,
    pub integrals: Integrals,
}

/// Labels of a single spin channel of the response equations.
#[derive(Clone, Copy)]
pub(in crate::correlation) struct Root {
    /// Stored zeroth plus first-order singles matrix for ADC guesses.
    pub cis: Option<Id>,
    pub r: Id,
    pub w: Id,
    pub source: Id,
    pub doubles: Id,
    pub residual: Id,
    pub norm: Id,
    pub total: Id,
}

/// Ground equations with an optional, spin-adapted response extension.
pub(super) struct Model {
    pub plan: Plan,
    pub space: Space,
    pub input: Primitive,
    pub gap: Id,
    pub theory: Theory,
    /// Ground singles and their residual. Absent in ADC(2).
    pub cluster: Option<(Id, Id)>,
    pub energy: Id,
    pub root: Option<Root>,
}

impl Space {
    pub fn m(self) -> usize {
        self.o * self.v
    }
    pub fn n(self) -> usize {
        self.o + self.v
    }
    /// Expand triangular rows once, preserving the real AO product symmetry.
    pub fn blocks(self, g: &Array2<f64>) -> [Vec<f64>; 3] {
        let Self { o, v, k } = self;
        let block = |i0: usize, n: usize, j0: usize, l: usize| {
            let mut z = Vec::with_capacity(n * l * k);
            for i in i0..i0 + n {
                for j in j0..j0 + l {
                    z.extend(g.row(pair(i, j)).iter().copied());
                }
            }
            z
        };
        [block(0, o, o, v), block(o, v, o, v), block(0, o, 0, o)]
    }
    /// Transpose of blocks. Equal off-diagonal rows contribute to a
    /// single packed multiplier without a multiplicity on the diagonal.
    pub fn collect(self, leg: Leg, bar: &[Vec<f64>]) -> Array2<f64> {
        let Self { o, v, k } = self;
        let mut out = Array2::zeros((pair(o + v, 0), k));
        let mut block = |id: Id, i0: usize, n: usize, j0: usize, l: usize| {
            if bar[id].is_empty() {
                return;
            }
            for i in 0..n {
                for j in 0..l {
                    let start = (i * l + j) * k;
                    for (x, y) in out
                        .row_mut(pair(i + i0, j + j0))
                        .iter_mut()
                        .zip(&bar[id][start..start + k])
                    {
                        *x += y;
                    }
                }
            }
        };
        block(leg.ov, 0, o, o, v);
        block(leg.vv, o, v, o, v);
        block(leg.oo, 0, o, 0, o);
        out
    }
    pub(in crate::correlation) fn input(self, p: &mut Plan, g: &Array2<f64>) -> Leg {
        let [ov, vv, oo] = self.blocks(g);
        Leg {
            ov: p.input(ov, FIXED),
            vv: p.input(vv, FIXED),
            oo: p.input(oo, FIXED),
        }
    }
    /// Swap the two orbital indices in a three-index array.
    fn swap(self, p: &mut Plan, id: Id, rows: usize, cols: usize) -> Id {
        p.perm(id, [rows, cols, self.k, 1], [1, 0, 2, 3])
    }
    /// First changes of X_ca and Y_ki due to the singles u (t or r).
    fn dress_change(self, p: &mut Plan, b: Leg, u: Id) -> Dressing {
        let Self { o, v, k } = self;
        let dx = p.product(m(u, o, v).t(), m(b.ov, o, v * k));
        let dx = self.swap(p, dx, v, v);
        let zt = self.swap(p, b.ov, o, v);
        let dy = p.product(m(u, o, v), m(zt, v, o * k));
        let dy = self.swap(p, dy, o, o);
        Dressing {
            x: p.sum(&[(-1., dx)]),
            y: dy,
        }
    }
    /// Variation r_ic X_ca - r_ka Y_ki of the transformed (ai|P) factor.
    pub(in crate::correlation) fn delta_pair(self, p: &mut Plan, u: Id, d: Dressing) -> Id {
        let Self { o, v, k } = self;
        let pos = p.product(m(u, o, v), m(d.x, v, v * k));
        let neg = p.product(m(u, o, v).t(), m(d.y, o, o * k));
        let neg = self.swap(p, neg, v, o);
        p.sum(&[(1., pos), (-1., neg)])
    }
    /// Particle and hole substitutions commute. Use a single dressed leg
    /// in the quadratic piece so that -t_ka t_ic (kc|P) occurs only once.
    fn dressed(self, p: &mut Plan, b: Leg, t: Id) -> (Dressing, Id) {
        let change = self.dress_change(p, b, t);
        let d = Dressing {
            x: p.sum(&[(1., b.vv), (1., change.x)]),
            y: p.sum(&[(1., b.oo), (1., change.y)]),
        };
        let dp = self.delta_pair(p, t, Dressing { x: d.x, y: b.oo });
        (d, p.sum(&[(1., b.ov), (1., dp)]))
    }
    /// The exchange part of Fhat_ai is -sum_kcQ X_ca,Q t_kc Y_ki,Q.
    fn ex_ai(self, p: &mut Plan, x: Id, t: Id, y: Id) -> Id {
        let Self { o, v, k } = self;
        let a = p.product(m(t, o, v), m(x, v, v * k));
        let a = self.swap(p, a, o, v);
        let b = self.swap(p, y, o, o);
        p.product(m(b, o, o * k), m(a, v, o * k).t())
    }
    /// Fhat_jb has no further particle or hole rotation. For a
    /// spin-odd transition density the direct term vanishes.
    fn f_jb(self, p: &mut Plan, a: Leg, b: Leg, t: Id, j: Id, spin: f64) -> Id {
        let Self { o, v, k } = self;
        let z = self.swap(p, a.ov, o, v);
        let z = p.product(m(t, o, v), m(z, v, o * k));
        let z = self.swap(p, z, o, o);
        let w = self.swap(p, b.ov, o, v);
        let ex = p.product(m(z, o, o * k), m(w, v, o * k).t());
        let coul = p.product(m(a.ov, o * v, k), m(j, k, 1));
        p.sum(&[(spin, coul), (-1., ex)])
    }
    /// G-H part of the residual in Table I of Hättig and Weigend.
    /// Z_ic,Q X_ca,Q - Z_ka,Q Y_ki,Q, with Z_ia,Q = T_ia,jb B_jb,Q.
    pub(in crate::correlation) fn gh(self, p: &mut Plan, d: Dressing, z: Id) -> Id {
        let Self { o, v, k } = self;
        let xt = self.swap(p, d.x, v, v);
        let yt = self.swap(p, d.y, o, o);
        let zt = self.swap(p, z, o, v);
        let g = p.product(m(z, o, v * k), m(xt, v, v * k).t());
        let h = p.product(m(yt, o, o * k), m(zt, v, o * k).t());
        p.sum(&[(1., g), (-1., h)])
    }
    /// Swap virtual indices only, leaving both occupied labels fixed.
    pub(in crate::correlation) fn exchange(self, p: &mut Plan, x: Id) -> Id {
        p.perm(x, [self.o, self.v, self.o, self.v], [0, 3, 2, 1])
    }
}

impl Model {
    /// Release trial-only operators when a spectrum was requested together
    /// with a ground-state energy derivative.
    pub fn truncate_to_ground(&mut self) {
        self.root = None;
        self.plan.truncate(self.energy + 1);
    }

    /// Record the selected equations with an exact RHF Fock operator and
    /// either conventional or RI correlation integrals. F_ia is zero on the
    /// reference manifold, including under relaxed, field-free displacements.
    pub fn new(
        energies: &[f64],
        o: usize,
        left: &Array2<f64>,
        right: Option<&Array2<f64>>,
        spin: Option<Cc2Spin>,
        pole: f64,
        theory: Theory,
    ) -> Result<Self> {
        let n = energies.len();
        ensure!(
            o > 0
                && o < n
                && left.ncols() > 0
                && left.nrows() == pair(n, 0)
                && match right {
                    Some(b) => left.dim() == b.dim(),
                    None => matches!(theory, Theory::Adc2(_)) && left.ncols() == pair(n, 0),
                },
            "invalid {} active orbital or integral dimensions",
            theory.name()
        );
        let v = n - o;
        // For four-centre ADC, the right-hand column already is jb.
        let k = if right.is_some() { left.ncols() } else { o * v };
        let s = Space { o, v, k };
        let q = s.m();
        let mut p = Plan::new(pole);
        let diag = |d: &[f64]| {
            let mut out = vec![0.; d.len() * d.len()];
            for (i, &e) in d.iter().enumerate() {
                out[i * d.len() + i] = e;
            }
            out
        };
        let oo = p.input(diag(&energies[..o]), FIXED);
        let vv = p.input(diag(&energies[o..]), FIXED);
        let gap = p.gap(oo, vv, o, v);
        let integrals = match right {
            Some(b) => Integrals::Factors(s.input(&mut p, left), s.input(&mut p, b)),
            None => Integrals::Direct(crate::correlation::adc2::Direct::record(
                s,
                &mut p,
                left,
                spin.is_some(),
            )),
        };
        let input = Primitive { oo, vv, integrals };
        if let Theory::Adc2(scaling) = theory {
            let (energy, root) =
                crate::correlation::adc2::record(&mut p, s, input, gap, spin, scaling);
            p.run(0..p.ops.len(), FIXED | R)?;
            return Ok(Self {
                plan: p,
                space: s,
                input,
                gap,
                theory,
                cluster: None,
                energy,
                root,
            });
        }
        let Integrals::Factors(a, b) = integrals else {
            unreachable!("CC2 always uses two interaction factors")
        };
        let t = p.input(vec![0.; q], T);
        let (da, pa) = s.dressed(&mut p, a, t);
        let (db, pb) = s.dressed(&mut p, b, t);
        let j = p.product(m(b.ov, q, k).t(), m(t, q, 1));
        let fjb = s.f_jb(&mut p, a, b, t, j, 2.);
        let coul = p.product(m(pa, q, k), m(j, k, 1));
        let ex = s.ex_ai(&mut p, da.x, t, db.y);
        let dt = p.product(m(gap, q, q), m(t, q, 1));
        let g = p.product(m(pa, q, k), m(pb, q, k).t());
        let minus = p.sum(&[(-1., g)]);
        let t2 = p.doubles(minus, gap, None);
        let kt = s.exchange(&mut p, t2);
        let tilde = p.sum(&[(2., t2), (-1., kt)]);
        let z = p.product(m(tilde, q, q), m(b.ov, q, k));
        let gh = s.gh(&mut p, da, z);
        let i = p.product(m(tilde, q, q), m(fjb, q, 1));
        let omega = p.sum(&[(1., dt), (2., coul), (-1., ex), (1., gh), (1., i)]);
        // E_c = (ia|jb) [2 t_ij^ab - t_ij^ba + 2 t_i^a t_j^b - t_i^b t_j^a].
        // t·Fhat_ov supplies the disconnected part, exactly once.
        let pair_energy = p.product(m(a.ov, q * k, 1).t(), m(z, q * k, 1));
        let single_energy = p.product(m(t, q, 1).t(), m(fjb, q, 1));
        let energy = p.sum(&[(1., pair_energy), (1., single_energy)]);
        let root = spin.map(|channel| {
            // The trial orbital replacement is r in alpha, eta*r in beta.
            // c counts the direct alpha+beta transition density. Exchange
            // survives even for the charge-neutral triplet.
            let c = if channel == Cc2Spin::Singlet { 2. } else { 0. };
            let r = p.input(vec![0.; q], R);
            let w = p.input(vec![0.], R);
            let dpa = s.delta_pair(&mut p, r, da);
            let u = p.product(m(dpa, q, k), m(pb, q, k).t());
            let ut = p.transpose(u, q, q);
            let us = p.sum(&[(1., u), (1., ut)]);
            let usx = s.exchange(&mut p, us);
            // Combine same-spin U+U^T-P_ab(U+U^T) and opposite-spin
            // U+eta U^T before solving for the doubles. The *minus* sign
            // belongs to the Schur elimination, not to the full Jacobian.
            let source = p.sum(&[(-2., u), (-c, ut), (1., usx)]);
            let doubles = p.doubles(source, gap, Some(w));
            let zr = p.product(m(doubles, q, q), m(b.ov, q, k));
            let ghr = s.gh(&mut p, da, zr);
            let ri = p.product(m(doubles, q, q), m(fjb, q, 1));
            let ra = s.dress_change(&mut p, a, r);
            let rb = s.dress_change(&mut p, b, r);
            let ghd = s.gh(&mut p, ra, z);
            let jr = p.product(m(b.ov, q, k).t(), m(r, q, 1));
            let df = s.f_jb(&mut p, a, b, r, jr, c);
            let tr = p.sum(&[(c, t2), (-1., kt)]);
            let ti = p.product(m(tr, q, q), m(df, q, 1));
            let dr = p.product(m(gap, q, q), m(r, q, 1));
            let j1 = p.product(m(dpa, q, k), m(j, k, 1));
            let j2 = p.product(m(pa, q, k), m(jr, k, 1));
            let k1 = s.ex_ai(&mut p, ra.x, t, db.y);
            let k2 = s.ex_ai(&mut p, da.x, r, db.y);
            let k3 = s.ex_ai(&mut p, da.x, t, rb.y);
            let wr = p.scale(w, r);
            let residual = p.sum(&[
                (1., dr),
                (2., j1),
                (c, j2),
                (-1., k1),
                (-1., k2),
                (-1., k3),
                (1., ghr),
                (1., ghd),
                (1., ri),
                (1., ti),
                (-1., wr),
            ]);
            // Only the derivative of this norm enters the bordered solve.
            let norm = p.product(m(r, q, 1).t(), m(r, q, 1));
            let total = p.sum(&[(1., energy), (1., w)]);
            Root {
                cis: None,
                r,
                w,
                source,
                doubles,
                residual,
                norm,
                total,
            }
        });
        p.run(0..p.ops.len(), T | R | FIXED)?;
        Ok(Self {
            plan: p,
            space: s,
            input,
            gap,
            theory,
            cluster: Some((t, omega)),
            energy,
            root,
        })
    }
    /// Update the ground equations without touching trial-vector work.
    pub fn ground(&mut self, t: &[f64]) -> Result<()> {
        let (id, _) = self
            .cluster
            .ok_or_else(|| anyhow::anyhow!("no ground singles in ADC(2)"))?;
        self.plan.data[id].copy_from_slice(t);
        self.plan.run(id..self.energy + 1, T)
    }
    /// Assemble at a normalized, isolated right root. The folded residual,
    /// including its frequency derivative, is the one used for nuclear response.
    pub fn fold(&mut self, r: &[f64], w: f64) -> Result<()> {
        let a = self.root.unwrap();
        self.plan.data[a.r].copy_from_slice(r);
        self.plan.data[a.w][0] = w;
        self.plan.run(self.energy + 1..self.plan.ops.len(), R | T)
    }
    /// Product of the full CC2 Jacobian or symmetric ADC(2) matrix with
    /// [singles, spin-combined doubles].
    /// Use this action for a common Davidson basis even when trial energies
    /// are close to pair denominators (Hättig and Hald, Eqs. 12–15).
    pub fn apply(&mut self, x: &[f64]) -> Result<Vec<f64>> {
        let a = self.root.unwrap();
        let q = self.space.m();
        let p = &mut self.plan;
        p.data[a.r].copy_from_slice(&x[..q]);
        p.data[a.w][0] = 0.;
        p.run(self.energy + 1..a.doubles, R)?;
        p.data[a.doubles].copy_from_slice(&x[q..]);
        p.run(a.doubles + 1..a.residual + 1, R)?;
        let gap = &p.data[self.gap];
        let mut y = Vec::with_capacity(x.len());
        y.extend_from_slice(&p.data[a.residual]);
        for (i, row) in x[q..].chunks_exact(q).enumerate() {
            for (j, &z) in row.iter().enumerate() {
                y.push(z * (gap[i * q + i] + gap[j * q + j]) - p.data[a.source][i * q + j]);
            }
        }
        Ok(y)
    }
    /// Recompute trial-independent intermediates once after the last T1
    /// update, then keep them fixed throughout the block eigensolver.
    pub fn prepare_roots(&mut self) -> Result<()> {
        let q = self.space.m();
        self.fold(&vec![0.; q], 0.)
    }
}
