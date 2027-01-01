//! The second-order correction (theory note, Secs. 5-6 and Appendix A).
//!
//! Every excitation case changes a fixed set of subspaces (two to four, one
//! of them possibly the virtual space V) with fixed electron numbers. Within
//! such a block the zero-order matrix `G = E0 - H0` is a Kronecker sum of
//! local matrices, so
//!
//! ```text
//! E2(block) = sum |H~|^2 / (omega_1 + omega_2 + ...),
//! ```
//!
//! with `H~` the coupling vector transformed to the local eigenbases and
//! `omega` the local eigenvalues (theory note, Eq. E2block). The coupling
//! elements are the paper's (Appendix A of the note); each group of creation
//! operators in a written excited state is mapped to the canonical local
//! determinant of [`super::local`] with its sign, so the coupling vector and
//! the local matrices always share one basis.

use anyhow::Result;
use ndarray::{Array1, Array2, ArrayD, IxDyn};

use super::integrals::MoIntegrals;
use super::local::{apply_creations, hamiltonian_matrix, sector_basis, Spin};
use super::options::VirtualPartitioning;
use super::reference::SlgReference;
use super::result::SecondOrderParts;
use crate::numeric::linalg::LinAlg;

use Spin::{Alpha as A, Beta as B};

/// Eigenbasis of one local matrix `g`: columns of `u` (in the canonical local
/// basis; `None` for the identity) and eigenvalues `omega`.
#[derive(Clone)]
struct Mode {
    u: Option<Array2<f64>>,
    omega: Array1<f64>,
}

/// One changed subspace of an excited state: its local states (formula
/// labels, canonical index, sign) and the axes it contributes.
struct Group {
    /// For each local state: the orbital (or root) labels the formula reads,
    /// the tensor indices (one per axis of this group), and the sign of the
    /// written creation string relative to the canonical determinant.
    states: Vec<(Vec<usize>, Vec<usize>, f64)>,
    modes: Vec<Mode>,
    /// Two electrons in V: which dense V2 mode replaces the two
    /// one-electron axes (0: beta-alpha, 1: alpha-alpha, 2: beta-beta).
    two_virtual: Option<usize>,
}

/// Which written creation pattern a geminal group follows.
#[derive(Clone, Copy)]
enum Pattern {
    /// `i_b j_a k_b`, i > k: (n_a, n_b) = (1, 2); labels [i, j, k].
    ThreeBeta,
    /// `i_a j_b k_a`, i > k: (2, 1); labels [i, j, k].
    ThreeAlpha,
    /// `i_a j_a`, i > j: (2, 0); labels [i, j].
    TwoAlpha,
    /// `i_b j_b`, i > j: (0, 2); labels [i, j].
    TwoBeta,
    /// `i_b j_a k_b l_a`, i > k, j > l: (2, 2); labels [i, j, k, l].
    FourBetaFirst,
    /// `i_a j_b k_a l_b`, i > k, j > l: (2, 2); labels [i, j, k, l].
    FourAlphaFirst,
    /// `i_a`: (1, 0); labels [i].
    OneAlpha,
    /// `i_b`: (0, 1); labels [i].
    OneBeta,
    /// No electron: (0, 0); no labels.
    Empty,
    /// An excited M_S = 0 geminal state; labels [root].
    Excited,
}

impl Pattern {
    fn needs_two_orbitals(self) -> bool {
        matches!(
            self,
            Pattern::ThreeBeta
                | Pattern::ThreeAlpha
                | Pattern::TwoAlpha
                | Pattern::TwoBeta
                | Pattern::FourBetaFirst
                | Pattern::FourAlphaFirst
                | Pattern::Excited
        )
    }
}

/// Virtual-space patterns.
#[derive(Clone, Copy)]
enum VPattern {
    OneAlpha,
    OneBeta,
    /// `i_b j_a`.
    BetaAlpha,
    /// `i_a j_a`, antisymmetric.
    AlphaAlpha,
    /// `i_b j_b`, antisymmetric.
    BetaBeta,
}

pub(crate) struct Pt2<'a> {
    ints: &'a MoIntegrals,
    reference: &'a SlgReference,
    owner: Vec<Option<usize>>,
    /// Position of each MO inside its subspace.
    local: Vec<usize>,
    n_g: usize,
    n_v: usize,
    /// Eigen decompositions of `F^sigma` in V (V1 one-electron modes).
    v_one: [Mode; 2],
    /// Dense two-electron V modes for V2: (beta, alpha), (alpha, alpha),
    /// (beta, beta).
    v_two: Option<[Mode; 3]>,
    /// Geminals excluded from every excitation (frozen core).
    frozen: Vec<bool>,
    linalg: &'a LinAlg,
}

impl<'a> Pt2<'a> {
    pub fn new(
        ints: &'a MoIntegrals,
        reference: &'a SlgReference,
        owner: Vec<Option<usize>>,
        with_v2: bool,
        linalg: &'a LinAlg,
    ) -> Result<Self> {
        let n_g = ints.n_g;
        let n_v = ints.n_v();
        let mut local = vec![0; ints.n_mo];
        for g in &reference.geminals {
            for (k, &p) in g.orbitals.iter().enumerate() {
                local[p] = k;
            }
        }
        let fv = |spin: usize| {
            Array2::from_shape_fn((n_v, n_v), |(a, b)| reference.fock[spin][(n_g + a, n_g + b)])
        };
        let mut v_one = Vec::with_capacity(2);
        for spin in 0..2 {
            let (w, u) = if n_v > 0 {
                linalg.eigh(&fv(spin))?
            } else {
                (Array1::zeros(0), Array2::zeros((0, 0)))
            };
            v_one.push(Mode { u: Some(u), omega: -w });
        }
        let v_one = [v_one[0].clone(), v_one[1].clone()];
        let v_two = if with_v2 && n_v > 0 {
            let dense = |s1: usize, s2: usize| -> Result<Mode> {
                let f1 = fv(s1);
                let f2 = fv(s2);
                let n = n_v * n_v;
                let mut m = Array2::<f64>::zeros((n, n));
                for a in 0..n_v {
                    for b in 0..n_v {
                        for c in 0..n_v {
                            for d in 0..n_v {
                                let mut v = ints.dirac(n_g + a, n_g + b, n_g + c, n_g + d);
                                if b == d {
                                    v += f1[(a, c)];
                                }
                                if a == c {
                                    v += f2[(b, d)];
                                }
                                m[(a * n_v + b, c * n_v + d)] = v;
                            }
                        }
                    }
                }
                let (w, u) = linalg.eigh(&m)?;
                Ok(Mode { u: Some(u), omega: -w })
            };
            Some([dense(1, 0)?, dense(0, 0)?, dense(1, 1)?])
        } else {
            None
        };
        Ok(Self {
            ints,
            reference,
            owner,
            local,
            n_g,
            n_v,
            v_one,
            v_two,
            frozen: vec![false; reference.geminals.len()],
            linalg,
        })
    }

    /// Freezes the given geminals (frozen core).
    pub fn freeze(&mut self, frozen: &[usize]) {
        for &mu in frozen {
            self.frozen[mu] = true;
        }
    }

    // ---- reference quantities -------------------------------------------

    fn orbs(&self, mu: usize) -> &[usize] {
        &self.reference.geminals[mu].orbitals
    }

    /// Reference coefficient `C_xy` of the geminal that owns x and y.
    fn c(&self, x: usize, y: usize) -> f64 {
        let mu = self.owner[x].expect("coefficient of a virtual orbital");
        debug_assert_eq!(self.owner[y], Some(mu));
        self.reference.geminals[mu].coefficients[(self.local[x], self.local[y])]
    }

    fn excited(&self, mu: usize, root: usize) -> &Array2<f64> {
        &self.reference.geminals[mu].states[root].1
    }

    /// Transition density `P^alpha_ij(xi 0) = (C_xi^T C_0)_ij`.
    fn pa(&self, mu: usize, root: usize, i: usize, j: usize) -> f64 {
        let cx = self.excited(mu, root);
        let c0 = &self.reference.geminals[mu].coefficients;
        let (li, lj) = (self.local[i], self.local[j]);
        (0..cx.nrows()).map(|k| cx[(k, li)] * c0[(k, lj)]).sum()
    }

    /// Transition density `P^beta_ij(xi 0) = (C_0 C_xi^T)_ji`.
    fn pb(&self, mu: usize, root: usize, i: usize, j: usize) -> f64 {
        let cx = self.excited(mu, root);
        let c0 = &self.reference.geminals[mu].coefficients;
        let (li, lj) = (self.local[i], self.local[j]);
        (0..cx.ncols()).map(|l| c0[(lj, l)] * cx[(li, l)]).sum()
    }

    fn h(&self, spin: Spin, i: usize, j: usize) -> f64 {
        self.reference.heff_cross(self.ints, &self.owner, spin.index(), i, j)
    }

    fn d(&self, p: usize, q: usize, r: usize, s: usize) -> f64 {
        self.ints.dirac(p, q, r, s)
    }

    fn ad(&self, p: usize, q: usize, r: usize, s: usize) -> f64 {
        self.ints.adirac(p, q, r, s)
    }

    // ---- local groups ---------------------------------------------------

    fn geminal_mode(&self, mu: usize, n_alpha: usize, n_beta: usize) -> (Vec<u32>, Mode) {
        let g = &self.reference.geminals[mu];
        let d = g.dimension();
        let basis = sector_basis(d, n_alpha, n_beta);
        let orbitals = g.orbitals.clone();
        let two = |i: usize, j: usize, k: usize, l: usize| {
            self.ints.dirac(orbitals[i], orbitals[j], orbitals[k], orbitals[l])
        };
        let hm = hamiltonian_matrix(d, &basis, &g.heff[0], &g.heff[1], &two);
        let n = basis.len();
        let gmat = Array2::<f64>::eye(n) * g.energy - hm;
        let (w, u) = self.linalg.eigh(&gmat).expect("small symmetric eigenproblem");
        (basis, Mode { u: Some(u), omega: w })
    }

    fn geminal_group(&self, mu: usize, pattern: Pattern) -> Group {
        let o = self.orbs(mu).to_vec();
        if let Pattern::Excited = pattern {
            let g = &self.reference.geminals[mu];
            let roots: Vec<usize> = (0..g.states.len()).filter(|&k| k != g.reference_root).collect();
            let omega = Array1::from_iter(roots.iter().map(|&k| g.energy - g.states[k].0));
            let states = roots
                .iter()
                .enumerate()
                .map(|(slot, &k)| (vec![k], vec![slot], 1.0))
                .collect();
            return Group {
                states,
                modes: vec![Mode { u: None, omega }],
                two_virtual: None,
            };
        }
        let (n_alpha, n_beta, strings): (usize, usize, Vec<(Vec<usize>, Vec<(usize, Spin)>)>) =
            match pattern {
                Pattern::ThreeBeta => (
                    1,
                    2,
                    (0..2).map(|j| (vec![o[1], o[j], o[0]], vec![(1, B), (j, A), (0, B)])).collect(),
                ),
                Pattern::ThreeAlpha => (
                    2,
                    1,
                    (0..2).map(|j| (vec![o[1], o[j], o[0]], vec![(1, A), (j, B), (0, A)])).collect(),
                ),
                Pattern::TwoAlpha => (2, 0, vec![(vec![o[1], o[0]], vec![(1, A), (0, A)])]),
                Pattern::TwoBeta => (0, 2, vec![(vec![o[1], o[0]], vec![(1, B), (0, B)])]),
                Pattern::FourBetaFirst => (
                    2,
                    2,
                    vec![(vec![o[1], o[1], o[0], o[0]], vec![(1, B), (1, A), (0, B), (0, A)])],
                ),
                Pattern::FourAlphaFirst => (
                    2,
                    2,
                    vec![(vec![o[1], o[1], o[0], o[0]], vec![(1, A), (1, B), (0, A), (0, B)])],
                ),
                Pattern::OneAlpha => (
                    1,
                    0,
                    (0..o.len()).map(|x| (vec![o[x]], vec![(x, A)])).collect(),
                ),
                Pattern::OneBeta => (
                    0,
                    1,
                    (0..o.len()).map(|x| (vec![o[x]], vec![(x, B)])).collect(),
                ),
                Pattern::Empty => (0, 0, vec![(vec![], vec![])]),
                Pattern::Excited => unreachable!(),
            };
        let (basis, mode) = self.geminal_mode(mu, n_alpha, n_beta);
        let states = strings
            .into_iter()
            .map(|(labels, string)| {
                let (det, sign) = apply_creations(&string).expect("valid local string");
                let index = basis.iter().position(|&b| b == det).expect("state in sector");
                (labels, vec![index], sign)
            })
            .collect();
        Group {
            states,
            modes: vec![mode],
            two_virtual: None,
        }
    }

    fn virtual_group(&self, pattern: VPattern) -> Group {
        let g0 = self.n_g;
        let nv = self.n_v;
        match pattern {
            VPattern::OneAlpha | VPattern::OneBeta => {
                let spin = if matches!(pattern, VPattern::OneAlpha) { 0 } else { 1 };
                Group {
                    states: (0..nv).map(|a| (vec![g0 + a], vec![a], 1.0)).collect(),
                    modes: vec![self.v_one[spin].clone()],
                    two_virtual: None,
                }
            }
            VPattern::BetaAlpha => Group {
                states: (0..nv)
                    .flat_map(|a| (0..nv).map(move |b| (vec![g0 + a, g0 + b], vec![a, b], 1.0)))
                    .collect(),
                modes: vec![self.v_one[1].clone(), self.v_one[0].clone()],
                two_virtual: Some(0),
            },
            VPattern::AlphaAlpha | VPattern::BetaBeta => {
                let spin = if matches!(pattern, VPattern::AlphaAlpha) { 0 } else { 1 };
                Group {
                    states: (0..nv)
                        .flat_map(|a| {
                            (0..nv)
                                .filter(move |&b| b != a)
                                .map(move |b| (vec![g0 + a, g0 + b], vec![a, b], 1.0))
                        })
                        .collect(),
                    modes: vec![self.v_one[spin].clone(), self.v_one[spin].clone()],
                    two_virtual: Some(if spin == 0 { 1 } else { 2 }),
                }
            }
        }
    }

    // ---- block evaluation -------------------------------------------------

    /// Fills the coupling tensor of one block and returns its V1 and (when
    /// requested and V holds two electrons) V2 energies.
    fn block_energy(
        &self,
        groups: &[Group],
        scale: f64,
        formula: &dyn Fn(&[&[usize]]) -> f64,
        smallest: &mut f64,
    ) -> (f64, Option<f64>) {
        let shape: Vec<usize> = groups
            .iter()
            .flat_map(|g| g.modes.iter().map(|m| m.omega.len()))
            .collect();
        if shape.iter().any(|&n| n == 0) || groups.iter().any(|g| g.states.is_empty()) {
            return (0.0, Some(0.0));
        }
        let mut h = ArrayD::<f64>::zeros(IxDyn(&shape));
        let mut choice = vec![0usize; groups.len()];
        let mut nonzero = false;
        'combinations: loop {
            let labels: Vec<&[usize]> = groups
                .iter()
                .zip(&choice)
                .map(|(g, &k)| g.states[k].0.as_slice())
                .collect();
            let value = formula(&labels);
            if value != 0.0 {
                let mut index = Vec::with_capacity(shape.len());
                let mut sign = 1.0;
                for (g, &k) in groups.iter().zip(&choice) {
                    index.extend_from_slice(&g.states[k].1);
                    sign *= g.states[k].2;
                }
                h[IxDyn(&index)] += sign * value;
                nonzero = true;
            }
            let mut pos = groups.len();
            loop {
                if pos == 0 {
                    break 'combinations;
                }
                pos -= 1;
                choice[pos] += 1;
                if choice[pos] < groups[pos].states.len() {
                    break;
                }
                choice[pos] = 0;
            }
        }
        if !nonzero {
            return (0.0, Some(0.0));
        }
        let modes: Vec<&Mode> = groups.iter().flat_map(|g| g.modes.iter()).collect();
        let e1 = kronecker_energy(h.clone(), &modes, scale, smallest);
        let e2 = match groups.first().and_then(|g| g.two_virtual) {
            Some(which) => self.v_two.as_ref().map(|dense| {
                let nv = self.n_v;
                let mut merged_shape = vec![nv * nv];
                merged_shape.extend_from_slice(&shape[2..]);
                let merged = h
                    .as_standard_layout()
                    .to_owned()
                    .into_shape(IxDyn(&merged_shape))
                    .expect("merge virtual axes");
                let mut dense_modes: Vec<&Mode> = vec![&dense[which]];
                dense_modes.extend(groups[1..].iter().flat_map(|g| g.modes.iter()));
                kronecker_energy(merged, &dense_modes, scale, smallest)
            }),
            None => Some(e1),
        };
        (e1, e2)
    }

    /// The second-order energy, case by case.
    pub fn evaluate(&self, partitioning: VirtualPartitioning, both: bool) -> SecondOrderParts {
        let n = self.reference.geminals.len();
        let two = |mu: usize| self.orbs(mu).len() == 2;
        // Frozen (core) geminals take part in no excitation.
        let active: Vec<usize> = (0..n).filter(|&m| !self.frozen[m]).collect();
        let mut parts = SecondOrderParts {
            smallest_denominator: f64::INFINITY,
            ..SecondOrderParts::default()
        };
        let mut smallest = f64::INFINITY;
        let mut two_v1 = 0.0;
        let mut two_v2 = 0.0;
        let want_v2 = matches!(partitioning, VirtualPartitioning::V2) || both;

        // Helper: run one block and accumulate.
        let mut add = |name: &str,
                       groups: Vec<Group>,
                       scale: f64,
                       formula: &dyn Fn(&[&[usize]]) -> f64,
                       class: u8,
                       parts: &mut SecondOrderParts| {
            let (e1, e2) = self.block_energy(&groups, scale, formula, &mut smallest);
            match class {
                0 => parts.static_part += e1,
                1 => parts.one_virtual += e1,
                _ => {
                    two_v1 += e1;
                    if want_v2 {
                        two_v2 += e2.unwrap_or(0.0);
                    }
                }
            }
            let shown = if class == 2 && matches!(partitioning, VirtualPartitioning::V2) {
                e2.unwrap_or(0.0)
            } else {
                e1
            };
            if let Some(entry) = parts.by_case.iter_mut().find(|(k, _)| k == name) {
                entry.1 += shown;
            } else {
                parts.by_case.push((name.to_string(), shown));
            }
        };

        let pg = |mu: usize, p: Pattern| self.geminal_group(mu, p);

        // ---------------- Category II ----------------
        for mu in active.iter().copied() {
            for nu in active.iter().copied() {
                if nu == mu {
                    continue;
                }
                if two(mu) {
                    // Case 1: mu (1,2) <- beta from nu, nu (1,0).
                    let f = |l: &[&[usize]]| {
                        let (i, j, k, ll) = (l[0][0], l[0][1], l[0][2], l[1][0]);
                        let z = |i: usize, k: usize| {
                            let mut first = 0.0;
                            for &lp in self.orbs(nu) {
                                first += self.h(B, k, lp) * self.c(lp, ll);
                                for &mp in self.orbs(nu) {
                                    first += self.d(k, ll, mp, lp) * self.c(mp, lp);
                                }
                            }
                            let mut second = 0.0;
                            for &lp in self.orbs(nu) {
                                let mut inner = 0.0;
                                for &ip in self.orbs(mu) {
                                    inner += self.d(k, j, lp, ip) * self.c(i, ip);
                                }
                                for &jp in self.orbs(mu) {
                                    inner += self.d(i, k, jp, lp) * self.c(jp, j);
                                }
                                second += self.c(lp, ll) * inner;
                            }
                            self.c(i, j) * first + second
                        };
                        z(i, k) - z(k, i)
                    };
                    add("1", vec![pg(mu, Pattern::ThreeBeta), pg(nu, Pattern::OneAlpha)], 1.0, &f, 0, &mut parts);
                    // Case 2: conjugate.
                    let f = |l: &[&[usize]]| {
                        let (i, j, k, ll) = (l[0][0], l[0][1], l[0][2], l[1][0]);
                        let z = |i: usize, k: usize| {
                            let mut first = 0.0;
                            for &lp in self.orbs(nu) {
                                first += self.h(A, k, lp) * self.c(ll, lp);
                                for &mp in self.orbs(nu) {
                                    first += self.d(k, ll, mp, lp) * self.c(lp, mp);
                                }
                            }
                            let mut second = 0.0;
                            for &lp in self.orbs(nu) {
                                let mut inner = 0.0;
                                for &ip in self.orbs(mu) {
                                    inner += self.d(k, j, lp, ip) * self.c(ip, i);
                                }
                                for &jp in self.orbs(mu) {
                                    inner += self.d(i, k, jp, lp) * self.c(j, jp);
                                }
                                second += self.c(ll, lp) * inner;
                            }
                            self.c(j, i) * first + second
                        };
                        z(i, k) - z(k, i)
                    };
                    add("2", vec![pg(mu, Pattern::ThreeAlpha), pg(nu, Pattern::OneBeta)], 1.0, &f, 0, &mut parts);
                }
                if two(mu) && two(nu) {
                    // Case 3: mu (2,0), nu (0,2).
                    let f = |l: &[&[usize]]| {
                        let (i, j, k, ll) = (l[0][0], l[0][1], l[1][0], l[1][1]);
                        let z = |i: usize, j: usize, k: usize, ll: usize| {
                            let mut s = 0.0;
                            for &ip in self.orbs(mu) {
                                for &kp in self.orbs(nu) {
                                    s += self.c(ip, j) * self.c(ll, kp) * self.d(i, k, kp, ip);
                                }
                            }
                            s
                        };
                        z(i, j, k, ll) - z(j, i, k, ll) - z(i, j, ll, k) + z(j, i, ll, k)
                    };
                    add("3", vec![pg(mu, Pattern::TwoAlpha), pg(nu, Pattern::TwoBeta)], 1.0, &f, 0, &mut parts);
                }
                if two(mu) && two(nu) && nu < mu {
                    // Case 5: both locally excited.
                    let f = |l: &[&[usize]]| {
                        let (xm, xn) = (l[0][0], l[1][0]);
                        let mut s = 0.0;
                        for &i in self.orbs(mu) {
                            for &ip in self.orbs(mu) {
                                for &k in self.orbs(nu) {
                                    for &kp in self.orbs(nu) {
                                        let pa_m = self.pa(mu, xm, i, ip);
                                        let pb_m = self.pb(mu, xm, i, ip);
                                        let pa_n = self.pa(nu, xn, k, kp);
                                        let pb_n = self.pb(nu, xn, k, kp);
                                        s += (pa_m * pa_n + pb_m * pb_n) * self.ad(k, i, kp, ip)
                                            + (pa_m * pb_n + pb_m * pa_n) * self.d(k, i, kp, ip);
                                    }
                                }
                            }
                        }
                        s
                    };
                    add("5", vec![pg(mu, Pattern::Excited), pg(nu, Pattern::Excited)], 1.0, &f, 0, &mut parts);
                }
                if two(mu) {
                    // Case 16: pair transfer nu -> mu.
                    let f = |l: &[&[usize]]| {
                        let (i, j, k, ll) = (l[0][0], l[0][1], l[0][2], l[0][3]);
                        let z = |i: usize, j: usize, k: usize, ll: usize| {
                            let mut s = 0.0;
                            for &m in self.orbs(nu) {
                                for &nn in self.orbs(nu) {
                                    s += self.c(nn, m) * self.d(i, j, nn, m);
                                }
                            }
                            self.c(k, ll) * s
                        };
                        z(i, j, k, ll) - z(k, j, i, ll) - z(i, ll, k, j) + z(k, ll, i, j)
                    };
                    add("16", vec![pg(mu, Pattern::FourBetaFirst), pg(nu, Pattern::Empty)], 1.0, &f, 0, &mut parts);
                }
            }
        }

        // ---------------- Category III ----------------
        for mu in active.iter().copied() {
            for nu in active.iter().copied() {
                if nu == mu {
                    continue;
                }
                for la in active.iter().copied() {
                    if la == mu || la == nu {
                        continue;
                    }
                    if two(mu) {
                        // Case 8: mu (2,2), alpha from nu, beta from lambda.
                        let f = |l: &[&[usize]]| {
                            let (i, j, k, ll) = (l[0][0], l[0][1], l[0][2], l[0][3]);
                            let (m, nn) = (l[1][0], l[2][0]);
                            let z = |i: usize, j: usize, k: usize, ll: usize| {
                                let mut s = 0.0;
                                for &mp in self.orbs(nu) {
                                    for &np in self.orbs(la) {
                                        s += self.c(mp, m) * self.c(nn, np) * self.d(ll, k, mp, np);
                                    }
                                }
                                self.c(j, i) * s
                            };
                            z(i, j, k, ll) - z(k, j, i, ll) - z(i, ll, k, j) + z(k, ll, i, j)
                        };
                        add(
                            "8",
                            vec![pg(mu, Pattern::FourAlphaFirst), pg(nu, Pattern::OneAlpha), pg(la, Pattern::OneBeta)],
                            1.0,
                            &f,
                            0,
                            &mut parts,
                        );
                    }
                    if two(mu) && two(nu) {
                        // Case 10: lambda emptied into mu (2,1) and nu (1,2).
                        let f = |l: &[&[usize]]| {
                            let (i, j, k) = (l[0][0], l[0][1], l[0][2]);
                            let (ll, m, nn) = (l[1][0], l[1][1], l[1][2]);
                            let z = |i: usize, k: usize, ll: usize, nn: usize| {
                                let mut s = 0.0;
                                for &o in self.orbs(la) {
                                    for &p in self.orbs(la) {
                                        s += self.c(o, p) * self.d(i, ll, p, o);
                                    }
                                }
                                self.c(j, k) * self.c(nn, m) * s
                            };
                            z(i, k, ll, nn) - z(k, i, ll, nn) - z(i, k, nn, ll) + z(k, i, nn, ll)
                        };
                        add(
                            "10",
                            vec![pg(mu, Pattern::ThreeAlpha), pg(nu, Pattern::ThreeBeta), pg(la, Pattern::Empty)],
                            1.0,
                            &f,
                            0,
                            &mut parts,
                        );
                        // Case 12: mu excited; nu (2,1) gains alpha from lambda (0,1).
                        let f = |l: &[&[usize]]| {
                            let xi = l[0][0];
                            let (k, ll, m) = (l[1][0], l[1][1], l[1][2]);
                            let nn = l[2][0];
                            let z = |k: usize, m: usize| {
                                let mut s = 0.0;
                                for &mp in self.orbs(la) {
                                    let mut inner = 0.0;
                                    for &j in self.orbs(mu) {
                                        for &jp in self.orbs(mu) {
                                            inner += self.pa(mu, xi, j, jp) * self.ad(j, m, jp, mp);
                                        }
                                    }
                                    for &i in self.orbs(mu) {
                                        for &ip in self.orbs(mu) {
                                            inner += self.pb(mu, xi, i, ip) * self.d(i, m, ip, mp);
                                        }
                                    }
                                    s += self.c(nn, mp) * inner;
                                }
                                self.c(ll, k) * s
                            };
                            z(k, m) - z(m, k)
                        };
                        add(
                            "12",
                            vec![pg(mu, Pattern::Excited), pg(nu, Pattern::ThreeAlpha), pg(la, Pattern::OneBeta)],
                            1.0,
                            &f,
                            0,
                            &mut parts,
                        );
                        // Case 13: conjugate.
                        let f = |l: &[&[usize]]| {
                            let xi = l[0][0];
                            let (k, ll, m) = (l[1][0], l[1][1], l[1][2]);
                            let nn = l[2][0];
                            let z = |k: usize, m: usize| {
                                let mut s = 0.0;
                                for &mp in self.orbs(la) {
                                    let mut inner = 0.0;
                                    for &j in self.orbs(mu) {
                                        for &jp in self.orbs(mu) {
                                            inner += self.pa(mu, xi, j, jp) * self.d(j, m, jp, mp);
                                        }
                                    }
                                    for &i in self.orbs(mu) {
                                        for &ip in self.orbs(mu) {
                                            inner += self.pb(mu, xi, i, ip) * self.ad(i, m, ip, mp);
                                        }
                                    }
                                    s += self.c(mp, nn) * inner;
                                }
                                self.c(k, ll) * s
                            };
                            z(k, m) - z(m, k)
                        };
                        add(
                            "13",
                            vec![pg(mu, Pattern::Excited), pg(nu, Pattern::ThreeBeta), pg(la, Pattern::OneAlpha)],
                            1.0,
                            &f,
                            0,
                            &mut parts,
                        );
                        // Case 14: mu (2,0), nu (1,2), lambda (0,1).
                        let f = |l: &[&[usize]]| {
                            let (i, j) = (l[0][0], l[0][1]);
                            let (k, ll, m) = (l[1][0], l[1][1], l[1][2]);
                            let nn = l[2][0];
                            let z = |i: usize, j: usize, k: usize, m: usize| {
                                let mut s = 0.0;
                                for &ip in self.orbs(mu) {
                                    for &np in self.orbs(la) {
                                        s += self.c(ip, j) * self.c(nn, np) * self.d(i, m, np, ip);
                                    }
                                }
                                self.c(k, ll) * s
                            };
                            z(i, j, k, m) - z(j, i, k, m) - z(i, j, m, k) + z(j, i, m, k)
                        };
                        add(
                            "14",
                            vec![pg(mu, Pattern::TwoAlpha), pg(nu, Pattern::ThreeBeta), pg(la, Pattern::OneBeta)],
                            1.0,
                            &f,
                            0,
                            &mut parts,
                        );
                        // Case 15: conjugate.
                        let f = |l: &[&[usize]]| {
                            let (i, j) = (l[0][0], l[0][1]);
                            let (k, ll, m) = (l[1][0], l[1][1], l[1][2]);
                            let nn = l[2][0];
                            let z = |i: usize, j: usize, k: usize, m: usize| {
                                let mut s = 0.0;
                                for &jp in self.orbs(mu) {
                                    for &np in self.orbs(la) {
                                        s += self.c(i, jp) * self.c(np, nn) * self.d(j, m, np, jp);
                                    }
                                }
                                self.c(ll, k) * s
                            };
                            z(i, j, k, m) - z(j, i, k, m) - z(i, j, m, k) + z(j, i, m, k)
                        };
                        add(
                            "15",
                            vec![pg(mu, Pattern::TwoBeta), pg(nu, Pattern::ThreeAlpha), pg(la, Pattern::OneAlpha)],
                            1.0,
                            &f,
                            0,
                            &mut parts,
                        );
                    }
                }
            }
        }

        // ---------------- Category IV ----------------
        for mu in active.iter().copied() {
            for nu in active.iter().copied() {
                if nu == mu || !two(mu) || !two(nu) {
                    continue;
                }
                for la in active.iter().copied() {
                    if la == mu || la == nu {
                        continue;
                    }
                    for ka in active.iter().copied() {
                        if ka == mu || ka == nu || ka == la {
                            continue;
                        }
                        let pp = |z: &dyn Fn(usize, usize, usize, usize) -> f64,
                                  i: usize,
                                  k: usize,
                                  ll: usize,
                                  nn: usize| {
                            z(i, k, ll, nn) - z(k, i, ll, nn) - z(i, k, nn, ll) + z(k, i, nn, ll)
                        };
                        if nu < mu && la < ka {
                            // Case 17.
                            let f = |l: &[&[usize]]| {
                                let (i, j, k) = (l[0][0], l[0][1], l[0][2]);
                                let (ll, m, nn) = (l[1][0], l[1][1], l[1][2]);
                                let (o, p) = (l[2][0], l[3][0]);
                                let z = |i: usize, k: usize, ll: usize, nn: usize| {
                                    let mut s = 0.0;
                                    for &op in self.orbs(la) {
                                        for &ppp in self.orbs(ka) {
                                            s += self.c(o, op) * self.c(p, ppp) * self.ad(k, nn, ppp, op);
                                        }
                                    }
                                    self.c(j, i) * self.c(m, ll) * s
                                };
                                pp(&z, i, k, ll, nn)
                            };
                            add(
                                "17",
                                vec![
                                    pg(mu, Pattern::ThreeAlpha),
                                    pg(nu, Pattern::ThreeAlpha),
                                    pg(la, Pattern::OneBeta),
                                    pg(ka, Pattern::OneBeta),
                                ],
                                1.0,
                                &f,
                                0,
                                &mut parts,
                            );
                            // Case 18.
                            let f = |l: &[&[usize]]| {
                                let (i, j, k) = (l[0][0], l[0][1], l[0][2]);
                                let (ll, m, nn) = (l[1][0], l[1][1], l[1][2]);
                                let (o, p) = (l[2][0], l[3][0]);
                                let z = |i: usize, k: usize, ll: usize, nn: usize| {
                                    let mut s = 0.0;
                                    for &op in self.orbs(la) {
                                        for &ppp in self.orbs(ka) {
                                            s += self.c(op, o) * self.c(ppp, p) * self.ad(k, nn, ppp, op);
                                        }
                                    }
                                    self.c(i, j) * self.c(ll, m) * s
                                };
                                pp(&z, i, k, ll, nn)
                            };
                            add(
                                "18",
                                vec![
                                    pg(mu, Pattern::ThreeBeta),
                                    pg(nu, Pattern::ThreeBeta),
                                    pg(la, Pattern::OneAlpha),
                                    pg(ka, Pattern::OneAlpha),
                                ],
                                1.0,
                                &f,
                                0,
                                &mut parts,
                            );
                        }
                        // Case 19.
                        let f = |l: &[&[usize]]| {
                            let (i, j, k) = (l[0][0], l[0][1], l[0][2]);
                            let (ll, m, nn) = (l[1][0], l[1][1], l[1][2]);
                            let (o, p) = (l[2][0], l[3][0]);
                            let z = |i: usize, k: usize, ll: usize, nn: usize| {
                                let mut s = 0.0;
                                for &op in self.orbs(la) {
                                    for &ppp in self.orbs(ka) {
                                        s += self.c(op, o) * self.c(p, ppp) * self.d(k, nn, ppp, op);
                                    }
                                }
                                self.c(j, i) * self.c(ll, m) * s
                            };
                            pp(&z, i, k, ll, nn)
                        };
                        add(
                            "19",
                            vec![
                                pg(mu, Pattern::ThreeAlpha),
                                pg(nu, Pattern::ThreeBeta),
                                pg(la, Pattern::OneAlpha),
                                pg(ka, Pattern::OneBeta),
                            ],
                            1.0,
                            &f,
                            0,
                            &mut parts,
                        );
                    }
                }
            }
        }

        if self.n_v > 0 {
            let vg = |p: VPattern| self.virtual_group(p);
            // ---------------- Category II_V ----------------
            for mu in active.iter().copied() {
                // Case 1V: alpha mu -> V.
                let f = |l: &[&[usize]]| {
                    let (i, j) = (l[0][0], l[1][0]);
                    let mut s = 0.0;
                    for &jp in self.orbs(mu) {
                        s -= self.c(j, jp) * self.h(A, i, jp);
                        for &ip in self.orbs(mu) {
                            s -= self.c(ip, jp) * self.d(i, j, jp, ip);
                        }
                    }
                    s
                };
                add("1V", vec![vg(VPattern::OneAlpha), pg(mu, Pattern::OneBeta)], 1.0, &f, 1, &mut parts);
                // Case 2V.
                let f = |l: &[&[usize]]| {
                    let (i, j) = (l[0][0], l[1][0]);
                    let mut s = 0.0;
                    for &jp in self.orbs(mu) {
                        s += self.c(jp, j) * self.h(B, i, jp);
                        for &ip in self.orbs(mu) {
                            s += self.c(jp, ip) * self.d(i, j, jp, ip);
                        }
                    }
                    s
                };
                add("2V", vec![vg(VPattern::OneBeta), pg(mu, Pattern::OneAlpha)], 1.0, &f, 1, &mut parts);
                // Case 3V: pair mu -> V.
                let f = |l: &[&[usize]]| {
                    let (i, j) = (l[0][0], l[0][1]);
                    let mut s = 0.0;
                    for &k in self.orbs(mu) {
                        for &ll in self.orbs(mu) {
                            s += self.c(k, ll) * self.d(i, j, k, ll);
                        }
                    }
                    s
                };
                add("3V", vec![vg(VPattern::BetaAlpha), pg(mu, Pattern::Empty)], 1.0, &f, 2, &mut parts);
            }

            // ---------------- Category III_V ----------------
            for mu in active.iter().copied() {
                for nu in active.iter().copied() {
                    if nu == mu {
                        continue;
                    }
                    if two(mu) {
                        // Case 4V.
                        let f = |l: &[&[usize]]| {
                            let i = l[0][0];
                            let (j, k, ll) = (l[1][0], l[1][1], l[1][2]);
                            let z = |j: usize, ll: usize| {
                                let mut s = 0.0;
                                for &m in self.orbs(nu) {
                                    for &nn in self.orbs(nu) {
                                        s += self.c(m, nn) * self.d(i, j, nn, m);
                                    }
                                }
                                self.c(ll, k) * s
                            };
                            z(j, ll) - z(ll, j)
                        };
                        add("4V", vec![vg(VPattern::OneAlpha), pg(mu, Pattern::ThreeBeta), pg(nu, Pattern::Empty)], 1.0, &f, 1, &mut parts);
                        // Case 5V.
                        let f = |l: &[&[usize]]| {
                            let i = l[0][0];
                            let (j, k, ll) = (l[1][0], l[1][1], l[1][2]);
                            let z = |j: usize, ll: usize| {
                                let mut s = 0.0;
                                for &m in self.orbs(nu) {
                                    for &nn in self.orbs(nu) {
                                        s += self.c(m, nn) * self.d(i, j, m, nn);
                                    }
                                }
                                self.c(k, ll) * s
                            };
                            z(j, ll) - z(ll, j)
                        };
                        add("5V", vec![vg(VPattern::OneBeta), pg(mu, Pattern::ThreeAlpha), pg(nu, Pattern::Empty)], 1.0, &f, 1, &mut parts);
                    }
                    if two(nu) {
                        // Case 6V: alpha mu -> V, nu excited.
                        let f = |l: &[&[usize]]| {
                            let (i, j, xi) = (l[0][0], l[1][0], l[2][0]);
                            let mut s = 0.0;
                            for &jp in self.orbs(mu) {
                                let mut inner = 0.0;
                                for &ll in self.orbs(nu) {
                                    for &lp in self.orbs(nu) {
                                        inner += self.pa(nu, xi, ll, lp) * self.ad(i, ll, jp, lp);
                                    }
                                }
                                for &k in self.orbs(nu) {
                                    for &kp in self.orbs(nu) {
                                        inner += self.pb(nu, xi, k, kp) * self.d(i, k, jp, kp);
                                    }
                                }
                                s -= self.c(j, jp) * inner;
                            }
                            s
                        };
                        add("6V", vec![vg(VPattern::OneAlpha), pg(mu, Pattern::OneBeta), pg(nu, Pattern::Excited)], 1.0, &f, 1, &mut parts);
                        // Case 7V.
                        let f = |l: &[&[usize]]| {
                            let (i, j, xi) = (l[0][0], l[1][0], l[2][0]);
                            let mut s = 0.0;
                            for &jp in self.orbs(mu) {
                                let mut inner = 0.0;
                                for &k in self.orbs(nu) {
                                    for &kp in self.orbs(nu) {
                                        inner += self.pb(nu, xi, k, kp) * self.ad(i, k, jp, kp);
                                    }
                                }
                                for &ll in self.orbs(nu) {
                                    for &lp in self.orbs(nu) {
                                        inner += self.pa(nu, xi, ll, lp) * self.d(i, ll, jp, lp);
                                    }
                                }
                                s += self.c(jp, j) * inner;
                            }
                            s
                        };
                        add("7V", vec![vg(VPattern::OneBeta), pg(mu, Pattern::OneAlpha), pg(nu, Pattern::Excited)], 1.0, &f, 1, &mut parts);
                        // Case 8V: alpha mu -> V, beta mu -> nu (0,2).
                        let f = |l: &[&[usize]]| {
                            let (i, j) = (l[0][0], l[1][0]);
                            let (k, ll) = (l[2][0], l[2][1]);
                            let z = |k: usize, ll: usize| {
                                let mut s = 0.0;
                                for &lp in self.orbs(nu) {
                                    for &jp in self.orbs(mu) {
                                        s += self.c(ll, lp) * self.c(jp, j) * self.d(i, k, lp, jp);
                                    }
                                }
                                s
                            };
                            z(k, ll) - z(ll, k)
                        };
                        add("8V", vec![vg(VPattern::OneAlpha), pg(mu, Pattern::OneAlpha), pg(nu, Pattern::TwoBeta)], 1.0, &f, 1, &mut parts);
                        // Case 9V.
                        let f = |l: &[&[usize]]| {
                            let (i, j) = (l[0][0], l[1][0]);
                            let (k, ll) = (l[2][0], l[2][1]);
                            let z = |k: usize, ll: usize| {
                                let mut s = 0.0;
                                for &lp in self.orbs(nu) {
                                    for &jp in self.orbs(mu) {
                                        s += self.c(lp, ll) * self.c(j, jp) * self.d(i, k, lp, jp);
                                    }
                                }
                                s
                            };
                            z(k, ll) - z(ll, k)
                        };
                        add("9V", vec![vg(VPattern::OneBeta), pg(mu, Pattern::OneBeta), pg(nu, Pattern::TwoAlpha)], 1.0, &f, 1, &mut parts);
                    }
                    if nu < mu {
                        // Case 10V: two alpha electrons into V.
                        let f = |l: &[&[usize]]| {
                            let (i, j) = (l[0][0], l[0][1]);
                            let (k, ll) = (l[1][0], l[2][0]);
                            let mut s = 0.0;
                            for &lp in self.orbs(nu) {
                                for &kp in self.orbs(mu) {
                                    s += self.c(ll, lp) * self.c(k, kp) * self.ad(i, j, lp, kp);
                                }
                            }
                            s
                        };
                        add("10V", vec![vg(VPattern::AlphaAlpha), pg(mu, Pattern::OneBeta), pg(nu, Pattern::OneBeta)], 0.5, &f, 2, &mut parts);
                        // Case 11V.
                        let f = |l: &[&[usize]]| {
                            let (i, j) = (l[0][0], l[0][1]);
                            let (k, ll) = (l[1][0], l[2][0]);
                            let mut s = 0.0;
                            for &lp in self.orbs(nu) {
                                for &kp in self.orbs(mu) {
                                    s += self.c(lp, ll) * self.c(kp, k) * self.ad(i, j, lp, kp);
                                }
                            }
                            s
                        };
                        add("11V", vec![vg(VPattern::BetaBeta), pg(mu, Pattern::OneAlpha), pg(nu, Pattern::OneAlpha)], 0.5, &f, 2, &mut parts);
                    }
                    // Case 12V: one electron of each spin into V.
                    let f = |l: &[&[usize]]| {
                        let (i, j) = (l[0][0], l[0][1]);
                        let (k, ll) = (l[1][0], l[2][0]);
                        let mut s = 0.0;
                        for &kp in self.orbs(mu) {
                            for &lp in self.orbs(nu) {
                                s += self.c(kp, k) * self.c(ll, lp) * self.d(i, j, kp, lp);
                            }
                        }
                        s
                    };
                    add("12V", vec![vg(VPattern::BetaAlpha), pg(mu, Pattern::OneAlpha), pg(nu, Pattern::OneBeta)], 1.0, &f, 2, &mut parts);
                }
            }

            // ---------------- Category IV_V ----------------
            for mu in active.iter().copied() {
                if !two(mu) {
                    continue;
                }
                for nu in active.iter().copied() {
                    if nu == mu {
                        continue;
                    }
                    for la in active.iter().copied() {
                        if la == mu || la == nu {
                            continue;
                        }
                        if nu < la {
                            // Case 14V.
                            let f = |l: &[&[usize]]| {
                                let i = l[0][0];
                                let (j, k, ll) = (l[1][0], l[1][1], l[1][2]);
                                let (m, nn) = (l[2][0], l[3][0]);
                                let z = |j: usize, ll: usize| {
                                    let mut s = 0.0;
                                    for &mp in self.orbs(nu) {
                                        for &np in self.orbs(la) {
                                            s += self.c(m, mp) * self.c(nn, np) * self.ad(i, ll, mp, np);
                                        }
                                    }
                                    self.c(k, j) * s
                                };
                                z(j, ll) - z(ll, j)
                            };
                            add(
                                "14V",
                                vec![vg(VPattern::OneAlpha), pg(mu, Pattern::ThreeAlpha), pg(nu, Pattern::OneBeta), pg(la, Pattern::OneBeta)],
                                1.0,
                                &f,
                                1,
                                &mut parts,
                            );
                            // Case 15V.
                            let f = |l: &[&[usize]]| {
                                let i = l[0][0];
                                let (j, k, ll) = (l[1][0], l[1][1], l[1][2]);
                                let (m, nn) = (l[2][0], l[3][0]);
                                let z = |j: usize, ll: usize| {
                                    let mut s = 0.0;
                                    for &np in self.orbs(la) {
                                        for &mp in self.orbs(nu) {
                                            s += self.c(np, nn) * self.c(mp, m) * self.ad(i, ll, np, mp);
                                        }
                                    }
                                    self.c(j, k) * s
                                };
                                z(j, ll) - z(ll, j)
                            };
                            add(
                                "15V",
                                vec![vg(VPattern::OneBeta), pg(mu, Pattern::ThreeBeta), pg(nu, Pattern::OneAlpha), pg(la, Pattern::OneAlpha)],
                                1.0,
                                &f,
                                1,
                                &mut parts,
                            );
                        }
                        // Case 16V.
                        let f = |l: &[&[usize]]| {
                            let i = l[0][0];
                            let (j, k, ll) = (l[1][0], l[1][1], l[1][2]);
                            let (m, nn) = (l[2][0], l[3][0]);
                            let z = |j: usize, ll: usize| {
                                let mut s = 0.0;
                                for &mp in self.orbs(nu) {
                                    for &np in self.orbs(la) {
                                        s += self.c(m, mp) * self.c(np, nn) * self.d(i, ll, mp, np);
                                    }
                                }
                                self.c(j, k) * s
                            };
                            z(j, ll) - z(ll, j)
                        };
                        add(
                            "16V",
                            vec![vg(VPattern::OneAlpha), pg(mu, Pattern::ThreeBeta), pg(nu, Pattern::OneBeta), pg(la, Pattern::OneAlpha)],
                            1.0,
                            &f,
                            1,
                            &mut parts,
                        );
                        // Case 17V.
                        let f = |l: &[&[usize]]| {
                            let i = l[0][0];
                            let (j, k, ll) = (l[1][0], l[1][1], l[1][2]);
                            let (m, nn) = (l[2][0], l[3][0]);
                            let z = |j: usize, ll: usize| {
                                let mut s = 0.0;
                                for &np in self.orbs(la) {
                                    for &mp in self.orbs(nu) {
                                        s += self.c(np, nn) * self.c(m, mp) * self.d(i, ll, np, mp);
                                    }
                                }
                                self.c(k, j) * s
                            };
                            z(j, ll) - z(ll, j)
                        };
                        add(
                            "17V",
                            vec![vg(VPattern::OneBeta), pg(mu, Pattern::ThreeAlpha), pg(nu, Pattern::OneBeta), pg(la, Pattern::OneAlpha)],
                            1.0,
                            &f,
                            1,
                            &mut parts,
                        );
                    }
                }
            }
        }

        parts.two_virtual_v1 = Some(two_v1);
        parts.two_virtual_v2 = want_v2.then_some(two_v2);
        parts.smallest_denominator = smallest;
        parts
    }
}

/// Transforms every mode to its local eigenbasis and sums
/// `scale * H~^2 / sum(omega)`.
fn kronecker_energy(mut h: ArrayD<f64>, modes: &[&Mode], scale: f64, smallest: &mut f64) -> f64 {
    for (axis, mode) in modes.iter().enumerate() {
        if let Some(u) = &mode.u {
            h = mode_product(h, u, axis);
        }
    }
    let mut energy = 0.0;
    for (index, &value) in h.indexed_iter() {
        if value == 0.0 {
            continue;
        }
        let denominator: f64 = (0..modes.len()).map(|k| modes[k].omega[index[k]]).sum();
        *smallest = smallest.min(denominator.abs());
        energy += scale * value * value / denominator;
    }
    energy
}

/// `out[.., a, ..] = sum_b u[b, a] h[.., b, ..]` along `axis`.
fn mode_product(h: ArrayD<f64>, u: &Array2<f64>, axis: usize) -> ArrayD<f64> {
    let ndim = h.ndim();
    let perm: Vec<usize> = (0..ndim).filter(|&k| k != axis).chain(std::iter::once(axis)).collect();
    let moved = h.permuted_axes(IxDyn(&perm)).as_standard_layout().to_owned();
    let shape = moved.shape().to_vec();
    let d = shape[ndim - 1];
    let rest = moved.len() / d.max(1);
    let matrix = moved.into_shape((rest, d)).expect("reshape");
    let product = matrix.dot(u);
    let back = product.into_shape(IxDyn(&shape)).expect("reshape back");
    let mut inverse = vec![0; ndim];
    for (k, &p) in perm.iter().enumerate() {
        inverse[p] = k;
    }
    back.permuted_axes(IxDyn(&inverse)).as_standard_layout().to_owned()
}
