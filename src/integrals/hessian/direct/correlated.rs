//! Four-centre molecular derivatives for stationary PT2 Lagrangians.
//!
//! The separable density contributes E_JK[P+D] - E_JK[D] where P is the
//! SCF density and D the relaxed PT2 correction. The nonseparable part
//! is R:(mn|rs) in unique AO pairs. Contract both Hessians in one pass.
//! The first derivatives needed for amplitude response use centre-local
//! rows. No 3N copies of an AO ERI tensor or molecular integral Hessians
//! are materialised. See Stanton, Gauss & Bartlett, Chem. Phys. Lett. 195
//! (1992), doi:10.1016/0009-2614(92)86135-5, steps 6, 9 and 10.

use super::*;
use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::numeric::linalg::LinAlg;
use ndarray::Axis;
use std::sync::atomic::{AtomicU64, Ordering};

/// Sparse transformation from a packed, multiplicity-weighted spherical
/// pair density to Cartesian pairs. Its transpose acts on a pair potential.
/// The two mappings are adjoints, even for d and higher angular momenta.
struct PairMap {
    input: usize,
    output: usize,
    entries: Vec<(usize, usize, f64)>,
}

impl PairMap {
    /// Products of the two one-index transformations. The packed AO
    /// density already includes both orders of a nondiagonal AO pair.
    fn new(basis: &MolecularSphericalBasis) -> Self {
        let t = basis.transform_matrix();
        let rows: Vec<Vec<_>> = t
            .rows()
            .into_iter()
            .map(|r| {
                r.iter()
                    .copied()
                    .enumerate()
                    .filter(|&(_, v)| v != 0.)
                    .collect()
            })
            .collect();
        let mut entries = Vec::new();
        for (i, u) in rows.iter().enumerate() {
            for (j, v) in rows[..=i].iter().enumerate() {
                for &(a, x) in u {
                    for &(b, y) in v {
                        entries.push((packed(a, b), packed(i, j), x * y));
                    }
                }
            }
        }
        Self {
            input: packed(t.nrows(), 0),
            output: packed(t.ncols(), 0),
            entries,
        }
    }

    /// Map all occupied-virtual columns together to preserve row locality.
    fn apply(&self, x: &Array2<f64>, transpose: bool) -> Array2<f64> {
        let mut out = Array2::zeros((if transpose { self.input } else { self.output }, x.ncols()));
        for &(a, b, v) in &self.entries {
            let (i, j) = if transpose { (b, a) } else { (a, b) };
            out.row_mut(i).scaled_add(v, &x.row(j));
        }
        out
    }
}

/// For atom A only pairs containing an AO on A can differentiate on the
/// bra side. Write g_X = L_X + L_X^t, with L_X compact in those rows.
/// There are at most n² such rows summed over all centres. A quartet
/// touching A on both sides is assigned to the bra, exactly once.
struct LocalRows {
    index: Vec<usize>,
    pairs: Vec<usize>,
    // Separate axes allow an ordered Hessian sweep to release one
    // displacement immediately, without moving the other two.
    values: [Vec<AtomicU64>; 3],
}

impl LocalRows {
    /// Preassign disjoint storage for parallel unique shell quartets.
    /// Each entry has one writer. Relaxed stores avoid unsafe aliasing,
    /// and all readers run after the Rayon join.
    fn new(owners: &[usize], atom: usize) -> Self {
        let np = packed(owners.len(), 0);
        let mut index = vec![usize::MAX; np];
        let mut pairs = Vec::new();
        for (a, &i) in owners.iter().enumerate() {
            for (b, &j) in owners[..=a].iter().enumerate() {
                if i == atom || j == atom {
                    let p = packed(a, b);
                    index[p] = pairs.len();
                    pairs.push(p);
                }
            }
        }
        Self {
            index,
            values: std::array::from_fn(|_| {
                (0..np * pairs.len()).map(|_| AtomicU64::new(0)).collect()
            }),
            pairs,
        }
    }
    /// Store the full unique-pair derivative, halving only the diagonal
    /// because it is recovered from both terms of L_X + L_X^t.
    #[inline]
    fn set<const N: usize, const H: usize>(
        &self,
        i: usize,
        j: usize,
        jet: &Jet<N, H>,
        slot: usize,
    ) {
        let (p, q) = if self.index[i] != usize::MAX {
            (self.index[i], j)
        } else {
            (self.index[j], i)
        };
        let np = self.index.len();
        let w = if i == j { 0.5 } else { 1. };
        for a in 0..3 {
            let value = w * jet.derivative(slot, a);
            self.values[a][p * np + q].store(value.to_bits(), Ordering::Relaxed);
        }
    }

    /// Apply both halves with rectangular GEMMs in Eh/bohr, skipping
    /// zero rows rather than transforming a dense derivative per atom.
    fn action(&self, l: &LinAlg, axis: usize, m: &Array2<f64>) -> Array2<f64> {
        let nr = self.pairs.len();
        let len = nr * m.nrows();
        if len == 0 || m.is_empty() {
            return Array2::zeros(m.dim());
        }
        let a = Array2::from_shape_vec(
            (nr, m.nrows()),
            self.values[axis]
                .iter()
                .map(|x| f64::from_bits(x.load(Ordering::Relaxed)))
                .collect(),
        )
        .unwrap();
        let left = l.matmul(&a, m);
        let mut out = l.matmul_views(a.t(), m.select(Axis(0), &self.pairs).view());
        for (p, &row) in self.pairs.iter().enumerate() {
            out.row_mut(row).scaled_add(1., &left.row(p));
        }
        out
    }
}

/// Back-transform a unique-pair coefficient on both legs for the
/// Cartesian first-derivative engine. Each column includes within-pair
/// permutations, so an ordinary four-index AO transform is unsuitable.
pub(crate) fn cartesian_pair_density(
    basis: &MolecularSphericalBasis,
    h: &Array2<f64>,
) -> Array2<f64> {
    let map = PairMap::new(basis);
    map.apply(&map.apply(h, false).t().to_owned(), false)
        .reversed_axes()
}

/// First derivative of a radial AO operator on all transition products.
/// RI-PT2 differentiates its own metric. The TD parent is always exact.
pub(crate) struct PairMotion {
    map: Option<PairMap>,
    m: Array2<f64>,
    rows: Vec<LocalRows>,
}

impl PairMotion {
    /// Consume one derivative when the caller traverses the nuclear
    /// coordinates exactly once. The result is identical to direction()
    /// in Eh/bohr. Drop the atomic backing store before the following
    /// contractions allocate MO panels. Reusable sweeps use direction().
    pub(crate) fn take_direction(&mut self, l: &LinAlg, x: usize) -> Array2<f64> {
        let out = self.direction(l, x);
        self.rows[x / 3].values[x % 3] = Vec::new();
        out
    }

    /// Apply g_X to M in the original SCF AO basis. The derivative acts
    /// only on the integrals, since orbital changes enter separately.
    pub(crate) fn direction(&self, l: &LinAlg, x: usize) -> Array2<f64> {
        let a = self.rows[x / 3].action(l, x % 3, &self.m);
        match &self.map {
            Some(map) => map.apply(&a, true),
            None => a,
        }
    }
}

/// Two AO Fock derivative families and the already contracted curvature.
/// Matrices are returned in the original SCF representation.
pub(crate) struct Contraction {
    pub first: Vec<Vec<Array2<f64>>>,
    pub correction: Vec<Vec<Array2<f64>>>,
    pub hessian: Array2<f64>,
    pub pairs: Option<PairMotion>,
    pub exchange_pairs: Option<PairMotion>,
}

/// Immutable data shared by the shell workers. Both electronic densities
/// are evaluated using the same hybrid exchange fraction.
struct Input<'a, const S: usize> {
    sum: Density<'a, S>,
    delta: Density<'a, S>,
    extra: Option<(&'a PairMotion, &'a Array2<f64>)>,
    exchange_extra: Option<(&'a PairMotion, &'a Array2<f64>)>,
}

/// Contract a single differentiated quartet with both separable terms and
/// the doubles adjoint. The latter already accounts for both orders inside
/// each AO pair. Only bra-ket interchange remains to be summed.
fn consume<const S: usize, const N: usize, const H: usize>(
    work: &Quartet<'_>,
    engine: &mut CoulombDerivatives<N, H>,
    data: &Input<'_, S>,
    sum: &mut Partial<S>,
    delta: &mut Partial<S>,
) {
    let block = engine.prepared_cartesian(
        work.shells.map(|s| &s.shell),
        work.products,
        work.slots,
        CoulombKernel::Full,
    );
    let (ax, extra) = exchange_plan(data.sum.kernel);
    work.accumulate(block, &data.sum, true, ax, sum);
    work.accumulate(block, &data.delta, true, ax, delta);
    if let Some((transitions, r)) = data.extra {
        accumulate_pairs(work, block, transitions, r, &mut sum.coulomb);
    }
    if let Some(kernel) = extra {
        // The second radial integral already includes both exchange
        // fractions. No Hartree or perturbative term enters this pass.
        let k = engine.prepared_cartesian(
            work.shells.map(|s| &s.shell),
            work.products,
            work.slots,
            kernel,
        );
        work.accumulate(k, &data.sum, false, 1., sum);
        work.accumulate(k, &data.delta, false, 1., delta);
        if let Some((transitions, r)) = data.exchange_extra {
            accumulate_pairs(work, k, transitions, r, &mut sum.exchange);
        }
    }
}

/// Contract the signed nonseparable weight for this radial operator and
/// retain only the centre-local first derivatives for the tangent solve.
fn accumulate_pairs<const N: usize, const H: usize>(
    work: &Quartet<'_>,
    block: &[Jet<N, H>],
    transitions: &PairMotion,
    r: &Array2<f64>,
    target: &mut Array2<f64>,
) {
    let [a0, b0, c0, d0] = work.shells.map(|s| s.first_function);
    let [na, nb, nc, nd] = work.shells.map(|s| n_cart(s.shell.l));
    let mut add = Jet::ZERO;
    for ia in 0..na {
        for ib in 0..nb {
            let (a, b) = (a0 + ia, b0 + ib);
            if b > a {
                continue;
            }
            let ab = packed(a, b);
            for ic in 0..nc {
                let c = c0 + ic;
                let start = ((ia * nb + ib) * nc + ic) * nd;
                for id in 0..nd {
                    let d = d0 + id;
                    if d > c || (work.same_pair && (a, b) < (c, d)) {
                        continue;
                    }
                    let cd = packed(c, d);
                    let eri = &block[start + id];
                    let coeff = r[(ab, cd)] + if ab == cd { 0. } else { r[(cd, ab)] };
                    add.axpy(coeff, eri);
                    for (slot, &atom) in work.owners.iter().enumerate() {
                        transitions.rows[atom].set(ab, cd, eri, slot);
                    }
                }
            }
        }
    }
    add.scatter(work.owners, 1., target);
}

/// One direct sweep for the fixed-orbital Hessian in Eh/bohr². The
/// caller has checked the common memory plan, including pair panels.
/// The worker preflight also counts the extra signed Fock derivatives.
pub(crate) fn contract<const S: usize>(
    mol: &Molecule,
    rep: RhfBasisRepresentation,
    p: [&Array2<f64>; S],
    d: [&Array2<f64>; S],
    ax: f64,
    transition: Option<(&Array2<f64>, &Array2<f64>)>,
    l: &LinAlg,
    budget: MemoryBudget,
    resident: usize,
) -> Result<Contraction> {
    contract_exchange(
        mol, rep, p, d, ax, None, transition, None, l, budget, resident,
    )
}

/// Correlated integral curvature for a fixed range split. The SCF
/// exchange uses `range` when supplied, otherwise a global fraction ax.
/// A separate pair projector represents the exchange part of the TD
/// pencil. The ground MP2-only case needs just the first projector.
#[allow(clippy::too_many_arguments)]
pub(crate) fn contract_exchange<const S: usize>(
    mol: &Molecule,
    rep: RhfBasisRepresentation,
    p: [&Array2<f64>; S],
    d: [&Array2<f64>; S],
    ax: f64,
    range: Option<CoulombKernel>,
    transition: Option<(&Array2<f64>, &Array2<f64>)>,
    exchange_transition: Option<(&Array2<f64>, &Array2<f64>)>,
    l: &LinAlg,
    budget: MemoryBudget,
    resident: usize,
) -> Result<Contraction> {
    let basis =
        (rep == RhfBasisRepresentation::Spherical).then(|| MolecularSphericalBasis::new(mol));
    let fold = |a: &Array2<f64>| match &basis {
        Some(b) => b.back_transform_density(a),
        None => Ok(a.clone()),
    };
    let mut sum = Vec::new();
    let mut delta = Vec::new();
    for k in 0..S {
        let corr = fold(d[k])?;
        sum.push(fold(p[k])? + &corr);
        delta.push(corr);
    }
    let n = sum[0].nrows();
    let nc = mol.atom.len() * 3;
    let total = |m: &[Array2<f64>]| m.iter().fold(Array2::zeros((n, n)), |a, b| a + b);
    let ps = total(&sum);
    let pd = total(&delta);
    let kernel = range.unwrap_or(CoulombKernel::Separated {
        omega: 0.,
        short_range: ax,
        long_range: ax,
    });
    kernel.validate()?;
    ensure!(
        exchange_transition.is_none() || exchange_plan(kernel).1.is_some(),
        "a separated exchange adjoint requires a distinct radial kernel"
    );
    let shells = orbital_shells(mol, RhfBasisRepresentation::Cartesian)?;
    let mut owners = vec![0; n];
    for s in &shells {
        validate_shell(&s.shell)?;
        owners[s.first_function..s.first_function + n_cart(s.shell.l)].fill(s.atom_index);
    }
    let tasks = workers::<S>(&shells, n, nc, mol.atom.len(), budget, resident)?;
    let project = |(m, h): (&Array2<f64>, &Array2<f64>)| {
        let map = basis.as_ref().map(PairMap::new);
        let m = match &map {
            Some(map) => map.apply(m, false),
            None => m.clone(),
        };
        let r = if h.is_empty() {
            Array2::zeros((m.nrows(), m.nrows()))
        } else {
            l.matmul_views(l.matmul(&m, h).view(), m.t())
        };
        let rows = (0..mol.atom.len())
            .map(|a| LocalRows::new(&owners, a))
            .collect();
        (PairMotion { map, m, rows }, r)
    };
    let extras = transition.map(project);
    let exchange_extras = exchange_transition.map(project);
    let data = Input {
        sum: Density {
            total: &ps,
            spin: std::array::from_fn::<_, S, _>(|k| &sum[k]),
            kernel,
        },
        delta: Density {
            total: &pd,
            spin: std::array::from_fn::<_, S, _>(|k| &delta[k]),
            kernel,
        },
        extra: extras.as_ref().map(|(a, b)| (a, b)),
        exchange_extra: exchange_extras.as_ref().map(|(a, b)| (a, b)),
    };
    let (pairs, costs) = super::prepared_pairs(&shells);
    let ranges = contiguous_cost_balanced_ranges(&costs, tasks);
    let partials = ranges
        .into_par_iter()
        .map(|range| {
            let mut u = Partial::new(n, nc);
            let mut v = Partial::new(n, nc);
            let mut two = MetricHessianEngine::new();
            let mut three = ThreeCenterHessianEngine::new();
            let mut four = EriHessianEngine::new();
            super::visit_rows(range, &shells, &pairs, |work| match work.owners.len() {
                2 => consume(&work, &mut two, &data, &mut u, &mut v),
                3 => consume(&work, &mut three, &data, &mut u, &mut v),
                4 => consume(&work, &mut four, &data, &mut u, &mut v),
                _ => unreachable!(),
            });
            (u, v)
        })
        .collect::<Vec<_>>();
    let mut iter = partials.into_iter();
    let (mut combined, mut correction) = iter.next().expect("nonempty orbital basis");
    for (a, b) in iter {
        combined.merge(a);
        correction.merge(b);
    }
    let a = combined.unpack(n);
    let b = correction.unpack(n);
    let hessian = a.coulomb + a.exchange - b.coulomb - b.exchange;
    let mut first = a.first.to_vec();
    let mut correction = b.first.to_vec();
    for k in 0..S {
        for x in 0..nc {
            first[k][x] -= &correction[k][x];
            if let Some(b) = &basis {
                first[k][x] = b.transform_operator(&first[k][x])?;
                correction[k][x] = b.transform_operator(&correction[k][x])?;
            }
        }
    }
    Ok(Contraction {
        first,
        correction,
        hessian,
        pairs: extras.map(|(a, _)| a),
        exchange_pairs: exchange_extras.map(|(a, _)| a),
    })
}
