//! Direct, unscreened contraction of four-centre Gaussian derivatives.
//!
//! Visit one representative of each eightfold ERI orbit. A shell quartet
//! touches at most four nuclei. Reduce its energy Hessian on those nuclei
//! before scattering to the molecular matrix. Differentiate the very same
//! scalar density coefficient to obtain the explicit AO Fock derivative.
//! This shares the integral work and makes the symmetry factors consistent.

pub(crate) mod correlated;
pub(crate) mod optical;
#[cfg(feature = "libxc")]
pub(crate) mod excited;
use super::centers::{packed, IntegralDerivatives as Jet};
use super::coulomb::{validate_shell, CoulombDerivatives};
use super::{EriHessianEngine, MetricHessianEngine, ThreeCenterHessianEngine};
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::integrals::eri_obara_saika::{n_cart, n_cart_cum, PreparedOsShellPair};
use crate::integrals::eri_obara_saika_primitive::OsPrimitivePair;
use crate::integrals::range_separated::CoulombKernel;
use crate::integrals::ri_three_center_gradient::{orbital_shells, OrbitalShell};
use crate::molecule::Molecule;
use crate::numeric::memory::MemoryBudget;
use crate::numeric::parallel::contiguous_cost_balanced_ranges;
use anyhow::{ensure, Result};
use ndarray::Array2;
use rayon::prelude::*;
use std::mem::size_of;

/// Ordered spin blocks and signed Hessian contributions in atomic units.
pub(super) struct ResultBlocks<const S: usize> {
    pub(super) first: [Vec<Array2<f64>>; S],
    pub(super) coulomb: Array2<f64>,
    pub(super) exchange: Array2<f64>,
}

/// Each shell pair is constructed once per molecular geometry. Retain the
/// radial data, never the energy-only sparse HRR weights. A differentiated
/// HRR also needs angular terms whose undifferentiated coefficient vanishes.
struct Pair {
    indices: [usize; 2],
    products: Vec<OsPrimitivePair>,
}

/// Input densities are already in normalized Cartesian AO order. Separate
/// J and K passes only when their radial kernels actually differ.
struct Density<'a, const S: usize> {
    total: &'a Array2<f64>,
    spin: [&'a Array2<f64>; S],
    kernel: CoulombKernel,
}

/// Convert limiting exchange fractions to a bare Coulomb multiplier or
/// a second, weighted radial kernel. The latter already contains the
/// exchange fractions, so its external multiplier is one.
fn exchange_plan(kernel: CoulombKernel) -> (f64, Option<CoulombKernel>) {
    match kernel {
        CoulombKernel::Full => (1., None),
        CoulombKernel::Separated {
            omega,
            short_range,
            long_range,
        } if omega == 0. || short_range == long_range => (short_range, None),
        _ => (0., Some(kernel)),
    }
}

/// All AO first derivatives are packed by symmetric pair, then coordinate.
/// Each worker updates its own buffers. Two small dense matrices accumulate
/// the energy derivatives. No array scales as ncoord² times nao^4.
struct Partial<const S: usize> {
    nc: usize,
    first: [Vec<f64>; S],
    coulomb: Array2<f64>,
    exchange: Array2<f64>,
}

impl<const S: usize> Partial<S> {
    /// Allocate worker-private buffers after the memory preflight.
    fn new(n: usize, nc: usize) -> Self {
        Self {
            nc,
            first: std::array::from_fn(|_| vec![0.; n * (n + 1) / 2 * nc]),
            coulomb: Array2::zeros((nc, nc)),
            exchange: Array2::zeros((nc, nc)),
        }
    }

    /// Deterministic reduction in ascending shell-pair range order.
    fn merge(&mut self, other: Self) {
        self.coulomb += &other.coulomb;
        self.exchange += &other.exchange;
        for (x, y) in self.first.iter_mut().zip(other.first) {
            for (a, b) in x.iter_mut().zip(y) {
                *a += b;
            }
        }
    }

    /// Differentiate with respect to *symmetric* density variables. The
    /// factor two for off-diagonal dP enters the variation Tr[G dP], so
    /// divide the corresponding derivative by two before mirroring.
    fn unpack(self, n: usize) -> ResultBlocks<S> {
        let first = self.first.map(|packed_ao| {
            let mut out = vec![Array2::zeros((n, n)); self.nc];
            for i in 0..n {
                for j in 0..=i {
                    let k = packed(i, j) * self.nc;
                    let scale = if i == j { 1. } else { 0.5 };
                    for (x, m) in out.iter_mut().enumerate() {
                        let value = scale * packed_ao[k + x];
                        m[(i, j)] = value;
                        m[(j, i)] = value;
                    }
                }
            }
            out
        });
        ResultBlocks {
            first,
            coulomb: self.coulomb,
            exchange: self.exchange,
        }
    }
}

/// Accumulate one derivative with respect to a symmetric AO density
/// element. Independent centre slots are measured from the last nucleus.
#[inline]
fn add_pair<const N: usize, const H: usize>(
    storage: &mut [f64],
    nc: usize,
    owners: &[usize],
    pair: [usize; 2],
    factor: f64,
    eri: &Jet<N, H>,
) {
    let k = nc * packed(pair[0], pair[1]);
    let row = &mut storage[k..k + nc];
    let last = 3 * owners[N / 3];
    for a in 0..N / 3 {
        let first = 3 * owners[a];
        for i in 0..3 {
            let v = factor * eri.gradient[3 * a + i];
            row[first + i] += v;
            row[last + i] -= v;
        }
    }
}

/// A canonical shell quartet. Shell pair exchange is already resolved
/// here. Within two different pairs sharing a leading shell, the AO order
/// of the leading components is unrestricted.
struct Quartet<'a> {
    shells: [&'a OrbitalShell; 4],
    products: [&'a [OsPrimitivePair]; 2],
    same_pair: bool,
    slots: [usize; 4],
    owners: &'a [usize],
}

impl Quartet<'_> {
    /// Evaluate full Coulomb and, if necessary, a distinct exchange radial
    /// kernel. Reuse the same angular and contracted storage for both.
    fn process<const S: usize, const N: usize, const H: usize>(
        &self,
        engine: &mut CoulombDerivatives<N, H>,
        p: &Density<S>,
        out: &mut Partial<S>,
    ) {
        let shells = self.shells.map(|s| &s.shell);
        let (fraction, additional) = exchange_plan(p.kernel);
        let full =
            engine.prepared_cartesian(shells, self.products, self.slots, CoulombKernel::Full);
        self.accumulate(full, p, true, fraction, out);
        if let Some(kernel) = additional {
            let k = engine.prepared_cartesian(shells, self.products, self.slots, kernel);
            self.accumulate(k, p, false, 1., out);
        }
    }

    /// The eight permutations give 4 s P_ab P_cd for J and
    /// -s a (P_ac P_bd + P_ad P_bc) for restricted exchange, where
    /// s=1/[(1+delta_ab)(1+delta_cd)(1+delta_ab,cd)]. With separate spin
    /// densities multiply the exchange weight by two and sum over spin.
    /// The first derivatives of these expressions with respect to P
    /// yield the *full* Fock operator, without an extra energy factor 1/2.
    fn accumulate<const S: usize, const N: usize, const H: usize>(
        &self,
        block: &[Jet<N, H>],
        p: &Density<S>,
        include_j: bool,
        ax: f64,
        out: &mut Partial<S>,
    ) {
        self.accumulate_ordered::<false, S, N, H>(block, p, include_j, ax, out);
    }

    /// The two exchange products keep their signs when both pairs are
    /// transposed. For an antisymmetric X-Y density, however, folding
    /// one differentiated pair into the lower triangle reverses its
    /// sign. A diagonal variation of that density is identically zero.
    fn accumulate_ordered<const SKEW: bool, const S: usize, const N: usize, const H: usize>(
        &self,
        block: &[Jet<N, H>],
        p: &Density<S>,
        include_j: bool,
        ax: f64,
        out: &mut Partial<S>,
    ) {
        debug_assert!(!SKEW || !include_j);
        let exchange_pair = |g: &mut [f64], nc, pair: [usize; 2], value, eri: &Jet<N, H>| {
            if !SKEW || pair[0] != pair[1] {
                let sign = if SKEW && pair[0] < pair[1] { -1. } else { 1. };
                add_pair(g, nc, self.owners, pair, sign * value, eri);
            }
        };
        let [a0, b0, c0, d0] = self.shells.map(|s| s.first_function);
        let [na, nb, nc, nd] = self.shells.map(|s| n_cart(s.shell.l));
        let mut j2 = Jet::ZERO;
        let mut k2 = Jet::ZERO;
        for ia in 0..na {
            let a = a0 + ia;
            for ib in 0..nb {
                let b = b0 + ib;
                if b > a {
                    continue;
                }
                let ab = if a == b { 0.5 } else { 1. };
                for ic in 0..nc {
                    let c = c0 + ic;
                    let row = ((ia * nb + ib) * nc + ic) * nd;
                    for id in 0..nd {
                        let d = d0 + id;
                        if d > c || (self.same_pair && (a, b) < (c, d)) {
                            continue;
                        }
                        let eri = &block[row + id];
                        let mut sym = ab;
                        if c == d {
                            sym *= 0.5;
                        }
                        if a == c && b == d {
                            sym *= 0.5;
                        }
                        if include_j {
                            let f = 4. * sym;
                            let pab = p.total[(a, b)];
                            let pcd = p.total[(c, d)];
                            j2.axpy(f * pab * pcd, eri);
                            for g in &mut out.first {
                                add_pair(g, out.nc, self.owners, [a, b], f * pcd, eri);
                                add_pair(g, out.nc, self.owners, [c, d], f * pab, eri);
                            }
                        }
                        if ax != 0. {
                            let f = -(S as f64) * ax * sym;
                            for (spin, g) in p.spin.iter().zip(&mut out.first) {
                                let pac = spin[(a, c)];
                                let pbd = spin[(b, d)];
                                let pad = spin[(a, d)];
                                let pbc = spin[(b, c)];
                                k2.axpy(f * (pac * pbd + pad * pbc), eri);
                                exchange_pair(g, out.nc, [a, c], f * pbd, eri);
                                exchange_pair(g, out.nc, [b, d], f * pac, eri);
                                exchange_pair(g, out.nc, [a, d], f * pbc, eri);
                                exchange_pair(g, out.nc, [b, c], f * pad, eri);
                            }
                        }
                    }
                }
            }
        }
        if include_j {
            j2.scatter(self.owners, 1., &mut out.coulomb);
        }
        if ax != 0. {
            k2.scatter(self.owners, 1., &mut out.exchange);
        }
    }
}

/// Bind shell roles to unique moving nuclei *before* differentiation.
/// One-centre quartets are exactly invariant to rigid displacement and
/// contribute to neither the Hessian nor the explicit Fock derivative.
/// Two- and three-atom quartets need only 6 or 21 curvature entries.
fn contract_rows<const S: usize>(
    range: std::ops::Range<usize>,
    shells: &[OrbitalShell],
    pairs: &[Pair],
    p: &Density<S>,
    nc: usize,
) -> Partial<S> {
    let mut two = MetricHessianEngine::new();
    let mut three = ThreeCenterHessianEngine::new();
    let mut four = EriHessianEngine::new();
    let mut out = Partial::new(p.total.nrows(), nc);
    visit_rows(range, shells, pairs, |work| match work.owners.len() {
        2 => work.process(&mut two, p, &mut out),
        3 => work.process(&mut three, p, &mut out),
        4 => work.process(&mut four, p, &mut out),
        _ => unreachable!(),
    });
    out
}

/// Visit each independent moving shell quartet exactly once for either
/// SCF or the relaxed PT2 density. All functions on an atom move together.
fn visit_rows(
    range: std::ops::Range<usize>,
    shells: &[OrbitalShell],
    pairs: &[Pair],
    mut visit: impl FnMut(Quartet<'_>),
) {
    for i in range {
        let ab = &pairs[i];
        for (j, cd) in pairs[..=i].iter().enumerate() {
            let [a, b] = ab.indices;
            let [c, d] = cd.indices;
            let quartet = [a, b, c, d].map(|s| &shells[s]);
            let mut owners = [0; 4];
            let mut count = 0;
            let slots = quartet.map(|s| {
                if let Some(slot) = owners[..count].iter().position(|&x| x == s.atom_index) {
                    return slot;
                }
                owners[count] = s.atom_index;
                count += 1;
                count - 1
            });
            let work = Quartet {
                shells: quartet,
                products: [&ab.products, &cd.products],
                same_pair: i == j,
                slots,
                owners: &owners[..count],
            };
            if count > 1 {
                visit(work);
            }
        }
    }
}

/// Prepare the lower shell-pair triangle and estimate the work in each
/// triangular row. PT2 and SCF use identical ordering and radial data.
fn prepared_pairs(shells: &[OrbitalShell]) -> (Vec<Pair>, Vec<u64>) {
    let np = shells.len() * (shells.len() + 1) / 2;
    let mut pairs = Vec::with_capacity(np);
    let mut costs = Vec::with_capacity(np);
    let mut prefix = 0u64;
    for (i, a) in shells.iter().enumerate() {
        for (j, b) in shells[..=i].iter().enumerate() {
            let products = PreparedOsShellPair::from_shells(&a.shell, &b.shell).primitive_pairs;
            let cost =
                (products.len() as u64).saturating_mul(n_cart_cum(a.shell.l + b.shell.l) as u64);
            prefix = prefix.saturating_add(cost);
            costs.push(cost.saturating_mul(prefix));
            pairs.push(Pair {
                indices: [i, j],
                products,
            });
        }
    }
    (pairs, costs)
}

/// Estimate retained primitive pairs and largest possible per-worker
/// buffers. Count both rolling planes, one contracted plane, the first
/// transfer and the output block for each active displacement count.
/// The factor two covers Vec growth when shell sizes vary. Cartesian
/// transforms, final AO planes and ECP peaks are checked by the caller.
fn workers<const S: usize>(
    shells: &[OrbitalShell],
    n: usize,
    nc: usize,
    owners: usize,
    budget: MemoryBudget,
    shared: usize,
) -> Result<usize> {
    let count = shells.len() as u128;
    let np = count * (count + 1) / 2;
    let primitives = shells
        .iter()
        .map(|s| s.shell.expos.len() as u128)
        .sum::<u128>();
    let pair_bytes = np * (size_of::<Pair>() as u128 + 64)
        + primitives * primitives * size_of::<OsPrimitivePair>() as u128;
    let l = shells.iter().map(|s| s.shell.l).max().unwrap_or(0);
    let combined = n_cart_cum(2 * l) as u128;
    let rows = (n_cart(l) as u128).pow(2);
    let lengths = 3 * combined * combined + rows * combined + rows * rows;
    let components = match owners {
        2 => 10,
        3 => 38,
        _ => 93,
    };
    let per_worker = 16 * lengths * components
        + 8 * (S as u128 * nc as u128 * n as u128 * (n as u128 + 1) / 2 + 2 * (nc as u128).pow(2))
        + 65536;
    let resident = shared as u128 + pair_bytes;
    ensure!(
        resident + per_worker <= budget.max_bytes() as u128,
        "direct integral Hessian needs {} bytes for shared data and one worker, above {} MiB",
        resident + per_worker,
        budget.max_memory_mb()
    );
    Ok(budget.affordable_workers(
        rayon::current_num_threads().min(np as usize),
        resident as usize,
        per_worker as usize,
    ))
}

/// Contract one ordered set of shell-pair rows per worker. The prefix of
/// pair costs estimates the triangular ket work below each bra. A cost
/// affects scheduling only and never excludes a shell or primitive.
pub(super) fn contract<const S: usize>(
    mol: &Molecule,
    total: &Array2<f64>,
    spin: [&Array2<f64>; S],
    kernel: CoulombKernel,
    budget: MemoryBudget,
    shared: usize,
) -> Result<ResultBlocks<S>> {
    let shells = orbital_shells(mol, RhfBasisRepresentation::Cartesian)?;
    for s in &shells {
        validate_shell(&s.shell)?;
    }
    let n = total.nrows();
    let nc = 3 * mol.atom.len();
    let owners = mol
        .atom
        .iter()
        .filter(|a| !a.basis.shells.is_empty())
        .count();
    if owners < 2 {
        return Ok(ResultBlocks {
            first: std::array::from_fn(|_| vec![Array2::zeros((n, n)); nc]),
            coulomb: Array2::zeros((nc, nc)),
            exchange: Array2::zeros((nc, nc)),
        });
    }
    let tasks = workers::<S>(&shells, n, nc, owners, budget, shared)?;
    let (pairs, costs) = prepared_pairs(&shells);
    let p = Density {
        total,
        spin,
        kernel,
    };
    let ranges = contiguous_cost_balanced_ranges(&costs, tasks);
    let partials = ranges
        .into_par_iter()
        .map(|range| contract_rows(range, &shells, &pairs, &p, nc))
        .collect::<Vec<_>>();
    let mut iter = partials.into_iter();
    let mut out = iter.next().expect("nonempty orbital basis has shell pairs");
    for piece in iter {
        out.merge(piece);
    }
    Ok(out.unpack(n))
}
