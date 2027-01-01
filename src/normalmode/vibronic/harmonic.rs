//! Harmonic overlaps between two minima, including changes in frequency
//! and normal coordinates on the two electronic surfaces.
//!
//! The initial-state ground vibrational level is the origin of a stick
//! progression. Calculate <m_f|0_i> and <m_f|1_{ik}> as signed amplitudes.
//! The reverse progression exchanges the two oscillator indices of this
//! same integral. Refitting a second displacement would break reciprocity.

use super::{BandKind, Duschinsky, CM1_TO_AU};
use crate::numeric::linalg::{Backend, LinAlg};
use anyhow::{ensure, Context, Result};
use ndarray::{s, Array1, Array2};

/// Logarithmic generating function ln G = ln F00 + l.z + z.H.z / 2.
/// The first d coordinates refer to the initial vibrational manifold
/// (ground electronic surface for absorption), the last d to the final one.
/// J is the actual projected frame overlap. Its singular values quantify
/// rotation/translation leakage. We retain the coordinate Jacobian.
#[derive(Clone, Debug)]
pub struct HarmonicMap {
    pub singular_values: Vec<f64>,
    pub origin_amplitude: f64,
    pub initial_cm1: Vec<f64>,
    pub final_cm1: Vec<f64>,
    coordinates: Array2<f64>,
    momenta: Array2<f64>,
    translation: Array1<f64>,
    pub(super) linear: Array1<f64>,
    pub(super) quadratic: Array2<f64>,
}

impl HarmonicMap {
    /// Input convention is y = A x + b, y in the *row* modes of the
    /// final molecule and x in the column modes of the initial molecule.
    /// Both coordinates are dimensionless. The frequencies must be positive
    /// cm⁻¹. Use the same ordered atoms, masses and vibrational dimension.
    /// A lost direction (e.g. linear to bent) needs a different model.
    pub fn from_duschinsky(map: &Duschinsky) -> Result<Self> {
        let d = map.displacement.len();
        let initial = &map.column_frequencies_cm1;
        let final_ = &map.row_frequencies_cm1;
        ensure!(
            d > 0
                && map.rotation.dim() == (d, d)
                && initial.len() == d
                && final_.len() == d
                && map.rows.len() == d
                && map.columns.len() == d,
            "harmonic overlaps require two nonempty mode spaces of equal dimension"
        );
        ensure!(
            initial
                .iter()
                .chain(final_)
                .all(|x| x.is_finite() && *x > 0.)
                && map
                    .displacement
                    .iter()
                    .chain(map.rotation.iter())
                    .all(|x| x.is_finite()),
            "nonfinite Duschinsky transformation or nonpositive frequency"
        );
        let la = LinAlg::new(Backend::Auto)?;
        let j = &map.rotation;
        let (s2, axes) = la.eigh(&j.t().dot(j))?;
        ensure!(s2[0] > 1e-12 && s2[d-1] <= 1.+1e-6,
            "singular or incorrectly normalized Duschinsky map (squared singular values {:.4e} to {:.4e})",s2[0],s2[d-1]);
        let singular_values: Vec<_> = s2.iter().map(|s| s.sqrt()).collect();
        let a = Array2::from_shape_fn((d, d), |(i, k)| j[(i, k)] * (final_[i] / initial[k]).sqrt());
        // J^-T=J (J^T J)^-1. Reuse the singular-value check.
        let mut dual = j.dot(&axes);
        for (i, mut col) in dual.columns_mut().into_iter().enumerate() {
            col /= s2[i];
        }
        let mut momenta = dual.dot(&axes.t());
        for ((i, k), x) in momenta.indexed_iter_mut() {
            *x *= (initial[k] / final_[i]).sqrt();
        }
        let b = Array1::from_vec(map.displacement.clone());
        let log_det_a = (0..d)
            .map(|i| singular_values[i].ln() + 0.5 * (final_[i] / initial[i]).ln())
            .sum::<f64>();
        let gram = Array2::<f64>::eye(d) + a.t().dot(&a);
        let chol = la
            .cholesky_lower(&gram)
            .context("harmonic Gaussian metric")?;
        // T = [I, A^T]. Compute L^-1 T once to obtain both the
        // linear and quadratic terms of the completed Gaussian.
        let mut t = Array2::zeros((d, 2 * d));
        t.slice_mut(s![.., ..d]).diag_mut().fill(1.);
        t.slice_mut(s![.., d..]).assign(&a.t());
        let lt = la.solve_lower_matrix(&chol, &t)?;
        let center = -la.solve_cholesky_vector(&chol, &a.t().dot(&b))?;
        let shifted = a.dot(&center) + &b;
        let mut linear = Array1::zeros(2 * d);
        linear.slice_mut(s![..d]).assign(&center);
        linear.slice_mut(s![d..]).assign(&shifted);
        linear *= std::f64::consts::SQRT_2;
        let mut quadratic = lt.t().dot(&lt) * 2.;
        quadratic.diag_mut().mapv_inplace(|x| x - 1.);
        // The equivalent completed-square form avoids subtracting
        // two large translation terms for distorted geometries.
        let log_f00 = 0.5
            * ((d as f64) * 2f64.ln() + log_det_a - center.dot(&center) - shifted.dot(&shifted))
            - chol.diag().iter().map(|v| v.ln()).sum::<f64>();
        let origin_amplitude = log_f00.exp();
        ensure!(
            origin_amplitude > 0.
                && origin_amplitude <= 1. + 1e-9
                && linear.iter().chain(quadratic.iter()).all(|v| v.is_finite()),
            "cannot represent the harmonic 0-0 integral. Check displacements and mode units"
        );
        Ok(Self {
            singular_values,
            origin_amplitude,
            coordinates: a,
            momenta,
            translation: b,
            linear,
            quadratic,
            initial_cm1: initial.clone(),
            final_cm1: final_.clone(),
        })
    }

    /// Re-express a final-geometry linear dipole in the initial normal
    /// coordinates. For y = A x + b, mu_f + G_f^T y equals mu_eff + G_i^T x
    /// with mu_eff = mu_f + G_f^T b and G_i = A^T G_f. For emission the
    /// inverse map is required, not the transpose of a projected J. Keep
    /// a single electronic phase and Cartesian frame for both terms. This
    /// is an exact change of coordinates for this *local linear model*.
    pub fn from_final_modes(
        &self,
        kind: BandKind,
        mu: [f64; 3],
        gradient: &[[f64; 3]],
    ) -> Result<([f64; 3], Vec<[f64; 3]>)> {
        let d = self.initial_cm1.len();
        ensure!(
            gradient.len() == d && gradient.iter().flatten().chain(&mu).all(|x| x.is_finite()),
            "invalid final-mode dipole"
        );
        let (a, b) = match kind {
            BandKind::Absorption => (self.coordinates.view(), self.translation.clone()),
            BandKind::Emission => (self.momenta.t(), -self.momenta.t().dot(&self.translation)),
        };
        let mut v = mu;
        let mut slopes = vec![[0.; 3]; d];
        for i in 0..d {
            for k in 0..3 {
                v[k] += b[i] * gradient[i][k];
                for j in 0..d {
                    slopes[j][k] += a[(i, j)] * gradient[i][k];
                }
            }
        }
        Ok((v, slopes))
    }

    /// Express -g_f·∂_f in the populated dimensionless modes. For
    /// q_f=A q_i+b the chain rule gives g_i=A^-1 g_f. For emission the
    /// stored transformation runs in reverse. No coordinate translation
    /// enters and the projected rotation need not be orthogonal.
    pub fn from_final_momentum(&self, kind: BandKind, g_ev: &[f64]) -> Result<Vec<f64>> {
        ensure!(
            g_ev.len() == self.initial_cm1.len() && g_ev.iter().all(|v| v.is_finite()),
            "invalid accepting-mode momentum coefficients"
        );
        let a = match kind {
            BandKind::Absorption => self.momenta.t(),
            BandKind::Emission => self.coordinates.view(),
        };
        let v = a.dot(&ndarray::ArrayView1::from(g_ev));
        ensure!(
            v.iter().all(|g| g.is_finite()),
            "nonfinite IC momentum transformation"
        );
        Ok(v.to_vec())
    }

    /// Build a complete shell up to the requested TOTAL quanta. Lower
    /// shells are retained as scalar amplitudes for the recurrence. The
    /// count C(d+q,q) is bounded before allocation. No stick pruning and
    /// no renormalization are applied. The caller can test missing mass.
    pub fn progression(
        &self,
        kind: BandKind,
        max_quanta: usize,
        max_states: usize,
    ) -> Result<Progression<'_>> {
        let d = self.initial_cm1.len();
        let index = Index::new(d, max_quanta, max_states)?;
        let (init, fin, frequencies) = match kind {
            BandKind::Absorption => (0, d, &self.final_cm1),
            BandKind::Emission => (d, 0, &self.initial_cm1),
        };
        let mut ladder = Progression {
            map: self,
            index,
            init,
            fin,
            frequencies,
            values: Vec::new(),
        };
        ladder
            .values
            .try_reserve_exact(ladder.index.size)
            .context("Franck-Condon table")?;
        ladder.values.push(self.origin_amplitude);
        let mut list = Vec::new();
        for shell in 1..=max_quanta {
            list.resize(shell, 0);
            list.fill(0);
            loop {
                // Pick the highest occupied final mode, reducing m by
                // one before applying the normalized generating recurrence.
                let k = list[shell - 1];
                let prior = &list[..shell - 1];
                let mut value = self.linear[fin + k] * ladder.value(prior);
                let mut denom = 1.;
                for (j, p, number) in groups(prior) {
                    if j == k {
                        denom = (number + 1.0).sqrt();
                    }
                    value +=
                        self.quadratic[(fin + k, fin + j)] * number.sqrt() * ladder.lower(prior, p);
                }
                ladder.values.push(value / denom);
                if !advance(&mut list, d) {
                    break;
                }
            }
        }
        ensure!(
            ladder.values.len() == ladder.index.size && ladder.values.iter().all(|v| v.is_finite()),
            "invalid overlap recurrence"
        );
        Ok(ladder)
    }
}

/// A signed initial-vacuum progression with a bounded combination index.
/// Final states are represented by sorted lists of excited mode numbers
/// with repetitions, e.g. [0,0,3] denotes two quanta in 0 and one in 3.
pub struct Progression<'a> {
    map: &'a HarmonicMap,
    index: Index,
    init: usize,
    fin: usize,
    frequencies: &'a [f64],
    values: Vec<f64>,
}

/// Closure of the truncated sum, left unscaled. The one-quantum
/// projections also control convergence of first-order transition
/// moments and of the intermediate-state sum for Raman scattering.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Coverage {
    pub states: usize,
    pub probability: f64,
    pub edge_probability: f64,
    pub first_probability: Vec<f64>,
}

/// Project the three Cartesian dipole gradients only once before
/// the KHD sum. All mode pairs contribute to the static matrices, but
/// only the occupied modes of a stick enter its recurrence. Reuse
/// scratch space so no allocations occur in the inner loop.
pub(super) struct OutgoingHt {
    source: [f64; 3],
    lower: Vec<[f64; 3]>,
    vacuum: Vec<[f64; 3]>,
    prior: Vec<usize>,
}

impl Progression<'_> {
    /// Evaluate the absorption sum over the *infinite* final ladder with
    /// no enumeration. In the initial oscillator frame, y=A x+b and
    /// p_y=A^(-T) p_x imply
    /// a_final = U a + V a† + c, U,V=(A ± A^(-T))/2, c=b/√2.
    /// The state created by a linear dipole is μ|0> + Σ s_j |1_j>,
    /// s_j=(∂μ/∂x_j)/√2. The squared norm after annihilating in
    /// mode k gives Σ_m m_k |<m|μ|0>|² directly. Orthogonal vacuum,
    /// one- and two-quantum contributions keep the expression positive
    /// even for an almost coincident pair of oscillator bases.
    pub(super) fn complete_absorption(
        &self,
        origin_eh: f64,
        mu: [f64; 3],
        slopes: Option<&[[f64; 3]]>,
    ) -> f64 {
        debug_assert_eq!(self.kind(), BandKind::Absorption);
        let x = &self.map;
        let dot = |y: [f64; 3]| y.into_iter().map(|z| z * z).sum::<f64>();
        let m2 = dot(mu);
        let s2 = slopes
            .unwrap_or_default()
            .iter()
            .map(|s| dot(*s))
            .sum::<f64>()
            * 0.5;
        let mut energy = origin_eh * (m2 + s2);
        for (k, &cm) in x.final_cm1.iter().enumerate() {
            let c = x.translation[k] * std::f64::consts::FRAC_1_SQRT_2;
            let mut vacuum = mu.map(|m| c * m);
            let mut one = 0.;
            let mut two = [0.; 3];
            let mut v2 = 0.;
            for j in 0..x.initial_cm1.len() {
                let u = 0.5 * (x.coordinates[(k, j)] + x.momenta[(k, j)]);
                let v = 0.5 * (x.coordinates[(k, j)] - x.momenta[(k, j)]);
                let s = slopes.map_or([0.; 3], |ds| {
                    ds[j].map(|z| z * std::f64::consts::FRAC_1_SQRT_2)
                });
                v2 += v * v;
                for a in 0..3 {
                    vacuum[a] += u * s[a];
                    one += (v * mu[a] + c * s[a]).powi(2);
                    two[a] += v * s[a];
                }
            }
            energy += cm * CM1_TO_AU * (dot(vacuum) + one + v2 * s2 + dot(two));
        }
        energy * (2. / 3.)
    }

    /// For an emission series the two manifolds of the same integral are exchanged.
    pub fn kind(&self) -> BandKind {
        if self.init == 0 {
            BandKind::Absorption
        } else {
            BandKind::Emission
        }
    }

    /// Frequencies in the vibrational vacuum manifold, cm⁻¹.
    pub fn initial_cm1(&self) -> &[f64] {
        if self.init == 0 {
            &self.map.initial_cm1
        } else {
            &self.map.final_cm1
        }
    }

    /// Truncation by the sum of all vibrational quantum numbers.
    pub fn max_quanta(&self) -> usize {
        self.index.q
    }

    /// Energy increment of each final-mode quantum in cm^-1.
    pub fn frequencies_cm1(&self) -> &[f64] {
        self.frequencies
    }

    /// <m_f|0_i> for a known, in-range state.
    fn value(&self, seq: &[usize]) -> f64 {
        self.values[self.index.rank(seq, None)]
    }

    /// Amplitude for the state after annihilating the quantum in slot p.
    fn lower(&self, seq: &[usize], p: usize) -> f64 {
        self.values[self.index.rank(seq, Some(p))]
    }

    /// Evaluate F(m,1_k) for all initial modes with the same signed
    /// vacuum and nearest lower shell. No numerical differentiation.
    fn first(&self, seq: &[usize], out: &mut [f64]) {
        let d = out.len();
        let f = self.value(seq);
        for (k, v) in out.iter_mut().enumerate() {
            *v = self.map.linear[self.init + k] * f;
        }
        for (j, p, n) in groups(seq) {
            let v = n.sqrt() * self.lower(seq, p);
            for (k, x) in out.iter_mut().enumerate().take(d) {
                *x += self.map.quadratic[(self.init + k, self.fin + j)] * v;
            }
        }
    }

    /// Precontract the derivatives of G with the initial coordinate
    /// gradients of μ. For state m, the contraction with one initial
    /// quantum is source*F_m+Σ_j lower_j √m_j F_(m-j).
    pub(super) fn project_ht(&self, slopes: &[[f64; 3]]) -> OutgoingHt {
        let d = slopes.len();
        let contract = |weights: &dyn Fn(usize) -> f64| {
            std::array::from_fn(|a| {
                slopes
                    .iter()
                    .enumerate()
                    .map(|(i, s)| s[a] * weights(i))
                    .sum::<f64>()
                    * std::f64::consts::FRAC_1_SQRT_2
            })
        };
        let source = contract(&|i| self.map.linear[self.init + i]);
        let lower = (0..d)
            .map(|j| contract(&|i| self.map.quadratic[(self.init + i, self.fin + j)]))
            .collect();
        let vacuum = (0..d)
            .map(|j| {
                contract(&|i| {
                    self.map.quadratic[(self.init + i, self.init + j)]
                        + if i == j { 1. } else { 0. }
                })
            })
            .collect();
        OutgoingHt {
            source,
            lower,
            vacuum,
            prior: Vec::with_capacity(self.max_quanta()),
        }
    }

    /// The outgoing HT vertex is Σ_l (dμ/dx_l)<m_f|x_l|1_ik>.
    /// Commuting the extra initial creation operator through the linear
    /// dipole adds the Kronecker delta in the projected vacuum term.
    pub(super) fn outgoing_ht(
        &self,
        seq: &[usize],
        incoming_ht: [f64; 3],
        h: &mut OutgoingHt,
        out: &mut [[f64; 3]],
    ) {
        let f = self.value(seq);
        for (k, v) in out.iter_mut().enumerate() {
            for a in 0..3 {
                v[a] += self.map.linear[self.init + k] * incoming_ht[a] + h.vacuum[k][a] * f;
            }
        }
        for (j, p, n) in groups(seq) {
            h.prior.clear();
            h.prior.extend_from_slice(&seq[..p]);
            h.prior.extend_from_slice(&seq[p + 1..]);
            let lower = self.value(&h.prior);
            let mut projection = h.source.map(|x| x * lower);
            for (l, q, r) in groups(&h.prior) {
                let z = r.sqrt() * self.lower(&h.prior, q);
                for (a, x) in projection.iter_mut().enumerate() {
                    *x += h.lower[l][a] * z;
                }
            }
            for (k, v) in out.iter_mut().enumerate() {
                let z = self.map.quadratic[(self.init + k, self.fin + j)] * n.sqrt();
                for a in 0..3 {
                    v[a] += z * projection[a];
                }
            }
        }
    }

    /// Stream every final state. Arguments are mode indices, energy
    /// above the final zero point (hartree), F(m,0), and optionally
    /// the d signed F(m,1_k). The borrowed slices expire after each line.
    pub fn visit<F>(&self, one_quantum: bool, mut visit: F) -> Result<Coverage>
    where
        F: FnMut(&[usize], f64, f64, &[f64]) -> Result<()>,
    {
        let d = self.frequencies.len();
        let mut first = vec![0.; if one_quantum { d } else { 0 }];
        let mut summary = Coverage {
            states: 0,
            probability: 0.,
            edge_probability: 0.,
            first_probability: first.clone(),
        };
        let mut list = Vec::new();
        for shell in 0..=self.index.q {
            list.resize(shell, 0);
            list.fill(0);
            loop {
                let f = self.values[summary.states];
                if one_quantum {
                    self.first(&list, &mut first);
                    for (v, w) in summary.first_probability.iter_mut().zip(&first) {
                        *v += w * w;
                    }
                }
                let energy = list.iter().map(|i| self.frequencies[*i]).sum::<f64>() * CM1_TO_AU;
                visit(&list, energy, f, &first)?;
                summary.states += 1;
                summary.probability += f * f;
                if shell == self.index.q {
                    summary.edge_probability += f * f;
                }
                if !advance(&mut list, d) {
                    break;
                }
            }
        }
        ensure!(
            summary.probability <= 1. + 1e-7
                && summary.first_probability.iter().all(|v| *v <= 1. + 1e-7),
            "harmonic overlaps violate closure"
        );
        Ok(summary)
    }
}

/// Iterate through each distinct mode, first occurrence and occupation
/// in a sorted quantum list. Repeated quanta contribute sqrt(n), not n.
fn groups(seq: &[usize]) -> impl Iterator<Item = (usize, usize, f64)> + '_ {
    let mut pos = 0;
    std::iter::from_fn(move || {
        if pos == seq.len() {
            return None;
        }
        let j = seq[pos];
        let start = pos;
        while pos < seq.len() && seq[pos] == j {
            pos += 1;
        }
        Some((j, start, (pos - start) as f64))
    })
}

/// Advance a sorted list in colexicographic order, least significant
/// quantum first. This order matches the binomial rank below.
fn advance(seq: &mut [usize], d: usize) -> bool {
    for p in 0..seq.len() {
        if seq[p] + 1 <= seq.get(p + 1).copied().unwrap_or(d - 1) {
            seq[p] += 1;
            seq[..p].fill(0);
            return true;
        }
    }
    false
}

/// Dense shell offsets and binomial ranks for sparse quantum lists.
struct Index {
    q: usize,
    size: usize,
    start: Vec<usize>,
    binom: Vec<Vec<usize>>,
}
impl Index {
    /// In shell k the rank of the sorted multiset m is
    /// sum_j C(m[j]+j,j+1). Check C(d+q,q) before allocating.
    fn shells(d: usize, q: usize, limit: usize) -> Result<(Vec<usize>, usize)> {
        ensure!(
            d > 0 && q <= 512 && limit > 0,
            "invalid number of modes, quanta (0..512) or state limit"
        );
        let mut start = vec![0];
        let mut size = 1u128;
        for i in 1..=q {
            start.push(size as usize);
            size = size * (d as u128 + i as u128) / i as u128;
            ensure!(size<=limit as u128,
                "more than {limit} harmonic states for {d} modes and {q} total quanta. Reduce the quanta or increase the explicit state limit");
        }
        Ok((start, size as usize))
    }
    fn new(d: usize, q: usize, limit: usize) -> Result<Self> {
        let (start, size) = Self::shells(d, q, limit)?;
        let mut binom = vec![vec![0; d]; q];
        for k in 0..q {
            let mut n = 1u128;
            for x in 1..d {
                binom[k][x] = n as usize;
                n = n * (x + k + 1) as u128 / x as u128;
            }
        }
        Ok(Self {
            q,
            size,
            start,
            binom,
        })
    }
    /// Rank the given final state, optionally omitting a single slot.
    fn rank(&self, list: &[usize], skip: Option<usize>) -> usize {
        let mut r = self.start[list.len() - usize::from(skip.is_some())];
        let mut k = 0;
        for (p, &x) in list.iter().enumerate() {
            if Some(p) != skip {
                r += self.binom[k][x];
                k += 1;
            }
        }
        r
    }
}

/// Check the requested number of harmonic states before any electronic
/// solve. Use the same binomial recurrence as the actual ladder.
pub(crate) fn state_count(d: usize, q: usize, limit: usize) -> Result<usize> {
    Ok(Index::shells(d, q, limit)?.1)
}
