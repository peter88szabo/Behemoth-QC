//! The particle-hole pair space of the extended RPA (ERPA).
//!
//! # Pairs and their metric
//!
//! A pair `I = (p, q)` stands for the singlet de-excitation operator
//! `d_I = (a+_{q alpha} a_{p alpha} + a+_{q beta} a_{p beta}) / sqrt 2 = E_qp / sqrt 2`
//! and its adjoint, the excitation `q -> p`. The orientation is fixed by the
//! occupations: `q` is the more occupied orbital, `n_q > n_p`. The ERPA metric
//! is diagonal in natural orbitals,
//!
//! ```text
//! M_IJ = <[d_I, d_J+]> = (n_q - n_p) delta_IJ = m_I delta_IJ,
//! ```
//!
//! so the pairs that can enter are exactly those with two different
//! occupations. Inactive-inactive and virtual-virtual pairs have `m = 0`
//! identically and are never generated.
//!
//! # Sectors (guide notation)
//!
//! | sector | `p` (receives) | `q` (gives) | metric |
//! |---|---|---|---|
//! | `Aa` | active   | active   | `n_q - n_p` |
//! | `Oa` | active   | inactive | `1 - n_p`   |
//! | `Av` | virtual  | active   | `n_q`       |
//! | `Ov` | virtual  | inactive | `1`         |
//!
//! The order is fixed and chosen for the alpha = 0 block structure:
//! `Aa` first; then `Oa` grouped by inactive orbital (one zero-coupling block
//! per inactive orbital); then `Av` grouped by virtual orbital (one block per
//! virtual); then `Ov`, inactive-major.
//!
//! # Two different exclusions -- do not confuse them
//!
//! 1. **Metric null space** (this file): a pair whose metric is at or below
//!    `threshold` is a zero-norm operator and cannot enter the eigenproblem.
//!    This happens for degenerate active natural orbitals (exactly equal
//!    occupations, e.g. a pi pair) and for active orbitals with occupation
//!    exactly 2 or 0. The dropped pairs are recorded, by sector.
//! 2. **Energy prime** (the integrand, not here): only the (I, J) terms with
//!    both pairs in `Aa` are removed from the energy contraction, because that
//!    correlation is already in the CAS. `Aa` pairs stay in the response
//!    space -- they mediate correlation with every other sector.

use anyhow::{ensure, Result};

use super::reference::AcReference;

/// Where a pair's two orbitals live.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Sector {
    /// active -> active
    Aa,
    /// inactive -> active
    Oa,
    /// active -> virtual
    Av,
    /// inactive -> virtual
    Ov,
}

impl Sector {
    pub fn label(self) -> &'static str {
        match self {
            Sector::Aa => "active-active",
            Sector::Oa => "inactive-active",
            Sector::Av => "active-virtual",
            Sector::Ov => "inactive-virtual",
        }
    }
}

/// One particle-hole pair: the excitation `q -> p` with `n_q > n_p`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pair {
    /// The less occupied orbital (receives the electron).
    pub p: usize,
    /// The more occupied orbital (gives the electron).
    pub q: usize,
    /// `m = n_q - n_p > threshold`.
    pub metric: f64,
    pub sector: Sector,
}

/// A pair that was dropped as a (near) null metric direction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiscardedPair {
    pub p: usize,
    pub q: usize,
    pub metric: f64,
    pub sector: Sector,
}

/// How (near) null metric directions are recognised.
///
/// The default is a single bound on the metric `m = n_q - n_p`. GammCor uses
/// three rules instead (`accas.f`, defaults `ThrSelAct = 1e-8`,
/// `ThrQInact = 1e-4`, `ThrQVirt = 1e-7`), applied to every candidate pair; they
/// are reproduced here so that its published numbers can be matched with the
/// same response space, and are labelled as such.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PairScreening {
    /// Drop pairs with `n_q - n_p <= metric`.
    pub metric: f64,
    /// GammCor `ThrSelAct`: drop an active-active pair with
    /// `(n_q - n_p) / n_p < value` (relative to the less occupied orbital).
    pub active_relative: Option<f64>,
    /// GammCor `ThrQInact`: drop a pair with `|n_p + n_q - 2| <= value`.
    pub near_full: Option<f64>,
    /// GammCor `ThrQVirt`: drop a pair with `n_p + n_q <= value`.
    pub near_empty: Option<f64>,
}

impl PairScreening {
    /// Metric bound only.
    pub fn metric(threshold: f64) -> Self {
        Self { metric: threshold, active_relative: None, near_full: None, near_empty: None }
    }

    /// GammCor's three rules (plus a zero-metric guard).
    pub fn gammcor(active_relative: f64, near_full: f64, near_empty: f64) -> Self {
        Self { metric: 0.0, active_relative: Some(active_relative), near_full: Some(near_full), near_empty: Some(near_empty) }
    }

    fn keeps(&self, np: f64, nq: f64, sector: Sector) -> bool {
        let metric = nq - np;
        if metric <= self.metric {
            return false;
        }
        if let (Some(bound), Sector::Aa) = (self.active_relative, sector) {
            if np > 0.0 && metric / np < bound {
                return false;
            }
        }
        if let Some(bound) = self.near_full {
            if (np + nq - 2.0).abs() <= bound {
                return false;
            }
        }
        if let Some(bound) = self.near_empty {
            if np + nq <= bound {
                return false;
            }
        }
        true
    }
}

/// The retained pairs, in the fixed sector order, plus what was dropped.
#[derive(Debug, Clone)]
pub struct PairSpace {
    pub pairs: Vec<Pair>,
    /// Metric threshold `tau_S` on `n_q - n_p` (per-spin occupations).
    pub threshold: f64,
    pub discarded: Vec<DiscardedPair>,
    /// `[start, end)` of each sector in `pairs`, in the order Aa, Oa, Av, Ov.
    pub sector_ranges: [(usize, usize); 4],
    /// One `[start, end)` range per inactive orbital with any retained `Oa`
    /// pair: the alpha = 0 blocks of that sector.
    pub inactive_blocks: Vec<(usize, (usize, usize))>,
    /// One `[start, end)` range per virtual orbital with any retained `Av` pair.
    pub virtual_blocks: Vec<(usize, (usize, usize))>,
    /// Inactive orbitals left out of the correlation (frozen core): no pair
    /// touches them ([`PairSpace::build_frozen`]). Empty = all-electron.
    pub frozen: Vec<usize>,
}

impl PairSpace {
    /// Builds the pair list of `reference` with metric threshold `threshold`.
    pub fn build(reference: &AcReference, threshold: f64) -> Result<Self> {
        Self::build_screened(reference, PairScreening::metric(threshold))
    }

    /// Builds the pair list with an explicit screening rule set.
    pub fn build_screened(reference: &AcReference, screening: PairScreening) -> Result<Self> {
        Self::build_frozen(reference, screening, 0)
    }

    /// The `frozen_core` lowest inactive orbitals of each spin (by the
    /// reference Fock diagonal) -- the chemical core of a canonical reference.
    pub fn frozen_orbitals(reference: &AcReference, frozen_core: usize) -> Result<Vec<usize>> {
        let mut frozen = Vec::new();
        for spin in 0..=1u8 {
            let mut inactive: Vec<usize> = reference.inactive.iter().copied().filter(|&i| reference.spin[i] == spin).collect();
            if inactive.is_empty() {
                continue;
            }
            // Freezing every inactive orbital is allowed (GammCor IFlCore = 0
            // without NCORE): active and virtual orbitals are still correlated.
            ensure!(
                frozen_core <= inactive.len(),
                "freezing {frozen_core} orbitals of spin {spin}, but the reference has only {} inactive orbitals",
                inactive.len()
            );
            inactive.sort_by(|&a, &b| reference.fock[(a, a)].total_cmp(&reference.fock[(b, b)]));
            frozen.extend(inactive.into_iter().take(frozen_core));
        }
        frozen.sort_unstable();
        Ok(frozen)
    }

    /// As [`Self::build_screened`], with the `frozen_core` lowest inactive
    /// orbitals of each spin left out of the correlation (GammCor
    /// `IFlCore = 0`, `NCORE = frozen_core`: a pair touching one is skipped).
    pub fn build_frozen(reference: &AcReference, screening: PairScreening, frozen_core: usize) -> Result<Self> {
        let frozen = Self::frozen_orbitals(reference, frozen_core)?;
        let is_frozen = |p: usize| frozen.binary_search(&p).is_ok();
        let threshold = screening.metric;
        ensure!(threshold >= 0.0, "the metric threshold must be non-negative");
        let n = &reference.occupations;
        let mut pairs = Vec::new();
        let mut discarded = Vec::new();
        let spin = &reference.spin;
        let keep = |p: usize, q: usize, sector: Sector, pairs: &mut Vec<Pair>, discarded: &mut Vec<DiscardedPair>| {
            // Spin orbitals: only spin-conserving pairs enter the ph response the
            // energy needs (the integrals pair p with q, r with s).
            if spin[p] != spin[q] {
                return;
            }
            let metric = n[q] - n[p];
            if screening.keeps(n[p], n[q], sector) {
                pairs.push(Pair { p, q, metric, sector });
            } else {
                discarded.push(DiscardedPair { p, q, metric, sector });
            }
        };

        // Aa: every unordered active pair, oriented so that q is more occupied.
        let start_aa = pairs.len();
        for (x, &t) in reference.active.iter().enumerate() {
            for &u in reference.active.iter().skip(x + 1) {
                let (p, q) = if n[t] >= n[u] { (u, t) } else { (t, u) };
                keep(p, q, Sector::Aa, &mut pairs, &mut discarded);
            }
        }
        let end_aa = pairs.len();

        // Oa: grouped by inactive orbital.
        let mut inactive_blocks = Vec::new();
        for &i in reference.inactive.iter().filter(|&&i| !is_frozen(i)) {
            let start = pairs.len();
            for &t in &reference.active {
                keep(t, i, Sector::Oa, &mut pairs, &mut discarded);
            }
            if pairs.len() > start {
                inactive_blocks.push((i, (start, pairs.len())));
            }
        }
        let end_oa = pairs.len();

        // Av: grouped by virtual orbital.
        let mut virtual_blocks = Vec::new();
        for &a in &reference.virtual_orbitals {
            let start = pairs.len();
            for &t in &reference.active {
                keep(a, t, Sector::Av, &mut pairs, &mut discarded);
            }
            if pairs.len() > start {
                virtual_blocks.push((a, (start, pairs.len())));
            }
        }
        let end_av = pairs.len();

        // Ov: inactive-major. Metric exactly 1, never dropped.
        for &i in reference.inactive.iter().filter(|&&i| !is_frozen(i)) {
            for &a in &reference.virtual_orbitals {
                keep(a, i, Sector::Ov, &mut pairs, &mut discarded);
            }
        }
        let end_ov = pairs.len();

        Ok(Self {
            pairs,
            threshold,
            discarded,
            sector_ranges: [(start_aa, end_aa), (end_aa, end_oa), (end_oa, end_av), (end_av, end_ov)],
            inactive_blocks,
            virtual_blocks,
            frozen,
        })
    }

    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    /// `[start, end)` of `sector` in [`PairSpace::pairs`].
    pub fn range(&self, sector: Sector) -> (usize, usize) {
        match sector {
            Sector::Aa => self.sector_ranges[0],
            Sector::Oa => self.sector_ranges[1],
            Sector::Av => self.sector_ranges[2],
            Sector::Ov => self.sector_ranges[3],
        }
    }

    /// Number of retained pairs in `sector`.
    pub fn count(&self, sector: Sector) -> usize {
        let (start, end) = self.range(sector);
        end - start
    }

    /// Number of dropped pairs in `sector`.
    pub fn discarded_count(&self, sector: Sector) -> usize {
        self.discarded.iter().filter(|d| d.sector == sector).count()
    }
}
