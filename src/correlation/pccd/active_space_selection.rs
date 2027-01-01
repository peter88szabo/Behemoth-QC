//! CASSCF active-space selection from an orbital-optimised pCCD solution.
//!
//! Selection protocol for the active orbitals:
//!
//! 1. **Seed** with the response occupations: `A0(tau) = {p : tau < n_p < 2 - tau}`
//!    (equivalently `d_p = min(n_p, 2 - n_p) > tau`, or a single-orbital
//!    entropy above `s(tau)`; in a paired state these orderings coincide).
//! 2. **Partners**: for every seed orbital, the orbitals of the *opposite*
//!    reference block (virtuals for an occupied seed, and vice versa) that
//!    carry a fraction `eta` of its incident weight. The weight is either the
//!    occupation flow `w_ia = |lambda(i,a) t(i,a)|` (whose row sum is the
//!    occupation `i` loses) or the mutual information `I_ia`. One pass, not
//!    iterated: shared virtuals would otherwise chain the whole window together.
//! 3. **Degenerate partners**: an orbital whose `d` equals a selected one's to
//!    a relative `1e-3` joins it (`pi_x` with `pi_y`).
//! 4. **Mandatory orbitals** the user lists are added regardless.
//! 5. **The size limit** (`CASSCF[auto,10e,10o]`, default 12e,12o): above
//!    it the orbitals are ranked by `d_p` (mandatory ones first) and cut into
//!    clusters at gaps (neighbours within 10 % of each other stay together);
//!    whole clusters are kept in order until one does not fit, and everything
//!    from there on is dropped and reported with the limit that would admit
//!    it. dHPALD/cc-pVDZ: three pi pairs (d 0.053-0.064) above a run of eight
//!    sigma orbitals at d ~ 0.021 give CAS(6e,6o) under 10e,10o, where a
//!    per-orbital cut had taken two arbitrary sigma orbitals of the run.
//! 6. **Count electrons from the inactive set**, never by rounding:
//!    `I = Occ \ A` (frozen core included), `N_act = N - 2|I|`, and
//!    `Delta N = sum_A n_p - N_act` is the boundary diagnostic.
//! 7. **Reorder** the OO-pCCD orbitals to `(C_I, C_A, C_E)` as CASSCF start
//!    orbitals. The CASSCF then spans every configuration in `A`, broken
//!    pairs included; pCCD only chose the space and the orbitals.
//!
//! The thresholds are heuristics the note asks to be tested, so the selection
//! is printed with its sensitivity to `tau`, the largest excluded `d_p` and the
//! strongest mutual-information link leaving the space.

use anyhow::{bail, ensure, Result};
use ndarray::{Array2, Axis};

use super::orbital_entanglement::PccdOrbitalEntanglement;
use super::result::PccdResult;

/// What ranks the partners of a seed orbital.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartnerWeight {
    /// `|lambda(i,a) t(i,a)|`, the occupation transferred from `i` to `a`.
    Flow,
    /// The mutual information `I_ia` of the response densities.
    MutualInformation,
}

#[derive(Clone, Debug)]
pub struct ActiveSpaceSelectionOptions {
    /// `tau`: a window orbital seeds the space when `tau < n_p < 2 - tau`.
    pub threshold: f64,
    /// `eta`: fraction of a seed orbital's incident weight its partners carry
    /// (0 adds no partners).
    pub partner_fraction: f64,
    pub partner_weight: PartnerWeight,
    /// Zero-based MOs added regardless of their occupation.
    pub include: Vec<usize>,
    /// The size limit, `CASSCF[auto,10e,10o]`: at most this many active
    /// electrons and orbitals. A selection above it keeps orbitals by `d_p`,
    /// degenerate groups whole, and reports what it dropped.
    pub max_electrons: usize,
    pub max_orbitals: usize,
}

/// The limit a bare `CASSCF[auto]` gets.
pub const DEFAULT_AUTO_LIMIT: (usize, usize) = (12, 12);

impl Default for ActiveSpaceSelectionOptions {
    fn default() -> Self {
        Self {
            threshold: 0.02,
            partner_fraction: 0.90,
            partner_weight: PartnerWeight::Flow,
            include: Vec::new(),
            max_electrons: DEFAULT_AUTO_LIMIT.0,
            max_orbitals: DEFAULT_AUTO_LIMIT.1,
        }
    }
}

/// Neighbouring `d_p` within this ratio belong to one cluster, which the size
/// limit keeps or drops whole.
const CLUSTER_RATIO: f64 = 0.9;

/// Why an orbital is active.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectionReason {
    Seed,
    Partner,
    Degenerate,
    Included,
}

#[derive(Clone, Debug)]
pub struct SelectedActiveSpace {
    /// Zero-based MO indices of the OO-pCCD orbitals, each sorted.
    pub inactive: Vec<usize>,
    pub active: Vec<(usize, SelectionReason)>,
    pub external: Vec<usize>,
    /// `N_act = N - 2 |I|`.
    pub electrons: usize,
    /// `sum_{p in A} n_p`.
    pub occupation_sum: f64,
    /// `sum_A n_p - N_act`.
    pub boundary_mismatch: f64,
    /// Largest `d_p` outside the space, with its MO.
    pub largest_excluded_deviation: Option<(usize, f64)>,
    /// Strongest mutual information from an active to an excluded window
    /// orbital: (active MO, excluded MO, I).
    pub strongest_excluded_link: Option<(usize, usize, f64)>,
    /// Orbitals the size limit removed, with their `d_p`.
    pub dropped_by_limit: Vec<(usize, f64)>,
    /// `(electrons, orbitals)` a limit would need to admit the first cluster
    /// it cut, if it cut one.
    pub limit_needed: Option<(usize, usize)>,
    /// The OO-pCCD orbitals reordered to `(C_I, C_A, C_E)`; the active ones are
    /// columns `inactive.len() .. inactive.len() + active.len()`.
    pub orbitals: Array2<f64>,
}

impl SelectedActiveSpace {
    pub fn active_orbitals(&self) -> Vec<usize> {
        self.active.iter().map(|&(p, _)| p).collect()
    }

    /// Columns of the active orbitals in [`Self::orbitals`].
    pub fn active_columns(&self) -> std::ops::Range<usize> {
        self.inactive.len()..self.inactive.len() + self.active.len()
    }
}

fn deviation(n: f64) -> f64 {
    n.min(2.0 - n)
}

/// Checks the occupations the selection reads: the trace must be the electron
/// count; values outside `[0, 2]` are reported, not clipped.
pub fn check_occupations(occupations: &[f64], electrons: usize) -> Result<Vec<(usize, f64)>> {
    let trace: f64 = occupations.iter().sum();
    ensure!(
        (trace - electrons as f64).abs() < 1.0e-6,
        "the pCCD response occupations sum to {trace:.9}, not N = {electrons}: the Lambda solution is broken"
    );
    Ok(occupations
        .iter()
        .enumerate()
        .filter(|(_, &n)| !(-1.0e-6..=2.0 + 1.0e-6).contains(&n))
        .map(|(p, &n)| (p, n))
        .collect())
}

/// Selects the active space (see the module documentation).
pub fn select_active_space(
    result: &PccdResult,
    entanglement: &PccdOrbitalEntanglement,
    options: &ActiveSpaceSelectionOptions,
) -> Result<SelectedActiveSpace> {
    ensure!(
        options.threshold > 0.0 && options.threshold < 1.0,
        "the selection threshold tau must lie in (0, 1), got {}",
        options.threshold
    );
    ensure!(
        (0.0..=1.0).contains(&options.partner_fraction),
        "the partner fraction eta must lie in [0, 1], got {}",
        options.partner_fraction
    );
    let n_mo = result.orbitals.ncols();
    let occupations = result.response_occupations();
    let reference_occupied = result.frozen_occupied + result.active_occupied;
    let electrons = 2 * reference_occupied;
    check_occupations(&occupations, electrons)?;

    let first = entanglement.first_orbital;
    let window = entanglement.occupations.len();
    let window_occupied = entanglement.occupied;
    let in_window = |p: usize| p >= first && p < first + window;

    let mut reason: Vec<Option<SelectionReason>> = vec![None; n_mo];
    // 1. seed
    for w in 0..window {
        let n = entanglement.occupations[w];
        if n > options.threshold && n < 2.0 - options.threshold {
            reason[first + w] = Some(SelectionReason::Seed);
        }
    }
    if reason.iter().all(Option::is_none) {
        let (p, d) = (0..window)
            .map(|w| (first + w, deviation(entanglement.occupations[w])))
            .fold((first, 0.0), |best, item| if item.1 > best.1 { item } else { best });
        bail!(
            "no orbital has tau < n_p < 2 - tau at tau = {} (largest d_p = {d:.4} at MO {}): the state is \
             single-reference at this threshold; lower @casscf auto_threshold or give CASSCF[ne,mo] by hand",
            options.threshold,
            p + 1
        );
    }
    // 2. partners, from the seed only
    if options.partner_fraction > 0.0 {
        let seeds: Vec<usize> = (0..window).filter(|&w| reason[first + w] == Some(SelectionReason::Seed)).collect();
        for w in seeds {
            let occupied = w < window_occupied;
            let opposite: Vec<usize> = if occupied { (window_occupied..window).collect() } else { (0..window_occupied).collect() };
            let mut weights: Vec<(usize, f64)> = opposite
                .iter()
                .map(|&v| {
                    let weight = match options.partner_weight {
                        PartnerWeight::Flow => {
                            let (i, a) = if occupied { (w, v - window_occupied) } else { (v, w - window_occupied) };
                            (result.multipliers[(i, a)] * result.amplitudes[(i, a)]).abs()
                        }
                        PartnerWeight::MutualInformation => entanglement.mutual_information[(w, v)].max(0.0),
                    };
                    (v, weight)
                })
                .collect();
            let total: f64 = weights.iter().map(|&(_, x)| x).sum();
            if total <= 0.0 {
                continue;
            }
            weights.sort_by(|x, y| y.1.total_cmp(&x.1));
            let mut covered = 0.0;
            for (v, weight) in weights {
                if covered >= options.partner_fraction * total {
                    break;
                }
                covered += weight;
                if reason[first + v].is_none() {
                    reason[first + v] = Some(SelectionReason::Partner);
                }
            }
        }
    }
    // 4. mandatory orbitals (before the degeneracy pass, so they get partners too)
    for &p in &options.include {
        ensure!(p < n_mo, "@casscf auto_include lists MO {} but there are {n_mo}", p + 1);
        if reason[p].is_none() {
            reason[p] = Some(SelectionReason::Included);
        }
    }
    // 3. degenerate partners within the window
    let selected_deviations: Vec<(bool, f64)> = (0..window)
        .filter(|&w| reason[first + w].is_some())
        .map(|w| (w < window_occupied, deviation(entanglement.occupations[w])))
        .collect();
    for w in 0..window {
        if reason[first + w].is_some() {
            continue;
        }
        let d = deviation(entanglement.occupations[w]);
        let occupied = w < window_occupied;
        if d > 1.0e-8
            && selected_deviations
                .iter()
                .any(|&(block, ds)| block == occupied && (d - ds).abs() <= 1.0e-3 * ds.max(d))
        {
            reason[first + w] = Some(SelectionReason::Degenerate);
        }
    }

    // 5. the size limit. Mandatory orbitals first; the rest ranked by d_p and
    // cut into clusters at gaps (a neighbour within CLUSTER_RATIO of the
    // previous d_p belongs to its cluster, so pi_x/pi_y and a run of similar
    // sigma bonds stay together). Whole clusters are kept in order and the
    // first one that does not fit ends the space: the limit truncates at a
    // gap, never inside a near-continuum, and never skips ahead.
    ensure!(
        options.max_orbitals >= 2 && options.max_electrons >= 2,
        "the CASSCF[auto] limit must allow at least 2 electrons in 2 orbitals"
    );
    let mut dropped_by_limit = Vec::new();
    let mut limit_needed = None;
    let selected: Vec<usize> = (0..n_mo).filter(|&p| reason[p].is_some()).collect();
    let selected_occupied = selected.iter().filter(|&&p| p < reference_occupied).count();
    if selected.len() > options.max_orbitals || 2 * selected_occupied > options.max_electrons {
        let is_occupied = |p: usize| p < reference_occupied;
        let mandatory: Vec<usize> = selected.iter().copied().filter(|&p| reason[p] == Some(SelectionReason::Included)).collect();
        let mut ranked: Vec<usize> = selected.iter().copied().filter(|&p| reason[p] != Some(SelectionReason::Included)).collect();
        ranked.sort_by(|&p, &q| deviation(occupations[q]).total_cmp(&deviation(occupations[p])));
        let mut clusters: Vec<Vec<usize>> = Vec::new();
        for &p in &ranked {
            let joins = clusters
                .last()
                .and_then(|cluster| cluster.last())
                .is_some_and(|&last| deviation(occupations[p]) >= CLUSTER_RATIO * deviation(occupations[last]));
            match clusters.last_mut() {
                Some(cluster) if joins => cluster.push(p),
                _ => clusters.push(vec![p]),
            }
        }
        let mut kept = mandatory.clone();
        let mut kept_occupied = kept.iter().filter(|&&p| is_occupied(p)).count();
        ensure!(
            kept.len() <= options.max_orbitals && 2 * kept_occupied <= options.max_electrons,
            "@casscf auto_include asks for more orbitals than the CASSCF[auto,{}e,{}o] limit holds",
            options.max_electrons,
            options.max_orbitals
        );
        let mut stopped = false;
        for cluster in clusters {
            let cluster_occupied = cluster.iter().filter(|&&p| is_occupied(p)).count();
            let fits = kept.len() + cluster.len() <= options.max_orbitals
                && 2 * (kept_occupied + cluster_occupied) <= options.max_electrons;
            if fits && !stopped {
                kept.extend(&cluster);
                kept_occupied += cluster_occupied;
            } else {
                if !stopped {
                    limit_needed = Some((2 * (kept_occupied + cluster_occupied), kept.len() + cluster.len()));
                }
                stopped = true;
                dropped_by_limit.extend(cluster.iter().map(|&q| (q, deviation(occupations[q]))));
            }
        }
        for &(q, _) in &dropped_by_limit {
            reason[q] = None;
        }
    }
    let (occupied_active, virtual_active) =
        (0..n_mo).filter(|&p| reason[p].is_some()).fold((0, 0), |(o, v), p| if p < reference_occupied { (o + 1, v) } else { (o, v + 1) });
    ensure!(
        occupied_active > 0 && virtual_active > 0,
        "the selection has {occupied_active} occupied and {virtual_active} virtual orbitals; a CAS needs both \
         (raise the CASSCF[auto] limit or lower @casscf auto_threshold)"
    );

    // 6. partition and counts
    let active: Vec<(usize, SelectionReason)> = (0..n_mo).filter_map(|p| reason[p].map(|r| (p, r))).collect();
    let inactive: Vec<usize> = (0..reference_occupied).filter(|&p| reason[p].is_none()).collect();
    let external: Vec<usize> = (reference_occupied..n_mo).filter(|&p| reason[p].is_none()).collect();
    let active_electrons = electrons - 2 * inactive.len();
    ensure!(active_electrons <= 2 * active.len(), "N_act exceeds twice the active orbital count");
    let occupation_sum: f64 = active.iter().map(|&(p, _)| occupations[p]).sum();

    let largest_excluded_deviation = (0..n_mo)
        .filter(|&p| reason[p].is_none() && in_window(p))
        .map(|p| (p, deviation(occupations[p])))
        .max_by(|x, y| x.1.total_cmp(&y.1));
    let mut strongest_excluded_link: Option<(usize, usize, f64)> = None;
    for &(p, _) in active.iter().filter(|&&(p, _)| in_window(p)) {
        for q in (first..first + window).filter(|&q| reason[q].is_none()) {
            let value = entanglement.mutual_information[(p - first, q - first)];
            if strongest_excluded_link.map_or(true, |(_, _, best)| value > best) {
                strongest_excluded_link = Some((p, q, value));
            }
        }
    }

    // 7. (C_I, C_A, C_E)
    let order: Vec<usize> = inactive.iter().copied().chain(active.iter().map(|&(p, _)| p)).chain(external.iter().copied()).collect();
    let orbitals = result.orbitals.select(Axis(1), &order);

    Ok(SelectedActiveSpace {
        inactive,
        active,
        external,
        electrons: active_electrons,
        occupation_sum,
        boundary_mismatch: occupation_sum - active_electrons as f64,
        largest_excluded_deviation,
        strongest_excluded_link,
        dropped_by_limit,
        limit_needed,
        orbitals,
    })
}

/// Cosines of the principal angles between two equal-dimensional orbital
/// subspaces, `svd(C_1^T S C_2)` (Zou et al. JPCA 124, 8321 (2020)); 1 = the
/// space did not move. Sorted descending.
pub fn subspace_cosines(first: &Array2<f64>, overlap: &Array2<f64>, second: &Array2<f64>) -> Result<Vec<f64>> {
    use crate::numeric::linalg::{Backend, LinAlg};
    ensure!(first.ncols() == second.ncols(), "subspaces of different dimension");
    let x = first.t().dot(&overlap.dot(second));
    let (values, _) = LinAlg::new(Backend::Auto)?.eigh(&x.t().dot(&x))?;
    let mut cosines: Vec<f64> = values.iter().map(|&v| v.max(0.0).sqrt().min(1.0)).collect();
    cosines.sort_by(|a, b| b.total_cmp(a));
    Ok(cosines)
}

/// Prints the occupation spectrum, the selection and its diagnostics.
pub fn print_active_space_selection(
    result: &PccdResult,
    entanglement: &PccdOrbitalEntanglement,
    options: &ActiveSpaceSelectionOptions,
    selection: &SelectedActiveSpace,
    sensitivity: &[(f64, Result<(usize, usize, f64), String>)],
) {
    let first = entanglement.first_orbital;
    let window = entanglement.occupations.len();
    let occupations = result.response_occupations();
    let electrons = 2 * (result.frozen_occupied + result.active_occupied);
    let trace: f64 = occupations.iter().sum();
    println!();
    println!("OO-pCCD active-space selection (response occupations; entropies and mutual information as PyBEST)");
    println!(
        "  checks: sum n_p = {trace:.9} (N = {electrons}); min n_p = {:.2e}, max n_p = {:.9}; most negative density eigenvalue {:.2e}",
        occupations.iter().copied().fold(f64::INFINITY, f64::min),
        occupations.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        entanglement.most_negative_eigenvalue
    );
    if let Ok(outside) = check_occupations(&occupations, electrons) {
        for (p, n) in outside {
            println!("  WARNING: n_p = {n:.6} at MO {} lies outside [0, 2]; not clipped", p + 1);
        }
    }
    println!(
        "  seed tau < n_p < 2 - tau with tau = {}; partners: {} carrying eta = {} of each seed orbital's weight",
        options.threshold,
        match options.partner_weight {
            PartnerWeight::Flow => "occupation flow |lambda t|",
            PartnerWeight::MutualInformation => "mutual information I_pq",
        },
        options.partner_fraction
    );
    println!("     MO  ref      n_p        d_p      s_p   strongest I_pq (MO)   class");
    let reason_of = |p: usize| selection.active.iter().find(|&&(q, _)| q == p).map(|&(_, r)| r);
    let print_floor = 0.25 * options.threshold;
    let mut shown = 0;
    for w in 0..window {
        let p = first + w;
        let n = entanglement.occupations[w];
        let reason = reason_of(p);
        if reason.is_none() && deviation(n) < print_floor {
            continue;
        }
        shown += 1;
        if shown > 80 {
            println!("     ... (more orbitals above {print_floor:.4} omitted)");
            break;
        }
        let (partner, value) = (0..window)
            .filter(|&v| v != w)
            .map(|v| (v, entanglement.mutual_information[(w, v)]))
            .fold((w, 0.0), |best, item| if item.1 > best.1 { item } else { best });
        println!(
            "  {:5}  {}  {:9.6}  {:9.6}  {:7.4}   {:9.5} ({:4})       {}",
            p + 1,
            if w < entanglement.occupied { "occ" } else { "vir" },
            n,
            deviation(n),
            entanglement.single_orbital[w],
            value,
            first + partner + 1,
            match reason {
                Some(SelectionReason::Seed) => "active (seed)",
                Some(SelectionReason::Partner) => "active (partner)",
                Some(SelectionReason::Degenerate) => "active (degenerate)",
                Some(SelectionReason::Included) => "active (included)",
                None if w < entanglement.occupied => "inactive",
                None => "external",
            }
        );
    }
    // Included orbitals outside the window (frozen core/virtuals).
    for &(p, r) in &selection.active {
        if r == SelectionReason::Included && (p < first || p >= first + window) {
            println!("  {:5}  {}  {:9.6}  (frozen in pCCD)                              active (included)", p + 1, if p < first { "occ" } else { "vir" }, occupations[p]);
        }
    }
    let active = selection.active_orbitals();
    println!(
        "  selected CASSCF[{}e,{}o]: active MOs {} (one-based OO-pCCD orbitals); {} inactive, {} external",
        selection.electrons,
        active.len(),
        active.iter().map(|p| (p + 1).to_string()).collect::<Vec<_>>().join(","),
        selection.inactive.len(),
        selection.external.len()
    );
    println!(
        "  boundary: sum_A n_p = {:.6}, N_act = {}, Delta N = {:+.6}",
        selection.occupation_sum, selection.electrons, selection.boundary_mismatch
    );
    println!("  size limit: CASSCF[auto,{}e,{}o]", options.max_electrons, options.max_orbitals);
    if !selection.dropped_by_limit.is_empty() {
        println!(
            "  WARNING: the size limit dropped {} orbital(s) the thresholds selected (MO: d_p): {}",
            selection.dropped_by_limit.len(),
            selection.dropped_by_limit.iter().map(|(p, d)| format!("{}: {d:.4}", p + 1)).collect::<Vec<_>>().join(", ")
        );
        if let Some((electrons, orbitals)) = selection.limit_needed {
            println!(
                "           the limit cut at a gap in d_p; the next cluster needs CASSCF[auto,{electrons}e,{orbitals}o]. Check that the"
            );
            println!("           smaller CAS still describes the target (the note's enlargement test)");
        }
    }
    if let Some((p, d)) = selection.largest_excluded_deviation {
        println!("  largest excluded d_p = {d:.6} (MO {})", p + 1);
        if d > options.threshold {
            println!("  WARNING: an orbital with d_p above tau = {} is outside the space", options.threshold);
        }
    }
    if entanglement.most_negative_eigenvalue < -1.0e-3 {
        println!(
            "  WARNING: a pCCD response density has eigenvalue {:.2e}: the entropies and I_pq are not those of a physical density \
             (Nowak, Legeza, Boguslawski 2021); the occupations still define the selection",
            entanglement.most_negative_eigenvalue
        );
    }
    if let Some((p, q, value)) = selection.strongest_excluded_link {
        println!("  strongest excluded link I = {value:.6} (active MO {} - excluded MO {})", p + 1, q + 1);
    }
    if !sensitivity.is_empty() {
        let cells: Vec<String> = sensitivity
            .iter()
            .map(|(tau, outcome)| match outcome {
                Ok((ne, mo, dn)) => format!("tau {tau}: CAS[{ne}e,{mo}o] dN {dn:+.4}"),
                Err(_) => format!("tau {tau}: none"),
            })
            .collect();
        println!("  sensitivity: {}", cells.join("; "));
    }
}

/// The selection at several thresholds, other settings unchanged:
/// `(tau, (N_act, M_act, Delta N))`.
pub fn threshold_sensitivity(
    result: &PccdResult,
    entanglement: &PccdOrbitalEntanglement,
    options: &ActiveSpaceSelectionOptions,
    thresholds: &[f64],
) -> Vec<(f64, Result<(usize, usize, f64), String>)> {
    thresholds
        .iter()
        .map(|&tau| {
            let outcome = select_active_space(result, entanglement, &ActiveSpaceSelectionOptions { threshold: tau, ..options.clone() })
                .map(|s| (s.electrons, s.active.len(), s.boundary_mismatch))
                .map_err(|e| e.to_string());
            (tau, outcome)
        })
        .collect()
}
