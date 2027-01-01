//! Automatic active-orbital selection for xTB-CASCI.
//!
//! Implemented non-RPA criteria are frontier energy windows, unrestricted natural occupations, AO projection, spin-density selection, bond partner completion, ranking, pruning, and spin-sector assignment.
//! References: Veryazov, Malmqvist, and Roos, Int. J. Quantum Chem. 111, 3329-3338, 2011. Stein and Reiher, J. Chem. Theory Comput. 12, 1760-1771, 2016. Sayfutyarova et al., J. Chem. Theory Comput. 13, 4063-4078, 2017. Toth et al., J. Chem. Theory Comput. 16, 612-622, 2020.

use std::collections::{BTreeSet, HashSet};

use anyhow::{bail, ensure, Result};
use ndarray::{Array1, Array2};

use crate::numeric::linalg::{Backend, LinAlg};
pub use crate::reference::{
    natural_orbitals_from_density, natural_orbitals_from_spin_summed_density, NaturalOrbitalResult,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveSpaceMode {
    Frontier,
    UNO,
    AOProjection,
    TDAWeighted,
    RPAWeighted,
    Hybrid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShellType {
    S,
    P,
    D,
    F,
    Unknown,
}

#[derive(Debug, Clone)]
pub struct ActiveSpaceOptions {
    pub mode: ActiveSpaceMode,
    pub max_orbitals: usize,
    pub min_orbitals: usize,
    pub delta_occ_ev: f64,
    pub delta_virt_ev: f64,
    pub delta_energy_ev: f64,
    pub occupation_threshold: f64,
    pub occupation_sigma: f64,
    pub ao_projection_threshold: f64,
    pub excitation_threshold: f64,
    pub spin_threshold: f64,
    pub bond_partner_threshold: f64,
    pub use_uno: bool,
    pub use_ao_projection: bool,
    pub use_spin_density: bool,
    pub complete_bond_partners: bool,
    pub target_aos: Vec<usize>,
    pub target_atoms: Vec<usize>,
    pub target_shells: Vec<ShellType>,
    pub ms: f64,
    pub weight_occupation: f64,
    pub weight_energy: f64,
    pub weight_ao: f64,
    pub weight_excitation: f64,
    pub weight_spin: f64,
    pub weight_bond: f64,
    pub backend: Backend,
}

impl Default for ActiveSpaceOptions {
    fn default() -> Self {
        Self {
            mode: ActiveSpaceMode::Hybrid,
            max_orbitals: 12,
            min_orbitals: 2,
            delta_occ_ev: 3.0,
            delta_virt_ev: 3.0,
            delta_energy_ev: 3.0,
            occupation_threshold: 0.03,
            occupation_sigma: 0.25,
            ao_projection_threshold: 0.20,
            excitation_threshold: 0.03,
            spin_threshold: 0.05,
            bond_partner_threshold: 0.10,
            use_uno: true,
            use_ao_projection: true,
            use_spin_density: true,
            complete_bond_partners: true,
            target_aos: Vec::new(),
            target_atoms: Vec::new(),
            target_shells: Vec::new(),
            ms: 0.0,
            weight_occupation: 3.0,
            weight_energy: 1.0,
            weight_ao: 2.0,
            weight_excitation: 2.0,
            weight_spin: 3.0,
            weight_bond: 2.0,
            backend: Backend::Auto,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ActiveSpaceInput {
    pub mo_coefficients: Array2<f64>,
    pub overlap: Array2<f64>,
    pub orbital_energies_ev: Array1<f64>,
    pub reference_occupations: Array1<f64>,
    pub density_alpha: Option<Array2<f64>>,
    pub density_beta: Option<Array2<f64>>,
    pub natural_occupations: Option<Array1<f64>>,
    pub excitation_weights: Option<Array1<f64>>,
    pub excitation_pairs: Vec<(usize, usize, f64)>,
    pub ao_to_atom: Option<Vec<usize>>,
    pub ao_shells: Option<Vec<ShellType>>,
}

impl ActiveSpaceInput {
    pub fn validate(&self) -> Result<()> {
        let (n_ao, n_orb) = self.mo_coefficients.dim();
        ensure!(
            n_ao > 0 && n_orb > 0,
            "MO coefficient matrix must be nonempty"
        );
        ensure!(self.overlap.dim() == (n_ao, n_ao), "overlap shape mismatch");
        ensure!(
            self.orbital_energies_ev.len() == n_orb,
            "orbital-energy length mismatch"
        );
        ensure!(
            self.reference_occupations.len() == n_orb,
            "reference-occupation length mismatch"
        );
        if let Some(density) = &self.density_alpha {
            ensure!(
                density.dim() == (n_ao, n_ao),
                "alpha density shape mismatch"
            );
        }
        if let Some(density) = &self.density_beta {
            ensure!(density.dim() == (n_ao, n_ao), "beta density shape mismatch");
        }
        if let Some(occ) = &self.natural_occupations {
            ensure!(occ.len() == n_orb, "natural-occupation length mismatch");
        }
        if let Some(weights) = &self.excitation_weights {
            ensure!(weights.len() == n_orb, "excitation-weight length mismatch");
        }
        if let Some(ao_to_atom) = &self.ao_to_atom {
            ensure!(ao_to_atom.len() >= n_ao, "AO-to-atom map is too short");
        }
        if let Some(shells) = &self.ao_shells {
            ensure!(shells.len() >= n_ao, "AO shell map is too short");
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct OrbitalScore {
    pub orbital_index: usize,
    pub total: f64,
    pub energy_score: f64,
    pub occupation_score: f64,
    pub ao_score: f64,
    pub excitation_score: f64,
    pub spin_score: f64,
    pub bond_score: f64,
    pub mandatory: bool,
    pub selected: bool,
    pub reference_occupation: f64,
}

#[derive(Debug, Clone)]
pub struct ActiveSpaceSelection {
    pub orbitals: Vec<usize>,
    pub n_active_electrons: usize,
    pub n_alpha: usize,
    pub n_beta: usize,
    pub scores: Vec<OrbitalScore>,
    pub homo: Option<usize>,
    pub lumo: Option<usize>,
}

pub fn select_active_space(
    input: &ActiveSpaceInput,
    options: &ActiveSpaceOptions,
) -> Result<ActiveSpaceSelection> {
    input.validate()?;
    validate_options(options)?;
    if matches!(options.mode, ActiveSpaceMode::RPAWeighted) {
        return select_active_space_rpa_weighted(input, options);
    }

    let n_orb = input.orbital_energies_ev.len();
    let (homo, lumo) = find_homo_lumo(&input.reference_occupations);
    let mut candidates = BTreeSet::<usize>::new();
    let mut scores = initial_scores(input);

    let use_frontier = matches!(
        options.mode,
        ActiveSpaceMode::Frontier | ActiveSpaceMode::Hybrid
    );
    let use_uno =
        matches!(options.mode, ActiveSpaceMode::UNO | ActiveSpaceMode::Hybrid) && options.use_uno;
    let use_ao = matches!(
        options.mode,
        ActiveSpaceMode::AOProjection | ActiveSpaceMode::Hybrid
    ) && options.use_ao_projection;
    let use_excitation = matches!(
        options.mode,
        ActiveSpaceMode::TDAWeighted | ActiveSpaceMode::Hybrid
    );

    if use_frontier || matches!(options.mode, ActiveSpaceMode::Hybrid) {
        apply_frontier_scores(input, options, homo, lumo, &mut scores, &mut candidates);
    }

    if use_uno {
        let projected_occ = projected_natural_occupations(input, options.backend)?;
        apply_occupation_scores(&projected_occ, options, &mut scores, &mut candidates);
    }

    if use_ao && has_ao_targets(input, options) {
        apply_ao_projection_scores(input, options, &mut scores, &mut candidates)?;
    }

    if use_excitation {
        apply_excitation_scores(input, options, &mut scores, &mut candidates)?;
    }

    if options.use_spin_density {
        apply_spin_scores(input, options, &mut scores, &mut candidates)?;
    }

    if candidates.is_empty() {
        seed_frontier_minimum(n_orb, homo, lumo, options.min_orbitals, &mut candidates);
    }

    if options.complete_bond_partners {
        complete_bonding_partners(input, options, &mut scores, &mut candidates)?;
    }

    let active = prune_candidates(input, options, &scores, &candidates, homo, lumo);
    let (n_active_electrons, n_alpha, n_beta) = choose_active_electrons(&active, input, options)?;
    mark_selected(&mut scores, &active);

    Ok(ActiveSpaceSelection {
        orbitals: active,
        n_active_electrons,
        n_alpha,
        n_beta,
        scores,
        homo,
        lumo,
    })
}

pub fn select_active_space_rpa_weighted(
    _input: &ActiveSpaceInput,
    _options: &ActiveSpaceOptions,
) -> Result<ActiveSpaceSelection> {
    eprintln!("Warning: RPA/TDA-driven CASCI active-space selection is not available yet; use external excitation weights or pairs for now.");
    bail!("RPA/TDA-driven CASCI active-space selection is not available yet")
}

fn validate_options(options: &ActiveSpaceOptions) -> Result<()> {
    ensure!(
        options.max_orbitals > 0,
        "maximum active orbital count must be positive"
    );
    ensure!(
        options.min_orbitals <= options.max_orbitals,
        "minimum active orbital count exceeds maximum"
    );
    ensure!(
        options.delta_energy_ev > 0.0,
        "frontier energy decay must be positive"
    );
    ensure!(
        options.occupation_sigma > 0.0,
        "occupation score width must be positive"
    );
    Ok(())
}

fn initial_scores(input: &ActiveSpaceInput) -> Vec<OrbitalScore> {
    (0..input.orbital_energies_ev.len())
        .map(|p| OrbitalScore {
            orbital_index: p,
            total: 0.0,
            energy_score: 0.0,
            occupation_score: 0.0,
            ao_score: 0.0,
            excitation_score: 0.0,
            spin_score: 0.0,
            bond_score: 0.0,
            mandatory: false,
            selected: false,
            reference_occupation: input.reference_occupations[p],
        })
        .collect()
}

fn find_homo_lumo(occupations: &Array1<f64>) -> (Option<usize>, Option<usize>) {
    let homo = occupations
        .iter()
        .position(|&occ| occ < 1.0e-8)
        .map(|i| i.saturating_sub(1));
    let homo = homo.or_else(|| occupations.len().checked_sub(1));
    let lumo = occupations.iter().position(|&occ| occ < 1.0e-8);
    (homo, lumo)
}

fn apply_frontier_scores(
    input: &ActiveSpaceInput,
    options: &ActiveSpaceOptions,
    homo: Option<usize>,
    lumo: Option<usize>,
    scores: &mut [OrbitalScore],
    candidates: &mut BTreeSet<usize>,
) {
    let Some(h) = homo else { return };
    let l = lumo.unwrap_or(h);
    let eps_h = input.orbital_energies_ev[h];
    let eps_l = input.orbital_energies_ev[l];
    let eps_f = 0.5 * (eps_h + eps_l);
    let low = eps_h - options.delta_occ_ev;
    let high = eps_l + options.delta_virt_ev;

    for p in 0..input.orbital_energies_ev.len() {
        let eps = input.orbital_energies_ev[p];
        let raw = (-(eps - eps_f).abs() / options.delta_energy_ev).exp();
        scores[p].energy_score = raw;
        scores[p].total += options.weight_energy * raw;
        if eps >= low && eps <= high {
            candidates.insert(p);
        }
    }
}

fn projected_natural_occupations(
    input: &ActiveSpaceInput,
    backend: Backend,
) -> Result<Array1<f64>> {
    if let Some(occ) = &input.natural_occupations {
        return Ok(occ.clone());
    }
    let Some(pa) = &input.density_alpha else {
        return Ok(input.reference_occupations.clone());
    };
    let Some(pb) = &input.density_beta else {
        return Ok(input.reference_occupations.clone());
    };

    let no = natural_orbitals_from_density(pa, pb, &input.overlap, backend)?;
    let linalg = LinAlg::new(backend)?;
    let s_cno = linalg.matmul(&input.overlap, &no.coefficients);
    let c_mo_t = input.mo_coefficients.t().to_owned();
    let overlaps = linalg.matmul(&c_mo_t, &s_cno);
    let mut projected = Array1::<f64>::zeros(input.orbital_energies_ev.len());
    for p in 0..projected.len() {
        let mut occ = 0.0;
        let mut norm = 0.0;
        for k in 0..no.occupations.len() {
            let w = overlaps[(p, k)] * overlaps[(p, k)];
            occ += w * no.occupations[k];
            norm += w;
        }
        projected[p] = if norm > 1.0e-12 {
            occ / norm
        } else {
            input.reference_occupations[p]
        };
    }
    Ok(projected)
}

fn apply_occupation_scores(
    occupations: &Array1<f64>,
    options: &ActiveSpaceOptions,
    scores: &mut [OrbitalScore],
    candidates: &mut BTreeSet<usize>,
) {
    for p in 0..occupations.len() {
        let occ = occupations[p].clamp(0.0, 2.0);
        let raw = (-((occ - 1.0) * (occ - 1.0))
            / (2.0 * options.occupation_sigma * options.occupation_sigma))
            .exp();
        scores[p].occupation_score = raw;
        scores[p].total += options.weight_occupation * raw;
        if occ > options.occupation_threshold && occ < 2.0 - options.occupation_threshold {
            candidates.insert(p);
            scores[p].mandatory = true;
        }
    }
}

fn has_ao_targets(input: &ActiveSpaceInput, options: &ActiveSpaceOptions) -> bool {
    !options.target_aos.is_empty()
        || (!options.target_atoms.is_empty() && input.ao_to_atom.is_some())
        || (!options.target_shells.is_empty() && input.ao_shells.is_some())
}

fn apply_ao_projection_scores(
    input: &ActiveSpaceInput,
    options: &ActiveSpaceOptions,
    scores: &mut [OrbitalScore],
    candidates: &mut BTreeSet<usize>,
) -> Result<()> {
    let target_aos = collect_target_aos(input, options)?;
    if target_aos.is_empty() {
        return Ok(());
    }
    let target: HashSet<usize> = target_aos.into_iter().collect();
    let n_ao = input.mo_coefficients.nrows();
    for p in 0..input.mo_coefficients.ncols() {
        let mut w = 0.0;
        for &mu in &target {
            for nu in 0..n_ao {
                w += input.mo_coefficients[(mu, p)]
                    * input.overlap[(mu, nu)]
                    * input.mo_coefficients[(nu, p)];
            }
        }
        let raw = w.abs();
        scores[p].ao_score = raw;
        scores[p].total += options.weight_ao * raw;
        if raw > options.ao_projection_threshold {
            candidates.insert(p);
            scores[p].mandatory = true;
        }
    }
    Ok(())
}

fn collect_target_aos(
    input: &ActiveSpaceInput,
    options: &ActiveSpaceOptions,
) -> Result<Vec<usize>> {
    let n_ao = input.mo_coefficients.nrows();
    let mut out = BTreeSet::<usize>::new();
    for &ao in &options.target_aos {
        ensure!(ao < n_ao, "target AO index out of range");
        out.insert(ao);
    }
    if let Some(ao_to_atom) = &input.ao_to_atom {
        let atoms: HashSet<usize> = options.target_atoms.iter().copied().collect();
        for (ao, &atom) in ao_to_atom.iter().take(n_ao).enumerate() {
            if atoms.contains(&atom) {
                out.insert(ao);
            }
        }
    }
    if let Some(shells) = &input.ao_shells {
        let target_shells: HashSet<ShellType> = options.target_shells.iter().copied().collect();
        for (ao, &shell) in shells.iter().take(n_ao).enumerate() {
            if target_shells.contains(&shell) {
                out.insert(ao);
            }
        }
    }
    Ok(out.into_iter().collect())
}

fn apply_excitation_scores(
    input: &ActiveSpaceInput,
    options: &ActiveSpaceOptions,
    scores: &mut [OrbitalScore],
    candidates: &mut BTreeSet<usize>,
) -> Result<()> {
    if let Some(weights) = &input.excitation_weights {
        for p in 0..weights.len() {
            let raw = weights[p].max(0.0);
            scores[p].excitation_score += raw;
            scores[p].total += options.weight_excitation * raw;
            if raw > options.excitation_threshold {
                candidates.insert(p);
                scores[p].mandatory = true;
            }
        }
    }
    let n_orb = input.orbital_energies_ev.len();
    for &(i, a, amplitude) in &input.excitation_pairs {
        ensure!(i < n_orb && a < n_orb, "excitation pair index out of range");
        let raw = amplitude * amplitude;
        for p in [i, a] {
            scores[p].excitation_score += raw;
            scores[p].total += options.weight_excitation * raw;
            if raw > options.excitation_threshold {
                candidates.insert(p);
                scores[p].mandatory = true;
            }
        }
    }
    Ok(())
}

fn apply_spin_scores(
    input: &ActiveSpaceInput,
    options: &ActiveSpaceOptions,
    scores: &mut [OrbitalScore],
    candidates: &mut BTreeSet<usize>,
) -> Result<()> {
    let Some(pa) = &input.density_alpha else {
        return Ok(());
    };
    let Some(pb) = &input.density_beta else {
        return Ok(());
    };
    let dspin = pa - pb;
    let linalg = LinAlg::new(options.backend)?;
    let sd = linalg.matmul(&input.overlap, &dspin);
    let sds = linalg.matmul(&sd, &input.overlap);
    for p in 0..input.mo_coefficients.ncols() {
        let c = input.mo_coefficients.column(p);
        let sc = sds.dot(&c);
        let raw = c.dot(&sc).abs();
        scores[p].spin_score = raw;
        scores[p].total += options.weight_spin * raw;
        if raw > options.spin_threshold
            || spin_occupation_is_singly_open(input.reference_occupations[p])
        {
            candidates.insert(p);
            scores[p].mandatory = true;
        }
    }
    Ok(())
}

fn spin_occupation_is_singly_open(occ: f64) -> bool {
    occ > 0.5 && occ < 1.5
}

fn complete_bonding_partners(
    input: &ActiveSpaceInput,
    options: &ActiveSpaceOptions,
    scores: &mut [OrbitalScore],
    candidates: &mut BTreeSet<usize>,
) -> Result<()> {
    let original: Vec<usize> = candidates.iter().copied().collect();
    for p in original {
        if let Some((partner, strength)) = best_partner(input, p)? {
            if strength >= options.bond_partner_threshold {
                candidates.insert(partner);
                scores[partner].bond_score = scores[partner].bond_score.max(strength);
                scores[partner].total += options.weight_bond * strength;
                if scores[p].mandatory {
                    scores[partner].mandatory = true;
                }
            }
        }
    }
    Ok(())
}

fn best_partner(input: &ActiveSpaceInput, p: usize) -> Result<Option<(usize, f64)>> {
    let occ_p = input.reference_occupations[p];
    let wants_virtual = occ_p > 1.0;
    let mut best = None;
    for q in 0..input.reference_occupations.len() {
        if q == p {
            continue;
        }
        let occ_q = input.reference_occupations[q];
        if wants_virtual && occ_q > 1.0 {
            continue;
        }
        if !wants_virtual && occ_q < 1.0 {
            continue;
        }
        let strength = orbital_ao_overlap_magnitude(input, p, q)?
            / (1.0 + (input.orbital_energies_ev[p] - input.orbital_energies_ev[q]).abs());
        if best.map_or(true, |(_, current)| strength > current) {
            best = Some((q, strength));
        }
    }
    Ok(best)
}

fn orbital_ao_overlap_magnitude(input: &ActiveSpaceInput, p: usize, q: usize) -> Result<f64> {
    let n_ao = input.mo_coefficients.nrows();
    let mut value = 0.0;
    if let Some(ao_to_atom) = &input.ao_to_atom {
        let mut atoms = BTreeSet::new();
        for mu in 0..n_ao {
            let cp = input.mo_coefficients[(mu, p)].abs();
            let cq = input.mo_coefficients[(mu, q)].abs();
            if cp > 0.10 || cq > 0.10 {
                atoms.insert(ao_to_atom[mu]);
            }
        }
        for mu in 0..n_ao {
            if atoms.contains(&ao_to_atom[mu]) {
                value += (input.mo_coefficients[(mu, p)] * input.mo_coefficients[(mu, q)]).abs();
            }
        }
    } else {
        for mu in 0..n_ao {
            value += (input.mo_coefficients[(mu, p)] * input.mo_coefficients[(mu, q)]).abs();
        }
    }
    Ok(value)
}

fn seed_frontier_minimum(
    n_orb: usize,
    homo: Option<usize>,
    lumo: Option<usize>,
    min_orbitals: usize,
    candidates: &mut BTreeSet<usize>,
) {
    if n_orb == 0 {
        return;
    }
    if let Some(h) = homo {
        candidates.insert(h);
    }
    if let Some(l) = lumo {
        candidates.insert(l);
    }
    let center = homo.or(lumo).unwrap_or(n_orb / 2);
    let mut radius = 1;
    while candidates.len() < min_orbitals.min(n_orb) {
        if center >= radius {
            candidates.insert(center - radius);
        }
        if center + radius < n_orb {
            candidates.insert(center + radius);
        }
        radius += 1;
    }
}

fn prune_candidates(
    input: &ActiveSpaceInput,
    options: &ActiveSpaceOptions,
    scores: &[OrbitalScore],
    candidates: &BTreeSet<usize>,
    homo: Option<usize>,
    lumo: Option<usize>,
) -> Vec<usize> {
    let mut candidate_set = candidates.clone();
    seed_frontier_minimum(
        input.orbital_energies_ev.len(),
        homo,
        lumo,
        options.min_orbitals,
        &mut candidate_set,
    );
    let mut chosen: Vec<usize> = candidate_set.iter().copied().collect();

    chosen.sort_by(|&a, &b| compare_candidates(a, b, scores, input, homo, lumo));
    let mut active = Vec::new();
    for &p in &chosen {
        if scores[p].mandatory && !active.contains(&p) {
            active.push(p);
        }
    }
    for &p in &chosen {
        if active.len() >= options.max_orbitals {
            break;
        }
        if !active.contains(&p) {
            active.push(p);
        }
    }
    active.sort_unstable();
    active
}

fn compare_candidates(
    a: usize,
    b: usize,
    scores: &[OrbitalScore],
    input: &ActiveSpaceInput,
    homo: Option<usize>,
    lumo: Option<usize>,
) -> std::cmp::Ordering {
    let score_cmp = scores[b]
        .total
        .partial_cmp(&scores[a].total)
        .unwrap_or(std::cmp::Ordering::Equal);
    if score_cmp != std::cmp::Ordering::Equal {
        return score_cmp;
    }
    let center = match (homo, lumo) {
        (Some(h), Some(l)) => 0.5 * (input.orbital_energies_ev[h] + input.orbital_energies_ev[l]),
        (Some(h), None) => input.orbital_energies_ev[h],
        (None, Some(l)) => input.orbital_energies_ev[l],
        _ => 0.0,
    };
    let da = (input.orbital_energies_ev[a] - center).abs();
    let db = (input.orbital_energies_ev[b] - center).abs();
    da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
}

fn choose_active_electrons(
    active: &[usize],
    input: &ActiveSpaceInput,
    options: &ActiveSpaceOptions,
) -> Result<(usize, usize, usize)> {
    ensure!(!active.is_empty(), "active orbital selection is empty");
    let n_e = active
        .iter()
        .map(|&p| input.reference_occupations[p])
        .sum::<f64>()
        .round() as isize;
    let spin_delta = (2.0 * options.ms).round() as isize;
    if (n_e + spin_delta) % 2 != 0 {
        bail!("active electron count is inconsistent with requested spin projection");
    }
    let n_alpha = (n_e + spin_delta) / 2;
    let n_beta = n_e - n_alpha;
    ensure!(n_e >= 0, "negative active electron count");
    ensure!(n_alpha >= 0 && n_beta >= 0, "invalid active spin sector");
    ensure!(
        n_alpha as usize <= active.len() && n_beta as usize <= active.len(),
        "active spin sector has too many electrons for selected orbitals"
    );
    Ok((n_e as usize, n_alpha as usize, n_beta as usize))
}

fn mark_selected(scores: &mut [OrbitalScore], active: &[usize]) {
    let selected: HashSet<usize> = active.iter().copied().collect();
    for score in scores {
        score.selected = selected.contains(&score.orbital_index);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn simple_input() -> ActiveSpaceInput {
        ActiveSpaceInput {
            mo_coefficients: Array2::eye(6),
            overlap: Array2::eye(6),
            orbital_energies_ev: array![-12.0, -8.0, -1.0, 0.5, 4.0, 8.0],
            reference_occupations: array![2.0, 2.0, 2.0, 0.0, 0.0, 0.0],
            density_alpha: None,
            density_beta: None,
            natural_occupations: Some(array![2.0, 1.98, 1.15, 0.85, 0.02, 0.0]),
            excitation_weights: Some(array![0.0, 0.0, 0.25, 0.25, 0.01, 0.0]),
            excitation_pairs: vec![(2, 3, 0.6)],
            ao_to_atom: Some(vec![0, 0, 1, 1, 2, 2]),
            ao_shells: None,
        }
    }

    #[test]
    fn hybrid_selector_keeps_fractional_and_frontier_orbitals() -> Result<()> {
        let input = simple_input();
        let selection = select_active_space(
            &input,
            &ActiveSpaceOptions {
                max_orbitals: 4,
                target_atoms: vec![1],
                ..ActiveSpaceOptions::default()
            },
        )?;
        assert!(selection.orbitals.contains(&2));
        assert!(selection.orbitals.contains(&3));
        assert_eq!(selection.n_active_electrons, 2);
        assert_eq!(selection.n_alpha, 1);
        assert_eq!(selection.n_beta, 1);
        Ok(())
    }

    #[test]
    fn nonorthogonal_natural_orbitals_are_s_orthonormal() -> Result<()> {
        let s = array![[1.0, 0.1], [0.1, 1.0]];
        let pa = array![[0.8, 0.0], [0.0, 0.2]];
        let pb = array![[0.7, 0.0], [0.0, 0.1]];
        let no = natural_orbitals_from_density(&pa, &pb, &s, Backend::Pure)?;
        let metric = no.coefficients.t().dot(&s.dot(&no.coefficients));
        for i in 0..2 {
            for j in 0..2 {
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((metric[(i, j)] - target).abs() < 1.0e-8);
            }
        }
        Ok(())
    }

    #[test]
    fn rpa_weighted_selector_placeholder_returns_unavailable_error() {
        let input = simple_input();
        let err = select_active_space(
            &input,
            &ActiveSpaceOptions {
                mode: ActiveSpaceMode::RPAWeighted,
                ..ActiveSpaceOptions::default()
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("not available yet"));
    }
}
