use anyhow::{bail, Result};
use ndarray::Array2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AoAngularKind {
    S,
    Px,
    Py,
    Pz,
    Other,
}

impl AoAngularKind {
    fn orientation(self) -> Option<[f64; 3]> {
        match self {
            AoAngularKind::Px => Some([1.0, 0.0, 0.0]),
            AoAngularKind::Py => Some([0.0, 1.0, 0.0]),
            AoAngularKind::Pz => Some([0.0, 0.0, 1.0]),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LocalizedOrbitalAnalysisOptions {
    pub q_atom: f64,
    pub q_bond: f64,
    pub q_min: f64,
    pub q_multi: f64,
    pub delocalized_ipr: f64,
    pub core_energy_threshold: f64,
    pub population_print_threshold: f64,
}

impl Default for LocalizedOrbitalAnalysisOptions {
    fn default() -> Self {
        Self {
            q_atom: 0.80,
            q_bond: 0.85,
            q_min: 0.20,
            q_multi: 0.85,
            delocalized_ipr: 3.0,
            core_energy_threshold: -1.0,
            population_print_threshold: 0.05,
        }
    }
}

pub struct LocalizedOrbitalAnalysisInput<'a> {
    pub coefficients: &'a Array2<f64>,
    pub orbital_populations: &'a [Vec<f64>],
    pub occupations: &'a [f64],
    pub atom_labels: &'a [String],
    pub atom_coords_bohr: Option<&'a [[f64; 3]]>,
    pub ao_to_atom: &'a [usize],
    pub ao_kinds: Option<&'a [AoAngularKind]>,
    pub localization_rotation: Option<&'a Array2<f64>>,
    pub canonical_energies: Option<&'a [f64]>,
}

#[derive(Debug, Clone)]
pub struct LocalizedOrbitalAnalysis {
    pub orbitals: Vec<LocalizedOrbitalInfo>,
    pub bond_indicators: Vec<Vec<f64>>,
}

impl LocalizedOrbitalAnalysis {
    pub fn format_table(&self, title: &str) -> String {
        let mut out = String::new();
        out.push('\n');
        out.push_str(title);
        out.push('\n');
        out.push_str("IPR     = inverse participation ratio, the effective number of atoms carrying the localized orbital.\n");
        out.push_str("eps_loc = localized orbital energy estimate in Hartree, computed as the diagonal expectation value in the localized occupied space.\n");
        out.push('\n');
        out.push_str(&format!(
            "{:<4} {:<16} {:<18} {:<22} {:>7} {:>12}\n",
            "i", "type", "atoms", "populations", "IPR", "eps_loc"
        ));
        for orb in &self.orbitals {
            let eps = orb
                .localized_energy
                .map(|e| format!("{e:>12.6}"))
                .unwrap_or_else(|| format!("{:>12}", "-"));
            out.push_str(&format!(
                "{:<4} {:<16} {:<18} {:<22} {:>7.3} {}\n",
                orb.index + 1,
                orb.kind_label,
                orb.atom_label,
                orb.population_label,
                orb.ipr,
                eps
            ));
        }
        out
    }
}

#[derive(Debug, Clone)]
pub struct LocalizedOrbitalInfo {
    pub index: usize,
    pub kind: LocalizedOrbitalKind,
    pub kind_label: String,
    pub atom_indices: Vec<usize>,
    pub atom_label: String,
    pub populations: Vec<(usize, f64)>,
    pub population_label: String,
    pub electron_populations: Vec<(usize, f64)>,
    pub ipr: f64,
    pub occupation: f64,
    pub localized_energy: Option<f64>,
    pub center_bohr: Option<[f64; 3]>,
    pub spread_bohr2: Option<f64>,
    pub sigma_pi: Option<SigmaPiCharacter>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalizedOrbitalKind {
    Core,
    LonePair,
    Atomic,
    Bond,
    MultiCenter,
    Delocalized,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SigmaPiCharacter {
    Sigma,
    Pi,
}

pub fn analyze_localized_orbitals(
    input: LocalizedOrbitalAnalysisInput<'_>,
    options: LocalizedOrbitalAnalysisOptions,
) -> Result<LocalizedOrbitalAnalysis> {
    validate_input(&input)?;

    let norb = input.coefficients.ncols();
    let natoms = input.atom_labels.len();
    let localized_energies =
        localized_energies(input.localization_rotation, input.canonical_energies, norb)?;

    let mut orbitals = Vec::with_capacity(norb);
    for i in 0..norb {
        let pops = &input.orbital_populations[i];
        let mut sorted = pops
            .iter()
            .enumerate()
            .map(|(at, &q)| (at, q))
            .collect::<Vec<_>>();
        sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let ipr = inverse_participation_ratio(pops);
        let eps = localized_energies.as_ref().map(|x| x[i]);
        let sigma_pi = classify_sigma_pi(i, &sorted, &input, &options);
        let (kind, atom_indices) = classify_orbital(&sorted, ipr, eps, sigma_pi, &options);
        let kind_label = kind_label(kind, &atom_indices, sigma_pi, input.atom_labels);
        let populations = printable_populations(&sorted, &atom_indices, &options);
        let electron_populations = populations
            .iter()
            .map(|&(at, q)| (at, q * input.occupations[i]))
            .collect::<Vec<_>>();
        let atom_label = atom_indices
            .iter()
            .map(|&at| atom_tag(input.atom_labels, at))
            .collect::<Vec<_>>()
            .join("-");
        let population_label = populations
            .iter()
            .map(|(_, q)| format!("{q:.3}"))
            .collect::<Vec<_>>()
            .join(" ");
        let center_bohr = input
            .atom_coords_bohr
            .map(|coords| population_center(pops, coords));
        let spread_bohr2 = input
            .atom_coords_bohr
            .zip(center_bohr)
            .map(|(coords, center)| population_spread(pops, coords, center));

        orbitals.push(LocalizedOrbitalInfo {
            index: i,
            kind,
            kind_label,
            atom_indices,
            atom_label,
            populations,
            population_label,
            electron_populations,
            ipr,
            occupation: input.occupations[i],
            localized_energy: eps,
            center_bohr,
            spread_bohr2,
            sigma_pi,
        });
    }

    let mut bond_indicators = vec![vec![0.0; natoms]; natoms];
    for i in 0..norb {
        let pops = &input.orbital_populations[i];
        for a in 0..natoms {
            for b in (a + 1)..natoms {
                let val = input.occupations[i] * pops[a] * pops[b];
                bond_indicators[a][b] += val;
                bond_indicators[b][a] += val;
            }
        }
    }

    Ok(LocalizedOrbitalAnalysis {
        orbitals,
        bond_indicators,
    })
}

fn validate_input(input: &LocalizedOrbitalAnalysisInput<'_>) -> Result<()> {
    let (nbf, norb) = input.coefficients.dim();
    if input.orbital_populations.len() != norb {
        bail!(
            "orbital population count mismatch: got {}, expected {}",
            input.orbital_populations.len(),
            norb
        );
    }
    if input.occupations.len() != norb {
        bail!(
            "occupation count mismatch: got {}, expected {}",
            input.occupations.len(),
            norb
        );
    }
    if input.ao_to_atom.len() < nbf {
        bail!("ao_to_atom mapping too short");
    }
    if let Some(ao_kinds) = input.ao_kinds {
        if ao_kinds.len() < nbf {
            bail!("AO angular kind mapping too short");
        }
    }
    if let Some(coords) = input.atom_coords_bohr {
        if coords.len() != input.atom_labels.len() {
            bail!("atom coordinate count must match atom labels");
        }
    }
    for pop in input.orbital_populations {
        if pop.len() != input.atom_labels.len() {
            bail!("orbital population vector length must match atom labels");
        }
    }
    Ok(())
}

fn localized_energies(
    rotation: Option<&Array2<f64>>,
    canonical_energies: Option<&[f64]>,
    norb: usize,
) -> Result<Option<Vec<f64>>> {
    let (Some(u), Some(eps)) = (rotation, canonical_energies) else {
        return Ok(None);
    };
    if u.dim() != (norb, norb) {
        bail!("localization rotation must be norb x norb");
    }
    if eps.len() != norb {
        bail!(
            "canonical energy count mismatch: got {}, expected {}",
            eps.len(),
            norb
        );
    }
    let mut out = vec![0.0; norb];
    for i in 0..norb {
        let mut eps_i = 0.0;
        for k in 0..norb {
            eps_i += eps[k] * u[(k, i)] * u[(k, i)];
        }
        out[i] = eps_i;
    }
    Ok(Some(out))
}

fn inverse_participation_ratio(pops: &[f64]) -> f64 {
    let sumsq = pops.iter().map(|q| q * q).sum::<f64>();
    if sumsq > 0.0 {
        1.0 / sumsq
    } else {
        f64::INFINITY
    }
}

fn classify_orbital(
    sorted: &[(usize, f64)],
    ipr: f64,
    eps: Option<f64>,
    sigma_pi: Option<SigmaPiCharacter>,
    options: &LocalizedOrbitalAnalysisOptions,
) -> (LocalizedOrbitalKind, Vec<usize>) {
    if sorted.is_empty() {
        return (LocalizedOrbitalKind::Unknown, Vec::new());
    }
    let (a1, q1) = sorted[0];
    let q2 = sorted.get(1).map(|x| x.1).unwrap_or(0.0);
    let q3 = sorted.get(2).map(|x| x.1).unwrap_or(0.0);

    if q1 > options.q_atom {
        let kind = if eps.is_some_and(|e| e < options.core_energy_threshold) {
            LocalizedOrbitalKind::Core
        } else {
            LocalizedOrbitalKind::LonePair
        };
        return (kind, vec![a1]);
    }

    if sorted.len() >= 2 && q1 + q2 > options.q_bond && q1 > options.q_min && q2 > options.q_min {
        return (LocalizedOrbitalKind::Bond, vec![sorted[0].0, sorted[1].0]);
    }

    if sorted.len() >= 3 && q1 + q2 + q3 > options.q_multi {
        return (
            LocalizedOrbitalKind::MultiCenter,
            vec![sorted[0].0, sorted[1].0, sorted[2].0],
        );
    }

    if ipr > options.delocalized_ipr {
        let atoms = sorted
            .iter()
            .filter_map(|&(at, q)| {
                if q >= options.population_print_threshold {
                    Some(at)
                } else {
                    None
                }
            })
            .collect::<Vec<_>>();
        return (LocalizedOrbitalKind::Delocalized, atoms);
    }

    if sigma_pi.is_some() && sorted.len() >= 2 {
        return (LocalizedOrbitalKind::Bond, vec![sorted[0].0, sorted[1].0]);
    }

    (LocalizedOrbitalKind::Atomic, vec![a1])
}

fn classify_sigma_pi(
    orbital: usize,
    sorted: &[(usize, f64)],
    input: &LocalizedOrbitalAnalysisInput<'_>,
    options: &LocalizedOrbitalAnalysisOptions,
) -> Option<SigmaPiCharacter> {
    if sorted.len() < 2 || sorted[0].1 < options.q_min || sorted[1].1 < options.q_min {
        return None;
    }
    let coords = input.atom_coords_bohr?;
    let ao_kinds = input.ao_kinds?;
    let a = sorted[0].0;
    let b = sorted[1].0;
    let axis = unit_vector(coords[a], coords[b])?;
    let mut parallel = 0.0;
    let mut perpendicular = 0.0;

    for mu in 0..input.coefficients.nrows() {
        let at = input.ao_to_atom[mu];
        if at != a && at != b {
            continue;
        }
        let Some(u) = ao_kinds[mu].orientation() else {
            continue;
        };
        let c2 = input.coefficients[(mu, orbital)] * input.coefficients[(mu, orbital)];
        let dot = u[0] * axis[0] + u[1] * axis[1] + u[2] * axis[2];
        let para = c2 * dot * dot;
        parallel += para;
        perpendicular += c2 - para;
    }

    if parallel + perpendicular < 1.0e-12 {
        return None;
    }
    if parallel >= perpendicular {
        Some(SigmaPiCharacter::Sigma)
    } else {
        Some(SigmaPiCharacter::Pi)
    }
}

fn kind_label(
    kind: LocalizedOrbitalKind,
    atoms: &[usize],
    sigma_pi: Option<SigmaPiCharacter>,
    atom_labels: &[String],
) -> String {
    match kind {
        LocalizedOrbitalKind::Core => format!("{} core", atom_symbol(atom_labels, atoms[0])),
        LocalizedOrbitalKind::LonePair => {
            format!("{} lonepair", atom_symbol(atom_labels, atoms[0]))
        }
        LocalizedOrbitalKind::Atomic => format!("{} atomic", atom_symbol(atom_labels, atoms[0])),
        LocalizedOrbitalKind::Bond => {
            let bond = atoms
                .iter()
                .map(|&at| atom_symbol(atom_labels, at))
                .collect::<Vec<_>>()
                .join("-");
            match sigma_pi {
                Some(SigmaPiCharacter::Sigma) => format!("{bond} sigma"),
                Some(SigmaPiCharacter::Pi) => format!("{bond} pi"),
                None => format!("{bond} bond"),
            }
        }
        LocalizedOrbitalKind::MultiCenter => multicenter_label(atoms, sigma_pi, atom_labels),
        LocalizedOrbitalKind::Delocalized => delocalized_label(atoms, sigma_pi, atom_labels),
        LocalizedOrbitalKind::Unknown => "unknown".to_string(),
    }
}

fn multicenter_label(
    atoms: &[usize],
    sigma_pi: Option<SigmaPiCharacter>,
    atom_labels: &[String],
) -> String {
    let site = if atoms.len() >= 2 {
        atoms
            .iter()
            .map(|&at| atom_symbol(atom_labels, at))
            .collect::<Vec<_>>()
            .join("-")
    } else {
        "multicenter".to_string()
    };
    match sigma_pi {
        Some(SigmaPiCharacter::Sigma) => format!("{site} sigma"),
        Some(SigmaPiCharacter::Pi) => format!("{site} pi"),
        None => "multicenter".to_string(),
    }
}

fn delocalized_label(
    atoms: &[usize],
    sigma_pi: Option<SigmaPiCharacter>,
    atom_labels: &[String],
) -> String {
    let site = if atoms.len() >= 2 {
        atoms
            .iter()
            .take(4)
            .map(|&at| atom_symbol(atom_labels, at))
            .collect::<Vec<_>>()
            .join("-")
    } else {
        "delocalized".to_string()
    };
    match sigma_pi {
        Some(SigmaPiCharacter::Sigma) => format!("{site} sigma"),
        Some(SigmaPiCharacter::Pi) => format!("{site} pi"),
        None => "delocalized".to_string(),
    }
}

fn printable_populations(
    sorted: &[(usize, f64)],
    atom_indices: &[usize],
    options: &LocalizedOrbitalAnalysisOptions,
) -> Vec<(usize, f64)> {
    let mut out = Vec::new();
    for &at in atom_indices {
        if let Some(&(_, q)) = sorted.iter().find(|&&(idx, _)| idx == at) {
            out.push((at, q));
        }
    }
    if out.is_empty() {
        for &(at, q) in sorted {
            if q >= options.population_print_threshold {
                out.push((at, q));
            }
        }
    }
    out
}

fn atom_symbol(atom_labels: &[String], at: usize) -> String {
    atom_labels
        .get(at)
        .cloned()
        .unwrap_or_else(|| format!("A{}", at + 1))
}

fn atom_tag(atom_labels: &[String], at: usize) -> String {
    format!("{}{}", atom_symbol(atom_labels, at), at + 1)
}

fn population_center(pops: &[f64], coords: &[[f64; 3]]) -> [f64; 3] {
    let mut center = [0.0; 3];
    let norm = pops.iter().sum::<f64>();
    if norm.abs() < 1.0e-14 {
        return center;
    }
    for (q, r) in pops.iter().zip(coords.iter()) {
        center[0] += q * r[0];
        center[1] += q * r[1];
        center[2] += q * r[2];
    }
    center[0] /= norm;
    center[1] /= norm;
    center[2] /= norm;
    center
}

fn population_spread(pops: &[f64], coords: &[[f64; 3]], center: [f64; 3]) -> f64 {
    let norm = pops.iter().sum::<f64>();
    if norm.abs() < 1.0e-14 {
        return 0.0;
    }
    let mut spread = 0.0;
    for (q, r) in pops.iter().zip(coords.iter()) {
        let dx = r[0] - center[0];
        let dy = r[1] - center[1];
        let dz = r[2] - center[2];
        spread += q * (dx * dx + dy * dy + dz * dz);
    }
    spread / norm
}

fn unit_vector(a: [f64; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let dz = b[2] - a[2];
    let r = (dx * dx + dy * dy + dz * dz).sqrt();
    if r < 1.0e-14 {
        None
    } else {
        Some([dx / r, dy / r, dz / r])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn localized_analysis_classifies_bond_and_builds_table() -> Result<()> {
        let mut c = Array2::<f64>::zeros((2, 1));
        c[(0, 0)] = 0.7;
        c[(1, 0)] = 0.7;
        let pops = vec![vec![0.51, 0.49]];
        let occ = vec![2.0];
        let atom_labels = vec!["N".to_string(), "O".to_string()];
        let coords = vec![[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]];
        let ao_to_atom = vec![0, 1];
        let analysis = analyze_localized_orbitals(
            LocalizedOrbitalAnalysisInput {
                coefficients: &c,
                orbital_populations: &pops,
                occupations: &occ,
                atom_labels: &atom_labels,
                atom_coords_bohr: Some(&coords),
                ao_to_atom: &ao_to_atom,
                ao_kinds: None,
                localization_rotation: None,
                canonical_energies: None,
            },
            LocalizedOrbitalAnalysisOptions::default(),
        )?;

        assert_eq!(analysis.orbitals[0].kind, LocalizedOrbitalKind::Bond);
        assert_eq!(analysis.orbitals[0].kind_label, "N-O bond");
        assert!(analysis.bond_indicators[0][1] > 0.49);
        assert!(analysis
            .format_table("Pipek-Mezey localized occupied orbitals:")
            .contains("N-O bond"));
        Ok(())
    }
}
