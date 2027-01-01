//! Counterpoise-corrected interaction energies (Boys-Bernardi).
//!
//! For N fragments the job runs 2N+1 calculations with one method: the
//! complex, every fragment in the complex basis (the other fragments' atoms
//! as ghost atoms, `Gh(O)`, `crate::utils::ghost_atoms`) and every fragment in
//! its own basis. For every energy that all of them report,
//!
//! ```text
//! dE(uncorrected) = E(complex) - sum_k E_k(own basis)
//! dE(CP)          = E(complex) - sum_k E_k(complex basis)
//! BSSE            = dE(uncorrected) - dE(CP)
//! ```
//!
//! Each fragment keeps the geometry it has in the complex (no deformation
//! energy). [`plan`] builds the calculations from an xyz geometry, [`run`]
//! evaluates them through a closure and combines the energies: the closure is
//! the caller's single-point path, so the workflow is independent of method,
//! as [`super::emission_driver`] is.

use std::time::Instant;

use anyhow::{bail, Context, Result};

use crate::utils::ghost_atoms::{ghost_element, ghost_label};

const HARTREE_TO_KCAL_PER_MOL: f64 = 627.509_474_063_1;

/// The fragments of a counterpoise job and their charges and multiplicities.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CounterpoiseRequest {
    /// Zero-based atom indices of each fragment, in input order.
    pub fragments: Vec<Vec<usize>>,
    pub charges: Option<Vec<isize>>,
    pub multiplicities: Option<Vec<usize>>,
}

/// Parses `[1-3] [4-6]` (1-based atom indices; commas, spaces and `a-b`
/// ranges inside each bracket) into zero-based fragments.
pub fn parse_fragments(text: &str) -> Result<Vec<Vec<usize>>> {
    let mut fragments = Vec::new();
    let mut rest = text.trim();
    while !rest.is_empty() {
        let body = rest
            .strip_prefix('[')
            .with_context(|| format!("counterpoise fragments must be bracketed atom lists, `[1-3] [4-6]`, not `{text}`"))?;
        let close = body
            .find(']')
            .with_context(|| format!("unclosed `[` in counterpoise fragments `{text}`"))?;
        let mut atoms = Vec::new();
        for item in body[..close].split(|c: char| c == ',' || c.is_whitespace()).filter(|item| !item.is_empty()) {
            let (first, last) = match item.split_once('-') {
                Some((first, last)) => (first, last),
                None => (item, item),
            };
            let parse = |value: &str| -> Result<usize> {
                let index: usize = value
                    .trim()
                    .parse()
                    .with_context(|| format!("invalid atom index `{value}` in counterpoise fragments `{text}`"))?;
                if index == 0 {
                    bail!("counterpoise atom indices start at 1 (`{text}`)");
                }
                Ok(index - 1)
            };
            let (first, last) = (parse(first)?, parse(last)?);
            if last < first {
                bail!("descending range `{item}` in counterpoise fragments `{text}`");
            }
            atoms.extend(first..=last);
        }
        if atoms.is_empty() {
            bail!("empty fragment `[]` in counterpoise fragments `{text}`");
        }
        fragments.push(atoms);
        rest = body[close + 1..].trim_start_matches([',', ';']).trim();
    }
    if fragments.len() < 2 {
        bail!("a counterpoise correction needs at least two fragments, e.g. `fragments = [1-3] [4-6]`");
    }
    let mut seen = std::collections::BTreeSet::new();
    for atom in fragments.iter().flatten() {
        if !seen.insert(*atom) {
            bail!("atom {} is in more than one counterpoise fragment", atom + 1);
        }
    }
    Ok(fragments)
}

/// Parses a whitespace- or comma-separated list of integers (`0 0`, `1, 2`).
pub fn parse_integer_list<T: std::str::FromStr>(text: &str, what: &str) -> Result<Vec<T>> {
    text.split(|c: char| c == ',' || c.is_whitespace())
        .filter(|item| !item.is_empty())
        .map(|item| item.parse::<T>().map_err(|_| anyhow::anyhow!("invalid counterpoise {what} `{item}` in `{text}`")))
        .collect()
}

struct Atom {
    label: String,
    element: String,
    coordinates: String,
}

/// One calculation of the job.
#[derive(Debug, Clone)]
pub struct CounterpoiseCalculation {
    pub title: String,
    /// Atoms of the complex in this calculation, in input order (ghosts included).
    pub atoms: Vec<usize>,
    /// Those of them that are ghost atoms.
    pub ghosts: Vec<usize>,
    pub charge: isize,
    pub multiplicity: usize,
    /// A fragment in its own basis: per-atom basis lists must be cut to `atoms`.
    pub own_basis: bool,
    /// Its xyz geometry, ghost atoms written `Gh(X)`.
    pub xyz: String,
}

/// The validated fragments and the 2N+1 calculations: the complex, each
/// fragment in the complex basis, each fragment in its own basis.
pub struct CounterpoisePlan {
    atoms: Vec<Atom>,
    pub fragments: Vec<Vec<usize>>,
    pub charges: Vec<isize>,
    pub multiplicities: Vec<usize>,
    pub calculations: Vec<CounterpoiseCalculation>,
}

/// The calculations of `request` for the complex in `xyz` (charge and
/// multiplicity of the complex given).
pub fn plan(request: &CounterpoiseRequest, xyz: &str, charge: isize, multiplicity: usize) -> Result<CounterpoisePlan> {
    let atoms = parse_atoms(xyz)?;
    let natoms = atoms.len();
    let fragments = &request.fragments;
    for atom in fragments.iter().flatten() {
        if *atom >= natoms {
            bail!("counterpoise fragment atom {} does not exist: the geometry has {natoms} atoms", atom + 1);
        }
    }
    let covered: usize = fragments.iter().map(Vec::len).sum();
    if covered != natoms {
        let missing: Vec<String> = (0..natoms)
            .filter(|atom| !fragments.iter().flatten().any(|known| known == atom))
            .map(|atom| (atom + 1).to_string())
            .collect();
        bail!("every atom must belong to one counterpoise fragment; not assigned: {}", missing.join(", "));
    }
    let charges = match &request.charges {
        Some(charges) => {
            if charges.len() != fragments.len() {
                bail!("{} counterpoise charges for {} fragments", charges.len(), fragments.len());
            }
            if charges.iter().sum::<isize>() != charge {
                bail!(
                    "the counterpoise fragment charges add up to {}, but the complex has charge {charge}",
                    charges.iter().sum::<isize>()
                );
            }
            charges.clone()
        }
        None if charge != 0 => bail!("the complex has charge {charge}: give each fragment's charge, `@counterpoise charges = ...`"),
        None => vec![0; fragments.len()],
    };
    let multiplicities = match &request.multiplicities {
        Some(multiplicities) => {
            if multiplicities.len() != fragments.len() {
                bail!("{} counterpoise multiplicities for {} fragments", multiplicities.len(), fragments.len());
            }
            if multiplicities.contains(&0) {
                bail!("counterpoise multiplicities must be at least 1");
            }
            multiplicities.clone()
        }
        None if multiplicity != 1 => bail!(
            "the complex has multiplicity {multiplicity}: give each fragment's multiplicity, `@counterpoise multiplicities = ...`"
        ),
        None => vec![1; fragments.len()],
    };

    let mut calculations = vec![calculation(&atoms, "the complex".to_string(), (0..natoms).collect(), Vec::new(), charge, multiplicity, false)];
    for (k, fragment) in fragments.iter().enumerate() {
        let ghosts = (0..natoms).filter(|atom| !fragment.contains(atom)).collect();
        let title = format!("fragment {} in the complex basis", k + 1);
        calculations.push(calculation(&atoms, title, (0..natoms).collect(), ghosts, charges[k], multiplicities[k], false));
    }
    for (k, fragment) in fragments.iter().enumerate() {
        let mut own = fragment.clone();
        own.sort_unstable();
        let title = format!("fragment {} in its own basis", k + 1);
        calculations.push(calculation(&atoms, title, own, Vec::new(), charges[k], multiplicities[k], true));
    }
    Ok(CounterpoisePlan { atoms, fragments: fragments.clone(), charges, multiplicities, calculations })
}

fn calculation(
    atoms: &[Atom],
    title: String,
    members: Vec<usize>,
    ghosts: Vec<usize>,
    charge: isize,
    multiplicity: usize,
    own_basis: bool,
) -> CounterpoiseCalculation {
    use std::fmt::Write as _;
    let mut xyz = crate::utils::xyzparser::xyz_header(members.len(), &format!("counterpoise: {title}"));
    for &index in &members {
        let atom = &atoms[index];
        let label = if ghosts.contains(&index) { ghost_label(&atom.element) } else { atom.label.clone() };
        writeln!(xyz, "{label:<6} {}", atom.coordinates).unwrap();
    }
    CounterpoiseCalculation { title, atoms: members, ghosts, charge, multiplicity, own_basis, xyz }
}

/// The energies of every calculation, by label, in plan order.
#[derive(Debug, Clone)]
pub struct CounterpoiseResult {
    pub nfragments: usize,
    pub energies: Vec<Vec<(String, f64)>>,
    /// Wall time of each calculation, s.
    pub wall_times: Vec<f64>,
}

/// One method's counterpoise-corrected interaction energy (Eh).
#[derive(Debug, Clone, PartialEq)]
pub struct InteractionEnergy {
    pub label: String,
    pub complex: f64,
    pub uncorrected: f64,
    pub corrected: f64,
}

impl InteractionEnergy {
    pub fn bsse(&self) -> f64 {
        self.uncorrected - self.corrected
    }
}

impl CounterpoiseResult {
    fn lookup(&self, calculation: usize, label: &str) -> Option<f64> {
        self.energies[calculation].iter().find(|(known, _)| known == label).map(|(_, energy)| *energy)
    }

    /// The labels every calculation reported, in the complex's order.
    pub fn common_labels(&self) -> Vec<&str> {
        self.energies[0]
            .iter()
            .map(|(label, _)| label.as_str())
            .filter(|label| (1..self.energies.len()).all(|calculation| self.lookup(calculation, label).is_some()))
            .collect()
    }

    pub fn interaction_energies(&self) -> Vec<InteractionEnergy> {
        let n = self.nfragments;
        self.common_labels()
            .into_iter()
            .map(|label| {
                let complex = self.lookup(0, label).expect("common label");
                let in_complex_basis: f64 = (1..=n).map(|k| self.lookup(k, label).expect("common label")).sum();
                let in_own_basis: f64 = (n + 1..=2 * n).map(|k| self.lookup(k, label).expect("common label")).sum();
                InteractionEnergy { label: label.to_string(), complex, uncorrected: complex - in_own_basis, corrected: complex - in_complex_basis }
            })
            .collect()
    }
}

/// Runs `plan`: `calculate` evaluates one calculation and returns the total
/// energies it reports, by label. Prints the plan, a banner per calculation
/// and the report.
pub fn run(
    plan: &CounterpoisePlan,
    mut calculate: impl FnMut(&CounterpoiseCalculation) -> Result<Vec<(String, f64)>>,
) -> Result<CounterpoiseResult> {
    print_plan(plan);
    let total = plan.calculations.len();
    let mut energies = Vec::with_capacity(total);
    let mut wall_times = Vec::with_capacity(total);
    for (index, calculation) in plan.calculations.iter().enumerate() {
        banner(&format!("Counterpoise {}/{total}: {}", index + 1, calculation.title));
        let clock = Instant::now();
        let recorded = calculate(calculation)?;
        wall_times.push(clock.elapsed().as_secs_f64());
        if recorded.is_empty() {
            bail!("counterpoise: {} reported no total energy", calculation.title);
        }
        energies.push(recorded);
    }
    let result = CounterpoiseResult { nfragments: plan.fragments.len(), energies, wall_times };
    print_report(plan, &result);
    Ok(result)
}

fn banner(title: &str) {
    let rule = "=".repeat(76);
    println!();
    println!("{rule}");
    println!("{title:^76}");
    println!("{rule}");
    println!();
}

fn parse_atoms(xyz: &str) -> Result<Vec<Atom>> {
    let mut lines = xyz.lines();
    let count: usize = lines
        .next()
        .and_then(|line| line.trim().parse().ok())
        .context("the counterpoise job needs an xyz geometry with an atom count")?;
    lines.next();
    let atoms = lines
        .filter(|line| !line.trim().is_empty())
        .take(count)
        .map(|line| {
            let mut fields = line.split_whitespace();
            let label = fields.next().unwrap_or_default().to_string();
            if ghost_element(&label).is_some() {
                bail!("the counterpoise job places the ghost atoms itself; the input geometry must not contain `{label}`");
            }
            let coordinates = fields.take(3).collect::<Vec<_>>().join(" ");
            let mut chars = label.chars();
            let element = match chars.next() {
                Some(first) => format!("{}{}", first.to_ascii_uppercase(), chars.as_str().to_ascii_lowercase()),
                None => bail!("empty atom label in the counterpoise geometry"),
            };
            Ok(Atom { label, element, coordinates })
        })
        .collect::<Result<Vec<_>>>()?;
    if atoms.len() != count {
        bail!("the xyz geometry declares {count} atoms but has {}", atoms.len());
    }
    Ok(atoms)
}

fn print_plan(plan: &CounterpoisePlan) {
    let (atoms, fragments) = (&plan.atoms, &plan.fragments);
    println!();
    println!(
        "Counterpoise correction (Boys-Bernardi), {} fragments, {} calculations:",
        fragments.len(),
        plan.calculations.len()
    );
    println!("  the complex; each fragment in the complex basis (the other atoms as ghosts); each fragment in its own basis");
    for (k, fragment) in fragments.iter().enumerate() {
        let mut formula: Vec<(String, usize)> = Vec::new();
        for &atom in fragment {
            match formula.iter_mut().find(|(element, _)| *element == atoms[atom].element) {
                Some(entry) => entry.1 += 1,
                None => formula.push((atoms[atom].element.clone(), 1)),
            }
        }
        let formula: String =
            formula.iter().map(|(element, n)| if *n > 1 { format!("{element}{n}") } else { element.clone() }).collect();
        let mut indices = fragment.clone();
        indices.sort_unstable();
        let indices: Vec<String> = indices.iter().map(|atom| (atom + 1).to_string()).collect();
        println!(
            "  fragment {}: {formula}, atoms {}, charge {}, multiplicity {}",
            k + 1,
            indices.join(","),
            plan.charges[k],
            plan.multiplicities[k]
        );
    }
}

fn print_report(plan: &CounterpoisePlan, result: &CounterpoiseResult) {
    let nfragments = result.nfragments;
    let interactions = result.interaction_energies();
    banner("Counterpoise-corrected interaction energies");
    println!("dE = E(complex) - sum of the fragment energies; negative = bound. BSSE = dE(uncorrected) - dE(CP).");
    println!();
    println!(
        "  {:<14} {:>20} {:>16} {:>16} {:>14} {:>16}",
        "method", "E(complex) / Eh", "dE uncorr", "dE CP", "BSSE", "dE CP / Eh"
    );
    println!("  {:<14} {:>20} {:>16} {:>16} {:>14} {:>16}", "", "", "kcal/mol", "kcal/mol", "kcal/mol", "");
    for energy in &interactions {
        println!(
            "  {:<14} {:>20.9} {:>16.4} {:>16.4} {:>14.4} {:>16.9}",
            energy.label,
            energy.complex,
            energy.uncorrected * HARTREE_TO_KCAL_PER_MOL,
            energy.corrected * HARTREE_TO_KCAL_PER_MOL,
            energy.bsse() * HARTREE_TO_KCAL_PER_MOL,
            energy.corrected
        );
    }
    println!();
    println!("Fragment energies (Eh)");
    println!("  {:<14} {:>9} {:>20} {:>20} {:>14}", "method", "fragment", "complex basis", "own basis", "lowering / mEh");
    for energy in &interactions {
        let label = energy.label.as_str();
        for k in 1..=nfragments {
            let ghosted = result.lookup(k, label).expect("common label");
            let own = result.lookup(nfragments + k, label).expect("common label");
            println!("  {:<14} {:>9} {:>20.9} {:>20.9} {:>14.4}", label, k, ghosted, own, (ghosted - own) * 1.0e3);
        }
    }
    let labels = result.common_labels();
    let skipped: Vec<&str> = result
        .energies
        .iter()
        .flatten()
        .map(|(label, _)| label.as_str())
        .filter(|label| !labels.contains(label))
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    if !skipped.is_empty() {
        println!();
        println!("Not combined (missing from at least one calculation): {}", skipped.join(", "));
    }
    println!();
    println!("Counterpoise timings");
    for (calculation, wall) in plan.calculations.iter().zip(&result.wall_times) {
        println!("  {:<44} {wall:>10.3} s", calculation.title);
    }
    println!("  {:<44} {:>10.3} s", "Total wall", result.wall_times.iter().sum::<f64>());
}
