//! Order-independent reader for Behemoth's human-oriented input format.

mod ri;
pub use ri::ri_enabled;

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};

use crate::utils::xyzparser::{xyz_header, XYZ_BOHR_TO_ANGSTROM as BOHR_TO_ANGSTROM};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeometryUnits {
    Angstrom,
    Bohr,
}

#[derive(Clone, Debug, PartialEq)]
pub struct InputGeometry {
    pub xyz_angstrom: String,
    pub elements: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BasisSelector {
    All,
    Elements(Vec<String>),
    AtomIndices(Vec<usize>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BasisAssignment {
    pub selector: BasisSelector,
    pub basis: String,
    pub line: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BasisSpecification {
    pub assignments: Vec<BasisAssignment>,
}

impl BasisSpecification {
    pub fn is_empty(&self) -> bool {
        self.assignments.is_empty()
    }

    /// Resolve in atom order. Specificity, never source order, controls
    /// precedence: atom index > element > global.
    pub fn resolve(&self, elements: &[String], keyword: &str) -> Result<Vec<String>> {
        let mut selected: Vec<Option<(u8, String, usize)>> = vec![None; elements.len()];
        for assignment in &self.assignments {
            let (specificity, atoms): (u8, Vec<usize>) = match &assignment.selector {
                BasisSelector::All => (0, (0..elements.len()).collect()),
                BasisSelector::Elements(requested) => (
                    1,
                    elements
                        .iter()
                        .enumerate()
                        .filter_map(|(index, element)| {
                            requested
                                .iter()
                                .any(|candidate| candidate.eq_ignore_ascii_case(element))
                                .then_some(index)
                        })
                        .collect(),
                ),
                BasisSelector::AtomIndices(indices) => {
                    for &index in indices {
                        if index >= elements.len() {
                            bail!(
                                "line {}: {keyword} atom index {} exceeds the {}-atom geometry",
                                assignment.line,
                                index + 1,
                                elements.len()
                            );
                        }
                    }
                    (2, indices.clone())
                }
            };
            if atoms.is_empty() {
                bail!(
                    "line {}: {keyword} selector does not match any atom in the geometry",
                    assignment.line
                );
            }
            for atom in atoms {
                match &selected[atom] {
                    Some((old_level, old_basis, old_line))
                        if *old_level == specificity
                            && !old_basis.eq_ignore_ascii_case(&assignment.basis) =>
                    {
                        bail!(
                            "conflicting {keyword} assignments for atom {} on lines {} and {}",
                            atom + 1,
                            old_line,
                            assignment.line
                        );
                    }
                    Some((old_level, _, _)) if *old_level > specificity => {}
                    _ => {
                        selected[atom] = Some((
                            specificity,
                            assignment.basis.to_ascii_lowercase(),
                            assignment.line,
                        ));
                    }
                }
            }
        }
        selected
            .into_iter()
            .enumerate()
            .map(|(atom, choice)| {
                choice.map(|(_, basis, _)| basis).ok_or_else(|| {
                    anyhow::anyhow!(
                        "no {keyword} is assigned to atom {} ({}); provide a global assignment or cover every atom",
                        atom + 1,
                        elements[atom]
                    )
                })
            })
            .collect()
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct InputSection {
    pub entries: BTreeMap<String, String>,
    entry_lines: BTreeMap<String, usize>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BehemothInput {
    pub source_path: PathBuf,
    pub values: BTreeMap<String, String>,
    value_lines: BTreeMap<String, usize>,
    pub basis: BasisSpecification,
    pub auxbasis: BasisSpecification,
    pub sections: BTreeMap<String, InputSection>,
    pub geometry: InputGeometry,
}

impl BehemothInput {
    pub fn parse_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = fs::read_to_string(path)
            .with_context(|| format!("failed to read Behemoth input file {}", path.display()))?;
        Self::parse_str(&text, path)
    }

    pub fn parse_str(text: &str, source_path: impl AsRef<Path>) -> Result<Self> {
        let source_path = source_path.as_ref().to_path_buf();
        let mut values = BTreeMap::new();
        let mut value_lines = BTreeMap::new();
        let mut basis = BasisSpecification::default();
        let mut auxbasis = BasisSpecification::default();
        let mut sections: BTreeMap<String, InputSection> = BTreeMap::new();
        let lines = text.lines().collect::<Vec<_>>();
        let mut index = 0usize;
        let mut active_section: Option<(String, usize)> = None;
        let mut inline_geometry: Option<(GeometryUnits, Vec<String>, usize)> = None;

        while index < lines.len() {
            let line_number = index + 1;
            let cleaned = strip_hash_comment(lines[index]).trim().to_string();
            index += 1;
            if cleaned.is_empty() {
                continue;
            }
            if cleaned.eq_ignore_ascii_case("end") {
                if active_section.take().is_none() {
                    bail!("line {line_number}: `end` has no matching section");
                }
                continue;
            }
            if let Some(section_name) = section_header(&cleaned) {
                if let Some((name, start)) = &active_section {
                    bail!(
                        "line {line_number}: section `{section_name}` starts before `{name}` from line {start} is closed"
                    );
                }
                if sections.contains_key(&section_name) {
                    bail!("line {line_number}: section `{section_name}` is defined more than once");
                }
                sections.insert(section_name.clone(), InputSection::default());
                active_section = Some((section_name, line_number));
                continue;
            }

            // Keep the short NoRIJK spelling in @scf. A misplaced switch
            // gets the same diagnostic as its explicit assignment below.
            let (raw_key, raw_value) = if active_section.as_ref().is_none_or(|(s, _)| s == "scf")
                && cleaned.eq_ignore_ascii_case("norijk") {
                ("norijk", "on")
            } else {
                cleaned.split_once('=').ok_or_else(|| {
                anyhow::anyhow!(
                    "line {line_number}: expected `keyword = value`, a section header, or `end`"
                )
                })?
            };
            let key = normalize_key(raw_key);
            let value = unquote(raw_value.trim(), line_number)?;
            if key.is_empty() {
                bail!("line {line_number}: empty keyword before `=`");
            }
            if let Some((section_name, _)) = &active_section {
                let section = sections
                    .get_mut(section_name)
                    .expect("active section exists");
                insert_unique(
                    &mut section.entries,
                    &mut section.entry_lines,
                    key,
                    value,
                    line_number,
                    &format!("@{section_name}"),
                )?;
                continue;
            }

            if is_scf_setting(&key) {
                bail!(
                    "line {line_number}: move `{key}` into the `@scf` block:\n@scf\n  {key} = {raw_value}\nend",
                    raw_value = raw_value.trim()
                );
            }
            if let Some(units) = geometry_key(&key) {
                if !value.trim().starts_with('[') {
                    bail!("line {line_number}: `{raw_key}` must start an XYZ block with `[` ");
                }
                if inline_geometry.is_some() {
                    bail!("line {line_number}: only one inline `xyz` block may be defined");
                }
                let mut block = Vec::new();
                let remainder = value.trim().trim_start_matches('[').trim();
                if let Some(before) = remainder.strip_suffix(']') {
                    if !before.trim().is_empty() {
                        block.push(before.trim().to_string());
                    }
                } else {
                    if !remainder.is_empty() {
                        block.push(remainder.to_string());
                    }
                    let mut closed = false;
                    while index < lines.len() {
                        let raw = strip_hash_comment(lines[index]);
                        index += 1;
                        if let Some(close) = raw.find(']') {
                            let before = raw[..close].trim();
                            if !before.is_empty() {
                                block.push(before.to_string());
                            }
                            if !raw[close + 1..].trim().is_empty() {
                                bail!("line {index}: unexpected text after closing `]`");
                            }
                            closed = true;
                            break;
                        }
                        block.push(raw);
                    }
                    if !closed {
                        bail!("line {line_number}: unterminated `xyz` block");
                    }
                }
                inline_geometry = Some((units, block, line_number));
                continue;
            }

            if let Some(selector) = basis_key(&key, "basis", line_number)? {
                push_basis(&mut basis, selector, value, line_number, "basis")?;
                continue;
            }
            if let Some(selector) = basis_key(&key, "auxbasis", line_number)? {
                push_basis(&mut auxbasis, selector, value, line_number, "auxbasis")?;
                continue;
            }
            insert_unique(
                &mut values,
                &mut value_lines,
                key,
                value,
                line_number,
                "top level",
            )?;
        }

        if let Some((name, start)) = active_section {
            bail!("section `{name}` from line {start} is not closed with `end`");
        }
        let xyzfile = values
            .get("xyzfile")
            .filter(|value| !value.trim().is_empty());
        let endpoint_reactant = values
            .get("xyz_reactant")
            .or_else(|| values.get("xyzreactant"))
            .filter(|value| !value.trim().is_empty());
        let endpoint_product = values
            .get("xyz_product")
            .or_else(|| values.get("xyzproduct"))
            .filter(|value| !value.trim().is_empty());
        if endpoint_reactant.is_some() != endpoint_product.is_some() {
            bail!("endpoint input requires both `xyz_reactant` and `xyz_product`");
        }
        if inline_geometry.is_some() && xyzfile.is_some() {
            bail!("use either an inline `xyz` block or `xyzfile`, not both");
        }
        if (inline_geometry.is_some() || xyzfile.is_some()) && endpoint_reactant.is_some() {
            bail!("use either a single geometry or `xyz_reactant`/`xyz_product`, not both");
        }
        let geometry = if let Some((units, lines, start)) = inline_geometry {
            parse_geometry_lines(&lines, units, start)?
        } else if let Some(file) = xyzfile {
            let requested = PathBuf::from(file);
            let resolved = if requested.is_absolute() {
                requested
            } else {
                source_path
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join(requested)
            };
            let xyz = fs::read_to_string(&resolved)
                .with_context(|| format!("failed to read xyzfile {}", resolved.display()))?;
            parse_geometry_lines(
                &xyz.lines().map(ToString::to_string).collect::<Vec<_>>(),
                GeometryUnits::Angstrom,
                *value_lines.get("xyzfile").unwrap_or(&1),
            )?
        } else if let Some(file) = endpoint_reactant {
            // The reactant establishes atom ordering for atom-wise basis
            // resolution. The endpoint driver independently reads and checks
            // both complete geometries before starting RDA/NEB.
            let requested = PathBuf::from(file);
            let resolved = if requested.is_absolute() {
                requested
            } else {
                source_path
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join(requested)
            };
            let xyz = fs::read_to_string(&resolved)
                .with_context(|| format!("failed to read xyz_reactant {}", resolved.display()))?;
            parse_geometry_lines(
                &xyz.lines().map(ToString::to_string).collect::<Vec<_>>(),
                GeometryUnits::Angstrom,
                1,
            )?
        } else if classical_solvent_run(&values, &sections) {
            // A purely classical solvent run has no solute: the system is the
            // box or droplet the @qmmm section describes, and there is no
            // geometry file to read. Requiring one would mean inventing a
            // molecule nobody asked for.
            InputGeometry {
                xyz_angstrom: xyz_header(0, "no solute (classical solvent run)"),
                elements: Vec::new(),
            }
        } else {
            bail!("input requires either an inline `xyz = [...]` block or `xyzfile = path.xyz`");
        };
        let mut input = Self {
            source_path,
            values,
            value_lines,
            basis,
            auxbasis,
            sections,
            geometry,
        };
        input.resolve_ri_switches()?;
        Ok(input)
    }

    /// Resolve the reference fit consistently for the library and native drivers.
    /// A named JK basis requests fitting. The separate correlation fit uses auxbasis.
    pub fn scf_fitting(&self) -> Result<(Option<bool>, Option<&str>)> {
        let Some(scf) = self.section("scf") else {
            return Ok((None, None));
        };
        let mut fit = None;
        let mut basis = None;
        for (key, value) in &scf.entries {
            let enabled = match key.as_str() {
                "jk_basis" | "jkfit" => {
                    if basis.replace(value.as_str()).is_some() || value.trim().is_empty() {
                        bail!("give one nonempty `jk_basis` in @scf");
                    }
                    continue;
                }
                "ri_aux" => ri_enabled(value, "scf")?,
                "rijk" | "norijk" => {
                    let on = match value.trim().to_ascii_lowercase().as_str() {
                        "on" | "yes" | "true" | "1" => true,
                        "off" | "no" | "false" | "0" => false,
                        _ => bail!("expected a boolean for `{key}` in @scf"),
                    };
                    (key == "rijk") == on
                }
                "two_electron" | "twoelectron" => {
                    match value.to_ascii_lowercase().replace(['-', '_'], "").as_str() {
                        "rijk" => true,
                        "exact" | "conventional" | "fourcenter" | "norijk" => false,
                        _ => bail!("`two_electron` in @scf expects exact or rijk"),
                    }
                }
                _ => continue,
            };
            if fit.replace(enabled).is_some() {
                bail!(
                    "choose the reference fit only once in @scf using ri_aux = true or false"
                );
            }
        }
        if fit == Some(false) && basis.is_some() {
            bail!("`jk_basis` requires RI-JK in @scf");
        }
        Ok((fit, basis))
    }

    pub fn value(&self, key: &str) -> Option<&str> {
        self.values.get(&normalize_key(key)).map(String::as_str)
    }

    pub fn section(&self, name: &str) -> Option<&InputSection> {
        self.sections
            .get(&normalize_key(name.trim_start_matches('@')))
    }
}

fn insert_unique(
    values: &mut BTreeMap<String, String>,
    lines: &mut BTreeMap<String, usize>,
    key: String,
    value: String,
    line: usize,
    scope: &str,
) -> Result<()> {
    if let Some(previous) = lines.get(&key) {
        bail!("line {line}: `{key}` is already defined in {scope} on line {previous}");
    }
    lines.insert(key.clone(), line);
    values.insert(key, value);
    Ok(())
}

fn push_basis(
    specification: &mut BasisSpecification,
    selector: BasisSelector,
    value: String,
    line: usize,
    keyword: &str,
) -> Result<()> {
    let basis = value.trim().to_ascii_lowercase();
    if basis.is_empty() {
        bail!("line {line}: `{keyword}` requires a basis name after `=`");
    }
    specification.assignments.push(BasisAssignment {
        selector,
        basis,
        line,
    });
    Ok(())
}

fn basis_key(key: &str, prefix: &str, line: usize) -> Result<Option<BasisSelector>> {
    if key == prefix {
        return Ok(Some(BasisSelector::All));
    }
    if !key.starts_with(prefix) {
        return Ok(None);
    }
    let suffix = &key[prefix.len()..];
    if !suffix.starts_with('[') || !suffix.ends_with(']') {
        return Ok(None);
    }
    let body = &suffix[1..suffix.len() - 1];
    if body.trim().is_empty() {
        bail!("line {line}: empty `{prefix}[]` selector");
    }
    let tokens = body.split(',').map(str::trim).collect::<Vec<_>>();
    let numeric = tokens.iter().all(|token| {
        token.chars().all(|character| {
            character.is_ascii_digit() || character == '-' || character.is_whitespace()
        })
    });
    if numeric {
        let mut indices = Vec::new();
        for token in tokens {
            if let Some((first, last)) = token.split_once('-') {
                let first = human_index(first.trim(), line, prefix)?;
                let last = human_index(last.trim(), line, prefix)?;
                if first > last {
                    bail!("line {line}: reversed atom range `{token}` in `{prefix}` selector");
                }
                indices.extend(first..=last);
            } else {
                indices.push(human_index(token, line, prefix)?);
            }
        }
        indices.sort_unstable();
        indices.dedup();
        Ok(Some(BasisSelector::AtomIndices(indices)))
    } else {
        let mut elements = Vec::new();
        for token in tokens {
            if token.is_empty()
                || !token
                    .chars()
                    .all(|character| character.is_ascii_alphabetic())
            {
                bail!("line {line}: invalid element `{token}` in `{prefix}` selector");
            }
            let mut chars = token.chars();
            let first = chars.next().expect("non-empty token").to_ascii_uppercase();
            elements.push(format!("{first}{}", chars.as_str().to_ascii_lowercase()));
        }
        elements.sort();
        elements.dedup();
        Ok(Some(BasisSelector::Elements(elements)))
    }
}

fn human_index(text: &str, line: usize, keyword: &str) -> Result<usize> {
    let index = text
        .parse::<usize>()
        .with_context(|| format!("line {line}: invalid atom index `{text}` in `{keyword}`"))?;
    if index == 0 {
        bail!("line {line}: atom indices in `{keyword}` start from 1");
    }
    Ok(index - 1)
}

fn geometry_key(key: &str) -> Option<GeometryUnits> {
    match key {
        "xyz" | "xyz[angstrom]" | "xyz[ang]" => Some(GeometryUnits::Angstrom),
        "xyz[bohr]" | "xyz[au]" => Some(GeometryUnits::Bohr),
        _ => None,
    }
}

/// True when the input describes solvent with no quantum region, which is the
/// one case that legitimately has no geometry of its own.
///
/// Spelled either as a `todo = mm-...` stage or as `qm = none` in the @qmmm
/// section. Both are checked here rather than trusting one, because a user who
/// writes only one of them still means the same thing.
fn classical_solvent_run(
    values: &BTreeMap<String, String>,
    sections: &BTreeMap<String, InputSection>,
) -> bool {
    let todo_is_classical = values
        .get("todo")
        .map(|v| v.trim().to_ascii_lowercase().replace('_', "-"))
        .is_some_and(|v| v.starts_with("mm-") || v == "mmrelax" || v == "mmequilibrate" || v == "mmproduction");
    let section_says_classical = sections
        .get(&normalize_key("qmmm"))
        .into_iter()
        .flat_map(|s| s.entries.iter())
        .any(|(key, value)| {
            let key = key.trim().to_ascii_lowercase().replace('-', "_");
            let value = value.trim().to_ascii_lowercase();
            (key == "qm" && matches!(value.as_str(), "none" | "off" | "no"))
                || (matches!(key.as_str(), "classical" | "no_qm")
                    && matches!(value.as_str(), "true" | "yes" | "on" | "1"))
        });
    todo_is_classical || section_says_classical
}

fn parse_geometry_lines(
    lines: &[String],
    units: GeometryUnits,
    start_line: usize,
) -> Result<InputGeometry> {
    let first = lines
        .iter()
        .position(|line| !line.trim().is_empty())
        .ok_or_else(|| anyhow::anyhow!("line {start_line}: XYZ geometry is empty"))?;
    let header = lines[first].trim().parse::<usize>().ok();
    let coordinate_lines = if let Some(count) = header {
        let start = first + 2;
        if start > lines.len() {
            bail!("line {start_line}: standard XYZ geometry is missing its comment line");
        }
        let coordinates = lines[start..]
            .iter()
            .filter(|line| !line.trim().is_empty())
            .cloned()
            .collect::<Vec<_>>();
        if coordinates.len() != count {
            bail!(
                "line {start_line}: XYZ header declares {count} atoms but {} coordinate lines were found",
                coordinates.len()
            );
        }
        coordinates
    } else {
        lines[first..]
            .iter()
            .filter(|line| !line.trim().is_empty())
            .cloned()
            .collect::<Vec<_>>()
    };
    if coordinate_lines.is_empty() {
        bail!("line {start_line}: XYZ geometry contains no atoms");
    }
    let scale = match units {
        GeometryUnits::Angstrom => 1.0,
        GeometryUnits::Bohr => BOHR_TO_ANGSTROM,
    };
    let mut elements = Vec::with_capacity(coordinate_lines.len());
    let mut canonical = xyz_header(coordinate_lines.len(), "Behemoth input geometry (angstrom)");
    for (offset, line) in coordinate_lines.iter().enumerate() {
        let fields = line.split_whitespace().collect::<Vec<_>>();
        if fields.len() < 4 {
            bail!("line {}: expected `Element x y z`", start_line + offset + 1);
        }
        // A ghost atom (`Gh(O)` or `@O`, for counterpoise) takes its element's
        // basis, so the element goes into `elements` (per-element basis
        // selectors) and the ghost label into the canonical text.
        let ghost = crate::utils::ghost_atoms::ghost_element(fields[0]);
        if ghost.is_none()
            && !fields[0]
                .chars()
                .all(|character| character.is_ascii_alphabetic())
        {
            bail!(
                "line {}: invalid element label `{}` (a ghost atom is written `Gh(O)` or `@O`)",
                start_line + offset + 1,
                fields[0]
            );
        }
        let element = ghost.clone().unwrap_or_else(|| {
            let mut chars = fields[0].chars();
            format!(
                "{}{}",
                chars
                    .next()
                    .expect("element is non-empty")
                    .to_ascii_uppercase(),
                chars.as_str().to_ascii_lowercase()
            )
        });
        let label = match &ghost {
            Some(element) => crate::utils::ghost_atoms::ghost_label(element),
            None => element.clone(),
        };
        let mut xyz = [0.0; 3];
        for axis in 0..3 {
            xyz[axis] = fields[axis + 1].parse::<f64>().with_context(|| {
                format!(
                    "line {}: invalid XYZ coordinate `{}`",
                    start_line + offset + 1,
                    fields[axis + 1]
                )
            })? * scale;
            if !xyz[axis].is_finite() {
                bail!(
                    "line {}: XYZ coordinates must be finite",
                    start_line + offset + 1
                );
            }
        }
        elements.push(element);
        // These coordinates are parsed again by the XYZ reader. Use the
        // round-trip representation so a QM coordinate with more than 12
        // fractional digits still equals the same number in a charge file.
        writeln!(
            canonical,
            "{label:<3} {:>20} {:>20} {:>20}",
            xyz[0], xyz[1], xyz[2]
        )
        .unwrap();
    }
    Ok(InputGeometry {
        xyz_angstrom: canonical,
        elements,
    })
}

// Check only top-level assignments. Other solvers have their own blocks
// with settings such as max_iterations and damping.
fn is_scf_setting(key: &str) -> bool {
    matches!(
        key,
        "direct_scf"
            | "scf_fallback"
            | "minus_1electron_guess"
            | "minus_1electron_guess_basis"
            | "jk_basis"
            | "jkfit"
            | "rijk"
            | "norijk"
            | "two_electron"
            | "twoelectron"
            | "eri_engine"
            | "ecp_backend"
            | "convergence"
            | "convergence_tier"
            | "tier"
            | "guess"
            | "initial_guess"
            | "guess_mix"
            | "mix"
            | "uhf_stability"
            | "stability"
            | "mixer"
            | "kalman"
            | "max_iterations"
            | "maxiter"
            | "level_shift"
            | "shift"
            | "damping"
            | "emergency_damping"
            | "diis_subspace"
            | "diis_max"
            | "energy_threshold"
            | "ethresh"
            | "density_threshold"
            | "charge_threshold"
            | "qconv"
            | "gradient_threshold"
            | "gconv"
            | "electronic_temperature"
            | "elec_temp"
    ) || key.starts_with("scf_stall_")
}

fn normalize_key(key: &str) -> String {
    let key = key.trim().to_ascii_lowercase();
    if let Some(open) = key.find('[') {
        format!("{}{}", key[..open].replace('-', "_"), &key[open..])
    } else {
        key.replace('-', "_")
    }
}

fn unquote(value: &str, line: usize) -> Result<String> {
    if value.len() >= 2 {
        let bytes = value.as_bytes();
        if (bytes[0] == b'"' && bytes[value.len() - 1] == b'"')
            || (bytes[0] == b'\'' && bytes[value.len() - 1] == b'\'')
        {
            return Ok(value[1..value.len() - 1].to_string());
        }
    }
    if value.starts_with(['"', '\'']) || value.ends_with(['"', '\'']) {
        bail!("line {line}: unmatched quote in value `{value}`");
    }
    Ok(value.to_string())
}

fn strip_hash_comment(line: &str) -> String {
    let mut quote = None;
    for (index, character) in line.char_indices() {
        match character {
            '\'' | '"' if quote == Some(character) => quote = None,
            '\'' | '"' if quote.is_none() => quote = Some(character),
            '#' if quote.is_none() => return line[..index].to_string(),
            _ => {}
        }
    }
    line.to_string()
}

fn section_header(line: &str) -> Option<String> {
    let trimmed = line.trim();
    if trimmed.starts_with('@') && !trimmed.contains('=') {
        let mut name = normalize_key(trimmed.trim_start_matches('@'));
        if matches!(name.as_str(), "md" | "moldyn") {
            name = "mdrun".to_string();
        }
        return (!name.is_empty()).then_some(name);
    }
    let normalized = normalize_key(trimmed);
    matches!(normalized.as_str(), "mdrun" | "md" | "moldyn").then_some("mdrun".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comments_bohr_geometry_and_basis_precedence_are_order_independent() {
        let input = BehemothInput::parse_str(
            r#"
            basis[1] = def2-TZVP
            xyz[bohr] = [
              3
              water
              O 0 0 0
              H 0 0 1.8
              H 1.7 0 -0.6
            ]
            method = RKS B3LYP
            basis[H,O] = sto-3g
            memory = 3000 # MB
            basis = def2-SVP
            todo = Opt Freq
            "#,
            "/tmp/water.inp",
        )
        .unwrap();
        assert_eq!(input.value("method"), Some("RKS B3LYP"));
        assert_eq!(input.value("memory"), Some("3000"));
        assert_eq!(
            input
                .basis
                .resolve(&input.geometry.elements, "basis")
                .unwrap(),
            vec!["def2-tzvp", "sto-3g", "sto-3g"]
        );
        let first_h_z = input
            .geometry
            .xyz_angstrom
            .lines()
            .nth(3)
            .unwrap()
            .split_whitespace()
            .nth(3)
            .unwrap()
            .parse::<f64>()
            .unwrap();
        assert!((first_h_z - 1.8 * BOHR_TO_ANGSTROM).abs() < 1.0e-11);
    }

    #[test]
    fn sections_and_headerless_angstrom_xyz_are_accepted() {
        let input = BehemothInput::parse_str(
            "@scf
 damping=0.2
end
xyz=[
O 0 0 0
H 0 0 1
]
basis=sto-3g
method=uhf",
            "/tmp/example.inp",
        )
        .unwrap();
        assert_eq!(input.section("scf").unwrap().entries["damping"], "0.2");
        assert_eq!(input.geometry.elements, vec!["O", "H"]);
    }

    #[test]
    fn conflicting_same_specificity_assignments_are_rejected() {
        let input = BehemothInput::parse_str(
            "xyz=[
H 0 0 0
H 0 0 1
]
basis[1-2]=sto-3g
basis[2]=sto-6g
method=hf",
            "/tmp/conflict.inp",
        )
        .unwrap();
        assert!(input
            .basis
            .resolve(&input.geometry.elements, "basis")
            .unwrap_err()
            .to_string()
            .contains("conflicting basis assignments"));
    }
}
