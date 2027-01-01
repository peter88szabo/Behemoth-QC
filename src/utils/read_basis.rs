use crate::utils::orbitaltype::OrbitalType;
use anyhow::Context;
use std::collections::HashMap;
use std::convert::TryInto;

#[allow(dead_code)]
#[derive(Debug)]
pub struct RawPrimitive {
    pub nshell: u8,
    pub orbital: OrbitalType,
    pub exponents: Vec<f64>,
    pub coefficients: Vec<f64>,
}

fn next_nshell(orbital: &OrbitalType, count: usize) -> usize {
    use OrbitalType::*;
    match orbital {
        S => [1, 2, 3, 4, 5].get(count).copied().unwrap_or(99),
        P => [2, 3, 4, 5].get(count).copied().unwrap_or(99),
        D => [3, 4, 5].get(count).copied().unwrap_or(99),
        F => [4, 5, 6].get(count).copied().unwrap_or(99),
        G => [5, 6].get(count).copied().unwrap_or(99),
        H => [6].get(count).copied().unwrap_or(99),
        I => [7].get(count).copied().unwrap_or(99),
        Unknown(_) => 99,
    }
}
/// Check the actual auxiliary section, not just the presence of the file.
/// The cc-pVnZ sets cover a subset of the periodic table. The usual reader
/// diagnoses malformed shells at load time. This is only for automatic
/// choices from the bundled library, never for a user-named basis. Cache
/// the symbol sets of existing files during geometry optimizations. Ghosts
/// retain their element for both the JK and the correlation fit.
pub fn auxiliary_covers<'a>(basis: &str, elements: impl IntoIterator<Item = &'a str>) -> bool {
    use std::collections::BTreeSet;
    use std::path::Path;
    use std::sync::Mutex;
    use std::sync::OnceLock;
    if Path::new(basis).file_name().and_then(|s| s.to_str()) != Some(basis) {
        return false;
    }
    static CACHE: OnceLock<Mutex<HashMap<String, BTreeSet<String>>>> = OnceLock::new();
    let mut cache = CACHE
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if !cache.contains_key(basis) {
        let Ok(file) = crate::basis::data(basis, crate::basis::Role::Auxiliary) else {
            return false;
        };
        let symbols = file
            .lines()
            .skip_while(|line| !line.trim().eq_ignore_ascii_case("$aux_basis"))
            .skip(1)
            .take_while(|line| !line.trim().eq_ignore_ascii_case("$end"))
            .filter_map(|line| {
                let mut words = line.split_whitespace();
                let symbol = words.next()?;
                (words.next()? == "0" && words.next().is_none())
                    .then(|| symbol.to_ascii_lowercase())
            })
            .collect();
        cache.insert(basis.to_owned(), symbols);
    }
    let available = &cache[basis];
    !available.is_empty()
        && elements.into_iter().all(|e| {
            let ghost = crate::utils::ghost_atoms::ghost_element(e);
            available.contains(&ghost.as_deref().unwrap_or(e).to_ascii_lowercase())
        })
}

/// Reads one element from a named Q-Chem basis section.
///
/// Orbital bases use the basis section, while correlation-fitting bases use
/// the aux_basis section. Keeping the section explicit prevents an RI job from
/// silently reading the orbital basis stored in the same library file.
pub fn read_qchem_basis_section_for_element(
    file_path: &str,
    section: &str,
    element_name: &str,
) -> anyhow::Result<Vec<RawPrimitive>> {
    let text = std::fs::read_to_string(file_path)
        .with_context(|| format!("could not read basis-set file {file_path}"))?;
    parse_qchem_basis(&text, file_path, section, element_name)
}

/// Parse one orbital or fitting section in memory. Keeping the sections
/// distinct also ensures that a paired ECP cannot be mistaken for a shell.
pub(crate) fn parse_qchem_basis(
    text: &str,
    file_path: &str,
    section: &str,
    element_name: &str,
) -> anyhow::Result<Vec<RawPrimitive>> {
    let lines: Vec<_> = text.lines().collect();
    let marker = format!("${}", section.trim_start_matches('$'));
    let section_start = lines
        .iter()
        .position(|line| line.trim().eq_ignore_ascii_case(&marker))
        .ok_or_else(|| anyhow::anyhow!("basis-set file {file_path} has no {marker} section"))?;
    let target = format!("{}     0", element_name);
    let element_start = lines
        .iter()
        .enumerate()
        .skip(section_start + 1)
        .take_while(|(_, line)| !line.trim().eq_ignore_ascii_case("$end"))
        .find_map(|(index, line)| (line.trim() == target).then_some(index))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "basis-set section {marker} in {file_path} has no entry for {element_name}"
            )
        })?;

    let mut primitives = Vec::new();
    let mut orbital_counts: HashMap<OrbitalType, usize> = HashMap::new();
    let mut line_index = element_start + 1;
    while line_index < lines.len() {
        let line = lines[line_index].trim();
        if line == "****" || line.eq_ignore_ascii_case("$end") {
            break;
        }
        if line.is_empty() || line.starts_with('!') {
            line_index += 1;
            continue;
        }
        let fields = line.split_whitespace().collect::<Vec<_>>();
        if fields.len() < 2 {
            anyhow::bail!("invalid shell header in {file_path}: {line}");
        }
        let shell_label = fields[0].to_ascii_uppercase();
        let primitive_count = fields[1].parse::<usize>().with_context(|| {
            format!("invalid primitive count in shell header {line} from {file_path}")
        })?;
        line_index += 1;

        let mut exponents = Vec::with_capacity(primitive_count);
        let mut first_coefficients = Vec::with_capacity(primitive_count);
        let mut second_coefficients = Vec::with_capacity(primitive_count);
        for _ in 0..primitive_count {
            let data_line = lines
                .get(line_index)
                .ok_or_else(|| anyhow::anyhow!("truncated shell in basis-set file {file_path}"))?;
            let values = data_line
                .split_whitespace()
                .map(|value| value.replace(['D', 'd'], "E"))
                .map(|value| value.parse::<f64>())
                .collect::<std::result::Result<Vec<_>, _>>()
                .with_context(|| format!("invalid primitive line {data_line} in {file_path}"))?;
            let required = if shell_label == "SP" { 3 } else { 2 };
            if values.len() < required {
                anyhow::bail!("primitive line {data_line} in {file_path} has too few columns");
            }
            if !values[0].is_finite() || values[0] <= 0.0 {
                anyhow::bail!("basis exponent must be finite and positive in {data_line}");
            }
            exponents.push(values[0]);
            first_coefficients.push(values[1]);
            if shell_label == "SP" {
                second_coefficients.push(values[2]);
            }
            line_index += 1;
        }

        let mut append_shell =
            |orbital: OrbitalType, coefficients: Vec<f64>| -> anyhow::Result<()> {
                let count = *orbital_counts.get(&orbital).unwrap_or(&0);
                let nshell = next_nshell(&orbital, count);
                orbital_counts.insert(orbital.clone(), count + 1);
                primitives.push(RawPrimitive {
                    nshell: nshell
                        .try_into()
                        .map_err(|_| anyhow::anyhow!("shell label does not fit in u8"))?,
                    orbital,
                    exponents: exponents.clone(),
                    coefficients,
                });
                Ok(())
            };

        if shell_label == "SP" {
            append_shell(OrbitalType::S, first_coefficients)?;
            append_shell(OrbitalType::P, second_coefficients)?;
        } else {
            let orbital = match shell_label.as_str() {
                "S" => OrbitalType::S,
                "P" => OrbitalType::P,
                "D" => OrbitalType::D,
                "F" => OrbitalType::F,
                "G" => OrbitalType::G,
                "H" => OrbitalType::H,
                "I" => OrbitalType::I,
                other => OrbitalType::Unknown(other.to_string()),
            };
            if matches!(orbital, OrbitalType::Unknown(_)) {
                anyhow::bail!("unsupported shell label {shell_label} in {file_path}");
            }
            append_shell(orbital, first_coefficients)?;
        }
    }
    if primitives.is_empty() {
        anyhow::bail!("empty {marker} entry for {element_name} in {file_path}");
    }
    Ok(primitives)
}

/// Compatibility reader for callers that already validated a file.
/// Use the fallible section reader for external data.
pub fn read_qchem_basis_for_element(file_path: &str, element_name: &str) -> Vec<RawPrimitive> {
    read_qchem_basis_section_for_element(file_path, "basis", element_name)
        .expect("invalid orbital basis")
}

#[cfg(test)]
mod section_tests {
    use super::*;

    #[test]
    fn reads_auxiliary_basis_section_without_confusing_orbital_basis() {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("basis")
            .join("cc-pvdz-rifit");
        let shells =
            read_qchem_basis_section_for_element(&path.to_string_lossy(), "aux_basis", "H")
                .unwrap();
        assert_eq!(shells.len(), 6);
        assert_eq!(
            shells
                .iter()
                .map(|shell| shell.exponents.len())
                .sum::<usize>(),
            6
        );
    }

    #[test]
    fn reads_i_shells_from_def2_qzvpp_correlation_fit() {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("basis")
            .join("def2-qzvpp-rifit");
        let shells =
            read_qchem_basis_section_for_element(&path.to_string_lossy(), "aux_basis", "Sc")
                .unwrap();
        let i_shells = shells
            .iter()
            .filter(|shell| shell.orbital == OrbitalType::I)
            .collect::<Vec<_>>();
        assert_eq!(i_shells.len(), 2);
        assert!(i_shells
            .iter()
            .all(|shell| shell.exponents.len() == 1 && shell.coefficients.len() == 1));
    }

    #[test]
    fn production_reader_loads_extended_def2_qzvpp_krypton_basis() {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("basis")
            .join("def2-qzvpp");
        let shells = read_qchem_basis_for_element(&path.to_string_lossy(), "Kr");
        assert!(!shells.is_empty());
        assert!(shells.iter().any(|shell| shell.orbital == OrbitalType::G));
        assert!(shells
            .iter()
            .all(|shell| !matches!(shell.orbital, OrbitalType::Unknown(_))));
    }
}
