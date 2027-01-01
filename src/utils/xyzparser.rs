use anyhow::{bail, Context, Result};

/// Shared coordinate scale for Behemoth XYZ geometries and external
/// Gaussian charge sites. This historical factor differs from the CODATA
/// 2018 inverse Bohr radius by about 7e-8 in relative terms. Changing it
/// would shift the molecular geometries behind existing MP2 and DFT energy
/// references. Use exactly the same multiplication on both sides of a
/// Coulomb pair so a common translation cannot create a separation.
pub(crate) const XYZ_ANGSTROM_TO_BOHR: f64 = 1.889_725_988_6;

/// Inverse of the parser scale for coordinates serialized through XYZ.
pub(crate) const XYZ_BOHR_TO_ANGSTROM: f64 = 1.0 / XYZ_ANGSTROM_TO_BOHR;

/// Start a single XYZ frame. Callers supply a one-line comment and
/// append one coordinate row per atom, preserving their required precision.
pub(crate) fn xyz_header(natoms: usize, comment: &str) -> String {
    use std::fmt::Write;
    let mut xyz = String::new();
    writeln!(xyz, "{natoms}").unwrap();
    writeln!(xyz, "{comment}").unwrap();
    xyz
}

/// Parse trusted XYZ text, returning atom labels and Cartesian coordinates in
/// bohr. Panics on invalid input; use [`try_parse_xyz`] for files or user input.
/// This wrapper preserves the existing infallible library interface.
pub fn parse_xyz(xyz: &str) -> (usize, Vec<String>, Vec<Vec<f64>>) {
    try_parse_xyz(xyz).expect("invalid XYZ geometry")
}

/// Parse one standard XYZ geometry or a headerless `element x y z` block.
///
/// Input coordinates are in Angstrom and output coordinates are in bohr.
/// A count header must agree exactly with the coordinate rows; its following
/// line is always the comment, including when blank. Blank lines and lines
/// beginning with `#` in the coordinate block are ignored. Extra columns on
/// an atom row are allowed, but additional atoms/frames are rejected instead
/// of silently selecting a different molecule. All converted coordinates must
/// be finite, including after the Angstrom-to-bohr multiplication.
pub fn try_parse_xyz(xyz: &str) -> Result<(usize, Vec<String>, Vec<Vec<f64>>)> {
    // We support two formats:
    // 1) "headerless" XYZ blocks (historical in this repo):
    //      C  0.0  0.0  0.0
    //      H  ...
    // 2) standard XYZ files:
    //      15
    //      comment (may be blank)
    //      C  0.0  0.0  0.0
    //      ...

    let raw_lines: Vec<&str> = xyz.lines().collect();
    let first = raw_lines
        .iter()
        .position(|line| !line.trim().is_empty())
        .context("XYZ input contains no atoms")?;

    // Detect standard XYZ header: first non-empty line is a single integer `natoms`.
    let mut header_natoms: Option<usize> = None;
    {
        let parts: Vec<&str> = raw_lines[first].split_whitespace().collect();
        if parts.len() == 1 {
            if let Ok(n) = parts[0].parse::<usize>() {
                header_natoms = Some(n);
            }
        }
    }

    let start = if let Some(n) = header_natoms {
        if n == 0 {
            bail!("XYZ atom count must be greater than zero");
        }
        if raw_lines.len() <= first + 1 {
            bail!("XYZ atom-count header must be followed by a comment line");
        }
        first + 2
    } else {
        first
    };

    // Allocate from the rows actually present, never from an untrusted count.
    let coord_lines: Vec<(usize, &str)> = raw_lines
        .iter()
        .enumerate()
        .skip(start)
        .map(|(index, line)| (index + 1, line.trim()))
        .filter(|(_, line)| !line.is_empty() && !line.starts_with('#'))
        .collect();
    if let Some(expected) = header_natoms {
        if coord_lines.len() != expected {
            bail!(
                "XYZ header declares {expected} atoms, but found {} coordinate rows",
                coord_lines.len()
            );
        }
    }
    if coord_lines.is_empty() {
        bail!("XYZ input contains no atoms");
    }

    let natoms = coord_lines.len();
    let mut atoms = Vec::with_capacity(natoms);
    let mut qxyz = Vec::with_capacity(natoms);

    for (line_number, line) in coord_lines {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < 4 {
            bail!("XYZ line {line_number}: expected `El x y z`, got `{line}`");
        }
        let atom = parts[0].to_string();
        atoms.push(atom);
        let mut coordinates = Vec::with_capacity(3);
        for (axis, value) in ["x", "y", "z"].iter().zip(&parts[1..4]) {
            let coordinate = value.parse::<f64>().with_context(|| {
                format!("XYZ line {line_number}: invalid {axis} coordinate `{value}`")
            })? * XYZ_ANGSTROM_TO_BOHR;
            if !coordinate.is_finite() {
                bail!("XYZ line {line_number}: {axis} coordinate must be finite in bohr");
            }
            coordinates.push(coordinate);
        }
        qxyz.push(coordinates);
    }

    Ok((natoms, atoms, qxyz))
}

#[cfg(test)]
#[path = "xyzparser_validation_tests.rs"]
mod validation_tests;

#[cfg(test)]
mod tests {
    use super::*;
    const ANGSTROM_TO_BOHR: f64 = 1.889_726_124_565_061_8;

    #[test]
    fn generated_xyz_and_multiline_input_describe_the_same_geometry() {
        let coordinates = "
            H  0.000  0.000  0.000
            H  0.000  0.000  0.740
        ";
        let expected = try_parse_xyz(coordinates).unwrap();
        for comment in ["Hydrogen", ""] {
            let frame = xyz_header(2, comment) + coordinates.trim();
            assert_eq!(frame.lines().count(), 4);
            assert_eq!(frame.lines().nth(1), Some(comment));
            assert_eq!(try_parse_xyz(&frame).unwrap(), expected);
        }
    }

    #[test]
    fn test_parse_xyz() {
        let xyz_data = "
          C      -1.185385      1.500364     -0.174799
          C       0.057100      1.525641      0.290486
          C       1.182421      0.671307     -0.090281
          C       1.182420     -0.671306     -0.090282
          C       0.057100     -1.525640      0.290485
          C      -1.185388     -1.500364     -0.174796
          H       0.285347      2.226153      1.090336
          H       2.144030      1.164815     -0.199258
          H       2.144029     -1.164815     -0.199261
          H       0.285350     -2.226154      1.090332
          H      -1.972016     -2.076478      0.294389
          H      -1.462109     -0.924082     -1.042658
          H      -1.972017      2.076476      0.294382
          H      -1.462101      0.924083     -1.042665
        ";

        let (natoms, atoms, qxyz) = parse_xyz(xyz_data);

        assert_eq!(natoms, 14);
        assert_eq!(atoms.len(), 14);
        assert_eq!(qxyz.len(), 14);
        assert_eq!(atoms[0], "C");
        assert_eq!(atoms[13], "H");

        // Verify specific coordinates
        assert!((qxyz[0][0] / ANGSTROM_TO_BOHR - -1.185385).abs() < 1e-6);
        assert!((qxyz[0][1] / ANGSTROM_TO_BOHR - 1.500364).abs() < 1e-6);
        assert!((qxyz[0][2] / ANGSTROM_TO_BOHR - -0.174799).abs() < 1e-6);
        assert!((qxyz[13][0] / ANGSTROM_TO_BOHR - -1.462101).abs() < 1e-6);
        assert!((qxyz[13][1] / ANGSTROM_TO_BOHR - 0.924083).abs() < 1e-6);
        assert!((qxyz[13][2] / ANGSTROM_TO_BOHR - -1.042665).abs() < 1e-6);
    }

    #[test]
    fn test_parse_standard_xyz_with_header() {
        let xyz_data = "
        3

        O 0.00000    0.00000    0.12008
        H 0.00000    0.71604   -0.48061
        H 0.00000   -0.71604   -0.48061
        ";
        let (natoms, atoms, qxyz) = parse_xyz(xyz_data);
        assert_eq!(natoms, 3);
        assert_eq!(
            atoms,
            vec!["O".to_string(), "H".to_string(), "H".to_string()]
        );
        assert!((qxyz[0][2] / ANGSTROM_TO_BOHR - 0.12008).abs() < 1e-6);
    }
}
