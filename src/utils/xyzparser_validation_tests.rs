use super::try_parse_xyz;
use crate::molecule::Molecule;

/// Missing or extra atoms must never silently change the requested system.
#[test]
fn header_count_must_match_the_entire_geometry() {
    for xyz in [
        "3
truncated water
O 0 0 0
H 0 0 1
",
        "1
extra atom
H 0 0 0
H 0 0 1
",
        "1
first frame
H 0 0 0
1
second frame
H 0 0 1
",
        "18446744073709551615
large header
H 0 0 0
",
    ] {
        assert!(try_parse_xyz(xyz).is_err(), "{xyz}");
        assert!(Molecule::try_new(xyz).is_err(), "{xyz}");
    }
}

/// Reject non-finite values, including finite Angstrom values overflowing
/// during conversion to bohr, and report malformed coordinates as errors.
#[test]
fn malformed_and_nonfinite_coordinates_are_errors() {
    for value in ["NaN", "inf", "-inf", "1e309", "1e308", "not-a-number"] {
        assert!(try_parse_xyz(&format!("H {value} 0 0")).is_err());
    }
    assert!(try_parse_xyz("H 0 0").is_err());
    assert!(try_parse_xyz("H 0 NaN 0").is_err());
    assert!(try_parse_xyz("H 0 0 inf").is_err());
}

/// Empty files and incomplete standard XYZ headers do not describe molecules.
#[test]
fn empty_geometries_are_errors() {
    for xyz in [
        "",
        " \n",
        "0
empty
",
        "1
",
        "1
comment
",
    ] {
        assert!(try_parse_xyz(xyz).is_err(), "{xyz:?}");
    }
}

/// Preserve blank comments, headerless input and the established unit
/// conversion so existing reference-energy geometries remain unchanged.
#[test]
fn valid_formats_preserve_coordinates_and_ghost_centres() {
    let standard = "
2

H 0 0 0
Gh(O) 0 0 1
";
    let headerless = "\
H 0 0 0
# ghost basis centre
Gh(O) 0 0 1
";
    assert_eq!(
        try_parse_xyz(standard).unwrap(),
        try_parse_xyz(headerless).unwrap()
    );
    let mol = Molecule::try_new(standard).unwrap();
    assert_eq!(mol.natoms, 2);
    assert_eq!(mol.xyz[1][2], 1.8897259886);
    assert!(mol.atom[1].ghost);
    assert_eq!(mol.atom[1].nproton, 0);
    assert_eq!(mol.mass[1], 0.0);
}
