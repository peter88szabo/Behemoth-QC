use super::*;
use crate::molecule::Molecule;

/// Every advertised Basis Set Exchange element must load its paired orbital basis and exact
/// core-electron count. This is a catalogue integrity test, not a claim that
/// every basis/element has received a converged chemical benchmark.
#[test]
#[cfg(feature = "libecpint")]
fn entire_ecp_catalogue_loads_with_matching_cores() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("basis");
    let manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(root.join("ecp/manifest.json")).unwrap())
            .unwrap();
    let numbers = crate::utils::atomic_numbers::AtomicNumbers::new();
    let mut count = 0;
    for basis in manifest["bases"].as_array().unwrap() {
        let name = basis["file"].as_str().unwrap();
        let text = std::fs::read_to_string(root.join("ecp").join(name)).unwrap();
        for line in text.lines() {
            let fields: Vec<_> = line.split_whitespace().collect();
            if fields.len() != 2 || fields[1] != "0" {
                continue;
            }
            let mut symbol = fields[0].to_ascii_lowercase();
            symbol[0..1].make_ascii_uppercase();
            let z = numbers.get_nproton(&symbol);
            assert!(z > 0 && !(57..=71).contains(&z) && !(89..=103).contains(&z));
            let m = Molecule::new(&format!(
                "1
catalogue
{symbol} 0 0 0
"
            ))
            .basis_by_atom(&[name.into()])
            .unwrap_or_else(|e| panic!("{name}/{symbol}: {e:#}"));
            let ecp = m.atom[0]
                .ecp
                .as_ref()
                .unwrap_or_else(|| panic!("{name}/{symbol} lost ECP"));
            let source = parse_ecp_for_element(&text, &symbol).unwrap().unwrap();
            assert_eq!(ecp.local_angular, source.local_angular, "{name}/{symbol}");
            assert_eq!(ecp.terms.len(), source.terms.len(), "{name}/{symbol}");
            for (native, imported) in ecp.terms.iter().zip(&source.terms) {
                assert_eq!(
                    (native.angular, native.power),
                    (imported.angular, imported.power),
                    "{name}/{symbol}"
                );
                assert!(
                    (native.exponent - imported.exponent).abs() < 1e-10,
                    "{name}/{symbol}"
                );
                assert!(
                    (native.coefficient - imported.coefficient).abs() < 1e-10,
                    "{name}/{symbol}"
                );
            }
            assert_eq!(
                ecp.core_electrons as u64,
                basis["ecp_core_electrons"][z.to_string()].as_u64().unwrap(),
                "{name}/{symbol}"
            );
            assert_eq!(
                m.electron_count().unwrap(),
                (z - ecp.core_electrons) as usize
            );
            assert!(m.atom[0].nao > 0);
            count += 1;
        }
    }
    assert!(count > 2000, "incomplete ECP catalogue: {count}");
}

/// Without the optional C++ library the native Rust engine still evaluates
/// the paired ECP operator, and an explicitly requested library is rejected.
#[test]
#[cfg(not(feature = "libecpint"))]
fn disabled_library_uses_native_ecp() {
    assert!(Molecule::new("Au 0 0 0")
        .basis_by_atom(&["def2-svp".into()])
        .is_ok());
    assert!(EcpBackend::Libecpint.resolved().is_err());
    assert_eq!(EcpBackend::Auto.resolved().unwrap(), EcpBackend::NativeRust);
    assert!(Molecule::new("H 0 0 0")
        .basis_by_atom(&["def2-svp".into()])
        .is_ok());
}

/// ECP electrons have already been removed and must never be frozen a second
/// time in correlated calculations using the light-element chemical-core table.
#[test]
#[cfg(feature = "libecpint")]
fn replaced_core_is_not_frozen_again() {
    let m = Molecule::new(
        "\
Na 0 0 0
Cl 0 0 2.4
",
    )
    .basis("lanl2dz");
    assert_eq!(
        crate::correlation::frozen_core::chemical_core_orbitals(&m).unwrap(),
        0
    );
}

/// Verify that the actual bundled Au basis selects its 60-electron core and
/// that ghost basis centres never contribute either electrons or ECP operators.
#[test]
#[cfg(feature = "libecpint")]
fn gold_core_and_ghost_bookkeeping() {
    let m = Molecule::new(
        "3
AuH plus ghost
Au 0 0 0
H 0 0 1.5
Gh(Au) 0 0 4
",
    )
    .basis("def2-svp");
    assert_eq!(m.atom[0].nproton, 79);
    assert_eq!(m.atom[0].ecp.as_ref().unwrap().core_electrons, 60);
    assert_eq!(m.atom[0].effective_nuclear_charge(), 19);
    assert_eq!(m.electron_count().unwrap(), 20);
    assert!(m.atom[1].ecp.is_none() && m.atom[2].ecp.is_none());
}

/// Isolate the radial n=2 convention with an exactly integrable local Gaussian
/// potential and contracted s orbitals. This detects a double n-2 shift or a
/// missing primitive normalization without relying on another ECP engine.
#[test]
#[cfg(feature = "libecpint")]
fn local_gaussian_matches_analytic_integral() {
    let mut m = Molecule::new(
        "1
H
H 0 0 0
",
    )
    .basis("sto-3g");
    m.atom[0].ecp = Some(Ecp {
        name: "analytic fixture".into(),
        core_electrons: 0,
        local_angular: 0,
        terms: vec![EcpTerm {
            power: 2,
            angular: 0,
            exponent: 0.7,
            coefficient: 1.3,
        }],
    });
    let shell = &m.atom[0].basis.shells[0];
    let mut expected = 0.0;
    for (&a, &ca) in shell.exponents.iter().zip(&shell.coefficients) {
        for (&b, &cb) in shell.exponents.iter().zip(&shell.coefficients) {
            expected += ca
                * cb
                * super::super::nuclear::normalize_prim_gau(a, &[0, 0, 0])
                * super::super::nuclear::normalize_prim_gau(b, &[0, 0, 0])
                * 1.3
                * (std::f64::consts::PI / (a + b + 0.7)).powf(1.5);
        }
    }
    let actual = matrix(&m).unwrap();
    assert!(
        (actual[(0, 0)] - expected).abs() < 2e-12,
        "{} != {expected}",
        actual[(0, 0)]
    );
    for d in derivative_matrices(&m).unwrap() {
        assert!(d.iter().all(|v| v.abs() < 1e-11));
    }
}

/// Invalid radial powers or additional spin-orbit columns must not silently
/// enter a scalar Hamiltonian. Mixed/all-electron entries still parse normally.
#[test]
fn parser_rejects_malformed_scalar_terms() {
    let valid = "$ecp
Au 0
AU-ECP 0 60
s potential
1
2 1.0D+00 2.0
****
$end
";
    assert_eq!(
        parse_ecp_for_element(valid, "Au").unwrap().unwrap().terms[0].power,
        2
    );
    assert!(parse_ecp_for_element(valid, "H").unwrap().is_none());
    assert!(parse_ecp_for_element(&valid.replace("2 1.0D+00", "5 1.0D+00"), "Au").is_err());
    assert!(parse_ecp_for_element(&valid.replace("1.0D+00 2.0", "1.0D+00 2.0 0.1"), "Au").is_err());
}

/// Moving basis and potential centres together leaves integrals unchanged;
/// numerical derivatives of an off-centre Au-H matrix must match the analytic
/// derivative including all three centre roles.
#[test]
#[cfg(feature = "libecpint")]
fn off_center_gold_derivatives_match_finite_difference() {
    let m = Molecule::new(
        "2
AuH
Au 0.1 -0.2 0.3
H 0.4 0.1 1.8
",
    )
    .basis("def2-svp");
    let derivatives = derivative_matrices(&m).unwrap();
    let step = 2e-5;
    for atom in 0..2 {
        let mut plus = m.clone();
        let mut minus = m.clone();
        plus.atom[atom].coord[2] += step;
        minus.atom[atom].coord[2] -= step;
        let fd = (matrix(&plus).unwrap() - matrix(&minus).unwrap()) / (2.0 * step);
        let error = fd
            .iter()
            .zip(derivatives[3 * atom + 2].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(error < 2e-6, "ECP derivative maximum error {error}");
    }
    for axis in 0..3 {
        let residual = (&derivatives[axis] + &derivatives[3 + axis])
            .iter()
            .map(|x| x.abs())
            .fold(0.0, f64::max);
        assert!(residual < 1e-10, "ECP translational residual {residual}");
    }
}
