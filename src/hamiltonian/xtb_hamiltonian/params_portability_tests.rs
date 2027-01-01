use super::XtbParams;

/// Simulate an installed extension whose original build checkout is absent.
/// No file is created: a unique missing child of the run directory is enough.
#[test]
fn missing_default_path_uses_the_embedded_parameter_table() {
    let absent = std::env::current_dir().unwrap().join(format!(
        "missing-gfn1-{}-{}.json",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let fallback = XtbParams::from_default_path_or_embedded(&absent).unwrap();
    let bundled = XtbParams::from_gfn1_json_str(include_str!(
        "../../../parameters/xtb/gfn1_behemoth_parameters.json"
    ))
    .unwrap();
    assert_eq!(fallback.nattyp, bundled.nattyp);
    assert_eq!(fallback.atlabs, bundled.atlabs);
    assert_eq!(fallback.zeff, bundled.zeff);
    assert_eq!(fallback.at_gamma, bundled.at_gamma);
    assert_eq!(fallback.pair_param, bundled.pair_param);
    assert_eq!(fallback.refc6, bundled.refc6);
}

/// The fallback is reserved for absent default files; an existing invalid
/// file and an explicitly requested absent file must remain visible errors.
#[test]
fn explicit_or_invalid_parameter_files_do_not_fall_back() {
    let invalid = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    assert!(XtbParams::from_default_path_or_embedded(&invalid).is_err());
    assert!(XtbParams::from_gfn1_json_file("").is_err());
}
