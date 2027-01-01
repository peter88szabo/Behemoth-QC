use super::*;
#[test]
fn water_crossing_and_displaced_slopes() -> Result<()> {
    use std::{env, fs};
    let dir = env::temp_dir().join(format!("behemoth_crossing_smoke_{}", std::process::id()));
    fs::create_dir(&dir)?;
    let input = dir.join("water.inp");
    let run = |kind: &str, lower: &str| -> Result<()> {
        let text = format!(
            "method = HF G0W0 BSE-TDA
basis = sto-3g
multi = 1
charge = 0
todo = {kind}
@gw
 integrals = exact
 qp_window = 3:2
end
@bse
 roots = 6
end
@crossing
{lower}
 max_cycles = 55
 check = true
 curvature = true
end
xyz = [
O 0.0000 0.0 0.0060
H 0.7665 0.0 0.5814
H -0.7483 0.0 0.5979
]
"
        );
        fs::write(&input, text)?;
        let c = Cli::from_input_file(input.to_str().unwrap())?;
        let m = crate::advanced::apply_cli_ao_basis(
            Molecule::try_new(&crate::advanced::cli_xyz_text(&c)?)?.multi(1),
            &c,
        )?;
        run_in(&m, &c, &dir)
    };
    let read =
        |file: &str| -> Result<Value> { Ok(serde_json::from_slice(&fs::read(dir.join(file))?)?) };
    let (task, choice, rank) = (
        "mecp",
        "singlet = 1
 triplet = 2",
        1usize,
    );
    run(task, choice)?;
    assert_eq!(read(&format!("{task}_status.json"))?["status"], "complete");
    let d = read(&format!("{task}.json"))?;
    assert!(d["gap_eh"].as_f64().unwrap().abs() < 1e-6);
    assert_eq!(d["axes"].as_array().unwrap().len(), rank);
    let last = d["cycles"].as_array().unwrap().last().unwrap();
    assert_eq!(d["coordinates_bohr"], last["coordinates_bohr"]);
    assert_eq!(d["energy_eh"], last["energy_eh"]);
    assert_eq!(d["curvature"]["dimension"], 3 - rank);
    assert_eq!(d["curvature"]["evaluations"], 2 * (3 - rank));
    for sample in d["checks"]["directions"].as_array().unwrap() {
        let raw = sample["analytic"].as_f64().unwrap();
        let measured = sample["displaced"].as_f64().unwrap();
        assert!((raw - measured).abs() < 5e-6, "{sample}");
    }
    let xyz = fs::read_to_string(dir.join(format!("{task}_geometry.xyz")))?;
    assert!(fs::read_to_string(dir.join(format!("{task}_trajectory.xyz")))?.ends_with(&xyz));
    // Restart with the actual molecular reader, independently of the
    // conversion used by the output writer. Only text rounding is allowed.
    let restart = Molecule::try_new(&xyz)?;
    let coords = d["coordinates_bohr"].as_array().unwrap();
    assert_eq!(3 * restart.xyz.len(), coords.len());
    for (x, expected) in restart.xyz.iter().flatten().zip(coords) {
        assert!((*x - expected.as_f64().unwrap()).abs() < 2e-13);
    }
    assert!(dir.join("mecp_geometry.xyz").is_file());
    fs::remove_dir_all(dir)?;
    Ok(())
}
