//! Control-file and archive tests. Synthetic rates have units of s^-1.
use crate::advanced::HARTREE_TO_EV;
use super::*;

const MODEL: &str = r#"
initial = { S1 = 1.0 }
directory = "out"
times_s = [0.0, 0.1, 200.0]
[[channel]]
kind = "fluorescence"
from = "S1"
rate_per_s = 1.0
[[channel]]
kind = "isc"
from = "S1"
to = "T1"
rate_per_s = 3.0
[[channel]]
kind = "phosphorescence"
from = "T1"
rate_per_s = 2.0
[[channel]]
kind = "risc"
from = "T1"
to = "S1"
rate_per_s = 3.0
"#;

fn temporary(tag: &str) -> Result<PathBuf> {
    let d = std::env::temp_dir().join(format!("behemoth_k_{tag}_{}", std::process::id()));
    fs::create_dir(&d)?;
    Ok(d)
}

#[test]
fn pulse_file_and_csv() -> Result<()> {
    let dir = temporary("pulse")?;
    let file = dir.join("pulse.kinetics.toml");
    fs::write(&file, MODEL)?;
    run(file.to_str().unwrap(), false)?;
    let result: Value = serde_json::from_slice(&fs::read(dir.join("out/kinetics.json"))?)?;
    assert_eq!(result["trace"]["points"], 3);
    assert_eq!(result["channels"][1]["total"]["yield"], Value::Null);
    assert_eq!(result["channels"][3]["mark"], true);
    let fluorescence = &result["photons"]["fluorescence"];
    let k = |v: &Value| v.as_f64().unwrap();
    assert!((k(&fluorescence["total"]["yield"]) - 5. / 11.).abs() < 1e-14);
    assert!((k(&fluorescence["prompt"]["yield"]) - 0.25).abs() < 1e-14);
    assert!((k(&result["mean_survival_s"]) - 8. / 11.).abs() < 1e-14);
    let dat = fs::read_to_string(dir.join("out/kinetics.csv"))?;
    assert!(dat.contains("flux_isc_S1_T1_s-1") && dat.lines().count() == 4);
    fs::remove_dir_all(&dir)?;
    Ok(())
}

#[test]
fn network_catches_input_mistakes() -> Result<()> {
    for s in [
        MODEL.replace("T1", "S2"),
        MODEL.replace("initial = { S1", "initial = { S9"),
        MODEL.replace("rate_per_s = 3.0", "sigma_ev = 0.05"),
        MODEL.replace(
            "rate_per_s = 3.0",
            "rate_per_s = 3.0
archive='a'",
        ),
        MODEL.replace(
            "rate_per_s = 1.0",
            "rate_per_s = 1.0
sigma_ev=0.1",
        ),
        MODEL.replace("\"S1\"", "\"S,1\""),
        MODEL.replace("kind = \"risc\"", "kind = \"wrong\""),
        MODEL.replace(
            "[[channel]]",
            "[[channel]]
name='same'",
        ),
    ] {
        let job: Job = toml::from_str(&s)?;
        assert!(
            Network::read(&job, Path::new("."), Path::new("out")).is_err(),
            "{s}"
        );
    }
    Ok(())
}

/// A skipped rate, wrong spin, failed marker, inconsistent temperature,
/// duplicate linewidth or uncertified ladder must fail the whole import.
#[test]
fn typed_rate_archives() -> Result<()> {
    let d = temporary("arch")?;
    let jsonfile = d.join("vibronic.json");
    let status = d.join("adiabatic_status.json");
    let file = d.join("case.kinetics.toml");
    let ic = json!({"initial":"S1","final":"S0","release_ev":HARTREE_TO_EV*0.1,
        "initial_zpe_inclusive_eh":-10.0,"final_zpe_inclusive_eh":-10.1,"temperature_k":298.15,
        "rates":[{"rate_s-1":7.,"sigma_ev":0.05,"mesh_relative_change":0.,"quadrature_relative_bound":0.,"moment_error":0.},
                 {"rate_s-1":5.,"sigma_ev":0.02,"mesh_relative_change":0.,"quadrature_relative_bound":0.,"moment_error":0.}]});
    let v = json!({"excited":{"name":"S1","energy_eh":-10.01,"zpe_eh":0.01},
        "ground":{"name":"S0","energy_eh":-10.12,"zpe_eh":0.02},
        "electronic":{"energies":{"zero_zero":{"ev":HARTREE_TO_EV*0.1}}},
        "internal_conversion":ic,"qp_counts":[5,4],
        "correlation":{"emission":{"observable":"Einstein_A_s-1","temperature_k":298.15,"narrow_line_estimate":3.0,
            "threshold_bound":1e-5,"profile_integral":3.03}}});
    let model = r#"directory="analysis"
initial={S1=1.0}
[[channel]]
kind="fluorescence"
from="S1"
archive="vibronic.json"
[[channel]]
kind="ic"
from="S1"
archive="vibronic.json"
sigma_ev=0.05
"#;
    let try_read = |input: &str, archive: &Value| -> Result<()> {
        fs::write(&file, input)?;
        fs::write(&jsonfile, serde_json::to_vec(archive)?)?;
        run(file.to_str().unwrap(), false)
    };
    fs::write(
        &status,
        r#"{"task":"adiabatic","status":"failed","outputs":[]}"#,
    )?;
    assert!(try_read(model, &v).is_err());
    fs::write(
        &status,
        r#"{"task":"adiabatic","status":"complete","outputs":["vibronic.json"]}"#,
    )?;
    try_read(model, &v)?;
    let result: Value = serde_json::from_slice(&fs::read(d.join("analysis/kinetics.json"))?)?;
    assert!(
        (result["photons"]["fluorescence"]["total"]["yield"]
            .as_f64()
            .unwrap()
            - 0.3)
            .abs()
            < 1e-12
    );
    for input in [
        model.replace("sigma_ev=0.05", ""),
        model.replace("0.05", "0.1"),
        model.replace("S1", "S2"),
        format!(
            "temperature_k=0.0
{model}"
        ),
    ] {
        assert!(try_read(&input, &v).is_err());
    }
    let mut invalid = v.clone();
    invalid["internal_conversion"]["qp_counts"] = json!([6, 4]);
    assert!(try_read(model, &invalid).is_err());
    invalid = v.clone();
    invalid["internal_conversion"]["rates"][0]["moment_error"] = json!(0.01);
    assert!(try_read(model, &invalid).is_err());
    invalid = v.clone();
    invalid["correlation"]["emission"]["threshold_bound"] = json!(0.1);
    assert!(try_read(model, &invalid).is_err());
    invalid = v.clone();
    invalid["correlation"] = Value::Null;
    invalid["emission"] =
        json!({"observable":"Einstein_A_s-1","sum":1.0,"missing_rate_upper_bound_s-1":0.5});
    assert!(try_read(model, &invalid).is_err());
    fs::remove_dir_all(&d)?;
    Ok(())
}
