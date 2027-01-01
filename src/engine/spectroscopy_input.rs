//! Parse optical jobs after the electronic settings. Repeated state labels
//! must agree across sections irrespective of input order.
use super::{allow, boolean, number, BehemothInput, Calculation, Fields, Path, Task};
use crate::engine::{BandSolver, SpectroscopyOptions, VibrationalAnalysis};
use anyhow::{bail, ensure, Context, Result};

fn relaxation(v: &str) -> Result<bool> {
    match v.to_ascii_lowercase().as_str() {
        "input" => Ok(false),
        "optimize" => Ok(true),
        _ => bail!("choose input or optimize for the geometry"),
    }
}

/// Read the excited minimum or guess relative to the job. Keep its contents
/// in memory so that a later library call cannot pick up a changed XYZ file.
fn geometry(input: &BehemothInput, value: &str) -> Result<String> {
    let path = input
        .source_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(value.trim_matches('"'));
    std::fs::read_to_string(&path)
        .with_context(|| format!("cannot read excited_guess {}", path.display()))
}

pub(super) fn configure(job: &mut Calculation, input: &BehemothInput) -> Result<()> {
    let a = input.section("adiabatic").map(|s| &s.entries);
    let v = input.section("vibronic").map(|s| &s.entries);
    if !job.task.is_spectroscopy() {
        ensure!(
            a.is_none() && v.is_none(),
            "@adiabatic and @vibronic need a spectroscopy task"
        );
        return Ok(());
    }
    let mut s = job.spectroscopy_options();
    if let Some(f) = a {
        if job.task == Task::Raman {
            allow(f, "@adiabatic", &["ground", "max_cycles"])?;
        } else {
            allow(
                f,
                "@adiabatic",
                &[
                    "ground",
                    "excited",
                    "excited_guess",
                    "root",
                    "roots",
                    "follow",
                    "max_cycles",
                    "vibrations",
                ],
            )?;
        }
        if let Some(value) = f.get("ground") {
            s.optimize_ground = relaxation(value)?;
        }
        if let Some(value) = f.get("excited") {
            s.optimize_excited = relaxation(value)?;
        }
        if let Some(value) = f.get("excited_guess") {
            s.excited_guess = Some(geometry(input, value)?);
        }
        if let Some(value) = f.get("follow") {
            s.follow_overlap = match value.to_ascii_lowercase().as_str() {
                "overlap" => true,
                "index" => false,
                _ => bail!("follow must be overlap or index"),
            };
        }
        if let Some(n) = number(f, &["max_cycles"])? {
            ensure!(
                !input
                    .section("opt")
                    .is_some_and(|o| o.entries.contains_key("max_cycles")
                        || o.entries.contains_key("max_steps")),
                "specify max_cycles once"
            );
            job.control.optimization_steps = n;
        }
        if let Some(value) = f.get("vibrations") {
            let level = match value.to_ascii_lowercase().as_str() {
                "off" | "none" => VibrationalAnalysis::Off,
                "zpe" | "zero_point" => VibrationalAnalysis::ZeroPoint,
                "spectra" | "bands" => VibrationalAnalysis::Bands,
                _ => bail!("vibrations must be off, zpe or spectra"),
            };
            ensure!(
                job.task == Task::Adiabatic || level == s.vibrations,
                "conflicting optical job and vibrations setting"
            );
            s.vibrations = level;
        }
    }
    if job.task != Task::Raman {
        let x = job
            .excitations
            .as_mut()
            .context("spectroscopy requires TDDFT or TDA")?;
        if let Some(f) = a {
            if let Some(k) = number(f, &["root"])? {
                ensure!(
                    x.target.is_none_or(|i| i == k),
                    "conflicting root in @tddft and @adiabatic"
                );
                x.target = Some(k);
            }
            if let Some(n) = number(f, &["roots"])? {
                let specified = input
                    .section("tddft")
                    .or_else(|| input.section("tdhf"))
                    .is_some_and(|t| t.entries.contains_key("roots"));
                ensure!(
                    !specified || x.roots == n,
                    "conflicting roots in @tddft and @adiabatic"
                );
                x.roots = n;
            }
        }
        x.target.get_or_insert(1);
    }
    if let Some(f) = v {
        options(&mut s, f, job.task)?;
    }
    job.spectroscopy = Some(s);
    Ok(())
}

/// Sticks describe zero-temperature levels. A supplied temperature or
/// Gaussian broadening must be consumed by the correlation calculation.
fn options(s: &mut SpectroscopyOptions, f: &Fields, task: Task) -> Result<()> {
    if task == Task::Raman {
        allow(f, "@vibronic", &["field_au", "mode_step_au"])?;
    } else if s.vibrations == VibrationalAnalysis::ZeroPoint {
        allow(f, "@vibronic", &["step_bohr", "numerical_response"])?;
    } else {
        ensure!(
            s.vibrations == VibrationalAnalysis::Bands,
            "@vibronic requires vibrational analysis"
        );
        allow(
            f,
            "@vibronic",
            &[
                "step_bohr",
                "numerical_response",
                "max_quanta",
                "max_states",
                "herzberg_teller",
                "static_raman",
                "laser_ev",
                "hwhm_ev",
                "solver",
                "temperature_k",
                "gaussian_cm1",
                "half_span_cm1",
                "mode_step_au",
                "field_au",
            ],
        )?;
    }
    if let Some(v) = f.get("solver") {
        s.solver = match v.to_ascii_lowercase().as_str() {
            "sticks" => BandSolver::Sticks,
            "correlation" => BandSolver::Correlation,
            "both" => BandSolver::Both,
            _ => bail!("solver must be sticks, correlation or both"),
        };
    }
    if s.solver == BandSolver::Sticks {
        ensure!(
            !f.contains_key("gaussian_cm1") && !f.contains_key("half_span_cm1"),
            "profile settings require solver = correlation or both"
        );
    }
    ensure!(
        s.solver != BandSolver::Correlation
            || (!f.contains_key("max_quanta") && !f.contains_key("max_states")),
        "stick limits require solver = sticks or both"
    );
    if let Some(value) = f.get("herzberg_teller") {
        s.herzberg_teller = boolean(value)?;
    }
    if let Some(value) = f.get("static_raman") {
        s.static_raman = boolean(value)?;
    }
    ensure!(
        s.static_raman || (!f.contains_key("field_au") && !f.contains_key("mode_step_au")),
        "static field and mode steps require Raman activities"
    );
    if let Some(v) = f.get("laser_ev") {
        s.laser_ev = v
            .split(',')
            .map(|x| {
                x.trim()
                    .parse::<f64>()
                    .context("invalid laser energy in eV")
            })
            .collect::<Result<_>>()?;
    }
    if let Some(n) = number(f, &["max_quanta"])? {
        s.max_quanta = n;
    }
    if let Some(n) = number(f, &["max_states"])? {
        s.max_states = n;
    }
    if let Some(n) = number(f, &["temperature_k"])? {
        s.temperature_k = n;
    }
    if let Some(n) = number(f, &["gaussian_cm1"])? {
        s.gaussian_cm1 = n;
    }
    if let Some(value) = f.get("numerical_response") {
        s.numerical_response = boolean(value)?;
    }
    if let Some(n) = number(f, &["step_bohr"])? {
        s.step_bohr = n;
    }
    if let Some(n) = number(f, &["field_au"])? {
        s.field_au = n;
    }
    if let Some(n) = number(f, &["mode_step_au"])? {
        s.mode_step_au = n;
    }
    s.half_span_cm1 = number(f, &["half_span_cm1"])?;
    s.hwhm_ev = number(f, &["hwhm_ev"])?;
    Ok(())
}
