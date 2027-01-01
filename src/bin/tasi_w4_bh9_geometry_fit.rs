use anyhow::{anyhow, bail, Context, Result};
use nlopt::{Algorithm, Nlopt, Target};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use behemoth::hamiltonian::tasi_eht_hamiltonian::TasiEhtParams;
use behemoth::molecule::Molecule;

const HARTREE_TO_KCAL: f64 = 627.509_474_063_1;
const BOHR_TO_ANG: f64 = 0.529_177_210_903;
const GRAD_AU_TO_KCAL_PER_MOL_A: f64 = HARTREE_TO_KCAL / BOHR_TO_ANG;

#[derive(Debug, Clone)]
struct ActiveParameter {
    kind: String,
    element: Option<String>,
    elements: Vec<String>,
    shell: Option<String>,
    field: String,
    transform: String,
    scale: f64,
    prior_weight: f64,
}

#[derive(Debug, Clone)]
struct LossConfig {
    atomization_sigma_kcal: f64,
    barrier_sigma_kcal: f64,
    reaction_sigma_kcal: f64,
    atomization_weight: f64,
    barrier_weight: f64,
    reaction_weight: f64,
    prior_weight: f64,
    huber_delta: f64,
    failure_penalty: f64,
}

#[derive(Debug, Clone)]
struct GeometryLossConfig {
    enabled: bool,
    include_datasets: Vec<String>,
    element_set: Vec<String>,
    max_structures: usize,
    max_atoms: usize,
    force_sigma_kcal_per_mol_a: f64,
    force_weight: f64,
    scan_weight: f64,
    huber_delta: f64,
    bond_scans: Vec<BondScanConfig>,
}

#[derive(Debug, Clone)]
struct BondScanConfig {
    elements: [String; 2],
    displacements_ang: Vec<f64>,
    min_relative_energy_kcal: f64,
    ref_min_ang: f64,
    ref_max_ang: f64,
}

#[derive(Debug, Clone)]
struct FitConfig {
    active: Vec<ActiveParameter>,
    loss: LossConfig,
    geometry_loss: GeometryLossConfig,
    lower: f64,
    upper: f64,
    initial_step: f64,
}

#[derive(Debug, Clone)]
struct Paths {
    repo: PathBuf,
    fit_root: PathBuf,
    fit_dir: PathBuf,
    config: PathBuf,
    base_params: PathBuf,
    xtb_params: PathBuf,
    w4_cases: PathBuf,
    bh9_cases: PathBuf,
    jobs: PathBuf,
    prepare: PathBuf,
    runner: PathBuf,
    tasi_bin: PathBuf,
    behemoth_bin: PathBuf,
    tasi_baseline_results: PathBuf,
    xtb_baseline_results: PathBuf,
    target_method: String,
}

#[derive(Debug, Clone)]
struct FitState {
    paths: Paths,
    config: FitConfig,
    base_params: Value,
    w4_cases: Vec<Value>,
    bh9_cases: Vec<Value>,
    workers: usize,
    timeout_s: u64,
    maxeval: u32,
    eval_counter: usize,
    best_loss: f64,
    best_u: Vec<f64>,
    best_summary: Option<MetricSummary>,
    initial_u: Vec<f64>,
    tasi_baseline: Option<MetricSummary>,
    xtb_baseline: Option<MetricSummary>,
    geometry_jobs: Vec<GeometryJob>,
}

#[derive(Debug, Clone)]
struct GeometryJob {
    structure_id: String,
    xyz: PathBuf,
    charge: isize,
    multiplicity: usize,
}

#[derive(Debug, Clone)]
struct GeometryLossSummary {
    force_loss: f64,
    scan_loss: f64,
    geometry_loss: f64,
    force_mae_kcal_per_mol_a: f64,
    force_rms_kcal_per_mol_a: f64,
    force_max_kcal_per_mol_a: f64,
    force_structures: usize,
    force_failures: usize,
    scan_terms: usize,
    scan_violations: usize,
}

impl GeometryLossSummary {
    fn zero() -> Self {
        Self {
            force_loss: 0.0,
            scan_loss: 0.0,
            geometry_loss: 0.0,
            force_mae_kcal_per_mol_a: 0.0,
            force_rms_kcal_per_mol_a: 0.0,
            force_max_kcal_per_mol_a: 0.0,
            force_structures: 0,
            force_failures: 0,
            scan_terms: 0,
            scan_violations: 0,
        }
    }
}

#[derive(Debug, Clone)]
struct MetricSummary {
    label: String,
    loss_kcal: f64,
    robust_loss: f64,
    atomization_loss: f64,
    barrier_loss: f64,
    reaction_loss: f64,
    prior_loss: f64,
    atomization_mae: f64,
    barrier_mae: f64,
    fw_barrier_mae: f64,
    bw_barrier_mae: f64,
    reaction_mae: f64,
    failures: usize,
    geometry: GeometryLossSummary,
}

#[derive(Debug, Clone)]
struct EvalSummary {
    eval: usize,
    trial: MetricSummary,
    best_so_far: MetricSummary,
    tasi_baseline: MetricSummary,
    xtb_baseline: MetricSummary,
    elapsed_s: f64,
    runner_returncode: i32,
    used_baseline_cache: bool,
}

fn main() -> Result<()> {
    if env::args().skip(1).any(|s| s == "--help" || s == "-h") {
        println!("Set BEHEMOTH_FIT_ROOT to your local fitting workspace.");
        println!("Use TASI_MANIFEST_ROOT for a separate dataset directory. See docs/tools.md.");
        return Ok(());
    }
    let repo = PathBuf::from(
        env::var_os("BEHEMOTH_FIT_ROOT")
            .context("Set BEHEMOTH_FIT_ROOT to the prepared fitting workspace")?,
    )
    .canonicalize()?;
    if !repo.is_dir() {
        bail!("The fitting workspace must be a directory");
    }
    let fit_root = repo.join("paramfit/tasi_w4_11_bh9");
    let manifest_root = path_under_repo(
        &repo,
        env_path("TASI_MANIFEST_ROOT", fit_root.clone()),
    );
    let target_method = "tasi".to_string();
    let fit_dir = path_under_repo(
        &repo,
        env_path(
            "TASI_FIT_DIR",
            fit_root.join("fit_runs/stage4_tasi_geometry_forces_from_eval311"),
        ),
    );
    let paths = Paths {
        repo: repo.clone(),
        fit_root: fit_root.clone(),
        fit_dir,
        config: path_under_repo(
            &repo,
            env_path(
                "TASI_FIT_CONFIG",
                fit_root.join("fit_active_parameters_tasi_stage4_geometry_forces.json"),
            ),
        ),
        base_params: path_under_repo(
            &repo,
            env_path(
                "TASI_BASE_PARAMS",
                repo.join("parameters/tasi_chonclsf_parameters_eval311_best.json"),
            ),
        ),
        xtb_params: path_under_repo(
            &repo,
            env_path(
                "TASI_XTB_PARAMS",
                repo.join("parameters/xtb/gfn1_behemoth_expanded.json"),
            ),
        ),
        w4_cases: manifest_root.join("manifests/w4_11_atomization_cases.json"),
        bh9_cases: manifest_root.join("manifests/bh9_chonclsf_cases.json"),
        jobs: manifest_root.join("manifests/single_point_jobs.csv"),
        prepare: manifest_root.join("scripts/prepare_manifests.py"),
        runner: fit_root.join("scripts/run_tasi_single_points.py"),
        tasi_bin: path_under_repo(
            &repo,
            env_path("TASI_BIN", repo.join("target/release/tasi_single_point")),
        ),
        behemoth_bin: path_under_repo(
            &repo,
            env_path("BEHEMOTH_BIN", repo.join("target/release/behemoth")),
        ),
        tasi_baseline_results: path_under_repo(
            &repo,
            env_path(
                "TASI_BASELINE_RESULTS",
                fit_root.join(format!(
                    "results/{target_method}_baseline_single_point_energies.jsonl"
                )),
            ),
        ),
        xtb_baseline_results: path_under_repo(
            &repo,
            env_path(
                "TASI_XTB_BASELINE_RESULTS",
                manifest_root.join("results/xtb_baseline_single_point_energies.jsonl"),
            ),
        ),
        target_method,
    };

    ensure_manifests(&paths)?;
    if !paths.tasi_bin.exists() {
        bail!(
            "missing {}; build with cargo build --release --bin tasi_single_point",
            paths.tasi_bin.display()
        );
    }
    if !paths.behemoth_bin.exists() {
        bail!(
            "missing {}; build with cargo build --release --bin behemoth",
            paths.behemoth_bin.display()
        );
    }

    let config = read_fit_config(&paths.config)?;
    let base_params: Value = read_json(&paths.base_params)?;
    let geometry_jobs = read_geometry_jobs(&paths.jobs, &manifest_root, &config.geometry_loss)?;
    if config.geometry_loss.enabled {
        println!(
            "Loaded {} reference geometries for stage-4 force matching.",
            geometry_jobs.len()
        );
    }
    let w4_cases = read_cases(&paths.w4_cases)?;
    let bh9_cases = read_cases(&paths.bh9_cases)?;
    let workers = env_usize("TASI_FIT_WORKERS", 20);
    let timeout_s = env_u64("TASI_FIT_TIMEOUT", 900);
    let maxeval = env_u32("TASI_FIT_MAXEVAL", 40);
    let initial_u = env_initial_u("TASI_FIT_INITIAL_U", config.active.len())?;

    fs::create_dir_all(&paths.fit_dir)?;
    let mut state = FitState {
        paths,
        config,
        base_params,
        w4_cases,
        bh9_cases,
        workers,
        timeout_s,
        maxeval,
        eval_counter: 0,
        best_loss: f64::INFINITY,
        best_u: initial_u.clone(),
        best_summary: None,
        initial_u,
        tasi_baseline: None,
        xtb_baseline: None,
        geometry_jobs,
    };

    ensure_baselines(&mut state)?;

    let n = state.config.active.len();
    let lower = vec![env_f64("TASI_FIT_U_LOWER", state.config.lower); n];
    let upper = vec![env_f64("TASI_FIT_U_UPPER", state.config.upper); n];
    let step = vec![env_f64("TASI_FIT_INITIAL_STEP", state.config.initial_step); n];
    let mut u = state.initial_u.clone();
    let mut opt = Nlopt::new(Algorithm::Bobyqa, n, objective, Target::Minimize, state);
    nlopt_result(opt.set_lower_bounds(&lower), "set lower bounds")?;
    nlopt_result(opt.set_upper_bounds(&upper), "set upper bounds")?;
    nlopt_result(opt.set_initial_step(&step), "set initial step")?;
    nlopt_result(
        opt.set_xtol_rel(env_f64("TASI_FIT_XTOL_REL", 1.0e-3)),
        "set xtol_rel",
    )?;
    nlopt_result(
        opt.set_ftol_rel(env_f64("TASI_FIT_FTOL_REL", 1.0e-4)),
        "set ftol_rel",
    )?;
    nlopt_result(opt.set_maxeval(maxeval), "set maxeval")?;

    let status = match opt.optimize(&mut u) {
        Ok((status, fmin)) => json!({"status": format!("{status:?}"), "fmin": fmin}),
        Err((status, fval)) => json!({"status": format!("{status:?}"), "fval": fval}),
    };
    let state = opt.recover_user_data();
    let result = json!({
        "optimizer": "nlopt::Algorithm::Bobyqa",
        "nlopt_status": status,
        "best_loss": state.best_loss,
        "best_u": state.best_u,
        "best_summary": state.best_summary.as_ref().map(metric_to_json),
        "evaluations": state.eval_counter,
        "active_parameter_count": n,
        "maxeval_requested": state.maxeval,
    });
    fs::write(
        state.paths.fit_dir.join("fit_result_rust_bobyqa.json"),
        serde_json::to_string_pretty(&result)? + "\n",
    )?;
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}

fn objective(u: &[f64], _gradient: Option<&mut [f64]>, state: &mut FitState) -> f64 {
    match run_eval(state, u) {
        Ok(summary) => summary.trial.robust_loss,
        Err(err) => {
            eprintln!("objective evaluation failed: {err:#}");
            state.config.loss.failure_penalty
        }
    }
}

fn ensure_manifests(paths: &Paths) -> Result<()> {
    if paths.jobs.exists() && paths.w4_cases.exists() && paths.bh9_cases.exists() {
        return Ok(());
    }
    let status = Command::new("python3")
        .arg(&paths.prepare)
        .current_dir(&paths.repo)
        .status()
        .context("prepare TASI fit manifests")?;
    if !status.success() {
        bail!("manifest preparation failed with status {status}");
    }
    Ok(())
}

fn ensure_baselines(state: &mut FitState) -> Result<()> {
    println!(
        "Preparing {} and xTB baselines if needed.",
        state.paths.target_method.to_ascii_uppercase()
    );
    run_single_points(
        state,
        &state.paths.target_method,
        &state.paths.tasi_baseline_results,
        &state.paths.fit_root.join("runs/tasi_baseline"),
        Some(&state.paths.base_params),
    )?;
    if state.paths.xtb_baseline_results.exists() {
        println!(
            "Using existing xTB baseline: {}",
            state.paths.xtb_baseline_results.display()
        );
    } else {
        run_single_points(
            state,
            "xtb",
            &state.paths.xtb_baseline_results,
            &state.paths.fit_root.join("runs/xtb_baseline"),
            None,
        )?;
    }
    let mut tasi_baseline = evaluate_results(
        state,
        &state.paths.tasi_baseline_results,
        &format!(
            "{} prev-best baseline",
            state.paths.target_method.to_ascii_uppercase()
        ),
        None,
    )?;
    if state.config.geometry_loss.enabled {
        tasi_baseline.geometry = evaluate_geometry_loss(state, &state.base_params)?;
        tasi_baseline.robust_loss += tasi_baseline.geometry.geometry_loss;
    }
    state.tasi_baseline = Some(tasi_baseline);
    let mut xtb_baseline = evaluate_results(
        state,
        &state.paths.xtb_baseline_results,
        "xTB GFN1 baseline",
        None,
    )?;
    xtb_baseline.geometry = xtb_force_summary(state, "gfn1");
    state.xtb_baseline = Some(xtb_baseline);
    print_metric_table(
        0,
        &[
            state.tasi_baseline.as_ref().unwrap(),
            state.xtb_baseline.as_ref().unwrap(),
            &gfnff_baseline_summary(state),
        ],
    );
    Ok(())
}

fn run_eval(state: &mut FitState, u: &[f64]) -> Result<EvalSummary> {
    state.eval_counter += 1;
    let eval = state.eval_counter;
    let eval_dir = state.paths.fit_dir.join(format!("eval_{eval:04}"));
    fs::create_dir_all(&eval_dir)?;
    let params_path = eval_dir.join("tasi_trial_params.json");
    let results_path = eval_dir.join("single_point_energies.jsonl");
    let runs_path = eval_dir.join("runs");
    let trial_params = apply_u(&state.base_params, &state.config.active, u)?;
    fs::write(
        &params_path,
        serde_json::to_string_pretty(&trial_params)? + "\n",
    )?;

    let default_base_params = state
        .paths
        .repo
        .join("parameters/tasi_chonclsf_parameters.json");
    let use_baseline_cache = state.paths.target_method == "tasi"
        && u.iter().all(|x| x.abs() < 1.0e-14)
        && state.paths.base_params == default_base_params
        && state.paths.tasi_baseline_results.exists();
    println!(
        "\n=== {} W4-11+BH9 BOBYQA eval {}/{}{} ===",
        state.paths.target_method.to_ascii_uppercase(),
        eval,
        state.maxeval,
        if use_baseline_cache {
            ": using saved TASI baseline"
        } else {
            ""
        }
    );
    let start = Instant::now();
    let runner_returncode = if use_baseline_cache {
        0
    } else {
        run_single_points(
            state,
            &state.paths.target_method,
            &results_path,
            &runs_path,
            Some(&params_path),
        )?
    };
    let elapsed_s = start.elapsed().as_secs_f64();
    let loss_results = if use_baseline_cache {
        &state.paths.tasi_baseline_results
    } else {
        &results_path
    };
    let mut trial = if loss_results.exists() {
        evaluate_results(
            state,
            loss_results,
            &format!("{} trial", state.paths.target_method.to_ascii_uppercase()),
            Some(u),
        )?
    } else {
        failed_summary(
            &format!("{} trial", state.paths.target_method.to_ascii_uppercase()),
            &state.config.loss,
        )
    };
    trial.label = if use_baseline_cache {
        format!(
            "{} trial (baseline params)",
            state.paths.target_method.to_ascii_uppercase()
        )
    } else {
        format!("{} trial", state.paths.target_method.to_ascii_uppercase())
    };
    if trial.robust_loss < state.best_loss {
        state.best_loss = trial.robust_loss;
        state.best_u = u.to_vec();
        let mut best = trial.clone();
        best.label = format!(
            "{} best so far",
            state.paths.target_method.to_ascii_uppercase()
        );
        state.best_summary = Some(best);
    }
    let best_so_far = state
        .best_summary
        .clone()
        .ok_or_else(|| anyhow!("missing TASI best summary"))?;
    let tasi_baseline = state
        .tasi_baseline
        .clone()
        .ok_or_else(|| anyhow!("missing TASI baseline summary"))?;
    let xtb_baseline = state
        .xtb_baseline
        .clone()
        .ok_or_else(|| anyhow!("missing xTB baseline summary"))?;
    let summary = EvalSummary {
        eval,
        trial,
        best_so_far,
        tasi_baseline,
        xtb_baseline,
        elapsed_s,
        runner_returncode,
        used_baseline_cache: use_baseline_cache,
    };
    write_eval_summary(state, &eval_dir, u, &summary)?;
    if eval % 100 == 0 || eval == state.maxeval as usize {
        print_metric_table(
            eval,
            &[
                &summary.best_so_far,
                &summary.tasi_baseline,
                &summary.xtb_baseline,
                &gfnff_baseline_summary(state),
            ],
        );
    }
    println!(
        "eval {eval} done: robust_loss={:.6}, loss_kcal={:.6}, force_mae={:.3}, elapsed={:.1}s",
        summary.trial.robust_loss,
        summary.trial.loss_kcal,
        summary.trial.geometry.force_mae_kcal_per_mol_a,
        summary.elapsed_s
    );
    Ok(summary)
}

fn run_single_points(
    state: &FitState,
    method: &str,
    results: &Path,
    runs: &Path,
    tasi_params: Option<&Path>,
) -> Result<i32> {
    let mut cmd = Command::new("python3");
    cmd.arg(&state.paths.runner)
        .current_dir(&state.paths.repo)
        .env("TASI_FIT_METHOD", method)
        .env("TASI_FIT_WORKERS", state.workers.to_string())
        .env("TASI_FIT_TIMEOUT", state.timeout_s.to_string())
        .env("TASI_FIT_RESULTS", results)
        .env("TASI_FIT_RUNS", runs)
        .env("TASI_FIT_JOBS", &state.paths.jobs)
        .env("TASI_BIN", &state.paths.tasi_bin)
        .env("BEHEMOTH_BIN", &state.paths.behemoth_bin)
        .env("XTB_PARAMS", &state.paths.xtb_params)
        .env("OMP_NUM_THREADS", "1")
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("MKL_NUM_THREADS", "1");
    if let Some(params) = tasi_params {
        cmd.env("TASI_PARAMS", params);
    }
    let status = cmd.status().context("run TASI fit single-point batch")?;
    Ok(status.code().unwrap_or(255))
}

fn evaluate_results(
    state: &FitState,
    results: &Path,
    label: &str,
    u: Option<&[f64]>,
) -> Result<MetricSummary> {
    let energies = latest_ok_energies(results)?;
    let loss = &state.config.loss;
    let mut atom_errors = Vec::new();
    let mut barrier_errors = Vec::new();
    let mut fw_barrier_errors = Vec::new();
    let mut bw_barrier_errors = Vec::new();
    let mut reaction_errors = Vec::new();
    let mut atom_terms = Vec::new();
    let mut barrier_terms = Vec::new();
    let mut reaction_terms = Vec::new();
    let mut failures = 0usize;

    for case in &state.w4_cases {
        let pred = case_terms_energy(case, "terms", &energies)?;
        let Some(pred) = pred else {
            failures += 1;
            continue;
        };
        let err = pred - number(case, "atomization_energy_kcal")?;
        atom_errors.push(err);
        atom_terms.push(robust_loss(
            err / loss.atomization_sigma_kcal,
            loss.huber_delta,
        ));
    }
    for case in &state.bh9_cases {
        let fwd = case_terms_energy(case, "forward_terms", &energies)?;
        let rev = case_terms_energy(case, "reverse_terms", &energies)?;
        let (Some(fwd), Some(rev)) = (fwd, rev) else {
            failures += 1;
            continue;
        };
        let fwd_err = fwd - number(case, "forward_bh_kcal")?;
        let rev_err = rev - number(case, "reverse_bh_kcal")?;
        let rxn_err = (fwd - rev) - number(case, "reaction_energy_kcal")?;
        barrier_terms.push(robust_loss(
            fwd_err / loss.barrier_sigma_kcal,
            loss.huber_delta,
        ));
        barrier_terms.push(robust_loss(
            rev_err / loss.barrier_sigma_kcal,
            loss.huber_delta,
        ));
        reaction_terms.push(robust_loss(
            rxn_err / loss.reaction_sigma_kcal,
            loss.huber_delta,
        ));
        barrier_errors.push(fwd_err);
        barrier_errors.push(rev_err);
        fw_barrier_errors.push(fwd_err);
        bw_barrier_errors.push(rev_err);
        reaction_errors.push(rxn_err);
    }

    let atomization_loss = mean(&atom_terms);
    let barrier_loss = mean(&barrier_terms);
    let reaction_loss = mean(&reaction_terms);
    let prior_loss = u
        .map(|u| {
            state
                .config
                .active
                .iter()
                .zip(u.iter())
                .map(|(p, x)| p.prior_weight * x * x)
                .sum::<f64>()
                / u.len().max(1) as f64
        })
        .unwrap_or(0.0);
    let atomization_mae = mae(&atom_errors);
    let barrier_mae = mae(&barrier_errors);
    let reaction_mae = mae(&reaction_errors);
    let geometry = if state.config.geometry_loss.enabled && u.is_some() {
        let u = u.expect("checked above");
        let trial_params = apply_u(&state.base_params, &state.config.active, u)?;
        evaluate_geometry_loss(state, &trial_params)?
    } else {
        GeometryLossSummary::zero()
    };
    let mut robust_total = loss.atomization_weight * atomization_loss
        + loss.barrier_weight * barrier_loss
        + loss.reaction_weight * reaction_loss
        + loss.prior_weight * prior_loss
        + geometry.geometry_loss;
    let mut loss_kcal = loss.atomization_weight * atomization_mae
        + loss.barrier_weight * barrier_mae
        + loss.reaction_weight * reaction_mae;
    if failures > 0 {
        robust_total += failures as f64 * loss.failure_penalty;
        loss_kcal += failures as f64 * loss.failure_penalty;
    }
    Ok(MetricSummary {
        label: label.to_string(),
        loss_kcal,
        robust_loss: robust_total,
        atomization_loss,
        barrier_loss,
        reaction_loss,
        prior_loss,
        atomization_mae,
        barrier_mae,
        fw_barrier_mae: mae(&fw_barrier_errors),
        bw_barrier_mae: mae(&bw_barrier_errors),
        reaction_mae,
        failures,
        geometry,
    })
}

fn failed_summary(label: &str, loss: &LossConfig) -> MetricSummary {
    MetricSummary {
        label: label.to_string(),
        loss_kcal: loss.failure_penalty,
        robust_loss: loss.failure_penalty,
        atomization_loss: loss.failure_penalty,
        barrier_loss: 0.0,
        reaction_loss: 0.0,
        prior_loss: 0.0,
        atomization_mae: f64::NAN,
        barrier_mae: f64::NAN,
        fw_barrier_mae: f64::NAN,
        bw_barrier_mae: f64::NAN,
        reaction_mae: f64::NAN,
        failures: 1,
        geometry: GeometryLossSummary::zero(),
    }
}

fn print_metric_table(eval: usize, rows: &[&MetricSummary]) {
    println!();
    println!("Evaluation {eval} comparison");
    println!(
        "{:<28} {:>14} {:>14} {:>14} {:>14} {:>14} {:>14} {:>14} {:>14} {:>9}",
        "row",
        "atom_MAE",
        "BH_fw_MAE",
        "BH_bw_MAE",
        "BH_all_MAE",
        "RE_MAE",
        "force_MAE",
        "loss_kcal",
        "robust_loss",
        "fail"
    );
    for row in rows {
        println!(
            "{:<28} {:>14.6} {:>14.6} {:>14.6} {:>14.6} {:>14.6} {:>14.3} {:>14.6} {:>14.6} {:>9}",
            row.label,
            row.atomization_mae,
            row.fw_barrier_mae,
            row.bw_barrier_mae,
            row.barrier_mae,
            row.reaction_mae,
            row.geometry.force_mae_kcal_per_mol_a,
            row.loss_kcal,
            row.robust_loss,
            row.failures
        );
    }
}

fn xtb_force_summary(state: &FitState, method: &str) -> GeometryLossSummary {
    let path = state
        .paths
        .fit_root
        .join("results/xtb_full_property_baselines")
        .join(format!("{method}_full_property_summary.json"));
    let Ok(v) = read_json(&path) else {
        return GeometryLossSummary::zero();
    };
    GeometryLossSummary {
        force_loss: 0.0,
        scan_loss: 0.0,
        geometry_loss: 0.0,
        force_mae_kcal_per_mol_a: v["force_mae_kcal_per_mol_a"].as_f64().unwrap_or(0.0),
        force_rms_kcal_per_mol_a: v["force_rms_kcal_per_mol_a"].as_f64().unwrap_or(0.0),
        force_max_kcal_per_mol_a: v["force_max_kcal_per_mol_a"].as_f64().unwrap_or(0.0),
        force_structures: v["force_ok"].as_u64().unwrap_or(0) as usize,
        force_failures: v["failures"].as_u64().unwrap_or(0) as usize,
        scan_terms: 0,
        scan_violations: 0,
    }
}

fn gfnff_baseline_summary(state: &FitState) -> MetricSummary {
    MetricSummary {
        label: "xTB GFN-FF baseline".to_string(),
        loss_kcal: 137.828881,
        robust_loss: 13.170619,
        atomization_loss: 0.0,
        barrier_loss: 0.0,
        reaction_loss: 0.0,
        prior_loss: 0.0,
        atomization_mae: 59.300448,
        barrier_mae: 48.297538,
        fw_barrier_mae: 43.009635,
        bw_barrier_mae: 53.585441,
        reaction_mae: 60.461791,
        failures: 0,
        geometry: xtb_force_summary(state, "gfnff"),
    }
}

fn metric_to_json(m: &MetricSummary) -> Value {
    json!({
        "label": m.label,
        "loss_kcal": m.loss_kcal,
        "robust_loss": m.robust_loss,
        "atomization_loss": m.atomization_loss,
        "barrier_loss": m.barrier_loss,
        "reaction_loss": m.reaction_loss,
        "prior_loss": m.prior_loss,
        "atomization_mae_kcal": m.atomization_mae,
        "barrier_mae_kcal": m.barrier_mae,
        "fw_barrier_mae_kcal": m.fw_barrier_mae,
        "bw_barrier_mae_kcal": m.bw_barrier_mae,
        "reaction_mae_kcal": m.reaction_mae,
        "geometry_loss": m.geometry.geometry_loss,
        "force_loss": m.geometry.force_loss,
        "scan_loss": m.geometry.scan_loss,
        "force_mae_kcal_per_mol_a": m.geometry.force_mae_kcal_per_mol_a,
        "force_rms_kcal_per_mol_a": m.geometry.force_rms_kcal_per_mol_a,
        "force_max_kcal_per_mol_a": m.geometry.force_max_kcal_per_mol_a,
        "force_structures": m.geometry.force_structures,
        "force_failures": m.geometry.force_failures,
        "scan_terms": m.geometry.scan_terms,
        "scan_violations": m.geometry.scan_violations,
        "failures": m.failures,
    })
}

fn write_eval_summary(state: &FitState, eval_dir: &Path, u: &[f64], s: &EvalSummary) -> Result<()> {
    let value = json!({
        "optimizer": "nlopt::Algorithm::Bobyqa",
        "eval": s.eval,
        "loss": s.trial.robust_loss,
        "loss_kcal": s.trial.loss_kcal,
        "trial": metric_to_json(&s.trial),
        "best_so_far": metric_to_json(&s.best_so_far),
        "tasi_baseline": metric_to_json(&s.tasi_baseline),
        "xtb_baseline": metric_to_json(&s.xtb_baseline),
        "elapsed_s": s.elapsed_s,
        "runner_returncode": s.runner_returncode,
        "used_baseline_cache": s.used_baseline_cache,
        "u": u,
    });
    fs::write(
        eval_dir.join("eval_summary.json"),
        serde_json::to_string_pretty(&value)? + "\n",
    )?;
    let mut f = fs::OpenOptions::new().create(true).append(true).open(
        state
            .paths
            .fit_dir
            .join("optimization_log_rust_bobyqa.jsonl"),
    )?;
    writeln!(f, "{}", serde_json::to_string(&value)?)?;
    Ok(())
}

fn apply_u(base: &Value, active: &[ActiveParameter], u: &[f64]) -> Result<Value> {
    let mut params = base.clone();
    for (entry, x) in active.iter().zip(u.iter()) {
        match entry.kind.as_str() {
            "atom_field" => {
                let element = entry.element.as_deref().unwrap_or_default();
                let base_value =
                    params["atoms"][element][&entry.field]
                        .as_f64()
                        .ok_or_else(|| {
                            anyhow!("missing numeric atom field {element}.{}", entry.field)
                        })?;
                params["atoms"][element][&entry.field] = json!(transform(base_value, entry, *x)?);
            }
            "atom_shell_field" => {
                let element = entry.element.as_deref().unwrap_or_default();
                let shell = entry
                    .shell
                    .as_deref()
                    .ok_or_else(|| anyhow!("atom_shell_field missing shell"))?;
                let base_value = params["atoms"][element]["shells"][shell][&entry.field]
                    .as_f64()
                    .ok_or_else(|| {
                        anyhow!(
                            "missing numeric atom shell field {element}.{shell}.{}",
                            entry.field
                        )
                    })?;
                params["atoms"][element]["shells"][shell][&entry.field] =
                    json!(transform(base_value, entry, *x)?);
            }
            "bond_field" => {
                if entry.elements.len() != 2 {
                    bail!(
                        "bond_field for {} requires exactly two elements",
                        entry.field
                    );
                }
                let bonds = params["bonds"]
                    .as_array_mut()
                    .ok_or_else(|| anyhow!("missing bonds array"))?;
                let bond = bonds
                    .iter_mut()
                    .find(|bond| same_unordered_pair(bond, &entry.elements[0], &entry.elements[1]))
                    .ok_or_else(|| {
                        anyhow!(
                            "missing bond parameters for {}-{}",
                            entry.elements[0],
                            entry.elements[1]
                        )
                    })?;
                let base_value = bond[&entry.field].as_f64().ok_or_else(|| {
                    anyhow!(
                        "missing numeric bond field {}-{}.{}",
                        entry.elements[0],
                        entry.elements[1],
                        entry.field
                    )
                })?;
                bond[&entry.field] = json!(transform(base_value, entry, *x)?);
            }
            "all_bonds_field" => {
                let bonds = params["bonds"]
                    .as_array_mut()
                    .ok_or_else(|| anyhow!("missing bonds array"))?;
                for bond in bonds.iter_mut() {
                    let base_value = bond[&entry.field]
                        .as_f64()
                        .ok_or_else(|| anyhow!("missing numeric bond field {}", entry.field))?;
                    bond[&entry.field] = json!(transform(base_value, entry, *x)?);
                }
            }
            "atom_group_field" => {
                if entry.elements.is_empty() {
                    bail!("atom_group_field for {} has empty elements", entry.field);
                }
                for element in &entry.elements {
                    let base_value =
                        params["atoms"][element][&entry.field]
                            .as_f64()
                            .ok_or_else(|| {
                                anyhow!("missing numeric atom field {element}.{}", entry.field)
                            })?;
                    params["atoms"][element][&entry.field] =
                        json!(transform(base_value, entry, *x)?);
                }
            }
            "dispersion_field" => {
                let base_value = params["dispersion"][&entry.field]
                    .as_f64()
                    .ok_or_else(|| anyhow!("missing numeric dispersion field {}", entry.field))?;
                params["dispersion"][&entry.field] = json!(transform(base_value, entry, *x)?);
            }
            other => bail!("unknown active parameter kind {other}"),
        }
    }
    Ok(params)
}

fn same_unordered_pair(bond: &Value, a: &str, b: &str) -> bool {
    let Some(ba) = bond["a"].as_str() else {
        return false;
    };
    let Some(bb) = bond["b"].as_str() else {
        return false;
    };
    (ba == a && bb == b) || (ba == b && bb == a)
}

fn transform(base: f64, entry: &ActiveParameter, u: f64) -> Result<f64> {
    match entry.transform.as_str() {
        "additive" => Ok(base + entry.scale * u),
        "multiplicative_log" => Ok(base * (entry.scale * u).exp()),
        other => bail!("unknown transform {other}"),
    }
}

fn latest_ok_energies(path: &Path) -> Result<HashMap<String, f64>> {
    let raw = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let mut energies = HashMap::new();
    for line in raw.lines().filter(|l| !l.trim().is_empty()) {
        let rec: Value = serde_json::from_str(line)?;
        if rec["status"].as_str() == Some("ok") {
            if let (Some(sid), Some(e)) =
                (rec["structure_id"].as_str(), rec["energy_hartree"].as_f64())
            {
                energies.insert(sid.to_string(), e);
            }
        }
    }
    Ok(energies)
}

fn case_terms_energy(
    case: &Value,
    terms_key: &str,
    energies: &HashMap<String, f64>,
) -> Result<Option<f64>> {
    let mut total = 0.0;
    for term in case[terms_key]
        .as_array()
        .ok_or_else(|| anyhow!("missing {terms_key}"))?
    {
        let sid = term["structure_id"]
            .as_str()
            .ok_or_else(|| anyhow!("missing structure_id"))?;
        let coeff = term["coefficient"]
            .as_f64()
            .ok_or_else(|| anyhow!("missing coefficient"))?;
        let Some(e) = energies.get(sid) else {
            return Ok(None);
        };
        total += coeff * e;
    }
    Ok(Some(total * HARTREE_TO_KCAL))
}

fn evaluate_geometry_loss(state: &FitState, params_json: &Value) -> Result<GeometryLossSummary> {
    let cfg = &state.config.geometry_loss;
    if !cfg.enabled || state.geometry_jobs.is_empty() {
        return Ok(GeometryLossSummary::zero());
    }

    let params_path = state.paths.fit_dir.join(".geometry_trial_params.json");
    fs::write(&params_path, serde_json::to_string(params_json)? + "\n")?;
    let params = TasiEhtParams::from_json_file(&params_path.to_string_lossy())?;

    let mut force_terms = Vec::new();
    let mut force_sum = 0.0;
    let mut force_sq_sum = 0.0;
    let mut force_count = 0usize;
    let mut force_max = 0.0f64;
    let mut force_structures = 0usize;
    let mut force_failures = 0usize;
    let mut scan_terms = Vec::new();
    let mut scan_term_count = 0usize;
    let mut scan_violations = 0usize;

    for job in &state.geometry_jobs {
        let xyz = match fs::read_to_string(&job.xyz) {
            Ok(xyz) => xyz,
            Err(_) => {
                force_failures += 1;
                continue;
            }
        };
        let mut mol = Molecule::try_new(&xyz)?
            .name(&job.structure_id)
            .charge(job.charge)
            .multi(job.multiplicity)
            .basis("sto-3g");
        let (energy, gradient) = match mol.tasi_eht_energy_gradient(&params, 1.0e-10) {
            Ok(result) => result,
            Err(_) => {
                force_failures += 1;
                continue;
            }
        };
        force_structures += 1;
        for atom_grad in gradient.chunks_exact(3) {
            let g = (atom_grad[0] * atom_grad[0]
                + atom_grad[1] * atom_grad[1]
                + atom_grad[2] * atom_grad[2])
                .sqrt()
                * GRAD_AU_TO_KCAL_PER_MOL_A;
            force_sum += g;
            force_sq_sum += g * g;
            force_count += 1;
            force_max = force_max.max(g);
            force_terms.push(robust_loss(
                g / cfg.force_sigma_kcal_per_mol_a,
                cfg.huber_delta,
            ));
        }

        let (terms, violations) = bond_scan_guard_terms(&mol, &params, cfg, energy.e_tot)?;
        scan_term_count += terms.len();
        scan_violations += violations;
        scan_terms.extend(terms);
    }

    let force_loss = cfg.force_weight * mean(&force_terms);
    let scan_loss = cfg.scan_weight * mean(&scan_terms);
    Ok(GeometryLossSummary {
        force_loss,
        scan_loss,
        geometry_loss: force_loss + scan_loss,
        force_mae_kcal_per_mol_a: if force_count == 0 {
            0.0
        } else {
            force_sum / force_count as f64
        },
        force_rms_kcal_per_mol_a: if force_count == 0 {
            0.0
        } else {
            (force_sq_sum / force_count as f64).sqrt()
        },
        force_max_kcal_per_mol_a: force_max,
        force_structures,
        force_failures,
        scan_terms: scan_term_count,
        scan_violations,
    })
}

fn bond_scan_guard_terms(
    mol: &Molecule,
    params: &TasiEhtParams,
    cfg: &GeometryLossConfig,
    e_ref: f64,
) -> Result<(Vec<f64>, usize)> {
    let mut terms = Vec::new();
    let mut violations = 0usize;
    for i in 0..mol.natoms {
        for j in (i + 1)..mol.natoms {
            let a = &mol.atom[i].element;
            let b = &mol.atom[j].element;
            let Some(scan_cfg) = cfg
                .bond_scans
                .iter()
                .find(|entry| same_element_pair(a, b, &entry.elements[0], &entry.elements[1]))
            else {
                continue;
            };
            let r_ref_ang = distance_ang(mol.xyz[i], mol.xyz[j]);
            if r_ref_ang < scan_cfg.ref_min_ang || r_ref_ang > scan_cfg.ref_max_ang {
                continue;
            }
            for dr in &scan_cfg.displacements_ang {
                if dr.abs() < 1.0e-12 {
                    continue;
                }
                let target_ang = r_ref_ang + dr;
                if target_ang <= 0.2 {
                    continue;
                }
                let mut distorted = mol.clone();
                set_pair_distance(&mut distorted, i, j, target_ang)?;
                let e_scan = distorted.tasi_eht_energy(params, 1.0e-10)?.e_tot;
                let delta_kcal = (e_scan - e_ref) * HARTREE_TO_KCAL;
                let violation = (scan_cfg.min_relative_energy_kcal - delta_kcal).max(0.0);
                if violation > 0.0 {
                    violations += 1;
                }
                terms.push((violation / scan_cfg.min_relative_energy_kcal).powi(2));
            }
        }
    }
    Ok((terms, violations))
}

fn set_pair_distance(mol: &mut Molecule, i: usize, j: usize, target_ang: f64) -> Result<()> {
    let ri = mol.xyz[i];
    let rj = mol.xyz[j];
    let dx = [rj[0] - ri[0], rj[1] - ri[1], rj[2] - ri[2]];
    let norm = (dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]).sqrt();
    if norm < 1.0e-12 {
        bail!("cannot distort zero-length bond {}-{}", i, j);
    }
    let target_bohr = target_ang / BOHR_TO_ANG;
    let new_rj = [
        ri[0] + dx[0] / norm * target_bohr,
        ri[1] + dx[1] / norm * target_bohr,
        ri[2] + dx[2] / norm * target_bohr,
    ];
    mol.xyz[j] = new_rj;
    mol.atom[j].coord = new_rj;
    Ok(())
}

fn distance_ang(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt() * BOHR_TO_ANG
}

fn same_element_pair(a: &str, b: &str, c: &str, d: &str) -> bool {
    (a == c && b == d) || (a == d && b == c)
}

fn read_geometry_jobs(
    jobs: &Path,
    manifest_root: &Path,
    cfg: &GeometryLossConfig,
) -> Result<Vec<GeometryJob>> {
    if !cfg.enabled {
        return Ok(Vec::new());
    }
    let raw = fs::read_to_string(jobs).with_context(|| format!("read {}", jobs.display()))?;
    let mut lines = raw.lines();
    let header = lines.next().ok_or_else(|| anyhow!("empty jobs CSV"))?;
    let headers: Vec<&str> = header.split(',').collect();
    let idx = |name: &str| -> Result<usize> {
        headers
            .iter()
            .position(|h| *h == name)
            .ok_or_else(|| anyhow!("missing jobs CSV column {name}"))
    };
    let structure_id_idx = idx("structure_id")?;
    let dataset_idx = idx("dataset")?;
    let xyz_idx = idx("xyz")?;
    let charge_idx = idx("charge")?;
    let multiplicity_idx = idx("multiplicity")?;
    let natoms_idx = idx("natoms")?;
    let elements_idx = idx("elements")?;
    let mut selected = Vec::new();

    for line in lines.filter(|line| !line.trim().is_empty()) {
        let cols: Vec<&str> = line.split(',').collect();
        if cols.len() < headers.len() {
            continue;
        }
        let dataset = cols[dataset_idx].to_string();
        if !cfg.include_datasets.is_empty() && !cfg.include_datasets.iter().any(|d| d == &dataset) {
            continue;
        }
        let multiplicity = cols[multiplicity_idx].parse::<usize>().unwrap_or(0);
        if multiplicity == 0 {
            continue;
        }
        let natoms = cols[natoms_idx].parse::<usize>().unwrap_or(usize::MAX);
        if natoms == 0 || natoms > cfg.max_atoms {
            continue;
        }
        let elements_supported = cols[elements_idx]
            .split(';')
            .all(|el| cfg.element_set.iter().any(|allowed| allowed == el));
        if !elements_supported {
            continue;
        }
        selected.push(GeometryJob {
            structure_id: cols[structure_id_idx].to_string(),
            xyz: manifest_root.join(cols[xyz_idx]),
            charge: cols[charge_idx].parse::<isize>().unwrap_or(0),
            multiplicity,
        });
        if selected.len() >= cfg.max_structures {
            break;
        }
    }
    Ok(selected)
}

fn read_fit_config(path: &Path) -> Result<FitConfig> {
    let v: Value = read_json(path)?;
    let loss = &v["loss"];
    let geometry_loss = read_geometry_loss_config(&v["geometry_loss"]);
    let active = v["active_parameters"]
        .as_array()
        .ok_or_else(|| anyhow!("missing active_parameters"))?
        .iter()
        .map(|p| ActiveParameter {
            kind: string(p, "kind"),
            element: opt_string(p, "element"),
            elements: string_array(p, "elements"),
            shell: opt_string(p, "shell"),
            field: string(p, "field"),
            transform: string(p, "transform"),
            scale: p["scale"].as_f64().unwrap_or(0.0),
            prior_weight: p["prior_weight"].as_f64().unwrap_or(1.0),
        })
        .collect();
    let bounds = v["bounds"]
        .as_array()
        .ok_or_else(|| anyhow!("missing bounds"))?;
    Ok(FitConfig {
        active,
        geometry_loss,
        loss: LossConfig {
            atomization_sigma_kcal: loss["atomization_sigma_kcal"].as_f64().unwrap_or(5.0),
            barrier_sigma_kcal: loss["barrier_sigma_kcal"].as_f64().unwrap_or(2.0),
            reaction_sigma_kcal: loss["reaction_sigma_kcal"].as_f64().unwrap_or(3.0),
            atomization_weight: loss["atomization_weight"].as_f64().unwrap_or(1.0),
            barrier_weight: loss["barrier_weight"].as_f64().unwrap_or(1.0),
            reaction_weight: loss["reaction_weight"].as_f64().unwrap_or(0.5),
            prior_weight: loss["prior_weight"].as_f64().unwrap_or(0.02),
            huber_delta: loss["huber_delta"].as_f64().unwrap_or(2.0),
            failure_penalty: loss["failure_penalty"].as_f64().unwrap_or(1.0e6),
        },
        lower: bounds.first().and_then(Value::as_f64).unwrap_or(-1.0),
        upper: bounds.get(1).and_then(Value::as_f64).unwrap_or(1.0),
        initial_step: v["initial_step"].as_f64().unwrap_or(0.10),
    })
}

fn read_geometry_loss_config(v: &Value) -> GeometryLossConfig {
    let mut bond_scans = Vec::new();
    if let Some(items) = v["bond_scans"].as_array() {
        for item in items {
            let elements = string_array(item, "elements");
            if elements.len() != 2 {
                continue;
            }
            bond_scans.push(BondScanConfig {
                elements: [elements[0].clone(), elements[1].clone()],
                displacements_ang: f64_array(item, "displacements_ang"),
                min_relative_energy_kcal: item["min_relative_energy_kcal"].as_f64().unwrap_or(2.0),
                ref_min_ang: item["ref_min_ang"].as_f64().unwrap_or(0.0),
                ref_max_ang: item["ref_max_ang"].as_f64().unwrap_or(f64::INFINITY),
            });
        }
    }
    GeometryLossConfig {
        enabled: v["enabled"].as_bool().unwrap_or(false),
        include_datasets: string_array(v, "include_datasets"),
        element_set: string_array(v, "element_set"),
        max_structures: v["max_structures"].as_u64().unwrap_or(0) as usize,
        max_atoms: v["max_atoms"].as_u64().unwrap_or(25) as usize,
        force_sigma_kcal_per_mol_a: v["force_sigma_kcal_per_mol_a"].as_f64().unwrap_or(10.0),
        force_weight: v["force_weight"].as_f64().unwrap_or(0.25),
        scan_weight: v["scan_weight"].as_f64().unwrap_or(0.25),
        huber_delta: v["huber_delta"].as_f64().unwrap_or(3.0),
        bond_scans,
    }
}

fn read_cases(path: &Path) -> Result<Vec<Value>> {
    let v: Value = read_json(path)?;
    v["cases"]
        .as_array()
        .cloned()
        .ok_or_else(|| anyhow!("missing cases array in {}", path.display()))
}

fn read_json(path: &Path) -> Result<Value> {
    Ok(serde_json::from_str(&fs::read_to_string(path)?)?)
}
fn string(v: &Value, key: &str) -> String {
    v[key].as_str().unwrap_or_default().to_string()
}
fn opt_string(v: &Value, key: &str) -> Option<String> {
    v[key].as_str().map(ToOwned::to_owned)
}
fn string_array(v: &Value, key: &str) -> Vec<String> {
    v[key]
        .as_array()
        .map(|items| {
            items
                .iter()
                .filter_map(|item| item.as_str().map(ToOwned::to_owned))
                .collect()
        })
        .unwrap_or_default()
}
fn f64_array(v: &Value, key: &str) -> Vec<f64> {
    v[key]
        .as_array()
        .map(|items| items.iter().filter_map(Value::as_f64).collect())
        .unwrap_or_default()
}
fn number(v: &Value, key: &str) -> Result<f64> {
    v[key]
        .as_f64()
        .ok_or_else(|| anyhow!("missing numeric {key}"))
}
fn robust_loss(r: f64, delta: f64) -> f64 {
    let a = r.abs();
    if a <= delta {
        r * r
    } else {
        2.0 * delta * a - delta * delta
    }
}
fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len().max(1) as f64
}
fn mae(values: &[f64]) -> f64 {
    values.iter().map(|x| x.abs()).sum::<f64>() / values.len().max(1) as f64
}
fn env_path(name: &str, default: PathBuf) -> PathBuf {
    env::var_os(name).map(PathBuf::from).unwrap_or(default)
}
fn path_under_repo(repo: &Path, path: PathBuf) -> PathBuf {
    if path.is_absolute() {
        path
    } else {
        repo.join(path)
    }
}
fn env_usize(name: &str, default: usize) -> usize {
    env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}
fn env_u64(name: &str, default: u64) -> u64 {
    env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}
fn env_u32(name: &str, default: u32) -> u32 {
    env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}
fn env_f64(name: &str, default: f64) -> f64 {
    env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}
fn env_initial_u(name: &str, n: usize) -> Result<Vec<f64>> {
    let Some(raw) = env::var(name).ok() else {
        return Ok(vec![0.0; n]);
    };
    let values: Vec<f64> = raw
        .split(',')
        .map(|x| x.trim().parse::<f64>())
        .collect::<std::result::Result<Vec<_>, _>>()
        .with_context(|| format!("parse {name} as comma-separated f64 values"))?;
    if values.len() != n {
        bail!(
            "{name} has {} entries but active dimension is {n}",
            values.len()
        );
    }
    Ok(values)
}
fn nlopt_result<T>(result: std::result::Result<T, nlopt::FailState>, action: &str) -> Result<T> {
    result.map_err(|err| anyhow!("{action}: {err:?}"))
}
