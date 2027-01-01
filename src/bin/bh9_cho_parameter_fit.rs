use anyhow::{anyhow, bail, Context, Result};
use nlopt::{Algorithm, Nlopt, Target};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

const HARTREE_TO_KCAL: f64 = 627.509_474_063_1;

#[derive(Debug, Clone)]
struct ActiveParameter {
    kind: String,
    element: Option<String>,
    field: Option<String>,
    shell_label: Option<String>,
    a: Option<String>,
    b: Option<String>,
    transform: String,
    scale: f64,
    prior_weight: f64,
}

#[derive(Debug, Clone)]
struct LossConfig {
    barrier_sigma_kcal: f64,
    reaction_sigma_kcal: f64,
    reaction_weight: f64,
    prior_weight: f64,
    huber_delta: f64,
    failure_penalty: f64,
}

#[derive(Debug, Clone)]
struct FitConfig {
    active: Vec<ActiveParameter>,
    loss: LossConfig,
    lower: f64,
    upper: f64,
    initial_step: f64,
}

#[derive(Debug, Clone)]
struct Paths {
    repo: PathBuf,
    fit_dir: PathBuf,
    cases: PathBuf,
    config: PathBuf,
    base_params: PathBuf,
    baseline_results: PathBuf,
    runner: PathBuf,
    behemoth: PathBuf,
    initial_results: Option<PathBuf>,
}

#[derive(Debug, Clone)]
struct FitState {
    paths: Paths,
    config: FitConfig,
    base_params: Value,
    cases: Vec<Value>,
    workers: usize,
    timeout_s: u64,
    maxeval: u32,
    eval_counter: usize,
    best_loss: f64,
    best_u: Vec<f64>,
    initial_u: Vec<f64>,
}

#[derive(Debug, Clone)]
struct EvalSummary {
    eval: usize,
    loss: f64,
    barrier_loss: f64,
    reaction_loss: f64,
    prior_loss: f64,
    barrier_mae: f64,
    fw_barrier_mae: f64,
    bw_barrier_mae: f64,
    reaction_mae: f64,
    failures: usize,
    elapsed_s: f64,
    runner_returncode: i32,
    used_baseline_cache: bool,
}

fn main() -> Result<()> {
    if env::args().skip(1).any(|s| s == "--help" || s == "-h") {
        println!("Set BEHEMOTH_FIT_ROOT to your local fitting workspace. See docs/tools.md for required inputs.");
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
    let fit_dir = path_under_repo(
        &repo,
        env_path(
            "BH9_CHO_FIT_DIR",
            repo.join("validation/KineticsCHO_parameterfit/fit_runs/stage1_cho_rust_bobyqa"),
        ),
    );
    let initial_results = env::var_os("BH9_CHO_INITIAL_RESULTS")
        .map(PathBuf::from)
        .map(|p| path_under_repo(&repo, p));
    let paths = Paths {
        repo: repo.clone(),
        fit_dir,
        cases: repo.join("validation/KineticsCHO_parameterfit/manifests/bh9_cho_cases.json"),
        config: repo
            .join("validation/KineticsCHO_parameterfit/fit_active_parameters_cho_stage1.json"),
        base_params: repo.join("parameters/xtb/gfn1_behemoth_expanded.json"),
        baseline_results: repo
            .join("validation/KineticsCHO_parameterfit/results/single_point_energies.jsonl"),
        runner: repo
            .join("validation/KineticsCHO_parameterfit/scripts/run_behemoth_single_points.py"),
        behemoth: repo.join("target/release/behemoth"),
        initial_results,
    };

    if !paths.behemoth.exists() {
        bail!(
            "missing release binary {}; build with cargo build --release --bin behemoth",
            paths.behemoth.display()
        );
    }

    let config = read_fit_config(&paths.config)?;
    let base_params: Value = read_json(&paths.base_params)?;
    let cases_json: Value = read_json(&paths.cases)?;
    let cases = cases_json
        .get("cases")
        .and_then(Value::as_array)
        .cloned()
        .ok_or_else(|| anyhow!("missing cases array in {}", paths.cases.display()))?;
    let workers = env_usize("BH9_CHO_WORKERS", 12);
    let timeout_s = env_u64("BH9_CHO_TIMEOUT", 900);
    let maxeval = env_u32("BH9_CHO_FIT_MAXEVAL", 20);
    let initial_u = env_initial_u("BH9_CHO_INITIAL_U", config.active.len())?;

    fs::create_dir_all(&paths.fit_dir)?;
    let mut state = FitState {
        paths,
        config,
        base_params,
        cases,
        workers,
        timeout_s,
        maxeval,
        eval_counter: 0,
        best_loss: f64::INFINITY,
        best_u: Vec::new(),
        initial_u,
    };
    state.best_u = state.initial_u.clone();

    let n = state.config.active.len();
    let lower = vec![env_f64("BH9_CHO_U_LOWER", state.config.lower); n];
    let upper = vec![env_f64("BH9_CHO_U_UPPER", state.config.upper); n];
    let step = vec![env_f64("BH9_CHO_INITIAL_STEP", state.config.initial_step); n];
    let mut u = state.initial_u.clone();
    let mut opt = Nlopt::new(Algorithm::Bobyqa, n, objective, Target::Minimize, state);
    opt.set_lower_bounds(&lower)
        .map_err(|e| anyhow!("set lower bounds: {e:?}"))?;
    opt.set_upper_bounds(&upper)
        .map_err(|e| anyhow!("set upper bounds: {e:?}"))?;
    opt.set_initial_step(&step)
        .map_err(|e| anyhow!("set initial step: {e:?}"))?;
    opt.set_xtol_rel(env_f64("BH9_CHO_XTOL_REL", 1.0e-3))
        .map_err(|e| anyhow!("set xtol: {e:?}"))?;
    opt.set_ftol_rel(env_f64("BH9_CHO_FTOL_REL", 1.0e-4))
        .map_err(|e| anyhow!("set ftol: {e:?}"))?;
    opt.set_maxeval(maxeval)
        .map_err(|e| anyhow!("set maxeval: {e:?}"))?;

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
        Ok(summary) => {
            if summary.loss < state.best_loss {
                state.best_loss = summary.loss;
                state.best_u = u.to_vec();
            }
            summary.loss
        }
        Err(err) => {
            eprintln!("objective evaluation failed: {err:#}");
            state.config.loss.failure_penalty
        }
    }
}

fn run_eval(state: &mut FitState, u: &[f64]) -> Result<EvalSummary> {
    state.eval_counter += 1;
    let eval = state.eval_counter;
    let eval_dir = state.paths.fit_dir.join(format!("eval_{eval:04}"));
    fs::create_dir_all(&eval_dir)?;
    let params_path = eval_dir.join("gfn1_trial_params.json");
    let results_path = eval_dir.join("single_point_energies.jsonl");
    let runs_path = eval_dir.join("runs");
    let trial_params = apply_u(&state.base_params, &state.config.active, u)?;
    fs::write(
        &params_path,
        serde_json::to_string_pretty(&trial_params)? + "\n",
    )?;

    let use_baseline_cache = (u.iter().all(|x| x.abs() < 1.0e-14)
        && state.paths.baseline_results.exists())
        || (eval == 1
            && state
                .paths
                .initial_results
                .as_ref()
                .is_some_and(|p| p.exists()));
    println!(
        "\n=== Rust BOBYQA BH9 CHO eval {}/{}{} ===",
        eval,
        state.maxeval,
        if use_baseline_cache {
            ": using saved u=0 baseline"
        } else {
            ""
        }
    );
    let start = Instant::now();
    let runner_returncode = if use_baseline_cache {
        0
    } else {
        let status = Command::new("python3")
            .arg(&state.paths.runner)
            .current_dir(&state.paths.repo)
            .env("GFN1_PARAMS", &params_path)
            .env("BEHEMOTH_BIN", &state.paths.behemoth)
            .env("BH9_CHO_WORKERS", state.workers.to_string())
            .env("BH9_CHO_TIMEOUT", state.timeout_s.to_string())
            .env("BH9_CHO_RESULTS", &results_path)
            .env("BH9_CHO_RUNS", &runs_path)
            .status()
            .context("run BH9 single-point batch")?;
        status.code().unwrap_or(255)
    };
    let elapsed_s = start.elapsed().as_secs_f64();
    let loss_results = if use_baseline_cache {
        if eval == 1 {
            state
                .paths
                .initial_results
                .as_ref()
                .filter(|p| p.exists())
                .unwrap_or(&state.paths.baseline_results)
        } else {
            &state.paths.baseline_results
        }
    } else {
        &results_path
    };
    let mut summary = if runner_returncode == 0 {
        evaluate_loss(state, loss_results, u)?
    } else {
        EvalSummary {
            eval,
            loss: state.config.loss.failure_penalty,
            barrier_loss: state.config.loss.failure_penalty,
            reaction_loss: 0.0,
            prior_loss: 0.0,
            barrier_mae: f64::NAN,
            fw_barrier_mae: f64::NAN,
            bw_barrier_mae: f64::NAN,
            reaction_mae: f64::NAN,
            failures: 1,
            elapsed_s,
            runner_returncode,
            used_baseline_cache: use_baseline_cache,
        }
    };
    summary.eval = eval;
    summary.elapsed_s = elapsed_s;
    summary.runner_returncode = runner_returncode;
    summary.used_baseline_cache = use_baseline_cache;
    write_eval_summary(state, &eval_dir, u, &summary)?;
    println!(
        "eval {eval} done: loss={:.6}, barrier_mae={:.6}, FW_mae={:.6}, BW_mae={:.6}, reaction_mae={:.6}, elapsed={:.1}s",
        summary.loss,
        summary.barrier_mae,
        summary.fw_barrier_mae,
        summary.bw_barrier_mae,
        summary.reaction_mae,
        summary.elapsed_s
    );
    Ok(summary)
}

fn evaluate_loss(state: &FitState, results: &Path, u: &[f64]) -> Result<EvalSummary> {
    let energies = latest_ok_energies(results)?;
    let loss = &state.config.loss;
    let mut barrier_terms = Vec::new();
    let mut reaction_terms = Vec::new();
    let mut barrier_errors = Vec::new();
    let mut fw_barrier_errors = Vec::new();
    let mut bw_barrier_errors = Vec::new();
    let mut reaction_errors = Vec::new();
    let mut failures = 0usize;

    for case in &state.cases {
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

    if failures > 0 {
        return Ok(EvalSummary {
            eval: 0,
            loss: loss.failure_penalty + failures as f64 * loss.failure_penalty,
            barrier_loss: loss.failure_penalty,
            reaction_loss: 0.0,
            prior_loss: 0.0,
            barrier_mae: f64::NAN,
            fw_barrier_mae: f64::NAN,
            bw_barrier_mae: f64::NAN,
            reaction_mae: f64::NAN,
            failures,
            elapsed_s: 0.0,
            runner_returncode: 0,
            used_baseline_cache: false,
        });
    }

    let barrier_loss = mean(&barrier_terms);
    let reaction_loss = mean(&reaction_terms);
    let prior_loss = state
        .config
        .active
        .iter()
        .zip(u.iter())
        .map(|(p, x)| p.prior_weight * x * x)
        .sum::<f64>()
        / u.len().max(1) as f64;
    let total =
        barrier_loss + loss.reaction_weight * reaction_loss + loss.prior_weight * prior_loss;
    Ok(EvalSummary {
        eval: 0,
        loss: total,
        barrier_loss,
        reaction_loss,
        prior_loss,
        barrier_mae: mae(&barrier_errors),
        fw_barrier_mae: mae(&fw_barrier_errors),
        bw_barrier_mae: mae(&bw_barrier_errors),
        reaction_mae: mae(&reaction_errors),
        failures,
        elapsed_s: 0.0,
        runner_returncode: 0,
        used_baseline_cache: false,
    })
}

fn write_eval_summary(state: &FitState, eval_dir: &Path, u: &[f64], s: &EvalSummary) -> Result<()> {
    let value = json!({"optimizer":"nlopt::Algorithm::Bobyqa","eval":s.eval,"loss":s.loss,"barrier_loss":s.barrier_loss,"reaction_loss":s.reaction_loss,"prior_loss":s.prior_loss,"barrier_mae_kcal":s.barrier_mae,"fw_barrier_mae_kcal":s.fw_barrier_mae,"bw_barrier_mae_kcal":s.bw_barrier_mae,"reaction_mae_kcal":s.reaction_mae,"failures":s.failures,"elapsed_s":s.elapsed_s,"runner_returncode":s.runner_returncode,"used_baseline_cache":s.used_baseline_cache,"u":u});
    fs::write(
        eval_dir.join("eval_summary.json"),
        serde_json::to_string_pretty(&value)? + "\n",
    )?;
    use std::io::Write;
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
            "element_field" => {
                let idx = element_index(&params, entry.element.as_deref().unwrap())?;
                let field = entry.field.as_deref().unwrap();
                let base_value = params["elements"][idx][field]
                    .as_f64()
                    .ok_or_else(|| anyhow!("missing numeric element field {field}"))?;
                params["elements"][idx][field] = json!(transform(base_value, entry, *x)?);
            }
            "shell_field" => {
                let idx = element_index(&params, entry.element.as_deref().unwrap())?;
                let label = entry.shell_label.as_deref().unwrap();
                let field = entry.field.as_deref().unwrap();
                let shells = params["elements"][idx]["shells"]
                    .as_array_mut()
                    .ok_or_else(|| anyhow!("missing shells"))?;
                let shell = shells
                    .iter_mut()
                    .find(|s| s["label"].as_str() == Some(label))
                    .ok_or_else(|| anyhow!("missing shell {label}"))?;
                let base_value = shell[field]
                    .as_f64()
                    .ok_or_else(|| anyhow!("missing numeric shell field {field}"))?;
                shell[field] = json!(transform(base_value, entry, *x)?);
            }
            "pair_parameter" => {
                let ia = element_index(&params, entry.a.as_deref().unwrap())?;
                let ib = element_index(&params, entry.b.as_deref().unwrap())?;
                let base_value = params["pair_parameters"][ia][ib]
                    .as_f64()
                    .ok_or_else(|| anyhow!("missing numeric pair parameter"))?;
                let new_value = transform(base_value, entry, *x)?;
                params["pair_parameters"][ia][ib] = json!(new_value);
                params["pair_parameters"][ib][ia] = json!(new_value);
            }
            other => bail!("unknown active parameter kind {other}"),
        }
    }
    Ok(params)
}

fn transform(base: f64, entry: &ActiveParameter, u: f64) -> Result<f64> {
    match entry.transform.as_str() {
        "additive" => Ok(base + entry.scale * u),
        "multiplicative_log" => Ok(base * (entry.scale * u).exp()),
        other => bail!("unknown transform {other}"),
    }
}

fn element_index(params: &Value, symbol: &str) -> Result<usize> {
    params["elements"]
        .as_array()
        .ok_or_else(|| anyhow!("missing elements array"))?
        .iter()
        .position(|e| e["symbol"].as_str() == Some(symbol))
        .ok_or_else(|| anyhow!("missing element {symbol}"))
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

fn read_fit_config(path: &Path) -> Result<FitConfig> {
    let v: Value = read_json(path)?;
    let loss = &v["loss"];
    let active = v["active_parameters"]
        .as_array()
        .ok_or_else(|| anyhow!("missing active_parameters"))?
        .iter()
        .map(|p| ActiveParameter {
            kind: string(p, "kind"),
            element: opt_string(p, "element"),
            field: opt_string(p, "field"),
            shell_label: opt_string(p, "shell_label"),
            a: opt_string(p, "a"),
            b: opt_string(p, "b"),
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
        loss: LossConfig {
            barrier_sigma_kcal: loss["barrier_sigma_kcal"].as_f64().unwrap_or(1.0),
            reaction_sigma_kcal: loss["reaction_sigma_kcal"].as_f64().unwrap_or(2.0),
            reaction_weight: loss["reaction_weight"].as_f64().unwrap_or(0.35),
            prior_weight: loss["prior_weight"].as_f64().unwrap_or(0.02),
            huber_delta: loss["huber_delta"].as_f64().unwrap_or(2.0),
            failure_penalty: loss["failure_penalty"].as_f64().unwrap_or(1.0e8),
        },
        lower: bounds.first().and_then(Value::as_f64).unwrap_or(-1.0),
        upper: bounds.get(1).and_then(Value::as_f64).unwrap_or(1.0),
        initial_step: v["initial_step"].as_f64().unwrap_or(0.10),
    })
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
