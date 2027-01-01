//! A file-driven, single-pulse population model. Read certified rates or
//! explicit user-supplied values in s^-1. No electronic structure is run
//! and no dark channel or uncomputed reverse rate is silently invented.
use super::photochemistry_driver::output;
use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use behemoth::normalmode::vibronic::{
    EventMoment, KineticEdge, KineticModel, KineticSnapshot, KineticSolution,
};
mod archive;
#[cfg(test)]
mod tests;

/// Edges without a target terminate the excitation. Supplying S0 explicitly
/// has the same meaning. A manually entered rate is a whole-state rate.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Channel {
    name: Option<String>,
    from: String,
    to: Option<String>,
    kind: String,
    rate_per_s: Option<f64>,
    archive: Option<PathBuf>,
    sigma_ev: Option<f64>,
    mark: Option<bool>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Job {
    directory: PathBuf,
    initial: BTreeMap<String, f64>,
    #[serde(default)]
    times_s: Vec<f64>,
    temperature_k: Option<f64>,
    channel: Vec<Channel>,
}

/// Safe ASCII labels also serve as column identifiers in the CSV file.
fn label(s: &str) -> bool {
    s.len() <= 96
        && s.starts_with(|x: char| x.is_ascii_alphabetic())
        && s.bytes()
            .all(|x| x.is_ascii_alphanumeric() || matches!(x, b'_' | b'-' | b'.'))
}

impl Channel {
    fn target(&self) -> &str {
        self.to.as_deref().unwrap_or("S0")
    }
    fn id(&self) -> String {
        self.name
            .clone()
            .unwrap_or_else(|| format!("{}_{}_{}", self.kind, self.from, self.target()))
    }

    /// Catch misplaced intersystem rates and factors of three at input.
    /// Arbitrary named states are available for transfer and loss edges.
    fn validate(&self) -> Result<()> {
        let t = self.target();
        ensure!(
            label(&self.from)
                && self.from != "S0"
                && label(t)
                && t != self.from
                && label(&self.id()),
            "invalid channel labels or self transition"
        );
        let s = self.from.starts_with('S');
        let triplet = self.from.starts_with('T');
        let end = t == "S0";
        let ok = match self.kind.as_str() {
            "fluorescence" => s && end,
            "phosphorescence" => triplet && end,
            "ic" => (s && t.starts_with('S')) || (triplet && t.starts_with('T')),
            "isc" => (s && t.starts_with('T')) || (triplet && end),
            "risc" => triplet && t.starts_with('S') && !end,
            "transfer" => !end,
            "quench" | "trap" | "loss" => end,
            x => bail!("unknown channel kind {x}"),
        };
        ensure!(ok, "incompatible {} edge {} -> {t}", self.kind, self.from);
        ensure!(
            self.rate_per_s.is_some() != self.archive.is_some(),
            "choose exactly one of archive or rate_per_s"
        );
        ensure!(
            self.sigma_ev.is_none()
                || self.archive.is_some()
                    && self.sigma_ev.is_some_and(|x| x.is_finite() && x > 0.)
                    && matches!(self.kind.as_str(), "ic" | "isc" | "risc"),
            "sigma_ev selects an archived nonradiative rate"
        );
        ensure!(
            self.archive.is_none()
                || !matches!(self.kind.as_str(), "transfer" | "quench" | "trap" | "loss"),
            "provide rate_per_s for phenomenological channels"
        );
        Ok(())
    }
}

/// Each source and integrated result is recorded in input order. The
/// preparation need only mention populated states. Omitted entries are zero.
struct Network {
    names: Vec<String>,
    ids: Vec<String>,
    p0: Vec<f64>,
    edges: Vec<KineticEdge>,
    sources: Vec<Value>,
    temperature: Option<f64>,
    warnings: Vec<String>,
}

impl Network {
    fn read(job: &Job, base: &Path, out: &Path) -> Result<Self> {
        ensure!(
            !job.initial.is_empty() && (1..=65536).contains(&job.channel.len()),
            "give initial populations and at least one channel"
        );
        let mut states = BTreeSet::new();
        let mut labels = BTreeSet::new();
        let mut imports = BTreeSet::new();
        for c in &job.channel {
            c.validate()
                .with_context(|| format!("checking {}", c.id()))?;
            states.insert(c.from.clone());
            if c.target() != "S0" {
                states.insert(c.target().to_owned());
            }
            ensure!(labels.insert(c.id()), "duplicate channel name {}", c.id());
            if c.archive.is_some() {
                ensure!(imports.insert((&c.from,c.target(),&c.kind)),
                    "repeated archive for the same process. Use a separate job for an alternative model or width");
            }
        }
        ensure!(
            job.initial.keys().all(|s| states.contains(s)),
            "initial population outside the channel list"
        );
        let names: Vec<_> = states.into_iter().collect();
        let p0 = names
            .iter()
            .map(|x| job.initial.get(x).copied().unwrap_or(0.))
            .collect();
        let mut reader = archive::Reader::new(job.temperature_k)?;
        let mut sources = vec![];
        let mut edges = vec![];
        for c in &job.channel {
            let from = names.binary_search(&c.from).unwrap();
            let target = c.to.as_ref().and_then(|s| names.binary_search(s).ok());
            let (rate, meta) = if let Some(path) = &c.archive {
                reader
                    .rate(base, path, out, c)
                    .with_context(|| format!("reading {} from {}", c.id(), path.display()))?
            } else {
                (c.rate_per_s.unwrap(), json!({"origin":"explicit input"}))
            };
            edges.push(KineticEdge {
                source: from,
                target,
                rate_per_s: rate,
                mark: c.mark.unwrap_or(c.kind == "risc"),
            });
            sources.push(meta);
        }
        let warnings = reader.warnings.into_iter().collect();
        Ok(Self {
            names,
            p0,
            ids: job.channel.iter().map(Channel::id).collect(),
            edges,
            sources,
            temperature: reader.temp,
            warnings,
        })
    }

    /// Build a machine-readable table. A photon lifetime is a weighted
    /// arrival time. A dark terminal channel has null conditional lifetime.
    fn report(
        &self,
        job: &Job,
        m: &KineticModel,
        sol: &KineticSolution,
        trace: &[KineticSnapshot],
    ) -> Value {
        let mut states = Vec::new();
        println!("\n  Photophysical kinetics    normalized pulse    rates in s^-1, times in s");
        if let Some(t) = self.temperature {
            println!("  Vibrational temperature = {t:.6} K");
        }
        for warning in &self.warnings {
            println!("  Warning: {warning}");
        }
        println!("  State         prepared        dwell time        residence     expected visits");
        for (j, id) in self.names.iter().enumerate() {
            let k = m.exit_rates()[j];
            let u = sol.total.residence_s[j];
            let visits = k * u;
            println!(
                "  {id:<12} {:10.6}   {:16.7e} {:16.7e} {:16.7e}",
                self.p0[j],
                1. / k,
                u,
                visits
            );
            states.push(json!({"state":id,"initial":self.p0[j],"exit_rate_s-1":k,
                "dwell_s":1./k,"residence_s":u,"first_moment_s2":sol.total.first_s2[j],
                "visits":visits,"prompt_residence_s":sol.prompt.residence_s[j],
                "delayed_residence_s":sol.delayed.residence_s[j]}));
        }
        let mut channels = Vec::new();
        let mut groups = [[EventMoment::default(); 3]; 3];
        println!("\n  Channel                       rate        count          prompt        delayed     mean time   type");
        for (j, c) in job.channel.iter().enumerate() {
            let e = self.edges[j];
            let events = [
                sol.total.channels[j],
                sol.prompt.channels[j],
                sol.delayed.channels[j],
            ];
            let term = e.target.is_none();
            let metric = if term { "yield" } else { "transfer" };
            let summary = |v: EventMoment| {
                json!({"expected_count":v.count,"first_moment_s":v.first_s,
                "mean_time_s":v.mean_time_s(),"yield":term.then_some(v.count)})
            };
            let id = &self.ids[j];
            println!(
                "  {id:<24} {:12.5e} {:12.5e} {:12.5e} {:12.5e} {:>12}   {metric}{}",
                e.rate_per_s,
                events[0].count,
                events[1].count,
                events[2].count,
                fmt_time(events[0]),
                if e.mark { " *" } else { "" }
            );
            channels.push(json!({"name":id,"kind":c.kind,"from":c.from,"to":c.target(),"terminal":term,"mark":e.mark,
                "source":self.sources[j],"rate_s-1":e.rate_per_s,"total":summary(events[0]),
                "prompt":summary(events[1]),"delayed":summary(events[2])}));
            if matches!(c.kind.as_str(), "fluorescence" | "phosphorescence") {
                let k = usize::from(c.kind == "phosphorescence");
                for j in 0..3 {
                    groups[k][j] = groups[k][j].combine(events[j]);
                    groups[2][j] = groups[2][j].combine(events[j]);
                }
            }
        }
        let mut photons = json!({});
        println!("\n  * marks entry into the delayed population. Transfer counts may exceed one.");
        println!(
            "  Photon group             yield           prompt          delayed          mean time"
        );
        for (id, moments) in ["fluorescence", "phosphorescence", "photoluminescence"]
            .into_iter()
            .zip(groups)
        {
            let [t, a, b] = moments;
            let block = |v: EventMoment| json!({"yield":v.count,"mean_time_s":v.mean_time_s()});
            photons[id] = json!({"total":block(t),"prompt":block(a),"delayed":block(b)});
            println!(
                "  {id:<20} {:14.7e} {:14.7e} {:14.7e} {:>15}",
                t.count,
                a.count,
                b.count,
                fmt_time(t)
            );
        }
        let drift = trace
            .iter()
            .map(|x| x.conservation_error)
            .fold(0., f64::max);
        println!(
            "  Mean time to irreversible decay  {:.9e} s",
            sol.survival_time_s
        );
        println!(
            "  Terminal probability sum         {:.12}",
            sol.terminal_yield
        );
        println!(
            "  Maximum balance residual         {:.3e}",
            sol.max_relative_residual
        );
        println!("  All yields are conditional on the supplied channels and initial preparation.");
        json!({"version":1,"model":"first-order pulse with absorbing terminal channels",
            "temperature_k":self.temperature,"states":states,"channels":channels,"photons":photons,
            "mean_survival_s":sol.survival_time_s,"terminal_probability":sol.terminal_yield,
            "terminal_first_moment_s":sol.terminal_time_s,"max_relative_balance_error":sol.max_relative_residual,
            "trace":{"file":"kinetics.csv","points":trace.len(),"max_conservation_error":drift},"warnings":self.warnings})
    }

    /// One row per requested time. A transfer has an instantaneous flux
    /// but no cumulative terminal probability. Units are explicit in headers.
    fn csv(&self, path: &Path, trace: &[KineticSnapshot]) -> Result<()> {
        let mut w = BufWriter::new(fs::File::create(path)?);
        write!(w, "time_s,survival")?;
        for s in &self.names {
            write!(w, ",p_{s},unmarked_{s},marked_{s}")?;
        }
        for (e, id) in self.edges.iter().zip(&self.ids) {
            write!(
                w,
                ",flux_{id}_s-1,prompt_flux_{id}_s-1,delayed_flux_{id}_s-1"
            )?;
            if e.target.is_none() {
                write!(w, ",yield_{id},prompt_yield_{id},delayed_yield_{id}")?;
            }
        }
        writeln!(w)?;
        for p in trace {
            write!(
                w,
                "{:.16e},{:.16e}",
                p.time_s,
                p.prompt.iter().chain(&p.delayed).sum::<f64>()
            )?;
            for (&a, &b) in p.prompt.iter().zip(&p.delayed) {
                write!(w, ",{:.16e},{a:.16e},{b:.16e}", a + b)?;
            }
            for (j, e) in self.edges.iter().enumerate() {
                let a = e.rate_per_s * p.prompt[e.source];
                let b = e.rate_per_s * p.delayed[e.source];
                write!(w, ",{:.16e},{a:.16e},{b:.16e}", a + b)?;
                if e.target.is_none() {
                    let (x, y) = (p.prompt_yield[j], p.delayed_yield[j]);
                    write!(w, ",{:.16e},{x:.16e},{y:.16e}", x + y)?;
                }
            }
            writeln!(w)?;
        }
        w.flush()?;
        Ok(())
    }
}

fn fmt_time(v: EventMoment) -> String {
    v.mean_time_s()
        .map_or_else(|| "undefined".to_string(), |t| format!("{t:.5e}"))
}

/// Resolve paths relative to the control file. Publish the pulse and
/// optional trace together using the existing completion-marker protocol.
pub(crate) fn run(path: &str, check: bool) -> Result<()> {
    let source = Path::new(path);
    let base = source.parent().unwrap_or_else(|| Path::new("."));
    let job: Job = toml::from_str(&fs::read_to_string(source)?)?;
    let out = base.join(&job.directory);
    if check {
        let net = Network::read(&job, base, &out)?;
        let model = KineticModel::new(&net.p0, &net.edges)?;
        model.solve()?;
        model.trace(&job.times_s)?;
        println!("Valid input  kinetic network with {} channels",job.channel.len());
        return Ok(());
    }
    fs::create_dir_all(&out)?;
    let out = out.canonicalize()?;
    output::publish(
        &out,
        "kinetics",
        &["kinetics.json", "kinetics.csv"],
        |stage| {
            let net = Network::read(&job, base, &out)?;
            let model = KineticModel::new(&net.p0, &net.edges)?;
            let solution = model.solve()?;
            let trace = model.trace(&job.times_s)?;
            let report = net.report(&job, &model, &solution, &trace);
            crate::advanced::records::collect(|out| {
                out.insert("kinetics".into(), serde_json::json!(report));
            });
            net.csv(&stage.join("kinetics.csv"), &trace)?;
            fs::write(
                stage.join("kinetics.json"),
                serde_json::to_vec_pretty(&report)?,
            )?;
            Ok(())
        },
    )?;
    println!(
        "  Wrote kinetics.json and kinetics.csv to {}",
        out.display()
    );
    Ok(())
}
