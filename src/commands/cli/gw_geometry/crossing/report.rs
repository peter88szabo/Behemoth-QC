use super::{Endpoint, Options, PairSurface, Point};
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

// This constant is the reciprocal of Behemoth's XYZ parser scale. Using
// another conversion here changes the geometry on restart, which can move
// a near-degenerate pair outside a 1e-7 hartree crossing tolerance.
use behemoth::embedding::BOHR_TO_ANGSTROM;

pub(super) struct History {
    path: PathBuf,
    file: File,
    atoms: Vec<String>,
    task: String,
    method: String,
    cycles: Vec<Value>,
    trajectory: String,
    current: String,
}

fn max(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
}
fn rms(v: &[f64]) -> f64 {
    (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt()
}

/// The label distinguishes the optical approximation, GW update and
/// reference. TDA is an optical approximation throughout this workflow.
fn label(surface: &PairSurface) -> String {
    let g = &surface.s.cli.gw;
    let kernel = if g.cbse { "cBSE" } else { "BSE" };
    let tda = if g.bse_tamm_dancoff { "-TDA" } else { "" };
    let gw = if g.evgw {
        if g.evgw_frozen_screening {
            "evGW0"
        } else {
            "evGW"
        }
    } else {
        "G0W0"
    };
    let start = surface
        .s
        .kohn_sham
        .as_ref()
        .map_or("RHF", |k| k.specification.as_str());
    format!("{kernel}{tda}@{gw}@{start}")
}

impl History {
    pub(super) fn new(dir: &Path, task: &str, surface: &PairSurface) -> Result<Self> {
        let method = label(surface);
        let atoms = crate::advanced::atom_labels(surface.molecule);
        let path = dir.join(format!("{task}_progress.{}.jsonl", std::process::id()));
        let mut file =
            File::create_new(&path).context("could not create crossing progress file")?;
        let q = &surface.request;
        writeln!(
            file,
            "{}",
            json!({"task":task,"method":method,"atoms":atoms,
            "spins":q.spins.map(|s|format!("{s:?}")),"initial_roots":q.roots,"status":"provisional"})
        )?;
        println!(
            "  {}   {method}   {:?} {:?} + common SCF surface",
            task.to_uppercase(),
            q.spins,
            q.roots
        );
        println!(
            "  Provisional trace in {} until convergence",
            path.display()
        );
        println!("  cycle  roots          mean [Eh]         gap [Eh]     max|P G|     rms|P G|   min cosine");
        Ok(Self {
            path,
            file,
            atoms,
            task: task.into(),
            method,
            cycles: Vec::new(),
            trajectory: String::new(),
            current: String::new(),
        })
    }

    /// Keep a progress record on failure without publishing a final geometry.
    pub(super) fn record(
        &mut self,
        x: &[f64],
        p: &Point,
        tangent: &[f64],
        extra: Value,
    ) -> Result<()> {
        let q = &p.optical;
        let cycle = self.cycles.len() + 1;
        let mean = 0.5 * (p.energy[0] + p.energy[1]);
        let gap = p.gap();
        let [i, j] = q.roots;
        let (mx, av) = (max(tangent), rms(tangent));
        println!("  {cycle:5} {i:3} {j:3}  {mean:18.10}   {gap:+13.6e}   {mx:10.3e}   {av:10.3e}   {:.6}",q.overlaps[0].min(q.overlaps[1]));
        let item = json!({"cycle":cycle, "coordinates_bohr":x,"roots":q.roots,
            "scf_eh":p.scf,"excitation_eh":q.excitation,"energy_eh":p.energy,
            "mean_eh":mean,"gap_eh":gap,"cosines":q.overlaps,"occupied_cosines":q.occupied_cosines,
            "largest_outside":q.outside,"isolation_eh":q.separation,
            "max_tangent_eh_per_bohr":mx,"rms_tangent_eh_per_bohr":av,"diagnostics":extra});
        writeln!(self.file, "{item}")?;
        self.cycles.push(item);
        let mut frame = format!(
            "{}\n{} {} cycle {cycle} roots {i} {j} gap {gap:+.12e} Eh mean {mean:.13} Eh\n",
            self.atoms.len(),
            self.task,
            self.method
        );
        for (symbol, r) in self.atoms.iter().zip(x.chunks_exact(3)) {
            writeln!(
                frame,
                "{symbol:>3} {:20.13} {:20.13} {:20.13}",
                r[0] * BOHR_TO_ANGSTROM,
                r[1] * BOHR_TO_ANGSTROM,
                r[2] * BOHR_TO_ANGSTROM
            )?;
        }
        self.trajectory.push_str(&frame);
        self.current = frame;
        Ok(())
    }

    /// The success set contains no trial geometries. Keep X,Y phases
    /// arbitrary and publish phase-independent principal directions too.
    pub(super) fn finish(
        self,
        stage: &Path,
        files: &[String; 3],
        s: &PairSurface,
        o: &Options,
        end: &Endpoint,
        checks: Value,
        curvature: Value,
    ) -> Result<()> {
        let c = &s.s.cli;
        let p = &end.state;
        let q = &s.request;
        let a = &o.search;
        let gap = p.gap();
        ensure!(
            gap.abs() <= a.gap_eh && !self.cycles.is_empty(),
            "unconverged final excitation gap"
        );
        let window = s.window.map(|w| [w.occupied, w.virtuals]);
        let controls = json!({"gap_eh":a.gap_eh,"max_cycles":a.max_cycles,"step_bohr":a.trust_bohr,
            "max_step_bohr":a.max_step,"rms_step_bohr":a.rms_step,
            "max_gradient_eh_per_bohr":a.max_gradient,"rms_gradient_eh_per_bohr":a.rms_gradient,
            "minimum_overlap":q.minimum_overlap,"overlap_margin":q.overlap_margin,
            "isolation_eh":q.isolation_eh,"roots":q.search_roots});
        let run = json!({"method":self.method,"reference_functional":c.functional,
"gw_regularization":format!("{:?}",s.s.regularisation),
            "broadening_eh":c.gw.broadening,"qp_solver":format!("{:?}",c.gw.solver),
            "grid":s.s.kohn_sham.as_ref().map(|k|format!("{:?}",k.options.grid)),
            "basis":c.basis,"basis_by_atom":c.basis_by_atom,
            "charge":c.charge,"multiplicity":c.multiplicity,"fitted_gw":c.gw.fitted,
            "auxiliary_basis":c.gw.auxiliary_basis,"qp_window_counts":window,
            "frozen_core":p.frozen[0],"frozen_virtual":p.frozen[1],
            "screening_frozen_core":p.frozen[2],"screening_frozen_virtual":p.frozen[3],
            "tda":p.optical.tda,"origin":"SCF","spins":q.spins.map(|s|format!("{s:?}")),
            "initial_roots":q.roots,"controls":controls});
        let data = json!({"schema":"behemoth.bse.crossing.1","task":self.task,
            "converged":true,"setup":run,"atoms":self.atoms,"coordinates_bohr":end.x,
"gap_convention":"singlet - triplet",
            "gap_eh":gap,"roots":p.optical.roots,"energy_eh":p.energy,
            "scf_eh":p.scf,"excitation_eh":p.optical.excitation,"gradients_eh_per_bohr":p.gradient,
            "tangent_eh_per_bohr":end.projected,
            "axes":end.axes,"slopes_eh_per_bohr":end.slopes,"details":end.details,
            "evaluations":end.evaluations,"checks":checks,"curvature":curvature,"cycles":self.cycles});
        fs::write(stage.join(&files[0]), serde_json::to_vec_pretty(&data)?)?;
        crate::advanced::records::collect(|out| {
            out.insert("crossing".into(), data.clone());
        });
        fs::write(stage.join(&files[1]), self.current)?;
        fs::write(stage.join(&files[2]), self.trajectory)?;
        println!(
            "  {} reached first-order convergence after {} evaluated points and {} search evaluations",
            self.task.to_uppercase(),
            self.cycles.len(),
            end.evaluations
        );
        println!(
            "  {}   surface energies in Eh   {:.12}   {:.12}   gap {gap:+.6e} Eh",
            self.method, p.energy[0], p.energy[1]
        );
        println!("  {}   {}   {}", files[0], files[1], files[2]);
        drop(self.file);
        fs::remove_file(self.path)?;
        Ok(())
    }
}
