//! Search one static singlet and one static triplet surface using two
//! analytic gradients. The signed difference normal is S minus T. The
//! solver projects out translations and rotations before stepping.
use super::{
    evaluate_prepared, reference, settings, BseRootFollower, BseSpin, Cli, GwGroundState,
    MethodChoice, Molecule, Providers, QuasiparticleWindow, Settings, Surface,
};
use crate::advanced::cli::photochemistry_driver::output;
use anyhow::{ensure, Context, Result};
use behemoth::optimizer::{
    branching_plane::InternalProjector, optimize_spin_crossing_pair, SpinCrossingCoordinateMode,
    SpinCrossingOptions,
};
use serde_json::{json, Value};
use std::path::Path;
use std::rc::Rc;
mod controls;
mod curvature;
mod probes;
mod report;
#[cfg(test)]
mod tests;

pub(crate) use controls::{configure, Options};
use report::History;

#[derive(Clone, Copy, Debug)]
struct PairOptions {
    spins: [BseSpin; 2],
    roots: [usize; 2],
    search_roots: usize,
    minimum_overlap: f64,
    overlap_margin: f64,
    isolation_eh: f64,
}

impl Default for PairOptions {
    fn default() -> Self {
        Self {
            spins: [BseSpin::Singlet, BseSpin::Triplet],
            roots: [1, 1],
            search_roots: 6,
            minimum_overlap: 0.65,
            overlap_margin: 0.05,
            isolation_eh: 1e-5,
        }
    }
}
impl PairOptions {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.roots
                .iter()
                .all(|r| (1..=self.search_roots).contains(r)),
            "both MECP roots must lie inside the @bse roots window"
        );
        ensure!(
            self.minimum_overlap > 0.
                && self.minimum_overlap <= 1.
                && (0.0..1.0).contains(&self.overlap_margin)
                && self.isolation_eh > 0.
                && self.isolation_eh.is_finite(),
            "invalid MECP overlap or same-spin isolation threshold"
        );
        Ok(())
    }
}
struct OpticalPoint {
    tracks: [BseRootFollower; 2],
    roots: [usize; 2],
    excitation: [f64; 2],
    overlaps: [f64; 2],
    occupied_cosines: [f64; 2],
    outside: [f64; 2],
    separation: [Option<f64>; 2],
    tda: bool,
}

fn initial_settings(cli: &Cli) -> Result<Settings> {
    let mut c = cli.clone();
    c.gw.bse_singlet = true;
    c.gw.bse_triplet = false;
    settings(&c)
}
/// A fresh SCF at each geometry avoids hidden dependence on rejected trials.
/// Only the physical tracking frame and the orbital counts persist.
struct PairSurface<'a> {
    molecule: &'a Molecule,
    s: Settings,
    request: PairOptions,
    window: Option<QuasiparticleWindow>,
}

struct Point {
    optical: OpticalPoint,
    scf: f64,
    energy: [f64; 2],
    gradient: Option<[Vec<f64>; 2]>,
    frozen: [usize; 4],
}

impl PairSurface<'_> {
    // Only accepted frames can replace the tracking reference.
    fn at(&mut self, x: &[f64], anchor: Option<&Point>, energies_only: bool) -> Result<Point> {
        ensure!(
            x.len() == 3 * self.molecule.atom.len() && x.iter().all(|v| v.is_finite()),
            "invalid geometry for a BSE crossing"
        );
        let mut m = self.molecule.clone();
        for (i, p) in x.chunks_exact(3).enumerate() {
            m.atom[i].coord.copy_from_slice(p);
            m.xyz[i] = m.atom[i].coord;
        }

        let (r, scf_point) = reference(&mut m, &self.s, true)?;
        let scf = scf_point.as_ref().context("missing common SCF surface")?.0;
        let resolved = self.s.cli.gw.resolved(&m, r.occupied())?;
        let providers = Providers::build(&m, &self.s, &r)?;
        let tracks = anchor
            .map(|p| p.optical.tracks.clone())
            .unwrap_or_else(|| self.request.roots.map(|k| BseRootFollower::new(k - 1)));
        let mut optical = OpticalPoint {
            tracks,
            roots: [0; 2],
            excitation: [0.; 2],
            overlaps: [0.; 2],
            occupied_cosines: [0.; 2],
            outside: [0.; 2],
            separation: [None; 2],
            tda: resolved.bse_tamm_dancoff,
        };
        let mut energy = [0.; 2];
        let mut derivatives = [Vec::new(), Vec::new()];
        for a in 0..2 {
            let mut s = self.s.clone();
            s.cli.gw.bse_singlet = a == 0;
            s.cli.gw.bse_triplet = a == 1;
            s.cli.gw.bse_root = self.request.roots[a];
            let spin = self.request.spins[a];
            s.surface = Surface::Excited(spin);
            let tracker = &mut optical.tracks[a];
            tracker.prepare_geometry(&m, r.representation(), self.request.search_roots)?;
            let p = evaluate_prepared(
                &mut m,
                &s,
                Some(tracker),
                &mut self.window,
                &r,
                scf_point.clone(),
                &providers,
            )?;
            let id = tracker.last.context("missing tracking decision")?;
            let (occ, runner_up, gap) = tracker
                .geometry_diagnostics()
                .context("missing tracking diagnostics")?;
            ensure!(p.state==Some(id.state) && id.overlap>=self.request.minimum_overlap && occ>=self.request.minimum_overlap &&
            id.overlap-runner_up>=self.request.overlap_margin && gap.is_none_or(|v|v>=self.request.isolation_eh),
           "{spin:?} root {} ambiguous: overlap {:.7}, occupied {:.7}, competing {:.7}, isolation {:?} Eh",
           id.state+1,id.overlap,occ,runner_up,gap);
            optical.roots[a] = id.state + 1;
            optical.overlaps[a] = id.overlap;
            optical.occupied_cosines[a] = occ;
            optical.outside[a] = runner_up;
            optical.separation[a] = gap;
            optical.excitation[a] = p.correlation_energy;
            energy[a] = p.total();
            ensure!(
                p.gradient.len() * 3 == x.len()
                    && p.gradient.iter().flatten().all(|z| z.is_finite())
                    && energy[a].is_finite(),
                "invalid energy or derivative"
            );
            derivatives[a] = p.gradient.into_iter().flatten().collect();
        }
        let gradient = (!energies_only).then_some(derivatives);
        let frozen = [
            resolved.frozen_core,
            resolved.frozen_virtual,
            resolved
                .screening_frozen_core
                .unwrap_or(resolved.frozen_core),
            resolved
                .screening_frozen_virtual
                .unwrap_or(resolved.frozen_virtual),
        ];
        ensure!(
            anchor.is_none_or(|a| a.frozen == frozen),
            "changed active space in crossing search"
        );
        Ok(Point {
            optical,
            scf,
            energy,
            gradient,
            frozen,
        })
    }
}

impl Point {
    fn gradients(&self) -> Result<[&[f64]; 2]> {
        let [a, b] = self
            .gradient
            .as_ref()
            .context("search requires two total gradients")?;
        Ok([a, b])
    }

    fn gap(&self) -> f64 {
        self.optical.excitation[0] - self.optical.excitation[1]
    }
}
/// Preserve the retained analytic point even after the optimizer consumes
/// its final anchor. The displaced checks always match to this same point.
struct Endpoint {
    x: Vec<f64>,
    state: Rc<Point>,
    axes: Vec<Vec<f64>>,
    slopes: Vec<f64>,
    projected: Vec<f64>,
    evaluations: usize,
    details: Value,
}
fn spin(
    surface: &mut PairSurface,
    x: Vec<f64>,
    opts: &Options,
    history: &mut History,
) -> Result<Endpoint> {
    let o = &opts.search;
    let controls = SpinCrossingOptions {
        coordinate_mode: SpinCrossingCoordinateMode::Cartesian,
        multiplicities: Some((1, 3)),
        max_cycles: o.max_cycles,
        energy_tol: o.gap_eh,
        max_step: o.max_step,
        rms_step: o.rms_step,
        max_gradient: o.max_gradient,
        rms_gradient: o.rms_gradient,
        step_max_component: o.trust_bohr,
        trajectory_file: None,
        verbosity: 0,
        ..Default::default()
    };
    let mut last = None;
    let mut evaluations = 0;
    let result = optimize_spin_crossing_pair(
        x,
        None,
        |coords, gradients| {
            evaluations += 1;
            let p = surface.at(coords, last.as_ref(), gradients.is_none())?;
            let [s, t] = p.energy;
            if let Some((a, b)) = gradients {
                let [gs, gt] = p.gradients()?;
                a.copy_from_slice(gs);
                b.copy_from_slice(gt);
                let rigid = InternalProjector::new(coords)?;
                rigid.apply(a)?;
                rigid.apply(b)?;
                let (axis, slope) = probes::spin_normal(a, b)?;
                let tangent = probes::remove(a, &axis);
                history.record(coords, &p, &tangent, json!({"gap_slope_eh_per_bohr":slope}))?;
                last = Some(p);
            }
            Ok((s, t))
        },
        controls,
    )?;
    ensure!(
        result.converged,
        "MECP after {} cycles, gap {:+.8e} Eh. {}",
        result.cycles,
        result.energy_gap(),
        result.message
    );
    let point = result.points.last().context("missing MECP diagnostics")?;
    let (axis, slope) = probes::spin_normal(&point.gradient_a, &point.gradient_b)?;
    Ok(Endpoint {
        x: result.x,
        state: Rc::new(last.context("no evaluated MECP geometry")?),
        axes: vec![axis],
        slopes: vec![slope],
        projected: point.parallel_gradient.clone(),
        evaluations,
        details: json!({"effective_gradient_eh_per_bohr":result.effective_gradient,
            "proposed_step_bohr":point.step}),
    })
}

/// The success marker covers geometry, history and all requested probes.
/// An interrupted or unconverged job leaves an explicitly provisional log.
pub(crate) fn run(mol: &Molecule, cli: &Cli) -> Result<()> {
    run_in(mol, cli, Path::new("."))
}

/// Keep all files, including provisional records, in the chosen job
/// directory. This also lets molecular tests exercise the real writer.
fn run_in(mol: &Molecule, cli: &Cli, dir: &Path) -> Result<()> {
    // A crossing search is one optimization trajectory. Freeze the angular
    // orders even with adaptive pruning, including rejected line-search
    // trials, both spin sectors and the final displacement stencils. The
    // grid points and Becke fractions still follow the moving nuclei.
    let _grid = behemoth::correlation::dft::TrajectoryGridFreeze::engage();
    let o = cli
        .bse_crossing
        .as_ref()
        .context("no BSE crossing controls")?;
    let task = "mecp";
    let files = [
        format!("{task}.json"),
        format!("{task}_geometry.xyz"),
        format!("{task}_trajectory.xyz"),
    ];
    let names = files.iter().map(String::as_str).collect::<Vec<_>>();
    output::publish(dir, task, &names, |stage| {
        let mut surface = PairSurface {
            molecule: mol,
            s: initial_settings(cli)?,
            request: o.pair,
            window: None,
        };
        let x = mol.atom.iter().flat_map(|a| a.coord).collect();
        let mut history = History::new(dir, task, &surface)?;
        let end = spin(&mut surface, x, o, &mut history)?;
        let checks = if o.check == Some(true) {
            probes::check(&mut surface, &end, o.probe_bohr.unwrap_or(1e-3))?
        } else {
            Value::Null
        };
        let curvature = if o.curvature == Some(true) {
            curvature::check(&mut surface, &end, o)?
        } else {
            Value::Null
        };
        history.finish(stage, &files, &surface, o, &end, checks, curvature)
    })
}
