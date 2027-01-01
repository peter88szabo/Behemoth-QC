use super::{BseSpin, Cli, GwGroundState, MethodChoice, PairOptions};
use crate::advanced::cli::{
    input::parse_input_bool, OptimizationCoordinateChoice, TwoElectronChoice,
};
use anyhow::{bail, ensure, Context, Result};
use behemoth::optimizer::branching_plane::BranchingOptions;

#[derive(Clone, Debug, Default)]
pub(crate) struct Options {
    pub(super) pair: PairOptions,
    pub(super) search: BranchingOptions,
    pub(super) check: Option<bool>,
    pub(super) curvature: Option<bool>,
    pub(super) curvature_bohr: Option<f64>,
    pub(super) probe_bohr: Option<f64>,
    singlet: Option<usize>,
    triplet: Option<usize>,
    gap: Option<f64>,
    cycles: Option<usize>,
    radius: Option<f64>,
    cosine: Option<f64>,
    margin: Option<f64>,
    isolation: Option<f64>,
}

impl Options {
    /// Distinguish an omitted key from a conflicting explicit default.
    pub(crate) fn set(&mut self, flag: &str, value: &str) -> Result<()> {
        fn assign<T>(slot: &mut Option<T>, value: T, label: &str) -> Result<()> {
            ensure!(
                slot.replace(value).is_none(),
                "repeated crossing option {label}"
            );
            Ok(())
        }
        let count = || {
            value
                .parse::<usize>()
                .with_context(|| format!("{flag} requires an integer"))
        };
        let real = || {
            value
                .parse::<f64>()
                .with_context(|| format!("{flag} requires a number"))
        };
        match flag {
            "--crossing-singlet" => assign(&mut self.singlet, count()?, flag),
            "--crossing-triplet" => assign(&mut self.triplet, count()?, flag),
            "--crossing-gap-eh" => assign(&mut self.gap, real()?, flag),
            "--crossing-max-cycles" => assign(&mut self.cycles, count()?, flag),
            "--crossing-step-bohr" => assign(&mut self.radius, real()?, flag),
            "--crossing-minimum-overlap" => assign(&mut self.cosine, real()?, flag),
            "--crossing-overlap-margin" => assign(&mut self.margin, real()?, flag),
            "--crossing-isolation-eh" => assign(&mut self.isolation, real()?, flag),
            "--crossing-curvature" => assign(&mut self.curvature, parse_input_bool(value)?, flag),
            "--crossing-curvature-step-bohr" => assign(&mut self.curvature_bohr, real()?, flag),
            "--crossing-check" => assign(&mut self.check, parse_input_bool(value)?, flag),
            "--crossing-check-step-bohr" => assign(&mut self.probe_bohr, real()?, flag),
            _ => bail!("unknown crossing option {flag}"),
        }
    }
}
pub(crate) fn configure(cli: &mut Cli, args: &[String]) -> Result<()> {
    let has = |v: &str| args.iter().any(|a| a == v);

    ensure!(
        !(cli.opt_meci && cli.gw.bse),
        "BSE geometry crossings require two spin channels. Select todo = MECP"
    );
    if !cli.gw.bse || !(cli.opt_meci || cli.opt_spincrossing) {
        ensure!(
            cli.bse_crossing.is_none() && !has("--mecp") && !has("--opt-mecp"),
            "@crossing and todo = MECP require a static GW-BSE search"
        );
        return Ok(());
    }
    let mut o = cli.bse_crossing.take().unwrap_or_default();
    let g = &mut cli.gw;
    ensure!(
        args.iter()
            .filter(|v| matches!(
                v.as_str(),
                "--opt-meci" | "--meci" | "--mecp" | "--opt-mecp" | "--opt-spincrossing"
            ))
            .count()
            == 1
            && !cli.energy
            && !cli.gradient
            && !cli.hessian
            && !cli.freq
            && !cli.opt
            && !cli.scan
            && !cli.opt_ts
            && !cli.opt_irc
            && !cli.conformer_search
            && !cli.opt_poormans_neb
            && !cli.opt_ts_with_rda
            && !cli.rda
            && cli.moldyn.is_none()
            && !cli.emission
            && cli.adiabatic.is_none()
            && cli.counterpoise.is_none()
            && cli.qmmm.task.is_none()
            && cli.lattice.is_none()
            && cli.nao.species_dir.is_none()
            && !cli.stda
            && !cli.stddft
            && !cli.casci
            && !cli.casscf.enabled
            && !cli.exact_response.enabled
            && !cli.apsg
            && !cli.rpa
            && !cli.tda
            && !cli.population
            && cli.localize.is_none()
            && !cli.electric_properties
            && !cli.natural_orbitals
            && !cli.wf2molden,
        "BSE MECP is standalone geometry searches"
    );
    ensure!(
        matches!(cli.method, MethodChoice::Hf | MethodChoice::Rks) && cli.multiplicity == 1
        && cli.two_electron != TwoElectronChoice::Rijk && !cli.direct_scf
        && !cli.solvation.enabled && !cli.embedding_requested && cli.point_charge_file.is_none()
        && cli.electric_field == [0.;3] && cli.dispersion.is_none() && cli.gcp.is_none()
        && g.ground == GwGroundState::SelfConsistentField,
        "crossings require an isolated closed-shell RHF/RKS SCF ground surface with conventional SCF integrals and no external or additive corrections"
    );
    ensure!(

 g.enabled && !g.qsgw && !g.bse_dynamical && !g.mp2_reference && !g.dipole.requested()
        && !g.cholesky && !g.contour && !g.tamm_dancoff_screening && g.bse_follow
        && g.virtual_cutoff.is_none() && g.screening_virtual_cutoff.is_none(),
        "crossings need tracked spin-free static BSE roots, fixed orbital counts, exact or fitted GW integrals and direct RPA screening"
    );
    ensure!(
        !has("--opt-coord") || matches!(cli.opt_coord, OptimizationCoordinateChoice::Cartesian),
        "BSE crossings currently use Cartesian coordinates"
    );
    cli.opt_coord = OptimizationCoordinateChoice::Cartesian;
    o.pair.search_roots = g.bse_roots;

    ensure!(
        !has("--bse-root")
            && !has("--meci-lower")
            && !has("--meci-upper")
            && (!has("--bse-spin") || (g.bse_singlet && g.bse_triplet)),
        "MECP takes singlet and triplet in @crossing. Omit @bse root and use spin = both"
    );
    o.pair.spins = [BseSpin::Singlet, BseSpin::Triplet];
    o.pair.roots = [o.singlet.unwrap_or(1), o.triplet.unwrap_or(1)];
    g.bse_singlet = true;
    g.bse_triplet = true;
    let q = &mut o.pair;
    q.minimum_overlap = o.cosine.unwrap_or(q.minimum_overlap);
    q.overlap_margin = o.margin.unwrap_or(q.overlap_margin);
    q.isolation_eh = o.isolation.unwrap_or(q.isolation_eh);
    q.validate()?;
    let t = &cli.optimization_tolerances;
    let s = &mut o.search;
    s.max_cycles = o.cycles.unwrap_or(s.max_cycles);
    s.trust_bohr = o.radius.unwrap_or(0.1);
    s.gap_eh = o
        .gap
        .or(t.energy)
        .or(has("--meci-gap").then_some(cli.meci_gap_tolerance))
        .unwrap_or(s.gap_eh);
    ensure!(
        (!has("--meci-gap") || cli.meci_gap_tolerance == s.gap_eh)
            && t.energy.is_none_or(|t| t == s.gap_eh),
        "conflicting crossing gap thresholds"
    );
    s.max_step = t.max_step.unwrap_or(s.max_step);
    s.rms_step = t.rms_step.unwrap_or(s.rms_step);
    s.max_gradient = t.max_gradient.unwrap_or(s.max_gradient);
    s.rms_gradient = t.rms_gradient.unwrap_or(s.rms_gradient);
    s.validate()?;
    ensure!(
        o.probe_bohr
            .is_none_or(|h| o.check == Some(true) && h.is_finite() && h > 0.),
        "check_step_bohr needs check = true and a finite positive displacement"
    );
    ensure!(
        o.curvature_bohr
            .is_none_or(|h| o.curvature == Some(true) && h.is_finite() && h > 0.),
        "curvature_step_bohr needs curvature = true and a finite positive displacement"
    );
    cli.bse_crossing = Some(o);
    Ok(())
}
