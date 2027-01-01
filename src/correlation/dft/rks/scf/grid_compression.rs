//! Opt-in ground-state grid study. The production SCF routines, one- and
//! two-electron operators, XC functionals and convergence tolerances are
//! held fixed. A separate displacement check tests scaled Pulay equations
//! for small residuals. No user-visible grid is replaced by these experiments.
//! Each job uses one geometry, one grid policy and a fresh RI-JK provider.
use super::*;
use crate::correlation::dft::{
    functionals::{LibxcHybridGga, LibxcMggaPair},
    GridLevel, GridPruning, MolecularGridOptions,
};
use crate::solver::kalman_diis::{KalmanDiisMode, KalmanDiisOptions};
use crate::solver::restricted_scf::{run_restricted_scf_with_kalman, RestrictedScfResult};
use anyhow::ensure;
use ndarray::s;

mod defect;
mod diagnostics;
mod moments;
mod positive;
type Mat = Array2<f64>;
const MB: usize = 8000;

/// AO integrator planning budget in MiB for the cache crossover control.
/// The ordinary and corrected runs use this same value for every grid.
/// The test harness caps the *entire* process independently of this hint.
fn grid_budget_mb() -> Result<usize> {
    let mb = std::env::var("BEHEMOTH_GRID_AO_MB").map_or(Ok(MB), |s| s.parse::<usize>())?;
    ensure!((MB..=21_500).contains(&mb), "invalid AO planning budget");
    Ok(mb)
}

#[derive(Clone, Copy, PartialEq)]
enum Method {
    Pbe,
    Pbe0,
    Scan,
}

/// Use the actual exchange and correlation parts of r²SCAN (no Laplacian).
fn scan() -> Result<LibxcMggaPair> {
    LibxcMggaPair::new("mgga_x_r2scan", "mgga_c_r2scan")
}

enum Quad {
    Pbe(PreparedGgaXcIntegrator<Pbe>),
    Pbe0(PreparedGgaXcIntegrator<LibxcHybridGga>),
    Scan(PreparedMggaXcIntegrator<LibxcMggaPair>),
}

impl Quad {
    /// Record the parent passes independently of SCF, in wall seconds.
    /// These timings exclude the grid plan, AO cache preparation and
    /// (for the terminal pass) the occupied-virtual diagnostic.
    fn record_parent(stage: &str, value: &XcIntegrationResult) {
        let t = &value.timings;
        eprintln!(
            "parent_pass {stage}_xc_s={:.8} {stage}_ao_s={:.8} {stage}_density_s={:.8} {stage}_functional_s={:.8} {stage}_matrix_s={:.8}",
            t.total_seconds, t.ao_evaluation_seconds, t.density_seconds,
            t.functional_seconds, t.xc_matrix_seconds
        );
    }

    /// Construct a normal Behemoth integrator. Its point ordering, screening
    /// and density evaluation are the same as in the restricted driver.
    fn new(m: &Molecule, method: Method, g: MolecularGrid) -> Result<Self> {
        let rep = RhfBasisRepresentation::Spherical;
        let mb = grid_budget_mb()?;
        let points = g.len();
        let rule = match method {
            Method::Pbe => Self::Pbe(PreparedGgaXcIntegrator::new(m, rep, g, Pbe, mb)?),
            Method::Pbe0 => Self::Pbe0(PreparedGgaXcIntegrator::new(
                m,
                rep,
                g,
                LibxcHybridGga::new("hyb_gga_xc_pbeh")?,
                mb,
            )?),
            Method::Scan => Self::Scan(PreparedMggaXcIntegrator::new(m, rep, g, scan()?, mb)?),
        };
        let cached = match &rule {
            Self::Pbe(q) => q.has_cached_ao_values(),
            Self::Pbe0(q) => q.has_cached_ao_values(),
            Self::Scan(q) => q.has_cached_ao_values(),
        };
        eprintln!(
            "integrator ao_points={points} ao_cached={}",
            usize::from(cached)
        );
        Ok(rule)
    }

    /// The one parent pass for fitting, or an independent post-run audit.
    fn integrate(
        &self,
        s: &RestrictedScfResult<KohnShamBuild>,
        o: usize,
    ) -> Result<XcIntegrationResult> {
        let (d, c) = (&s.density, &s.molecular_orbitals);
        match self {
            Self::Pbe(x) => x.integrate_with_orbitals(d, c, o),
            Self::Pbe0(x) => x.integrate_with_orbitals(d, c, o),
            Self::Scan(x) => x.integrate_with_orbitals(d, c, o),
        }
    }
}

use super::corrected_grid::{inner, ReferenceDifference};

/// Fixed geometry and same converged-state solver for every comparison.
/// RI-JK enters the Coulomb matrix. The grid method adds no auxiliary basis.
struct System<'a> {
    m: &'a Molecule,
    opts: RksOptions,
    jk: RiJkProvider,
    overlap: Mat,
    hcore: Mat,
    orth: Mat,
    initial: Mat,
    occ: usize,
    enuc: f64,
}

impl<'a> System<'a> {
    /// Mirror the spherical closed-shell molecular setup used by the RKS
    /// driver for gas-phase molecules with no external field or dispersion.
    fn new(m: &'a mut Molecule) -> Result<Self> {
        // The large hydrocarbon's RI exchange workspace exceeds 8,000 MiB.
        // Keep RI-JK and the AO integrator controls independent. Neither
        // adjusts the production input defaults or the process limit.
        let ri_mb = std::env::var("BEHEMOTH_GRID_RI_MB").map_or(Ok(MB), |s| s.parse::<usize>())?;
        ensure!(
            (MB..=12_000).contains(&ri_mb),
            "invalid RI memory allowance"
        );
        eprintln!("workspace ri_mb={ri_mb} grid_mb={}", grid_budget_mb()?);
        let opts = RksOptions {
            two_electron_mode: DftTwoElectronMode::Rijk(Default::default()),
            max_memory_mb: ri_mb,
            verbosity: 0,
            ..RksOptions::default()
        };
        let ne = m.electron_count()?;
        ensure!(ne > 0 && ne % 2 == 0, "need an even electron count");
        m.flatten_atom_orbital_info_for_hamiltonian();
        let pure = MolecularSphericalBasis::new(m);
        let sc = m.build_overlap_matrix();
        let hc = m.build_kinetic_matrix() + m.build_nuclear_attraction_matrix();
        let overlap = pure.transform_operator(&sc)?;
        let hcore = pure.transform_operator(&hc)?;
        let jk = prepare_rijk(m, &opts)?.unwrap();
        let orth = lowdin_orthogonalizer(&overlap, opts.overlap_eigenvalue_floor)?;
        let oc = lowdin_orthogonalizer(&sc, opts.overlap_eigenvalue_floor)?;
        let rhf = RhfOptions {
            basis_representation: opts.basis_representation,
            initial_guess: opts.initial_guess,
            initial_guess_minimal_basis: opts.initial_guess_minimal_basis.clone(),
            overlap_eigenvalue_floor: opts.overlap_eigenvalue_floor,
            ..RhfOptions::default()
        };
        let dc = build_initial_density(m, &sc, &hc, &oc, ne, &rhf)?;
        let initial = pure.project_initial_density(&dc, &overlap, ne)?;
        let enuc = nuclear_repulsion_energy(m)?;
        Ok(Self {
            m,
            opts,
            jk,
            overlap,
            hcore,
            orth,
            initial,
            occ: ne / 2,
            enuc,
        })
    }

    /// Either a finite number of warm-up iterations or one fully converged
    /// SCF. Restart the acceleration after a change of weights. The auxiliary
    /// provider, one-electron integrals and representation stay unchanged.
    fn solve(
        &self,
        q: &Quad,
        density: Mat,
        starting_orbitals: Option<&Mat>,
        limit: Option<usize>,
        anchor: Option<&ReferenceDifference>,
        time: &mut RksTimings,
    ) -> Result<RestrictedScfResult<KohnShamBuild>> {
        let l = LinAlg::new(Backend::Auto)?;
        let mut opt = self.opts.restricted_scf_options();
        if let Some(k) = limit {
            opt.max_iterations = k;
        } else if anchor.is_some()
            && std::env::var("BEHEMOTH_GRID_RETRY_ENDGAME").as_deref() == Ok("1")
        {
            // A displacement can start the compact inner SCF within a few
            // times the tolerance. The six-step progress heuristic can then
            // reject an otherwise converging solve. In an explicitly logged
            // diagnostic retry only, allow 18 steps to show progress. Keep
            // the iteration limit, convergence tests, other stall detectors
            // and every parent calculation unchanged.
            opt.scf_stall.endgame_window = 18;
            eprintln!("compact_retry endgame_window=18");
        }
        // After a correction, every residual in a fresh DIIS history may
        // already be tiny. Scale the Gram block by a common factor only
        // for the displacement control. The constrained Pulay minimizer
        // is unchanged in exact arithmetic. This is the same conditioning
        // used by restricted_scf_rescue, without a Kalman response model.
        let scaled = (anchor.is_some()
            && limit.is_none()
            && std::env::var("BEHEMOTH_GRID_SCALED").as_deref() == Ok("1"))
        .then(|| KalmanDiisOptions {
            mode: KalmanDiisMode::ScaledDiis,
            ..Default::default()
        });
        if scaled.is_some() {
            eprintln!("compact_scaled_diis=1");
        }
        let s = run_restricted_scf_with_kalman(
            &l,
            &self.overlap,
            &self.orth,
            self.occ,
            density,
            self.enuc,
            &opt,
            scaled.as_ref(),
            |input| {
                let (d, c, o) = (
                    input.density,
                    input.molecular_orbitals,
                    input.occupied_orbitals,
                );
                let mut b = match q {
                    Quad::Pbe(x) => build_kohn_sham_gga(
                        self.m,
                        d,
                        c,
                        o,
                        &self.hcore,
                        None,
                        Some(&self.jk),
                        x,
                        0.,
                        time,
                        None,
                        None,
                    )?,
                    // On hybrid restarts the previous occupied space is known.
                    // Keep its exchange matrix in the initial Fock build. Only
                    // the very first guess lacks occupied orbitals.
                    Quad::Pbe0(x) => build_kohn_sham_gga(
                        self.m,
                        d,
                        c.or(starting_orbitals),
                        o,
                        &self.hcore,
                        None,
                        Some(&self.jk),
                        x,
                        0.25,
                        time,
                        None,
                        None,
                    )?,
                    Quad::Scan(x) => build_kohn_sham_mgga(
                        self.m,
                        d,
                        c,
                        o,
                        &self.hcore,
                        None,
                        Some(&self.jk),
                        x,
                        0.,
                        time,
                        None,
                        None,
                    )?,
                };
                if let Some(reference) = anchor {
                    reference.apply(d, &mut b);
                }
                Ok(RestrictedScfBuild {
                    effective_matrix: b.kohn_sham_matrix.clone(),
                    electronic_energy: b.electronic_energy,
                    method_data: b,
                })
            },
            |_, _| {},
        )?;
        if let Some(reason) = s.failure.as_ref() {
            ensure!(
                limit == Some(s.iterations.len()) && reason.contains("did not converge in"),
                "SCF failure: {reason}"
            );
        }
        Ok(s)
    }

    /// Count all removals, including exactly zero Becke weights. A candidate
    /// with a different set of abscissae is not a subset of the reference.
    fn grid(
        &self,
        method: Method,
        opt: &MolecularGridOptions,
        label: &str,
    ) -> Result<MolecularGrid> {
        let building = Instant::now();
        let grid = MolecularGrid::build(self.m, opt)?;
        eprintln!(
            "stage={label} grid_s={:.6} plan_s={:.6}",
            building.elapsed().as_secs_f64(),
            grid.statistics().planning_seconds
        );
        let stats = grid.statistics();
        let nominal = self.m.atom.len() * opt.radial_points * opt.angular_points;
        let retained = stats.retained_points;
        eprintln!("counts role={label} nominal={nominal} angular_removed={} cutoff_removed={} retained={retained} negative={}",
            nominal-stats.candidate_points,stats.candidate_points-retained,
            grid.weights().iter().filter(|w|**w<0.).count());
        if method != Method::Scan {
            Ok(grid.spatially_ordered(
                super::super::super::gga_xc_integrator::preferred_gga_batch_points(
                    self.overlap.nrows(),
                ),
            ))
        } else {
            Ok(grid)
        }
    }
}

/// Read fixed molecular geometries for the grid comparison. All files are in Å.
/// All are fixed geometries. Only the explicit force checks request derivatives.
fn molecule(name: &str, basis: &str) -> Result<Molecule> {
    let repo = std::env::var("BEHEMOTH_GRID_DATA").unwrap_or_else(|_| env!("CARGO_MANIFEST_DIR").into());
    let xyz = match name {
        // Keep the path out of the comma-delimited benchmark identifiers.
        // As for the named examples, only neutral closed shells are supported.
        "external" => std::fs::read_to_string(std::env::var("BEHEMOTH_GRID_XYZ")?)?,
        "h2co" => "4
H2CO
O 0. 0. 1.2050
C 0. 0. 0.
H 0. 0.9429 -0.5876
H 0. -0.9429 -0.5876
"
        .to_string(),
        "water20" => {
            std::fs::read_to_string(format!("{repo}/validation/GMTKN55/WATER27/H2O20/struc.xyz"))?
        }
        "f22f" => {
            std::fs::read_to_string(format!("{repo}/validation/GMTKN55/IDISP/F22f/struc.xyz"))?
        }
        _ => {
            ensure!(
                name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'),
                "bad geometry identifier"
            );
            std::fs::read_to_string(format!(
                "{repo}/validation/QUESTDB/geometries/xyz/{name}.xyz"
            ))?
        }
    };
    Ok(Molecule::try_new(&xyz)?.basis(basis).charge(0).multi(1))
}

/// A more stringent comparison that also converges the parent density.
/// Between corrections take a limited number of cheap SCF steps on the
/// compressed rule. Each refresh recomputes the difference of the two XC
/// potentials on *one and the same* determinant, even if a truncated solve
/// returned its best determinant rather than the last one. No density from
/// this procedure is accepted until the standard, uncorrected parent SCF
/// independently satisfies its normal energy, commutator and orbital tests.
fn converge_parent(
    sys: &System<'_>,
    small: &Quad,
    parent: &Quad,
    mut density: Mat,
    mut orbitals: Mat,
    mut reference: ReferenceDifference,
    ts: &mut RksTimings,
) -> Result<RestrictedScfResult<KohnShamBuild>> {
    let steps = std::env::var("BEHEMOTH_GRID_STEPS").unwrap_or_else(|_| "7,5".into());
    let limits = steps
        .split(',')
        .map(str::parse::<usize>)
        .collect::<Result<Vec<_>, _>>()?;
    ensure!(
        limits.len() <= 6 && limits.iter().all(|n| (1..=30).contains(n)),
        "invalid microiteration schedule"
    );
    let mut builds = 0;
    let start = Instant::now();
    for (stage, &limit) in limits.iter().enumerate() {
        let s = sys.solve(
            small,
            density,
            Some(&orbitals),
            Some(limit),
            Some(&reference),
            ts,
        )?;
        builds += s.iterations.len() + 1;
        if stage + 1 < limits.len() {
            let vp = parent.integrate(&s, sys.occ)?;
            let vq = small.integrate(&s, sys.occ)?;
            builds += 1;
            reference = ReferenceDifference::new(&s.density, &vp, &vq);
        }
        density = s.density;
        orbitals = s.molecular_orbitals;
    }
    let before = start.elapsed().as_secs_f64();
    let t = Instant::now();
    let result = sys.solve(parent, density, Some(&orbitals), None, None, ts)?;
    let end = result
        .iterations
        .last()
        .context("missing parent SCF iteration")?;
    ensure!(
        result.failure.is_none()
            && end.energy_change < sys.opts.energy_tolerance
            && end.density_rms < sys.opts.density_tolerance
            && end.commutator_rms < sys.opts.orbital_gradient_tolerance,
        "parent did not independently converge"
    );
    eprintln!("polish micro_builds={builds} parent_refreshes={} micro_s={before:.6} parent_s={:.6} parent_commutator={:.8e} parent_density_rms={:.8e} parent_de={:.8e}", limits.len()-1, t.elapsed().as_secs_f64(),end.commutator_rms,end.density_rms,end.energy_change);
    Ok(result)
}

/// One isolated solve. Include every setup step and both SCF stages.
/// For checked energies include the cached parent evaluation in the wall
/// clock. Historical, uncorrected controls audit the parent after timing.
#[test]
#[ignore = "opt-in positive XC grid comparison"]
fn ground_state_grid_timing() -> Result<()> {
    let request = std::env::var("BEHEMOTH_GRID_TEST")?;
    let fields: Vec<_> = request.split(',').collect();
    let [name, basis, xc, label, rad, ang, pilot, seed] = fields.as_slice() else {
        anyhow::bail!("expected eight fields")
    };
    let method = match *xc {
        "pbe" => Method::Pbe,
        "pbe0" => Method::Pbe0,
        "r2scan" => Method::Scan,
        _ => anyhow::bail!("unknown functional"),
    };
    ensure!(
        method != Method::Pbe0 || *label != "positive",
        "dense pilot does not cover hybrids"
    );
    let mut mol = molecule(name, basis)?;
    diagnostics::displace(&mut mol)?;
    let target_name =
        std::env::var("BEHEMOTH_GRID_TARGET").unwrap_or_else(|_| "standard".to_string());
    let parent = MolecularGridOptions::default();
    let candidate = MolecularGridOptions {
        radial_points: rad.parse()?,
        angular_points: ang.parse()?,
        pruning: GridPruning::None,
        ..parent
    };
    // The New grid starts from the requested parent rule. Its own pilot
    // uses a small positive, independent product grid. "fixed" is the
    // uncompressed control for the same shell schedule.
    let scheme = std::env::var("BEHEMOTH_GRID_PRUNING").unwrap_or_else(|_| "amg".to_owned());
    let source = MolecularGridOptions {
        pruning: match scheme.as_str() {
            "amg" => parent.pruning,
            "light" => GridPruning::MultizoneLight,
            "static" => GridPruning::static_threshold_default(),
            "tight" => GridPruning::TightAdaptive,
            "product" => GridPruning::None,
            _ => anyhow::bail!("unknown parent pruning"),
        },
        ..candidate.clone()
    };
    if *label == "gradient" {
        return diagnostics::analytical(&mut mol, method, source, None).map(drop);
    }
    let block: usize = std::env::var("BEHEMOTH_GRID_GROUP")
        .unwrap_or_else(|_| "96".to_string())
        .parse()?;
    // "checked" includes a final parent energy evaluation in the timer.
    // "reuse" does the same but simply reuses the positive pilot grid,
    // quantifying the contribution of the moment compression itself.
    // "coarse_final" is a two-grid control. Run an ordinary SCF on the
    // pilot and only then evaluate the energy on the large grid. No
    // compressed nodes, potential correction or preliminary SCF restart.
    let coarse_final = *label == "coarse_final";
    // "strict" is an independent test of SCF acceleration at full accuracy.
    // It always ends with conventional SCF convergence on the parent grid.
    let strict = matches!(*label, "strict" | "strict_ordinary");
    // The defect study monitors additional updates before certifying
    // the parent and computing analytical forces at stationarity.
    let iterate = matches!(*label, "defect_ordinary" | "defect_tch");
    let ordinary = matches!(
        *label,
        "ordinary" | "strict_ordinary" | "ordinary_refresh" | "defect_ordinary"
    );
    let refresh = matches!(*label, "refreshed" | "ordinary_refresh");
    let local = iterate
        || refresh
        || matches!(
            *label,
            "new" | "bare" | "checked" | "reuse" | "strict" | "ordinary" | "strict_ordinary"
        );
    let checked = refresh || matches!(*label, "checked" | "reuse" | "coarse_final" | "ordinary");
    let mut validation = None;
    let opt = match *label {
        "coarse" => MolecularGridOptions::from_level(GridLevel::Coarse),
        "economy" => MolecularGridOptions::from_level(GridLevel::Economy),
        "standard" => parent.clone(),
        "loose8" | "loose6" | "loose5" | "loose4" => {
            // Isolate how much the conventional SCF gains by changing only
            // the default AMG error tolerance, at identical grid ceilings.
            let mut rule = source.clone();
            let GridPruning::Amg {
                ref mut threshold, ..
            } = rule.pruning
            else {
                anyhow::bail!("loosened AMG requires the AMG schedule")
            };
            // These are reference SCFs with no pilot, correction or reweighting.
            // The two loosest thresholds test the cost crossover with an
            // ordinary corrected grid while retaining the same angular ceiling.
            *threshold = match *label {
                "loose8" => 1e-8,
                "loose6" => 1e-6,
                "loose5" => 1e-5,
                "loose4" => 1e-4,
                _ => unreachable!(),
            };
            rule
        }
        "fine" => MolecularGridOptions::from_level(GridLevel::Fine),
        "raw" | "positive" | "anchored" => candidate,
        "fixed" => source.clone(),
        "bare" | "new" | "checked" | "reuse" | "strict" | "coarse_final" | "ordinary"
        | "strict_ordinary" | "refreshed" | "ordinary_refresh" | "defect_ordinary"
        | "defect_tch" => {
            let (r, a) = match *seed {
                "tiny" => (18, 26),
                "small" => (25, 38),
                "medium" => (28, 50),
                "large" => (35, 86),
                _ => anyhow::bail!("unknown pilot"),
            };
            MolecularGridOptions {
                radial_points: r,
                angular_points: a,
                pruning: GridPruning::None,
                ..parent.clone()
            }
        }
        _ => anyhow::bail!("bad experiment"),
    };
    let t0 = Instant::now();
    let sys = System::new(&mut mol)?;
    let mut ts = RksTimings::default();
    let setup = t0.elapsed().as_secs_f64();
    let mut density = sys.initial.clone();
    let mut starting_orbitals = None;
    let mut anchor = None;
    let mut prepared = None;
    let mut iterations = 0;
    eprintln!(
        "basis_functions={} occupied={} calibration_target={target_name} schedule={scheme}",
        sys.overlap.nrows(),
        sys.occ
    );
    let mut grid = sys.grid(method, &opt, if local { "seed" } else { "scf" })?;
    let mut points = grid.len();
    let mut warm = 0.;
    let mut target_seconds = 0.;
    let mut fit_seconds = 0.;
    let mut seed_size = 0;
    if local {
        let t = Instant::now();
        seed_size = points;
        let k: usize = pilot.parse()?;
        let pilot_rule = Quad::new(sys.m, method, grid.clone())?;
        let initial = sys.solve(
            &pilot_rule,
            density,
            None,
            (k > 0).then_some(k),
            None,
            &mut ts,
        )?;
        iterations = initial.iterations.len();
        // Unless the pilot is itself the control, discard its AO cache
        // before allocating the large parent cache.
        let saved_pilot = (*label == "reuse").then_some(pilot_rule);
        warm = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let parent_grid = sys.grid(method, &source, "parent")?;
        let (small, target, parent_rule) = if ordinary {
            // Fixed independent product grid. Only this grid changes between
            // an ordinary and a Tchakaloff comparison at a common size.
            let (r, a) = diagnostics::ordinary_order(sys.m.atom.len())?;
            let rule = Quad::new(sys.m, method, parent_grid)?;
            let target = rule.integrate(&initial, sys.occ)?;
            let simple = sys.grid(
                method,
                &MolecularGridOptions {
                    radial_points: r,
                    angular_points: a,
                    pruning: GridPruning::None,
                    ..parent.clone()
                },
                "ordinary",
            )?;
            eprintln!("ordinary radial_order={r} angular_order={a}");
            (simple, target, rule)
        } else if *label == "reuse" {
            let rule = Quad::new(sys.m, method, parent_grid)?;
            let target = rule.integrate(&initial, sys.occ)?;
            (grid, target, rule)
        } else {
            positive::compress(&sys, method, parent_grid, &initial, block)?
        };
        Quad::record_parent("first", &target);
        if checked || strict || iterate {
            validation = Some(parent_rule);
        } else {
            drop(parent_rule);
        }
        target_seconds = t.elapsed().as_secs_f64();
        let t = Instant::now();
        points = small.len();
        ensure!(
            small.weights().iter().all(|&x| x > 0. && x.is_finite()),
            "nonpositive weight"
        );
        eprintln!(
            "counts role=scf nominal={} angular_removed=0 cutoff_removed={} retained={} negative=0",
            small.statistics().candidate_points,
            small.statistics().candidate_points - points,
            points
        );
        let base = if let Some(q) = saved_pilot {
            q
        } else {
            Quad::new(sys.m, method, small.clone())?
        };
        let coarse = base.integrate(&initial, sys.occ)?;
        if *label != "reuse" && !ordinary {
            let mismatch = (coarse.xc_energy - target.xc_energy)
                .abs()
                .max((coarse.integrated_electron_count - target.integrated_electron_count).abs());
            ensure!(mismatch < 2e-8, "pilot mismatch: {mismatch}");
        }
        if *label != "bare" {
            anchor = Some(ReferenceDifference::new(&initial.density, &target, &coarse));
        }
        prepared = Some(base);
        grid = small;
        fit_seconds = t.elapsed().as_secs_f64();
        starting_orbitals = Some(initial.molecular_orbitals);
        density = initial.density;
    } else if matches!(*label, "positive" | "anchored") {
        let t = Instant::now();
        let seed_grid = match *seed {
            "same" => grid.clone(),
            "medium" => sys.grid(
                method,
                &MolecularGridOptions {
                    radial_points: 28,
                    angular_points: 50,
                    pruning: GridPruning::None,
                    ..parent.clone()
                },
                "seed",
            )?,
            "coarse" => sys.grid(
                method,
                &MolecularGridOptions::from_level(GridLevel::Coarse),
                "seed",
            )?,
            _ => anyhow::bail!("invalid seed"),
        };
        seed_size = seed_grid.len();
        let k: usize = pilot.parse()?;
        let pilot_rule = Quad::new(sys.m, method, seed_grid)?;
        let initial = sys.solve(
            &pilot_rule,
            density,
            None,
            (k > 0).then_some(k),
            None,
            &mut ts,
        )?;
        iterations = initial.iterations.len();
        warm = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let target_rule = match target_name.as_str() {
            "custom" => source.clone(),
            "standard" => parent.clone(),
            "product" => MolecularGridOptions {
                pruning: GridPruning::None,
                ..parent.clone()
            },
            "fine" => MolecularGridOptions::from_level(GridLevel::Fine),
            _ => anyhow::bail!("unknown reference quadrature"),
        };
        let target = Quad::new(sys.m, method, sys.grid(method, &target_rule, "parent")?)?
            .integrate(&initial, sys.occ)?;
        target_seconds = t.elapsed().as_secs_f64();
        let t = Instant::now();
        if *label == "anchored" {
            ensure!(
                grid.weights().iter().all(|&x| x > 0.),
                "expected a positive candidate"
            );
            let base = if *seed == "same" {
                pilot_rule
            } else {
                Quad::new(sys.m, method, grid.clone())?
            };
            let coarse = base.integrate(&initial, sys.occ)?;
            anchor = Some(ReferenceDifference::new(&initial.density, &target, &coarse));
            prepared = Some(base);
        } else {
            moments::fit(
                sys.m,
                method,
                &mut grid,
                &initial.molecular_orbitals,
                sys.occ,
                &target,
            )?;
        }
        fit_seconds = t.elapsed().as_secs_f64();
        starting_orbitals = Some(initial.molecular_orbitals);
        density = initial.density;
    }
    let final_quad = match prepared {
        Some(q) => q,
        None => Quad::new(sys.m, method, grid)?,
    };
    if iterate {
        let parent_rule = validation.context("iteration requires the original grid")?;
        let history = defect::iterate(
            &sys,
            &final_quad,
            &parent_rule,
            density,
            starting_orbitals.context("missing pilot orbitals")?,
            anchor.context("missing initial XC correction")?,
            &mut ts,
        )?;
        if std::env::var("BEHEMOTH_GRID_DIRECT_FORCE").as_deref() == Ok("1") {
            drop(final_quad);
            let (mut rks, opts, prepared) =
                defect::stationary(sys, parent_rule, source, history, ts)?;
            // Use the same post-SCF bookkeeping as the production driver.
            // Even with no dispersion, this supplies one zero gradient per atom.
            add_molecular_corrections(&mut mol, &opts, &mut rks)?;
            let elapsed = t0.elapsed().as_secs_f64();
            rks.timings.total_seconds = elapsed;
            eprintln!("defect_run request={request} seconds={elapsed:.8} points={points}");
            return defect::direct_force(&mut mol, method, rks, &opts, prepared);
        }
        let elapsed = t0.elapsed().as_secs_f64();
        // Release both AO caches and the RI provider before the independent
        // production SCF and gradient. Its starting density is the sole input
        // from the iteration. No approximate determinant is tagged converged.
        drop((parent_rule, final_quad, sys));
        eprintln!("defect_run request={request} seconds={elapsed:.8} points={points}");
        return defect::finish(&mut mol, method, source, history);
    }
    let last = Instant::now();
    if refresh {
        // Test a second linearization close to the final determinant.
        // Recompute the energy offset AND the potential from both grids,
        // never change the selected points in the middle of an SCF.
        let stage = sys.solve(
            &final_quad,
            density,
            starting_orbitals.as_ref(),
            Some(7),
            anchor.as_ref(),
            &mut ts,
        )?;
        let rule = validation.as_ref().context("missing parent for refresh")?;
        let large = rule.integrate(&stage, sys.occ)?;
        Quad::record_parent("second", &large);
        let compact = final_quad.integrate(&stage, sys.occ)?;
        anchor = Some(ReferenceDifference::new(&stage.density, &large, &compact));
        eprintln!(
            "refresh iterations_before_refresh={} refresh_s={:.6}",
            stage.iterations.len(),
            last.elapsed().as_secs_f64()
        );
        density = stage.density;
        starting_orbitals = Some(stage.molecular_orbitals);
    }
    let s = if strict {
        // Intermediate microiterations may be truncated. Their sole output
        // is the new initial density for an unmodified parent SCF.
        converge_parent(
            &sys,
            &final_quad,
            validation.as_ref().unwrap(),
            density,
            starting_orbitals.unwrap(),
            anchor.unwrap(),
            &mut ts,
        )?
    } else {
        sys.solve(
            &final_quad,
            density,
            starting_orbitals.as_ref(),
            None,
            anchor.as_ref(),
            &mut ts,
        )?
    };
    let finish = last.elapsed().as_secs_f64();
    let it = s.iterations.len();
    let start = Instant::now();
    let mut reported = s.total_energy;
    let mut count = s.final_build.method_data.integrated_electron_count;
    let mut wall = t0.elapsed().as_secs_f64();
    let mut verification = 0.;
    let mut delta = None;
    if (local && !strict) || coarse_final || matches!(*label, "positive" | "anchored") {
        let comparison = if local || coarse_final {
            &source
        } else {
            &parent
        };
        let reference = match validation {
            Some(rule) => rule.integrate(&s, sys.occ)?,
            None => Quad::new(sys.m, method, sys.grid(method, comparison, "audit")?)?
                .integrate(&s, sys.occ)?,
        };
        if checked {
            Quad::record_parent("last", &reference);
            // At a fixed final density, kinetic, nuclear and Coulomb terms
            // are identical. Replace only the approximate XC contribution.
            // This measures the parent functional on the approximate orbitals.
            // The residual below quantifies the remaining orbital mismatch.
            reported += reference.xc_energy - s.final_build.method_data.xc_energy;
            count = reference.integrated_electron_count;
        }
        let v = &reference.xc_matrix - &s.final_build.method_data.xc_matrix;
        let c = &s.molecular_orbitals;
        let ov = c
            .slice(s![.., ..sys.occ])
            .t()
            .dot(&v)
            .dot(&c.slice(s![.., sys.occ..]));
        eprintln!(
            "audit delta_xc={:.10e} residual={:.6e} audit_s={:.6}",
            reference.xc_energy - s.final_build.method_data.xc_energy,
            ov.iter().map(|x| x * x).sum::<f64>().sqrt(),
            start.elapsed().as_secs_f64()
        );
        delta = Some(v);
        if checked {
            verification = start.elapsed().as_secs_f64();
            wall = t0.elapsed().as_secs_f64();
        }
    }
    ensure!(
        reported.is_finite() && count.is_finite(),
        "non-finite ground-state result"
    );
    eprintln!("result request={request} points={points} seed_points={seed_size} iterations={it} warmup={iterations} energy={reported:.14} count={count:.9} wall={wall:.6} setup={setup:.6} pilot={warm:.6} target={target_seconds:.6} fit={fit_seconds:.6} final_scf={finish:.6} verify={verification:.6} compact_energy={:.14} compact_electrons={:.9} xc={:.6}",
        s.total_energy,s.final_build.method_data.integrated_electron_count,ts.fused_xc_seconds);
    // Post-SCF diagnostics have the same scope for Old and New. They are
    // recorded separately from all energy work, including verification.
    diagnostics::stationarity(&sys, &s, delta.as_ref())?;
    drop(sys);
    diagnostics::dipole(&mut mol, &s.density)?;
    Ok(())
}

/// Check the spin-summed energy convention, including the two off-diagonal
/// AO entries, independently of any numerical molecular integral.
#[test]
fn charge_energy_compression_preserves_first_variation() {
    use ndarray::array;
    let p0 = array![[1.5, 0.25], [0.25, 0.5]];
    let direction = array![[0.15, -0.07], [-0.07, -0.15]];
    let data = |e, v| XcIntegrationResult {
        xc_energy: e,
        integrated_electron_count: 2.,
        xc_matrix: v,
        timings: Default::default(),
    };
    let parent = data(-0.88, array![[-0.3, 0.05], [0.05, -0.55]]);
    let small = data(-0.85, array![[-0.42, 0.02], [0.02, -0.48]]);
    let correction = ReferenceDifference::new(&p0, &parent, &small);
    let at = |step: f64| {
        let d = &p0 + &(&direction * step);
        let mut b = KohnShamBuild {
            nonlocal_correlation_energy: 0.,
            coulomb: None,
            xc_matrix: small.xc_matrix.clone(),
            kohn_sham_matrix: small.xc_matrix.clone(),
            two_electron_energy: 0.,
            xc_energy: small.xc_energy + step * inner(&direction, &small.xc_matrix),
            electronic_energy: small.xc_energy + step * inner(&direction, &small.xc_matrix),
            integrated_electron_count: 2.,
        };
        correction.apply(&d, &mut b);
        assert!(b
            .xc_matrix
            .iter()
            .zip(&parent.xc_matrix)
            .all(|(a, b)| (a - b).abs() < 1e-14));
        assert_eq!(b.kohn_sham_matrix, b.xc_matrix);
        assert_eq!(b.electronic_energy, b.xc_energy);
        b.xc_energy
    };
    assert!((at(0.) - parent.xc_energy).abs() < 1e-14);
    let slope = (at(1e-4) - at(-1e-4)) / 2e-4;
    assert!((slope - inner(&direction, &parent.xc_matrix)).abs() < 1e-10);
}
