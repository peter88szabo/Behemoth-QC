//! Resolve one neutral analytical gradient surface before dispatch.
//! Method and workflow controls have equal precedence. Two explicit,
//! incompatible root choices are errors irrespective of input order.

use anyhow::{bail, ensure, Context, Result};

use super::super::{Cli, MethodChoice};

/// User options. An absent value inherits the method block or its default.
/// Root labels are one based throughout the input and reporting layers.
#[derive(Clone, Debug, Default)]
pub(crate) struct Options {
    pub(super) root: Option<usize>,
    pub(super) roots: Option<usize>,
    pub(super) follow: Option<bool>,
    use_input: Option<bool>,
    cycles: Option<usize>,
    pub(super) guess: Option<String>,
}

impl Options {
    /// Parse one dimensionless control. Counts are positive integers and
    /// "input" is the user's assertion that R0 is already relaxed.
    pub(in crate::advanced::cli) fn set(&mut self, flag: &str, value: &str) -> Result<()> {
        let count = || -> Result<usize> {
            let n = value
                .parse::<usize>()
                .with_context(|| format!("{flag} requires a positive integer"))?;
            ensure!(n > 0, "{flag} counts from one");
            Ok(n)
        };
        match flag {
            "--adiabatic-root" => set_once(&mut self.root, count()?, flag)?,
            "--adiabatic-roots" => set_once(&mut self.roots, count()?, flag)?,
            "--adiabatic-max-cycles" => set_once(&mut self.cycles, count()?, flag)?,
            "--adiabatic-ground" => {
                let input = match value.to_ascii_lowercase().as_str() {
                    "input" => true,
                    "optimize" => false,
                    _ => bail!("@adiabatic ground must be optimize or input"),
                };
                set_once(&mut self.use_input, input, flag)?;
            }
            "--adiabatic-follow" => {
                let overlap = match value.to_ascii_lowercase().as_str() {
                    "overlap" => true,
                    "index" => false,
                    _ => bail!("@adiabatic follow must be overlap or index"),
                };
                set_once(&mut self.follow, overlap, flag)?;
            }

            "--adiabatic-excited-guess" => {
                ensure!(!value.trim().is_empty(), "empty excited_guess");
                set_once(&mut self.guess, value.to_owned(), flag)?;
            }
            _ => bail!("unknown adiabatic control {flag}"),
        }
        Ok(())
    }

    /// The two geometry optimizations share a per-surface iteration limit.
    pub(super) fn cycles(&self) -> usize {
        self.cycles.unwrap_or(100)
    }

    /// Default to a fully relaxed electronic gap. The input shortcut is
    /// useful for a previously converged geometry of the same model.
    pub(super) fn relax_ground(&self) -> bool {
        !self.use_input.unwrap_or(false)
    }

    /// Resolve the target and the search window together. CC/ADC default to
    /// computing through the selected state. TDDFT and BSE retain their
    /// ordinary response window unless a larger target requires more roots.
    fn window(
        &self,
        native_root: Option<usize>,
        native_roots: Option<usize>,
        default_roots: usize,
    ) -> Result<(usize, usize)> {
        let root = combine(self.root, native_root, 1, "root")?;
        let roots = combine(self.roots, native_roots, default_roots.max(root), "roots")?;
        ensure!(
            root > 0 && root <= roots,
            "Adiabatic needs an excited root between 1 and roots = {roots}, got {root}"
        );
        Ok((root, roots))
    }
}

/// Catch duplicate CLI controls, including mixed-case aliases from an input.
fn set_once<T>(field: &mut Option<T>, value: T, flag: &str) -> Result<()> {
    ensure!(field.is_none(), "duplicate {flag}");
    *field = Some(value);
    Ok(())
}

/// Accept redundant identical settings across two independent input blocks.
fn combine<T: Copy + PartialEq>(
    workflow: Option<T>,
    method: Option<T>,
    fallback: T,
    key: &str,
) -> Result<T> {
    ensure!(
        !matches!((workflow, method), (Some(a), Some(b)) if a != b),
        "conflicting {key} in @adiabatic and the excited-state method controls"
    );
    Ok(workflow.or(method).unwrap_or(fallback))
}

/// Merge workflow controls after all CLI flags have been read. Mark this as
/// a minimum search so that reference, gradient, memory and solvent checks
/// match Opt exactly. The dedicated dispatcher consumes the job before Opt.
pub(in crate::advanced::cli) fn configure(cli: &mut Cli, args: &[String]) -> Result<()> {
    let Some(o) = cli.adiabatic.as_mut() else {
        return Ok(());
    };
    let has = |s: &str| args.iter().any(|a| a == s);
    ensure!(
        args.iter().filter(|a| a.as_str() == "--adiabatic").count() == 1,
        "@adiabatic requires one Adiabatic task"
    );
    ensure!(
        !(cli.opt
            || cli.gradient
            || cli.engrad
            || cli.hessian
            || cli.freq
            || cli.emission
            || cli.opt_meci
            || cli.scan
            || cli.moldyn.is_some()
            || cli.conformer_search
            || cli.population
            || cli.natural_orbitals
            || cli.wf2molden
            || cli.electric_properties
            || cli.counterpoise.is_some()
            || cli.qmmm.task.is_some()
            || cli.energy
            || cli.localize.is_some()
            || cli.lattice.is_some()
            || cli.nao.species_dir.is_some()
            || cli.opt_ts
            || cli.opt_irc
            || cli.opt_spincrossing
            || cli.opt_poormans_neb
            || cli.opt_ts_with_rda
            || cli.rda
            || cli.finite_field_dipole
            || cli.finite_field_polarizability),
        "Adiabatic is a standalone electronic relaxation task"
    );
    ensure!(
        !(cli.stda
            || cli.stddft
            || cli.tda
            || cli.rpa
            || cli.casci
            || cli.casscf.enabled
            || cli.apsg),
        "Adiabatic requires one neutral excited-state method with analytical gradients"
    );
    let (root, roots, follow) = if cli.gw.bse {
        let g = &mut cli.gw;
        ensure!(
            g.enabled
                && !g.bse_dynamical
                && !g.mp2_reference
                && g.bse_singlet != g.bse_triplet
                && !cli.exact_response.enabled,
            "Adiabatic requires static BSE with analytical gradients and a single spin channel"
        );
        let (root, roots) = o.window(
            has("--bse-root").then_some(g.bse_root),
            has("--bse-roots").then_some(g.bse_roots),
            g.bse_roots,
        )?;
        g.bse_root = root;
        g.bse_roots = roots;
        g.bse_follow = combine(
            o.follow,
            has("--bse-follow").then_some(g.bse_follow),
            true,
            "follow",
        )?;
        (root, roots, g.bse_follow)
    } else if cli.exact_response.enabled {
        let t = &mut cli.exact_response;
        ensure!(
            matches!(cli.method, MethodChoice::Rks | MethodChoice::Uks)
                && !t.spin_flip
                && !cli.gw.any_requested(),
            "Adiabatic requires spin-conserving TDDFT or TDDFT-TDA on RKS or UKS"
        );
        let count = t.options.number_of_roots;
        let (root, roots) = o.window(
            (has("--tddft-root") || has("--tddft-iroot")).then_some(t.root),
            count.filter(|_| has("--tddft-roots")),
            count.unwrap_or(5),
        )?;
        t.root = root;
        t.options.number_of_roots = Some(roots);
        t.follow_root = combine(
            o.follow,
            has("--tddft-follow-root").then_some(t.follow_root),
            true,
            "follow",
        )?;
        (root, roots, t.follow_root)
    } else {
        let (target, window) = match cli.method {
            MethodChoice::Cc2 | MethodChoice::RiCc2 => (&mut cli.cc2.root, &mut cli.cc2.roots),
            MethodChoice::Adc2 { .. } => (&mut cli.adc2.root, &mut cli.adc2.roots),
            MethodChoice::EomCcsd | MethodChoice::RiEomCcsd | MethodChoice::EomCcsdStar => (&mut cli.eom.root, &mut cli.eom.roots),
            _ => bail!("Adiabatic needs a neutral analytical excited-state method. Choose TDDFT, TDDFT-TDA, static BSE, CC2, ADC(2) or EOM-CCSD with its supported variants"),
        };
        ensure!(
            o.follow != Some(false),
            "CC2, ADC(2) and EOM require follow = overlap"
        );
        let (root, roots) = o.window(*target, *window, 1)?;
        *target = Some(root);
        *window = Some(roots);
        (root, roots, true)
    };
    o.root = Some(root);
    o.roots = Some(roots);
    o.follow = Some(follow);
    cli.opt = true;
    Ok(())
}
