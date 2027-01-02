//! Input keywords of the multireference adiabatic connection (AC0 / ACn) on a
//! CASSCF reference.
//!
//! ```text
//! method = HF CASSCF[6e,6o] AC0          # linearised AC (analytic)
//! method = HF CASSCF[6e,6o] ACn          # AC0 with ACn and AC1n through the requested order
//! method = HF CASSCF[6e,6o] ffAC0        # AC0 with its (vo)(aa) class-IIIa term from the pp channel (+ AC0)
//! @ac
//!   order = 10                     # highest Taylor order of ACn (GammCor's tests use 10)
//!   order_tolerance = 1e-6         # per-variant series tolerance in Eh
//!   frequency_points = 18          # imaginary-frequency Gauss-Legendre points (GammCor: 18)
//!   screening = gammcor            # gammcor (ThrSelAct/ThrQInact/ThrQVirt) | metric
//!   thr_sel_act = 1e-8             # gammcor: relative active-active occupation difference
//!   thr_q_inact = 1e-4             # gammcor: |n_p + n_q - 2|
//!   thr_q_virt = 1e-7              # gammcor: n_p + n_q
//!   metric_threshold = 1e-6        # metric: n_q - n_p
//!   cholesky_threshold = 1e-6      # own Cholesky vectors (default: reuse the CASSCF factors)
//!   roots = 1                      # AC on the N lowest roots of a state-averaged CASSCF, with excitation energies
//!   frozen_core = auto             # default: chemical core not correlated (GammCor IFlCore=0, NCORE); none | N
//!   verbosity = 1                  # 2: per-order and per-sector tables
//! end
//! ```
//!
//! Input keywords are the interface; the `--ac-*` flags exist so the input
//! parser has something to translate into.

use anyhow::{bail, ensure, Context, Result};

use behemoth::correlation::ac::{AcOptions, AcnOptions};
use behemoth::correlation::ac::pair_space::PairScreening;
use behemoth::correlation::frozen_core::FrozenCorePolicy;

/// `(input keyword, flag)` pairs; each keyword takes one value.
pub(crate) const INPUT_KEYWORDS: [(&str, &str); 13] = [
    ("ac_order", "--ac-order"),
    ("ac_order_tolerance", "--ac-order-tolerance"),
    ("ac_frequency_points", "--ac-frequency-points"),
    ("ac_screening", "--ac-screening"),
    ("ac_thr_sel_act", "--ac-thr-sel-act"),
    ("ac_thr_q_inact", "--ac-thr-q-inact"),
    ("ac_thr_q_virt", "--ac-thr-q-virt"),
    ("ac_metric_threshold", "--ac-metric-threshold"),
    ("ac_auxiliary_basis", "--ac-auxiliary-basis"),
    ("ac_cholesky_threshold", "--ac-cholesky-threshold"),
    ("ac_verbosity", "--ac-verbosity"),
    ("ac_roots", "--ac-roots"),
    ("ac_frozen_core", "--ac-frozen-core"),
];

pub(crate) fn is_input_keyword(key: &str) -> bool {
    INPUT_KEYWORDS.iter().any(|(keyword, _)| *keyword == key)
}

/// How near-null metric pairs are screened.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum ScreeningChoice {
    /// GammCor's three rules (the AC literature's numbers).
    Gammcor,
    /// A bound on the metric `n_q - n_p` only.
    Metric,
}

/// The AC settings carried on the CASSCF command line.
#[derive(Debug, Clone)]
pub(crate) struct AcCli {
    pub(crate) ac0: bool,
    pub(crate) acn: bool,
    pub(crate) ffac0: bool,
    pub(crate) order: usize,
    pub(crate) order_tolerance: f64,
    pub(crate) frequency_points: usize,
    pub(crate) screening: ScreeningChoice,
    pub(crate) thr_sel_act: f64,
    pub(crate) thr_q_inact: f64,
    pub(crate) thr_q_virt: f64,
    pub(crate) metric_threshold: f64,
    /// `None`: reuse the CASSCF Cholesky/RI factors (or decompose the exact
    /// integrals to 1e-6 when the CASSCF ran on them).
    pub(crate) cholesky_threshold: Option<f64>,
    /// Optional RI-C basis for the AC contractions only. Its factors leave
    /// the CASSCF Hamiltonian and stationary orbitals unchanged.
    pub(crate) auxiliary_basis: Option<String>,
    pub(crate) verbosity: u8,
    /// AC on this many of the lowest CASSCF roots (state-specific AC on each).
    pub(crate) roots: usize,
    /// `ac_frozen_core`: `auto` (the default, every correlation method: the
    /// chemical core), `none`, or a count.
    pub(crate) frozen_core: FrozenCorePolicy,
}

impl Default for AcCli {
    fn default() -> Self {
        let acn = AcnOptions::default();
        Self {
            ac0: false,
            acn: false,
            ffac0: false,
            order: acn.max_order,
            order_tolerance: AcOptions::default().order_tolerance,
            frequency_points: acn.frequency_points,
            screening: ScreeningChoice::Gammcor,
            thr_sel_act: 1.0e-8,
            thr_q_inact: 1.0e-4,
            thr_q_virt: 1.0e-7,
            metric_threshold: 1.0e-6,
            cholesky_threshold: None,
            auxiliary_basis: None,
            verbosity: 1,
            roots: 1,
            frozen_core: FrozenCorePolicy::ChemicalCore,
        }
    }
}

impl AcCli {
    /// Whether any AC energy was requested.
    pub(crate) fn requested(&self) -> bool {
        self.ac0 || self.acn || self.ffac0
    }

    /// Consume one `--ac0`, `--acn` or `--ac-*` flag (and its value). Returns
    /// `false` if the flag is not an AC one.
    pub(crate) fn parse_argument(&mut self, args: &[String], index: &mut usize) -> Result<bool> {
        let flag = args[*index].as_str();
        match flag {
            "--ac0" => {
                self.ac0 = true;
                return Ok(true);
            }
            "--acn" => {
                self.acn = true;
                return Ok(true);
            }
            "--ffac0" => {
                self.ffac0 = true;
                return Ok(true);
            }
            _ if !flag.starts_with("--ac-") => return Ok(false),
            _ => {}
        }
        *index += 1;
        let value = args.get(*index).with_context(|| format!("`{flag}` needs a value"))?.trim();
        let number = |value: &str| -> Result<f64> { value.parse::<f64>().with_context(|| format!("`{flag}` expects a number, not `{value}`")) };
        match flag {
            "--ac-order" => self.order = value.parse().with_context(|| format!("`@ac order` expects an integer, not `{value}`"))?,
            "--ac-order-tolerance" => self.order_tolerance = number(value)?,
            "--ac-frequency-points" => {
                self.frequency_points = value.parse().with_context(|| format!("`@ac frequency_points` expects an integer, not `{value}`"))?
            }
            "--ac-screening" => {
                self.screening = match value.to_ascii_lowercase().as_str() {
                    "gammcor" | "default" => ScreeningChoice::Gammcor,
                    "metric" => ScreeningChoice::Metric,
                    _ => bail!("`@ac screening` is gammcor or metric, not `{value}`"),
                }
            }
            "--ac-thr-sel-act" => self.thr_sel_act = number(value)?,
            "--ac-thr-q-inact" => self.thr_q_inact = number(value)?,
            "--ac-thr-q-virt" => self.thr_q_virt = number(value)?,
            "--ac-metric-threshold" => self.metric_threshold = number(value)?,
            "--ac-auxiliary-basis" => self.auxiliary_basis = Some(value.to_owned()),
            "--ac-cholesky-threshold" => self.cholesky_threshold = Some(number(value)?),
            "--ac-verbosity" => self.verbosity = value.parse().with_context(|| format!("`@ac verbosity` expects 0, 1 or 2, not `{value}`"))?,
            "--ac-frozen-core" => self.frozen_core = FrozenCorePolicy::parse(value)?,
            "--ac-roots" => self.roots = value.parse().with_context(|| format!("`@ac roots` expects a positive integer, not `{value}`"))?,
            _ => bail!("unknown AC option `{flag}`"),
        }
        Ok(true)
    }

    /// Input checks that need no reference.
    pub(crate) fn validate(&self, casscf_enabled: bool) -> Result<()> {
        ensure!(self.auxiliary_basis.is_none() || self.requested(),
            "@ac auxiliary_basis requires an AC method");
        ensure!(self.auxiliary_basis.is_none() || self.cholesky_threshold.is_none(),
            "choose RI or Cholesky for the AC integrals");
        if !self.requested() {
            return Ok(());
        }
        ensure!(casscf_enabled, "AC0/ACn/ffAC0 run on a CASSCF state: use `method = HF CASSCF[6e,6o] AC0` (or ACn, ffAC0)");
        ensure!(self.order >= 1, "`@ac order` must be at least 1");
        ensure!(self.order_tolerance.is_finite() && self.order_tolerance > 0.0,
            "`@ac order_tolerance` must be finite and positive in Eh");
        ensure!(self.frequency_points >= 1, "`@ac frequency_points` must be at least 1");
        ensure!(self.roots >= 1, "`@ac roots` must be at least 1");
        Ok(())
    }

    /// The library options.
    /// `frozen_core` = the resolved count (`self.frozen_core` against the molecule).
    pub(crate) fn options(&self, max_memory_mb: usize, frozen_core: usize) -> AcOptions {
        AcOptions {
            screening: match self.screening {
                ScreeningChoice::Gammcor => PairScreening::gammcor(self.thr_sel_act, self.thr_q_inact, self.thr_q_virt),
                ScreeningChoice::Metric => PairScreening::metric(self.metric_threshold),
            },
            ac0: true,
            order_tolerance: self.order_tolerance,
            acn: self.acn.then_some(AcnOptions {
                max_order: self.order,
                frequency_points: self.frequency_points,
                frequency_scale: 1.0,
            }),
            ffac0: self.ffac0,
            verbosity: self.verbosity,
            max_memory_mb,
            frozen_core,
            ..AcOptions::default()
        }
    }
}

/// Single-order AC reproduces AC0. The optional tolerance controls the
/// two independent higher-order checks and must reach the driver unchanged.
#[test]
fn ac_order_and_tolerance_reach_driver() -> Result<()> {
    for value in ["1e-8", "0", "-1", "inf", "NaN"] {
        let args = ["--acn", "--ac-order", "1", "--ac-order-tolerance", value].map(String::from);
        let mut ac = AcCli::default();
        for mut i in [0, 1, 3] {
            assert!(ac.parse_argument(&args, &mut i)?);
        }
        assert_eq!(ac.validate(true).is_ok(), value == "1e-8");
        if value == "1e-8" {
            let options = ac.options(100, 0);
            assert_eq!(options.acn.unwrap().max_order, 1);
            assert_eq!(options.order_tolerance, 1.0e-8);
        }
    }
    Ok(())
}
