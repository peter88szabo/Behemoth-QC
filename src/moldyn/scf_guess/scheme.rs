//! How the stored steps are combined.

use super::snapshot::GuessTarget;
use super::{geometric, least_squares, niklasson, polynomial, xl_bomd};
use anyhow::{bail, Context, Result};
use ndarray::Array2;

/// The rule for combining previous steps into the next guess.
///
/// See the module documentation for the trade-offs; the short version is that
/// [`Self::Previous`] is the easiest to reach and the one that drifts,
/// [`Self::Polynomial`] and [`Self::Niklasson`] buy time-reversibility,
/// [`Self::LeastSquares`] buys a steadier error, and [`Self::Geometric`] stops
/// assuming the steps are evenly spaced.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scheme {
    /// Build a fresh guess every step, as a single point does.
    None,
    /// Reuse the previous converged matrix: Pulay and Fogarasi's `(1-0)`, and
    /// the scheme whose hysteresis they document.
    Previous,
    /// Exact to `order`, with the spare coefficients killing odd error
    /// orders. `order = 1` gives Kolafa's always-stable coefficients.
    Polynomial { points: usize, order: usize },
    /// Pulay and Fogarasi's `(points-degree)` least-squares fit.
    LeastSquares { points: usize, degree: usize },
    /// CP2K's overlap-fitted coefficients, refitted every step.
    Geometric { points: usize, regularization: f64 },
    /// Niklasson's time-reversible propagation, undamped.
    Niklasson { points: usize },
    /// Extended-Lagrangian BOMD with dissipation: propagates an auxiliary
    /// density rather than extrapolating converged ones.
    XlBomd { points: usize },
}

impl Default for Scheme {
    /// Kolafa's time-reversible predictor over eight steps.
    ///
    /// Eight rather than CP2K's four because the odd-order cancellation keeps
    /// paying: measured NVE drift on the density target falls monotonically
    /// with the window, -7.5, -3.2, -1.0, -0.3 nHa/step at 4, 6, 8 and 10
    /// steps, against +0.9 for no guess at all and -4549 for plain reuse.
    /// Eight reaches the integrator's own noise floor; ten buys nothing
    /// measurable and stores two more matrices.
    fn default() -> Self {
        Self::Polynomial { points: 8, order: 1 }
    }
}

impl Scheme {
    /// How many converged matrices the scheme needs at full order.
    pub fn history_length(self) -> usize {
        match self {
            Self::None => 0,
            Self::Previous => 1,
            Self::Polynomial { points, .. }
            | Self::LeastSquares { points, .. }
            | Self::Geometric { points, .. }
            | Self::Niklasson { points }
            | Self::XlBomd { points } => points,
        }
    }

    /// Whether the scheme reads the AO overlap of each stored step.
    pub fn needs_overlap(self) -> bool {
        matches!(self, Self::Geometric { .. })
    }

    /// How many past *predictions* must be kept, which only
    /// [`Self::Niklasson`] needs.
    pub(super) fn prediction_depth(self) -> usize {
        match self {
            Self::Niklasson { points } => niklasson::prediction_depth(points),
            Self::XlBomd { points } => xl_bomd::history_depth(points),
            _ => 0,
        }
    }

    /// Whether the scheme propagates its own state rather than extrapolating
    /// the stored converged matrices.
    pub fn is_propagating(self) -> bool {
        matches!(self, Self::Niklasson { .. } | Self::XlBomd { .. })
    }

    /// Checks the declared parameters make sense, independently of any
    /// history.
    ///
    /// Deliberately not routed through `Self::coefficients`. That clamps
    /// `order` and `degree` down to whatever the stored steps can support,
    /// which is right while a trajectory fills its window and wrong for
    /// validating what the user asked for: it would quietly accept
    /// `poly-2-5` by reducing it to `poly-2-1`.
    pub fn validate(self) -> Result<()> {
        match self {
            Self::None | Self::Previous => Ok(()),
            Self::Polynomial { points, order } => {
                if points == 0 {
                    bail!("a polynomial scheme needs at least one step");
                }
                if order >= points {
                    bail!(
                        "a polynomial of order {order} cannot be determined from {points} step(s); \
                         use at least {} steps or a lower order",
                        order + 1
                    );
                }
                Ok(())
            }
            Self::LeastSquares { points, degree } => {
                if points == 0 {
                    bail!("a least-squares scheme needs at least one step");
                }
                if degree >= points {
                    bail!(
                        "a degree-{degree} fit needs more than {degree} steps, but {points} were requested"
                    );
                }
                Ok(())
            }
            Self::Geometric { points, regularization } => {
                if points == 0 {
                    bail!("a geometric fit needs at least one step");
                }
                if regularization < 0.0 || regularization.is_nan() {
                    bail!("the geometric ridge must be a non-negative number");
                }
                Ok(())
            }
            Self::Niklasson { points } => {
                if points == 0 {
                    bail!("the Niklasson scheme needs at least one step");
                }
                Ok(())
            }
            Self::XlBomd { points } => xl_bomd::dissipation(points).map(|_| ()),
        }
    }

    /// Whether this scheme may drive this target.
    pub fn supports(self, target: GuessTarget) -> Result<()> {
        if matches!(self, Self::XlBomd { .. }) && target != GuessTarget::Density {
            bail!(
                "XL-BOMD propagates an auxiliary *density* matrix, so it only works with the \
                 density target: write `density:xlbomd`. Propagating orbitals instead is a \
                 different scheme (Steneteg et al., Phys. Rev. B 82, 075110) and is not \
                 implemented"
            );
        }
        if matches!(self, Self::Niklasson { .. })
            && matches!(target, GuessTarget::Orbitals | GuessTarget::AlignedOrbitals)
        {
            bail!(
                "the Niklasson scheme cannot extrapolate orbitals: it subtracts its own previous \
                 prediction, which was aligned against the orbitals of an earlier step, so the \
                 subtraction would mix two unitary gauges. Use `density` or `fock` with \
                 niklasson, or keep `orbitals` with aspc, pulay or gext"
            );
        }
        Ok(())
    }

    pub fn name(self) -> String {
        match self {
            Self::None => "none".to_string(),
            Self::Previous => "previous (1-0)".to_string(),
            Self::Polynomial { points, order: 1 } => format!("ASPC, {points} points"),
            Self::Polynomial { points, order } => {
                format!("polynomial ({points} points, order {order})")
            }
            Self::LeastSquares { points, degree } => {
                format!("Pulay-Fogarasi ({points}-{degree})")
            }
            Self::Geometric { points, .. } => format!("a geometry fit, {points} points"),
            Self::Niklasson { points } => format!("Niklasson, {points} points"),
            Self::XlBomd { points } => format!("XL-BOMD with dissipation, K = {points}"),
        }
    }

    /// Coefficients for the matrices actually available, newest first.
    ///
    /// Degrades to the best scheme the stored history supports rather than
    /// refusing, so a trajectory runs while its history fills.
    /// `stored_overlaps` and `current_overlap` are read only by
    /// [`Self::Geometric`].
    pub(super) fn coefficients(
        self,
        available: usize,
        stored_overlaps: &[&Array2<f64>],
        current_overlap: &Array2<f64>,
    ) -> Result<Vec<f64>> {
        if available == 0 {
            return Ok(Vec::new());
        }
        match self {
            Self::None => Ok(Vec::new()),
            Self::Previous => Ok(vec![1.0]),
            Self::Polynomial { points, order } => {
                let points = points.min(available);
                polynomial::coefficients(points, order.min(points.saturating_sub(1)))
            }
            Self::LeastSquares { points, degree } => {
                let points = points.min(available);
                least_squares::coefficients(points, degree.min(points.saturating_sub(1)))
            }
            Self::Geometric { points, regularization } => {
                let points = points.min(available).min(stored_overlaps.len());
                if points == 0 {
                    // No stored overlaps means no geometry to fit against;
                    // reusing the newest matrix is always valid.
                    return Ok(vec![1.0]);
                }
                geometric::coefficients(&stored_overlaps[..points], current_overlap, regularization)
            }
            Self::Niklasson { points } => niklasson::coefficients(points.min(available)),
            // XL-BOMD does not combine stored matrices at all: it propagates
            // its own auxiliary and hands that over. The history drives it
            // directly, never through coefficients.
            Self::XlBomd { .. } => Ok(vec![1.0]),
        }
    }

    /// Parses a scheme name, with optional `-` separated parameters.
    ///
    /// `aspc`, `aspc-6`, `poly-5-2`, `pulay`, `pulay-6-2`, `gext`, `gext-5`,
    /// `niklasson`, `niklasson-7`, plus `none`, `previous`, `linear`,
    /// `quadratic` and `cubic`.
    pub fn parse(text: &str) -> Result<Self> {
        let lowered = text.trim().to_ascii_lowercase();
        let mut parts = lowered.split('-');
        let head = parts.next().unwrap_or_default();
        let numbers: Vec<usize> = parts
            .map(|part| {
                part.parse::<usize>()
                    .map_err(|_| anyhow::anyhow!("`{part}` in `{text}` is not a whole number"))
            })
            .collect::<Result<_>>()?;
        let scheme = match (head, numbers.as_slice()) {
            ("none" | "fresh", []) => Self::None,
            ("previous" | "reuse", []) => Self::Previous,
            ("linear", []) => Self::Polynomial { points: 2, order: 1 },
            ("quadratic", []) => Self::Polynomial { points: 3, order: 2 },
            ("cubic", []) => Self::Polynomial { points: 4, order: 3 },
            ("aspc" | "kolafa", []) => Self::Polynomial { points: 4, order: 1 },
            ("aspc" | "kolafa", [points]) => Self::Polynomial { points: *points, order: 1 },
            ("poly" | "polynomial", [points, order]) => {
                Self::Polynomial { points: *points, order: *order }
            }
            ("pulay" | "lsq", []) => Self::LeastSquares { points: 4, degree: 2 },
            ("pulay" | "lsq", [points, degree]) => {
                Self::LeastSquares { points: *points, degree: *degree }
            }
            ("gext" | "geometric", []) => {
                Self::Geometric { points: 4, regularization: geometric::DEFAULT_REGULARIZATION }
            }
            ("gext" | "geometric", [points]) => Self::Geometric {
                points: *points,
                regularization: geometric::DEFAULT_REGULARIZATION,
            },
            ("niklasson" | "trbomd", []) => Self::Niklasson { points: 5 },
            ("niklasson" | "trbomd", [points]) => Self::Niklasson { points: *points },
            ("xlbomd" | "xl", []) => Self::XlBomd { points: 5 },
            ("xlbomd" | "xl", [points]) => Self::XlBomd { points: *points },
            _ => bail!(
                "unknown SCF guess scheme `{text}`; expected none, previous, linear, quadratic, \
                 cubic, aspc[-points], poly-points-order, pulay[-points-degree], gext[-points], \
                 niklasson[-points] or xlbomd[-K]"
            ),
        };
        // Reject nonsense now, with the user's own spelling in the message,
        // rather than at the first dynamics step.
        scheme
            .validate()
            .with_context(|| format!("invalid SCF guess scheme `{text}`"))?;
        Ok(scheme)
    }
}
