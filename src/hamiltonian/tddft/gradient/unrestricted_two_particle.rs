//! The effective two-particle difference density for an unrestricted
//! reference.
//!
//! # Why this is not the restricted file with a loop
//!
//! Furche Eq. (27) carries explicit `sigma` labels, and the two references
//! differ in *which densities the entries hold*, not merely in how many there
//! are. The restricted path stores spin-summed densities in one entry and
//! absorbs the `delta_{sigma sigma'}` of the exchange terms into a factor of
//! one half. This one stores per-spin densities and writes the spin sum out:
//!
//! ```text
//! Gamma : R  =  J[P_total, D_total] + J[Q_total, Q_total]
//!             + sum_sigma { - E[P_s, D_s] - E[Q_s, Q_s] + E[Rm_s, Rm_s] }
//! ```
//!
//! Setting `P_alpha = P_beta = P_total / 2` recovers the restricted
//! coefficients exactly -- `sum_sigma E[P_s, D_s] = 1/2 E[P_total, D_total]` --
//! which is what makes the two consistent. Sharing one routine between them
//! would mean one expression silently meaning two different things depending
//! on what the caller happened to put in it, and that is the failure mode this
//! whole gradient has been bitten by repeatedly.
//!
//! What *is* shared is the part that was hard to get right: the channel
//! decomposition, the polarisation of a cross term, and the antisymmetric
//! channel all live in [`ExchangeChannel`] and are used identically here.

use anyhow::{ensure, Result};
use ndarray::Array2;

use super::derivative_integrals::Part;
use crate::integrals::ri_jk::InCoreRiJk;
use crate::integrals::ri_jk_gradient::ExchangeChannel;

/// Per-spin AO matrices an unrestricted excited-state gradient contracts.
pub(crate) struct UnrestrictedExcitedDensities<'a> {
    /// Ground-state density of each spin.
    pub ground: &'a [Array2<f64>],
    /// Relaxed difference density `P_sigma`.
    pub relaxed: &'a [Array2<f64>],
    /// Symmetric transition density `Q_sigma`, AO basis.
    pub transition_plus: &'a [Array2<f64>],
    /// Factors of the antisymmetric transition density of each spin,
    /// `L R^T - R L^T`. `None` drops the term.
    pub transition_minus: Option<&'a [(Array2<f64>, Array2<f64>)]>,
}

/// Weight of each transition-density group.
///
/// Eq. (27) contracts the **one-sided** matrix `Q1`, while the densities
/// stored here are the symmetrised `Q1 + Q1^T`, which is twice it under a
/// contraction the integrals are symmetric in. The Coulomb evaluator
/// contributes a further one half, since it computes `1/2 M (x) M`. Together
/// those give one half.
///
/// Measured, not assumed: each transition group was compared against the
/// validated restricted path for the same closed-shell singlet, and all three
/// came out at exactly 2.000 times the target at unit weight, while the two
/// `P.D` groups already agreed to eight digits.
const TRANSITION_GROUP_WEIGHT: f64 = 0.5;

impl UnrestrictedExcitedDensities<'_> {
}

impl UnrestrictedExcitedDensities<'_> {
    fn channels(&self) -> usize {
        self.ground.len()
    }

    fn total(&self, blocks: &[Array2<f64>]) -> Array2<f64> {
        let mut sum = blocks[0].clone();
        for block in &blocks[1..] {
            sum = sum + block;
        }
        sum
    }

    fn validate(&self) -> Result<()> {
        let channels = self.channels();
        ensure!(
            channels > 0
                && self.relaxed.len() == channels
                && self.transition_plus.len() == channels,
            "the unrestricted excited-state densities do not cover the same spin channels"
        );
        if let Some(minus) = self.transition_minus {
            ensure!(
                minus.len() == channels,
                "the antisymmetric transition factors do not cover every spin channel"
            );
        }
        let nao = self.ground[0].nrows();
        for block in self
            .ground
            .iter()
            .chain(self.relaxed)
            .chain(self.transition_plus)
        {
            ensure!(
                block.nrows() == nao && block.ncols() == nao,
                "the unrestricted excited-state densities do not share one AO basis"
            );
        }
        Ok(())
    }

    /// The Coulomb half, as signed densities.
    ///
    /// Coulomb carries no `delta_{sigma sigma'}`, so both sums run free and
    /// only the spin totals appear. The cross term still needs polarisation,
    /// because the evaluator is quadratic in the single density it is given.
    pub(super) fn coulomb_densities(&self, part: Part) -> Result<Vec<(Array2<f64>, f64)>> {
        self.validate()?;
        let mut terms = Vec::new();
        if part != Part::Transition {
            let relaxed = self.total(self.relaxed);
            let ground = self.total(self.ground);
            terms.push((&relaxed + &ground, 0.5));
            terms.push((&relaxed - &ground, -0.5));
        }
        if part != Part::Reference {
            terms.push((self.total(self.transition_plus), TRANSITION_GROUP_WEIGHT));
        }
        Ok(terms)
    }

    /// Exchange channels, one group per spin.
    ///
    /// Exchange carries `delta_{sigma sigma'}`, so each spin contracts only
    /// against itself and the groups never mix.
    /// Only P.D uses the reference ERIs. Both transition squares use the
    /// excitation ERIs with the same spin channel and normalization.
    pub(super) fn exchange_channels_for(&self, part: Part) -> Result<Vec<ExchangeChannel>> {
        self.validate()?;
        let mut channels = Vec::new();
        for spin in 0..self.channels() {
            if part != Part::Transition {
                let relaxed = &self.relaxed[spin];
                let ground = &self.ground[spin];

                // `- E[P_s, D_s]`, by polarisation of the two densities.
                channels.extend(InCoreRiJk::symmetric_channels(&(relaxed + ground), 0.5)?);
                channels.extend(InCoreRiJk::symmetric_channels(&(relaxed - ground), -0.5)?);
            }
            if part == Part::Reference {
                continue;
            }

            // `- E[Q_s, Q_s]`.
            channels.extend(InCoreRiJk::symmetric_channels(
                &self.transition_plus[spin],
                TRANSITION_GROUP_WEIGHT,
            )?);

            // `+ E[Rm_s, Rm_s]`. The opposite sign is why this term survives
            // at all: Eq. (27)'s two index orderings differ by a transpose,
            // and for an antisymmetric matrix that is a sign flip.
            if let Some(minus) = self.transition_minus {
                let (left, right) = &minus[spin];
                channels.push(ExchangeChannel::antisymmetric(
                    left,
                    right,
                    -TRANSITION_GROUP_WEIGHT,
                )?);
            }
        }
        Ok(channels)
    }
}
