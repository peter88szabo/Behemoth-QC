//! The effective two-particle difference density, as exchange channels.
//!
//! # What the contraction is
//!
//! Furche Eq. (27) prints `Gamma` as a sum of AO index patterns. Transcribing
//! those patterns is how this went wrong twice, because the transition
//! matrices are one-sided and two of the printed patterns differ only by a
//! transpose. Deriving them instead from `d(A+-B)` gives, with `Q` the
//! symmetric and `Rm` the antisymmetric AO transition densities, `D` the
//! spin-summed ground-state density and `P` the relaxed difference density:
//!
//! ```text
//! Gamma : R  =  J[P, D] + J[Q, Q]  -  1/2 E[P, D]  -  1/2 E[Q, Q]  +  1/2 E[Rm, Rm]
//!
//!   J[A, B] = sum A_{mu nu}    B_{kappa lambda} R_{mu nu kappa lambda}
//!   E[A, B] = sum A_{mu lambda} B_{kappa nu}    R_{mu nu kappa lambda}
//! ```
//!
//! This form is validated: a from-scratch reference built on it reproduces an
//! independent TDHF gradient to 3.5e-8 Eh/bohr. See
//! `reference/tddft_gradient/`.
//!
//! The `(X-Y)` term is real and is not small. An earlier note here argued it
//! cancelled, on the strength of an identity that does hold,
//! `sum A_ml A_kn = sum A_mk A_ln`. The relevant pair is
//! `A_mk A_nl`, and for an antisymmetric matrix that differs by a sign, so the
//! pair adds.
//!
//! # Why channels
//!
//! **`Gamma` is never built.** Every term separates into a product of two
//! one-particle-like matrices, so the derivative contraction has the shape of
//! a ground-state gradient. Each is handed to the RI-JK gradient as an
//! [`ExchangeChannel`], which stands for the density `left * right^T` and
//! contributes that density's contraction **with itself**. Channels never
//! contract against one another, so a cross term such as `E[P, D]` still needs
//! polarisation between the densities,
//!
//! ```text
//! E[A, B] + E[B, A] = 1/2 { E[A+B, A+B] - E[A-B, A-B] }
//! ```
//!
//! while `E[Q, Q]` and `E[Rm, Rm]` are already squares and need one channel
//! each. `Rm` is antisymmetric and so has no real `F F^T` decomposition; it
//! uses [`ExchangeChannel::antisymmetric`], which stacks the factors.

use anyhow::{ensure, Result};
use ndarray::Array2;

use super::derivative_integrals::Part;
use crate::integrals::ri_jk::InCoreRiJk;

/// Normalisation of the transition densities relative to Furche's convention.
///
/// The response solver normalises `<X+Y|X-Y> = 1`, while Eq. (27)'s
/// coefficients are written per spin, where the closed-shell value is `1/2`.
/// The transition densities handed in here are therefore larger than Furche's
/// by `sqrt(2)`, and every term quadratic in them is larger by two.
///
/// `P` and the ground-state density need no such factor: `P` is assembled as a
/// spin-summed density and is validated as one -- its trace against the dipole
/// operator reproduces the excited-minus-ground dipole directly.
///
/// Measured, not assumed: the antisymmetric channel in isolation came out
/// 2.01 times the reference value, the residual being the fitting error.
const TRANSITION_NORM: f64 = 0.5;
use crate::integrals::ri_jk_gradient::ExchangeChannel;

/// The AO-basis matrices an excited-state gradient contracts.
pub(crate) struct ExcitedDensities<'a> {
    /// Ground-state density `D`.
    pub ground: &'a Array2<f64>,
    /// Relaxed difference density `P = T + Z`.
    pub relaxed: &'a Array2<f64>,
    /// Symmetric transition density, AO basis.
    pub transition_plus: &'a Array2<f64>,
    /// Factors of the antisymmetric transition density `L R^T - R L^T`.
    ///
    /// Held as factors rather than as the assembled matrix because that is
    /// what the exchange channel needs and because the factorisation is the
    /// cheap one: with `L = C_occ` and `R = C_vir (X-Y)^T` the stacked rank is
    /// `2 n_occ`, while assembling the matrix and factoring it afresh would
    /// cost a rank as large as the AO count.
    pub transition_minus: Option<(&'a Array2<f64>, &'a Array2<f64>)>,
}

impl ExcitedDensities<'_> {
    /// The Coulomb half, as signed densities.
    ///
    /// The Coulomb gradient is **quadratic** in the density it is given, just
    /// as the exchange one is in its channels. `Gamma` needs the *cross* term
    /// `P (x) D + D (x) P`, so handing over `D + P` is wrong -- it would
    /// contribute `D (x) D` and `P (x) P` as well, and `D (x) D` is the
    /// entire ground-state Coulomb gradient appearing where it does not
    /// belong.
    ///
    /// The same polarisation as the exchange side applies:
    ///
    /// ```text
    /// P (x) D + D (x) P = 1/2 [ (P+D) (x) (P+D) - (P-D) (x) (P-D) ]
    /// ```
    ///
    /// so two Coulomb evaluations are needed, with weights `+1/2` and `-1/2`.
    /// Eq. (27) carries **two** Coulomb-type terms, not one:
    ///
    /// ```text
    /// 2 P_mn D_kl  +  2 (X+Y)_mn (X+Y)_kl
    /// ```
    ///
    /// The first is the cross term handled by polarisation; the second is the
    /// transition density against itself, which needs no polarisation because
    /// it is already a square.
    ///
    /// Its weight is fixed by calibration against the pair above rather than
    /// by guessing the evaluator's internal factor. Write that unknown factor
    /// `f`, so a density `M` at weight `w` contributes `w f M (x) M`. The pair
    /// above then contributes
    ///
    /// ```text
    /// 1/2 f [ (P+D)(x)(P+D) - (P-D)(x)(P-D) ] = 2 f P (x) D
    /// ```
    ///
    /// and that has to be the `2 P D` of Eq. (27), so `f = 1` and the weight
    /// that produces `2 (X+Y)(x)(X+Y)` is exactly two.
    ///
    /// The `(X-Y)` density appears in no Coulomb term at all: it enters only
    /// through `(A-B)`, which has no Coulomb part.
    pub(super) fn coulomb_densities(&self, part: Part) -> Vec<(Array2<f64>, f64)> {
        let mut terms = Vec::new();
        if part != Part::Transition {
            terms.push((self.relaxed + self.ground, 0.5));
            terms.push((self.relaxed - self.ground, -0.5));
        }
        if part != Part::Reference {
            terms.push((self.transition_plus.clone(), TRANSITION_NORM * 2.0));
        }
        terms
    }

    /// Exchange channels for the whole of `Gamma`.
    ///
    /// # What a channel means
    ///
    /// The exchange kernel uses each channel **quadratically**: a factor `F`
    /// stands for the density `F F^T`, and the contraction it produces is
    /// that density against *itself*. So a channel encodes a matrix, and the
    /// kernel squares it.
    ///
    /// That is why a cross term like `P (x) D` cannot be written by pairing
    /// the factors of `P` and `D`. The polarisation has to happen one level
    /// up, between the **densities**:
    ///
    /// ```text
    /// P (x) D + D (x) P = 1/2 [ (P+D) (x) (P+D) - (P-D) (x) (P-D) ]
    /// ```
    ///
    /// so the channels encode the matrices `P+D` and `P-D` with weights
    /// `+1/2` and `-1/2`. Getting this wrong is easy and quiet -- pairing the
    /// factors instead produces a matrix of the right shape and the wrong
    /// value -- so there is a test that each group rebuilds the matrix it
    /// stands for.
    ///
    /// That pair produces `cross(P,D) + cross(D,P)`, which is Eq. (27)'s
    /// `P D + P D` -- one term under its two index orderings. Every other
    /// weight here is calibrated against it.
    ///
    /// Each of those matrices is symmetric but **indefinite**, so none of
    /// them is a product of a factor with itself; they are split by the sign
    /// of their eigenvalues into `V+ V+^T - V- V-^T`.
    ///
    /// `exact_exchange_fraction` is applied by the caller, matching the
    /// ground-state entry points, so the weights here are the bare
    /// coefficients of Eq. (27).
    #[cfg(test)]
    pub(crate) fn exchange_channels(&self) -> Result<Vec<ExchangeChannel>> {
        self.exchange_channels_for(Part::Both)
    }

    /// Keep the reference cross terms and transition squares separate for
    /// unequal ERI models. A common model takes all channels in one pass.
    pub(super) fn exchange_channels_for(&self, part: Part) -> Result<Vec<ExchangeChannel>> {
        let nao = self.ground.nrows();
        ensure!(
            self.relaxed.nrows() == nao && self.transition_plus.nrows() == nao,
            "the excited-state densities do not share one AO basis"
        );
        let mut channels = Vec::new();

        if part != Part::Transition {
            // The cross term `-1/2 E[P, D]`, by polarisation of the densities.
            channels.extend(InCoreRiJk::symmetric_channels(
                &(self.relaxed + self.ground),
                0.25,
            )?);
            channels.extend(InCoreRiJk::symmetric_channels(
                &(self.relaxed - self.ground),
                -0.25,
            )?);
        }
        if part == Part::Reference {
            return Ok(channels);
        }

        // `-1/2 E[Q, Q]` with the symmetric transition density.
        // `extend`, not `push(.pop())`: an indefinite matrix produces three
        // channels and keeping only the last silently drops two thirds of the
        // term.
        channels.extend(InCoreRiJk::symmetric_channels(
            self.transition_plus,
            TRANSITION_NORM,
        )?);

        // `+1/2 E[Rm, Rm]` with the antisymmetric one. The opposite sign is
        // the whole reason this term survives: the two index orderings of
        // Eq. (27) differ by a transpose, and for an antisymmetric matrix that
        // is a sign flip, so the pair adds instead of cancelling.
        if let Some((left, right)) = self.transition_minus {
            ensure!(
                left.nrows() == nao && right.nrows() == nao,
                "the antisymmetric transition factors do not share the AO basis"
            );
            channels.push(ExchangeChannel::antisymmetric(left, right, -TRANSITION_NORM)?);
        }

        Ok(channels)
    }

}

