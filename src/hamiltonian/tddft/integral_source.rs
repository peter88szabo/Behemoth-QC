//! Selection and preparation of the two-electron source for response work.
//!
//! The response builders need four-index molecular-orbital blocks and do not
//! care where they come from. This module owns that choice: either the exact
//! packed AO integrals a conventional SCF retained, or integrals fitted over an
//! RI-JK auxiliary domain. Keeping the selection in one place means the dense
//! restricted, unrestricted and semilocal drivers all gain the fitted path from
//! a single substitution, and no builder learns about density fitting.
//!
//! The two sources are not numerically interchangeable. Fitted blocks carry the
//! auxiliary-basis fitting error, so a fitted spectrum is an approximation to
//! the exact spectrum of the same reference, not a reproduction of it.

use crate::numeric::linalg::{Backend, LinAlg};
use anyhow::{bail, Context, Result};
use ndarray::{Array2, Array4};
use std::ops::Range;

use crate::hamiltonian::hartree_fock::{
    build_fock_matrix_with_exact_exchange_fraction,
    build_open_shell_focks_with_exact_exchange_fraction, RhfBasisRepresentation,
};
use crate::integrals::ao_to_mo::transform_ao_eri_block_with_memory;
use crate::integrals::ri_jk::{InCoreRiJk, PreparedTransitionExchange};
use crate::integrals::ri_to_mo::transform_ri_eri_block_with_memory;
use crate::molecule::Molecule;
use crate::molecule_integrals::PackedAoEri;

use super::types::ExactResponseOptions;

/// Orbital-pair screening used when rebuilding a fitting domain for response.
///
/// The SCF builds its RI-JK domain with a nonzero Schwarz pair cutoff, which is
/// calibrated for Coulomb and exchange contractions against an occupied
/// density. Response blocks involve virtual orbitals, whose pair structure that
/// calibration never saw, so the response domain is rebuilt without a mask
/// rather than silently inheriting one. This costs setup time and memory; it
/// buys an unambiguous fitting approximation.
const RESPONSE_PAIR_CUTOFF: f64 = 0.0;

/// Where a response calculation takes its two-electron integrals from.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ResponseIntegralSource {
    /// Retained exact packed four-centre AO integrals.
    #[default]
    Exact,
    /// Coulomb-metric fitted integrals over the named auxiliary basis.
    ///
    /// The frontend supplies the same auxiliary basis the reference SCF used,
    /// so ground state and response share one fitting domain unless the user
    /// deliberately overrides it.
    Fitted { auxiliary_basis: String },
}

impl ResponseIntegralSource {
    /// Short label for calculation output and reports.
    pub fn name(&self) -> &str {
        match self {
            Self::Exact => "exact four-centre",
            Self::Fitted { auxiliary_basis } => auxiliary_basis,
        }
    }

    /// True when the response integrals carry an auxiliary fitting error.
    pub const fn is_fitted(&self) -> bool {
        matches!(self, Self::Fitted { .. })
    }
}

/// A response integral source that has been made ready to produce blocks.
pub(super) enum PreparedIntegrals<'a> {
    Exact(&'a PackedAoEri),
    /// Full Hartree interaction and separately weighted SR/LR exchange.
    /// The exchange tensor already includes both limiting HF fractions.
    Separated { coulomb: &'a PackedAoEri, exchange: Box<PackedAoEri> },
    /// Boxed because the fitting domain is large next to a borrowed reference.
    Fitted(Box<InCoreRiJk>),
}

impl<'a> PreparedIntegrals<'a> {
    /// Resolves the requested source against what the reference actually kept.
    ///
    /// `retained` is the SCF's packed AO integrals when it kept them. The exact
    /// path requires them; the fitted path ignores them and builds its own
    /// domain, so a fitted response runs after an RI-JK SCF that never formed
    /// four-centre integrals at all.
    pub(super) fn prepare(
        molecule: &Molecule,
        representation: RhfBasisRepresentation,
        retained: Option<&'a PackedAoEri>,
        options: &ExactResponseOptions,
    ) -> Result<Self> {
        // Every exact-response path comes through here, which makes it the one
        // place to check what the environment implies.
        super::environment_guard::ensure_response_supports_environment(
            molecule,
            options.solvent_response,
        )?;
        match &options.integral_source {
            ResponseIntegralSource::Exact => {
                let eris = retained.context(
                    "exact response requires retained packed AO ERIs; the reference did not keep \
                     them. Select the fitted response source to run from an RI-JK reference",
                )?;
                Ok(Self::Exact(eris))
            }
            ResponseIntegralSource::Fitted { auxiliary_basis } => {
                let provider = InCoreRiJk::with_memory_budget_and_pair_cutoff(
                    molecule,
                    auxiliary_basis,
                    representation,
                    options.max_memory_mb,
                    RESPONSE_PAIR_CUTOFF,
                )
                .with_context(|| {
                    format!(
                        "failed to prepare the `{auxiliary_basis}` fitting domain for response"
                    )
                })?;
                Ok(Self::Fitted(Box::new(provider)))
            }
        }
    }

    /// AO dimension of the prepared source, for consistency checks.
    pub(super) fn number_of_aos(&self) -> usize {
        match self {
            Self::Exact(eris) | Self::Separated { coulomb: eris, .. } => eris.number_of_aos(),
            Self::Fitted(provider) => provider.number_of_aos(),
        }
    }

    /// True when blocks carry an auxiliary fitting error.
    pub(super) const fn is_fitted(&self) -> bool {
        matches!(self, Self::Fitted(_))
    }

    /// Assembles `(first second | third fourth)` in chemists' notation.
    ///
    /// Both arms use the identical index convention, so a caller reads the same
    /// element from either source.
    pub(super) fn block(
        &self,
        coefficients: &Array2<f64>,
        first: Range<usize>,
        second: Range<usize>,
        third: Range<usize>,
        fourth: Range<usize>,
        max_memory_mb: usize,
    ) -> Result<Array4<f64>> {
        match self {
            Self::Exact(eris) | Self::Separated { coulomb: eris, .. } => transform_ao_eri_block_with_memory(
                eris,
                coefficients,
                first,
                second,
                third,
                fourth,
                max_memory_mb,
            ),
            Self::Fitted(provider) => transform_ri_eri_block_with_memory(
                provider,
                coefficients,
                first,
                second,
                third,
                fourth,
                max_memory_mb,
            ),
        }
    }

    /// The retained exact integrals, when this source has them.
    ///
    /// The matrix-free Davidson operator contracts AO integrals directly rather
    /// than requesting MO blocks, so it needs the concrete exact tensor. A
    /// fitted source returns `None` and its caller must refuse or take the
    /// dense path.
    pub(super) fn exact(&self) -> Option<&'a PackedAoEri> {
        match self {
            Self::Exact(eris) => Some(eris),
            // A joint full-Coulomb J/K shortcut would apply the wrong exchange
            // kernel. Force the operator's separate J and K contractions.
            Self::Fitted(_) | Self::Separated { .. } => None,
        }
    }

    /// Closed-shell Coulomb response to a symmetric transition density.
    ///
    /// The exact arm reuses the SCF Fock builder with a zero core matrix and no
    /// exact exchange, which is how the operator has always formed J. The
    /// fitted arm calls the fitting domain's own Coulomb build; the two share
    /// an off-diagonal packing convention, which is asserted by a test in
    /// `integrals::ri_jk::general_exchange` rather than assumed here.
    /// Exchange contraction `K[V]_mu,nu = sum_ls V_ls (mu l|nu s)` for a
    /// **general symmetric** AO matrix.
    ///
    /// The prepared transition exchange used by the response operators fixes
    /// the occupied block as its left factor, so it can only contract
    /// densities of the form `C_occ ... C_virt^T`. The excited-state
    /// Lagrangian needs `K` applied to the unrelaxed difference density,
    /// which has occupied-occupied and virtual-virtual blocks instead.
    ///
    /// The exact path contracts directly. The fitted path has no general
    /// entry point, but it does have a factor-pair one, so the density is
    /// split by the sign of its eigenvalues,
    ///
    /// ```text
    /// V = V+ V+^T - V- V-^T
    /// ```
    ///
    /// and each half contracted as a factor pair. The eigendecomposition is
    /// one `n_ao` cubic step against integral work that dominates it.
    pub(super) fn general_exchange(&self, density: &Array2<f64>) -> Result<Array2<f64>> {
        match self {
            Self::Exact(eris) => super::operator::transition_exchange(density, eris),
            Self::Separated { exchange, .. } => super::operator::transition_exchange(density, exchange),
            Self::Fitted(provider) => {
                let linalg = LinAlg::new(Backend::Auto)?;
                let symmetric = (density + &density.t()) * 0.5;
                let (eigenvalues, vectors) = linalg
                    .eigh(&symmetric)
                    .context("failed to split a density for fitted general exchange")?;
                let nao = symmetric.nrows();
                let mut positive: Vec<f64> = Vec::new();
                let mut negative: Vec<f64> = Vec::new();
                let mut positive_columns = 0usize;
                let mut negative_columns = 0usize;
                // Directions whose weight is negligible contribute nothing and
                // would only add noise scaled by a vanishing square root.
                let floor = 1.0e-12 * eigenvalues.iter().fold(0.0f64, |a, v| a.max(v.abs()));
                for (column, &eigenvalue) in eigenvalues.iter().enumerate() {
                    if eigenvalue > floor {
                        let scale = eigenvalue.sqrt();
                        positive.extend(vectors.column(column).iter().map(|v| v * scale));
                        positive_columns += 1;
                    } else if eigenvalue < -floor {
                        let scale = (-eigenvalue).sqrt();
                        negative.extend(vectors.column(column).iter().map(|v| v * scale));
                        negative_columns += 1;
                    }
                }
                let mut exchange = Array2::<f64>::zeros((nao, nao));
                for (values, columns, sign) in
                    [(positive, positive_columns, 1.0), (negative, negative_columns, -1.0)]
                {
                    if columns == 0 {
                        continue;
                    }
                    // Collected column-major above; transpose into AO-by-factor.
                    let factors = Array2::from_shape_vec((columns, nao), values)
                        .context("could not shape a density factor")?
                        .reversed_axes()
                        .to_owned();
                    let part = provider.build_transition_exchange(&factors, &factors)?;
                    exchange.scaled_add(sign, &part);
                }
                Ok(exchange)
            }
        }
    }

    pub(super) fn coulomb(&self, direction: &Array2<f64>) -> Result<Array2<f64>> {
        match self {
            Self::Exact(eris) | Self::Separated { coulomb: eris, .. } => {
                let zero = Array2::zeros(direction.dim());
                build_fock_matrix_with_exact_exchange_fraction(&zero, direction, eris, 0.0)
            }
            Self::Fitted(provider) => provider.build_coulomb(direction).map(|(matrix, _)| matrix),
        }
    }

    /// Coulomb response of an open-shell pair of spin transition densities.
    ///
    /// Both spins see the Coulomb field of the total transition density, so the
    /// fitted arm builds it once from the spin sum and hands out two copies.
    pub(super) fn open_shell_coulomb(
        &self,
        alpha: &Array2<f64>,
        beta: &Array2<f64>,
    ) -> Result<(Array2<f64>, Array2<f64>)> {
        match self {
            Self::Exact(eris) | Self::Separated { coulomb: eris, .. } => {
                let zero = Array2::zeros(alpha.dim());
                build_open_shell_focks_with_exact_exchange_fraction(&zero, alpha, beta, eris, 0.0)
            }
            Self::Fitted(provider) => {
                let total = alpha + beta;
                let (coulomb, _energy) = provider.build_coulomb(&total)?;
                Ok((coulomb.clone(), coulomb))
            }
        }
    }

    /// Prepares exchange for a fixed left factor (the occupied block).
    ///
    /// The exact arm has nothing to prepare. The fitted arm transforms and
    /// metric-solves the left factor once here, so every later trial vector
    /// costs one raw transform and one Gram product instead of two per-vector
    /// whitening solves; see `ri_jk::general_exchange`.
    pub(super) fn prepare_exchange(&self, left: &Array2<f64>) -> Result<PreparedExchange> {
        match self {
            Self::Exact(_) | Self::Separated { .. } => Ok(PreparedExchange::Exact),
            Self::Fitted(provider) => Ok(PreparedExchange::Fitted(
                provider.prepare_transition_exchange(left)?,
            )),
        }
    }
}

/// Exchange contraction with any vector-independent work already done.
pub(super) enum PreparedExchange {
    Exact,
    Fitted(PreparedTransitionExchange),
}

impl PreparedExchange {
    /// Exchange for a Davidson trial block.
    ///
    /// `halves` are the assembled half densities the exact contraction walks;
    /// `rights` are the low-rank right factors of the same densities (the left
    /// factor was fixed at preparation). Both forms are passed because the two
    /// arms want different ones and the caller already holds both.
    pub(super) fn apply_block(
        &self,
        integrals: &PreparedIntegrals<'_>,
        halves: &[Array2<f64>],
        rights: &[Array2<f64>],
    ) -> Result<Vec<Array2<f64>>> {
        match (self, integrals) {
            (Self::Exact, PreparedIntegrals::Exact(eris)) => {
                super::operator::transition_exchange_block(halves, eris)
            }
            (Self::Exact, PreparedIntegrals::Separated { exchange, .. }) => {
                super::operator::transition_exchange_block(halves, exchange)
            }
            (Self::Fitted(prepared), PreparedIntegrals::Fitted(provider)) => {
                prepared.apply_block(provider, rights)
            }
            _ => bail!("prepared exchange does not match its integral source"),
        }
    }

    pub(super) fn apply(
        &self,
        integrals: &PreparedIntegrals<'_>,
        half: &Array2<f64>,
        right: &Array2<f64>,
    ) -> Result<Array2<f64>> {
        match (self, integrals) {
            (Self::Exact, PreparedIntegrals::Exact(eris)) => {
                super::operator::transition_exchange(half, eris)
            }
            (Self::Exact, PreparedIntegrals::Separated { exchange, .. }) => {
                super::operator::transition_exchange(half, exchange)
            }
            (Self::Fitted(prepared), PreparedIntegrals::Fitted(provider)) => {
                prepared.apply(provider, right)
            }
            _ => bail!("prepared exchange does not match its integral source"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_defaults_to_exact_and_reports_fitting() {
        let exact = ResponseIntegralSource::default();
        assert_eq!(exact, ResponseIntegralSource::Exact);
        assert!(!exact.is_fitted());
        assert_eq!(exact.name(), "exact four-centre");

        let fitted = ResponseIntegralSource::Fitted {
            auxiliary_basis: "def2-universal-jkfit".into(),
        };
        assert!(fitted.is_fitted());
        assert_eq!(fitted.name(), "def2-universal-jkfit");
    }

    /// A reference that kept no exact integrals must say so in terms that point
    /// at the fitted source, rather than failing with a bare missing-field
    /// error the user cannot act on.
    #[test]
    fn exact_source_without_retained_integrals_names_the_fitted_alternative() {
        let molecule = Molecule::new(
            "2
H2
H 0 0 0
H 0 0 0.74
",
        )
        .basis("sto-3g");
        let options = ExactResponseOptions::default();
        let error = PreparedIntegrals::prepare(
            &molecule,
            RhfBasisRepresentation::Spherical,
            None,
            &options,
        )
        .err()
        .expect("a reference without retained integrals cannot serve an exact response")
        .to_string();
        assert!(error.contains("fitted"), "unexpected error: {error}");
    }

    #[test]
    fn fitted_source_builds_without_any_retained_exact_integrals() {
        let molecule = Molecule::new(
            "2
H2
H 0 0 0
H 0 0 0.74
",
        )
        .basis("def2-svp");
        let options = ExactResponseOptions {
            integral_source: ResponseIntegralSource::Fitted {
                auxiliary_basis: "def2-universal-jkfit".into(),
            },
            ..ExactResponseOptions::default()
        };
        let prepared = PreparedIntegrals::prepare(
            &molecule,
            RhfBasisRepresentation::Spherical,
            None,
            &options,
        )
        .unwrap();
        assert!(prepared.is_fitted());
        assert!(prepared.number_of_aos() > 0);
    }
}
