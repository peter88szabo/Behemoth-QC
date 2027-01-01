//! The `(A+B)` and `(A-B)` operators for an unrestricted reference.
//!
//! The restricted operator next door is the spin-adapted special case. Here the
//! two spin channels have different occupied and virtual counts and different
//! orbital energies, so the response vector is the alpha block followed by the
//! beta block, and every AO quantity comes back as a pair.
//!
//! # Where the spins couple
//!
//! Only in two places, and it matters that they are the only two:
//!
//! | interaction | couples spins? |
//! |---|---|
//! | Coulomb | yes -- both channels see `J` of the **total** transition density |
//! | exchange-correlation kernel | yes -- `f_xc^{alpha beta}` is generally non-zero |
//! | exact exchange | no -- `delta_{sigma sigma'}` |
//! | orbital-energy gaps | no |
//!
//! Everything downstream of the operator -- the Lagrangian, the Z vector, the
//! energy-weighted density -- is therefore **diagonal in spin**, which is why
//! those are written once and loop over channels rather than being duplicated.
//!
//! # Relation to the restricted convention
//!
//! Written per spin, `(A+B)` carries no factor of two on the Coulomb or
//! exchange-correlation terms: that factor in the restricted operator *is* the
//! sum over `sigma'`. Setting alpha equal to beta here recovers it, since
//! `J[dir_alpha + dir_beta] = 2 J[dir]`. Getting that wrong is invisible in a
//! closed-shell test, so there is an explicit test that a closed-shell system
//! run unrestricted reproduces the restricted excitation energy.

use anyhow::{ensure, Context, Result};
use ndarray::{Array1, Array2};

use super::coupled_operator::{AoResponses, CoupledOperator, CoupledProducts};
use super::integral_source::{PreparedExchange, PreparedIntegrals};
use super::types::{ExactConfiguration, ExactOrbitalSpin, ExactReferenceMethod};
use crate::numeric::linalg::{Backend, LinAlg};

/// Unrestricted AO-direct `(A+B)` / `(A-B)` operator.
///
/// `xc_action` takes one alpha and one beta AO direction and returns the
/// alpha and beta exchange-correlation responses. It is the same closure shape
/// the unrestricted TDA operator uses, so an existing caller's wiring carries
/// over unchanged.
pub(crate) struct UnrestrictedAoCoupledOperator<'a, F>
where
    F: Fn(&Array2<f64>, &Array2<f64>) -> Result<(Array2<f64>, Array2<f64>)>,
{
    method: ExactReferenceMethod,
    configurations: Vec<ExactConfiguration>,
    occupied: [Array2<f64>; 2],
    virtuals: [Array2<f64>; 2],
    gaps: Array1<f64>,
    integrals: &'a PreparedIntegrals<'a>,
    exchange: [PreparedExchange; 2],
    exact_exchange: f64,
    xc_action: F,
    /// The continuum's response to the transition density, when the reference
    /// was converged in one. Spin-independent: the dielectric exerts a local
    /// potential, so the same operator is added to both spin blocks.
    #[allow(clippy::type_complexity)]
    reaction_field: Option<Box<dyn Fn(&Array2<f64>) -> Result<Array2<f64>> + Send + Sync + 'a>>,
    #[allow(clippy::type_complexity)]
    third_derivative:
        Option<Box<dyn Fn(&Array2<f64>, &Array2<f64>) -> Result<(Array2<f64>, Array2<f64>)> + Send + Sync + 'a>>,
    number_of_aos: usize,
}

impl<'a, F> UnrestrictedAoCoupledOperator<'a, F>
where
    F: Fn(&Array2<f64>, &Array2<f64>) -> Result<(Array2<f64>, Array2<f64>)>,
{
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        method: ExactReferenceMethod,
        alpha_energies: &[f64],
        beta_energies: &[f64],
        alpha_nocc: usize,
        beta_nocc: usize,
        alpha_coefficients: &Array2<f64>,
        beta_coefficients: &Array2<f64>,
        integrals: &'a PreparedIntegrals<'a>,
        exact_exchange: f64,
        xc_action: F,
    ) -> Result<Self> {
        let (nao, alpha_nmo) = alpha_coefficients.dim();
        let (beta_nao, beta_nmo) = beta_coefficients.dim();
        ensure!(
            nao == beta_nao && nao == integrals.number_of_aos(),
            "unrestricted AO dimensions do not match"
        );
        // A fully polarized reference may have no occupied beta orbitals,
        // or a minimal basis may fill one spin space. The other spin still
        // defines ordinary particle-hole excitations. Keep both AO spin
        // channels because Coulomb and XC couple their induced potentials.
        ensure!(
            alpha_nocc <= alpha_nmo
                && beta_nocc <= beta_nmo
                && ((alpha_nocc > 0 && alpha_nocc < alpha_nmo)
                    || (beta_nocc > 0 && beta_nocc < beta_nmo)),
            "an unrestricted coupled response needs at least one occupied-virtual space"
        );
        ensure!(
            alpha_energies.len() == alpha_nmo && beta_energies.len() == beta_nmo,
            "unrestricted orbital dimensions do not match"
        );
        ensure!(
            exact_exchange.is_finite() && exact_exchange >= 0.0,
            "invalid exact-exchange fraction"
        );

        let counts = [
            (alpha_nocc, alpha_nmo - alpha_nocc),
            (beta_nocc, beta_nmo - beta_nocc),
        ];
        let energies = [alpha_energies, beta_energies];
        let labels = [ExactOrbitalSpin::Alpha, ExactOrbitalSpin::Beta];
        let dimension: usize = counts.iter().map(|(o, v)| o * v).sum();
        let mut configurations = Vec::with_capacity(dimension);
        let mut gaps = Array1::zeros(dimension);
        let mut cursor = 0usize;
        for spin in 0..2 {
            let (nocc, nvirt) = counts[spin];
            for i in 0..nocc {
                for a in 0..nvirt {
                    let virtual_orbital = nocc + a;
                    let gap = energies[spin][virtual_orbital] - energies[spin][i];
                    ensure!(gap.is_finite(), "an unrestricted orbital gap is not finite");
                    gaps[cursor] = gap;
                    configurations.push(ExactConfiguration {
                        spin: Some(labels[spin]),
                        occupied: i,
                        virtual_orbital,
                        energy_gap: gap,
                    });
                    cursor += 1;
                }
            }
        }

        let occupied = [
            alpha_coefficients.slice(ndarray::s![.., 0..alpha_nocc]).to_owned(),
            beta_coefficients.slice(ndarray::s![.., 0..beta_nocc]).to_owned(),
        ];
        let virtuals = [
            alpha_coefficients.slice(ndarray::s![.., alpha_nocc..alpha_nmo]).to_owned(),
            beta_coefficients.slice(ndarray::s![.., beta_nocc..beta_nmo]).to_owned(),
        ];
        // A channel without particle-hole pairs has no transition
        // exchange. Avoid asking a fitted contraction for a zero-rank
        // occupied factor. The corresponding action is skipped below.
        let prepare = |spin: usize| {
            if exact_exchange > 0.0 && counts[spin].0 > 0 && counts[spin].1 > 0 {
                integrals.prepare_exchange(&occupied[spin])
            } else {
                Ok(PreparedExchange::Exact)
            }
        };
        let exchange = [prepare(0)?, prepare(1)?];

        Ok(Self {
            method,
            configurations,
            occupied,
            virtuals,
            gaps,
            integrals,
            exchange,
            exact_exchange,
            xc_action,
            reaction_field: None,
            third_derivative: None,
            number_of_aos: nao,
        })
    }

    /// Supplies the continuum's response to the transition density.
    ///
    /// Required whenever the reference was converged in a polarizable
    /// continuum. Without it the excitation would be computed with
    /// solvent-relaxed orbitals and a vacuum kernel -- a frozen-solvent answer
    /// that looks plausible and is wrong, which is why
    /// [`crate::hamiltonian::tddft::environment_guard`] refuses that case.
    ///
    /// The action takes the **spin-summed** transition density, because the
    /// dielectric responds to the total electron density and not to either
    /// spin separately.
    pub(crate) fn with_reaction_field(
        mut self,
        action: impl Fn(&Array2<f64>) -> Result<Array2<f64>> + Send + Sync + 'a,
    ) -> Self {
        self.reaction_field = Some(Box::new(action));
        self
    }

    /// Supplies the third functional derivative for a Kohn-Sham reference.
    pub(crate) fn with_third_derivative(
        mut self,
        action: impl Fn(&Array2<f64>, &Array2<f64>) -> Result<(Array2<f64>, Array2<f64>)>
            + Send
            + Sync
            + 'a,
    ) -> Self {
        self.third_derivative = Some(Box::new(action));
        self
    }

    /// `half = C_occ X C_virt^T` and the right factor the exchange build wants.
    fn spin_half(&self, spin: usize, amplitudes: &Array2<f64>) -> (Array2<f64>, Array2<f64>) {
        let linalg = LinAlg::new(Backend::Auto).expect("linear algebra backend");
        let left = linalg.matmul_views(self.occupied[spin].view(), amplitudes.view());
        let half = linalg.matmul_transpose_right_views(left.view(), self.virtuals[spin].view());
        let right =
            linalg.matmul_transpose_right_views(self.virtuals[spin].view(), amplitudes.view());
        (half, right)
    }

    /// Splits a flattened trial vector into its two spin blocks.
    fn split(&self, column: &[f64]) -> Result<[Array2<f64>; 2]> {
        let alpha_len = self.occupied[0].ncols() * self.virtuals[0].ncols();
        let alpha = Array2::from_shape_vec(
            (self.occupied[0].ncols(), self.virtuals[0].ncols()),
            column[..alpha_len].to_vec(),
        )
        .context("could not reshape the alpha trial block")?;
        let beta = Array2::from_shape_vec(
            (self.occupied[1].ncols(), self.virtuals[1].ncols()),
            column[alpha_len..].to_vec(),
        )
        .context("could not reshape the beta trial block")?;
        Ok([alpha, beta])
    }

    /// Projects a pair of AO responses into the stacked occupied-virtual space.
    fn project_pair(&self, responses: &[Array2<f64>; 2]) -> Array1<f64> {
        let linalg = LinAlg::new(Backend::Auto).expect("linear algebra backend");
        let mut out = Array1::zeros(self.gaps.len());
        let mut cursor = 0usize;
        for spin in 0..2 {
            let left = linalg.matmul_views(self.occupied[spin].t(), responses[spin].view());
            let block = linalg.matmul_views(left.view(), self.virtuals[spin].view());
            for value in block.iter() {
                out[cursor] = *value;
                cursor += 1;
            }
        }
        out
    }
}

impl<F> CoupledOperator for UnrestrictedAoCoupledOperator<'_, F>
where
    F: Fn(&Array2<f64>, &Array2<f64>) -> Result<(Array2<f64>, Array2<f64>)>,
{
    fn dimension(&self) -> usize {
        self.gaps.len()
    }

    fn gaps(&self) -> &Array1<f64> {
        &self.gaps
    }

    fn configurations(&self) -> &[ExactConfiguration] {
        &self.configurations
    }

    fn reference_method(&self) -> ExactReferenceMethod {
        self.method
    }

    fn spin_channels(&self) -> usize {
        2
    }

    fn transition_norm(&self) -> f64 {
        // One half, not one. `W_alpha` and `W_beta` are each built from that
        // spin's own vectors and then summed, so the spin sum doubles every
        // term quadratic in them relative to Furche's per-spin expression --
        // the same doubling the two-particle density's transition groups show.
        0.5
    }

    fn third_derivative_weight(&self) -> f64 {
        // One quarter, where the restricted operator uses one. Two factors of
        // two, from different places:
        //
        // 1. The polarized `g^xc` couples all four `(sigma, sigma')`
        //    combinations, unlike exchange, which carries
        //    `delta_{sigma sigma'}` so that only the same-spin ones survive.
        //    For a spin-unpolarized density `sum_{st} f_{rho_s rho_t} =
        //    4 f_rr`, so summing the two blocks gives twice the restricted
        //    value rather than the same value. Eq. (25)'s `f_xc^(xi)` term
        //    carries the identical factor, measured there at `1.999996`.
        // 2. `ao_responses` on this operator carries no factor of two -- the
        //    symmetrised direction supplies it -- where the restricted
        //    operator's does.
        //
        // Measured rather than assembled from those two arguments. The
        // relaxed density `P` of a closed-shell singlet must match the
        // restricted one, and the mismatch is linear in this weight: it is
        // `5.432e-3` at one and `1.811e-3` at one half, a ratio of `2.999`,
        // which puts the zero at one quarter.
        0.25
    }

    fn projection_norm(&self) -> f64 {
        // One half, the same as the restricted operator, though for a
        // different reason: there it is the `sqrt(2)` of the spin-adapted
        // vectors, here it is the doubling the symmetrised direction
        // `half + half^T` introduces in `ao_responses` but not in
        // `ao_response_to_density`.
        //
        // Measured, not derived. The relaxed density's unrelaxed half matches
        // the restricted triplet's to ten digits whatever this is, so the
        // relaxation half alone fixes it: reproducing the field derivative of
        // the excitation energy needs the Z contribution to be +0.23730 on
        // water, and only this value gives it.
        0.5
    }

    fn occupied_orbitals_for(&self, spin: usize) -> &Array2<f64> {
        &self.occupied[spin]
    }

    fn virtual_orbitals_for(&self, spin: usize) -> &Array2<f64> {
        &self.virtuals[spin]
    }

    fn apply_block(&self, trials: &Array2<f64>) -> Result<CoupledProducts> {
        let responses = self.ao_responses(trials)?;
        let mut plus = Array2::zeros(trials.dim());
        let mut minus = Array2::zeros(trials.dim());
        for vector in 0..trials.ncols() {
            let pair_plus = [
                responses.plus[vector][0].clone(),
                responses.plus[vector][1].clone(),
            ];
            let pair_minus = [
                responses.minus[vector][0].clone(),
                responses.minus[vector][1].clone(),
            ];
            let projected_plus = self.project_pair(&pair_plus);
            let projected_minus = self.project_pair(&pair_minus);
            for index in 0..self.gaps.len() {
                let gap = self.gaps[index] * trials[(index, vector)];
                plus[(index, vector)] = gap + projected_plus[index];
                minus[(index, vector)] = gap + projected_minus[index];
            }
        }
        Ok(CoupledProducts { plus, minus })
    }

    fn ao_responses(&self, trials: &Array2<f64>) -> Result<AoResponses> {
        ensure!(
            trials.nrows() == self.gaps.len(),
            "unrestricted coupled trial-block size mismatch"
        );
        let block = trials.ncols();
        let mut plus = Vec::with_capacity(block);
        let mut minus = Vec::with_capacity(block);

        for vector in 0..block {
            let column = trials.column(vector).to_vec();
            let amplitudes = self.split(&column)?;
            let mut halves = Vec::with_capacity(2);
            let mut rights = Vec::with_capacity(2);
            let mut directions = Vec::with_capacity(2);
            for spin in 0..2 {
                let (half, right) = self.spin_half(spin, &amplitudes[spin]);
                directions.push(&half + &half.t());
                halves.push(half);
                rights.push(right);
            }

            // Coulomb and the exchange-correlation kernel both see the other
            // spin. No factor of two here: the restricted operator's two *is*
            // the sum over sigma', which is written out explicitly.
            let (coulomb_alpha, coulomb_beta) = self
                .integrals
                .open_shell_coulomb(&directions[0], &directions[1])?;
            let (xc_alpha, xc_beta) = (self.xc_action)(&directions[0], &directions[1])?;
            let mut plus_pair = [coulomb_alpha + xc_alpha, coulomb_beta + xc_beta];

            // The continuum. Coulomb-like and symmetric in the density, so it
            // enters `A` and `B` identically: it belongs to the plus direction
            // and cancels exactly in the minus one. Driven by the spin sum and
            // added to both blocks, because a dielectric exerts one local
            // potential rather than a spin-resolved pair.
            if let Some(action) = &self.reaction_field {
                let total = &directions[0] + &directions[1];
                let solvent = action(&total)?;
                plus_pair[0] += &solvent;
                plus_pair[1] += &solvent;
            }
            let mut minus_pair = [
                Array2::<f64>::zeros((self.number_of_aos, self.number_of_aos)),
                Array2::<f64>::zeros((self.number_of_aos, self.number_of_aos)),
            ];

            if self.exact_exchange > 0.0 {
                for spin in 0..2 {
                    if amplitudes[spin].is_empty() {
                        continue;
                    }
                    // Same spin only, and one build serves both combinations
                    // because `K[T^T] = K[T]^T`.
                    let k = self.exchange[spin].apply(self.integrals, &halves[spin], &rights[spin])?;
                    let transposed = k.t().to_owned();
                    plus_pair[spin].scaled_add(-self.exact_exchange, &(&k + &transposed));
                    minus_pair[spin].scaled_add(-self.exact_exchange, &(&k - &transposed));
                }
            }
            plus.push(plus_pair.to_vec());
            minus.push(minus_pair.to_vec());
        }
        Ok(AoResponses { plus, minus })
    }

    fn ao_response_to_density(&self, densities: &[Array2<f64>]) -> Result<Vec<Array2<f64>>> {
        ensure!(
            densities.len() == 2,
            "an unrestricted operator takes two densities, received {}",
            densities.len()
        );
        let symmetric: Vec<Array2<f64>> = densities
            .iter()
            .map(|d| {
                ensure!(
                    d.dim() == (self.number_of_aos, self.number_of_aos),
                    "a density handed to G+ does not match the AO basis"
                );
                Ok((d + &d.t()) * 0.5)
            })
            .collect::<Result<Vec<_>>>()?;

        let (coulomb_alpha, coulomb_beta) = self
            .integrals
            .open_shell_coulomb(&symmetric[0], &symmetric[1])?;
        let (xc_alpha, xc_beta) = (self.xc_action)(&symmetric[0], &symmetric[1])?;
        let mut response = [coulomb_alpha + xc_alpha, coulomb_beta + xc_beta];

        // The continuum responds to a general density change too, which is how
        // the solvent reaches the Lagrangian and the Z-vector equation: both
        // are built from `G+` applied to ordinary densities rather than to a
        // transition density. Attaching it here rather than at those call
        // sites means orbital relaxation cannot silently miss it.
        if let Some(action) = &self.reaction_field {
            let total = &symmetric[0] + &symmetric[1];
            let solvent = action(&total)?;
            response[0] += &solvent;
            response[1] += &solvent;
        }
        if self.exact_exchange > 0.0 {
            for spin in 0..2 {
                // A general density is not a low-rank transition density, so
                // the prepared exchange does not apply.
                let exchange = self.integrals.general_exchange(&symmetric[spin])?;
                response[spin].scaled_add(-self.exact_exchange, &exchange);
            }
        }
        Ok(response.to_vec())
    }

    fn xc_third_derivative(&self, transitions: &[Array2<f64>]) -> Result<Vec<Array2<f64>>> {
        ensure!(
            transitions.len() == 2,
            "an unrestricted operator takes two transition densities, received {}",
            transitions.len()
        );
        match &self.third_derivative {
            None => Ok(transitions.iter().map(|t| Array2::zeros(t.dim())).collect()),
            Some(action) => {
                let alpha = (&transitions[0] + &transitions[0].t()) * 0.5;
                let beta = (&transitions[1] + &transitions[1].t()) * 0.5;
                let (ga, gb) = action(&alpha, &beta)?;
                ensure!(
                    ga.dim() == alpha.dim() && gb.dim() == beta.dim(),
                    "the third-derivative action returned the wrong shape"
                );
                Ok(vec![ga, gb])
            }
        }
    }
}
