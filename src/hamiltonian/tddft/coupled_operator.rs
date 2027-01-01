//! Matrix-free `(A+B)` and `(A-B)` products for TDDFT without the
//! Tamm-Dancoff approximation.
//!
//! The Tamm-Dancoff approximation keeps only `A`, giving a Hermitian
//! eigenvalue problem. Dropping it brings in `B` and turns the problem into
//! the paired, non-Hermitian one that
//! [`super::stratmann`] solves. That solver never needs `A` or `B`
//! individually: it needs only their sum and difference applied to a trial
//! vector, which is what this module supplies.
//!
//! # The two products
//!
//! For a restricted reference, with `dir = half + half^T` the symmetric
//! transition density and `half = C_occ X C_virt^T`:
//!
//! ```text
//! (A+B) X = gap * X + 2 J[dir] + 2 f_xc[dir] - c_x K[dir]
//! (A-B) X = gap * X                          - c_x K[half - half^T]
//! ```
//!
//! Two things fall out of that which are worth stating, because they are what
//! make this cheap.
//!
//! **The Coulomb and exchange-correlation terms appear only in `(A+B)`.**
//! They enter `A` and `B` identically, so they double in the sum and cancel
//! exactly in the difference. For a pure functional `c_x = 0` and `(A-B)`
//! collapses to the orbital-energy gap alone -- a diagonal matrix, no
//! integrals at all. That is a strong and cheap test, and it is used as one.
//!
//! **Both exchange combinations come from one exchange build.** The exchange
//! contraction obeys
//!
//! ```text
//! K[T^T] = K[T]^T
//! ```
//!
//! which follows from the eight-fold permutational symmetry of the integrals:
//! `K[T^T]_mu,nu = sum T_ls (mu s|nu l) = K[T]_nu,mu`. So `K[dir]` and
//! `K[half - half^T]` are `K[half] + K[half]^T` and `K[half] - K[half]^T`,
//! and the single `K[half]` that the TDA operator already forms serves both.
//! The coupled operator therefore costs essentially what the TDA operator
//! costs per trial vector, and -- importantly for the fitted path -- needs no
//! second prepared exchange with the virtual block as its left factor.
//!
//! The doc comment on [`super::operator::RestrictedAoTdaOperator`] is the
//! same observation seen from the other side: it contracts the *unsymmetric*
//! half density precisely because symmetrising it "would incorrectly mix in
//! `(ib|ja)` from B".

use anyhow::{ensure, Context, Result};
use ndarray::{Array1, Array2};

use super::integral_source::{PreparedExchange, PreparedIntegrals};
use super::types::{ExactConfiguration, ExactReferenceMethod, ExactSpinChannel};
use crate::numeric::linalg::{Backend, LinAlg};

/// The pair of products a paired solver consumes.
pub(crate) struct CoupledProducts {
    /// `(A+B)` applied to each trial vector, columns in trial order.
    pub plus: Array2<f64>,
    /// `(A-B)` applied to each trial vector.
    pub minus: Array2<f64>,
}

/// Anything that can supply `(A+B) b` and `(A-B) b`.
///
/// Stated as a trait so the paired solver is written once and works for
/// restricted and unrestricted references, exact and fitted integrals.
pub(crate) trait CoupledOperator {
    /// Dimension of a trial vector.
    fn dimension(&self) -> usize;

    /// Orbital-energy gaps, the diagonal used for preconditioning and for
    /// the initial subspace.
    fn gaps(&self) -> &Array1<f64>;

    fn configurations(&self) -> &[ExactConfiguration];

    fn reference_method(&self) -> ExactReferenceMethod;

    /// Both products for a block of trial vectors.
    fn apply_block(&self, trials: &Array2<f64>) -> Result<CoupledProducts>;

    /// The AO-basis response matrices `G+[V]` and `G-[V]` for each trial
    /// vector, *without* the orbital-energy gap and before projection.
    ///
    /// `apply_block` is these projected onto the occupied-virtual block with
    /// the gap added. The excited-state gradient needs the same quantities
    /// projected onto the occupied-occupied and virtual-virtual blocks
    /// instead -- Scalmani Eq. (16) contracts `G+_ba` and `G+_ij` -- so they
    /// are exposed here rather than duplicated.
    fn ao_responses(&self, trials: &Array2<f64>) -> Result<AoResponses>;

    /// `G+` applied to a general **symmetric** AO density matrix.
    ///
    /// [`Self::ao_responses`] takes an occupied-virtual trial vector and
    /// forms the transition density itself. The excited-state Lagrangian also
    /// needs `G+` applied to the unrelaxed difference density `T`, which is
    /// symmetric and has occupied-occupied and virtual-virtual blocks rather
    /// than an occupied-virtual one, so it cannot be expressed as a trial
    /// vector.
    ///
    /// The map is the same one `ao_responses` applies, written for a
    /// symmetric argument:
    ///
    /// ```text
    /// G+[V] = 2 J[V] + 2 f_xc[V] - c_x K[V]
    /// ```
    ///
    /// `K[V]` is symmetric when `V` is -- `K[V^T] = K[V]^T` and `V^T = V` --
    /// so no symmetrisation choice arises here.
    fn ao_response_to_density(&self, densities: &[Array2<f64>]) -> Result<Vec<Array2<f64>>>;

    /// How far this operator's transition-vector normalisation is from
    /// Furche's per-spin convention, for quantities **quadratic** in `(X+-Y)`.
    ///
    /// Furche's equations are written per spin, where a closed shell has
    /// `<X+Y|X-Y> = 1/2` in each channel. An unrestricted solve produces
    /// exactly that, because the normalisation is taken over the stacked
    /// vector and each block ends up with half; it therefore needs no
    /// correction and the default is one.
    ///
    /// A restricted solve stores a single spin-adapted vector normalised to
    /// one, which is larger by `sqrt(2)`, so anything quadratic in it is twice
    /// Furche's and the restricted operator returns one half.
    ///
    /// Carrying this on the operator rather than as a constant is what lets
    /// the Lagrangian and the two-particle density be written once: they ask
    /// the operator what convention its vectors are in instead of assuming.
    fn transition_norm(&self) -> f64 {
        1.0
    }

    /// How far this operator's `G+` / `G-` are from Furche's `H+` / `H-`.
    ///
    /// The restricted operator builds `(A+B)` spin-adapted, which doubles the
    /// Coulomb and exchange-correlation halves -- that factor of two *is* the
    /// sum over `sigma'`. The unrestricted operator writes that sum out
    /// explicitly, so its responses are Furche's `H` directly and this is one.
    ///
    /// It scales the projection terms of Eqs. (21) and (24) -- `C1`, `C2` and
    /// `W_ia` -- and nothing else: `H+[T]` is linear in `T` and already carries
    /// whatever convention the response does.
    fn projection_norm(&self) -> f64 {
        1.0
    }

    /// Weight of the `g^xc` term relative to the kernel response.
    ///
    /// The third convention the operator carries, alongside
    /// [`Self::transition_norm`] and [`Self::projection_norm`], and the same
    /// kind of quantity: how far this operator's normalisation is from the one
    /// Furche's Eqs. (21) and (24) are written in.
    ///
    /// Eqs. (21) and (24) print the term as `2 sum g^xc (X+Y)(X+Y)`, but that
    /// `2` is written against Furche's per-spin normalisation and his `H`
    /// convention, neither of which is this code's. The default is the
    /// Hartree-Fock case, where the term is identically zero and the weight
    /// cannot matter.
    fn third_derivative_weight(&self) -> f64 {
        1.0
    }

    /// Number of spin channels: one for a restricted reference, two for an
    /// unrestricted one.
    ///
    /// Every spin-resolved method takes and returns one entry per channel, so
    /// the Lagrangian, the Z vector and the two-particle density are written
    /// once and loop over channels. A restricted reference is the one-channel
    /// case and reproduces its previous numbers exactly.
    fn spin_channels(&self) -> usize {
        1
    }

    /// Occupied coefficients of one spin channel.
    fn occupied_orbitals_for(&self, spin: usize) -> &Array2<f64>;

    /// Virtual coefficients of one spin channel.
    fn virtual_orbitals_for(&self, spin: usize) -> &Array2<f64>;

    /// Where one spin channel starts in the flattened response vector.
    ///
    /// Channels are stored consecutively, so channel `s` occupies
    /// `offset(s) .. offset(s) + nocc(s) * nvirt(s)`.
    fn channel_offset(&self, spin: usize) -> usize {
        (0..spin)
            .map(|s| self.occupied_orbitals_for(s).ncols() * self.virtual_orbitals_for(s).ncols())
            .sum()
    }

    /// `g^xc` contracted twice with the AO transition density.
    ///
    /// This is the third-derivative term of Furche Eqs. (21) and (24), which
    /// feeds the Z vector and the energy-weighted density. It is identically
    /// zero for a Hartree-Fock reference, and the default reflects that: a
    /// wave-function operator has no exchange-correlation functional to
    /// differentiate a third time.
    ///
    /// Returning zeros rather than an error is deliberate. The caller adds
    /// this term unconditionally, so a Hartree-Fock gradient takes the same
    /// path as a Kohn-Sham one and there is no branch that could be wrong in
    /// only one of them.
    fn xc_third_derivative(
        &self,
        transitions: &[Array2<f64>],
    ) -> Result<Vec<Array2<f64>>> {
        Ok(transitions.iter().map(|t| Array2::zeros(t.dim())).collect())
    }

    /// Occupied orbital coefficients of the first spin channel.
    ///
    /// A convenience for restricted callers; spin-aware code uses
    /// [`Self::occupied_orbitals_for`].
    fn occupied_orbitals(&self) -> &Array2<f64> {
        self.occupied_orbitals_for(0)
    }

    /// Virtual orbital coefficients of the first spin channel.
    fn virtual_orbitals(&self) -> &Array2<f64> {
        self.virtual_orbitals_for(0)
    }
}

/// AO-basis `G+` and `G-` responses, indexed `[trial][spin]`.
///
/// The inner dimension is [`CoupledOperator::spin_channels`]: one entry for a
/// restricted reference, two for an unrestricted one. Restricted code reads
/// `plus[trial][0]`.
pub(crate) struct AoResponses {
    pub plus: Vec<Vec<Array2<f64>>>,
    pub minus: Vec<Vec<Array2<f64>>>,
}

/// Restricted AO-direct `(A+B)` / `(A-B)` operator.
pub(crate) struct RestrictedAoCoupledOperator<'a, F>
where
    F: Fn(&[Array2<f64>]) -> Result<Vec<Array2<f64>>>,
{
    method: ExactReferenceMethod,
    configurations: Vec<ExactConfiguration>,
    occupied: Array2<f64>,
    virtuals: Array2<f64>,
    gaps: Array1<f64>,
    integrals: &'a PreparedIntegrals<'a>,
    exchange: PreparedExchange,
    spin: ExactSpinChannel,
    exact_exchange: f64,
    xc_action: F,
    /// `g^xc` contracted twice with a density, when the reference has an
    /// exchange-correlation functional. Boxed rather than carried as a second
    /// generic parameter because it is called twice per gradient, so the
    /// indirection costs nothing and every existing construction site keeps
    /// working unchanged.
    third_derivative: Option<Box<dyn Fn(&Array2<f64>) -> Result<Array2<f64>> + Send + Sync + 'a>>,
    /// The continuum's response to a density change, when the reference was
    /// converged in one.
    #[allow(clippy::type_complexity)]
    reaction_field: Option<Box<dyn Fn(&Array2<f64>) -> Result<Array2<f64>> + Send + Sync + 'a>>,
    number_of_aos: usize,
}

impl<'a, F> RestrictedAoCoupledOperator<'a, F>
where
    F: Fn(&[Array2<f64>]) -> Result<Vec<Array2<f64>>>,
{
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        method: ExactReferenceMethod,
        orbital_energies: &[f64],
        nocc: usize,
        coefficients: &Array2<f64>,
        integrals: &'a PreparedIntegrals<'a>,
        spin: ExactSpinChannel,
        exact_exchange: f64,
        xc_action: F,
    ) -> Result<Self> {
        let (nao, nmo) = coefficients.dim();
        ensure!(
            spin != ExactSpinChannel::Unrestricted,
            "restricted coupled operator received unrestricted spin"
        );
        ensure!(
            nocc > 0 && nocc < nmo,
            "matrix-free coupled response needs occupied and virtual orbitals"
        );
        ensure!(
            orbital_energies.len() == nmo && integrals.number_of_aos() == nao,
            "matrix-free coupled response dimensions do not match"
        );
        ensure!(
            exact_exchange.is_finite() && exact_exchange >= 0.0,
            "invalid exact-exchange fraction"
        );
        let nvirt = nmo - nocc;
        let mut configurations = Vec::with_capacity(nocc * nvirt);
        let mut gaps = Array1::zeros(nocc * nvirt);
        for i in 0..nocc {
            for a in 0..nvirt {
                let ia = i * nvirt + a;
                let virtual_orbital = nocc + a;
                let gap = orbital_energies[virtual_orbital] - orbital_energies[i];
                ensure!(gap.is_finite(), "coupled response orbital gap is not finite");
                gaps[ia] = gap;
                configurations.push(ExactConfiguration {
                    spin: None,
                    occupied: i,
                    virtual_orbital,
                    energy_gap: gap,
                });
            }
        }
        let occupied = coefficients.slice(ndarray::s![.., 0..nocc]).to_owned();
        // As in the TDA operator: a pure functional never contracts exchange,
        // so the preparation is skipped rather than paid for and discarded.
        let exchange = if exact_exchange > 0.0 {
            integrals.prepare_exchange(&occupied)?
        } else {
            PreparedExchange::Exact
        };
        Ok(Self {
            method,
            configurations,
            occupied,
            virtuals: coefficients.slice(ndarray::s![.., nocc..nmo]).to_owned(),
            gaps,
            integrals,
            exchange,
            spin,
            exact_exchange,
            xc_action,
            third_derivative: None,
            reaction_field: None,
            number_of_aos: nao,
        })
    }

    /// Supplies the third functional derivative for a Kohn-Sham reference.
    ///
    /// Without it the Z vector and the energy-weighted density are missing
    /// Furche Eqs. (21) and (24)'s `g^xc` terms, which makes the relaxed
    /// difference density itself wrong -- not merely the gradient assembled
    /// from it.
    pub(crate) fn with_third_derivative(
        mut self,
        action: impl Fn(&Array2<f64>) -> Result<Array2<f64>> + Send + Sync + 'a,
    ) -> Self {
        self.third_derivative = Some(Box::new(action));
        self
    }

    /// Supplies the continuum's response to a density change.
    ///
    /// Required whenever the reference was converged in a polarizable
    /// continuum. Without it the excitation would combine solvent-relaxed
    /// orbitals with a vacuum kernel -- a frozen-solvent answer that looks
    /// plausible and is wrong, which is why
    /// [`crate::hamiltonian::tddft::environment_guard`] refuses that case.
    ///
    /// The action receives the density in the same convention the Coulomb
    /// build uses here, and its contribution is added at the same double
    /// weight, so that a closed shell run through this path and through the
    /// unrestricted one see the same reaction field.
    pub(crate) fn with_reaction_field(
        mut self,
        action: impl Fn(&Array2<f64>) -> Result<Array2<f64>> + Send + Sync + 'a,
    ) -> Self {
        self.reaction_field = Some(Box::new(action));
        self
    }

    /// Projects an AO-basis response back into the occupied-virtual space.
    fn project(&self, linalg: &LinAlg, response: &Array2<f64>) -> Array2<f64> {
        let left = linalg.matmul_views(self.occupied.t(), response.view());
        linalg.matmul_views(left.view(), self.virtuals.view())
    }
}

impl<F> CoupledOperator for RestrictedAoCoupledOperator<'_, F>
where
    F: Fn(&[Array2<f64>]) -> Result<Vec<Array2<f64>>>,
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

    fn apply_block(&self, trials: &Array2<f64>) -> Result<CoupledProducts> {
        let responses = self.ao_responses(trials)?;
        let linalg = LinAlg::new(Backend::Auto)?;
        let nocc = self.occupied.ncols();
        let nvirt = self.virtuals.ncols();
        let mut plus = Array2::zeros(trials.dim());
        let mut minus = Array2::zeros(trials.dim());
        for vector in 0..trials.ncols() {
            let projected_plus = self.project(&linalg, &responses.plus[vector][0]);
            let projected_minus = self.project(&linalg, &responses.minus[vector][0]);
            for i in 0..nocc {
                for a in 0..nvirt {
                    let ia = i * nvirt + a;
                    let gap = self.gaps[ia] * trials[(ia, vector)];
                    plus[(ia, vector)] = gap + projected_plus[(i, a)];
                    minus[(ia, vector)] = gap + projected_minus[(i, a)];
                }
            }
        }
        Ok(CoupledProducts { plus, minus })
    }

    fn ao_response_to_density(&self, densities: &[Array2<f64>]) -> Result<Vec<Array2<f64>>> {
        ensure!(
            densities.len() == 1,
            "a restricted operator takes one density, received {}",
            densities.len()
        );
        let density = &densities[0];
        ensure!(
            density.dim() == (self.number_of_aos, self.number_of_aos),
            "the density handed to G+ does not match the AO basis"
        );
        let symmetric = (density + &density.t()) * 0.5;
        let mut response = Array2::<f64>::zeros((self.number_of_aos, self.number_of_aos));
        if self.spin == ExactSpinChannel::Singlet {
            let coulomb = self.integrals.coulomb(&symmetric)?;
            response.scaled_add(2.0, &coulomb);
            // How the solvent reaches the Lagrangian and the Z-vector
            // equation: both are built from `G+` applied to ordinary densities
            // rather than to a transition density. Attaching it here rather
            // than at those call sites means orbital relaxation cannot
            // silently miss it.
            if let Some(action) = &self.reaction_field {
                let solvent = action(&symmetric)?;
                response.scaled_add(2.0, &solvent);
            }
        }
        let xc = (self.xc_action)(std::slice::from_ref(&symmetric))?;
        ensure!(xc.len() == 1, "the XC action returned the wrong number of responses");
        response.scaled_add(2.0, &xc[0]);
        if self.exact_exchange > 0.0 {
            // A general density is not a low-rank transition density, so the
            // prepared exchange (whose left factor is the occupied block) does
            // not apply; the general contraction is used instead.
            let exchange = self.integrals.general_exchange(&symmetric)?;
            response.scaled_add(-self.exact_exchange, &exchange);
        }
        Ok(vec![response])
    }

    fn xc_third_derivative(&self, transitions: &[Array2<f64>]) -> Result<Vec<Array2<f64>>> {
        ensure!(
            transitions.len() == 1,
            "a restricted operator takes one transition density, received {}",
            transitions.len()
        );
        let transition = &transitions[0];
        match &self.third_derivative {
            None => Ok(vec![Array2::zeros(transition.dim())]),
            Some(action) => {
                let symmetric = (transition + &transition.t()) * 0.5;
                let value = action(&symmetric)?;
                ensure!(
                    value.dim() == transition.dim(),
                    "the third-derivative action returned the wrong shape"
                );
                Ok(vec![value])
            }
        }
    }

    fn transition_norm(&self) -> f64 {
        // A spin-adapted restricted vector is sqrt(2) larger than Furche's
        // per-spin one, so anything quadratic in it is twice his.
        0.5
    }

    fn third_derivative_weight(&self) -> f64 {
        // One. Two corrections cancel: the transition densities are
        // normalised to `<X+Y|X-Y> = 1` rather than the per-spin `1/2`, so
        // anything quadratic in them is twice Furche's, and
        // `apply_restricted_third_derivative` returns the same normalisation
        // as `apply_restricted_kernel`, which `ao_response_to_density` scales
        // by two.
        1.0
    }

    fn projection_norm(&self) -> f64 {
        // `G+` here carries the spin-adapted factor of two on Coulomb and
        // exchange-correlation, so the projections are twice Furche's.
        0.5
    }

    fn occupied_orbitals_for(&self, spin: usize) -> &Array2<f64> {
        debug_assert_eq!(spin, 0, "a restricted operator has one spin channel");
        &self.occupied
    }

    fn virtual_orbitals_for(&self, spin: usize) -> &Array2<f64> {
        debug_assert_eq!(spin, 0, "a restricted operator has one spin channel");
        &self.virtuals
    }

    fn ao_responses(&self, trials: &Array2<f64>) -> Result<AoResponses> {
        ensure!(
            trials.nrows() == self.gaps.len(),
            "coupled trial-block size mismatch"
        );
        let linalg = LinAlg::new(Backend::Auto)?;
        let nocc = self.occupied.ncols();
        let nvirt = self.virtuals.ncols();
        let block = trials.ncols();

        // Transition densities. `half` is the unsymmetric C_occ V C_virt^T;
        // `directions` its symmetric part, which is what Coulomb and the XC
        // kernel see.
        let mut halves = Vec::with_capacity(block);
        let mut directions = Vec::with_capacity(block);
        let mut right_factors = Vec::with_capacity(block);
        for vector in 0..block {
            let amplitudes = Array2::from_shape_vec((nocc, nvirt), trials.column(vector).to_vec())
                .context("could not reshape coupled trial block")?;
            let left = linalg.matmul_views(self.occupied.view(), amplitudes.view());
            let half = linalg.matmul_transpose_right_views(left.view(), self.virtuals.view());
            right_factors
                .push(linalg.matmul_transpose_right_views(self.virtuals.view(), amplitudes.view()));
            directions.push(&half + &half.t());
            halves.push(half);
        }

        // G+ collects Coulomb and XC at double weight; G- sees neither.
        let mut plus = vec![Array2::<f64>::zeros((self.number_of_aos, self.number_of_aos)); block];
        let mut minus = vec![Array2::<f64>::zeros((self.number_of_aos, self.number_of_aos)); block];

        if self.spin == ExactSpinChannel::Singlet {
            for vector in 0..block {
                let coulomb = self.integrals.coulomb(&directions[vector])?;
                plus[vector].scaled_add(2.0, &coulomb);
            }
            // The continuum. Coulomb-like and symmetric in the density, so it
            // enters `A` and `B` identically: it belongs to the plus direction
            // and cancels exactly in the minus one. Singlet only, for the same
            // reason the Coulomb term is: a triplet transition density carries
            // no net density change, so there is nothing for the dielectric to
            // respond to.
            if let Some(action) = &self.reaction_field {
                for vector in 0..block {
                    let solvent = action(&directions[vector])?;
                    plus[vector].scaled_add(2.0, &solvent);
                }
            }
        }

        let xc = (self.xc_action)(&directions)?;
        ensure!(
            xc.len() == block,
            "XC block action returned the wrong number of responses"
        );
        for (response, contribution) in plus.iter_mut().zip(xc) {
            response.scaled_add(2.0, &contribution);
        }

        if self.exact_exchange > 0.0 {
            // One exchange build serves both: K[T^T] = K[T]^T, so the
            // symmetric and antisymmetric combinations are the sum and
            // difference of K[half] with its own transpose.
            let exchanges = self
                .exchange
                .apply_block(self.integrals, &halves, &right_factors)?;
            for vector in 0..block {
                let k = &exchanges[vector];
                let transposed = k.t().to_owned();
                plus[vector].scaled_add(-self.exact_exchange, &(k + &transposed));
                minus[vector].scaled_add(-self.exact_exchange, &(k - &transposed));
            }
        }
        // One spin channel, so each trial's entry is a one-element list.
        Ok(AoResponses {
            plus: plus.into_iter().map(|m| vec![m]).collect(),
            minus: minus.into_iter().map(|m| vec![m]).collect(),
        })
    }
}
