//! Generic direct contraction of Cartesian molecular ERI derivatives.
//!
//! The primitive and shell recurrence engines are unchanged. This layer only
//! replaces the RHF-specific quadratic density coefficient by a provider which
//! supplies the derivative of an arbitrary energy Lagrangian with respect to
//! one canonical eightfold-packed ERI.

use anyhow::Result;
use ndarray::Array2;

use super::*;

/// Supplies the coefficient multiplying one canonical AO ERI derivative.
pub(crate) trait CanonicalEriDerivativeDensity {
    fn canonical_coefficient(&self, mu: usize, nu: usize, lambda: usize, sigma: usize) -> f64;

    /// Uses the AO-pair indices already available to the canonical ERI loop.
    /// Correlated coefficient caches can avoid recomputing pair canonicalization
    /// for every scalar derivative integral.
    fn canonical_coefficient_with_pair_indices(
        &self,
        pair_ab: usize,
        pair_cd: usize,
        mu: usize,
        nu: usize,
        lambda: usize,
        sigma: usize,
    ) -> f64;

    /// Returns the one-particle density only when this provider represents the
    /// exact pure-Coulomb coefficient `4 P_ab P_cd` (apart from canonical
    /// symmetry factors). The direct engine can then apply a rigorous,
    /// Coulomb-specific shell-density bound. General correlated providers keep
    /// the default and retain integral-only screening.
    fn pure_coulomb_density(&self) -> Option<&Array2<f64>> {
        None
    }

    /// Returns a restricted one-particle density and full-range exact-exchange
    /// fraction when the coefficient has the global-hybrid RKS form. The
    /// direct engine can then retain rigorous shell-density screening.
    fn restricted_hybrid_density(&self) -> Option<(&Array2<f64>, f64)> {
        self.pure_coulomb_density().map(|density| (density, 0.0))
    }
}

impl PreparedMolecularOsIntegrals {
    /// Contracts Cartesian derivative ERIs with a general effective density.
    ///
    /// General correlated derivative densities use rigorous shell-integral
    /// screening only. A provider representing the exact pure-Coulomb
    /// coefficient may expose its one-particle density, enabling the tighter
    /// rigorous shell-density bound without changing the correlated path.
    pub(crate) fn build_direct_two_electron_gradient_with_density<D>(
        &mut self,
        density: &D,
        number_of_atoms: usize,
    ) -> Result<Vec<[f64; 3]>>
    where
        D: CanonicalEriDerivativeDensity + Sync,
    {
        let mut gradient = vec![[0.0; 3]; number_of_atoms];
        self.statistics = OsScreeningStatistics::default();
        let restricted_density = density.restricted_hybrid_density();
        let density_bounds = if let Some((restricted_density, _)) = restricted_density {
            if restricted_density.dim() != (self.number_of_aos, self.number_of_aos) {
                anyhow::bail!(
                    "restricted ERI-gradient density does not match the Cartesian AO dimension"
                );
            }
            Some(self.density_shell_pair_maxima(restricted_density))
        } else {
            None
        };
        let exact_exchange_fraction = restricted_density.map(|(_, fraction)| fraction);
        self.ensure_gradient_ordered_pairs();
        reset_gradient_kernel_coverage();

        if eri_parallel::rayon_parallelism_is_active() {
            let (parallel_gradient, statistics) = self
                .build_direct_two_electron_gradient_with_density_parallel(
                    density,
                    number_of_atoms,
                    density_bounds.as_deref(),
                    exact_exchange_fraction,
                );
            self.statistics = statistics;
            print_gradient_kernel_coverage();
            return Ok(parallel_gradient);
        }

        for shell_a in 0..self.shells.len() {
            for shell_b in 0..=shell_a {
                let pair_ab = shell_pair_index(shell_a, shell_b);
                for shell_c in 0..self.shells.len() {
                    for shell_d in 0..=shell_c {
                        let pair_cd = shell_pair_index(shell_c, shell_d);
                        if pair_cd > pair_ab {
                            continue;
                        }
                        self.statistics.considered_shell_quartets += 1;
                        let (bound, csam_tighter) =
                            self.shell_quartet_bound(shell_a, shell_b, shell_c, shell_d);
                        if self.integral_tolerance > 0.0 && bound <= self.integral_tolerance {
                            if csam_tighter {
                                self.statistics.csam_screened_shell_quartets += 1;
                            } else {
                                self.statistics.schwarz_screened_shell_quartets += 1;
                            }
                            continue;
                        }

                        let original = [shell_a, shell_b, shell_c, shell_d];
                        let density_bound = density_bounds
                            .as_deref()
                            .map(|bounds| {
                                self.restricted_gradient_density_bound(
                                    original,
                                    bounds,
                                    exact_exchange_fraction.unwrap_or(0.0),
                                )
                            })
                            .unwrap_or(1.0);
                        if density_bounds.is_some()
                            && (density_bound == 0.0
                                || (self.integral_tolerance > 0.0
                                    && bound * density_bound <= self.integral_tolerance))
                        {
                            self.statistics.density_screened_shell_quartets += 1;
                            continue;
                        }
                        let tolerance = 0.1 * self.primitive_tolerance(original, density_bound);
                        let order = self.evaluate_gradient_quartet(original, tolerance);
                        self.record_gradient_kernel(original, order);
                        self.statistics.evaluated_shell_quartets += 1;
                        self.accumulate_general_gradient_block(
                            original,
                            order,
                            pair_ab,
                            pair_cd,
                            density,
                            &mut gradient,
                        );
                    }
                }
            }
        }
        print_gradient_kernel_coverage();
        Ok(gradient)
    }

    #[allow(clippy::too_many_arguments)]
    fn accumulate_general_gradient_block<D>(
        &self,
        original: [usize; 4],
        order: [usize; 4],
        pair_ab: usize,
        pair_cd: usize,
        density: &D,
        gradient: &mut [[f64; 3]],
    ) where
        D: CanonicalEriDerivativeDensity,
    {
        let [shell_a, shell_b, shell_c, shell_d] = original;
        let dimensions = original.map(|shell| n_cart(self.shells[shell].shell.l));
        let evaluated_dimensions = order.map(|position| dimensions[position]);
        let evaluated_strides = [
            evaluated_dimensions[1] * evaluated_dimensions[2] * evaluated_dimensions[3],
            evaluated_dimensions[2] * evaluated_dimensions[3],
            evaluated_dimensions[3],
            1,
        ];
        let mut strides = [0usize; 4];
        for position in 0..4 {
            strides[order[position]] = evaluated_strides[position];
        }
        let block_length = evaluated_dimensions.iter().product();
        let block = self.gradient_engine.current_jets(block_length);
        let first_aos = original.map(|shell| self.shells[shell].first_ao);
        let evaluated_atoms = order.map(|position| self.shells[original[position]].atom_index);

        for ia in 0..dimensions[0] {
            for ib in 0..dimensions[1] {
                if shell_a == shell_b && ib > ia {
                    continue;
                }
                let mu = first_aos[0] + ia;
                let nu = first_aos[1] + ib;
                let ao_pair_ab = shell_pair_index(mu, nu);
                let outer = ia * strides[0] + ib * strides[1];
                for ic in 0..dimensions[2] {
                    let lambda = first_aos[2] + ic;
                    let inner = outer + ic * strides[2];
                    for id in 0..dimensions[3] {
                        if shell_c == shell_d && id > ic {
                            continue;
                        }
                        let sigma = first_aos[3] + id;
                        let ao_pair_cd = shell_pair_index(lambda, sigma);
                        if pair_ab == pair_cd && ao_pair_cd > ao_pair_ab {
                            continue;
                        }
                        let coefficient = density.canonical_coefficient_with_pair_indices(
                            ao_pair_ab, ao_pair_cd, mu, nu, lambda, sigma,
                        );
                        if coefficient == 0.0 {
                            continue;
                        }
                        let integral = block[inner + id * strides[3]];
                        for center in 0..3 {
                            let atom = evaluated_atoms[center];
                            for axis in 0..3 {
                                gradient[atom][axis] +=
                                    coefficient * integral.derivative[3 * center + axis];
                            }
                        }
                        let atom = evaluated_atoms[3];
                        for axis in 0..3 {
                            gradient[atom][axis] += coefficient
                                * (-integral.derivative[axis]
                                    - integral.derivative[3 + axis]
                                    - integral.derivative[6 + axis]);
                        }
                    }
                }
            }
        }
    }
}
