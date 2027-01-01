//! Separable exact-reference two-particle density for RI-MP2 gradients.
//!
//! Correlation-only RI replaces only the nonseparable MP2 amplitude term by
//! three-center and metric adjoints. The conventional RHF and relaxed-density
//! products still multiply exact four-center derivative integrals.

use ndarray::Array2;

use crate::molecule_integrals::CanonicalEriDerivativeDensity;

pub(crate) struct RiSeparableDensity<'a> {
    reference_density: &'a Array2<f64>,
    relaxed_density: &'a Array2<f64>,
}

impl<'a> RiSeparableDensity<'a> {
    pub(crate) fn new(
        reference_density: &'a Array2<f64>,
        relaxed_density: &'a Array2<f64>,
    ) -> Self {
        assert_eq!(reference_density.dim(), relaxed_density.dim());
        Self {
            reference_density,
            relaxed_density,
        }
    }

    #[inline]
    fn ordered(&self, mu: usize, nu: usize, lambda: usize, sigma: usize) -> f64 {
        let density = self.reference_density;
        let correlation_mu_nu = self.relaxed_density[(mu, nu)] - self.reference_density[(mu, nu)];
        let correlation_mu_lambda =
            self.relaxed_density[(mu, lambda)] - self.reference_density[(mu, lambda)];
        0.5 * density[(lambda, sigma)] * density[(mu, nu)]
            - 0.25 * density[(nu, sigma)] * density[(mu, lambda)]
            + density[(lambda, sigma)] * correlation_mu_nu
            - 0.5 * density[(nu, sigma)] * correlation_mu_lambda
    }
}

impl CanonicalEriDerivativeDensity for RiSeparableDensity<'_> {
    fn canonical_coefficient_with_pair_indices(
        &self,
        _pair_ab: usize,
        _pair_cd: usize,
        mu: usize,
        nu: usize,
        lambda: usize,
        sigma: usize,
    ) -> f64 {
        self.canonical_coefficient(mu, nu, lambda, sigma)
    }

    fn canonical_coefficient(&self, mu: usize, nu: usize, lambda: usize, sigma: usize) -> f64 {
        // This is the separable four-center part of Eq. 7 in Hattig, Hellweg,
        // and Kohn, Phys. Chem. Chem. Phys. 8, 1159 (2006), DOI 10.1039/B515355G.
        // Explicit deduplication handles coincident AO indices exactly.
        let permutations = [
            [mu, nu, lambda, sigma],
            [nu, mu, lambda, sigma],
            [mu, nu, sigma, lambda],
            [nu, mu, sigma, lambda],
            [lambda, sigma, mu, nu],
            [sigma, lambda, mu, nu],
            [lambda, sigma, nu, mu],
            [sigma, lambda, nu, mu],
        ];
        let mut unique = [[usize::MAX; 4]; 8];
        let mut unique_count = 0usize;
        let mut coefficient = 0.0;
        for permutation in permutations {
            if unique[..unique_count].contains(&permutation) {
                continue;
            }
            unique[unique_count] = permutation;
            unique_count += 1;
            coefficient += self.ordered(
                permutation[0],
                permutation[1],
                permutation[2],
                permutation[3],
            );
        }
        coefficient
    }
}
