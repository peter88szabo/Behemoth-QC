//! Contracted McMurchie–Davidson electron-repulsion integrals.
//!
//! This is the public/contracted layer.  The Hermite expansion, Boys-based
//! Coulomb recurrence, and reusable scratch storage live in
//! [`super::eri_mcmurchie_primitive`].  Contraction coefficients follow the
//! same convention as the other molecular-integral APIs in this crate: they
//! multiply normalized primitive Cartesian Gaussians.

use crate::numeric::factorials::nsemifac;

pub use super::eri_mcmurchie_primitive::{
    eri_prim_gau_mcmurchie_davidson, eri_prim_hermite, EriScratch, HermitePair, MAX_L,
};

const PI: f64 = std::f64::consts::PI;

/// Borrowed description of one contracted Cartesian AO.
#[derive(Clone, Copy, Debug)]
pub struct ContractedGaussian<'a> {
    pub center: &'a [f64; 3],
    pub angular: &'a [isize; 3],
    pub exponents: &'a [f64],
    pub coefficients: &'a [f64],
}

impl<'a> ContractedGaussian<'a> {
    pub fn new(
        center: &'a [f64; 3],
        angular: &'a [isize; 3],
        exponents: &'a [f64],
        coefficients: &'a [f64],
    ) -> Self {
        assert_eq!(
            exponents.len(),
            coefficients.len(),
            "ERI contraction requires one coefficient per exponent"
        );
        assert!(!exponents.is_empty(), "ERI contraction cannot be empty");
        assert!(angular.iter().all(|&l| l >= 0));
        assert!(
            angular.iter().map(|&l| l as usize).sum::<usize>() <= MAX_L,
            "ERI total angular momentum must not exceed {MAX_L}"
        );
        assert!(
            exponents.iter().all(|&exponent| exponent > 0.0),
            "ERI Gaussian exponents must be positive"
        );
        Self {
            center,
            angular,
            exponents,
            coefficients,
        }
    }
}

/// Owned contracted Cartesian Gaussian with coefficients already multiplying
/// unnormalized primitives.
///
/// This type is useful for standalone ERI work.  Molecular basis data should
/// normally use [`ContractedGaussian`] through [`EriEngine::eri_ao_quartet`].
#[derive(Clone, Debug)]
pub struct ContrGau {
    pub cent: [f64; 3],
    pub l: [isize; 3],
    pub expos: Vec<f64>,
    pub coefs: Vec<f64>,
}

impl ContrGau {
    /// Build from basis-library coefficients that multiply normalized
    /// primitives, folding in primitive and contraction normalization.
    pub fn new(cent: [f64; 3], l: [isize; 3], expos: &[f64], coefs: &[f64]) -> Self {
        let ao = ContractedGaussian::new(&cent, &l, expos, coefs);
        let mut final_coefs = ao
            .exponents
            .iter()
            .zip(ao.coefficients)
            .map(|(&exponent, &coefficient)| coefficient * primitive_norm(exponent, &l))
            .collect::<Vec<_>>();

        let total_l = (l[0] + l[1] + l[2]) as i32;
        let prefactor = PI.powf(1.5) * double_factorial_product(&l);
        let mut self_overlap = 0.0;
        for (i, &exponent_i) in expos.iter().enumerate() {
            for (j, &exponent_j) in expos.iter().enumerate() {
                let exponent_sum = exponent_i + exponent_j;
                self_overlap += final_coefs[i] * final_coefs[j]
                    / ((2.0 * exponent_sum).powi(total_l) * exponent_sum.powf(1.5));
            }
        }
        let contraction_norm = (prefactor * self_overlap).sqrt().recip();
        for coefficient in &mut final_coefs {
            *coefficient *= contraction_norm;
        }

        Self {
            cent,
            l,
            expos: expos.to_vec(),
            coefs: final_coefs,
        }
    }

    /// Take coefficients verbatim; the caller owns all normalization.
    pub fn from_raw(cent: [f64; 3], l: [isize; 3], expos: Vec<f64>, coefs: Vec<f64>) -> Self {
        assert_eq!(expos.len(), coefs.len());
        assert!(!expos.is_empty());
        assert!(l.iter().all(|&value| value >= 0));
        assert!(l.iter().map(|&value| value as usize).sum::<usize>() <= MAX_L);
        assert!(expos.iter().all(|&value| value > 0.0));
        Self {
            cent,
            l,
            expos,
            coefs,
        }
    }
}

/// Reusable contracted-ERI engine.
///
/// Keep one engine for a loop over AO quartets so the primitive-pair and
/// Hermite–Coulomb buffers reuse their allocations.
#[derive(Clone, Debug, Default)]
pub struct EriEngine {
    scratch: EriScratch,
    bra_pairs: Vec<(f64, HermitePair)>,
    ket_pairs: Vec<(f64, HermitePair)>,
}

/// Precomputed normalized primitive-pair expansion for two Cartesian AOs.
///
/// A complete molecular ERI tensor reuses each AO pair in many quartets. This
/// type retains the primitive normalization factors and Hermite coefficients
/// for one such pair so the tensor builder does not recreate them for every
/// quartet that contains the pair.
#[derive(Clone, Debug)]
pub struct PreparedEriPair {
    pub(crate) primitive_pairs: Vec<(f64, HermitePair)>,
}

impl PreparedEriPair {
    /// Prepares the normalized primitive pairs belonging to two molecular AOs.
    pub fn from_normalized_aos(
        left: ContractedGaussian<'_>,
        right: ContractedGaussian<'_>,
    ) -> Self {
        let mut primitive_pairs = Vec::with_capacity(left.exponents.len() * right.exponents.len());
        fill_normalized_pairs(&mut primitive_pairs, left, right);
        Self { primitive_pairs }
    }
}

impl EriEngine {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_max_l(max_l: usize) -> Self {
        assert!(max_l <= MAX_L);
        Self {
            scratch: EriScratch::with_max_l(max_l),
            ..Self::default()
        }
    }

    pub fn scratch(&mut self) -> &mut EriScratch {
        &mut self.scratch
    }

    /// Evaluate `(ab|cd)` for four contracted Cartesian AOs.
    ///
    /// Primitive normalization is applied internally, matching
    /// `overlap_ao_pair`, `kinetic_ao_pair`, and the molecular basis data.
    pub fn eri_ao_quartet(
        &mut self,
        a: ContractedGaussian<'_>,
        b: ContractedGaussian<'_>,
        c: ContractedGaussian<'_>,
        d: ContractedGaussian<'_>,
    ) -> f64 {
        fill_normalized_pairs(&mut self.bra_pairs, a, b);
        fill_normalized_pairs(&mut self.ket_pairs, c, d);
        contract_pair_lists(&mut self.scratch, &self.bra_pairs, &self.ket_pairs)
    }

    /// Evaluate `(ab|cd)` when coefficients already multiply unnormalized
    /// primitives.
    pub fn eri_contr_gau(&mut self, a: &ContrGau, b: &ContrGau, c: &ContrGau, d: &ContrGau) -> f64 {
        fill_raw_pairs(&mut self.bra_pairs, a, b);
        fill_raw_pairs(&mut self.ket_pairs, c, d);
        contract_pair_lists(&mut self.scratch, &self.bra_pairs, &self.ket_pairs)
    }

    /// Cauchy–Schwarz factor `sqrt((ab|ab))` for molecular AO data.
    pub fn schwarz_factor_ao(
        &mut self,
        a: ContractedGaussian<'_>,
        b: ContractedGaussian<'_>,
    ) -> f64 {
        self.eri_ao_quartet(a, b, a, b).max(0.0).sqrt()
    }

    /// Evaluates an AO-pair quartet from prepared primitive-pair expansions.
    ///
    /// This is mathematically identical to eri_ao_quartet, but avoids repeated
    /// primitive normalization and Hermite expansion work during a full tensor
    /// build.
    pub fn eri_prepared_pair_quartet(
        &mut self,
        bra: &PreparedEriPair,
        ket: &PreparedEriPair,
    ) -> f64 {
        contract_pair_lists(
            &mut self.scratch,
            &bra.primitive_pairs,
            &ket.primitive_pairs,
        )
    }

    /// Cauchy–Schwarz factor for [`ContrGau`] values.
    pub fn schwarz_factor(&mut self, a: &ContrGau, b: &ContrGau) -> f64 {
        self.eri_contr_gau(a, b, a, b).max(0.0).sqrt()
    }
}

/// Contracted Cartesian AO ERI using the same slice-based interface style as
/// the other general integral functions.
#[allow(clippy::too_many_arguments)]
pub fn eri_ao_quartet_mcmurchie(
    engine: &mut EriEngine,
    l_a: &[isize; 3],
    l_b: &[isize; 3],
    l_c: &[isize; 3],
    l_d: &[isize; 3],
    exponents_a: &[f64],
    exponents_b: &[f64],
    exponents_c: &[f64],
    exponents_d: &[f64],
    coefficients_a: &[f64],
    coefficients_b: &[f64],
    coefficients_c: &[f64],
    coefficients_d: &[f64],
    center_a: &[f64; 3],
    center_b: &[f64; 3],
    center_c: &[f64; 3],
    center_d: &[f64; 3],
) -> f64 {
    engine.eri_ao_quartet(
        ContractedGaussian::new(center_a, l_a, exponents_a, coefficients_a),
        ContractedGaussian::new(center_b, l_b, exponents_b, coefficients_b),
        ContractedGaussian::new(center_c, l_c, exponents_c, coefficients_c),
        ContractedGaussian::new(center_d, l_d, exponents_d, coefficients_d),
    )
}

/// Cartesian primitive normalization, using the crate's factorial utility.
pub fn primitive_norm(exponent: f64, angular: &[isize; 3]) -> f64 {
    let total_l = (angular[0] + angular[1] + angular[2]) as i32;
    ((2.0 * exponent / PI).powf(1.5) * (4.0 * exponent).powi(total_l)
        / double_factorial_product(angular))
    .sqrt()
}

fn double_factorial_product(angular: &[isize; 3]) -> f64 {
    (nsemifac(2 * angular[0] - 1) * nsemifac(2 * angular[1] - 1) * nsemifac(2 * angular[2] - 1))
        as f64
}

fn fill_normalized_pairs(
    output: &mut Vec<(f64, HermitePair)>,
    left: ContractedGaussian<'_>,
    right: ContractedGaussian<'_>,
) {
    output.clear();
    output.reserve(left.exponents.len() * right.exponents.len());
    for (i, &exponent_left) in left.exponents.iter().enumerate() {
        let coefficient_left = left.coefficients[i] * primitive_norm(exponent_left, left.angular);
        for (j, &exponent_right) in right.exponents.iter().enumerate() {
            let coefficient_right =
                right.coefficients[j] * primitive_norm(exponent_right, right.angular);
            output.push((
                coefficient_left * coefficient_right,
                HermitePair::new(
                    left.angular,
                    right.angular,
                    exponent_left,
                    exponent_right,
                    left.center,
                    right.center,
                ),
            ));
        }
    }
}

fn fill_raw_pairs(output: &mut Vec<(f64, HermitePair)>, left: &ContrGau, right: &ContrGau) {
    output.clear();
    output.reserve(left.expos.len() * right.expos.len());
    for (i, &exponent_left) in left.expos.iter().enumerate() {
        for (j, &exponent_right) in right.expos.iter().enumerate() {
            output.push((
                left.coefs[i] * right.coefs[j],
                HermitePair::new(
                    &left.l,
                    &right.l,
                    exponent_left,
                    exponent_right,
                    &left.cent,
                    &right.cent,
                ),
            ));
        }
    }
}

fn contract_pair_lists(
    scratch: &mut EriScratch,
    bra_pairs: &[(f64, HermitePair)],
    ket_pairs: &[(f64, HermitePair)],
) -> f64 {
    let mut value = 0.0;
    for (coefficient_ab, pair_ab) in bra_pairs {
        for (coefficient_cd, pair_cd) in ket_pairs {
            value += coefficient_ab * coefficient_cd * eri_prim_hermite(scratch, pair_ab, pair_cd);
        }
    }
    value
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hydrogen_sto3g(center: [f64; 3]) -> ContrGau {
        ContrGau::new(
            center,
            [0, 0, 0],
            &[3.42525091, 0.62391373, 0.16885540],
            &[0.15432897, 0.53532814, 0.44463454],
        )
    }

    #[test]
    fn h2_sto3g_szabo_ostlund() {
        let a = hydrogen_sto3g([0.0, 0.0, 0.0]);
        let b = hydrogen_sto3g([0.0, 0.0, 1.4]);
        let mut engine = EriEngine::new();
        assert!((engine.eri_contr_gau(&a, &a, &a, &a) - 0.7746).abs() < 1e-4);
        assert!((engine.eri_contr_gau(&b, &b, &a, &a) - 0.5697).abs() < 1e-4);
        assert!((engine.eri_contr_gau(&b, &a, &a, &a) - 0.4441).abs() < 1e-4);
        assert!((engine.eri_contr_gau(&b, &a, &b, &a) - 0.2970).abs() < 1e-4);
    }

    #[test]
    fn slice_api_has_eightfold_symmetry() {
        let exponents = [0.8, 0.3];
        let coefficients = [0.6, 0.4];
        let angular_a = [1, 0, 0];
        let angular_b = [0, 1, 0];
        let center_a = [0.0, 0.1, -0.2];
        let center_b = [0.7, -0.3, 0.5];
        let a = ContractedGaussian::new(&center_a, &angular_a, &exponents, &coefficients);
        let b = ContractedGaussian::new(&center_b, &angular_b, &exponents, &coefficients);
        let mut engine = EriEngine::new();
        let reference = engine.eri_ao_quartet(a, b, a, b);
        for value in [
            engine.eri_ao_quartet(b, a, a, b),
            engine.eri_ao_quartet(a, b, b, a),
            engine.eri_ao_quartet(b, a, b, a),
        ] {
            assert!((value - reference).abs() < 1.0e-12 * reference.abs().max(1.0));
        }
    }
}
