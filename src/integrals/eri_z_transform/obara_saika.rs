//! Finite real inverse of the factorial-scaled OS generating function.
//!
//! The primitive core is exp(A0(s,u)) F0(T-H(s,u)). With x=t^2,
//! each axis has means PA+WP*x, QC+WQ*x, variances
//! (1-rho_p*x)/(2p), (1-rho_q*x)/(2q), and covariance x/(2(p+q)).
//! Taking its finite factorial coefficients gives a polynomial in x; integrating
//! that polynomial replaces x^k by F_k(T). Unlike the conventional implementation,
//! no recurrence on integrated OS angular/auxiliary values is evaluated here.
//! CoefficientDp instead builds moment polynomials by Gaussian-moment identities;
//! the other variants use finite pairing sums.
//!
//! This uses A,C-centered core moments, an exact translation of the document's
//! P,Q-centered version. Exponent-independent HRR follows contraction, sharing
//! the production normalization and shell ordering without sharing its VRR.

use super::polynomial::{direct_moment, factorials, AxisCache, Poly, CAPACITY};
use super::contraction::BoysContractions;
use super::moment_recurrence::prepare_moments;
use super::OsZVariant;
use crate::integrals::cartesian_to_spherical::{
    transform_four_index_energy, AdaptiveSphericalScratch,
};
use crate::integrals::eri_obara_saika::{
    n_cart, n_cart_cum, CartTable, OsShell, PreparedOsShellPair,
};
use crate::integrals::eri_spherical::spherical_eri_block_len;
use crate::numeric::boys::BoysEvaluator;

const TWO_PI_POW_5_2: f64 = 34.986_836_655_249_725;
const SEPARABLE_SOURCE_BOUND_FACTOR: f64 = 24.739_429_451_193_146;

/// Worker-private energy engine; no fallback to a recurrence/hybrid kernel.
pub struct OsZEngine {
    variant: OsZVariant,
    boys: BoysEvaluator,
    table: CartTable,
    factorial: [f64; CAPACITY],
    axes: [AxisCache; 3],
    boys_contractions: BoysContractions,
    contracted: Vec<f64>,
    hrr_scratch: Vec<f64>,
    cartesian: Vec<f64>,
    transform: AdaptiveSphericalScratch<f64>,
}

impl OsZEngine {
    pub fn new(variant: OsZVariant) -> Self {
        Self {
            variant,
            boys: BoysEvaluator::default(),
            table: CartTable::new(0),
            factorial: factorials(),
            axes: std::array::from_fn(|_| AxisCache::default()),
            boys_contractions: BoysContractions::default(),
            contracted: Vec::new(),
            hrr_scratch: Vec::new(),
            cartesian: Vec::new(),
            transform: AdaptiveSphericalScratch::default(),
        }
    }

    /// Unscreened normalized Cartesian shell block, d contiguous.
    pub fn eri_shell_block(
        &mut self,
        a: &OsShell,
        b: &OsShell,
        c: &OsShell,
        d: &OsShell,
        output: &mut [f64],
    ) {
        assert!(
            [a.l, b.l, c.l, d.l].iter().all(|&l| l <= 7),
            "OS-Z shares the OS shell limit l<=7"
        );
        let bra = PreparedOsShellPair::from_shells(a, b);
        let ket = PreparedOsShellPair::from_shells(c, d);
        self.eri_shell_block_prepared(a, b, c, d, &bra, &ket, 0.0, output);
    }

    /// Screened Cartesian block using precisely the pure OS source-screening policy.
    #[allow(clippy::too_many_arguments)]
    pub fn eri_shell_block_prepared(
        &mut self,
        a: &OsShell,
        b: &OsShell,
        c: &OsShell,
        d: &OsShell,
        bra: &PreparedOsShellPair,
        ket: &PreparedOsShellPair,
        tolerance: f64,
        output: &mut [f64],
    ) {
        assert!(
            [a.l, b.l, c.l, d.l].iter().all(|&l| l <= 7),
            "OS-Z shares the OS shell limit l<=7"
        );
        let lab = a.l + b.l;
        let lcd = c.l + d.l;
        let total = lab + lcd;
        assert!(total < CAPACITY);
        assert_eq!(
            output.len(),
            n_cart(a.l) * n_cart(b.l) * n_cart(c.l) * n_cart(d.l)
        );
        if self.table.lmax < lab.max(lcd) {
            self.table = CartTable::new(lab.max(lcd));
        }
        let na = n_cart_cum(lab);
        let nc = n_cart_cum(lcd);
        self.contracted.resize(na * nc, 0.0);
        self.contracted.fill(0.0);
        let amin = if a.l == 0 { 0 } else { n_cart_cum(a.l - 1) };
        let cmin = if c.l == 0 { 0 } else { n_cart_cum(c.l - 1) };
        let largest_ket_rank = ket
            .primitive_pairs
            .first()
            .map_or(0.0, |pair| pair.screening_rank);
        let mut fm = [0.0; CAPACITY];
        for ab in &bra.primitive_pairs {
            let screen = SEPARABLE_SOURCE_BOUND_FACTOR * ab.screening_rank;
            if tolerance > 0.0 && screen * largest_ket_rank <= tolerance {
                break;
            }
            let p = ab.exponent_sum;
            let source = TWO_PI_POW_5_2 * ab.coefficient_times_inverse_exponent_sum;
            for cd in &ket.primitive_pairs {
                if tolerance > 0.0 && screen * cd.screening_rank <= tolerance {
                    break;
                }
                let q = cd.exponent_sum;
                let inverse_sum = (p + q).recip();
                let prefactor =
                    source * cd.coefficient_times_inverse_exponent_sum * inverse_sum.sqrt();
                if tolerance > 0.0 && prefactor.abs() <= tolerance {
                    continue;
                }
                let r: [f64; 3] =
                    std::array::from_fn(|axis| ab.product_center[axis] - cd.product_center[axis]);
                let t = p * q * inverse_sum * r.iter().map(|value| value * value).sum::<f64>();
                self.boys.sequence_eri(total, t, &mut fm[..=total]);
                if tolerance > 0.0 && prefactor.abs() * fm[0].abs() <= tolerance {
                    continue;
                }
                let factors: [[[f64; 2]; 5]; 3] = std::array::from_fn(|axis| {
                    [
                        [
                            ab.product_minus_first_center[axis],
                            -q * inverse_sum * r[axis],
                        ],
                        [
                            cd.product_minus_first_center[axis],
                            p * inverse_sum * r[axis],
                        ],
                        [
                            0.25 * ab.inverse_exponent_sum,
                            -0.25 * ab.inverse_exponent_sum * q * inverse_sum,
                        ],
                        [
                            0.25 * cd.inverse_exponent_sum,
                            -0.25 * cd.inverse_exponent_sum * p * inverse_sum,
                        ],
                        [0.0, 0.5 * inverse_sum],
                    ]
                });
                if self.variant != OsZVariant::Direct {
                    for axis in 0..3 {
                        if self.variant == OsZVariant::CoefficientDp {
                            prepare_moments(&mut self.axes[axis].moments, lab, lcd, &factors[axis]);
                        } else {
                            self.axes[axis].prepare(
                                lab,
                                lcd,
                                &factors[axis],
                                &self.factorial,
                                self.variant == OsZVariant::Factored,
                            );
                        }
                    }
                }
                if matches!(self.variant, OsZVariant::Factored | OsZVariant::CoefficientDp) {
                    self.boys_contractions.prepare(&self.axes[2].moments, total, &fm[..=total]);
                    let stride = lcd + 1;
                    for ia in amin..na {
                        let av = self.table.comp[ia];
                        for ic in cmin..nc {
                            let cv = self.table.comp[ic];
                            let indices: [usize; 3] = std::array::from_fn(|axis| {
                                av[axis] as usize * stride + cv[axis] as usize
                            });
                            let value = self.boys_contractions.contract(
                                &self.axes[0].moments[indices[0]],
                                &self.axes[1].moments[indices[1]],
                                indices[2],
                            );
                            self.contracted[ia * nc + ic] += prefactor * value;
                        }
                    }
                    continue;
                }
                for ia in amin..na {
                    let av = self.table.comp[ia];
                    for ic in cmin..nc {
                        let cv = self.table.comp[ic];
                        let moments: [Poly; 3] = std::array::from_fn(|axis| {
                            let m = av[axis] as usize;
                            let n = cv[axis] as usize;
                            if self.variant == OsZVariant::Direct {
                                direct_moment(m, n, &factors[axis], &self.factorial)
                            } else {
                                self.axes[axis].moments[m * (lcd + 1) + n]
                            }
                        });
                        let polynomial = moments[0].multiply(&moments[1]).multiply(&moments[2]);
                        self.contracted[ia * nc + ic] +=
                            prefactor * polynomial.boys_dot(&fm[..=total]);
                    }
                }
            }
        }
        bra.apply_hrr_pair_block(ket, &self.contracted, &mut self.hrr_scratch, output);
    }

    /// Spherical wrapper with the same energy transform used by pure OS.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn spherical_prepared(
        &mut self,
        a: &OsShell,
        b: &OsShell,
        c: &OsShell,
        d: &OsShell,
        bra: &PreparedOsShellPair,
        ket: &PreparedOsShellPair,
        tolerance: f64,
        output: &mut [f64],
    ) {
        let angular = [a.l, b.l, c.l, d.l];
        assert_eq!(output.len(), spherical_eri_block_len(angular));
        if angular.iter().all(|&l| l <= 1) {
            self.eri_shell_block_prepared(a, b, c, d, bra, ket, tolerance, output);
        } else {
            let length = angular.map(n_cart).iter().product();
            let mut cartesian = std::mem::take(&mut self.cartesian);
            cartesian.resize(length, 0.0);
            self.eri_shell_block_prepared(a, b, c, d, bra, ket, tolerance, &mut cartesian);
            transform_four_index_energy(angular, &cartesian, &mut self.transform, output);
            self.cartesian = cartesian;
        }
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
