//! The D4 dispersion model proper: Gaussian coordination-number weighting
//! and charge-scaling of each atom's reference systems, and the resulting
//! atomic (and atom-pair) C6 coefficients via Casimir-Polder integration.
//!
//! Mirrors `dftd4/src/dftd4/model/d4.f90`'s `weight_references` and
//! `get_atomic_c6`, and `model/utils.f90`'s `weight_cn`/`zeta`/`trapzd`.

use anyhow::{Context, Result};

use super::parameters::D4ModelParameters;
use super::reference::element_references;
use crate::molecule::Molecule;
use crate::properties::eeq_charges::eeq_charges;

/// 23 imaginary-frequency quadrature points and trapezoidal weights for the
/// Casimir-Polder integral, verbatim from `model/utils.f90::trapzd`.
const FREQUENCIES: [f64; 23] = [
    0.000001, 0.050000, 0.100000, 0.200000, 0.300000, 0.400000, 0.500000, 0.600000, 0.700000,
    0.800000, 0.900000, 1.000000, 1.200000, 1.400000, 1.600000, 1.800000, 2.000000, 2.500000,
    3.000000, 4.000000, 5.000000, 7.500000, 10.00000,
];

pub(super) fn trapezoid_weights() -> [f64; 23] {
    let mut weights = [0.0f64; 23];
    let n = FREQUENCIES.len();
    for i in 0..n {
        let left = if i == 0 {
            0.0
        } else {
            FREQUENCIES[i] - FREQUENCIES[i - 1]
        };
        let right = if i + 1 < n {
            FREQUENCIES[i + 1] - FREQUENCIES[i]
        } else {
            0.0
        };
        weights[i] = 0.5 * (left + right);
    }
    weights
}

fn trapzd(pol: &[f64; 23]) -> f64 {
    let weights = trapezoid_weights();
    pol.iter().zip(weights.iter()).map(|(p, w)| p * w).sum()
}

/// Gaussian coordination-number weight between an atom's actual CN and one
/// reference system's CN, `exp(-wf_k (CN - CN_ref)^2)`.
fn weight_cn(wf: f64, cn: f64, cn_ref: f64) -> f64 {
    (-wf * (cn - cn_ref).powi(2)).exp()
}

/// Charge-scaling function. For `qmod < 0` (an unphysical, over-reduced
/// atom) dftd4 clamps to `exp(a)` rather than letting the exponential blow
/// up; otherwise it interpolates smoothly between reference and actual
/// charge via the ratio `qref/qmod`.
pub(crate) fn zeta(a: f64, c: f64, qref: f64, qmod: f64) -> f64 {
    if qmod < 0.0 {
        a.exp()
    } else {
        (a * (1.0 - (c * (1.0 - qref / qmod)).exp())).exp()
    }
}

/// `d(zeta)/d(qmod)`, for the gradient chain through the EEQ charge.
///
/// In the `qmod < 0` clamp, `zeta` is the constant `exp(a)`, so its
/// derivative is exactly zero there rather than merely small.
fn zeta_derivative(a: f64, c: f64, qref: f64, qmod: f64) -> f64 {
    if qmod < 0.0 {
        0.0
    } else {
        let u = c * (1.0 - qref / qmod);
        let value = (a * (1.0 - u.exp())).exp();
        -a * c * qref / (qmod * qmod) * u.exp() * value
    }
}

/// Per-atom Gaussian weights over its own reference systems (`gwvec` in
/// dftd4), already charge-scaled by [`zeta`] against the atom's real EEQ
/// charge.
struct AtomWeights {
    /// One weight per reference system of this atom's element.
    weights: Vec<f64>,
    /// `d(weight_k)/d(CN_i)` of this same atom's own coordination number.
    d_weights_dcn: Vec<f64>,
    /// `d(weight_k)/d(q_i)` of this same atom's own EEQ charge.
    d_weights_dq: Vec<f64>,
}

pub(crate) struct D4Model {
    coordination_numbers: Vec<f64>,
    charges: Vec<f64>,
    atomic_numbers: Vec<usize>,
}

impl D4Model {
    /// Builds the EEQ charges and D4 covalent coordination numbers for
    /// `molecule` once, so both can be reused by `atomic_c6` without
    /// resolving the charge-equilibration linear system twice.
    pub(crate) fn new(molecule: &Molecule) -> Result<Self> {
        let eeq = eeq_charges(molecule).context("D4 requires EEQ partial charges")?;
        let coordination_numbers = super::ncoord::coordination_numbers(molecule)?;
        let atomic_numbers = molecule
            .atom
            .iter()
            .map(|atom| atom.nproton as usize)
            .collect();
        Ok(Self {
            coordination_numbers,
            charges: eeq.charges,
            atomic_numbers,
        })
    }

    pub(crate) fn coordination_numbers(&self) -> &[f64] {
        &self.coordination_numbers
    }

    pub(crate) fn charges(&self) -> &[f64] {
        &self.charges
    }

    /// ATM uses neutral-reference C6 at each atom's molecular coordination
    /// number. Zeroing the molecular total charge would still leave nonzero
    /// EEQ atomic charges and would be a different model. Hold every q_i=0,
    /// retain dC6/dCN, and remove dC6/dq because this branch has no EEQ chain.
    /// See dftd4/src/dftd4/disp.f90, get_dispersion's three-body branch.
    pub(crate) fn neutral_atomic_c6_with_derivatives(
        &self,
        parameters: &D4ModelParameters,
    ) -> Result<AtomicC6> {
        let neutral = Self {
            coordination_numbers: self.coordination_numbers.clone(),
            charges: vec![0.0; self.charges.len()],
            atomic_numbers: self.atomic_numbers.clone(),
        };
        let mut result = neutral.atomic_c6_with_derivatives(parameters)?;
        result.dc6_dq.fill(0.0);
        Ok(result)
    }

    fn atom_weights(
        &self,
        atom: usize,
        model: &D4ModelParameters,
        references: &[super::reference::ElementReference],
    ) -> Result<AtomWeights> {
        let z = self.atomic_numbers[atom];
        let gi = super::element_data::hardness(z)? * model.gc;
        let zi = super::element_data::effective_charge(z)?;
        let cn = self.coordination_numbers[atom];
        let q = self.charges[atom];

        let mut norm = 0.0;
        let mut norm_dcn = 0.0;
        let mut raw = Vec::with_capacity(references.len());
        let mut raw_dcn = Vec::with_capacity(references.len());
        for reference in references {
            let mut gw = 0.0;
            let mut gw_dcn = 0.0;
            for gaussian in 1..=reference.gaussian_weight_multiplicity {
                let wf = gaussian as f64 * model.wf;
                let w = weight_cn(wf, cn, reference.cn);
                gw += w;
                gw_dcn += w * (-2.0 * wf * (cn - reference.cn));
            }
            raw.push(gw);
            raw_dcn.push(gw_dcn);
            norm += gw;
            norm_dcn += gw_dcn;
        }

        let eps_norm = f64::EPSILON.sqrt();
        let inverse_norm = if norm.abs() > eps_norm {
            1.0 / norm
        } else {
            0.0
        };

        let max_cn = references
            .iter()
            .map(|reference| reference.cn)
            .fold(f64::NEG_INFINITY, f64::max);

        let mut weights = Vec::with_capacity(references.len());
        let mut d_weights_dcn = Vec::with_capacity(references.len());
        let mut d_weights_dq = Vec::with_capacity(references.len());
        for ((reference, &raw_weight), &raw_weight_dcn) in
            references.iter().zip(raw.iter()).zip(raw_dcn.iter())
        {
            let mut gwk = raw_weight * inverse_norm;
            // `d(gwk)/dCN` via the quotient rule; zero in the degenerate
            // fallback branch below, matching D3's own `reference_weights`
            // treatment of its equivalent fallback.
            let mut gwk_dcn =
                raw_weight_dcn * inverse_norm - raw_weight * norm_dcn * inverse_norm * inverse_norm;
            if !gwk.is_finite() || norm == 0.0 {
                gwk = if (max_cn - reference.cn).abs() < 1.0e-12 {
                    1.0
                } else {
                    0.0
                };
                gwk_dcn = 0.0;
            }
            let qref = reference.charge + zi;
            let qmod = q + zi;
            let scale = zeta(model.ga, gi, qref, qmod);
            let scale_dq = zeta_derivative(model.ga, gi, qref, qmod);
            weights.push(gwk * scale);
            d_weights_dcn.push(gwk_dcn * scale);
            d_weights_dq.push(gwk * scale_dq);
        }
        Ok(AtomWeights {
            weights,
            d_weights_dcn,
            d_weights_dq,
        })
    }

    /// Atomic C6 coefficients for every atom pair, `nat x nat`, row-major.
    pub(crate) fn atomic_c6(&self, model: &D4ModelParameters) -> Result<Vec<f64>> {
        Ok(self.atomic_c6_with_derivatives(model)?.values)
    }

    /// Atomic C6 coefficients together with the derivatives the analytic
    /// gradient needs: `dc6_dcn[i*nat+j]` and `dc6_dq[i*nat+j]` are each
    /// `d(C6(i,j))/d(CN_i)` and `d(C6(i,j))/d(q_i)` respectively (the
    /// derivative with respect to the *first* index's coordination number
    /// or charge, mirroring `dft_d3::model::AtomicC6`'s own convention) --
    /// for `d/dCN_j` or `d/dq_j`, use the transposed entry, since `C6` is
    /// symmetric but its per-atom sensitivities are not.
    ///
    /// Each atom's alpha curve is a linear combination of its own reference
    /// curves (geometry-independent constants) weighted by [`AtomWeights`],
    /// so `curve_i` depends on `CN_i`/`q_i` only through those weights --
    /// never on atom `j`'s CN or charge. That locality is what makes the
    /// two derivative matrices below a simple substitution of `curve_i` by
    /// its own CN- or q-derivative in the same Casimir-Polder integral used
    /// for the value itself.
    pub(crate) fn atomic_c6_with_derivatives(&self, model: &D4ModelParameters) -> Result<AtomicC6> {
        let nat = self.atomic_numbers.len();
        let mut curves = Vec::with_capacity(nat);
        let mut curves_dcn = Vec::with_capacity(nat);
        let mut curves_dq = Vec::with_capacity(nat);
        for atom in 0..nat {
            let z = self.atomic_numbers[atom];
            let references = element_references(z, model.ga, model.gc)?;
            let weights = self.atom_weights(atom, model, &references)?;
            let mut curve = [0.0f64; 23];
            let mut curve_dcn = [0.0f64; 23];
            let mut curve_dq = [0.0f64; 23];
            for (index, reference) in references.iter().enumerate() {
                for frequency in 0..23 {
                    curve[frequency] += weights.weights[index] * reference.alpha[frequency];
                    curve_dcn[frequency] +=
                        weights.d_weights_dcn[index] * reference.alpha[frequency];
                    curve_dq[frequency] += weights.d_weights_dq[index] * reference.alpha[frequency];
                }
            }
            curves.push(curve);
            curves_dcn.push(curve_dcn);
            curves_dq.push(curve_dq);
        }

        const THREE_OVER_PI: f64 = 3.0 / std::f64::consts::PI;
        let mut values = vec![0.0f64; nat * nat];
        let mut dc6_dcn = vec![0.0f64; nat * nat];
        let mut dc6_dq = vec![0.0f64; nat * nat];
        for i in 0..nat {
            for j in 0..=i {
                let mut product = [0.0f64; 23];
                let mut product_dcn_i = [0.0f64; 23];
                let mut product_dq_i = [0.0f64; 23];
                let mut product_dcn_j = [0.0f64; 23];
                let mut product_dq_j = [0.0f64; 23];
                for frequency in 0..23 {
                    product[frequency] = curves[i][frequency] * curves[j][frequency];
                    product_dcn_i[frequency] = curves_dcn[i][frequency] * curves[j][frequency];
                    product_dq_i[frequency] = curves_dq[i][frequency] * curves[j][frequency];
                    product_dcn_j[frequency] = curves[i][frequency] * curves_dcn[j][frequency];
                    product_dq_j[frequency] = curves[i][frequency] * curves_dq[j][frequency];
                }
                let value = THREE_OVER_PI * trapzd(&product);
                values[i * nat + j] = value;
                values[j * nat + i] = value;
                dc6_dcn[i * nat + j] = THREE_OVER_PI * trapzd(&product_dcn_i);
                dc6_dcn[j * nat + i] = THREE_OVER_PI * trapzd(&product_dcn_j);
                dc6_dq[i * nat + j] = THREE_OVER_PI * trapzd(&product_dq_i);
                dc6_dq[j * nat + i] = THREE_OVER_PI * trapzd(&product_dq_j);
            }
        }
        Ok(AtomicC6 {
            values,
            dc6_dcn,
            dc6_dq,
        })
    }
}

/// Atomic C6 coefficients and their derivatives, `nat x nat` row-major.
///
/// See [`D4Model::atomic_c6_with_derivatives`] for the exact convention.
pub(crate) struct AtomicC6 {
    pub values: Vec<f64>,
    pub dc6_dcn: Vec<f64>,
    pub dc6_dq: Vec<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trapzd_reproduces_the_reference_free_atom_c6_of_hydrogen() {
        // H's own H2-reference-free ("bare atom") polarizability curve,
        // dotted with itself, should reproduce a C6(H,H) close to the
        // well-known free hydrogen atom van der Waals C6 (~6.5 Eh*a0^6,
        // the same order as the EEQ2019/TS free-atom table's C6 for H).
        let references = element_references(1, 3.0, 2.0).unwrap();
        let bare = &references[0].alpha;
        let mut product = [0.0f64; 23];
        for k in 0..23 {
            product[k] = bare[k] * bare[k];
        }
        let c6 = 3.0 / std::f64::consts::PI * trapzd(&product);
        assert!(
            c6 > 3.0 && c6 < 12.0,
            "bare-atom H C6 self-term was {c6}, expected a few Hartree*bohr^6"
        );
    }

    #[test]
    fn weight_cn_is_unity_at_the_reference_cn_and_decays_away_from_it() {
        assert!((weight_cn(6.0, 2.0, 2.0) - 1.0).abs() < 1.0e-12);
        assert!(weight_cn(6.0, 2.0, 2.0) > weight_cn(6.0, 5.0, 2.0));
    }

    #[test]
    fn zeta_is_well_defined_for_a_negative_charge_argument() {
        let value = zeta(3.0, 4.0, 0.0, -1.0);
        assert!((value - 3.0f64.exp()).abs() < 1.0e-12);
    }

    #[test]
    fn zeta_derivative_matches_finite_difference() {
        let h = 1.0e-6;
        for qmod in [-0.5, 0.05, 0.3, 1.2] {
            let a = 3.0;
            let c = 1.4;
            let qref = 0.2;
            let numeric = (zeta(a, c, qref, qmod + h) - zeta(a, c, qref, qmod - h)) / (2.0 * h);
            let analytic = zeta_derivative(a, c, qref, qmod);
            assert!(
                (analytic - numeric).abs() < 1.0e-6,
                "qmod={qmod} analytic={analytic} numeric={numeric}"
            );
        }
    }

    #[test]
    fn atomic_c6_derivatives_match_finite_difference_in_cn_and_charge() {
        let model_params = D4ModelParameters {
            ga: 3.0,
            gc: 2.0,
            wf: 6.0,
        };
        let atomic_numbers = vec![8usize, 1usize];
        let base_cn = vec![1.6, 0.8];
        let base_q = vec![-0.6, 0.3];

        let build = |cn: &[f64], q: &[f64]| D4Model {
            coordination_numbers: cn.to_vec(),
            charges: q.to_vec(),
            atomic_numbers: atomic_numbers.clone(),
        };

        let analytic = build(&base_cn, &base_q)
            .atomic_c6_with_derivatives(&model_params)
            .unwrap();

        let h = 1.0e-5;
        // d/dCN(atom 0) of C6(0,1), read off the derivative matrix's
        // "first index" convention.
        let mut cn_plus = base_cn.clone();
        cn_plus[0] += h;
        let mut cn_minus = base_cn.clone();
        cn_minus[0] -= h;
        let c6_plus = build(&cn_plus, &base_q).atomic_c6(&model_params).unwrap();
        let c6_minus = build(&cn_minus, &base_q).atomic_c6(&model_params).unwrap();
        let numeric_dcn = (c6_plus[1] - c6_minus[1]) / (2.0 * h);
        assert!(
            (analytic.dc6_dcn[1] - numeric_dcn).abs() < 1.0e-5,
            "dC6(0,1)/dCN(0): analytic={} numeric={numeric_dcn}",
            analytic.dc6_dcn[1]
        );

        // d/dq(atom 0) of C6(0,1).
        let mut q_plus = base_q.clone();
        q_plus[0] += h;
        let mut q_minus = base_q.clone();
        q_minus[0] -= h;
        let c6_plus = build(&base_cn, &q_plus).atomic_c6(&model_params).unwrap();
        let c6_minus = build(&base_cn, &q_minus).atomic_c6(&model_params).unwrap();
        let numeric_dq = (c6_plus[1] - c6_minus[1]) / (2.0 * h);
        assert!(
            (analytic.dc6_dq[1] - numeric_dq).abs() < 1.0e-5,
            "dC6(0,1)/dq(0): analytic={} numeric={numeric_dq}",
            analytic.dc6_dq[1]
        );
    }
}
