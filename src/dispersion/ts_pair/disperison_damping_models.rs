use anyhow::{bail, Result};

use crate::numeric::erf::erf;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TsDampingKind {
    Undamped,
    Fermi,
    FermiSquared,
    Erf,
    OneMinusExp,
    Overlap,
    Custom,
    D3Bj,
}

impl TsDampingKind {
    pub fn from_label(label: &str) -> Result<Self> {
        match label.trim().to_ascii_lowercase().as_str() {
            "none" | "undamped" => Ok(Self::Undamped),
            "fermi" => Ok(Self::Fermi),
            "fermi2" | "fermi_squared" | "fermi-squared" | "fermi^2" => Ok(Self::FermiSquared),
            "erf" => Ok(Self::Erf),
            "1mexp" | "one_minus_exp" | "one-minus-exp" => Ok(Self::OneMinusExp),
            "overlap" => Ok(Self::Overlap),
            "custom" => Ok(Self::Custom),
            "d3bj" | "d3-bj" | "bj" | "rational" => Ok(Self::D3Bj),
            _ => bail!("unsupported TS dispersion damping model: {label}"),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TsDampingParameters {
    pub kind: TsDampingKind,
    pub s_r: f64,
    pub d: f64,
    pub s6: f64,
}

impl TsDampingParameters {
    pub fn new(kind: TsDampingKind, s_r: f64, d: f64) -> Self {
        Self {
            kind,
            s_r,
            d,
            s6: 1.0,
        }
    }

    pub fn from_label(label: &str, s_r: f64, d: f64) -> Result<Self> {
        Ok(Self::new(TsDampingKind::from_label(label)?, s_r, d))
    }

    pub fn with_s6(mut self, s6: f64) -> Self {
        self.s6 = s6;
        self
    }
}

impl Default for TsDampingParameters {
    fn default() -> Self {
        Self {
            kind: TsDampingKind::Fermi,
            s_r: 1.0,
            d: 20.0,
            s6: 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TsPairDampingInput {
    pub r_bohr: f64,
    pub r_vdw_ij_bohr: f64,
    pub c6_ij: f64,
    pub overlap_ij: Option<f64>,
    pub custom_ij: Option<f64>,
}

pub fn damping_factor(params: &TsDampingParameters, input: TsPairDampingInput) -> Result<f64> {
    Ok(damping_factor_and_derivative(params, input)?.0)
}

pub fn damping_factor_and_derivative(
    params: &TsDampingParameters,
    input: TsPairDampingInput,
) -> Result<(f64, f64)> {
    if input.r_bohr <= 0.0 {
        return Ok((0.0, 0.0));
    }

    let r = input.r_bohr;
    let sigma = params.s_r * input.r_vdw_ij_bohr;
    let out = match params.kind {
        TsDampingKind::Undamped => (1.0, 0.0),
        TsDampingKind::Fermi => damping_fermi_with_derivative(r, sigma, params.d),
        TsDampingKind::FermiSquared => {
            let (g, dg) = damping_fermi_with_derivative(r, sigma, params.d);
            (g * g, 2.0 * g * dg)
        }
        TsDampingKind::Erf => damping_erf_with_derivative(r, sigma, params.d),
        TsDampingKind::OneMinusExp => damping_one_minus_exp_with_derivative(r, sigma, params.d),
        TsDampingKind::Overlap => {
            let overlap = input.overlap_ij.ok_or_else(|| {
                anyhow::anyhow!("overlap damping requires atom-pair overlap values")
            })?;
            damping_overlap_with_derivative(r, overlap, input.c6_ij, params.s_r, params.d)
        }
        TsDampingKind::Custom => {
            let f = input.custom_ij.ok_or_else(|| {
                anyhow::anyhow!("custom damping requires a custom atom-pair damping matrix")
            })?;
            (f, 0.0)
        }
        TsDampingKind::D3Bj => damping_d3_bj_r6_with_derivative(
            input.r_bohr,
            input.r_vdw_ij_bohr,
            params.s_r,
            params.d,
        ),
    };

    Ok(out)
}

pub fn damping_fermi(r: f64, sigma: f64, a: f64) -> f64 {
    damping_fermi_with_derivative(r, sigma, a).0
}

pub fn damping_fermi_with_derivative(r: f64, sigma: f64, a: f64) -> (f64, f64) {
    if sigma <= 0.0 {
        return (0.0, 0.0);
    }
    let f = 1.0 / (1.0 + (-a * (r / sigma - 1.0)).exp());
    let df = (a / sigma) * f * (1.0 - f);
    (f, df)
}

pub fn damping_erf(r: f64, sigma: f64, a: f64) -> f64 {
    damping_erf_with_derivative(r, sigma, a).0
}

pub fn damping_erf_with_derivative(r: f64, sigma: f64, a: f64) -> (f64, f64) {
    if sigma <= 0.0 || r <= 0.0 {
        return (0.0, 0.0);
    }
    let u = (r / sigma).powf(a);
    let f = erf(u);
    let du = a * u / r;
    let df = std::f64::consts::FRAC_2_SQRT_PI * (-u * u).exp() * du;
    (f, df)
}

pub fn damping_one_minus_exp(r: f64, sigma: f64, a: f64) -> f64 {
    damping_one_minus_exp_with_derivative(r, sigma, a).0
}

pub fn damping_one_minus_exp_with_derivative(r: f64, sigma: f64, a: f64) -> (f64, f64) {
    if sigma <= 0.0 || r <= 0.0 {
        return (0.0, 0.0);
    }
    let u = (r / sigma).powf(a);
    let exp_neg_u = (-u).exp();
    let f = 1.0 - exp_neg_u;
    let df = exp_neg_u * a * u / r;
    (f, df)
}

pub fn damping_d3_bj_r6(r: f64, r_vdw_ij: f64, a1: f64, a2: f64) -> f64 {
    damping_d3_bj_r6_with_derivative(r, r_vdw_ij, a1, a2).0
}

pub fn damping_d3_bj_r6_with_derivative(r: f64, r_vdw_ij: f64, a1: f64, a2: f64) -> (f64, f64) {
    let r0 = a1 * r_vdw_ij + a2;
    if r <= 0.0 || r0 <= 0.0 {
        return (0.0, 0.0);
    }
    let r6 = r.powi(6);
    let r0_6 = r0.powi(6);
    let denom = r6 + r0_6;
    let f = r6 / denom;
    let df = 6.0 * r.powi(5) * r0_6 / (denom * denom);
    (f, df)
}

pub fn damping_overlap(r: f64, overlap: f64, c6: f64, beta: f64, a: f64) -> f64 {
    damping_overlap_with_derivative(r, overlap, c6, beta, a).0
}

pub fn damping_overlap_with_derivative(
    r: f64,
    overlap: f64,
    c6: f64,
    beta: f64,
    a: f64,
) -> (f64, f64) {
    if r <= 0.0 || c6 == 0.0 {
        return (0.0, 0.0);
    }
    let erff = erf(r / 6.0);
    let denom = erff.powi(6) * c6 / r.powi(6);
    if denom == 0.0 || erff == 0.0 {
        return (0.0, 0.0);
    }
    let qene = -overlap / denom;
    let f = 1.0 - terf(qene, beta, a);
    let derff = (1.0 / (3.0 * std::f64::consts::PI.sqrt())) * (-(r * r) / 36.0).exp();
    let dq = qene * (6.0 / r - 6.0 * derff / erff);
    let dterf = a * ((-(a * (qene + beta)).powi(2)).exp() + (-(a * (qene - beta)).powi(2)).exp())
        / std::f64::consts::PI.sqrt();
    let df = -dterf * dq;
    (f, df)
}

pub fn terf(x: f64, x0: f64, a: f64) -> f64 {
    0.5 * (erf(a * (x + x0)) + erf(a * (x - x0)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fermi_is_half_at_sigma() {
        assert!((damping_fermi(2.0, 2.0, 20.0) - 0.5).abs() < 1.0e-14);
    }

    #[test]
    fn d3_bj_r6_matches_rational_form() {
        let f = damping_d3_bj_r6(2.0, 3.0, 0.4, 0.8);
        let r6 = 2.0f64.powi(6);
        let r0: f64 = 0.4 * 3.0 + 0.8;
        assert!((f - r6 / (r6 + r0.powi(6))).abs() < 1.0e-14);
    }

    #[test]
    fn labels_match_mbd_names() -> Result<()> {
        assert_eq!(TsDampingKind::from_label("fermi")?, TsDampingKind::Fermi);
        assert_eq!(
            TsDampingKind::from_label("fermi2")?,
            TsDampingKind::FermiSquared
        );
        assert_eq!(
            TsDampingKind::from_label("1mexp")?,
            TsDampingKind::OneMinusExp
        );
        assert_eq!(
            TsDampingKind::from_label("overlap")?,
            TsDampingKind::Overlap
        );
        Ok(())
    }
}
