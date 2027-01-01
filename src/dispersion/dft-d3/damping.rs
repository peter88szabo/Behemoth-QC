//! D3 two-body damping kernels and first derivatives.

use anyhow::Result;

use super::data::{r4r2, vdw_radius};
use super::parameters::{D3Damping, D3Parameters};

#[derive(Clone, Copy, Debug)]
pub(crate) struct DampingKernel {
    /// Pair energy before a real-space cutoff switch is applied.
    pub energy: f64,
    /// Derivative of the pair energy with respect to squared distance.
    pub derivative_r2: f64,
    /// Derivative of the pair energy with respect to C6.
    pub derivative_c6: f64,
}

pub(crate) fn evaluate(
    parameters: &D3Parameters,
    z_i: usize,
    z_j: usize,
    squared_distance: f64,
    c6: f64,
) -> Result<DampingKernel> {
    let rr = 3.0 * r4r2(z_i)? * r4r2(z_j)?;
    Ok(match parameters.damping {
        D3Damping::Rational | D3Damping::ModifiedRational => {
            rational(parameters, squared_distance, c6, rr)
        }
        D3Damping::Zero => zero(parameters, z_i, z_j, squared_distance, c6, rr)?,
        D3Damping::ModifiedZero => modified_zero(parameters, z_i, z_j, squared_distance, c6, rr)?,
        D3Damping::OptimizedPower => optimized_power(parameters, squared_distance, c6, rr),
        D3Damping::Cso => cso(parameters, squared_distance, c6, rr),
        D3Damping::Z => z_damping(parameters, z_i, z_j, squared_distance, c6, rr),
    })
}

fn rational(p: &D3Parameters, u: f64, c6: f64, rr: f64) -> DampingKernel {
    let r0 = p.a1 * rr.sqrt() + p.a2;
    let r02 = r0 * r0;
    let r06 = r02 * r02 * r02;
    let r08 = r06 * r02;
    let t6 = 1.0 / (u.powi(3) + r06);
    let t8 = 1.0 / (u.powi(4) + r08);
    let t6d = -3.0 * u * u * t6 * t6;
    let t8d = -4.0 * u.powi(3) * t8 * t8;
    let potential = p.s6 * t6 + p.s8 * rr * t8;
    let potential_d = p.s6 * t6d + p.s8 * rr * t8d;
    DampingKernel {
        energy: -c6 * potential,
        derivative_r2: -c6 * potential_d,
        derivative_c6: -potential,
    }
}

fn zero(
    p: &D3Parameters,
    z_i: usize,
    z_j: usize,
    u: f64,
    c6: f64,
    rr: f64,
) -> Result<DampingKernel> {
    let r = u.sqrt();
    let r0 = vdw_radius(z_i, z_j)?;
    let alp6 = p.alp;
    let alp8 = p.alp + 2.0;
    let t6 = (p.rs6 * r0 / r).powf(alp6);
    let t8 = (p.rs8 * r0 / r).powf(alp8);
    let f6 = 1.0 / (1.0 + 6.0 * t6);
    let f8 = 1.0 / (1.0 + 6.0 * t8);
    let f6d = 3.0 * alp6 * t6 * f6 * f6 / u;
    let f8d = 3.0 * alp8 * t8 * f8 * f8 / u;
    let c6_term = f6 / u.powi(3);
    let c8_term = f8 / u.powi(4);
    let c6_term_d = f6d / u.powi(3) - 3.0 * f6 / u.powi(4);
    let c8_term_d = f8d / u.powi(4) - 4.0 * f8 / u.powi(5);
    let potential = p.s6 * c6_term + p.s8 * rr * c8_term;
    let potential_d = p.s6 * c6_term_d + p.s8 * rr * c8_term_d;
    Ok(DampingKernel {
        energy: -c6 * potential,
        derivative_r2: -c6 * potential_d,
        derivative_c6: -potential,
    })
}

fn modified_zero(
    p: &D3Parameters,
    z_i: usize,
    z_j: usize,
    u: f64,
    c6: f64,
    rr: f64,
) -> Result<DampingKernel> {
    let r = u.sqrt();
    let r0 = vdw_radius(z_i, z_j)?;
    let alp6 = p.alp;
    let alp8 = p.alp + 2.0;
    let w6 = r / (p.rs6 * r0) + p.bet * r0;
    let w8 = r / (p.rs8 * r0) + p.bet * r0;
    let t6 = w6.powf(-alp6);
    let t8 = w8.powf(-alp8);
    let t6d = -alp6 * w6.powf(-alp6 - 1.0) / (2.0 * p.rs6 * r0 * r);
    let t8d = -alp8 * w8.powf(-alp8 - 1.0) / (2.0 * p.rs8 * r0 * r);
    let f6 = 1.0 / (1.0 + 6.0 * t6);
    let f8 = 1.0 / (1.0 + 6.0 * t8);
    let f6d = -6.0 * t6d * f6 * f6;
    let f8d = -6.0 * t8d * f8 * f8;
    let c6_term = f6 / u.powi(3);
    let c8_term = f8 / u.powi(4);
    let c6_term_d = f6d / u.powi(3) - 3.0 * f6 / u.powi(4);
    let c8_term_d = f8d / u.powi(4) - 4.0 * f8 / u.powi(5);
    let potential = p.s6 * c6_term + p.s8 * rr * c8_term;
    let potential_d = p.s6 * c6_term_d + p.s8 * rr * c8_term_d;
    Ok(DampingKernel {
        energy: -c6 * potential,
        derivative_r2: -c6 * potential_d,
        derivative_c6: -potential,
    })
}

fn optimized_power(p: &D3Parameters, u: f64, c6: f64, rr: f64) -> DampingKernel {
    let r0 = p.a1 * rr.sqrt() + p.a2;
    let q = 0.5 * p.bet;
    let d6_extra = r0.powf(p.bet + 6.0) * u.powf(-q);
    let d8_extra = r0.powf(p.bet + 8.0) * u.powf(-q);
    let d6 = u.powi(3) + d6_extra;
    let d8 = u.powi(4) + d8_extra;
    let d6d = 3.0 * u * u - q * d6_extra / u;
    let d8d = 4.0 * u.powi(3) - q * d8_extra / u;
    let t6 = 1.0 / d6;
    let t8 = 1.0 / d8;
    let t6d = -d6d * t6 * t6;
    let t8d = -d8d * t8 * t8;
    let potential = p.s6 * t6 + p.s8 * rr * t8;
    let potential_d = p.s6 * t6d + p.s8 * rr * t8d;
    DampingKernel {
        energy: -c6 * potential,
        derivative_r2: -c6 * potential_d,
        derivative_c6: -potential,
    }
}

fn cso(p: &D3Parameters, u: f64, c6: f64, rr: f64) -> DampingKernel {
    let r = u.sqrt();
    let r0 = rr.sqrt();
    let damping_radius = p.rs6 * r0 + p.rs8;
    let t6 = 1.0 / (u.powi(3) + damping_radius.powi(6));
    let t6d = -3.0 * u * u * t6 * t6;
    let sigmoid = 1.0 / (1.0 + (r - p.a2 * r0).exp());
    let sigmoid_r = -sigmoid * (1.0 - sigmoid);
    let scale = p.s6 + p.a1 * sigmoid;
    let scale_u = p.a1 * sigmoid_r / (2.0 * r);
    let potential = scale * t6;
    let potential_d = scale_u * t6 + scale * t6d;
    DampingKernel {
        energy: -c6 * potential,
        derivative_r2: -c6 * potential_d,
        derivative_c6: -potential,
    }
}

fn z_damping(p: &D3Parameters, z_i: usize, z_j: usize, u: f64, c6: f64, rr: f64) -> DampingKernel {
    let r0 = p.a1 / (z_i + z_j) as f64;
    let b8 = r0 * rr;
    let t6 = 1.0 / (u.powi(3) + r0 * c6);
    let t8 = 1.0 / (u.powi(4) + b8 * c6);
    let t6u = -3.0 * u * u * t6 * t6;
    let t8u = -4.0 * u.powi(3) * t8 * t8;
    let t6c = -r0 * t6 * t6;
    let t8c = -b8 * t8 * t8;
    let potential = p.s6 * t6 + p.s8 * rr * t8;
    let potential_u = p.s6 * t6u + p.s8 * rr * t8u;
    let potential_c = p.s6 * t6c + p.s8 * rr * t8c;
    DampingKernel {
        energy: -c6 * potential,
        derivative_r2: -c6 * potential_u,
        derivative_c6: -potential - c6 * potential_c,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dispersion::dft_d3::parameters::parameters_for;

    #[test]
    fn analytic_r2_derivative_matches_finite_difference() {
        for damping in [
            D3Damping::Rational,
            D3Damping::Zero,
            D3Damping::ModifiedZero,
            D3Damping::OptimizedPower,
        ] {
            let Ok(p) = parameters_for("pbe", damping, false) else {
                continue;
            };
            let u = 7.3_f64.powi(2);
            let h = 1.0e-5;
            let analytic = evaluate(&p, 6, 8, u, 25.0).unwrap().derivative_r2;
            let numeric = (evaluate(&p, 6, 8, u + h, 25.0).unwrap().energy
                - evaluate(&p, 6, 8, u - h, 25.0).unwrap().energy)
                / (2.0 * h);
            assert!((analytic - numeric).abs() < 2.0e-9, "{damping:?}");
        }
    }
}
