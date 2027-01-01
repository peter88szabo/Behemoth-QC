//! Becke-Johnson (rational) two-body damping for D4, identical in form to
//! D3's own BJ damping (`dft_d3::damping::rational`), differing only in
//! where `C6` and the `r4/r2`-derived scale come from. `r4/r2` is D3's own
//! table (`dft_d3::r4r2`), reused directly rather than duplicated: dftd4's
//! `data/r4r2.f90` documents it as literally the same PBE0/def2-QZVP table.

use anyhow::Result;

use super::parameters::D4Parameters;
use crate::dispersion::dft_d3::r4r2;

pub(crate) fn pair_energy(
    parameters: &D4Parameters,
    z_i: usize,
    z_j: usize,
    squared_distance: f64,
    c6: f64,
) -> Result<f64> {
    Ok(pair_energy_and_derivatives(parameters, z_i, z_j, squared_distance, c6)?.energy)
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct DampingKernel {
    /// Pair energy before any real-space cutoff switch is applied.
    pub energy: f64,
    /// Derivative of the pair energy with respect to squared distance.
    pub derivative_r2: f64,
    /// Derivative of the pair energy with respect to C6.
    pub derivative_c6: f64,
}

/// Same BJ (rational) kernel as [`pair_energy`], plus its first derivatives
/// -- structurally identical to `dft_d3::damping::rational`, since D4 uses
/// exactly the same two-body functional form, differing only in where `C6`
/// and the `r4/r2`-derived radius come from.
pub(crate) fn pair_energy_and_derivatives(
    parameters: &D4Parameters,
    z_i: usize,
    z_j: usize,
    squared_distance: f64,
    c6: f64,
) -> Result<DampingKernel> {
    let rr = 3.0 * r4r2(z_i)? * r4r2(z_j)?;
    let r0 = parameters.a1 * rr.sqrt() + parameters.a2;
    let r0_2 = r0 * r0;
    let r0_6 = r0_2 * r0_2 * r0_2;
    let r0_8 = r0_6 * r0_2;
    let u = squared_distance;
    let t6 = 1.0 / (u.powi(3) + r0_6);
    let t8 = 1.0 / (u.powi(4) + r0_8);
    let t6d = -3.0 * u * u * t6 * t6;
    let t8d = -4.0 * u.powi(3) * t8 * t8;
    let potential = parameters.s6 * t6 + parameters.s8 * rr * t8;
    let potential_d = parameters.s6 * t6d + parameters.s8 * rr * t8d;
    Ok(DampingKernel {
        energy: -c6 * potential,
        derivative_r2: -c6 * potential_d,
        derivative_c6: -potential,
    })
}

/// `3 r4r2(i) r4r2(j)`, i.e. the same `rrij` BJ needs for its own radius and
/// ATM needs for its own — kept as a small shared helper so the two damping
/// terms cannot silently diverge on this factor.
pub(crate) fn rrij(z_i: usize, z_j: usize) -> Result<f64> {
    Ok(3.0 * r4r2(z_i)? * r4r2(z_j)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pair_energy_is_negative_for_a_positive_c6() {
        let parameters = D4Parameters {
            s6: 1.0,
            s8: 1.2,
            s9: 1.0,
            a1: 0.4,
            a2: 5.0,
            alp: 16.0,
        };
        let energy = pair_energy(&parameters, 8, 1, 4.0, 5.0).unwrap();
        assert!(energy < 0.0);
    }

    #[test]
    fn analytic_derivatives_match_finite_difference() {
        let parameters = D4Parameters {
            s6: 1.0,
            s8: 1.2,
            s9: 1.0,
            a1: 0.4,
            a2: 5.0,
            alp: 16.0,
        };
        let u = 7.3_f64.powi(2);
        let c6 = 25.0;
        let h = 1.0e-5;
        let analytic = pair_energy_and_derivatives(&parameters, 8, 1, u, c6).unwrap();
        let numeric_r2 = (pair_energy(&parameters, 8, 1, u + h, c6).unwrap()
            - pair_energy(&parameters, 8, 1, u - h, c6).unwrap())
            / (2.0 * h);
        assert!((analytic.derivative_r2 - numeric_r2).abs() < 2.0e-9);
        let numeric_c6 = (pair_energy(&parameters, 8, 1, u, c6 + h).unwrap()
            - pair_energy(&parameters, 8, 1, u, c6 - h).unwrap())
            / (2.0 * h);
        assert!((analytic.derivative_c6 - numeric_c6).abs() < 2.0e-9);
    }
}
