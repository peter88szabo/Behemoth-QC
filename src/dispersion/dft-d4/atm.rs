//! Axilrod-Teller-Muto three-body dispersion for D4.
//!
//! Same general geometric formula as D3's own ATM term
//! (`dft_d3::atm::evaluate_atm`), but D4's pairwise cutoff radii `r0` come
//! from the same `a1`/`a2`/`r4r2` Becke-Johnson construction its own
//! two-body term uses (`damping::rrij`), not from D3's tabulated van der
//! Waals radii — the two models are not interchangeable here. Formulas
//! verbatim from `dftd4/src/dftd4/damping/atm.f90::get_atm_dispersion_energy`.

use anyhow::Result;

use super::damping::rrij;
use super::parameters::D4Parameters;

const THIRD: f64 = 1.0 / 3.0;

fn smooth_cutoff(distance: f64, cutoff: f64, width: f64) -> f64 {
    if width <= 0.0 || width >= cutoff {
        return 1.0;
    }
    let inner = cutoff - width;
    if distance <= inner {
        1.0
    } else if distance >= cutoff {
        0.0
    } else {
        let x = (cutoff - distance) / width;
        x.powi(3) * (10.0 + x * (-15.0 + 6.0 * x))
    }
}

fn triple_scale(i: usize, j: usize, k: usize) -> f64 {
    if i == j {
        if i == k {
            1.0 / 6.0
        } else {
            0.5
        }
    } else if i != k && j != k {
        1.0
    } else {
        0.5
    }
}

fn distance_squared(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

/// Three-body ATM energy for the whole molecule. `c6` is the `nat x nat`
/// row-major atomic C6 matrix from [`super::model::D4Model::atomic_c6`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn energy(
    atomic_numbers: &[usize],
    coordinates_bohr: &[[f64; 3]],
    c6: &[f64],
    parameters: &D4Parameters,
    cutoff_bohr: f64,
    smoothing_width_bohr: f64,
) -> Result<f64> {
    let nat = atomic_numbers.len();
    if nat < 3 || parameters.s9.abs() < f64::EPSILON {
        return Ok(0.0);
    }
    let cutoff_squared = cutoff_bohr * cutoff_bohr;
    let alpha_third = parameters.alp / 3.0;

    let mut total = 0.0;
    for i in 0..nat {
        for j in 0..=i {
            let c6ij = c6[j * nat + i];
            let r0ij =
                parameters.a1 * rrij(atomic_numbers[i], atomic_numbers[j])?.sqrt() + parameters.a2;
            let r2ij = distance_squared(coordinates_bohr[i], coordinates_bohr[j]);
            if r2ij > cutoff_squared || r2ij < f64::EPSILON {
                continue;
            }
            let rij = r2ij.sqrt();
            let sw_ij = smooth_cutoff(rij, cutoff_bohr, smoothing_width_bohr);

            for k in 0..=j {
                let c6ik = c6[k * nat + i];
                let c6jk = c6[k * nat + j];
                let c9 = -parameters.s9 * (c6ij * c6ik * c6jk).abs().sqrt();
                let r0ik = parameters.a1 * rrij(atomic_numbers[i], atomic_numbers[k])?.sqrt()
                    + parameters.a2;
                let r0jk = parameters.a1 * rrij(atomic_numbers[j], atomic_numbers[k])?.sqrt()
                    + parameters.a2;
                let r0 = r0ij * r0ik * r0jk;
                let triple = triple_scale(i, j, k);

                let r2ik = distance_squared(coordinates_bohr[i], coordinates_bohr[k]);
                if r2ik > cutoff_squared || r2ik < f64::EPSILON {
                    continue;
                }
                let rik = r2ik.sqrt();
                let sw_ik = smooth_cutoff(rik, cutoff_bohr, smoothing_width_bohr);

                let r2jk = distance_squared(coordinates_bohr[j], coordinates_bohr[k]);
                if r2jk > cutoff_squared || r2jk < f64::EPSILON {
                    continue;
                }
                let rjk = r2jk.sqrt();
                let sw_jk = smooth_cutoff(rjk, cutoff_bohr, smoothing_width_bohr);

                let sw = sw_ij * sw_ik * sw_jk;
                if sw <= 0.0 {
                    continue;
                }

                let r2 = r2ij * r2ik * r2jk;
                let r1 = r2.sqrt();
                let r3 = r2 * r1;
                let r5 = r3 * r2;

                let fdmp = 1.0 / (1.0 + 6.0 * (r0 / r1).powf(alpha_third));
                let ang =
                    0.375 * (r2ij + r2jk - r2ik) * (r2ij - r2jk + r2ik) * (-r2ij + r2jk + r2ik)
                        / r5
                        + 1.0 / r3;

                let d_e = ang * fdmp * c9 * triple * THIRD * sw;
                total -= 3.0 * d_e; // one contribution landed on each of i, j, k
            }
        }
    }
    Ok(total)
}

fn subtract(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Same real-space switch as [`smooth_cutoff`], plus its derivative with
/// respect to `distance` -- needed for the gradient, not for [`energy`].
fn smooth_cutoff_with_derivative(distance: f64, cutoff: f64, width: f64) -> (f64, f64) {
    if width <= 0.0 || width >= cutoff {
        return (1.0, 0.0);
    }
    let inner = cutoff - width;
    if distance <= inner {
        (1.0, 0.0)
    } else if distance >= cutoff {
        (0.0, 0.0)
    } else {
        let x = (cutoff - distance) / width;
        (
            x.powi(3) * (10.0 + x * (-15.0 + 6.0 * x)),
            -30.0 * x * x * (1.0 - x).powi(2) / width,
        )
    }
}

#[derive(Clone, Debug)]
pub(crate) struct AtmResult {
    pub energy: f64,
    pub gradient: Vec<[f64; 3]>,
    /// `d(three-body energy)/d(CN_i)`, one entry per atom.
    pub derivative_energy_cn: Vec<f64>,
    /// `d(three-body energy)/d(q_i)`, one entry per atom.
    pub derivative_energy_q: Vec<f64>,
}

/// Three-body ATM energy, analytic gradient, and the CN/charge chain-rule
/// weights the C6-mediated part of the overall D4 gradient needs.
///
/// Enumerates strictly distinct triples `i > j > k`, the same convention
/// [`dft_d3::atm::evaluate_atm`] uses (its `direct_pair_derivative` helper
/// is ported here verbatim, generalized to a second, parallel derivative
/// channel for the charge). [`energy`]'s own loop instead follows
/// dftd4's `get_atm_dispersion_energy` `i>=j>=k`-with-`triple_scale`
/// convention; a test below confirms the two loop structures agree on
/// several configurations (every degenerate index combination `energy`'s
/// loop visits is discarded by its own zero-squared-distance guard before
/// `triple_scale` would matter, so both enumerate exactly the same set of
/// physical triples).
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_atm(
    atomic_numbers: &[usize],
    coordinates_bohr: &[[f64; 3]],
    c6: &[f64],
    dc6_dcn: &[f64],
    dc6_dq: &[f64],
    parameters: &D4Parameters,
    cutoff_bohr: f64,
    smoothing_width_bohr: f64,
) -> Result<AtmResult> {
    let nat = atomic_numbers.len();
    let mut result = AtmResult {
        energy: 0.0,
        gradient: vec![[0.0; 3]; nat],
        derivative_energy_cn: vec![0.0; nat],
        derivative_energy_q: vec![0.0; nat],
    };
    if nat < 3 || parameters.s9.abs() < f64::EPSILON {
        return Ok(result);
    }

    let mut radii = vec![0.0; nat * nat];
    for i in 0..nat {
        for j in 0..nat {
            radii[i * nat + j] =
                parameters.a1 * rrij(atomic_numbers[i], atomic_numbers[j])?.sqrt() + parameters.a2;
        }
    }
    let cutoff2 = cutoff_bohr * cutoff_bohr;
    let alpha_third = parameters.alp / 3.0;

    for i in 2..nat {
        for j in 1..i {
            let vij = subtract(coordinates_bohr[j], coordinates_bohr[i]);
            let r2ij = dot(vij, vij);
            if r2ij > cutoff2 || r2ij < f64::EPSILON {
                continue;
            }
            let rij = r2ij.sqrt();
            let (swij, dswij) =
                smooth_cutoff_with_derivative(rij, cutoff_bohr, smoothing_width_bohr);
            let c6ij = c6[i * nat + j];

            for k in 0..j {
                let vik = subtract(coordinates_bohr[k], coordinates_bohr[i]);
                let vjk = subtract(coordinates_bohr[k], coordinates_bohr[j]);
                let r2ik = dot(vik, vik);
                let r2jk = dot(vjk, vjk);
                if r2ik > cutoff2 || r2jk > cutoff2 || r2ik < f64::EPSILON || r2jk < f64::EPSILON {
                    continue;
                }
                let c6ik = c6[i * nat + k];
                let c6jk = c6[j * nat + k];
                if c6ij.abs() < f64::EPSILON
                    || c6ik.abs() < f64::EPSILON
                    || c6jk.abs() < f64::EPSILON
                {
                    continue;
                }

                let rik = r2ik.sqrt();
                let rjk = r2jk.sqrt();
                let (swik, dswik) =
                    smooth_cutoff_with_derivative(rik, cutoff_bohr, smoothing_width_bohr);
                let (swjk, dswjk) =
                    smooth_cutoff_with_derivative(rjk, cutoff_bohr, smoothing_width_bohr);
                let switch = swij * swik * swjk;

                let c9 = -parameters.s9 * (c6ij * c6ik * c6jk).abs().sqrt();
                let r0 = radii[i * nat + j] * radii[i * nat + k] * radii[j * nat + k];
                let r2_product = r2ij * r2ik * r2jk;
                let r1_product = r2_product.sqrt();
                let r3_product = r2_product * r1_product;
                let r5_product = r3_product * r2_product;
                let ratio = (r0 / r1_product).powf(alpha_third);
                let damping = 1.0 / (1.0 + 6.0 * ratio);
                let angular =
                    0.375 * (r2ij + r2jk - r2ik) * (r2ij - r2jk + r2ik) * (-r2ij + r2jk + r2ik)
                        / r5_product
                        + 1.0 / r3_product;
                let angular_damped = angular * damping;
                let raw = angular_damped * c9;
                let triple_energy = raw * switch;
                let energy = -triple_energy;
                result.energy += energy;

                let derivative_damping = -2.0 * parameters.alp * ratio * damping * damping;
                let d_gij = direct_pair_derivative(
                    r2ij,
                    r2jk,
                    r2ik,
                    r5_product,
                    vij,
                    switch,
                    c9,
                    damping,
                    angular,
                    derivative_damping,
                    raw,
                    dswij,
                    rij,
                    swik * swjk,
                );
                let d_gik = direct_pair_derivative(
                    r2ik,
                    r2jk,
                    r2ij,
                    r5_product,
                    vik,
                    switch,
                    c9,
                    damping,
                    angular,
                    derivative_damping,
                    raw,
                    dswik,
                    rik,
                    swij * swjk,
                );
                let d_gjk = direct_pair_derivative(
                    r2jk,
                    r2ik,
                    r2ij,
                    r5_product,
                    vjk,
                    switch,
                    c9,
                    damping,
                    angular,
                    derivative_damping,
                    raw,
                    dswjk,
                    rjk,
                    swij * swik,
                );
                for axis in 0..3 {
                    result.gradient[i][axis] -= d_gij[axis] + d_gik[axis];
                    result.gradient[j][axis] += d_gij[axis] - d_gjk[axis];
                    result.gradient[k][axis] += d_gik[axis] + d_gjk[axis];
                }

                result.derivative_energy_cn[i] -= 0.5
                    * triple_energy
                    * (dc6_dcn[i * nat + j] / c6ij + dc6_dcn[i * nat + k] / c6ik);
                result.derivative_energy_cn[j] -= 0.5
                    * triple_energy
                    * (dc6_dcn[j * nat + i] / c6ij + dc6_dcn[j * nat + k] / c6jk);
                result.derivative_energy_cn[k] -= 0.5
                    * triple_energy
                    * (dc6_dcn[k * nat + i] / c6ik + dc6_dcn[k * nat + j] / c6jk);

                result.derivative_energy_q[i] -=
                    0.5 * triple_energy * (dc6_dq[i * nat + j] / c6ij + dc6_dq[i * nat + k] / c6ik);
                result.derivative_energy_q[j] -=
                    0.5 * triple_energy * (dc6_dq[j * nat + i] / c6ij + dc6_dq[j * nat + k] / c6jk);
                result.derivative_energy_q[k] -=
                    0.5 * triple_energy * (dc6_dq[k * nat + i] / c6ik + dc6_dq[k * nat + j] / c6jk);
            }
        }
    }

    Ok(result)
}

#[allow(clippy::too_many_arguments)]
fn direct_pair_derivative(
    own_r2: f64,
    other_r2_a: f64,
    other_r2_b: f64,
    r5_product: f64,
    vector: [f64; 3],
    switch: f64,
    c9: f64,
    damping: f64,
    angular: f64,
    derivative_damping: f64,
    raw_energy: f64,
    derivative_switch_r: f64,
    distance: f64,
    other_switches: f64,
) -> [f64; 3] {
    let derivative_angular = -0.375
        * (own_r2.powi(3)
            + own_r2.powi(2) * (other_r2_a + other_r2_b)
            + own_r2
                * (3.0 * other_r2_a.powi(2)
                    + 2.0 * other_r2_a * other_r2_b
                    + 3.0 * other_r2_b.powi(2))
            - 5.0 * (other_r2_a - other_r2_b).powi(2) * (other_r2_a + other_r2_b))
        / r5_product;
    let radial_coefficient =
        switch * c9 * (-derivative_angular * damping + angular * derivative_damping) / own_r2
            - raw_energy * derivative_switch_r / distance * other_switches;
    [
        radial_coefficient * vector[0],
        radial_coefficient * vector[1],
        radial_coefficient * vector[2],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn three_body_energy_vanishes_below_three_atoms() {
        let parameters = D4Parameters {
            s6: 1.0,
            s8: 1.0,
            s9: 1.0,
            a1: 0.4,
            a2: 5.0,
            alp: 16.0,
        };
        let e = energy(
            &[8, 1],
            &[[0.0; 3], [1.0, 0.0, 0.0]],
            &[0.0; 4],
            &parameters,
            40.0,
            0.0,
        )
        .unwrap();
        assert_eq!(e, 0.0);
    }

    #[test]
    fn three_body_energy_vanishes_when_s9_is_zero() {
        let parameters = D4Parameters {
            s6: 1.0,
            s8: 1.0,
            s9: 0.0,
            a1: 0.4,
            a2: 5.0,
            alp: 16.0,
        };
        let coords = [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 1.5, 0.0]];
        let c6 = vec![1.0; 9];
        let e = energy(&[8, 8, 8], &coords, &c6, &parameters, 40.0, 0.0).unwrap();
        assert_eq!(e, 0.0);
    }

    #[test]
    fn a_symmetric_equilateral_triple_gives_a_nonzero_finite_energy() {
        let parameters = D4Parameters {
            s6: 1.0,
            s8: 1.0,
            s9: 1.0,
            a1: 0.4,
            a2: 5.0,
            alp: 16.0,
        };
        let coords = [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [1.5, 2.598, 0.0]];
        let c6 = vec![10.0; 9];
        let e = energy(&[6, 6, 6], &coords, &c6, &parameters, 40.0, 0.0).unwrap();
        assert!(e.is_finite() && e != 0.0);
    }

    fn asymmetric_five_atom_configuration() -> (Vec<usize>, Vec<[f64; 3]>, Vec<f64>) {
        let atomic_numbers = vec![6usize, 8, 1, 7, 6];
        let coordinates = vec![
            [0.0, 0.0, 0.0],
            [2.6, 0.3, -0.4],
            [-1.1, 1.8, 0.2],
            [0.7, -2.0, 1.5],
            [-2.3, -0.6, -1.7],
        ];
        let nat = atomic_numbers.len();
        // An arbitrary but symmetric, positive C6 matrix (not required to
        // come from the real D4 model for these structural checks) -- real
        // D4 C6 matrices are always symmetric, and both `energy` and
        // `evaluate_atm` index pairs differently (`c6[j*nat+i]` vs.
        // `c6[i*nat+j]`), so an asymmetric fixture would make them disagree
        // for a reason that has nothing to do with either implementation.
        let mut c6 = vec![0.0; nat * nat];
        for i in 0..nat {
            for j in 0..=i {
                let value = 5.0 + i as f64 + 2.0 * j as f64 + ((i * 7 + j * 3) % 5) as f64;
                c6[i * nat + j] = value;
                c6[j * nat + i] = value;
            }
        }
        (atomic_numbers, coordinates, c6)
    }

    #[test]
    fn evaluate_atm_energy_matches_the_triple_scale_based_energy_function() {
        // `energy()` and `evaluate_atm()` enumerate atom triples with
        // structurally different loops (see `evaluate_atm`'s doc comment);
        // this cross-checks that they nonetheless agree, on a genuinely
        // asymmetric configuration where any indexing slip would show up.
        let (atomic_numbers, coordinates, c6) = asymmetric_five_atom_configuration();
        let nat = atomic_numbers.len();
        let parameters = D4Parameters {
            s6: 1.0,
            s8: 1.2,
            s9: 1.0,
            a1: 0.4,
            a2: 5.0,
            alp: 16.0,
        };
        let zero = vec![0.0; nat * nat];

        let old = energy(&atomic_numbers, &coordinates, &c6, &parameters, 40.0, 0.0).unwrap();
        let new = evaluate_atm(
            &atomic_numbers,
            &coordinates,
            &c6,
            &zero,
            &zero,
            &parameters,
            40.0,
            0.0,
        )
        .unwrap();
        assert!(
            (old - new.energy).abs() < 1.0e-12,
            "old={old} new={}",
            new.energy
        );
    }

    #[test]
    fn evaluate_atm_gradient_matches_finite_difference_at_fixed_c6() {
        let (atomic_numbers, coordinates, c6) = asymmetric_five_atom_configuration();
        let nat = atomic_numbers.len();
        let parameters = D4Parameters {
            s6: 1.0,
            s8: 1.2,
            s9: 1.0,
            a1: 0.4,
            a2: 5.0,
            alp: 16.0,
        };
        let zero = vec![0.0; nat * nat];

        let analytic = evaluate_atm(
            &atomic_numbers,
            &coordinates,
            &c6,
            &zero,
            &zero,
            &parameters,
            40.0,
            0.0,
        )
        .unwrap();

        let energy_at = |coords: &[[f64; 3]]| -> f64 {
            evaluate_atm(
                &atomic_numbers,
                coords,
                &c6,
                &zero,
                &zero,
                &parameters,
                40.0,
                0.0,
            )
            .unwrap()
            .energy
        };

        let h = 2.0e-5;
        for atom in 0..nat {
            for axis in 0..3 {
                let mut plus = coordinates.clone();
                let mut minus = coordinates.clone();
                plus[atom][axis] += h;
                minus[atom][axis] -= h;
                let numeric = (energy_at(&plus) - energy_at(&minus)) / (2.0 * h);
                assert!(
                    (analytic.gradient[atom][axis] - numeric).abs() < 2.0e-7,
                    "atom={atom} axis={axis} analytic={} numeric={numeric}",
                    analytic.gradient[atom][axis]
                );
            }
        }
    }
}
