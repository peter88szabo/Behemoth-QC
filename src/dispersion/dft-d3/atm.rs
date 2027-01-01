//! Axilrod--Teller--Muto three-body contribution used by D3.

use anyhow::{bail, Result};
use rayon::prelude::*;

use super::data::vdw_radius;
use super::model::{dot, subtract};

const MAX_RAYON_PARTITIONS: usize = 64;

#[derive(Clone, Debug)]
pub(crate) struct AtmResult {
    pub energy: f64,
    pub atomic_energies: Vec<f64>,
    pub gradient: Vec<[f64; 3]>,
    pub derivative_energy_cn: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_atm(
    atomic_numbers: &[usize],
    coordinates_bohr: &[[f64; 3]],
    c6: &[f64],
    derivative_c6_cn: &[f64],
    s9: f64,
    alpha: f64,
    cutoff_bohr: f64,
    smoothing_width_bohr: f64,
) -> Result<AtmResult> {
    let nat = atomic_numbers.len();
    if coordinates_bohr.len() != nat || c6.len() != nat * nat || derivative_c6_cn.len() != nat * nat
    {
        bail!("D3 ATM dimensions do not match the molecule");
    }
    if nat < 3 || s9.abs() < f64::EPSILON {
        return Ok(AtmResult {
            energy: 0.0,
            atomic_energies: vec![0.0; nat],
            gradient: vec![[0.0; 3]; nat],
            derivative_energy_cn: vec![0.0; nat],
        });
    }

    let mut radii = vec![0.0; nat * nat];
    for i in 0..nat {
        for j in 0..nat {
            radii[i * nat + j] = (4.0 / 3.0) * vdw_radius(atomic_numbers[i], atomic_numbers[j])?;
        }
    }
    let partitions = nat.min(MAX_RAYON_PARTITIONS).max(1);
    let partial = (0..partitions)
        .into_par_iter()
        .map(|partition| {
            let mut accumulation = AtmResult {
                energy: 0.0,
                atomic_energies: vec![0.0; nat],
                gradient: vec![[0.0; 3]; nat],
                derivative_energy_cn: vec![0.0; nat],
            };
            let cutoff2 = cutoff_bohr * cutoff_bohr;
            let alpha_third = alpha / 3.0;
            let mut i = 2 + partition;
            while i < nat {
                for j in 1..i {
                    let vij = subtract(coordinates_bohr[j], coordinates_bohr[i]);
                    let r2ij = dot(vij, vij);
                    if r2ij > cutoff2 || r2ij < f64::EPSILON {
                        continue;
                    }
                    let rij = r2ij.sqrt();
                    let (swij, dswij) = smooth_cutoff(rij, cutoff_bohr, smoothing_width_bohr);
                    let c6ij = c6[i * nat + j];
                    for k in 0..j {
                        let vik = subtract(coordinates_bohr[k], coordinates_bohr[i]);
                        let vjk = subtract(coordinates_bohr[k], coordinates_bohr[j]);
                        let r2ik = dot(vik, vik);
                        let r2jk = dot(vjk, vjk);
                        if r2ik > cutoff2
                            || r2jk > cutoff2
                            || r2ik < f64::EPSILON
                            || r2jk < f64::EPSILON
                        {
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
                        let (swik, dswik) = smooth_cutoff(rik, cutoff_bohr, smoothing_width_bohr);
                        let (swjk, dswjk) = smooth_cutoff(rjk, cutoff_bohr, smoothing_width_bohr);
                        let switch = swij * swik * swjk;

                        let c9 = -s9 * (c6ij * c6ik * c6jk).abs().sqrt();
                        let r0 = radii[i * nat + j] * radii[i * nat + k] * radii[j * nat + k];
                        let r2_product = r2ij * r2ik * r2jk;
                        let r1_product = r2_product.sqrt();
                        let r3_product = r2_product * r1_product;
                        let r5_product = r3_product * r2_product;
                        let ratio = (r0 / r1_product).powf(alpha_third);
                        let damping = 1.0 / (1.0 + 6.0 * ratio);
                        let angular = 0.375
                            * (r2ij + r2jk - r2ik)
                            * (r2ij - r2jk + r2ik)
                            * (-r2ij + r2jk + r2ik)
                            / r5_product
                            + 1.0 / r3_product;
                        let angular_damped = angular * damping;
                        let raw = angular_damped * c9;
                        let triple_energy = raw * switch;
                        let energy = -triple_energy;
                        accumulation.energy += energy;
                        for atom in [i, j, k] {
                            accumulation.atomic_energies[atom] += energy / 3.0;
                        }

                        let derivative_damping = -2.0 * alpha * ratio * damping * damping;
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
                            accumulation.gradient[i][axis] -= d_gij[axis] + d_gik[axis];
                            accumulation.gradient[j][axis] += d_gij[axis] - d_gjk[axis];
                            accumulation.gradient[k][axis] += d_gik[axis] + d_gjk[axis];
                        }

                        accumulation.derivative_energy_cn[i] -= 0.5
                            * triple_energy
                            * (derivative_c6_cn[i * nat + j] / c6ij
                                + derivative_c6_cn[i * nat + k] / c6ik);
                        accumulation.derivative_energy_cn[j] -= 0.5
                            * triple_energy
                            * (derivative_c6_cn[j * nat + i] / c6ij
                                + derivative_c6_cn[j * nat + k] / c6jk);
                        accumulation.derivative_energy_cn[k] -= 0.5
                            * triple_energy
                            * (derivative_c6_cn[k * nat + i] / c6ik
                                + derivative_c6_cn[k * nat + j] / c6jk);
                    }
                }
                i += partitions;
            }
            accumulation
        })
        .collect::<Vec<_>>();

    // Indexed Rayon collection preserves partition order; serial merging makes
    // the floating-point result independent of worker scheduling.
    let mut total = AtmResult {
        energy: 0.0,
        atomic_energies: vec![0.0; nat],
        gradient: vec![[0.0; 3]; nat],
        derivative_energy_cn: vec![0.0; nat],
    };
    for part in partial {
        total.energy += part.energy;
        for atom in 0..nat {
            total.atomic_energies[atom] += part.atomic_energies[atom];
            total.derivative_energy_cn[atom] += part.derivative_energy_cn[atom];
            for axis in 0..3 {
                total.gradient[atom][axis] += part.gradient[atom][axis];
            }
        }
    }
    Ok(total)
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

pub(crate) fn smooth_cutoff(distance: f64, cutoff: f64, width: f64) -> (f64, f64) {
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
