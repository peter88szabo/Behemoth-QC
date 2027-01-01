//! CASCI reduced density matrices and transition properties.
//!
//! The spin-summed one-particle and two-particle density definitions match the active Hamiltonian contraction used in the solver.

use std::collections::HashMap;

use anyhow::{ensure, Result};
use ndarray::{Array1, Array2, Array4};

use super::determinant::{apply_operator_string, spin_orbital_index, Determinant};
use super::types::DipoleIntegrals;

pub fn one_rdm(
    determinants: &[Determinant],
    n_orb: usize,
    ci_vector: &Array1<f64>,
) -> Result<Array2<f64>> {
    transition_one_rdm(determinants, n_orb, ci_vector, ci_vector)
}

pub fn transition_one_rdm(
    determinants: &[Determinant],
    n_orb: usize,
    bra_vector: &Array1<f64>,
    ket_vector: &Array1<f64>,
) -> Result<Array2<f64>> {
    validate_vectors(determinants, bra_vector, ket_vector)?;
    let index = determinant_index(determinants);
    let mut gamma = Array2::<f64>::zeros((n_orb, n_orb));
    for (ket_index, &ket) in determinants.iter().enumerate() {
        let ck = ket_vector[ket_index];
        if ck.abs() == 0.0 {
            continue;
        }
        for p in 0..n_orb {
            for q in 0..n_orb {
                let mut value = 0.0;
                for &is_alpha in &[true, false] {
                    let p_spin = spin_orbital_index(n_orb, p, is_alpha);
                    let q_spin = spin_orbital_index(n_orb, q, is_alpha);
                    if let Some(applied) = apply_operator_string(ket, n_orb, &[p_spin], &[q_spin]) {
                        if let Some(&bra_index) = index.get(&applied.determinant) {
                            value += bra_vector[bra_index] * ck * f64::from(applied.phase);
                        }
                    }
                }
                gamma[(p, q)] += value;
            }
        }
    }
    Ok(gamma)
}

pub fn two_rdm(
    determinants: &[Determinant],
    n_orb: usize,
    ci_vector: &Array1<f64>,
) -> Result<Array4<f64>> {
    validate_vectors(determinants, ci_vector, ci_vector)?;
    let index = determinant_index(determinants);
    let mut gamma2 = Array4::<f64>::zeros((n_orb, n_orb, n_orb, n_orb));
    for (ket_index, &ket) in determinants.iter().enumerate() {
        let ck = ci_vector[ket_index];
        if ck.abs() == 0.0 {
            continue;
        }
        for p in 0..n_orb {
            for q in 0..n_orb {
                for r in 0..n_orb {
                    for s in 0..n_orb {
                        let mut value = 0.0;
                        for &spin_sigma in &[true, false] {
                            for &spin_tau in &[true, false] {
                                let p_spin = spin_orbital_index(n_orb, p, spin_sigma);
                                let q_spin = spin_orbital_index(n_orb, q, spin_sigma);
                                let r_spin = spin_orbital_index(n_orb, r, spin_tau);
                                let s_spin = spin_orbital_index(n_orb, s, spin_tau);
                                if let Some(applied) = apply_operator_string(
                                    ket,
                                    n_orb,
                                    &[p_spin, r_spin],
                                    &[s_spin, q_spin],
                                ) {
                                    if let Some(&bra_index) = index.get(&applied.determinant) {
                                        value +=
                                            ci_vector[bra_index] * ck * f64::from(applied.phase);
                                    }
                                }
                            }
                        }
                        gamma2[(p, q, r, s)] += value;
                    }
                }
            }
        }
    }
    Ok(gamma2)
}

pub fn oscillator_strength(
    excitation_energy: f64,
    transition_density: &Array2<f64>,
    dipoles: &DipoleIntegrals,
) -> Result<f64> {
    let n_orb = transition_density.nrows();
    ensure!(
        transition_density.ncols() == n_orb,
        "transition density must be square"
    );
    dipoles.validate(n_orb)?;
    let mux = -contract_dipole(&dipoles.x, transition_density);
    let muy = -contract_dipole(&dipoles.y, transition_density);
    let muz = -contract_dipole(&dipoles.z, transition_density);
    Ok((2.0 / 3.0) * excitation_energy * (mux * mux + muy * muy + muz * muz))
}

pub fn oscillator_strengths_from_ground(
    determinants: &[Determinant],
    n_orb: usize,
    ci_vectors: &[Array1<f64>],
    energies: &[f64],
    dipoles: &DipoleIntegrals,
) -> Result<Vec<f64>> {
    ensure!(
        !ci_vectors.is_empty(),
        "at least one CASCI state is required"
    );
    ensure!(
        ci_vectors.len() == energies.len(),
        "CI vector and energy counts differ"
    );
    let mut strengths = Vec::with_capacity(ci_vectors.len().saturating_sub(1));
    for state in 1..ci_vectors.len() {
        let tdm = transition_one_rdm(determinants, n_orb, &ci_vectors[0], &ci_vectors[state])?;
        strengths.push(oscillator_strength(
            energies[state] - energies[0],
            &tdm,
            dipoles,
        )?);
    }
    Ok(strengths)
}

fn contract_dipole(mu: &Array2<f64>, gamma: &Array2<f64>) -> f64 {
    let mut out = 0.0;
    for p in 0..gamma.nrows() {
        for q in 0..gamma.ncols() {
            out += mu[(p, q)] * gamma[(p, q)];
        }
    }
    out
}

fn validate_vectors(
    determinants: &[Determinant],
    bra_vector: &Array1<f64>,
    ket_vector: &Array1<f64>,
) -> Result<()> {
    ensure!(
        bra_vector.len() == determinants.len(),
        "bra CI vector length does not match determinant basis"
    );
    ensure!(
        ket_vector.len() == determinants.len(),
        "ket CI vector length does not match determinant basis"
    );
    Ok(())
}

fn determinant_index(determinants: &[Determinant]) -> HashMap<Determinant, usize> {
    determinants
        .iter()
        .copied()
        .enumerate()
        .map(|(i, det)| (det, i))
        .collect()
}
