//! Number-conserving Fermi–Dirac occupations in a one-spin convention.
//! Temperatures are Kelvin, orbital energies/chemical potentials Hartree.
use anyhow::{ensure, Result};

pub const BOLTZMANN_HARTREE_PER_K: f64 = 3.166_811_563e-6;

#[derive(Clone, Debug, serde::Serialize)]
pub struct ThermalOccupations {
    /// One spin orbital holds at most one electron.
    pub occupations: Vec<f64>,
    /// Empty/full finite bases have no finite chemical potential at T>0.
    pub chemical_potential: Option<f64>,
    pub entropy_hartree_per_kelvin: f64,
}

/// Solve sum f(epsilon-mu)=N by monotone bisection. The sign-stable logistic
/// avoids overflow in low-temperature tails; no arbitrary occupation cutoff
/// changes the electron count. Fixed alpha/beta populations use separate mu.
pub fn solve(energies: &[f64], electrons: usize, temperature: f64) -> Result<ThermalOccupations> {
    ensure!(
        !energies.is_empty() && energies.iter().all(|e| e.is_finite()),
        "invalid finite-temperature orbital spectrum"
    );
    ensure!(
        temperature.is_finite() && temperature > 0.0,
        "electronic temperature must be positive Kelvin"
    );
    ensure!(
        electrons <= energies.len(),
        "electron count exceeds the one-spin orbital capacity"
    );
    if electrons == 0 || electrons == energies.len() {
        return Ok(ThermalOccupations {
            occupations: vec![if electrons == 0 { 0.0 } else { 1.0 }; energies.len()],
            chemical_potential: None,
            entropy_hartree_per_kelvin: 0.0,
        });
    }
    let kt = BOLTZMANN_HARTREE_PER_K * temperature;
    let logistic = |e: f64, mu: f64| {
        let x = (e - mu) / kt;
        if x >= 0.0 {
            let z = (-x).exp();
            z / (1.0 + z)
        } else {
            1.0 / (1.0 + x.exp())
        }
    };
    let low = energies.iter().copied().fold(f64::INFINITY, f64::min);
    let high = energies.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut lo = low - 100.0 * kt;
    let mut hi = high + 100.0 * kt;
    ensure!(
        lo.is_finite() && hi.is_finite(),
        "thermal chemical-potential interval overflow"
    );
    let mut mu = 0.5 * lo + 0.5 * hi;
    let mut occ = Vec::new();
    for _ in 0..300 {
        mu = 0.5 * lo + 0.5 * hi;
        occ = energies.iter().map(|&e| logistic(e, mu)).collect();
        let count = occ.iter().sum::<f64>();
        if (count - electrons as f64).abs() < 2e-14 * (electrons as f64).max(1.0) {
            break;
        }
        if count > electrons as f64 {
            hi = mu;
        } else {
            lo = mu;
        }
    }
    ensure!(
        (occ.iter().sum::<f64>() - electrons as f64).abs() < 1e-11,
        "thermal occupation number solver did not converge"
    );
    let entropy = occ
        .iter()
        .map(|&f| {
            let hole = 1.0 - f;
            -(if f > 0.0 { f * f.ln() } else { 0.0 })
                - (if hole > 0.0 { hole * hole.ln() } else { 0.0 })
        })
        .sum::<f64>()
        * BOLTZMANN_HARTREE_PER_K;
    Ok(ThermalOccupations {
        occupations: occ,
        chemical_potential: Some(mu),
        entropy_hartree_per_kelvin: entropy,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn thermal_number_entropy_and_gapped_zero_temperature_limit() {
        let hot = solve(&[-1.0, 0.0, 0.0, 1.0], 2, 10000.0).unwrap();
        assert!((hot.occupations.iter().sum::<f64>() - 2.0).abs() < 1e-13);
        assert!((hot.occupations[1] - 0.5).abs() < 1e-13);
        assert!(hot.entropy_hartree_per_kelvin > 0.0);
        let cold = solve(&[-1.0, -0.5, 0.5, 1.0], 2, 1.0).unwrap();
        assert_eq!(cold.occupations, vec![1.0, 1.0, 0.0, 0.0]);
        assert_eq!(cold.entropy_hartree_per_kelvin, 0.0);
        assert!(solve(&[0.0], 2, 300.0).is_err());
        assert!(solve(&[f64::NAN], 0, 300.0).is_err());
        assert!(solve(&[0.0], 0, f64::INFINITY).is_err());
        assert_eq!(solve(&[0.0], 0, 300.0).unwrap().chemical_potential, None);
    }
}
