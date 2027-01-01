use anyhow::{bail, Result};

use crate::properties::dipolemoment::AU_TO_DEBYE;

#[derive(Debug, Clone)]
pub struct FiniteFieldDipole {
    pub mu: [f64; 3],
    pub mu_debye: [f64; 3],
    pub mu_norm: f64,
    pub mu_norm_debye: f64,
    pub delta_field: f64,
    pub xtb_mu: Option<[f64; 3]>,
    pub xtb_mu_debye: Option<[f64; 3]>,
    pub xtb_mu_norm: Option<f64>,
    pub xtb_mu_norm_debye: Option<f64>,
}

pub fn print_finite_field_dipole(d: &FiniteFieldDipole) {
    println!();
    println!("=======================");
    println!("Finite-Field Dipole");
    println!("=======================");
    println!("Delta field (a.u.): {:>12.6}", d.delta_field);
    println!();
    println!(
        "Dipole (a.u.):     [{:>10.6}, {:>10.6}, {:>10.6}]  |mu| = {:>10.6}",
        d.mu[0], d.mu[1], d.mu[2], d.mu_norm
    );
    if let (Some(mu), Some(norm)) = (d.xtb_mu, d.xtb_mu_norm) {
        println!(
            "SCF dipole (a.u.): [{:>10.6}, {:>10.6}, {:>10.6}]  |mu| = {:>10.6}",
            mu[0], mu[1], mu[2], norm
        );
    }
    println!();
    println!(
        "Dipole (Debye):    [{:>10.6}, {:>10.6}, {:>10.6}]  |mu| = {:>10.6}",
        d.mu_debye[0], d.mu_debye[1], d.mu_debye[2], d.mu_norm_debye
    );
    if let (Some(mu_d), Some(norm_d)) = (d.xtb_mu_debye, d.xtb_mu_norm_debye) {
        println!(
            "SCF dipole (Debye): [{:>10.6}, {:>10.6}, {:>10.6}]  |mu| = {:>10.6}",
            mu_d[0], mu_d[1], mu_d[2], norm_d
        );
    }
}

pub fn build_dipole_from_energies(
    e_pos: &[f64; 3],
    e_neg: &[f64; 3],
    delta: f64,
) -> Result<[f64; 3]> {
    if delta <= 0.0 {
        bail!("delta field must be positive");
    }
    let mut mu = [0.0f64; 3];
    for i in 0..3 {
        mu[i] = -(e_pos[i] - e_neg[i]) / (2.0 * delta);
    }
    Ok(mu)
}

pub fn finalize_dipole(
    mu: [f64; 3],
    delta_field: f64,
    xtb_mu: Option<[f64; 3]>,
) -> FiniteFieldDipole {
    let mu_norm = (mu[0] * mu[0] + mu[1] * mu[1] + mu[2] * mu[2]).sqrt();
    let mu_debye = [
        mu[0] * AU_TO_DEBYE,
        mu[1] * AU_TO_DEBYE,
        mu[2] * AU_TO_DEBYE,
    ];
    let mu_norm_debye = mu_norm * AU_TO_DEBYE;
    let xtb_mu_debye = xtb_mu.map(|m| [m[0] * AU_TO_DEBYE, m[1] * AU_TO_DEBYE, m[2] * AU_TO_DEBYE]);
    let xtb_mu_norm = xtb_mu.map(|m| (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt());
    let xtb_mu_norm_debye = xtb_mu_norm.map(|n| n * AU_TO_DEBYE);
    FiniteFieldDipole {
        mu,
        mu_debye,
        mu_norm,
        mu_norm_debye,
        delta_field,
        xtb_mu,
        xtb_mu_debye,
        xtb_mu_norm,
        xtb_mu_norm_debye,
    }
}
