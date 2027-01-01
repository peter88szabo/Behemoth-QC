use rand::rngs::StdRng;
use rand::Rng;

use super::R_GAS_HARTREE;

pub(crate) fn random_velocities(masses: &[f64], temp_k: f64, rng: &mut StdRng) -> Vec<f64> {
    let rt = R_GAS_HARTREE * temp_k;
    let mut velocities = Vec::with_capacity(masses.len() * 3);
    for &mass in masses {
        let momentum_sigma = (mass * rt).sqrt();
        for _ in 0..3 {
            let momentum = momentum_sigma * gaussian(rng);
            velocities.push(momentum / mass);
        }
    }
    velocities
}

pub(crate) fn random_velocity_component(mass: f64, temp_k: f64, rng: &mut StdRng) -> f64 {
    let rt = R_GAS_HARTREE * temp_k;
    let sigma = (rt / mass).sqrt();
    sigma * gaussian(rng)
}

pub(crate) fn gaussian(rng: &mut StdRng) -> f64 {
    let u1 = rng.gen::<f64>().max(1.0e-12);
    let u2 = rng.gen::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}
