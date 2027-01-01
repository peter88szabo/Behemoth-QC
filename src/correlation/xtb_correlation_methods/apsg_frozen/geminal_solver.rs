use ndarray::{Array1, Array2};

#[derive(Debug, Clone)]
pub(crate) struct SolvedGeminal {
    pub(crate) delta: f64,
    pub(crate) coupling: f64,
    pub(crate) theta_radians: f64,
    pub(crate) theta_degrees: f64,
    pub(crate) d1: f64,
    pub(crate) d2: f64,
    pub(crate) natural_occupation_occupied: f64,
    pub(crate) natural_occupation_virtual: f64,
    pub(crate) geminal_energy: f64,
    pub(crate) reference_geminal_energy: f64,
    pub(crate) correlation_energy: f64,
    pub(crate) strong_static_correlation: bool,
}

pub(crate) fn solve_geminal_2x2(
    h11: f64,
    h22: f64,
    h12: f64,
    strong_angle_degrees: f64,
) -> SolvedGeminal {
    let delta = h22 - h11;
    let coupling = h12;
    let root = (delta * delta + 4.0 * coupling * coupling).sqrt();
    let correlation_energy = 0.5 * (delta - root);
    let geminal_energy = h11 + correlation_energy;

    let (d1, d2) = if root > 1.0e-14 {
        let d1_abs = (0.5 * (1.0 + delta / root)).max(0.0).sqrt();
        let d2_abs = (0.5 * (1.0 - delta / root)).max(0.0).sqrt();
        let sign = if coupling < 0.0 { 1.0 } else { -1.0 };
        (d1_abs, sign * d2_abs)
    } else {
        (1.0, 0.0)
    };
    let theta_radians = d2.abs().atan2(d1.abs());
    let theta_degrees = theta_radians.to_degrees();
    let natural_occupation_occupied = 2.0 * d1 * d1;
    let natural_occupation_virtual = 2.0 * d2 * d2;

    SolvedGeminal {
        delta,
        coupling,
        theta_radians,
        theta_degrees,
        d1,
        d2,
        natural_occupation_occupied,
        natural_occupation_virtual,
        geminal_energy,
        reference_geminal_energy: h11,
        correlation_energy,
        strong_static_correlation: theta_degrees > strong_angle_degrees,
    }
}

pub(crate) fn coulomb_from_populations(p: &[f64], q: &[f64], gamma_atom: &Array2<f64>) -> f64 {
    let mut val = 0.0;
    for a in 0..p.len() {
        for b in 0..q.len() {
            val += p[a] * gamma_atom[(a, b)] * q[b];
        }
    }
    val
}

pub(crate) fn bilinear(left: &Array1<f64>, matrix: &Array2<f64>, right: &Array1<f64>) -> f64 {
    left.dot(&matrix.dot(right))
}
