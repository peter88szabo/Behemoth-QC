use anyhow::{bail, Result};
use ndarray::Array2;

#[derive(Debug, Clone, Copy)]
pub struct BoysApproxOptions {
    pub threshold: f64,
    pub max_sweeps: usize,
    pub min_rotation: f64,
    pub min_pair_metric: f64,
    pub fix_phases: bool,
}

impl Default for BoysApproxOptions {
    fn default() -> Self {
        Self {
            threshold: 1.0e-8,
            max_sweeps: 100,
            min_rotation: 1.0e-12,
            min_pair_metric: 1.0e-12,
            fix_phases: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct BoysApproxResult {
    pub coefficients: Array2<f64>,
    pub rotation: Array2<f64>,
    pub objective_initial: f64,
    pub objective_final: f64,
    pub objective_history: Vec<f64>,
    pub sweep_gains: Vec<f64>,
    pub centroids_bohr: Vec<[f64; 3]>,
    pub approximate_spreads_bohr2: Vec<f64>,
    pub sweeps: usize,
    pub converged: bool,
}

/// Foster-Boys localization using xTB-style overlap-weighted point dipoles.
///
/// This maximizes the Boys centroid-separation objective with approximate AO
/// dipoles
/// `d_mu,nu^a = S_mu,nu * (R_A(mu)^a + R_A(nu)^a) / 2`.
///
/// The input coefficient block must already be S-orthonormal. The routine is
/// Hamiltonian-independent; xTB enters only through the usual minimal-basis
/// dipole approximation if the caller supplies xTB overlap and atom centers.
pub fn boys_approx_localize(
    overlap: &Array2<f64>,
    coefficients: &Array2<f64>,
    ao_to_atom: &[usize],
    atom_coords_bohr: &[[f64; 3]],
    options: BoysApproxOptions,
) -> Result<BoysApproxResult> {
    validate_inputs(overlap, coefficients, ao_to_atom, atom_coords_bohr)?;
    let (_, norb) = coefficients.dim();
    if norb == 0 {
        bail!("BoysApprox localization requires at least one orbital");
    }

    let dipoles = approximate_ao_dipoles(overlap, ao_to_atom, atom_coords_bohr)?;
    let second_moment = approximate_ao_second_moment(overlap, ao_to_atom, atom_coords_bohr)?;

    let mut c = coefficients.clone();
    let mut u = identity(norb);
    let mut d_mo = mo_dipoles(&dipoles, &c);
    let objective_initial = boys_objective_from_mo_dipoles(&d_mo);
    let mut objective_history = vec![objective_initial];
    let mut sweep_gains = Vec::new();
    let mut converged = norb < 2;
    let mut sweeps_done = 0usize;

    for sweep in 0..options.max_sweeps {
        let mut sweep_gain = 0.0;
        for i in 0..norb {
            for j in (i + 1)..norb {
                let (a, b) = boys_pair_coefficients(&d_mo, i, j);
                let metric = a.abs() + b.abs();
                if metric < options.min_pair_metric {
                    continue;
                }

                let theta = b.atan2(-a);
                let angle = 0.25 * theta;
                let gain = a + (a * a + b * b).sqrt();
                if angle.abs() < options.min_rotation || gain <= 0.0 {
                    continue;
                }

                rotate_columns(&mut c, i, j, angle);
                rotate_columns(&mut u, i, j, angle);
                d_mo = mo_dipoles(&dipoles, &c);
                sweep_gain += gain;
            }
        }

        let objective = boys_objective_from_mo_dipoles(&d_mo);
        objective_history.push(objective);
        sweep_gains.push(sweep_gain);
        sweeps_done = sweep + 1;
        if sweep_gain < options.threshold {
            converged = true;
            break;
        }
    }

    if options.fix_phases {
        fix_orbital_phases(&mut c, &mut u);
        d_mo = mo_dipoles(&dipoles, &c);
    }

    let objective_final = boys_objective_from_mo_dipoles(&d_mo);
    let centroids_bohr = orbital_centroids_from_mo_dipoles(&d_mo);
    let approximate_spreads_bohr2 = approximate_orbital_spreads(&second_moment, &d_mo, &c);

    Ok(BoysApproxResult {
        coefficients: c,
        rotation: u,
        objective_initial,
        objective_final,
        objective_history,
        sweep_gains,
        centroids_bohr,
        approximate_spreads_bohr2,
        sweeps: sweeps_done,
        converged,
    })
}

pub fn boys_approx_objective(
    overlap: &Array2<f64>,
    coefficients: &Array2<f64>,
    ao_to_atom: &[usize],
    atom_coords_bohr: &[[f64; 3]],
) -> Result<f64> {
    validate_inputs(overlap, coefficients, ao_to_atom, atom_coords_bohr)?;
    let dipoles = approximate_ao_dipoles(overlap, ao_to_atom, atom_coords_bohr)?;
    let d_mo = mo_dipoles(&dipoles, coefficients);
    Ok(boys_objective_from_mo_dipoles(&d_mo))
}

pub fn approximate_ao_dipoles(
    overlap: &Array2<f64>,
    ao_to_atom: &[usize],
    atom_coords_bohr: &[[f64; 3]],
) -> Result<[Array2<f64>; 3]> {
    let (nbf, nbf2) = overlap.dim();
    if nbf != nbf2 {
        bail!("overlap must be square");
    }
    if ao_to_atom.len() < nbf {
        bail!("ao_to_atom mapping too short");
    }

    let mut dip = [
        Array2::<f64>::zeros((nbf, nbf)),
        Array2::<f64>::zeros((nbf, nbf)),
        Array2::<f64>::zeros((nbf, nbf)),
    ];
    for mu in 0..nbf {
        let a = ao_to_atom[mu];
        if a >= atom_coords_bohr.len() {
            bail!("ao_to_atom[{}] = {} is outside atom coordinates", mu, a);
        }
        for nu in 0..nbf {
            let b = ao_to_atom[nu];
            if b >= atom_coords_bohr.len() {
                bail!("ao_to_atom[{}] = {} is outside atom coordinates", nu, b);
            }
            let s = overlap[(mu, nu)];
            for axis in 0..3 {
                dip[axis][(mu, nu)] =
                    0.5 * s * (atom_coords_bohr[a][axis] + atom_coords_bohr[b][axis]);
            }
        }
    }
    Ok(dip)
}

fn approximate_ao_second_moment(
    overlap: &Array2<f64>,
    ao_to_atom: &[usize],
    atom_coords_bohr: &[[f64; 3]],
) -> Result<Array2<f64>> {
    let (nbf, _) = overlap.dim();
    let mut q = Array2::<f64>::zeros((nbf, nbf));
    for mu in 0..nbf {
        let a = ao_to_atom[mu];
        for nu in 0..nbf {
            let b = ao_to_atom[nu];
            let dot = atom_coords_bohr[a][0] * atom_coords_bohr[b][0]
                + atom_coords_bohr[a][1] * atom_coords_bohr[b][1]
                + atom_coords_bohr[a][2] * atom_coords_bohr[b][2];
            q[(mu, nu)] = overlap[(mu, nu)] * dot;
        }
    }
    Ok(q)
}

fn validate_inputs(
    overlap: &Array2<f64>,
    coefficients: &Array2<f64>,
    ao_to_atom: &[usize],
    atom_coords_bohr: &[[f64; 3]],
) -> Result<()> {
    let (nbf, nbf2) = overlap.dim();
    if nbf != nbf2 {
        bail!("overlap must be square");
    }
    if coefficients.nrows() != nbf {
        bail!(
            "coefficient row count mismatch: got {}, expected {}",
            coefficients.nrows(),
            nbf
        );
    }
    if ao_to_atom.len() < nbf {
        bail!("ao_to_atom mapping too short");
    }
    if atom_coords_bohr.is_empty() {
        bail!("atom coordinates must not be empty");
    }
    for (mu, &at) in ao_to_atom.iter().take(nbf).enumerate() {
        if at >= atom_coords_bohr.len() {
            bail!(
                "ao_to_atom[{}] = {} is outside atom coordinate count {}",
                mu,
                at,
                atom_coords_bohr.len()
            );
        }
    }
    Ok(())
}

fn mo_dipoles(dipoles: &[Array2<f64>; 3], coefficients: &Array2<f64>) -> [Array2<f64>; 3] {
    [
        coefficients.t().dot(&dipoles[0].dot(coefficients)),
        coefficients.t().dot(&dipoles[1].dot(coefficients)),
        coefficients.t().dot(&dipoles[2].dot(coefficients)),
    ]
}

fn boys_objective_from_mo_dipoles(d_mo: &[Array2<f64>; 3]) -> f64 {
    let norb = d_mo[0].nrows();
    let mut objective = 0.0;
    for axis in 0..3 {
        for i in 0..norb {
            for j in 0..norb {
                let diff = d_mo[axis][(i, i)] - d_mo[axis][(j, j)];
                objective += diff * diff;
            }
        }
    }
    objective
}

fn boys_pair_coefficients(d_mo: &[Array2<f64>; 3], i: usize, j: usize) -> (f64, f64) {
    let mut a = 0.0;
    let mut b = 0.0;
    for d in d_mo.iter().take(3) {
        let dij = d[(i, j)];
        let dq = d[(i, i)] - d[(j, j)];
        a += dij * dij - 0.25 * dq * dq;
        b += dij * dq;
    }
    (a, b)
}

fn orbital_centroids_from_mo_dipoles(d_mo: &[Array2<f64>; 3]) -> Vec<[f64; 3]> {
    let norb = d_mo[0].nrows();
    let mut centroids = vec![[0.0; 3]; norb];
    for i in 0..norb {
        for axis in 0..3 {
            centroids[i][axis] = d_mo[axis][(i, i)];
        }
    }
    centroids
}

fn approximate_orbital_spreads(
    second_moment: &Array2<f64>,
    d_mo: &[Array2<f64>; 3],
    coefficients: &Array2<f64>,
) -> Vec<f64> {
    let q_mo = coefficients.t().dot(&second_moment.dot(coefficients));
    let norb = coefficients.ncols();
    let mut spreads = vec![0.0; norb];
    for i in 0..norb {
        let centroid2 = d_mo[0][(i, i)] * d_mo[0][(i, i)]
            + d_mo[1][(i, i)] * d_mo[1][(i, i)]
            + d_mo[2][(i, i)] * d_mo[2][(i, i)];
        spreads[i] = q_mo[(i, i)] - centroid2;
    }
    spreads
}

fn rotate_columns(a: &mut Array2<f64>, i: usize, j: usize, angle: f64) {
    let c = angle.cos();
    let s = angle.sin();
    let nrows = a.nrows();
    for row in 0..nrows {
        let old_i = a[(row, i)];
        let old_j = a[(row, j)];
        a[(row, i)] = c * old_i + s * old_j;
        a[(row, j)] = -s * old_i + c * old_j;
    }
}

fn fix_orbital_phases(c: &mut Array2<f64>, u: &mut Array2<f64>) {
    let (_, norb) = c.dim();
    for i in 0..norb {
        let mut max_mu = 0usize;
        let mut max_abs = 0.0;
        for mu in 0..c.nrows() {
            let v = c[(mu, i)].abs();
            if v > max_abs {
                max_abs = v;
                max_mu = mu;
            }
        }
        if c[(max_mu, i)] < 0.0 {
            for mu in 0..c.nrows() {
                c[(mu, i)] = -c[(mu, i)];
            }
            for row in 0..u.nrows() {
                u[(row, i)] = -u[(row, i)];
            }
        }
    }
}

fn identity(n: usize) -> Array2<f64> {
    let mut eye = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        eye[(i, i)] = 1.0;
    }
    eye
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::properties::localization::density_from_coefficients_with_occupations;

    fn max_abs(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
        let mut m = 0.0_f64;
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                m = m.max((a[(i, j)] - b[(i, j)]).abs());
            }
        }
        m
    }

    #[test]
    fn boys_approx_localizes_two_orbitals_and_preserves_density() -> Result<()> {
        let mut s = Array2::<f64>::zeros((2, 2));
        s[(0, 0)] = 1.0;
        s[(1, 1)] = 1.0;
        let inv_sqrt2 = 0.5_f64.sqrt();
        let mut c = Array2::<f64>::zeros((2, 2));
        c[(0, 0)] = inv_sqrt2;
        c[(1, 0)] = inv_sqrt2;
        c[(0, 1)] = inv_sqrt2;
        c[(1, 1)] = -inv_sqrt2;
        let ao_to_atom = vec![0usize, 1usize];
        let coords = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];

        let p_before = density_from_coefficients_with_occupations(&c, &[1.0, 1.0])?;
        let obj_before = boys_approx_objective(&s, &c, &ao_to_atom, &coords)?;
        let loc = boys_approx_localize(&s, &c, &ao_to_atom, &coords, BoysApproxOptions::default())?;
        let p_after = density_from_coefficients_with_occupations(&loc.coefficients, &[1.0, 1.0])?;
        let obj_after = boys_approx_objective(&s, &loc.coefficients, &ao_to_atom, &coords)?;

        let s_c = s.dot(&loc.coefficients);
        let ctsc = loc.coefficients.t().dot(&s_c);
        let eye = identity(2);

        assert!(loc.converged);
        assert!(obj_after >= obj_before - 1.0e-12);
        assert!(loc.objective_final > loc.objective_initial + 0.9);
        assert!(max_abs(&p_before, &p_after) < 1.0e-12);
        assert!(max_abs(&ctsc, &eye) < 1.0e-12);
        Ok(())
    }
}
