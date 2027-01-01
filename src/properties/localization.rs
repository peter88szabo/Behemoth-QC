use anyhow::{bail, Result};
use ndarray::Array2;

#[derive(Debug, Clone, Copy)]
pub struct PipekMezeyOptions {
    pub threshold: f64,
    pub max_sweeps: usize,
    pub min_rotation: f64,
    pub min_pair_metric: f64,
    pub fix_phases: bool,
}

impl Default for PipekMezeyOptions {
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
pub struct LocalizationResult {
    pub coefficients: Array2<f64>,
    pub rotation: Array2<f64>,
    pub objective_initial: f64,
    pub objective_final: f64,
    pub objective_history: Vec<f64>,
    pub sweep_gains: Vec<f64>,
    pub orbital_populations: Vec<Vec<f64>>, // [orbital][atom]
    pub ipr: Vec<f64>,
    pub sweeps: usize,
    pub converged: bool,
}

/// Pipek-Mezey localization for any MO block represented in a nonorthogonal AO basis.
///
/// The input coefficient block must already be S-orthonormal. The routine only uses
/// the overlap matrix, the MO coefficients, and the AO-to-atom map, so it is not
/// specific to xTB.
pub fn pipek_mezey_localize(
    overlap: &Array2<f64>,
    coefficients: &Array2<f64>,
    ao_to_atom: &[usize],
    natoms: usize,
    options: PipekMezeyOptions,
) -> Result<LocalizationResult> {
    validate_inputs(overlap, coefficients, ao_to_atom, natoms)?;
    let (_, norb) = coefficients.dim();
    if norb == 0 {
        bail!("Pipek-Mezey localization requires at least one orbital");
    }

    let mut c = coefficients.clone();
    let mut u = identity(norb);
    let mut q = pipek_mezey_tensor(overlap, &c, ao_to_atom, natoms)?;
    let objective_initial = pipek_mezey_objective_from_tensor(&q);
    let mut objective_history = vec![objective_initial];
    let mut sweep_gains = Vec::new();
    let mut converged = norb < 2;
    let mut sweeps_done = 0usize;

    for sweep in 0..options.max_sweeps {
        let mut sweep_gain = 0.0;
        for i in 0..norb {
            for j in (i + 1)..norb {
                let (a, b) = pipek_pair_coefficients(&q, i, j);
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
                q = pipek_mezey_tensor(overlap, &c, ao_to_atom, natoms)?;
                sweep_gain += gain;
            }
        }

        let objective = pipek_mezey_objective_from_tensor(&q);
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
        q = pipek_mezey_tensor(overlap, &c, ao_to_atom, natoms)?;
    }

    let objective_final = pipek_mezey_objective_from_tensor(&q);
    let orbital_populations = orbital_populations_from_tensor(&q);
    let ipr = orbital_populations
        .iter()
        .map(|pop| {
            let sumsq = pop.iter().map(|x| x * x).sum::<f64>();
            if sumsq > 0.0 {
                1.0 / sumsq
            } else {
                f64::INFINITY
            }
        })
        .collect::<Vec<_>>();

    Ok(LocalizationResult {
        coefficients: c,
        rotation: u,
        objective_initial,
        objective_final,
        objective_history,
        sweep_gains,
        orbital_populations,
        ipr,
        sweeps: sweeps_done,
        converged,
    })
}

pub fn pipek_mezey_objective(
    overlap: &Array2<f64>,
    coefficients: &Array2<f64>,
    ao_to_atom: &[usize],
    natoms: usize,
) -> Result<f64> {
    validate_inputs(overlap, coefficients, ao_to_atom, natoms)?;
    let q = pipek_mezey_tensor(overlap, coefficients, ao_to_atom, natoms)?;
    Ok(pipek_mezey_objective_from_tensor(&q))
}

pub fn density_from_coefficients_with_occupations(
    coefficients: &Array2<f64>,
    occupations: &[f64],
) -> Result<Array2<f64>> {
    let (nbf, norb) = coefficients.dim();
    if occupations.len() != norb {
        bail!(
            "occupation length mismatch: got {}, expected {}",
            occupations.len(),
            norb
        );
    }
    let mut p = Array2::<f64>::zeros((nbf, nbf));
    for mu in 0..nbf {
        for nu in 0..nbf {
            let mut acc = 0.0;
            for i in 0..norb {
                acc += coefficients[(mu, i)] * occupations[i] * coefficients[(nu, i)];
            }
            p[(mu, nu)] = acc;
        }
    }
    Ok(p)
}

fn validate_inputs(
    overlap: &Array2<f64>,
    coefficients: &Array2<f64>,
    ao_to_atom: &[usize],
    natoms: usize,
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
    if natoms == 0 {
        bail!("natoms must be > 0");
    }
    for (mu, &at) in ao_to_atom.iter().take(nbf).enumerate() {
        if at >= natoms {
            bail!("ao_to_atom[{}] = {} is outside natoms={}", mu, at, natoms);
        }
    }
    Ok(())
}

fn pipek_mezey_tensor(
    overlap: &Array2<f64>,
    coefficients: &Array2<f64>,
    ao_to_atom: &[usize],
    natoms: usize,
) -> Result<Vec<Array2<f64>>> {
    let (nbf, norb) = coefficients.dim();
    let sc = overlap.dot(coefficients);
    let mut q = (0..natoms)
        .map(|_| Array2::<f64>::zeros((norb, norb)))
        .collect::<Vec<_>>();

    for mu in 0..nbf {
        let at = ao_to_atom[mu];
        for i in 0..norb {
            for j in i..norb {
                let val = 0.5
                    * (coefficients[(mu, i)] * sc[(mu, j)] + coefficients[(mu, j)] * sc[(mu, i)]);
                q[at][(i, j)] += val;
                if i != j {
                    q[at][(j, i)] += val;
                }
            }
        }
    }

    Ok(q)
}

fn pipek_pair_coefficients(q: &[Array2<f64>], i: usize, j: usize) -> (f64, f64) {
    let mut a = 0.0;
    let mut b = 0.0;
    for qa in q {
        let qij = qa[(i, j)];
        let dq = qa[(i, i)] - qa[(j, j)];
        a += qij * qij - 0.25 * dq * dq;
        b += qij * dq;
    }
    (a, b)
}

fn pipek_mezey_objective_from_tensor(q: &[Array2<f64>]) -> f64 {
    if q.is_empty() {
        return 0.0;
    }
    let norb = q[0].nrows();
    let mut omega = 0.0;
    for i in 0..norb {
        for qa in q {
            omega += qa[(i, i)] * qa[(i, i)];
        }
    }
    omega
}

fn orbital_populations_from_tensor(q: &[Array2<f64>]) -> Vec<Vec<f64>> {
    if q.is_empty() {
        return Vec::new();
    }
    let natoms = q.len();
    let norb = q[0].nrows();
    let mut pops = vec![vec![0.0; natoms]; norb];
    for at in 0..natoms {
        for i in 0..norb {
            pops[i][at] = q[at][(i, i)];
        }
    }
    pops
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
    fn pipek_mezey_localizes_two_orbitals_and_preserves_density() -> Result<()> {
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

        let p_before = density_from_coefficients_with_occupations(&c, &[1.0, 1.0])?;
        let obj_before = pipek_mezey_objective(&s, &c, &ao_to_atom, 2)?;
        let loc = pipek_mezey_localize(&s, &c, &ao_to_atom, 2, PipekMezeyOptions::default())?;
        let p_after = density_from_coefficients_with_occupations(&loc.coefficients, &[1.0, 1.0])?;
        let obj_after = pipek_mezey_objective(&s, &loc.coefficients, &ao_to_atom, 2)?;

        assert!(loc.converged);
        assert!(obj_after >= obj_before - 1.0e-12);
        assert!(max_abs(&p_before, &p_after) < 1.0e-12);
        assert!(loc.objective_final > loc.objective_initial + 0.9);
        Ok(())
    }
}
