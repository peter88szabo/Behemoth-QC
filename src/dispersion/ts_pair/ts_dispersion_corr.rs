use anyhow::{bail, Result};
use ndarray::Array2;

use crate::properties::dispersion::{ts_from_density_array2, TsDispersionResult};
use crate::utils::free_atoms::load_free_atoms;

use super::disperison_damping_models::{
    damping_factor, damping_factor_and_derivative, TsDampingKind, TsDampingParameters,
    TsPairDampingInput,
};

#[derive(Debug, Clone)]
pub struct TsPairDispersionResult {
    pub energy: f64,
    pub pairs: Vec<TsPairDispersionPair>,
    pub alpha_a: Vec<f64>,
    pub c6_a: Vec<f64>,
    pub r_vdw_a: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct TsPairDispersionGradientResult {
    pub energy: f64,
    pub gradient: Vec<f64>,
    pub pairs: Vec<TsPairDispersionPair>,
    pub alpha_a: Vec<f64>,
    pub c6_a: Vec<f64>,
    pub r_vdw_a: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct TsPairDispersionPair {
    pub i: usize,
    pub j: usize,
    pub r_bohr: f64,
    pub c6_ij: f64,
    pub r_vdw_ij: f64,
    pub damping: f64,
    pub energy: f64,
}

pub fn ts_pair_dispersion_from_density(
    p_total: &Array2<f64>,
    ao_to_atom: &[usize],
    atom_z: &[f64],
    atom_labels: &[String],
    atom_coords_bohr: &[[f64; 3]],
    overlap: Option<&Array2<f64>>,
    damping: &TsDampingParameters,
) -> Result<TsPairDispersionResult> {
    let ts = ts_from_density_array2(p_total, ao_to_atom, atom_z, atom_labels)?;
    let atom_overlap = atom_overlap_for_damping(overlap, ao_to_atom, atom_labels.len(), damping)?;
    ts_pair_dispersion_from_ts(
        atom_z,
        atom_labels,
        atom_coords_bohr,
        &ts,
        atom_overlap.as_ref().map(|v| v.as_slice()),
        None,
        damping,
    )
}

pub fn ts_pair_dispersion_gradient_from_density(
    p_total: &Array2<f64>,
    ao_to_atom: &[usize],
    atom_z: &[f64],
    atom_labels: &[String],
    atom_coords_bohr: &[[f64; 3]],
    overlap: Option<&Array2<f64>>,
    damping: &TsDampingParameters,
) -> Result<TsPairDispersionGradientResult> {
    let ts = ts_from_density_array2(p_total, ao_to_atom, atom_z, atom_labels)?;
    let atom_overlap = atom_overlap_for_damping(overlap, ao_to_atom, atom_labels.len(), damping)?;
    ts_pair_dispersion_gradient_from_ts(
        atom_z,
        atom_labels,
        atom_coords_bohr,
        &ts,
        atom_overlap.as_ref().map(|v| v.as_slice()),
        None,
        damping,
    )
}

pub fn ts_pair_dispersion_from_ts(
    atom_z: &[f64],
    atom_labels: &[String],
    atom_coords_bohr: &[[f64; 3]],
    ts: &TsDispersionResult,
    atom_overlap: Option<&[Vec<f64>]>,
    custom_damping: Option<&Array2<f64>>,
    damping: &TsDampingParameters,
) -> Result<TsPairDispersionResult> {
    let r_vdw_a = scaled_ts_r_vdw(atom_z, atom_labels, ts)?;
    ts_pair_dispersion_from_atomic(
        atom_coords_bohr,
        &ts.alpha_a,
        &ts.c6_a,
        &r_vdw_a,
        atom_overlap,
        custom_damping,
        damping,
    )
}

pub fn ts_pair_dispersion_gradient_from_ts(
    atom_z: &[f64],
    atom_labels: &[String],
    atom_coords_bohr: &[[f64; 3]],
    ts: &TsDispersionResult,
    atom_overlap: Option<&[Vec<f64>]>,
    custom_damping: Option<&Array2<f64>>,
    damping: &TsDampingParameters,
) -> Result<TsPairDispersionGradientResult> {
    let r_vdw_a = scaled_ts_r_vdw(atom_z, atom_labels, ts)?;
    ts_pair_dispersion_gradient_from_atomic(
        atom_coords_bohr,
        &ts.alpha_a,
        &ts.c6_a,
        &r_vdw_a,
        atom_overlap,
        custom_damping,
        damping,
    )
}

pub fn ts_pair_dispersion_from_atomic(
    atom_coords_bohr: &[[f64; 3]],
    alpha_a: &[f64],
    c6_a: &[f64],
    r_vdw_a: &[f64],
    atom_overlap: Option<&[Vec<f64>]>,
    custom_damping: Option<&Array2<f64>>,
    damping: &TsDampingParameters,
) -> Result<TsPairDispersionResult> {
    validate_atomic_inputs(
        atom_coords_bohr,
        alpha_a,
        c6_a,
        r_vdw_a,
        atom_overlap,
        custom_damping,
        damping,
    )?;

    let mut energy = 0.0;
    let mut pairs = Vec::new();
    for i in 0..atom_coords_bohr.len() {
        for j in (i + 1)..atom_coords_bohr.len() {
            let r_bohr = distance(atom_coords_bohr[i], atom_coords_bohr[j]);
            if r_bohr <= 0.0 {
                continue;
            }

            let c6_ij = combine_c6(c6_a[i], c6_a[j], alpha_a[i], alpha_a[j]);
            let r_vdw_ij = r_vdw_a[i] + r_vdw_a[j];
            let f_damp = damping_factor(
                damping,
                TsPairDampingInput {
                    r_bohr,
                    r_vdw_ij_bohr: r_vdw_ij,
                    c6_ij,
                    overlap_ij: atom_overlap.map(|m| m[i][j]),
                    custom_ij: custom_damping.map(|m| m[(i, j)]),
                },
            )?;
            let pair_energy = -damping.s6 * c6_ij * f_damp / r_bohr.powi(6);
            energy += pair_energy;
            pairs.push(TsPairDispersionPair {
                i,
                j,
                r_bohr,
                c6_ij,
                r_vdw_ij,
                damping: f_damp,
                energy: pair_energy,
            });
        }
    }

    Ok(TsPairDispersionResult {
        energy,
        pairs,
        alpha_a: alpha_a.to_vec(),
        c6_a: c6_a.to_vec(),
        r_vdw_a: r_vdw_a.to_vec(),
    })
}

pub fn ts_pair_dispersion_gradient_from_atomic(
    atom_coords_bohr: &[[f64; 3]],
    alpha_a: &[f64],
    c6_a: &[f64],
    r_vdw_a: &[f64],
    atom_overlap: Option<&[Vec<f64>]>,
    custom_damping: Option<&Array2<f64>>,
    damping: &TsDampingParameters,
) -> Result<TsPairDispersionGradientResult> {
    validate_atomic_inputs(
        atom_coords_bohr,
        alpha_a,
        c6_a,
        r_vdw_a,
        atom_overlap,
        custom_damping,
        damping,
    )?;

    let nat = atom_coords_bohr.len();
    let mut energy = 0.0;
    let mut gradient = vec![0.0f64; 3 * nat];
    let mut pairs = Vec::new();

    for i in 0..nat {
        for j in (i + 1)..nat {
            let rij = vector_sub(atom_coords_bohr[i], atom_coords_bohr[j]);
            let r_bohr = norm(rij);
            if r_bohr <= 0.0 {
                continue;
            }

            let c6_ij = combine_c6(c6_a[i], c6_a[j], alpha_a[i], alpha_a[j]);
            let r_vdw_ij = r_vdw_a[i] + r_vdw_a[j];
            let (f_damp, df_dr) = damping_factor_and_derivative(
                damping,
                TsPairDampingInput {
                    r_bohr,
                    r_vdw_ij_bohr: r_vdw_ij,
                    c6_ij,
                    overlap_ij: atom_overlap.map(|m| m[i][j]),
                    custom_ij: custom_damping.map(|m| m[(i, j)]),
                },
            )?;

            let r6 = r_bohr.powi(6);
            let pair_energy = -damping.s6 * c6_ij * f_damp / r6;
            let d_e_dr = -damping.s6 * c6_ij * (df_dr / r6 - 6.0 * f_damp / r_bohr.powi(7));
            let inv_r = 1.0 / r_bohr;
            for k in 0..3 {
                let g = d_e_dr * rij[k] * inv_r;
                gradient[3 * i + k] += g;
                gradient[3 * j + k] -= g;
            }

            energy += pair_energy;
            pairs.push(TsPairDispersionPair {
                i,
                j,
                r_bohr,
                c6_ij,
                r_vdw_ij,
                damping: f_damp,
                energy: pair_energy,
            });
        }
    }

    Ok(TsPairDispersionGradientResult {
        energy,
        gradient,
        pairs,
        alpha_a: alpha_a.to_vec(),
        c6_a: c6_a.to_vec(),
        r_vdw_a: r_vdw_a.to_vec(),
    })
}

pub fn combine_c6(c6_i: f64, c6_j: f64, alpha_i: f64, alpha_j: f64) -> f64 {
    if c6_i == 0.0 || c6_j == 0.0 || alpha_i == 0.0 || alpha_j == 0.0 {
        return 0.0;
    }
    2.0 * c6_i * c6_j / (alpha_j / alpha_i * c6_i + alpha_i / alpha_j * c6_j)
}

pub fn atom_overlap_matrix(
    overlap: &Array2<f64>,
    ao_to_atom: &[usize],
    nat: usize,
) -> Result<Vec<Vec<f64>>> {
    let (nbf, nbf2) = overlap.dim();
    if nbf != nbf2 {
        bail!("overlap matrix must be square");
    }
    if ao_to_atom.len() < nbf {
        bail!("ao_to_atom mapping too short for overlap matrix");
    }

    let mut out = vec![vec![0.0f64; nat]; nat];
    for mu in 0..nbf {
        let a = ao_to_atom[mu];
        if a >= nat {
            bail!("ao_to_atom contains atom index outside molecule");
        }
        for nu in 0..nbf {
            let b = ao_to_atom[nu];
            if b >= nat {
                bail!("ao_to_atom contains atom index outside molecule");
            }
            out[a][b] += overlap[(mu, nu)].abs();
        }
    }
    Ok(out)
}

fn atom_overlap_for_damping(
    overlap: Option<&Array2<f64>>,
    ao_to_atom: &[usize],
    nat: usize,
    damping: &TsDampingParameters,
) -> Result<Option<Vec<Vec<f64>>>> {
    match damping.kind {
        TsDampingKind::Overlap => Ok(Some(atom_overlap_matrix(
            overlap_required(overlap)?,
            ao_to_atom,
            nat,
        )?)),
        _ => Ok(None),
    }
}

fn scaled_ts_r_vdw(
    atom_z: &[f64],
    atom_labels: &[String],
    ts: &TsDispersionResult,
) -> Result<Vec<f64>> {
    let nat = atom_labels.len();
    if atom_z.len() != nat {
        bail!("atom_z length mismatch");
    }
    if ts.h_a.len() != nat || ts.alpha_a.len() != nat || ts.c6_a.len() != nat {
        bail!("TS atomic array length mismatch");
    }

    let free = load_free_atoms()?;
    let mut r_vdw_a = vec![0.0f64; nat];
    for a in 0..nat {
        if atom_z[a] <= 0.0 {
            continue;
        }
        let Some(params) = free.get(&atom_labels[a]) else {
            continue;
        };
        let volume_scale = (ts.h_a[a] / atom_z[a]).max(0.0);
        r_vdw_a[a] = params.r_vdw * volume_scale.powf(1.0 / 3.0);
    }
    Ok(r_vdw_a)
}

fn validate_atomic_inputs(
    atom_coords_bohr: &[[f64; 3]],
    alpha_a: &[f64],
    c6_a: &[f64],
    r_vdw_a: &[f64],
    atom_overlap: Option<&[Vec<f64>]>,
    custom_damping: Option<&Array2<f64>>,
    damping: &TsDampingParameters,
) -> Result<()> {
    let nat = atom_coords_bohr.len();
    if alpha_a.len() != nat || c6_a.len() != nat || r_vdw_a.len() != nat {
        bail!("atomic TS input array length mismatch");
    }
    if matches!(damping.kind, TsDampingKind::Overlap) && atom_overlap.is_none() {
        bail!("overlap damping requires an atom-pair overlap matrix");
    }
    if matches!(damping.kind, TsDampingKind::Custom) && custom_damping.is_none() {
        bail!("custom damping requires a custom atom-pair damping matrix");
    }
    if let Some(overlap) = atom_overlap {
        validate_square_vec_matrix(overlap, nat, "atom overlap")?;
    }
    if let Some(custom) = custom_damping {
        let (n0, n1) = custom.dim();
        if n0 != nat || n1 != nat {
            bail!("custom damping matrix shape mismatch");
        }
    }
    Ok(())
}

fn validate_lengths(nat: usize, atom_z: &[f64], atom_coords_bohr: &[[f64; 3]]) -> Result<()> {
    if atom_z.len() != nat {
        bail!("atom_z length mismatch");
    }
    if atom_coords_bohr.len() != nat {
        bail!("atom coordinate length mismatch");
    }
    Ok(())
}

fn validate_square_vec_matrix(matrix: &[Vec<f64>], nat: usize, name: &str) -> Result<()> {
    if matrix.len() != nat {
        bail!("{name} matrix row count mismatch");
    }
    for row in matrix {
        if row.len() != nat {
            bail!("{name} matrix column count mismatch");
        }
    }
    Ok(())
}

fn overlap_required(overlap: Option<&Array2<f64>>) -> Result<&Array2<f64>> {
    overlap.ok_or_else(|| anyhow::anyhow!("overlap damping requires an AO overlap matrix"))
}

fn vector_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    norm(vector_sub(a, b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dispersion::ts_pair::disperison_damping_models::TsDampingKind;

    #[test]
    fn combine_c6_is_symmetric() {
        let a = combine_c6(10.0, 20.0, 5.0, 8.0);
        let b = combine_c6(20.0, 10.0, 8.0, 5.0);
        assert!((a - b).abs() < 1.0e-14);
    }

    #[test]
    fn undamped_two_atom_energy_is_minus_c6_over_r6() -> Result<()> {
        let coords = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        let damping = TsDampingParameters::new(TsDampingKind::Undamped, 1.0, 20.0);
        let result = ts_pair_dispersion_from_atomic(
            &coords,
            &[10.0, 10.0],
            &[64.0, 64.0],
            &[3.0, 3.0],
            None,
            None,
            &damping,
        )?;
        assert!((result.energy + 64.0 / 64.0).abs() < 1.0e-14);
        assert_eq!(result.pairs.len(), 1);
        Ok(())
    }

    #[test]
    fn custom_pair_damping_is_used() -> Result<()> {
        let coords = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        let damping = TsDampingParameters::new(TsDampingKind::Custom, 1.0, 20.0);
        let custom = Array2::from_shape_vec((2, 2), vec![0.0, 0.25, 0.25, 0.0])?;
        let result = ts_pair_dispersion_from_atomic(
            &coords,
            &[10.0, 10.0],
            &[64.0, 64.0],
            &[3.0, 3.0],
            None,
            Some(&custom),
            &damping,
        )?;
        assert!((result.energy + 0.25).abs() < 1.0e-14);
        Ok(())
    }

    #[test]
    fn fermi_gradient_matches_finite_difference() -> Result<()> {
        assert_gradient_matches_finite_difference(TsDampingParameters::new(
            TsDampingKind::Fermi,
            1.0,
            20.0,
        ))
    }

    #[test]
    fn d3bj_gradient_matches_finite_difference() -> Result<()> {
        assert_gradient_matches_finite_difference(TsDampingParameters::new(
            TsDampingKind::D3Bj,
            0.4,
            1.2,
        ))
    }

    #[test]
    fn one_minus_exp_gradient_matches_finite_difference() -> Result<()> {
        assert_gradient_matches_finite_difference(TsDampingParameters::new(
            TsDampingKind::OneMinusExp,
            1.0,
            6.0,
        ))
    }

    fn assert_gradient_matches_finite_difference(damping: TsDampingParameters) -> Result<()> {
        let coords = vec![[0.1, -0.2, 0.0], [2.3, 0.4, -0.1], [-0.7, 1.8, 0.9]];
        let alpha = vec![8.0, 11.0, 6.0];
        let c6 = vec![40.0, 65.0, 24.0];
        let r_vdw = vec![2.7, 3.1, 2.4];
        let analytic = ts_pair_dispersion_gradient_from_atomic(
            &coords, &alpha, &c6, &r_vdw, None, None, &damping,
        )?;
        let h = 1.0e-5;
        let mut max_abs = 0.0f64;
        for a in 0..coords.len() {
            for k in 0..3 {
                let mut plus = coords.clone();
                plus[a][k] += h;
                let e_plus = ts_pair_dispersion_from_atomic(
                    &plus, &alpha, &c6, &r_vdw, None, None, &damping,
                )?
                .energy;

                let mut minus = coords.clone();
                minus[a][k] -= h;
                let e_minus = ts_pair_dispersion_from_atomic(
                    &minus, &alpha, &c6, &r_vdw, None, None, &damping,
                )?
                .energy;

                let fd = (e_plus - e_minus) / (2.0 * h);
                max_abs = max_abs.max((analytic.gradient[3 * a + k] - fd).abs());
            }
        }
        assert!(
            max_abs < 1.0e-8,
            "TS pair gradient finite-difference max error = {max_abs:.3e}"
        );
        Ok(())
    }
}
