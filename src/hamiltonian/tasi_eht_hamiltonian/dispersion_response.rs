//! Response of the post-diagonalization TS energy, including the nonorthogonal
//! MO normalization term. No finite differences or extra diagonalizations.
use super::TasiEhtParams;
use crate::dispersion::ts_pair::disperison_damping_models::{
    damping_factor_and_derivative, TsDampingKind, TsPairDampingInput,
};
use crate::dispersion::ts_pair::ts_dispersion_corr::{
    atom_overlap_matrix, ts_pair_dispersion_gradient_from_density,
};
use crate::molecule::Molecule;
use crate::numeric::erf::erf;
use anyhow::{bail, Result};
use ndarray::Array2;

pub(super) struct DispersionResponse {
    /// Coefficient of dH, to be added to the ground-state density.
    pub h: Array2<f64>,
    /// Coefficient of dS, including explicit overlap damping.
    pub s: Array2<f64>,
    pub gradient: Vec<f64>,
}

pub(super) fn dispersion_response(
    mol: &Molecule,
    ao_to_atom: &[usize],
    params: &TasiEhtParams,
    density: &Array2<f64>,
    overlap: &Array2<f64>,
    coefficients: &Array2<f64>,
    energies: &[f64],
    occupations: &[u8],
) -> Result<DispersionResponse> {
    let nao = density.nrows();
    let nat = mol.atom.len();
    let mut result = DispersionResponse {
        h: Array2::zeros((nao, nao)),
        s: Array2::zeros((nao, nao)),
        gradient: vec![0.0; 3 * nat],
    };
    let Some(dispersion) = params
        .dispersion
        .as_ref()
        .filter(|d| d.enabled && d.s6 != 0.0)
    else {
        return Ok(result);
    };
    let damping = dispersion.ts_pair_damping_parameters()?;
    // Supplied by the caller: the Slater and Gaussian engines have different AO
    // lists whenever a shell lacks an STO-3G counterpart.
    let atom_map = ao_to_atom.to_vec();
    let z = mol
        .atom
        .iter()
        .map(|a| a.nproton as f64)
        .collect::<Vec<_>>();
    let labels = mol
        .atom
        .iter()
        .map(|a| a.element.clone())
        .collect::<Vec<_>>();
    let coords = mol.atom.iter().map(|a| a.coord).collect::<Vec<_>>();
    let ts = ts_pair_dispersion_gradient_from_density(
        density,
        &atom_map,
        &z,
        &labels,
        &coords,
        Some(overlap),
        &damping,
    )?;
    result.gradient = ts.gradient;
    // Behemoth's TS partition uses the sum of diagonal AO density entries.
    let mut population = vec![0.0; nat];
    for mu in 0..nao {
        population[atom_map[mu]] += density[(mu, mu)];
    }
    let atom_overlap = atom_overlap_matrix(overlap, &atom_map, nat)?;
    let mut de_dpopulation = vec![0.0; nat];
    let mut de_doverlap = Array2::<f64>::zeros((nat, nat));
    for pair in &ts.pairs {
        let (a, b) = (pair.i, pair.j);
        let r = pair.r_bohr;
        let c6 = pair.c6_ij;
        if c6 == 0.0 {
            continue;
        }
        let rvdw = pair.r_vdw_ij;
        let (f, df_dr) = damping_factor_and_derivative(
            &damping,
            TsPairDampingInput {
                r_bohr: r,
                r_vdw_ij_bohr: rvdw,
                c6_ij: c6,
                overlap_ij: Some(atom_overlap[a][b]),
                custom_ij: None,
            },
        )?;
        let mut df_dc6 = 0.0;
        let df_drvdw = match damping.kind {
            TsDampingKind::Undamped | TsDampingKind::Custom => 0.0,
            TsDampingKind::Overlap => {
                let denom = erf(r / 6.0).powi(6) * c6 / r.powi(6);
                if denom != 0.0 {
                    let q = -atom_overlap[a][b] / denom;
                    let dt = damping.d / std::f64::consts::PI.sqrt()
                        * ((-(damping.d * (q + damping.s_r)).powi(2)).exp()
                            + (-(damping.d * (q - damping.s_r)).powi(2)).exp());
                    df_dc6 = dt * q / c6;
                    de_doverlap[(a, b)] = -damping.s6 * c6 / r.powi(6) * dt / denom;
                    de_doverlap[(b, a)] = de_doverlap[(a, b)];
                }
                0.0
            }
            TsDampingKind::D3Bj => {
                let r0 = damping.s_r * rvdw + damping.d;
                if r0 > 0.0 {
                    -r * damping.s_r / r0 * df_dr
                } else {
                    0.0
                }
            }
            _ => {
                if rvdw > 0.0 {
                    -r / rvdw * df_dr
                } else {
                    0.0
                }
            }
        };
        for i in [a, b] {
            if population[i] <= 0.0 {
                bail!("TASI TS response requires positive atomic density populations");
            }
            // C6_AB = C6_AB(free) * scale_A * scale_B.
            de_dpopulation[i] += -damping.s6 / r.powi(6)
                * ((f + c6 * df_dc6) * c6 / population[i]
                    + c6 * df_drvdw * ts.r_vdw_a[i] / (3.0 * population[i]));
        }
    }
    let mut f_ao = Array2::<f64>::zeros((nao, nao));
    for mu in 0..nao {
        f_ao[(mu, mu)] = de_dpopulation[atom_map[mu]];
    }
    let f_mo = coefficients.t().dot(&f_ao).dot(coefficients);
    let nmo = energies.len();
    let mut h_mo = Array2::<f64>::zeros((nmo, nmo));
    let mut s_mo = Array2::<f64>::zeros((nmo, nmo));
    for i in 0..nmo {
        for j in 0..nmo {
            let ni = occupations[i] as f64;
            let nj = occupations[j] as f64;
            if ni != nj {
                let gap = energies[i] - energies[j];
                if gap.abs() < 1.0e-10 {
                    // Degenerate open-shell orbitals (e.g. OH pi orbitals) are
                    // harmless when the dispersion operator is a scalar in
                    // that subspace: its energy is independent of rotations.
                    if f_mo[(i, j)].abs() > 1.0e-12 || (f_mo[(i, i)] - f_mo[(j, j)]).abs() > 1.0e-12
                    {
                        bail!("TASI dispersion gradient is undefined for degenerate orbitals with different occupations and a non-scalar dispersion operator");
                    }
                } else {
                    h_mo[(i, j)] = (ni - nj) / gap * f_mo[(i, j)];
                }
            }
            s_mo[(i, j)] =
                -0.5 * (ni + nj) * f_mo[(i, j)] - 0.5 * (energies[i] + energies[j]) * h_mo[(i, j)];
        }
    }
    result.h = coefficients.dot(&h_mo).dot(&coefficients.t());
    result.s = coefficients.dot(&s_mo).dot(&coefficients.t());
    if damping.kind == TsDampingKind::Overlap {
        for ((mu, nu), term) in result.s.indexed_iter_mut() {
            let s = overlap[(mu, nu)];
            // Symmetric AO contraction counts each off-diagonal pair twice.
            *term += 0.5
                * de_doverlap[(atom_map[mu], atom_map[nu])]
                * if s == 0.0 { 0.0 } else { s.signum() };
        }
    }
    Ok(result)
}
