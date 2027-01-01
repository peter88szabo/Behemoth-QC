use anyhow::{bail, Result};
use ndarray::Array2;

use crate::numeric::linalg::{Backend, LinAlg};
use crate::properties::dipolemoment::{
    dipole_exact, dipole_xtb_approx, DipoleInputApprox, DipoleInputExact,
};
use crate::properties::{population_analysis, PopulationAnalysisInput};

#[derive(Debug, Clone)]
pub struct FiniteFieldPolarizability {
    pub tensor: [[f64; 3]; 3],
    pub eigenvalues: [f64; 3],
    pub isotropic: f64,
    pub ts_alpha: Option<f64>,
    pub delta_field: f64,
}

pub fn dipole_from_scf(scf: &PopulationAnalysisInput) -> Result<[f64; 3]> {
    if let (Some(dx), Some(dy), Some(dz)) = (&scf.dipole_x, &scf.dipole_y, &scf.dipole_z) {
        let dip_in = DipoleInputExact {
            dipole_x: dx.clone(),
            dipole_y: dy.clone(),
            dipole_z: dz.clone(),
            p_alpha: scf.p_alpha.clone(),
            p_beta: scf.p_beta.clone(),
            atom_z: scf
                .atom_core_z
                .clone()
                .unwrap_or_else(|| scf.atom_z.clone()),
            atom_coords_bohr: scf.atom_coords_bohr.clone(),
        };
        let dip = dipole_exact(&dip_in)?;
        return Ok(dip.mu_total);
    }

    let dip_in = DipoleInputApprox {
        overlap: scf.overlap.clone(),
        p_alpha: scf.p_alpha.clone(),
        p_beta: scf.p_beta.clone(),
        ao_to_atom: scf.ao_to_atom.clone(),
        atom_z: scf.atom_z.clone(),
        atom_coords_bohr: scf.atom_coords_bohr.clone(),
    };
    let dip = dipole_xtb_approx(&dip_in)?;
    Ok(dip.mu_total)
}

//Tkathchenko-Scheffler polarizability:
pub fn ts_alpha_from_scf(scf: &PopulationAnalysisInput) -> Result<f64> {
    let res = population_analysis(scf)?;
    Ok(res.alpha_total)
}

/// Per-atom Tkatchenko-Scheffler polarizabilities/C6 coefficients directly
/// from xTB's own `PopulationAnalysisInput`, without paying for the rest of
/// `population_analysis` (Mulliken/Lowdin/Mayer bond orders, natural
/// orbitals, ...) -- this needs only the AO density diagonal regrouped by
/// atom, so it stays "almost free" the way it is for the ab-initio methods'
/// `ab_initio_ts_dispersion`.
pub fn ts_dispersion_from_scf(
    scf: &PopulationAnalysisInput,
) -> Result<crate::properties::dispersion::TsDispersionResult> {
    let p_total = &scf.p_alpha + &scf.p_beta;
    crate::properties::dispersion::ts_from_density_array2(
        &p_total,
        &scf.ao_to_atom,
        &scf.atom_z,
        &scf.atom_labels,
    )
}

pub fn print_polarizability(pol: &FiniteFieldPolarizability) {
    println!();
    println!("============================");
    println!("Finite-Field Polarizability");
    println!("============================");
    println!("Delta field (a.u.): {:>12.6}", pol.delta_field);
    println!();
    println!("Polarizability tensor (a0^3):");
    for i in 0..3 {
        println!(
            "  {:>12.6} {:>12.6} {:>12.6}",
            pol.tensor[i][0], pol.tensor[i][1], pol.tensor[i][2]
        );
    }
    println!();
    println!(
        "Eigenvalues (a0^3): {:>12.6} {:>12.6} {:>12.6}",
        pol.eigenvalues[0], pol.eigenvalues[1], pol.eigenvalues[2]
    );
    println!();
    let bohr_to_ang = 0.529_177_210_9_f64;
    let iso_ang = pol.isotropic * bohr_to_ang * bohr_to_ang * bohr_to_ang;
    println!(
        "{:<36} {:>12.6} a0^3  {:>12.6} Ang^3",
        "Isotropic alpha:", pol.isotropic, iso_ang
    );
    if let Some(ts) = pol.ts_alpha {
        let ts_ang = ts * bohr_to_ang * bohr_to_ang * bohr_to_ang;
        println!(
            "{:<36} {:>12.6} a0^3  {:>12.6} Ang^3",
            "Tkatchenko-Scheffler alpha:", ts, ts_ang
        );
    }
}

pub fn diag_tensor(tensor: &[[f64; 3]; 3]) -> Result<[f64; 3]> {
    let la = LinAlg::new(Backend::Auto)?;
    let mut a = Array2::<f64>::zeros((3, 3));
    for i in 0..3 {
        for j in 0..3 {
            a[(i, j)] = tensor[i][j];
        }
    }
    let (evals, _evecs) = la.eigh(&a)?;
    Ok([evals[0], evals[1], evals[2]])
}

pub fn build_tensor(
    mu_pos: &[[f64; 3]; 3],
    mu_neg: &[[f64; 3]; 3],
    delta: f64,
) -> Result<[[f64; 3]; 3]> {
    if delta <= 0.0 {
        bail!("delta field must be positive");
    }
    let mut t = [[0.0f64; 3]; 3];
    for j in 0..3 {
        for i in 0..3 {
            t[i][j] = (mu_pos[j][i] - mu_neg[j][i]) / (2.0 * delta);
        }
    }
    Ok(t)
}
