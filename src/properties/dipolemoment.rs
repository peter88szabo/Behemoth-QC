use anyhow::{bail, Result};
use ndarray::Array2;

use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::molecule::Molecule;
use crate::numeric::linalg::{trace_matmul_array2, Backend, LinAlg};

pub const AU_TO_DEBYE: f64 = 2.541_746;

#[derive(Debug, Clone)]
pub struct DipoleInputExact {
    pub dipole_x: Array2<f64>,
    pub dipole_y: Array2<f64>,
    pub dipole_z: Array2<f64>,
    pub p_alpha: Array2<f64>,
    pub p_beta: Array2<f64>,
    pub atom_z: Vec<f64>,
    pub atom_coords_bohr: Vec<[f64; 3]>,
}

#[derive(Debug, Clone)]
pub struct DipoleInputApprox {
    pub overlap: Array2<f64>,
    pub p_alpha: Array2<f64>,
    pub p_beta: Array2<f64>,
    pub ao_to_atom: Vec<usize>,
    pub atom_z: Vec<f64>,
    pub atom_coords_bohr: Vec<[f64; 3]>,
}

#[derive(Debug, Clone)]
pub struct DipoleMoment {
    pub mu_el: [f64; 3],
    pub mu_nuc: [f64; 3],
    pub mu_total: [f64; 3],
    pub mu_alpha: [f64; 3],
    pub mu_beta: [f64; 3],
    pub mu_spin: [f64; 3],
    pub mu_total_norm: f64,
    pub mu_total_debye: [f64; 3],
    pub mu_total_norm_debye: f64,
}

/// Computes the exact electric dipole moment for any ab-initio method
/// (RHF/UHF/ROHF, MP2, RI-MP2, RKS, UKS, ...) from a converged spin density
/// pair alone.
///
/// This is the one shared entry point every ab-initio method should use:
/// it builds the Cartesian AO dipole integrals from the molecule's own basis
/// (see [`crate::molecule::Molecule::build_dipole_matrices`]), transforms them into the
/// spherical representation the reference was actually solved in when
/// requested, and evaluates [`dipole_exact`] with the molecule's own nuclear
/// charges and coordinates. A post-SCF correlation method's dipole should
/// still be evaluated from its own *reference* (or relaxed, once available)
/// density; this function does not know which density belongs to which
/// method, only how to turn one into a dipole moment.
pub fn ab_initio_dipole_moment(
    molecule: &mut Molecule,
    basis_representation: RhfBasisRepresentation,
    p_alpha: &Array2<f64>,
    p_beta: &Array2<f64>,
) -> Result<DipoleMoment> {
    let [dipole_x, dipole_y, dipole_z] = ao_dipole_matrices(molecule, basis_representation)?;

    let atom_z: Vec<f64> = molecule
        .atom
        .iter()
        .map(|atom| atom.effective_nuclear_charge() as f64)
        .collect();
    let atom_coords_bohr: Vec<[f64; 3]> = molecule.atom.iter().map(|atom| atom.coord).collect();

    dipole_exact(&DipoleInputExact {
        dipole_x,
        dipole_y,
        dipole_z,
        p_alpha: p_alpha.clone(),
        p_beta: p_beta.clone(),
        atom_z,
        atom_coords_bohr,
    })
}

/// Builds the AO electric-dipole integral matrices (x, y, z) in whichever
/// angular representation the caller's SCF actually converged in, so any
/// consumer needing the raw AO dipole operator -- not just
/// [`ab_initio_dipole_moment`]'s exact-dipole reduction -- can reuse the same
/// construction (e.g. `PopulationAnalysisInput`'s optional `dipole_x/y/z`).
pub fn ao_dipole_matrices(
    molecule: &mut Molecule,
    basis_representation: RhfBasisRepresentation,
) -> Result<[Array2<f64>; 3]> {
    let cartesian = molecule.build_dipole_matrices();
    if basis_representation == RhfBasisRepresentation::Spherical {
        let spherical_basis = MolecularSphericalBasis::new(molecule);
        Ok([
            spherical_basis.transform_operator(&cartesian[0])?,
            spherical_basis.transform_operator(&cartesian[1])?,
            spherical_basis.transform_operator(&cartesian[2])?,
        ])
    } else {
        Ok(cartesian)
    }
}

pub fn dipole_exact(input: &DipoleInputExact) -> Result<DipoleMoment> {
    let (nbf, nbf2) = input.dipole_x.dim();
    if nbf != nbf2 || input.dipole_y.dim() != (nbf, nbf) || input.dipole_z.dim() != (nbf, nbf) {
        bail!("dipole integrals size mismatch");
    }
    if input.p_alpha.dim() != (nbf, nbf) || input.p_beta.dim() != (nbf, nbf) {
        bail!("density matrix size mismatch");
    }
    if input.atom_z.len() != input.atom_coords_bohr.len() {
        bail!("atom arrays length mismatch");
    }

    let p_alpha = &input.p_alpha;
    let p_beta = &input.p_beta;
    let p_total = p_alpha + p_beta;
    let dip_x = &input.dipole_x;
    let dip_y = &input.dipole_y;
    let dip_z = &input.dipole_z;

    let mu_el = [
        -trace_matmul_array2(&p_total, dip_x)?,
        -trace_matmul_array2(&p_total, dip_y)?,
        -trace_matmul_array2(&p_total, dip_z)?,
    ];
    let mu_alpha = [
        -trace_matmul_array2(p_alpha, dip_x)?,
        -trace_matmul_array2(p_alpha, dip_y)?,
        -trace_matmul_array2(p_alpha, dip_z)?,
    ];
    let mu_beta = [
        -trace_matmul_array2(p_beta, dip_x)?,
        -trace_matmul_array2(p_beta, dip_y)?,
        -trace_matmul_array2(p_beta, dip_z)?,
    ];
    let mu_spin = [
        mu_alpha[0] - mu_beta[0],
        mu_alpha[1] - mu_beta[1],
        mu_alpha[2] - mu_beta[2],
    ];

    let mu_nuc = nuclear_dipole(&input.atom_z, &input.atom_coords_bohr);
    let mu_total = [
        mu_el[0] + mu_nuc[0],
        mu_el[1] + mu_nuc[1],
        mu_el[2] + mu_nuc[2],
    ];

    Ok(build_result(
        mu_el, mu_nuc, mu_total, mu_alpha, mu_beta, mu_spin,
    ))
}

//XTB approximation for the dipole to avoid computing the multipole molecular integrals
pub fn dipole_xtb_approx(input: &DipoleInputApprox) -> Result<DipoleMoment> {
    let nat = input.atom_z.len();
    if input.atom_coords_bohr.len() != nat {
        bail!("atom arrays length mismatch");
    }
    if input.ao_to_atom.is_empty() {
        bail!("ao_to_atom mapping is empty");
    }
    let (nbf, nbf2) = input.overlap.dim();
    if nbf != nbf2 {
        bail!("overlap must be square");
    }
    if input.p_alpha.dim() != (nbf, nbf) || input.p_beta.dim() != (nbf, nbf) {
        bail!("density matrix size mismatch");
    }

    let la = LinAlg::new(Backend::Auto)?;
    let s = &input.overlap;
    let p_alpha = &input.p_alpha;
    let p_beta = &input.p_beta;
    let p_total = p_alpha + p_beta;

    let ps = la.matmul(&p_total, s);
    let ps_a = la.matmul(p_alpha, s);
    let ps_b = la.matmul(p_beta, s);

    let mut pop = vec![0.0f64; nat];
    let mut pop_a = vec![0.0f64; nat];
    let mut pop_b = vec![0.0f64; nat];
    for mu in 0..nbf {
        let at = input.ao_to_atom[mu];
        pop[at] += ps[(mu, mu)];
        pop_a[at] += ps_a[(mu, mu)];
        pop_b[at] += ps_b[(mu, mu)];
    }

    let mut mu_total = [0.0_f64; 3];
    let mut mu_el = [0.0_f64; 3];
    let mut mu_alpha = [0.0_f64; 3];
    let mut mu_beta = [0.0_f64; 3];
    for a in 0..nat {
        let r = input.atom_coords_bohr[a];
        let q = input.atom_z[a] - pop[a];
        mu_total[0] += q * r[0];
        mu_total[1] += q * r[1];
        mu_total[2] += q * r[2];

        mu_el[0] -= pop[a] * r[0];
        mu_el[1] -= pop[a] * r[1];
        mu_el[2] -= pop[a] * r[2];

        mu_alpha[0] -= pop_a[a] * r[0];
        mu_alpha[1] -= pop_a[a] * r[1];
        mu_alpha[2] -= pop_a[a] * r[2];

        mu_beta[0] -= pop_b[a] * r[0];
        mu_beta[1] -= pop_b[a] * r[1];
        mu_beta[2] -= pop_b[a] * r[2];
    }
    let mu_nuc = nuclear_dipole(&input.atom_z, &input.atom_coords_bohr);
    let mu_spin = [
        mu_alpha[0] - mu_beta[0],
        mu_alpha[1] - mu_beta[1],
        mu_alpha[2] - mu_beta[2],
    ];

    Ok(build_result(
        mu_el, mu_nuc, mu_total, mu_alpha, mu_beta, mu_spin,
    ))
}

fn nuclear_dipole(z: &[f64], coords_bohr: &[[f64; 3]]) -> [f64; 3] {
    let mut mu = [0.0_f64; 3];
    for (za, r) in z.iter().zip(coords_bohr.iter()) {
        mu[0] += za * r[0];
        mu[1] += za * r[1];
        mu[2] += za * r[2];
    }
    mu
}

fn build_result(
    mu_el: [f64; 3],
    mu_nuc: [f64; 3],
    mu_total: [f64; 3],
    mu_alpha: [f64; 3],
    mu_beta: [f64; 3],
    mu_spin: [f64; 3],
) -> DipoleMoment {
    let mu_total_norm = norm3(mu_total);
    DipoleMoment {
        mu_el,
        mu_nuc,
        mu_total,
        mu_alpha,
        mu_beta,
        mu_spin,
        mu_total_norm,
        mu_total_debye: [
            mu_total[0] * AU_TO_DEBYE,
            mu_total[1] * AU_TO_DEBYE,
            mu_total[2] * AU_TO_DEBYE,
        ],
        mu_total_norm_debye: mu_total_norm * AU_TO_DEBYE,
    }
}

fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}
