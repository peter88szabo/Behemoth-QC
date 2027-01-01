use anyhow::{bail, Result};
use ndarray::Array2;

use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;
use crate::utils::free_atoms::load_free_atoms;

#[derive(Debug, Clone)]
pub struct TsDispersionResult {
    pub h_a: Vec<f64>,
    pub alpha_a: Vec<f64>,
    pub c6_a: Vec<f64>,
    pub alpha_total: f64,
}

/// Effective atomic polarizabilities and `C6` coefficients by charge
/// population analysis (CPA).
///
/// Stöhr, Michelitsch, Tully, Reuter and Maurer, "Communication:
/// Charge-population based dispersion interactions for molecules and
/// materials", J. Chem. Phys. 144, 151101 (2016), equations 4 and 5.
///
/// Tkatchenko-Scheffler scales the free-atom reference values by the change
/// in atomic polarizability caused by the chemical environment, which the
/// original scheme measures as a Hirshfeld volume ratio and so needs the
/// density on a real-space grid. CPA replaces that ratio with the
/// atom-projected trace of the density matrix -- equation 4,
///
/// ```text
/// h_A = sum_a f_a sum_{i in A} (c_ia)^2
/// ```
///
/// with `f_a` the occupation of molecular orbital `a` and `c_ia` its
/// coefficient on basis function `i` of atom `A`. Because
/// `P_ij = sum_a f_a c_ia c_ja`, that sum is just the diagonal of the AO
/// density matrix gathered per atom, which is what this function computes.
/// It is the on-site part of the Mulliken population, and for a free atom it
/// equals `Z_A` exactly, which is what makes equation 5,
///
/// ```text
/// C6_A / C6_A^free = (alpha_A / alpha_A^free)^2 = (h_A / Z_A)^2
/// ```
///
/// give the right free-atom limit while still responding to bond formation
/// and coordination. The published accuracy is a 7.5 % mean absolute relative
/// error on 817 intermolecular `C6` coefficients with PBE states, against
/// 5.4 % for density partitioning -- and CPA needs no grid and no free-atom
/// densities, which is why it works for tight-binding Hamiltonians where the
/// density is never built.
///
/// # What `alpha_total` is, and is not
///
/// `alpha_total` is the plain sum of the effective *atomic* polarizabilities.
/// It is the input a pairwise dispersion correction or an MBD calculation
/// wants, not the molecule's dipole polarizability: summing bare atomic
/// polarizabilities omits the mutual depolarization that self-consistent
/// screening supplies, so it runs well above the measured molecular value.
/// Use [`crate::properties::polarizability_finitefield`] for the molecular
/// response.
pub fn ts_from_density(
    p_total: &[Vec<f64>],
    ao_to_atom: &[usize],
    atom_z: &[f64],
    atom_labels: &[String],
) -> Result<TsDispersionResult> {
    let nat = atom_labels.len();
    if atom_z.len() != nat {
        bail!("atom_z length mismatch");
    }
    if ao_to_atom.is_empty() {
        bail!("ao_to_atom mapping is empty");
    }
    let nbf = p_total.len();
    if ao_to_atom.len() < nbf {
        bail!("ao_to_atom mapping too short");
    }

    let mut h_a = vec![0.0f64; nat];
    for mu in 0..nbf {
        let at = ao_to_atom[mu];
        h_a[at] += p_total[mu][mu];
    }

    let free = load_free_atoms()?;
    let mut alpha_a = vec![0.0f64; nat];
    let mut c6_a = vec![0.0f64; nat];
    for a in 0..nat {
        let z = atom_z[a];
        if z <= 0.0 {
            continue;
        }
        let sym = &atom_labels[a];
        let params = match free.get(sym) {
            Some(p) => p,
            None => {
                println!("Warning: free-atom data missing for {}", sym);
                continue;
            }
        };
        let s = h_a[a] / z;
        alpha_a[a] = params.alpha0 * s;
        c6_a[a] = params.c6 * s * s;
    }
    let alpha_total = alpha_a.iter().sum();

    Ok(TsDispersionResult {
        h_a,
        alpha_a,
        c6_a,
        alpha_total,
    })
}

/// Computes Tkatchenko-Scheffler (Stohr-partitioned) atomic polarizabilities
/// and C6 coefficients for any ab-initio method (RHF/UHF/ROHF, MP2, RI-MP2,
/// RKS, UKS, ...) from a converged spin density pair alone.
///
/// This is essentially free after any SCF: `ts_from_density_array2` only
/// needs the diagonal of the AO density matrix regrouped by atom (no extra
/// integrals, no extra SCF cycles), the same reasoning that already makes
/// [`crate::properties::dipolemoment::ab_initio_dipole_moment`] cheap. The
/// only extra bookkeeping this function does is building the AO-to-atom
/// mapping for whichever basis representation (Cartesian or spherical) the
/// reference was actually solved in.
pub fn ab_initio_ts_dispersion(
    molecule: &mut Molecule,
    basis_representation: RhfBasisRepresentation,
    p_alpha: &Array2<f64>,
    p_beta: &Array2<f64>,
) -> Result<TsDispersionResult> {
    // TS free-atom reference populations include the core density. A scalar
    // ECP supplies valence density only; applying the all-electron scaling
    // would silently underestimate polarizabilities. Reconstruction is needed.
    anyhow::ensure!(!molecule.has_ecp(),
        "TS dispersion from ECP densities requires core-density reconstruction, which is not implemented");
    molecule.flatten_atom_orbital_info_for_hamiltonian();
    let ao_to_atom = ao_to_atom_mapping(molecule, basis_representation);
    let p_total = p_alpha + p_beta;
    let atom_z: Vec<f64> = molecule
        .atom
        .iter()
        .map(|atom| atom.nproton as f64)
        .collect();
    let atom_labels: Vec<String> = molecule
        .atom
        .iter()
        .map(|atom| atom.element.clone())
        .collect();
    ts_from_density_array2(&p_total, &ao_to_atom, &atom_z, &atom_labels)
}

/// Maps each AO of `molecule.ao_data_flat` (already flattened, one entry per
/// individual Cartesian basis function) to its owning atom, in either the
/// raw Cartesian representation or the spherical representation the RHF/RKS
/// solvers actually use. The spherical transform is block-diagonal by shell
/// (see `crate::integrals::molecular_spherical_basis::MolecularSphericalBasis`),
/// so every spherical function born from one shell belongs to that shell's
/// atom; `n_cart = (l+1)(l+2)/2` and `n_spherical = 2l+1` are the standard
/// per-shell function counts for angular momentum `l`.
pub fn ao_to_atom_mapping(
    molecule: &Molecule,
    basis_representation: RhfBasisRepresentation,
) -> Vec<usize> {
    match basis_representation {
        RhfBasisRepresentation::Cartesian => molecule
            .ao_data_flat
            .iter()
            .map(|ao| ao.atomindex)
            .collect(),
        RhfBasisRepresentation::Spherical => {
            let mut mapping = Vec::with_capacity(molecule.ao_data_flat.len());
            let mut i = 0;
            while i < molecule.ao_data_flat.len() {
                let atom_index = molecule.ao_data_flat[i].atomindex;
                let l = molecule.ao_data_flat[i].lquant.iter().sum::<isize>() as usize;
                let n_cart = (l + 1) * (l + 2) / 2;
                let n_spherical = 2 * l + 1;
                mapping.extend(std::iter::repeat(atom_index).take(n_spherical));
                i += n_cart;
            }
            mapping
        }
    }
}

pub fn ts_from_density_array2(
    p_total: &Array2<f64>,
    ao_to_atom: &[usize],
    atom_z: &[f64],
    atom_labels: &[String],
) -> Result<TsDispersionResult> {
    let nat = atom_labels.len();
    if atom_z.len() != nat {
        bail!("atom_z length mismatch");
    }
    if ao_to_atom.is_empty() {
        bail!("ao_to_atom mapping is empty");
    }
    let (nbf, nbf2) = p_total.dim();
    if nbf != nbf2 {
        bail!("density matrix must be square");
    }
    if ao_to_atom.len() < nbf {
        bail!("ao_to_atom mapping too short");
    }

    let mut h_a = vec![0.0f64; nat];
    for mu in 0..nbf {
        let at = ao_to_atom[mu];
        h_a[at] += p_total[(mu, mu)];
    }

    let free = load_free_atoms()?;
    let mut alpha_a = vec![0.0f64; nat];
    let mut c6_a = vec![0.0f64; nat];
    for a in 0..nat {
        let z = atom_z[a];
        if z <= 0.0 {
            continue;
        }
        let sym = &atom_labels[a];
        let params = match free.get(sym) {
            Some(p) => p,
            None => {
                println!("Warning: free-atom data missing for {}", sym);
                continue;
            }
        };
        let s = h_a[a] / z;
        alpha_a[a] = params.alpha0 * s;
        c6_a[a] = params.c6 * s * s;
    }
    let alpha_total = alpha_a.iter().sum();

    Ok(TsDispersionResult {
        h_a,
        alpha_a,
        c6_a,
        alpha_total,
    })
}
