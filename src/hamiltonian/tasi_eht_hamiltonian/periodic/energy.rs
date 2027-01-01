//! Solving `H(k) C = S(k) C eps` over a mesh, and assembling the total energy.
//!
//! # Why the band energy *is* the electronic energy
//!
//! For a one-electron Hamiltonian, `C^dagger H C = eps` and
//! `P = sum_i n_i c_i c_i^dagger`, so
//!
//! ```text
//! E_elec = sum_k w_k tr[H(k) P(k)] = sum_k w_k sum_i n_ik eps_ik
//! ```
//!
//! exactly. There is no double-counting correction to subtract, because SEOEM
//! contains no Coulomb or exchange term whose energy would be counted twice.
//! This is what makes an extended-Hueckel band structure cheap: the weighted
//! sum over occupied bands *is* the answer.
//!
//! # Gamma takes the real route
//!
//! At `k = 0` every Bloch phase is one, so `S(Gamma)` and `H(Gamma)` are real
//! symmetric and the existing Loewdin route applies. That path was validated
//! first and is the cheaper one, so a Gamma-only mesh still uses it; the
//! complex solver is reached only when the mesh actually needs it. The two
//! agree at Gamma, which [`super::tests`] checks rather than assumes.
//!
//! # Metals
//!
//! Sharp occupations at a metallic Fermi surface make the energy jump as atoms
//! move. Fermi smearing removes that discontinuity, and the reported total is
//! then a free energy `E - T S`, which is the quantity whose derivative is the
//! force.

use anyhow::{bail, Result};
use ndarray::Array2;

use super::bloch::bloch_matrices;
use super::dispersion::{periodic_dispersion, populations_from_density};
use super::kpoints::{build_mesh, fold_time_reversal, KPoint, KPointMesh};
use super::matrices::gamma_point_matrices;
use super::occupations::{entropy_term, fill, Level};
use super::options::PeriodicTasiOptions;
use super::repulsion::periodic_repulsion_energy;
use crate::hamiltonian::tasi_eht_hamiltonian::slater_basis::TasiSlaterAo;
use crate::hamiltonian::tasi_eht_hamiltonian::TasiEhtParams;
use crate::molecule::Molecule;
use crate::numeric::complex_linalg::{solve_hermitian_generalized, Complex};
use crate::numeric::linalg::{Backend, LinAlg};
use crate::lowdin_gendiag::{diag_in_orthonormal_basis_with_linalg, lowdin_orthogonalizer};

/// The bands at one `k` point.
#[derive(Debug, Clone)]
pub struct KPointBands {
    pub point: KPoint,
    /// Band energies, ascending.
    pub energies: Vec<f64>,
    /// Coefficients, rows = AOs of the origin cell, columns = bands.
    pub coefficients: Array2<Complex>,
    /// Total occupation per band, in `0..=2`.
    pub occupations: Vec<f64>,
}

/// A periodic TASI single point.
#[derive(Debug, Clone)]
pub struct PeriodicTasiResult {
    /// Bands at every sampled `k`.
    pub bands: Vec<KPointBands>,
    /// The mesh that was sampled.
    pub mesh: KPointMesh,
    /// The chemical potential, hartree.
    pub fermi_level: f64,
    /// `sum_k w_k sum_i n_ik eps_ik`, the electronic energy.
    pub e_band: f64,
    /// Lattice-summed short-range repulsion.
    pub e_rep: f64,
    /// `-T S`, zero unless smearing is on.
    pub e_entropy: f64,
    /// Tkatchenko-Scheffler pair dispersion, zero when switched off.
    pub e_disp: f64,
    /// Per-atom populations of the origin cell, which set the TS parameters.
    pub populations: Vec<f64>,
    /// `e_band + e_rep + e_entropy + e_disp`, per unit cell.
    pub e_tot: f64,
    /// Electrons per unit cell.
    pub nelec: f64,
    /// The AO list of the origin cell.
    pub orbitals: Vec<TasiSlaterAo>,
    /// How many lattice images entered the overlap sum.
    pub image_count: usize,
    /// Basis functions surviving the Loewdin orthogonalization, worst `k`.
    ///
    /// Below `n_ao` the overlap has gone linearly dependent and combinations
    /// have been dropped. The energy is then computed in a *smaller* basis
    /// than at a neighbouring geometry, so the two are not comparable -- which
    /// matters to anything that compares energies across geometries, such as
    /// a relaxation.
    pub retained_orbitals: usize,
    /// `S(Gamma)` and `H(Gamma)`, present only for a Gamma-only mesh.
    pub gamma_matrices: Option<(Array2<f64>, Array2<f64>)>,
}

impl PeriodicTasiResult {
    /// The highest occupied and lowest unoccupied band energy across the mesh.
    ///
    /// `None` when every band is occupied or every band is empty.
    pub fn band_gap(&self) -> Option<f64> {
        let mut highest_occupied = f64::NEG_INFINITY;
        let mut lowest_empty = f64::INFINITY;
        for bands in &self.bands {
            for (energy, occupation) in bands.energies.iter().zip(&bands.occupations) {
                if *occupation > 1.0 {
                    highest_occupied = highest_occupied.max(*energy);
                } else {
                    lowest_empty = lowest_empty.min(*energy);
                }
            }
        }
        if highest_occupied.is_finite() && lowest_empty.is_finite() {
            Some(lowest_empty - highest_occupied)
        } else {
            None
        }
    }
}

/// Build the mesh this calculation asks for.
pub fn mesh_for(options: &PeriodicTasiOptions) -> Result<KPointMesh> {
    if options.kmesh == [1, 1, 1] {
        return Ok(KPointMesh::gamma_only());
    }
    let mesh = build_mesh(&options.lattice, options.kmesh, options.mesh_origin)?;
    Ok(if options.time_reversal {
        fold_time_reversal(&mesh)
    } else {
        mesh
    })
}

/// Periodic TASI total energy per unit cell.
///
/// `mol` carries the contents of one cell; `options` carries the cell, the
/// cutoffs and the sampling.
pub fn periodic_tasi_energy(
    mol: &Molecule,
    params: &TasiEhtParams,
    options: &PeriodicTasiOptions,
    tol: f64,
) -> Result<PeriodicTasiResult> {
    let electrons: isize = mol.atom.iter().map(|a| a.nproton as isize).sum::<isize>() - mol.charge;
    if electrons < 0 {
        bail!("invalid electron count per cell: sum(Z) - charge = {electrons}");
    }
    let nelec = electrons as f64;
    let mesh = mesh_for(options)?;

    // Solve at every k, keeping the real route when the mesh is Gamma only.
    let mut retained_orbitals = usize::MAX;
    let (mut bands, orbitals, image_count, gamma_matrices) = if mesh.is_gamma_only() {
        let matrices = gamma_point_matrices(mol, params, options)?;
        let linalg = LinAlg::new(Backend::Auto)?;
        // A cutoff that truncates the overlap tail inconsistently shows up here
        // as a near-singular metric rather than as a quietly wrong energy.
        let x = lowdin_orthogonalizer(&matrices.overlap, tol)?;
        retained_orbitals = x.ncols();
        let (energies, coefficients) =
            diag_in_orthonormal_basis_with_linalg(&linalg, &matrices.hamiltonian, &x, 1)?;
        let bands = vec![KPointBands {
            point: mesh.points[0],
            energies: energies.to_vec(),
            coefficients: coefficients.mapv(|value| Complex::new(value, 0.0)),
            occupations: Vec::new(),
        }];
        (
            bands,
            matrices.orbitals,
            matrices.image_count,
            Some((matrices.overlap, matrices.hamiltonian)),
        )
    } else {
        let matrices = bloch_matrices(mol, params, options, &mesh)?;
        let mut bands = Vec::with_capacity(mesh.points.len());
        for (index, point) in mesh.points.iter().enumerate() {
            let (energies, coefficients) = solve_hermitian_generalized(
                &matrices.hamiltonian[index],
                &matrices.overlap[index],
                tol,
            )?;
            retained_orbitals = retained_orbitals.min(coefficients.ncols());
            bands.push(KPointBands {
                point: *point,
                energies: energies.to_vec(),
                coefficients,
                occupations: Vec::new(),
            });
        }
        (bands, matrices.orbitals, matrices.image_count, None)
    };

    // The chemical potential is a property of the whole mesh, so every band at
    // every k is filled together.
    let levels: Vec<Level> = bands
        .iter()
        .flat_map(|at_k| {
            at_k.energies.iter().map(move |&energy| Level {
                energy,
                weight: at_k.point.weight,
            })
        })
        .collect();
    let filling = fill(&levels, nelec, options.temperature_k)?;
    let e_entropy = entropy_term(&levels, &filling.occupancy, options.temperature_k);

    let mut cursor = 0usize;
    let mut e_band = 0.0;
    for at_k in bands.iter_mut() {
        let count = at_k.energies.len();
        let occupancy = &filling.occupancy[cursor..cursor + count];
        at_k.occupations = occupancy.iter().map(|f| 2.0 * f).collect();
        for (energy, occupation) in at_k.energies.iter().zip(&at_k.occupations) {
            e_band += at_k.point.weight * occupation * energy;
        }
        cursor += count;
    }

    let e_rep = periodic_repulsion_energy(mol, params, options)?;

    // Dispersion is post-diagonalization: it depends on the density but the
    // density does not depend on it, so no self-consistency is needed.
    let ao_to_atom: Vec<usize> = orbitals.iter().map(|orbital| orbital.atom_index).collect();
    let origin_density = origin_cell_density(&bands);
    let populations = populations_from_density(&origin_density, &ao_to_atom, mol.atom.len());
    let e_disp = periodic_dispersion(mol, params, options, &populations)?
        .map_or(0.0, |result| result.energy);

    Ok(PeriodicTasiResult {
        bands,
        mesh,
        fermi_level: filling.fermi_level,
        e_band,
        e_rep,
        e_entropy,
        e_disp,
        populations,
        e_tot: e_band + e_rep + e_entropy + e_disp,
        nelec,
        orbitals,
        image_count,
        retained_orbitals,
        gamma_matrices,
    })
}

/// The origin-cell real-space density, `P(0, 0) = sum_k w_k P(k)`.
///
/// Only the diagonal is used downstream, and it is real because `P(k)` is
/// Hermitian at every `k`; the real part is taken so the caller never has to
/// think about a residual imaginary component from rounding.
pub(super) fn origin_cell_density(bands: &[KPointBands]) -> Array2<f64> {
    let nao = bands
        .first()
        .map(|at_k| at_k.coefficients.nrows())
        .unwrap_or(0);
    let mut density = Array2::<f64>::zeros((nao, nao));
    for at_k in bands {
        for (band, &occupation) in at_k.occupations.iter().enumerate() {
            if occupation.abs() < 1.0e-14 {
                continue;
            }
            let scale = at_k.point.weight * occupation;
            for mu in 0..nao {
                let left = at_k.coefficients[(mu, band)];
                for nu in 0..nao {
                    density[(mu, nu)] += scale * (left * at_k.coefficients[(nu, band)].conj()).re;
                }
            }
        }
    }
    density
}
