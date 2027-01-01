//! Initial-density generators for restricted closed-shell Hartree-Fock.
//!
//! An initial guess is deliberately kept separate from the SCF iteration. The
//! routines in this file may diagonalize small atomic problems or project
//! orbitals between Gaussian bases, but they never build an RHF Fock matrix and
//! never alter the convergence history.

use std::collections::HashMap;

use anyhow::{bail, Context, Result};
use ndarray::Array2;

use crate::hamiltonian::xtb_hamiltonian::gfn1_rhf_projection_data;
use crate::integrals::kinetic::kinetic_ao_pair;
use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::integrals::nuclear::nuclear_ao_pair_single_nucleus;
use crate::integrals::overlap::overlap_ao_pair;
use crate::lowdin_gendiag::{diag_in_orthonormal_basis_with_linalg, lowdin_orthogonalizer};
use crate::molecule::{AODataFlat, Molecule};
use crate::numeric::linalg::{Backend, LinAlg};

use super::matrices::{build_fock_matrix_with_exact_exchange_fraction, closed_shell_density};
use super::options::{RhfBasisRepresentation, RhfInitialGuess, RhfOptions};

/// Coefficients, one-particle energies, and spin-summed occupations belonging
/// to a collection of atom-centered orbitals.
struct AtomicOrbitals {
    coefficients: Array2<f64>,
    energies: Vec<f64>,
    occupations: Vec<f64>,
}

/// Constructs the requested first density in the target molecular AO basis.
pub(crate) fn build_initial_density(
    molecule: &Molecule,
    overlap: &Array2<f64>,
    core_hamiltonian: &Array2<f64>,
    orthogonalizer: &Array2<f64>,
    electron_count: usize,
    options: &RhfOptions,
) -> Result<Array2<f64>> {
    // A supplied density wins over any constructed guess: the caller has a
    // better one than this function can build, which in molecular dynamics is
    // the previous step's converged density.
    if let Some(density) = &options.initial_density {
        let n = overlap.nrows();
        anyhow::ensure!(
            density.dim() == (n, n),
            "the supplied initial density is {:?} but the basis has {n} functions; a density from \
             another basis cannot be reused",
            density.dim()
        );
        return Ok(density.clone());
    }

    let linalg = LinAlg::new(Backend::Auto)
        .context("failed to initialize linear algebra for the RHF initial guess")?;

    match options.initial_guess {
        RhfInitialGuess::CoreHamiltonian => core_hamiltonian_density(
            &linalg,
            core_hamiltonian,
            orthogonalizer,
            electron_count / 2,
        ),
        RhfInitialGuess::DiagonalAtomicDensity => {
            let atomic = atomic_orbitals(
                &linalg,
                &molecule.ao_data_flat,
                overlap,
                molecule,
                electron_count,
                options.overlap_eigenvalue_floor,
            )?;
            let full = density_with_occupations(&atomic.coefficients, &atomic.occupations)?;
            diagonal_part_with_electron_count(&full, overlap, electron_count)
        }
        RhfInitialGuess::SuperpositionAtomicDensity => superposition_of_atomic_scf_densities(
            &linalg,
            molecule,
            overlap,
            electron_count,
            options,
        ),
        RhfInitialGuess::MinimalBasisProjection => projected_minimal_atomic_density(
            &linalg,
            molecule,
            overlap,
            orthogonalizer,
            electron_count,
            options,
        ),
        RhfInitialGuess::Huckel => huckel_density(
            &linalg,
            molecule,
            overlap,
            orthogonalizer,
            electron_count,
            options,
        ),
        RhfInitialGuess::Gfn1Xtb => projected_gfn1_density(
            &linalg,
            molecule,
            overlap,
            orthogonalizer,
            electron_count,
            options.overlap_eigenvalue_floor,
        ),
    }
}

/// Reproduces the historical Behemoth guess by occupying molecular core
/// Hamiltonian eigenvectors.
fn core_hamiltonian_density(
    linalg: &LinAlg,
    core_hamiltonian: &Array2<f64>,
    orthogonalizer: &Array2<f64>,
    occupied_orbitals: usize,
) -> Result<Array2<f64>> {
    let (_, coefficients) =
        diag_in_orthonormal_basis_with_linalg(linalg, core_hamiltonian, orthogonalizer, 1)
            .context("failed to diagonalize the RHF core Hamiltonian for the initial guess")?;
    closed_shell_density(&coefficients, occupied_orbitals)
}

/// Builds neutral-atom orbitals in their molecular positions while omitting
/// every other nucleus. Orbitals on each atom are obtained from its isolated
/// one-electron Hamiltonian and receive spherically averaged occupations over
/// degenerate shells.
///
/// This is a deterministic local approximation to an atomic SCF density. It
/// has the important structural properties of SAD: correct neutral-atom shell
/// populations, fractional open-shell occupations, and no interatomic density
/// blocks before the molecular SCF starts.
fn atomic_orbitals(
    linalg: &LinAlg,
    aos: &[AODataFlat],
    overlap: &Array2<f64>,
    molecule: &Molecule,
    electron_count: usize,
    overlap_floor: f64,
) -> Result<AtomicOrbitals> {
    let number_of_aos = aos.len();
    if overlap.dim() != (number_of_aos, number_of_aos) {
        bail!("atomic initial guess received an inconsistent overlap matrix");
    }

    let mut coefficients = Array2::<f64>::zeros((number_of_aos, number_of_aos));
    let mut energies = vec![0.0; number_of_aos];
    let mut occupations = vec![0.0; number_of_aos];
    let mut column_offset = 0usize;

    for atom_index in 0..molecule.natoms {
        let indices = aos
            .iter()
            .enumerate()
            .filter_map(|(index, ao)| (ao.atomindex == atom_index).then_some(index))
            .collect::<Vec<_>>();
        if indices.is_empty() {
            bail!(
                "atomic initial guess found no basis functions on atom {}",
                atom_index + 1
            );
        }

        let count = indices.len();
        let mut atomic_overlap = Array2::<f64>::zeros((count, count));
        let mut atomic_hamiltonian = Array2::<f64>::zeros((count, count));
        let center = molecule.atom[atom_index].coord;
        let nuclear_charge = molecule.atom[atom_index].effective_nuclear_charge() as f64;
        // The atomic guess uses the same ECP as the molecular Hamiltonian.
        // Removing the other atoms preserves the local Cartesian basis order.
        let atomic_ecp = if molecule.atom[atom_index].ecp.is_some() {
            Some(crate::integrals::ecp::matrix(&free_atom_molecule(molecule, atom_index))?)
        } else { None };

        for local_mu in 0..count {
            let mu = indices[local_mu];
            let ao_mu = &aos[mu];
            for local_nu in 0..=local_mu {
                let nu = indices[local_nu];
                let ao_nu = &aos[nu];
                let s = overlap[(mu, nu)];
                let h = kinetic_ao_pair(
                    &ao_mu.lquant,
                    &ao_nu.lquant,
                    &ao_mu.exps,
                    &ao_nu.exps,
                    &ao_mu.coeffs,
                    &ao_nu.coeffs,
                    &ao_mu.center,
                    &ao_nu.center,
                ) + nuclear_ao_pair_single_nucleus(
                    &ao_mu.lquant,
                    &ao_nu.lquant,
                    &ao_mu.exps,
                    &ao_nu.exps,
                    &ao_mu.coeffs,
                    &ao_nu.coeffs,
                    &ao_mu.center,
                    &ao_nu.center,
                    &center,
                    nuclear_charge,
                );
                atomic_overlap[(local_mu, local_nu)] = s;
                atomic_overlap[(local_nu, local_mu)] = s;
                let h = h + atomic_ecp.as_ref().map_or(0.0, |v| v[(local_mu, local_nu)]);
                atomic_hamiltonian[(local_mu, local_nu)] = h;
                atomic_hamiltonian[(local_nu, local_mu)] = h;
            }
        }

        let atomic_orthogonalizer = lowdin_orthogonalizer(&atomic_overlap, overlap_floor)
            .with_context(|| {
                format!(
                    "failed to orthogonalize atom {} for the initial guess",
                    atom_index + 1
                )
            })?;
        let (atomic_energies, atomic_coefficients) = diag_in_orthonormal_basis_with_linalg(
            linalg,
            &atomic_hamiltonian,
            &atomic_orthogonalizer,
            1,
        )
        .with_context(|| {
            format!(
                "failed to diagonalize atom {} for the initial guess",
                atom_index + 1
            )
        })?;

        let atomic_occupations = fractional_atomic_occupations(
            atomic_energies
                .as_slice()
                .expect("atomic eigenvalues are contiguous"),
            molecule.atom[atom_index].effective_nuclear_charge() as usize,
        )?;

        for local_column in 0..count {
            let global_column = column_offset + local_column;
            energies[global_column] = atomic_energies[local_column];
            occupations[global_column] = atomic_occupations[local_column];
            for local_row in 0..count {
                coefficients[(indices[local_row], global_column)] =
                    atomic_coefficients[(local_row, local_column)];
            }
        }
        column_offset += count;
    }

    adjust_occupations_to_electron_count(&energies, &mut occupations, electron_count)?;
    Ok(AtomicOrbitals {
        coefficients,
        energies,
        occupations,
    })
}

/// Assigns equal occupations inside numerically degenerate atomic shells.
fn fractional_atomic_occupations(energies: &[f64], electron_count: usize) -> Result<Vec<f64>> {
    if electron_count > 2 * energies.len() {
        bail!("atomic basis cannot hold {electron_count} electrons");
    }
    let mut occupations = vec![0.0; energies.len()];
    let mut remaining = electron_count as f64;
    let mut first = 0usize;
    while first < energies.len() && remaining > 0.0 {
        let mut end = first + 1;
        let tolerance = 1.0e-7 * energies[first].abs().max(1.0);
        while end < energies.len() && (energies[end] - energies[first]).abs() <= tolerance {
            end += 1;
        }
        let group_size = end - first;
        let group_capacity = 2.0 * group_size as f64;
        let assigned = remaining.min(group_capacity);
        let occupation = assigned / group_size as f64;
        occupations[first..end].fill(occupation);
        remaining -= assigned;
        first = end;
    }
    Ok(occupations)
}

/// Corrects the neutral-atom occupation sum for a molecular charge while
/// changing frontier atomic orbitals first.
fn adjust_occupations_to_electron_count(
    energies: &[f64],
    occupations: &mut [f64],
    electron_count: usize,
) -> Result<()> {
    let mut difference = electron_count as f64 - occupations.iter().sum::<f64>();
    if difference.abs() < 1.0e-12 {
        return Ok(());
    }
    let mut order = (0..energies.len()).collect::<Vec<_>>();
    if difference > 0.0 {
        order.sort_by(|&a, &b| energies[a].total_cmp(&energies[b]));
        for index in order {
            let change = difference.min(2.0 - occupations[index]);
            occupations[index] += change;
            difference -= change;
            if difference <= 1.0e-12 {
                return Ok(());
            }
        }
    } else {
        order.sort_by(|&a, &b| energies[b].total_cmp(&energies[a]));
        for index in order {
            let change = (-difference).min(occupations[index]);
            occupations[index] -= change;
            difference += change;
            if difference >= -1.0e-12 {
                return Ok(());
            }
        }
    }
    bail!("atomic initial guess could not assign the requested electron count")
}

/// Forms a symmetric density from arbitrary spin-summed orbital occupations.
fn density_with_occupations(
    coefficients: &Array2<f64>,
    occupations: &[f64],
) -> Result<Array2<f64>> {
    let (number_of_aos, number_of_orbitals) = coefficients.dim();
    if occupations.len() != number_of_orbitals {
        bail!("initial-guess occupations and coefficients have inconsistent dimensions");
    }
    let mut density = Array2::<f64>::zeros((number_of_aos, number_of_aos));
    for mu in 0..number_of_aos {
        for nu in 0..=mu {
            let mut value = 0.0;
            for orbital in 0..number_of_orbitals {
                value += occupations[orbital]
                    * coefficients[(mu, orbital)]
                    * coefficients[(nu, orbital)];
            }
            density[(mu, nu)] = value;
            density[(nu, mu)] = value;
        }
    }
    Ok(density)
}

/// Retains a diagonal AO population guess and restores the requested value of
/// trace P S after the off-diagonal atomic blocks are discarded.
fn diagonal_part_with_electron_count(
    density: &Array2<f64>,
    overlap: &Array2<f64>,
    electron_count: usize,
) -> Result<Array2<f64>> {
    let number_of_aos = density.nrows();
    let mut diagonal = Array2::<f64>::zeros((number_of_aos, number_of_aos));
    let mut current_electrons = 0.0;
    for mu in 0..number_of_aos {
        diagonal[(mu, mu)] = density[(mu, mu)];
        current_electrons += density[(mu, mu)] * overlap[(mu, mu)];
    }
    if current_electrons <= 0.0 {
        bail!("diagonal atomic guess has zero electron population");
    }
    diagonal *= electron_count as f64 / current_electrons;
    Ok(diagonal)
}

/// Builds the source molecule used for MINAO-like and Huckel guesses.
fn minimal_basis_molecule(molecule: &Molecule, basis_name: &str) -> Result<Molecule> {
    let mut minimal = molecule.clone().basis(basis_name);
    minimal.flatten_atom_orbital_info_for_hamiltonian();
    if minimal.ao_data_flat.is_empty() {
        bail!("minimal initial-guess basis {basis_name} contains no functions");
    }
    Ok(minimal)
}

/// A minimal-atomic-orbital guess projects occupied free-atom orbitals into
/// the calculation basis using a user-selected minimal Gaussian basis.
fn projected_minimal_atomic_density(
    linalg: &LinAlg,
    molecule: &Molecule,
    target_overlap: &Array2<f64>,
    target_orthogonalizer: &Array2<f64>,
    electron_count: usize,
    options: &RhfOptions,
) -> Result<Array2<f64>> {
    let minimal = minimal_basis_molecule(molecule, &options.initial_guess_minimal_basis)?;
    let source_overlap = overlap_matrix_from_aos(&minimal.ao_data_flat);
    let atomic = atomic_orbitals(
        linalg,
        &minimal.ao_data_flat,
        &source_overlap,
        &minimal,
        electron_count,
        options.overlap_eigenvalue_floor,
    )?;
    let cross_overlap = cross_overlap_matrix(&molecule.ao_data_flat, &minimal.ao_data_flat);
    let (projected, occupations) = project_orbitals(
        linalg,
        target_overlap,
        target_orthogonalizer,
        &cross_overlap,
        &atomic.coefficients,
        &atomic.occupations,
        options.overlap_eigenvalue_floor,
    )?;
    density_with_occupations(&projected, &occupations)
}

/// Constructs an extended-Huckel molecular guess from isolated minimal atomic
/// orbitals. The off-diagonal Wolfsberg-Helmholtz element is
/// one half K times the orbital-energy sum times the orbital overlap.
fn huckel_density(
    linalg: &LinAlg,
    molecule: &Molecule,
    target_overlap: &Array2<f64>,
    target_orthogonalizer: &Array2<f64>,
    electron_count: usize,
    options: &RhfOptions,
) -> Result<Array2<f64>> {
    let minimal = minimal_basis_molecule(molecule, &options.initial_guess_minimal_basis)?;
    let source_overlap = overlap_matrix_from_aos(&minimal.ao_data_flat);
    let atomic = atomic_orbitals(
        linalg,
        &minimal.ao_data_flat,
        &source_overlap,
        &minimal,
        electron_count,
        options.overlap_eigenvalue_floor,
    )?;

    let atomic_overlap = atomic
        .coefficients
        .t()
        .dot(&source_overlap.dot(&atomic.coefficients));
    let number_of_orbitals = atomic.energies.len();
    let mut huckel = Array2::<f64>::zeros((number_of_orbitals, number_of_orbitals));
    const WOLFSBERG_HELMHOLTZ_K: f64 = 1.75;
    for mu in 0..number_of_orbitals {
        huckel[(mu, mu)] = atomic.energies[mu];
        for nu in 0..mu {
            let value = 0.5
                * WOLFSBERG_HELMHOLTZ_K
                * (atomic.energies[mu] + atomic.energies[nu])
                * atomic_overlap[(mu, nu)];
            huckel[(mu, nu)] = value;
            huckel[(nu, mu)] = value;
        }
    }
    let huckel_orthogonalizer =
        lowdin_orthogonalizer(&atomic_overlap, options.overlap_eigenvalue_floor)
            .context("failed to orthogonalize the minimal atomic orbitals for Huckel guess")?;
    let (_, huckel_coefficients) =
        diag_in_orthonormal_basis_with_linalg(linalg, &huckel, &huckel_orthogonalizer, 1)
            .context("failed to diagonalize the extended-Huckel initial Hamiltonian")?;
    let source_coefficients = atomic.coefficients.dot(&huckel_coefficients);
    let mut occupations = vec![0.0; number_of_orbitals];
    occupations[..electron_count / 2].fill(2.0);
    if electron_count % 2 == 1 {
        occupations[electron_count / 2] = 1.0;
    }

    let cross_overlap = cross_overlap_matrix(&molecule.ao_data_flat, &minimal.ao_data_flat);
    let (projected, occupations) = project_orbitals(
        linalg,
        target_overlap,
        target_orthogonalizer,
        &cross_overlap,
        &source_coefficients,
        &occupations,
        options.overlap_eigenvalue_floor,
    )?;
    density_with_occupations(&projected, &occupations)
}

/// Projects GFN1 valence orbitals and augments them with the missing all-electron
/// core orbitals obtained from isolated atoms in the target Gaussian basis.
fn projected_gfn1_density(
    linalg: &LinAlg,
    molecule: &Molecule,
    target_overlap: &Array2<f64>,
    target_orthogonalizer: &Array2<f64>,
    electron_count: usize,
    overlap_floor: f64,
) -> Result<Array2<f64>> {
    let projection = gfn1_rhf_projection_data(molecule, &molecule.ao_data_flat)
        .context("failed to construct the GFN1-xTB RHF initial guess")?;
    let (projected_valence, valence_occupations) = project_orbitals(
        linalg,
        target_overlap,
        target_orthogonalizer,
        &projection.cross_overlap,
        &projection.coefficients,
        &projection.occupations,
        overlap_floor,
    )?;

    let atomic = atomic_orbitals(
        linalg,
        &molecule.ao_data_flat,
        target_overlap,
        molecule,
        electron_count,
        overlap_floor,
    )?;
    let valence_electrons = valence_occupations.iter().sum::<f64>().round() as usize;
    if valence_electrons > electron_count || (electron_count - valence_electrons) % 2 != 0 {
        bail!("GFN1 valence electron count is incompatible with all-electron RHF");
    }
    let core_orbitals = (electron_count - valence_electrons) / 2;

    let mut atomic_order = (0..atomic.energies.len()).collect::<Vec<_>>();
    atomic_order.sort_by(|&a, &b| atomic.energies[a].total_cmp(&atomic.energies[b]));
    let total_columns = core_orbitals + projected_valence.ncols();
    let mut combined = Array2::<f64>::zeros((target_overlap.nrows(), total_columns));
    let mut occupations = vec![2.0; core_orbitals];
    for (column, &atomic_column) in atomic_order.iter().take(core_orbitals).enumerate() {
        combined
            .column_mut(column)
            .assign(&atomic.coefficients.column(atomic_column));
    }
    for column in 0..projected_valence.ncols() {
        combined
            .column_mut(core_orbitals + column)
            .assign(&projected_valence.column(column));
    }
    occupations.extend(valence_occupations);

    let combined = metric_orthonormalize(linalg, target_overlap, &combined, overlap_floor)?;
    density_with_occupations(&combined, &occupations)
}

/// Projects occupied source orbitals by solving the target-basis least-squares
/// problem and then symmetrically orthonormalizing their target metric.
pub(crate) fn project_orbitals(
    linalg: &LinAlg,
    target_overlap: &Array2<f64>,
    target_orthogonalizer: &Array2<f64>,
    cross_overlap: &Array2<f64>,
    source_coefficients: &Array2<f64>,
    source_occupations: &[f64],
    overlap_floor: f64,
) -> Result<(Array2<f64>, Vec<f64>)> {
    if source_coefficients.ncols() != source_occupations.len() {
        bail!("source orbitals and occupations have inconsistent dimensions");
    }
    let retained = source_occupations
        .iter()
        .enumerate()
        .filter_map(|(index, &occupation)| (occupation > 1.0e-10).then_some(index))
        .collect::<Vec<_>>();
    let mut occupied_source = Array2::<f64>::zeros((source_coefficients.nrows(), retained.len()));
    let mut occupations = Vec::with_capacity(retained.len());
    for (new_column, &old_column) in retained.iter().enumerate() {
        occupied_source
            .column_mut(new_column)
            .assign(&source_coefficients.column(old_column));
        occupations.push(source_occupations[old_column]);
    }

    let right_hand_side = linalg.matmul(cross_overlap, &occupied_source);
    let projected = linalg.matmul(
        target_orthogonalizer,
        &linalg.matmul(&target_orthogonalizer.t().to_owned(), &right_hand_side),
    );
    let projected = metric_orthonormalize(linalg, target_overlap, &projected, overlap_floor)?;
    Ok((projected, occupations))
}

/// Applies symmetric orthonormalization to a rectangular orbital block.
fn metric_orthonormalize(
    linalg: &LinAlg,
    overlap: &Array2<f64>,
    coefficients: &Array2<f64>,
    overlap_floor: f64,
) -> Result<Array2<f64>> {
    let metric = coefficients.t().dot(&overlap.dot(coefficients));
    let inverse_sqrt = lowdin_orthogonalizer(&metric, overlap_floor)
        .context("projected initial-guess orbitals are linearly dependent")?;
    Ok(linalg.matmul(coefficients, &inverse_sqrt))
}

/// Builds an overlap matrix directly from arbitrary Gaussian AO records.
fn overlap_matrix_from_aos(aos: &[AODataFlat]) -> Array2<f64> {
    let mut overlap = Array2::<f64>::zeros((aos.len(), aos.len()));
    for mu in 0..aos.len() {
        for nu in 0..=mu {
            let value = overlap_between_aos(&aos[mu], &aos[nu]);
            overlap[(mu, nu)] = value;
            overlap[(nu, mu)] = value;
        }
    }
    overlap
}

/// Builds target-by-source overlaps used in every orbital projection.
pub(crate) fn cross_overlap_matrix(
    target: &[AODataFlat],
    source: &[AODataFlat],
) -> Array2<f64> {
    let mut overlap = Array2::<f64>::zeros((target.len(), source.len()));
    for mu in 0..target.len() {
        for nu in 0..source.len() {
            overlap[(mu, nu)] = overlap_between_aos(&target[mu], &source[nu]);
        }
    }
    overlap
}

#[inline]
fn overlap_between_aos(left: &AODataFlat, right: &AODataFlat) -> f64 {
    overlap_ao_pair(
        &left.lquant,
        &right.lquant,
        &left.exps,
        &right.exps,
        &left.coeffs,
        &right.coeffs,
        &left.center,
        &right.center,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fractional_carbon_atom_has_spherical_open_p_shell() {
        let energies = [-11.0, -1.0, -0.4, -0.4, -0.4];
        let occupations = fractional_atomic_occupations(&energies, 6).unwrap();
        assert_eq!(occupations[0], 2.0);
        assert_eq!(occupations[1], 2.0);
        for &occupation in &occupations[2..] {
            assert!((occupation - 2.0 / 3.0).abs() < 1.0e-14);
        }
    }

    #[test]
    fn charged_occupation_adjustment_changes_frontier_orbitals() {
        let energies = [-2.0, -1.0, 0.5];
        let mut occupations = vec![2.0, 2.0, 0.0];
        adjust_occupations_to_electron_count(&energies, &mut occupations, 3).unwrap();
        assert_eq!(occupations, vec![2.0, 1.0, 0.0]);
    }

    #[test]
    fn native_spherical_sad_survives_the_cartesian_storage_round_trip() {
        let linalg = LinAlg::new(Backend::Pure).unwrap();
        let options = RhfOptions {
            basis_representation: RhfBasisRepresentation::Spherical,
            ..RhfOptions::default()
        };
        for (element, electrons) in [("C", 6), ("O", 8), ("Cl", 17)] {
            let mut molecule = Molecule::new(&format!(
                "1
atom
{element} 0 0 0
"
            ))
            .basis("def2-svp");
            let overlap = molecule.build_overlap_matrix();
            let basis = MolecularSphericalBasis::new(&molecule);
            let density =
                converged_free_atom_density_impl(&linalg, &molecule, 0, &options, true).unwrap();
            let population = density
                .iter()
                .zip(overlap.iter())
                .map(|(d, s)| d * s)
                .sum::<f64>();
            assert!(
                (population - electrons as f64).abs() < 1e-8,
                "{element}: wrong native SAD population {population}"
            );
            let spherical_overlap = basis.transform_operator(&overlap).unwrap();
            let projected = basis
                .project_initial_density(&density, &spherical_overlap, electrons)
                .unwrap();
            let back = basis.back_transform_density(&projected).unwrap();
            let difference = back
                .iter()
                .zip(density.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                difference < 1e-9,
                "{element}: pure-space round trip changed SAD by {difference}"
            );
        }
    }
}

/// Largest number of cycles allowed for one spherically averaged free-atom solve.
const FREE_ATOM_MAX_ITERATIONS: usize = 60;

/// Density RMS change accepted as a converged free-atom guess density.
const FREE_ATOM_DENSITY_TOLERANCE: f64 = 1.0e-7;

/// Fraction of the previous free-atom density retained in each cycle.
const FREE_ATOM_DAMPING: f64 = 0.4;

/// Superposes converged spherically averaged neutral free-atom densities.
///
/// Each distinct element is solved once with a fractionally occupied,
/// spin-restricted free-atom SCF that includes the atomic Coulomb and exchange
/// interaction, and the converged block is then placed on the diagonal of the
/// molecular density. The screening this introduces is the difference between
/// this guess and [`atomic_orbitals`], which diagonalizes a bare-nucleus
/// one-electron atom and therefore leaves the valence orbitals unshielded.
fn superposition_of_atomic_scf_densities(
    linalg: &LinAlg,
    molecule: &Molecule,
    overlap: &Array2<f64>,
    electron_count: usize,
    options: &RhfOptions,
) -> Result<Array2<f64>> {
    let number_of_aos = molecule.ao_data_flat.len();
    if overlap.dim() != (number_of_aos, number_of_aos) {
        bail!("superposition initial guess received an inconsistent overlap matrix");
    }

    let mut density = Array2::<f64>::zeros((number_of_aos, number_of_aos));
    let mut solved: HashMap<(u8, u8, usize, String), Array2<f64>> = HashMap::new();

    for atom_index in 0..molecule.natoms {
        let indices = molecule
            .ao_data_flat
            .iter()
            .enumerate()
            .filter_map(|(index, ao)| (ao.atomindex == atom_index).then_some(index))
            .collect::<Vec<_>>();
        if indices.is_empty() {
            bail!(
                "superposition initial guess found no basis functions on atom {}",
                atom_index + 1
            );
        }

        // Different elements may share Zeff under different ECPs. Retain true
        // chemical identity as well as valence charge and selected basis.
        let key = (molecule.atom[atom_index].nproton,
            molecule.atom[atom_index].effective_nuclear_charge(), indices.len(),
            molecule.atom[atom_index].basis.name.clone());
        if !solved.contains_key(&key) {
            let block = converged_free_atom_density(linalg, molecule, atom_index, options)
                .with_context(|| {
                    format!(
                        "failed to solve the free-atom guess for element {}",
                        molecule.atom[atom_index].element
                    )
                })?;
            solved.insert(key.clone(), block);
        }

        let block = &solved[&key];
        if block.dim() != (indices.len(), indices.len()) {
            bail!(
                "free-atom guess for element {} produced {} functions but the molecule has {}",
                molecule.atom[atom_index].element,
                block.nrows(),
                indices.len()
            );
        }
        for (local_row, &mu) in indices.iter().enumerate() {
            for (local_column, &nu) in indices.iter().enumerate() {
                density[(mu, nu)] += block[(local_row, local_column)];
            }
        }
    }

    rescale_density_to_electron_count(&mut density, overlap, electron_count)?;
    Ok(density)
}

/// Solves one neutral free atom with spherically averaged fractional occupations.
///
/// The atom keeps the basis it carries inside the molecule, so a mixed
/// atom-wise basis stays consistent with the molecular AO ordering. Failure to
/// reach [`FREE_ATOM_DENSITY_TOLERANCE`] is not an error: the last density is
/// still a screened guess and is far closer to the molecular solution than a
/// bare-nucleus one.
fn converged_free_atom_density(
    linalg: &LinAlg,
    molecule: &Molecule,
    atom_index: usize,
    options: &RhfOptions,
) -> Result<Array2<f64>> {
    let use_spherical = options.basis_representation == RhfBasisRepresentation::Spherical;
    converged_free_atom_density_impl(linalg, molecule, atom_index, options, use_spherical)
}

fn converged_free_atom_density_impl(
    linalg: &LinAlg,
    molecule: &Molecule,
    atom_index: usize,
    options: &RhfOptions,
    use_spherical: bool,
) -> Result<Array2<f64>> {
    let mut free_atom = free_atom_molecule(molecule, atom_index);
    let electron_count = molecule.atom[atom_index].effective_nuclear_charge() as usize;

    let cartesian_overlap = free_atom.build_overlap_matrix();
    let cartesian_core =
        &free_atom.build_kinetic_matrix() + &free_atom.build_nuclear_attraction_matrix();
    // Solve the free atom in the actual requested basis, without extra
    // Cartesian trace components in a pure-spherical calculation. Return
    // its density in Cartesian storage for the existing initial-guess API.
    let spherical_basis = use_spherical.then(|| MolecularSphericalBasis::new(&free_atom));
    let (overlap, core_hamiltonian, electron_repulsion_integrals) =
        if let Some(basis) = &spherical_basis {
            let mut integrals =
                free_atom.prepare_hybrid_obara_saika_integrals(0.0, options.eri_shell_screening);
            (
                basis.transform_operator(&cartesian_overlap)?,
                basis.transform_operator(&cartesian_core)?,
                integrals.build_packed_eri_spherical(),
            )
        } else {
            (
                cartesian_overlap,
                cartesian_core,
                free_atom.build_packed_eri(),
            )
        };
    let orthogonalizer = lowdin_orthogonalizer(&overlap, options.overlap_eigenvalue_floor)
        .context("failed to orthogonalize the free-atom guess basis")?;
    let finish = |density: Array2<f64>| -> Result<Array2<f64>> {
        if let Some(basis) = &spherical_basis {
            basis.back_transform_density(&density)
        } else {
            Ok(density)
        }
    };

    let mut density = {
        let (energies, coefficients) =
            diag_in_orthonormal_basis_with_linalg(linalg, &core_hamiltonian, &orthogonalizer, 1)
                .context("failed to diagonalize the free-atom core Hamiltonian")?;
        let occupations = fractional_atomic_occupations(
            energies
                .as_slice()
                .expect("free-atom eigenvalues are contiguous"),
            electron_count,
        )?;
        density_with_occupations(&coefficients, &occupations)?
    };

    for _ in 0..FREE_ATOM_MAX_ITERATIONS {
        let fock = build_fock_matrix_with_exact_exchange_fraction(
            &core_hamiltonian,
            &density,
            &electron_repulsion_integrals,
            1.0,
        )?;
        let (energies, coefficients) =
            diag_in_orthonormal_basis_with_linalg(linalg, &fock, &orthogonalizer, 1)
                .context("failed to diagonalize a free-atom Fock matrix")?;
        let occupations = fractional_atomic_occupations(
            energies
                .as_slice()
                .expect("free-atom eigenvalues are contiguous"),
            electron_count,
        )?;
        let updated = density_with_occupations(&coefficients, &occupations)?;
        let change = density_rms_difference(&density, &updated);
        if change < FREE_ATOM_DENSITY_TOLERANCE {
            return finish(updated);
        }
        density = &updated * (1.0 - FREE_ATOM_DAMPING) + &density * FREE_ATOM_DAMPING;
    }

    finish(density)
}

/// Extracts one atom, at the origin, keeping the basis it carries in the molecule.
fn free_atom_molecule(molecule: &Molecule, atom_index: usize) -> Molecule {
    let mut free_atom = molecule.clone();
    let mut atom = molecule.atom[atom_index].clone();
    atom.coord = [0.0, 0.0, 0.0];

    free_atom.name = format!("{}-free-atom", atom.element);
    free_atom.natoms = 1;
    free_atom.mass = vec![atom.mass];
    free_atom.xyz = vec![[0.0, 0.0, 0.0]];
    free_atom.atom = vec![atom];
    free_atom.charge = 0;
    free_atom.multi = 1;
    free_atom.ao_labels.clear();
    free_atom.mocoeff.clear();
    free_atom.moenergy.clear();
    free_atom.moocc.clear();
    free_atom.flatten_atom_orbital_info_for_hamiltonian();
    free_atom
}

/// Restores the requested value of trace P S after neutral blocks are summed.
fn rescale_density_to_electron_count(
    density: &mut Array2<f64>,
    overlap: &Array2<f64>,
    electron_count: usize,
) -> Result<()> {
    let electrons = density
        .iter()
        .zip(overlap.iter())
        .map(|(&population, &metric)| population * metric)
        .sum::<f64>();
    if electrons <= 1.0e-12 {
        bail!("superposition initial guess produced an empty density");
    }
    *density *= electron_count as f64 / electrons;
    Ok(())
}

/// Root mean square difference used by the free-atom convergence test.
fn density_rms_difference(old: &Array2<f64>, new: &Array2<f64>) -> f64 {
    let count = old.len().max(1) as f64;
    (old.iter()
        .zip(new.iter())
        .map(|(&a, &b)| (a - b) * (a - b))
        .sum::<f64>()
        / count)
        .sqrt()
}
