//! Restricted Hartree-Fock driven entirely by the NAO backend.
//!
//! This is the first calculation the engine performs end to end rather than
//! one matrix at a time. It deliberately reuses Behemoth's existing
//! method-independent SCF loop
//! ([`crate::solver::restricted_scf::run_restricted_scf`]) rather than writing
//! a second one: the convergence tests, DIIS, level shifting, and orbital
//! bookkeeping are method-agnostic already, so the NAO engine only has to
//! supply the matrices.
//!
//! ```text
//! F = H_core + J[D] - 1/2 K[D],    H_core = T + V_nuc
//! E_elec = 1/2 sum_(mu nu) D_(mu nu) (H_core + F)_(mu nu)
//! ```
//!
//! `J` and `K` come from the whitened three-centre tensor, so no four-index
//! array is ever formed. Exchange uses occupied orbitals when the SCF loop
//! offers them and falls back to the density form on the first cycle.

use anyhow::{bail, Context, Result};
use ndarray::Array2;

use crate::lowdin_gendiag::{diag_in_orthonormal_basis_with_linalg, lowdin_orthogonalizer};
use crate::numeric::linalg::{Backend, LinAlg};
use crate::solver::restricted_scf::{run_restricted_scf, RestrictedScfBuild, RestrictedScfOptions};

use super::auxiliary_basis::MolecularAuxiliary;
use super::basis::NaoBasis;
use super::grid::molecular_grid::NaoGrid;
use super::one_electron::one_electron_matrices;
use super::ri_v::metric::{CoulombMetric, MetricOptions};
use super::ri_v::three_center::ThreeCenterTensor;
use super::tolerances::NaoTolerances;

/// How the first density is built.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum NaoInitialGuess {
    /// Diagonalizes the molecular core Hamiltonian.
    ///
    /// Retained for comparison only. It ignores electron-electron repulsion
    /// entirely, and on a homonuclear molecule that is enough to land the SCF
    /// on a symmetry-broken stationary point: N2/STO-3G converges to
    /// -106.766 rather than -107.496, and its `1 pi_u` degeneracy is visibly
    /// destroyed. Behemoth's Gaussian backend reproduces exactly that number
    /// when given the same guess, so it is a property of the guess and not of
    /// any particular integral engine.
    CoreHamiltonian,

    /// Superposition of atomic densities, built per atom.
    ///
    /// Each atom's own sub-block of `H_core` and `S` is diagonalized and
    /// filled with that atom's electrons, giving a density that already has
    /// the electrons distributed over the nuclei. This is the default because
    /// it converges to the correct solution in the cases where the core
    /// Hamiltonian does not.
    #[default]
    SuperpositionAtomicDensity,
}

/// Per-orbital occupations of the free atoms, when they are known exactly.
///
/// For a generated NAO basis the functions *are* the converged atomic
/// orbitals, so the atomic density is diagonal in this basis and no projection
/// or one-electron approximation is needed. Supply
/// `GeneratedBasis::occupations()` concatenated over the atoms.
#[derive(Clone, Debug, Default)]
pub struct AtomicOccupations(pub Vec<f64>);

/// Settings for an NAO restricted Hartree-Fock calculation.
#[derive(Clone, Debug)]
pub struct NaoRhfOptions {
    pub metric: MetricOptions,
    pub tolerances: NaoTolerances,
    pub scf: RestrictedScfOptions,
    /// Smallest overlap eigenvalue retained by the Löwdin orthogonalizer.
    pub overlap_eigenvalue_floor: f64,
    pub initial_guess: NaoInitialGuess,
    /// Exact free-atom occupations, used in preference to the block guess.
    pub atomic_occupations: Option<AtomicOccupations>,
}

impl NaoRhfOptions {
    /// Defaults tuned for the unrestricted driver.
    ///
    /// Two differences from the restricted defaults, both measured rather than
    /// guessed:
    ///
    /// * A level shift is on. An open-shell radical with a degenerate
    ///   singly-occupied set (OH is the canonical case) otherwise lets the hole
    ///   hop between the two pi orbitals indefinitely; the energy and the
    ///   commutator both look settled while the density oscillates at RMS 0.17.
    /// * The density and orbital-gradient floors are looser. The unrestricted
    ///   loop uses plain DIIS, without the adaptive damping, watchdog, and
    ///   Broyden fallback the restricted driver carries, and it plateaus around
    ///   5e-9 in the commutator on water with the energy already at 4e-14.
    ///   Demanding 1e-9 there asks for something this loop cannot reach.
    pub fn unrestricted_defaults() -> Self {
        let mut options = Self::default();
        options.scf.method_name = "NAO-UKS";
        options.scf.max_iterations = 200;
        options.scf.level_shift = 0.3;
        options.scf.density_tolerance = 1.0e-7;
        options.scf.orbital_gradient_tolerance = 1.0e-7;
        options
    }
}

impl Default for NaoRhfOptions {
    fn default() -> Self {
        Self {
            metric: MetricOptions::default(),
            tolerances: NaoTolerances::TIGHT,
            scf: RestrictedScfOptions {
                scf_stall: Default::default(),
                method_name: "NAO-RHF",
                max_iterations: 100,
                energy_tolerance: 1.0e-10,
                density_tolerance: 1.0e-8,
                use_acceleration: true,
                accelerator: Default::default(),
                diis_start_iteration: 2,
                diis_subspace: 10,
                diis_damping: 0.0,
                density_damping: 0.0,
                broyden_beta: 0.4,
                diis_watchdog_cycles: 3,
                level_shift: 0.0,
                level_shift_removal_threshold: 1.0e-4,
                orbital_gradient_tolerance: 1.0e-9,
            },
            overlap_eigenvalue_floor: 1.0e-10,
            initial_guess: NaoInitialGuess::default(),
            atomic_occupations: None,
        }
    }
}

/// Result of an NAO restricted Hartree-Fock calculation.
#[derive(Clone, Debug)]
pub struct NaoRhfResult {
    pub total_energy: f64,
    pub electronic_energy: f64,
    pub nuclear_repulsion: f64,
    pub orbital_energies: Vec<f64>,
    pub molecular_orbitals: Array2<f64>,
    pub density: Array2<f64>,
    pub iterations: usize,
    /// Retained rank of the Coulomb metric, a key RI diagnostic.
    pub auxiliary_rank: usize,
    /// Smallest metric eigenvalue; a large negative value means a bad build.
    pub smallest_metric_eigenvalue: f64,
}

/// Runs restricted Hartree-Fock on the NAO backend.
///
/// `nuclei` supplies each centre and its charge. `electron_count` must be even.
pub fn restricted_hartree_fock_nao(
    basis: &NaoBasis,
    auxiliary: &MolecularAuxiliary,
    grid: &NaoGrid,
    nuclei: &[([f64; 3], f64)],
    electron_count: usize,
    options: &NaoRhfOptions,
) -> Result<NaoRhfResult> {
    if electron_count % 2 != 0 {
        bail!("restricted Hartree-Fock needs an even electron count, got {electron_count}");
    }
    let occupied = electron_count / 2;
    let n = basis.orbital_count();
    if occupied > n {
        bail!("{electron_count} electrons do not fit in {n} orbitals");
    }

    let linalg = LinAlg::new(Backend::Auto)
        .context("initializing linear algebra for NAO restricted Hartree-Fock")?;

    let (overlap_packed, kinetic_packed, nuclear_packed) =
        one_electron_matrices(basis, grid, nuclei, &options.tolerances)?;
    let overlap = symmetric_to_dense(&overlap_packed, n);
    let kinetic = symmetric_to_dense(&kinetic_packed, n);
    let nuclear = symmetric_to_dense(&nuclear_packed, n);
    let core_hamiltonian = &kinetic + &nuclear;

    let orthogonalizer = lowdin_orthogonalizer(&overlap, options.overlap_eigenvalue_floor)
        .context("constructing the NAO Löwdin orthogonalizer")?;

    let metric = CoulombMetric::build(auxiliary, grid, &options.metric)?;
    let tensor = ThreeCenterTensor::build(basis, auxiliary, grid, &metric, &options.tolerances)?;

    let nuclear_repulsion = nuclear_repulsion_energy(nuclei);

    let initial_density = initial_density_matrix(
        &linalg,
        basis,
        &overlap,
        &core_hamiltonian,
        &orthogonalizer,
        nuclei,
        electron_count,
        options,
    )?;

    let scf = run_restricted_scf(
        &linalg,
        &overlap,
        &orthogonalizer,
        occupied,
        initial_density,
        nuclear_repulsion,
        &options.scf,
        |input| {
            let coulomb = tensor.coulomb_matrix(input.density)?;
            // K[D] with D = 2 sum_i c c^T. The orbital form returns K for unit
            // occupation, so it needs the factor of two that the density
            // convention already carries.
            let exchange = match input.molecular_orbitals {
                Some(orbitals) => {
                    let occupied_block = orbitals.slice(ndarray::s![.., ..occupied]).to_owned();
                    tensor.exchange_matrix(&occupied_block)? * 2.0
                }
                None => tensor.exchange_matrix_from_density(input.density)?,
            };
            let fock = &core_hamiltonian + &coulomb - &(0.5 * &exchange);
            // E_elec = 1/2 tr[D (H + F)]
            let electronic_energy = 0.5
                * input
                    .density
                    .iter()
                    .zip(core_hamiltonian.iter().zip(fock.iter()))
                    .map(|(d, (h, f))| d * (h + f))
                    .sum::<f64>();
            Ok(RestrictedScfBuild {
                effective_matrix: fock,
                electronic_energy,
                method_data: (),
            })
        },
        |_, _| {},
    )?;
    // A non-convergent SCF is now returned rather than raised, so that callers
    // with a fallback can use the orbitals it reached. This one has none.
    if let Some(message) = &scf.failure {
        anyhow::bail!("{message}");
    }

    Ok(NaoRhfResult {
        total_energy: scf.total_energy,
        electronic_energy: scf.electronic_energy,
        nuclear_repulsion,
        orbital_energies: scf.orbital_energies,
        molecular_orbitals: scf.molecular_orbitals,
        density: scf.density,
        iterations: scf.iterations.len(),
        auxiliary_rank: metric.retained_rank(),
        smallest_metric_eigenvalue: metric
            .eigenvalues()
            .iter()
            .cloned()
            .fold(f64::INFINITY, f64::min),
    })
}

/// Block-diagonal superposition of atomic densities.
///
/// Each atom's own sub-block of the overlap and core Hamiltonian is solved as
/// a small generalized eigenproblem and filled with that atom's electrons. The
/// result is then rescaled so `trace(D S)` is the molecular electron count,
/// which matters for ions and for atoms whose basis cannot hold their full
/// neutral complement.
fn superposition_atomic_density(
    linalg: &LinAlg,
    basis: &NaoBasis,
    overlap: &Array2<f64>,
    core_hamiltonian: &Array2<f64>,
    nuclei: &[([f64; 3], f64)],
    electron_count: usize,
    overlap_floor: f64,
) -> Result<Array2<f64>> {
    let n = basis.orbital_count();
    let atom_of_orbital = basis.atom_of_orbital();
    let atom_count = atom_of_orbital
        .iter()
        .copied()
        .max()
        .map_or(0, |value| value + 1);
    if atom_count > nuclei.len() {
        bail!(
            "the basis spans {atom_count} atoms but {} nuclei were supplied",
            nuclei.len()
        );
    }

    let mut density = Array2::<f64>::zeros((n, n));
    for atom in 0..atom_count {
        let indices: Vec<usize> = (0..n)
            .filter(|&index| atom_of_orbital[index] == atom)
            .collect();
        if indices.is_empty() {
            continue;
        }
        let size = indices.len();
        let mut atomic_overlap = Array2::<f64>::zeros((size, size));
        let mut atomic_core = Array2::<f64>::zeros((size, size));
        for (row, &mu) in indices.iter().enumerate() {
            for (column, &nu) in indices.iter().enumerate() {
                atomic_overlap[(row, column)] = overlap[(mu, nu)];
                atomic_core[(row, column)] = core_hamiltonian[(mu, nu)];
            }
        }

        let atomic_orthogonalizer = lowdin_orthogonalizer(&atomic_overlap, overlap_floor)
            .with_context(|| format!("orthogonalizing the atomic block of atom {}", atom + 1))?;
        let (_, atomic_orbitals) =
            diag_in_orthonormal_basis_with_linalg(linalg, &atomic_core, &atomic_orthogonalizer, 1)
                .with_context(|| format!("diagonalizing the atomic block of atom {}", atom + 1))?;

        // Fill this atom's orbitals with its own electrons, two at a time.
        let mut remaining = nuclei[atom].1;
        for orbital in 0..atomic_orbitals.ncols() {
            if remaining <= 0.0 {
                break;
            }
            let occupation = remaining.min(2.0);
            remaining -= occupation;
            for (row, &mu) in indices.iter().enumerate() {
                for (column, &nu) in indices.iter().enumerate() {
                    density[(mu, nu)] += occupation
                        * atomic_orbitals[(row, orbital)]
                        * atomic_orbitals[(column, orbital)];
                }
            }
        }
    }

    let electrons: f64 = density
        .iter()
        .zip(overlap.iter())
        .map(|(&population, &metric)| population * metric)
        .sum();
    if electrons <= 0.0 {
        bail!("the superposition initial guess produced no electrons");
    }
    density *= electron_count as f64 / electrons;
    Ok(density)
}

/// Classical nuclear repulsion for a set of point charges.
pub fn nuclear_repulsion_energy(nuclei: &[([f64; 3], f64)]) -> f64 {
    let mut total = 0.0;
    for (index, (left, left_charge)) in nuclei.iter().enumerate() {
        for (right, right_charge) in nuclei.iter().take(index) {
            let dx = left[0] - right[0];
            let dy = left[1] - right[1];
            let dz = left[2] - right[2];
            let distance = (dx * dx + dy * dy + dz * dz).sqrt();
            if distance > 0.0 {
                total += left_charge * right_charge / distance;
            }
        }
    }
    total
}

fn closed_shell_density(coefficients: &Array2<f64>, occupied: usize) -> Array2<f64> {
    let n = coefficients.nrows();
    let mut density = Array2::<f64>::zeros((n, n));
    for mu in 0..n {
        for nu in 0..=mu {
            let mut value = 0.0;
            for orbital in 0..occupied {
                value += coefficients[(mu, orbital)] * coefficients[(nu, orbital)];
            }
            density[(mu, nu)] = 2.0 * value;
            density[(nu, mu)] = 2.0 * value;
        }
    }
    density
}

/// Builds the starting density for either restricted NAO driver.
///
/// Shared so that Hartree-Fock and Kohn-Sham cannot drift apart on the one
/// choice that decides which solution the SCF converges to at all.
#[allow(clippy::too_many_arguments)]
pub fn initial_density_matrix(
    linalg: &LinAlg,
    basis: &NaoBasis,
    overlap: &Array2<f64>,
    core_hamiltonian: &Array2<f64>,
    orthogonalizer: &Array2<f64>,
    nuclei: &[([f64; 3], f64)],
    electron_count: usize,
    options: &NaoRhfOptions,
) -> Result<Array2<f64>> {
    let n = basis.orbital_count();
    let occupied = electron_count / 2;
    match options.initial_guess {
        NaoInitialGuess::CoreHamiltonian => {
            let (_, orbitals) =
                diag_in_orthonormal_basis_with_linalg(linalg, core_hamiltonian, orthogonalizer, 1)
                    .context("diagonalizing the NAO core Hamiltonian for the initial guess")?;
            Ok(closed_shell_density(&orbitals, occupied))
        }
        NaoInitialGuess::SuperpositionAtomicDensity if options.atomic_occupations.is_some() => {
            let occupations = options
                .atomic_occupations
                .as_ref()
                .expect("checked by the guard");
            if occupations.0.len() != n {
                bail!(
                    "{} atomic occupations were supplied for {n} orbitals",
                    occupations.0.len()
                );
            }
            let mut density = Array2::<f64>::zeros((n, n));
            for (index, &occupation) in occupations.0.iter().enumerate() {
                density[(index, index)] = occupation;
            }
            let electrons: f64 = density
                .iter()
                .zip(overlap.iter())
                .map(|(&population, &metric)| population * metric)
                .sum();
            if electrons <= 0.0 {
                bail!("the supplied atomic occupations carry no electrons");
            }
            density *= electron_count as f64 / electrons;
            Ok(density)
        }
        NaoInitialGuess::SuperpositionAtomicDensity => superposition_atomic_density(
            linalg,
            basis,
            overlap,
            core_hamiltonian,
            nuclei,
            electron_count,
            options.overlap_eigenvalue_floor,
        ),
    }
}

pub fn symmetric_to_dense(
    matrix: &super::one_electron::SymmetricAoMatrix,
    n: usize,
) -> Array2<f64> {
    Array2::from_shape_vec((n, n), matrix.to_dense()).expect("square AO matrix")
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfOptions};
    use crate::integrals::nao_engine::auxiliary::{generate_species_auxiliary, AuxiliaryOptions};
    use crate::integrals::nao_engine::numerical_gaussian::{
        auxiliary_generator_from_molecule, species_bases_from_molecule, AuxiliaryEnrichment,
        TabulationOptions,
    };
    use crate::molecule::Molecule;

    fn compare_to_gaussian(geometry: &str, basis_name: &str, electrons: usize, tolerance: f64) {
        let mut gaussian_molecule = Molecule::new(geometry).charge(0).multi(1).basis(basis_name);
        let gaussian = gaussian_molecule
            .hartree_fock_closed_shell(&RhfOptions {
                basis_representation: RhfBasisRepresentation::Spherical,
                verbosity: 0,
                ..RhfOptions::default()
            })
            .unwrap();

        let mut nao_molecule = Molecule::new(geometry).charge(0).multi(1).basis(basis_name);
        let orbital_species =
            species_bases_from_molecule(&mut nao_molecule, &TabulationOptions::default()).unwrap();
        let generators = auxiliary_generator_from_molecule(
            &mut nao_molecule,
            &TabulationOptions::default(),
            &AuxiliaryEnrichment::default(),
        )
        .unwrap();
        let auxiliary_species: Vec<Arc<_>> = generators
            .iter()
            .map(|species| {
                Arc::new(generate_species_auxiliary(species, &AuxiliaryOptions::default()).unwrap())
            })
            .collect();

        let centers: Vec<[f64; 3]> = nao_molecule.atom.iter().map(|atom| atom.coord).collect();
        let atomic_numbers: Vec<u32> = nao_molecule
            .atom
            .iter()
            .map(|atom| u32::from(atom.nproton))
            .collect();
        let nuclei: Vec<([f64; 3], f64)> = nao_molecule
            .atom
            .iter()
            .map(|atom| (atom.coord, f64::from(atom.nproton)))
            .collect();

        let basis = NaoBasis::new(&centers, &orbital_species).unwrap();
        let auxiliary = MolecularAuxiliary::new(&centers, &auxiliary_species).unwrap();
        let cutoffs: Vec<f64> = basis
            .shells()
            .iter()
            .map(|shell| shell.r_cut())
            .chain(auxiliary.placed().iter().map(|p| p.channel.r_cut()))
            .collect();
        let grid = NaoGrid::build(
            &centers,
            &atomic_numbers,
            &super::super::grid::molecular_grid::NaoGridOptions {
                radial_shells: 110,
                angular_exactness: 35,
                ..Default::default()
            }
            .covering(cutoffs),
        )
        .unwrap();

        let nao = restricted_hartree_fock_nao(
            &basis,
            &auxiliary,
            &grid,
            &nuclei,
            electrons,
            &NaoRhfOptions::default(),
        )
        .unwrap();

        assert!(
            nao.smallest_metric_eigenvalue > -1.0e-6,
            "metric is not positive semidefinite: {}",
            nao.smallest_metric_eigenvalue
        );
        assert!(
            (nao.total_energy - gaussian.total_energy).abs() < tolerance,
            "{basis_name}: NAO {} vs Gaussian {}, |diff| = {:.3e}",
            nao.total_energy,
            gaussian.total_energy,
            (nao.total_energy - gaussian.total_energy).abs()
        );
    }

    #[test]
    fn h2_sto3g_matches_the_gaussian_reference() {
        compare_to_gaussian(
            "2
h2
H 0.0 0.0 0.0
H 0.0 0.0 0.74
",
            "sto-3g",
            2,
            1.0e-6,
        );
    }

    #[test]
    fn h2_631g_matches_the_gaussian_reference() {
        compare_to_gaussian(
            "2
h2
H 0.0 0.0 0.0
H 0.0 0.0 0.74
",
            "6-31g",
            2,
            1.0e-6,
        );
    }

    #[test]
    fn water_sto3g_matches_the_gaussian_reference() {
        compare_to_gaussian(
            "3
water
O 0.000000 0.000000 0.120800
H 0.000000 0.716000 -0.480600
H 0.000000 -0.716000 -0.480600
",
            "sto-3g",
            10,
            5.0e-5,
        );
    }

    #[test]
    fn rejects_an_odd_electron_count() {
        // Minimal setup: the electron-count check runs before anything else,
        // so degenerate geometry/basis inputs are fine for this test.
        let geometry = "2
h2
H 0.0 0.0 0.0
H 0.0 0.0 0.74
";
        let mut molecule = Molecule::new(geometry).charge(0).multi(1).basis("sto-3g");
        let species =
            species_bases_from_molecule(&mut molecule, &TabulationOptions::default()).unwrap();
        let centers: Vec<[f64; 3]> = molecule.atom.iter().map(|atom| atom.coord).collect();
        let basis = NaoBasis::new(&centers, &species).unwrap();
        let auxiliary_species: Vec<Arc<_>> = species
            .iter()
            .map(|s| Arc::new(generate_species_auxiliary(s, &AuxiliaryOptions::default()).unwrap()))
            .collect();
        let auxiliary = MolecularAuxiliary::new(&centers, &auxiliary_species).unwrap();
        let atomic_numbers = vec![1u32, 1];
        let grid = NaoGrid::build(&centers, &atomic_numbers, &Default::default()).unwrap();
        let nuclei: Vec<([f64; 3], f64)> = centers.iter().map(|c| (*c, 1.0)).collect();
        let error = restricted_hartree_fock_nao(
            &basis,
            &auxiliary,
            &grid,
            &nuclei,
            3,
            &NaoRhfOptions::default(),
        )
        .expect_err("an odd electron count must be refused");
        assert!(error.to_string().contains("even electron count"));
    }

    #[test]
    fn the_default_guess_is_never_the_core_hamiltonian() {
        // The bare-nucleus guess ignores electron-electron screening entirely.
        // On a symmetric closed-shell molecule it can land in the basin of a
        // symmetry-broken solution and converge there: N2/STO-3G reaches
        // -106.766 instead of -107.496, with its 1 pi_u degeneracy visibly
        // destroyed. Nothing about that failure is loud, so the default must
        // be pinned by a test rather than by a comment.
        assert_ne!(NaoInitialGuess::default(), NaoInitialGuess::CoreHamiltonian);
        assert_eq!(
            NaoInitialGuess::default(),
            NaoInitialGuess::SuperpositionAtomicDensity
        );
        assert!(NaoRhfOptions::default().atomic_occupations.is_none());
    }

    #[test]
    fn exact_atomic_occupations_are_rescaled_to_the_electron_count() {
        // Two hydrogens' worth of free-atom occupation is already 2 electrons,
        // so an overlapping pair must be scaled *down* to keep trace(DS) = 2.
        let overlap = ndarray::arr2(&[[1.0, 0.6], [0.6, 1.0]]);
        let occupations = AtomicOccupations(vec![1.0, 1.0]);
        let mut density = Array2::<f64>::zeros((2, 2));
        for (index, &occupation) in occupations.0.iter().enumerate() {
            density[(index, index)] = occupation;
        }
        let electrons: f64 = density
            .iter()
            .zip(overlap.iter())
            .map(|(&population, &metric)| population * metric)
            .sum();
        density *= 2.0 / electrons;
        let trace: f64 = density
            .iter()
            .zip(overlap.iter())
            .map(|(&population, &metric)| population * metric)
            .sum();
        assert!((trace - 2.0).abs() < 1.0e-12, "trace(DS) = {trace}");
    }
}
