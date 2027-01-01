//! Fixed-density Hartree-Fock analogue of [`super::context::RoksContext`], for
//! low-spin ROHF.
//!
//! Every solver, the shell-specific generalized Fock combination, and the
//! exact orbital gradient ([`super::evaluator`], [`super::sgm`],
//! [`super::generalized_fock_diis`], [`super::bfgs`]) are already agnostic to
//! *how* a microstate's Fock matrices were built -- they only ever see
//! [`super::evaluator::MicrostateBuild`]. [`RoksContext`](super::context::RoksContext)
//! builds that per microstate with a Kohn-Sham exchange-correlation
//! integrator; this context builds it with plain Hartree-Fock exchange
//! instead (`exact_exchange_fraction = 1.0`, no XC term, no grid), reusing
//! the crate's existing fixed-density open-shell Fock builder
//! (`build_open_shell_focks_with_exact_exchange_fraction`, the same one
//! ordinary UHF uses inside its own SCF loop) rather than re-deriving the
//! Coulomb/exchange contraction independently.
//!
//! Nothing about the combinatorics, gradient, or solvers changes: low-spin
//! ROHF and low-spin ROKS are the *same* method applied to two different
//! one-electron Hamiltonians, exactly as ordinary ROHF and ROKS/DFT are.

use anyhow::{bail, Context, Result};
use ndarray::{Array2, Axis};

use crate::correlation::dft::uks::scf::nuclear_repulsion_energy;
use crate::hamiltonian::hartree_fock::scf::uhf::build_open_shell_focks_with_exact_exchange_fraction;
use crate::hamiltonian::hartree_fock::{
    HartreeFockTwoElectronMode, RhfBasisRepresentation, RhfEriAlgorithm, RhfOptions,
};
use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::molecule::Molecule;
use crate::molecule_integrals::PackedAoEri;
use crate::numeric::memory::{packed_eri_bytes, MemoryBudget};

use super::evaluator::{assemble, microstate_densities, MicrostateBuild, RoksEvaluation};
use super::spec::RoksStateSpec;

/// Prepared, geometry-fixed context for repeated low-spin ROHF evaluations.
pub struct RohfContext<'a> {
    _molecule: &'a Molecule,
    overlap: Array2<f64>,
    core_hamiltonian: Array2<f64>,
    packed_eris: Option<PackedAoEri>,
    nuclear_repulsion: f64,
}

/// Builds the packed AO ERI tensor for the requested algorithm/representation.
/// Mirrors [`super::super::rks::scf::build_packed_eris`] exactly, just reading
/// its inputs from [`RhfOptions`] instead of `RksOptions` (same fields).
fn build_packed_eris(
    molecule: &mut Molecule,
    options: &RhfOptions,
    spherical: bool,
) -> Result<PackedAoEri> {
    Ok(match options.eri_algorithm {
        RhfEriAlgorithm::McMurchieDavidson => molecule.build_packed_eri(),
        RhfEriAlgorithm::ObaraSaika => {
            let mut prepared = molecule.prepare_obara_saika_integrals(
                options.eri_screening_tolerance,
                options.eri_shell_screening,
            );
            if spherical {
                prepared.build_packed_eri_spherical()
            } else {
                prepared.build_packed_eri()
            }
        }
        RhfEriAlgorithm::HybridObaraSaika => {
            let mut prepared = molecule.prepare_hybrid_obara_saika_integrals(
                options.eri_screening_tolerance,
                options.eri_shell_screening,
            );
            if spherical {
                prepared.build_packed_eri_spherical()
            } else {
                prepared.build_packed_eri()
            }
        }
    })
}

impl<'a> RohfContext<'a> {
    /// Builds the context for `molecule` at the requested Hartree-Fock
    /// two-electron backend. Only `max_memory_mb`, `basis_representation`,
    /// `eri_algorithm`, and `two_electron_mode` are read from `options`; the
    /// SCF-loop fields (`max_iterations`, tolerances, `initial_guess`, ...)
    /// do not apply since no microstate here is independently optimized.
    pub fn new(molecule: &'a mut Molecule, options: &RhfOptions) -> Result<Self> {
        if molecule.ao_data_flat.is_empty() {
            bail!(
                "low-spin ROHF requires a molecule whose orbital info has been flattened; \
                 call `flatten_atom_orbital_info_for_hamiltonian` first"
            );
        }
        let spherical_basis = matches!(
            options.basis_representation,
            RhfBasisRepresentation::Spherical
        )
        .then(|| MolecularSphericalBasis::new(molecule));
        let cartesian_aos = molecule.ao_data_flat.len();
        let number_of_aos = spherical_basis
            .as_ref()
            .map(MolecularSphericalBasis::spherical_count)
            .unwrap_or(cartesian_aos);

        if matches!(
            options.two_electron_mode,
            HartreeFockTwoElectronMode::Rijk(_)
        ) {
            bail!("--two-electron rijk low-spin ROHF is not yet exposed; use exact");
        }
        let memory_budget = MemoryBudget::from_megabytes(options.max_memory_mb)?;
        let packed_bytes = match options.two_electron_mode {
            HartreeFockTwoElectronMode::Exact => {
                packed_eri_bytes(number_of_aos).context("ROHF packed ERI size overflow")?
            }
            HartreeFockTwoElectronMode::Rijk(_) => unreachable!("rejected above"),
        };
        if packed_bytes >= memory_budget.max_bytes() {
            bail!(
                "low-spin ROHF packed ERIs require {} MiB but max_memory_mb is {}",
                packed_bytes.div_ceil(1024 * 1024),
                options.max_memory_mb
            );
        }

        let cartesian_overlap = molecule.build_overlap_matrix();
        let cartesian_core =
            &molecule.build_kinetic_matrix() + &molecule.build_nuclear_attraction_matrix();
        let (overlap, core_hamiltonian) = match &spherical_basis {
            Some(basis) => (
                basis.transform_operator(&cartesian_overlap)?,
                basis.transform_operator(&cartesian_core)?,
            ),
            None => (cartesian_overlap, cartesian_core),
        };

        let packed_eris = matches!(options.two_electron_mode, HartreeFockTwoElectronMode::Exact)
            .then(|| build_packed_eris(molecule, options, spherical_basis.is_some()))
            .transpose()?;

        let nuclear_repulsion = nuclear_repulsion_energy(molecule)?;

        // Every mutable use (the packed-ERI build) is finished; hold the
        // molecule immutably for the remaining lifetime of the context.
        let molecule: &'a Molecule = molecule;
        Ok(Self {
            _molecule: molecule,
            overlap,
            core_hamiltonian,
            packed_eris,
            nuclear_repulsion,
        })
    }

    /// AO overlap matrix, for orthonormality checks and state-overlap
    /// diagnostics.
    pub fn overlap(&self) -> &Array2<f64> {
        &self.overlap
    }

    /// Number of AO basis functions.
    pub fn basis_size(&self) -> usize {
        self.overlap.len_of(Axis(0))
    }

    /// Evaluates the low-spin ROHF energy, shell operators, and exact
    /// orbital gradient at the supplied common spatial orbitals.
    ///
    /// One fixed-density Hartree-Fock build per microstate; none of them is
    /// individually self-consistent, exactly as for [`RoksContext`](super::context::RoksContext).
    pub fn evaluate(&self, orbitals: &Array2<f64>, spec: &RoksStateSpec) -> Result<RoksEvaluation> {
        if orbitals.len_of(Axis(0)) != self.basis_size() {
            bail!(
                "the orbital matrix has {} rows but the basis has {} functions",
                orbitals.len_of(Axis(0)),
                self.basis_size()
            );
        }
        let mut builds = Vec::with_capacity(spec.microstates.len());
        for (index, microstate) in spec.microstates.iter().enumerate() {
            let (alpha_density, beta_density) = microstate_densities(orbitals, spec, index)?;
            let (alpha_fock, beta_fock) =
                self.build_microstate_focks(&alpha_density, &beta_density)?;
            // Ordinary UHF electronic energy from one fixed density pair:
            // E = 1/2 ( Tr[P^a (h + F^a)] + Tr[P^b (h + F^b)] ), mirroring
            // `uhf_electronic_energy` (crate-private to `hamiltonian`, hence
            // reimplemented here rather than imported).
            let electronic_energy = 0.5
                * ((&alpha_density * &(&self.core_hamiltonian + &alpha_fock)).sum()
                    + (&beta_density * &(&self.core_hamiltonian + &beta_fock)).sum());
            builds.push(MicrostateBuild {
                weight: microstate.weight,
                electronic_energy,
                alpha_fock,
                beta_fock,
            });
        }
        assemble(orbitals, spec, builds, self.nuclear_repulsion)
    }

    fn build_microstate_focks(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
    ) -> Result<(Array2<f64>, Array2<f64>)> {
        build_open_shell_focks_with_exact_exchange_fraction(
            &self.core_hamiltonian,
            alpha_density,
            beta_density,
            self.packed_eris
                .as_ref()
                .expect("exact low-spin ROHF packed ERIs were prepared"),
            1.0,
        )
    }
}
