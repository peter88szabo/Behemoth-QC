//! Geometry-fixed setup for evaluating the real low-spin ROKS functional.
//!
//! Everything that depends only on the molecule and the method -- overlap, core
//! Hamiltonian, two-electron machinery, numerical grid, and the prepared
//! exchange-correlation integrator -- is built once and held here. Only the
//! orbital matrix changes as a solver iterates.
//!
//! # Why this exists as its own layer
//!
//! Every ROKS iteration needs one *fixed-density* spin-polarized build per
//! microstate. The existing UKS driver does that internally
//! ([`crate::correlation::dft::uks::scf::build_uks`]) but wraps it in its own
//! SCF loop and its own setup. Re-running that setup per microstate per
//! iteration would dominate the cost, so it is hoisted here.
//!
//! The one thing this deliberately does *not* do is call a UKS SCF: each
//! microstate is built once at the current common orbitals and never
//! individually optimized. Optimizing the microstates independently and then
//! combining their energies would be projected Delta-SCF, a different method.
//!
//! # Shared work across microstates
//!
//! Every microstate has the same *total* density (each open orbital stays
//! singly occupied; only which spin channel it sits in changes), so the core
//! Hamiltonian, nuclear repulsion, and the Coulomb matrix are common. Only the
//! spin decomposition -- exchange-correlation, and exact exchange for hybrids --
//! actually differs. The underlying builder is handed the two spin densities
//! and rediscovers the common total density itself, so that sharing happens
//! automatically rather than needing a special ROKS Coulomb path.

use std::cell::RefCell;

use anyhow::{bail, Context, Result};
use ndarray::{Array2, Axis};

use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::molecule::Molecule;
use crate::molecule_integrals::PackedAoEri;
use crate::numeric::memory::{packed_eri_bytes, MemoryBudget};

use super::super::molecular_grid::MolecularGrid;
use super::super::direct_fock::{uses_direct_fock, DirectDftFock, ExactTwoElectron};
use super::super::rks::scf::{build_packed_eris, prepare_rijk};
use crate::correlation::rijk::RiJkProvider;
use super::super::rks::{DftTwoElectronMode, RksOptions, RksTimings};
use super::super::uks::scf::{build_uks, nuclear_repulsion_energy, SpinXcDriver, UksBuild};
use super::evaluator::{assemble, microstate_densities, MicrostateBuild, RoksEvaluation};
use super::spec::RoksStateSpec;

/// Prepared, geometry-fixed context for repeated ROKS evaluations.
pub struct RoksContext<'a> {
    molecule: &'a Molecule,
    overlap: Array2<f64>,
    core_hamiltonian: Array2<f64>,
    packed_eris: Option<PackedAoEri>,
    direct: Option<DirectDftFock>,
    ri_jk: Option<RiJkProvider>,
    xc_integrator: Box<dyn SpinXcDriver>,
    nuclear_repulsion: f64,
    exact_exchange_fraction: f64,
    /// Mutable timing accumulator shared across fixed-density builds.
    scratch: RefCell<Scratch>,
}

struct Scratch {
    timings: RksTimings,
}

impl<'a> RoksContext<'a> {
    /// Builds the context for `molecule` at the requested method.
    ///
    /// `prepare_integrator` mirrors the UKS driver's own closure parameter, so
    /// any functional family the UKS code supports (LDA, GGA, meta-GGA, and
    /// their global hybrids) is available here without duplicating the
    /// integrator selection logic. `exact_exchange_fraction` must match the
    /// functional: nonzero selects the hybrid build path.
    pub(crate) fn new<P>(
        molecule: &'a mut Molecule,
        options: &RksOptions,
        exact_exchange_fraction: f64,
        prepare_integrator: P,
    ) -> Result<Self>
    where
        P: FnOnce(&Molecule, MolecularGrid, usize) -> Result<Box<dyn SpinXcDriver>>,
    {
        options.validate()?;
        anyhow::ensure!(options.corrected_grid.is_none(), "corrected XC grids require closed-shell RKS");
        if molecule.ao_data_flat.is_empty() {
            bail!(
                "low-spin ROKS requires a molecule whose orbital info has been flattened; \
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

        let memory_budget = MemoryBudget::from_megabytes(options.max_memory_mb)?;
        let direct = uses_direct_fock(options, number_of_aos, false)?;
        let packed_bytes = match options.two_electron_mode {
            DftTwoElectronMode::Exact if direct => 0,
            DftTwoElectronMode::Exact => {
                packed_eri_bytes(number_of_aos).context("ROKS packed ERI size overflow")?
            }
            DftTwoElectronMode::Rijk(_) => 0,
        };
        if packed_bytes >= memory_budget.max_bytes() {
            bail!(
                "low-spin ROKS packed ERIs require {} MiB but max_memory_mb is {}",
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

        let direct = direct.then(|| DirectDftFock::prepare(molecule, options)).transpose()?;
        let packed_eris = (matches!(options.two_electron_mode, DftTwoElectronMode::Exact)
            && direct.is_none())
            .then(|| build_packed_eris(molecule, options, spherical_basis.is_some()))
            .transpose()?;

        let ri_jk = prepare_rijk(molecule, options)?;
        let packed_bytes = packed_bytes
            + ri_jk.as_ref().map_or(Ok(0), RiJkProvider::resident_storage_bytes)?;

        let grid = MolecularGrid::build(molecule, &options.grid)?;
        let remaining_mb = (memory_budget.remaining_after(packed_bytes) / (1024 * 1024)).max(1);
        let xc_integrator = prepare_integrator(molecule, grid, remaining_mb)?;
        let nuclear_repulsion = nuclear_repulsion_energy(molecule)?;

        // Every mutable use (the packed-ERI build) is finished; hold the
        // molecule immutably for the remaining lifetime of the context.
        let molecule: &'a Molecule = molecule;
        Ok(Self {
            molecule,
            overlap,
            core_hamiltonian,
            packed_eris,
            direct,
            ri_jk,
            xc_integrator,
            nuclear_repulsion,
            exact_exchange_fraction,
            scratch: RefCell::new(Scratch {
                timings: RksTimings::default(),
            }),
        })
    }

    /// Builds the context for a GGA or hybrid-GGA functional specifically.
    ///
    /// A thin, fully public wrapper around [`RoksContext::new`] for the one
    /// functional family every external caller (in particular the
    /// `--method lowspin-roks` CLI path) actually needs: `new` itself stays
    /// `pub(crate)` because its `prepare_integrator` closure parameter names
    /// [`SpinXcDriver`], a crate-internal trait, so a caller outside this
    /// crate could not write that closure's return type even if `new` were
    /// public. This wrapper builds the closure internally instead, so
    /// nothing crate-internal needs to appear in the signature callers
    /// actually see. `functional` must be `Clone` because one instance is
    /// consumed per microstate build.
    pub fn new_gga<F>(
        molecule: &'a mut Molecule,
        options: &RksOptions,
        exact_exchange_fraction: f64,
        functional: F,
    ) -> Result<Self>
    where
        F: super::super::functionals::GgaFunctional + Clone + 'static,
    {
        anyhow::ensure!(!options.use_integral_direct_fock,
            "low-spin ROKS has no integral-direct Fock build; use stored integrals or more memory");
        if matches!(options.two_electron_mode, DftTwoElectronMode::Rijk(_)) {
            bail!("--two-electron rijk low-spin ROKS is not yet exposed; use exact");
        }
        Self::new_gga_determinant(molecule, options, exact_exchange_fraction, functional)
    }

    /// The same context for a single high-spin determinant, which also accepts
    /// RI-JK.
    pub(crate) fn new_gga_determinant<F>(
        molecule: &'a mut Molecule,
        options: &RksOptions,
        exact_exchange_fraction: f64,
        functional: F,
    ) -> Result<Self>
    where
        F: super::super::functionals::GgaFunctional + Clone + 'static,
    {
        let basis_representation = options.basis_representation;
        Self::new(
            molecule,
            options,
            exact_exchange_fraction,
            move |molecule, grid, memory_mb| {
                Ok(Box::new(super::super::PreparedGgaXcIntegrator::new(
                    molecule,
                    basis_representation,
                    grid,
                    functional.clone(),
                    memory_mb,
                )?) as Box<dyn SpinXcDriver>)
            },
        )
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

    /// Evaluates the ROKS energy, shell operators, and exact orbital gradient
    /// at the supplied common spatial orbitals.
    ///
    /// One fixed-density build per microstate; none of them is individually
    /// self-consistent, by design.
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
            let build = self.build_microstate(&alpha_density, &beta_density, None)?;
            builds.push(MicrostateBuild {
                weight: microstate.weight,
                electronic_energy: build.electronic_energy,
                alpha_fock: build.alpha_kohn_sham_matrix,
                beta_fock: build.beta_kohn_sham_matrix,
            });
        }
        assemble(orbitals, spec, builds, self.nuclear_repulsion)
    }

    pub(crate) fn nuclear_repulsion(&self) -> f64 {
        self.nuclear_repulsion
    }

    pub(crate) fn grid_point_count(&self) -> usize {
        self.xc_integrator.grid_point_count()
    }

    pub(crate) fn is_direct(&self) -> bool {
        self.direct.is_some()
    }

    /// Direct runs only: the next build adds no increments.
    pub(crate) fn force_complete_build(&self) {
        if let Some(direct) = &self.direct {
            direct.force_complete_build();
        }
    }

    /// Kohn-Sham matrices of two spin densities, `P_s = X_s X_s^T` over the
    /// first `columns[s]` columns of `X_s`. The columns may carry fractional
    /// occupations, so a guess density keeps its exact exchange with RI-JK.
    pub(crate) fn build_determinant(
        &self,
        densities: &[Array2<f64>; 2],
        factors: [&Array2<f64>; 2],
        columns: [usize; 2],
    ) -> Result<UksBuild> {
        let factors = (factors[0], columns[0], factors[1], columns[1]);
        self.build_microstate(&densities[0], &densities[1], Some(factors))
    }

    fn build_microstate(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        determinant: Option<(&Array2<f64>, usize, &Array2<f64>, usize)>,
    ) -> Result<UksBuild> {
        anyhow::ensure!(
            self.ri_jk.is_none() || self.exact_exchange_fraction == 0.0 || determinant.is_some(),
            "the RI-JK exchange of a hybrid functional needs the occupied orbitals"
        );
        let mut scratch = self.scratch.borrow_mut();
        let timings = &mut scratch.timings;
        build_uks(
            self.molecule,
            alpha_density,
            beta_density,
            &self.core_hamiltonian,
            ExactTwoElectron::select(self.packed_eris.as_ref(), self.direct.as_ref()),
            self.ri_jk.as_ref(),
            self.xc_integrator.as_ref(),
            // No orbital factorization for a microstate: the meta-GGA tau path that consumes it
            // expects a single determinant's own occupied orbitals, which is
            // not what a microstate of a common-orbital expansion has. The
            // density-only path is always correct, just slower for meta-GGAs.
            determinant,
            determinant.is_some(),
            self.exact_exchange_fraction,
            timings,
        )
    }

    /// Accumulated build timings, for reporting.
    pub fn timings(&self) -> RksTimings {
        self.scratch.borrow().timings.clone()
    }
}
