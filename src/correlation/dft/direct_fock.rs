//! Integral-direct, incremental Coulomb and exact-exchange builds for RKS/UKS.
//!
//! A Kohn-Sham matrix with a global fraction `a` of exact exchange is
//!
//!   F_s = h + J[P_alpha + P_beta] - a K[P_s] + V_xc,s ,
//!
//! or, for a closed shell with spin-summed density P,
//!
//!   F = h + J[P] - (a/2) K[P] + V_xc .
//!
//! Stored-integral drivers contract J and K from the packed four-centre AO
//! integrals, about n^4 bytes for n basis functions. The provider here stores
//! only the prepared shell pairs and a few n x n matrices, and recomputes the
//! screened shell quartets for every matrix, as integral-direct Hartree-Fock
//! does (Almlof, Faegri, Korsell, J. Comput. Chem. 3, 385 (1982)). J and K are
//! linear in the density, so each build uses the density *difference* (Haser,
//! Ahlrichs, J. Comput. Chem. 10, 104 (1989)); see
//! [`IncrementalFock`]. V_xc is not linear in the density and is always
//! integrated in full by the callers.
//!
//! Limitations: full-range Coulomb exchange only (range-separated functionals
//! need a second, attenuated integral set) and Obara-Saika-family engines only.
//! Methods that transform four-index integrals after the SCF cannot use a
//! direct reference, because no integrals are retained.

use std::cell::{Cell, RefCell};

use anyhow::{bail, ensure, Context, Result};
use ndarray::Array2;

use super::coulomb::{build_coulomb_matrix, CoulombBuild};
use super::rks::{DftTwoElectronMode, RksOptions};
use crate::correlation::rijk::{RiJkOptions, RiJkProvider};
use crate::hamiltonian::hartree_fock::scf::incremental_fock::IncrementalFock;
use crate::hamiltonian::hartree_fock::scf::{
    print_complete_rebuild_check, print_direct_build_counts,
};
use crate::hamiltonian::hartree_fock::{
    build_fock_matrix_with_exact_exchange_fraction,
    build_open_shell_focks_with_exact_exchange_fraction, RhfBasisRepresentation, RhfEriAlgorithm,
    RhfScfAccelerator,
};
use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::molecule::Molecule;
use crate::molecule_integrals::{PackedAoEri, PreparedMolecularOsIntegrals};
use crate::numeric::memory::{packed_eri_bytes, MemoryBudget};
use crate::solver::fock_build_report::{FockBuild, RijkInDirect};

/// Decides whether an RKS/UKS run builds J and K directly.
///
/// True when `use_integral_direct_fock` asks for it, or when
/// `direct_fock_when_memory_is_short` permits it and the packed integrals of
/// `number_of_aos` functions do not fit in `max_memory_mb`. An explicit request
/// that cannot be honoured is an error, never silently replaced by stored
/// integrals.
pub(crate) fn uses_direct_fock(
    options: &RksOptions,
    number_of_aos: usize,
    range_separated: bool,
) -> Result<bool> {
    let supported = !range_separated
        && matches!(options.two_electron_mode, DftTwoElectronMode::Exact)
        && options.eri_algorithm != RhfEriAlgorithm::McMurchieDavidson;
    if options.use_integral_direct_fock {
        ensure!(
            !range_separated,
            "the integral-direct Fock build supports pure and global-hybrid functionals; \
             use stored integrals, RI-JK or Cholesky for a range-separated functional"
        );
        ensure!(supported, "the integral-direct DFT Fock build requires exact Obara-Saika integrals");
        return Ok(true);
    }
    if !supported || !options.direct_fock_when_memory_is_short {
        return Ok(false);
    }
    let budget = MemoryBudget::from_megabytes(options.max_memory_mb)?;
    Ok(packed_eri_bytes(number_of_aos).is_none_or(|bytes| bytes >= budget.max_bytes()))
}

/// Names the Fock build of a Kohn-Sham run for its header.
pub(crate) fn fock_build<'a>(
    options: &'a RksOptions,
    direct: bool,
    rijk_start: bool,
    factorized: bool,
) -> FockBuild<'a> {
    match &options.two_electron_mode {
        DftTwoElectronMode::Rijk(fit) => FockBuild::Fitted(&fit.auxiliary_basis_name),
        DftTwoElectronMode::Exact if direct => FockBuild::Direct {
            automatic: !options.use_integral_direct_fock,
            rijk: if rijk_start { RijkInDirect::Driven } else { RijkInDirect::Off },
        },
        DftTwoElectronMode::Exact if factorized => FockBuild::Factorized,
        DftTwoElectronMode::Exact => FockBuild::Stored,
    }
}

/// Memory left for grid data and scratch in a direct run, in bytes.
///
/// Half the budget is kept for the RI-JK start when one will be made.
pub(crate) fn reserved_start_bytes(
    molecule: &Molecule,
    options: &RksOptions,
    budget: &MemoryBudget,
) -> usize {
    if start_applies(molecule, options) { budget.max_bytes() / 2 } else { 0 }
}

/// The RI-JK start needs whole occupied projectors and must not replace a
/// density supplied by the caller, by dynamics, or by a followed root.
fn start_applies(molecule: &Molecule, options: &RksOptions) -> bool {
    options.rijk_start_for_direct
        && options.initial_density.is_none()
        && options.initial_alpha_density.is_none()
        && molecule.method.scf_guess_history.is_none()
        && !options.use_open_shell_root_following
        && options.density_damping == 0.0
        && !(options.use_diis && options.scf_accelerator == RhfScfAccelerator::Broyden)
}

/// Fitting provider (def2-universal-jkfit) for the inexpensive RI-JK iterations
/// that drive a direct SCF, or `None` if they do not apply, do not fit in half
/// the memory budget or have no fitting basis. The solution stays the exact
/// four-centre one; see `solver::fitted_correction`.
pub(crate) fn prepare_rijk_start(
    molecule: &Molecule,
    options: &RksOptions,
) -> Option<RiJkProvider> {
    if !start_applies(molecule, options) {
        return None;
    }
    let provider = RiJkProvider::prepare_with_memory_budget(
        molecule,
        options.basis_representation,
        &RiJkOptions::default(),
        (options.max_memory_mb / 2).max(1),
    );
    match provider {
        Ok(provider) => Some(provider),
        Err(error) => {
            if options.verbosity > 0 {
                println!("RI-JK start:                skipped ({error:#}); direct SCF from the ordinary guess");
            }
            None
        }
    }
}

/// Convergence thresholds (Eh, density RMS, Eh) of the RI-JK start. Tighter
/// values would only resolve the fitting error, about 1e-5 in the density.
pub(crate) fn start_thresholds(options: &RksOptions) -> (f64, f64, f64) {
    (
        options.energy_tolerance.max(1.0e-7),
        options.density_tolerance.max(1.0e-6),
        options.orbital_gradient_tolerance.max(1.0e-6),
    )
}

/// Prepared shell pairs plus the incremental-build state of one SCF.
///
/// Interior mutability lets the SCF closures share it like the immutable
/// packed integrals. Densities and matrices use the wavefunction AO basis;
/// spherical ones are transformed around the Cartesian shell-quartet engine.
pub(crate) struct DirectDftFock {
    engine: RefCell<PreparedMolecularOsIntegrals>,
    state: RefCell<IncrementalFock>,
    spherical: Option<MolecularSphericalBasis>,
    complete_builds_only: Cell<bool>,
    check_rejected: Cell<bool>,
    /// Density and J of the last closed-shell hybrid build.
    last_coulomb: RefCell<Option<(Array2<f64>, Array2<f64>)>>,
}

impl DirectDftFock {
    /// Prepares shell pairs and Schwarz bounds with the options' integral
    /// screening threshold. No four-centre integral is stored.
    pub(crate) fn prepare(molecule: &mut Molecule, options: &RksOptions) -> Result<Self> {
        let spherical = (options.basis_representation == RhfBasisRepresentation::Spherical)
            .then(|| MolecularSphericalBasis::new(molecule));
        let engine = match options.eri_algorithm {
            RhfEriAlgorithm::ObaraSaika => molecule.prepare_obara_saika_integrals(
                options.eri_screening_tolerance,
                options.eri_shell_screening,
            ),
            RhfEriAlgorithm::HybridObaraSaika => molecule.prepare_hybrid_obara_saika_integrals(
                options.eri_screening_tolerance,
                options.eri_shell_screening,
            ),
            RhfEriAlgorithm::McMurchieDavidson => {
                bail!("the integral-direct DFT Fock build requires Obara-Saika integrals")
            }
        };
        Ok(Self {
            engine: RefCell::new(engine),
            state: RefCell::new(IncrementalFock::new()),
            spherical,
            complete_builds_only: Cell::new(false),
            check_rejected: Cell::new(false),
            last_coulomb: RefCell::new(None),
        })
    }

    /// Applies one density-linear Cartesian map in the wavefunction AO basis.
    fn cartesian<const N: usize>(
        &self,
        densities: [&Array2<f64>; N],
        map: impl FnOnce(&mut PreparedMolecularOsIntegrals, &[Array2<f64>]) -> Result<Vec<Array2<f64>>>,
    ) -> Result<Vec<Array2<f64>>> {
        let mut engine = self.engine.borrow_mut();
        let Some(basis) = &self.spherical else {
            return map(&mut engine, &densities.map(Clone::clone));
        };
        let transformed = densities
            .iter()
            .map(|p| basis.back_transform_density(p))
            .collect::<Result<Vec<_>>>()?;
        map(&mut engine, &transformed)?
            .iter()
            .map(|g| basis.transform_operator(g))
            .collect()
    }

    /// Closed-shell map J[P] - (a/2) K[P] for one density, without state.
    fn closed_shell(&self, density: &Array2<f64>, fraction: f64) -> Result<Array2<f64>> {
        let mut built = self.cartesian([density], |engine, p| {
            let zero = Array2::zeros(p[0].dim());
            Ok(vec![engine
                .build_direct_fock_scaled(&zero, &p[0], fraction)
                .context("direct closed-shell J/K build failed")?])
        })?;
        built.pop().context("direct J/K build returned no matrix")
    }

    fn begin_build(&self) {
        if self.complete_builds_only.get() {
            self.state.borrow_mut().force_full_rebuild();
        }
    }

    /// J[P] - (a/2) K[P] in Hartree for the spin-summed density P.
    /// One SCF must keep the same `fraction` a, since increments are added to
    /// the matrix of the previous density.
    ///
    /// With exact exchange the spin-resolved map J[P1 + P2] - (a/2) K[Ps] is
    /// evaluated at P1 = P, P2 = 0. The second matrix is then J[P] itself, from
    /// the same integrals, which saves a separate Coulomb build for the energy
    /// components of the converged density.
    pub(crate) fn restricted(&self, density: &Array2<f64>, fraction: f64) -> Result<Array2<f64>> {
        if fraction == 0.0 {
            self.begin_build();
            let mut built = self
                .state
                .borrow_mut()
                .build(&[density], |p| Ok(vec![self.closed_shell(&p[0], 0.0)?]))?;
            return built.pop().context("direct J build returned no matrix");
        }
        let empty = Array2::zeros(density.dim());
        let (matrix, coulomb) = self.spin_resolved(density, &empty, 0.5 * fraction)?;
        self.last_coulomb.replace(Some((density.clone(), coulomb)));
        Ok(matrix)
    }

    /// J[Pa + Pb] - a K[Ps] in Hartree for both spins. Without exact exchange
    /// both matrices are the same J, which is built once.
    pub(crate) fn unrestricted(
        &self,
        alpha: &Array2<f64>,
        beta: &Array2<f64>,
        fraction: f64,
    ) -> Result<(Array2<f64>, Array2<f64>)> {
        if fraction == 0.0 {
            let j = self.restricted(&(alpha + beta), 0.0)?;
            return Ok((j.clone(), j));
        }
        self.spin_resolved(alpha, beta, fraction)
    }

    /// Incremental J[P1 + P2] - x K[Ps] for two density channels.
    fn spin_resolved(
        &self,
        alpha: &Array2<f64>,
        beta: &Array2<f64>,
        fraction: f64,
    ) -> Result<(Array2<f64>, Array2<f64>)> {
        self.begin_build();
        let mut built = self.state.borrow_mut().build(&[alpha, beta], |p| {
            self.cartesian([&p[0], &p[1]], |engine, p| {
                let zero = Array2::zeros(p[0].dim());
                let (a, b) = engine
                    .build_direct_open_shell_focks_scaled(&zero, &p[0], &p[1], fraction)
                    .context("direct open-shell J/K build failed")?;
                Ok(vec![a, b])
            })
        })?;
        let beta = built.pop().context("direct J/K build returned no beta matrix")?;
        let alpha = built.pop().context("direct J/K build returned no alpha matrix")?;
        Ok((alpha, beta))
    }

    /// Coulomb matrix J[P] and its energy Tr(PJ)/2, in Hartree: the one found
    /// with the last closed-shell hybrid matrix if P is the same density,
    /// otherwise a complete build. The incremental state is left untouched.
    pub(crate) fn coulomb(&self, density: &Array2<f64>) -> Result<CoulombBuild> {
        let known = self.last_coulomb.borrow();
        let matrix = match known.as_ref().filter(|(p, _)| p == density) {
            Some((_, matrix)) => matrix.clone(),
            None => self.closed_shell(density, 0.0)?,
        };
        let energy = 0.5 * (density * &matrix).sum();
        Ok(CoulombBuild { matrix, energy })
    }

    /// True when the last SCF matrix contains accumulated increments.
    pub(crate) fn last_was_incremental(&self) -> bool {
        self.state.borrow().last_was_incremental()
    }

    /// Makes the next build complete, for the check at convergence.
    pub(crate) fn force_complete_build(&self) {
        self.state.borrow_mut().force_full_rebuild();
    }

    /// Handles a rejected check at convergence. The complete matrix just built
    /// becomes the reference of further, now tiny, increments; if a second
    /// check fails too, all following builds are complete.
    pub(crate) fn reject_check(&self) {
        if self.check_rejected.replace(true) {
            self.require_complete_builds();
        }
    }

    /// Makes every following build complete, after a rejected check or for the
    /// direct minimiser, whose line search needs drift-free energies.
    pub(crate) fn require_complete_builds(&self) {
        self.complete_builds_only.set(true);
    }

    /// Reports the check at convergence; `shift` in Hartree.
    pub(crate) fn print_check(&self, shift: f64, accepted: bool) {
        print_complete_rebuild_check(shift, accepted);
    }

    /// Reports the number of complete and incremental builds.
    pub(crate) fn print_counts(&self) {
        print_direct_build_counts(&self.state.borrow());
    }

    #[cfg(test)]
    pub(crate) fn build_counts(&self) -> (usize, usize) {
        let state = self.state.borrow();
        (state.full_builds, state.incremental_builds)
    }
}

/// Exact four-centre J/K: contracted from stored integrals or built directly.
/// All densities and matrices are in the wavefunction AO basis, in Hartree.
#[derive(Clone, Copy)]
pub(crate) enum ExactTwoElectron<'a> {
    Stored(&'a PackedAoEri),
    Direct(&'a DirectDftFock),
}

impl<'a> ExactTwoElectron<'a> {
    /// The representation a driver holds; at most one of the two exists.
    pub(crate) fn select(
        packed: Option<&'a PackedAoEri>,
        direct: Option<&'a DirectDftFock>,
    ) -> Option<Self> {
        packed.map(Self::Stored).or(direct.map(Self::Direct))
    }

    /// Stored integrals, if that is the representation.
    pub(crate) fn stored(self) -> Option<&'a PackedAoEri> {
        match self {
            Self::Stored(eris) => Some(eris),
            Self::Direct(_) => None,
        }
    }

    /// J[P] and Tr(PJ)/2 for a converged density.
    pub(crate) fn coulomb(self, density: &Array2<f64>) -> Result<CoulombBuild> {
        match self {
            Self::Stored(eris) => build_coulomb_matrix(density, eris),
            Self::Direct(direct) => direct.coulomb(density),
        }
    }

    /// J[P] and Tr(PJ)/2 inside a pure-functional SCF (incremental if direct).
    pub(crate) fn scf_coulomb(self, density: &Array2<f64>) -> Result<CoulombBuild> {
        match self {
            Self::Stored(eris) => build_coulomb_matrix(density, eris),
            Self::Direct(direct) => {
                let matrix = direct.restricted(density, 0.0)?;
                let energy = 0.5 * (density * &matrix).sum();
                Ok(CoulombBuild { matrix, energy })
            }
        }
    }

    /// J[P] - (a/2) K[P] of a closed shell.
    pub(crate) fn restricted(self, density: &Array2<f64>, fraction: f64) -> Result<Array2<f64>> {
        match self {
            Self::Stored(eris) => build_fock_matrix_with_exact_exchange_fraction(
                &Array2::zeros(density.dim()),
                density,
                eris,
                fraction,
            ),
            Self::Direct(direct) => direct.restricted(density, fraction),
        }
    }

    /// J[Pa + Pb] - a K[Ps] for both spins.
    pub(crate) fn unrestricted(
        self,
        alpha: &Array2<f64>,
        beta: &Array2<f64>,
        fraction: f64,
    ) -> Result<(Array2<f64>, Array2<f64>)> {
        match self {
            Self::Stored(eris) => build_open_shell_focks_with_exact_exchange_fraction(
                &Array2::zeros(alpha.dim()),
                alpha,
                beta,
                eris,
                fraction,
            ),
            Self::Direct(direct) => direct.unrestricted(alpha, beta, fraction),
        }
    }
}
