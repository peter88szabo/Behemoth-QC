//! An initial guess built from the same molecule with one electron removed.
//!
//! # What it is for
//!
//! The hard part of a stretched-bond or radical SCF is not the closed shell; it
//! is the singly occupied orbital. At a stretched bond two configurations
//! compete for it, and a superposition-of-atomic-densities guess has no opinion
//! about which one wins, so DIIS spends its first twenty iterations discovering
//! the question rather than answering it.
//!
//! Take the electron away and the question disappears. A doublet radical minus
//! one electron is a closed-shell singlet cation: no open shell, no competing
//! configurations, and an SCF that converges without complaint. Its orbitals
//! are then a guess for the real system, and -- this is the point -- its
//! **LUMO is the radical's singly occupied orbital**. The guess does not merely
//! start closer; it answers the exact question the difficult SCF was stuck on.
//!
//! The cation runs in a small basis, def2-SVP by default, because a guess does
//! not need the target's accuracy. Its orbitals are projected into the target
//! basis afterwards.
//!
//! # Why the projection is the delicate part
//!
//! Two bases on the same geometry are two different spans, so orbitals do not
//! carry across by assignment. The projection is
//!
//! ```text
//! C_target = orthonormalise( S_target^-1 S_cross C_source )
//! ```
//!
//! with `S_cross` the overlap between a target function and a source function.
//! `S_target^-1` appears because the orbitals are contravariant; dropping it
//! projects onto a metric the target basis does not use, and the result is not
//! a set of orbitals at all. Behemoth already builds all three pieces for its
//! minimal-basis guess, so this file reuses them rather than restating them.
//!
//! The one thing that must not be got wrong is the AO representation. A
//! spherical calculation stores orbitals in the pure spherical basis, so the
//! cross overlap has to be transformed on **both** sides, by the target's
//! transform on the left and the source's on the right, before it means
//! anything. A Cartesian cross overlap silently contracted against spherical
//! orbitals produces numbers of the right shape and no physical content.

use anyhow::{bail, ensure, Context, Result};
use ndarray::Array2;

use crate::hamiltonian::hartree_fock::initial_guess::{cross_overlap_matrix, project_orbitals};
use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::lowdin_gendiag::lowdin_orthogonalizer;
use crate::molecule::Molecule;
use crate::numeric::linalg::{Backend, LinAlg};

/// Basis the cation guess runs in unless the user names another.
pub const DEFAULT_GUESS_BASIS: &str = "def2-svp";

/// The molecule this guess actually runs on: one electron removed.
///
/// Charge rises by one. The multiplicity falls by one where it can, which pairs
/// the unpaired electron off -- a doublet becomes a singlet, a triplet a
/// doublet. A singlet has nothing to pair, so removing an electron must create
/// an unpaired one and the multiplicity rises to a doublet instead.
pub fn one_electron_removed(target: &Molecule, basis: &str) -> Result<Molecule> {
    let electrons = target.electron_count()?;
    ensure!(
        electrons >= 2,
        "a minus-one-electron guess needs at least two electrons, but this system has {electrons}"
    );
    let multiplicity = if target.multi > 1 {
        target.multi - 1
    } else {
        target.multi + 1
    };

    let mut cation = target
        .clone()
        .basis(basis)
        .charge(target.charge + 1)
        .multi(multiplicity);
    cation.flatten_atom_orbital_info_for_hamiltonian();
    if cation.ao_data_flat.is_empty() {
        bail!("the minus-one-electron guess basis {basis} contains no functions for this molecule");
    }
    Ok(cation)
}

/// Orbitals of the one-electron-removed system, in its own AO representation.
pub struct RemovedElectronOrbitals {
    /// The molecule they belong to, already flattened.
    pub molecule: Molecule,
    /// Alpha coefficients, AO rows by orbital columns, ordered by energy.
    pub alpha: Array2<f64>,
    /// Beta coefficients in the same layout.
    pub beta: Array2<f64>,
}

/// Projects the cation's orbitals into the target basis.
///
/// `alpha_electrons` and `beta_electrons` belong to the **target**, not to the
/// cation, and that difference is the whole trick: the target needs one more
/// alpha orbital than the cation occupies, and the cation's first virtual is
/// the orbital the missing electron belongs in. Taking the lowest
/// `alpha_electrons` columns therefore picks up the singly occupied orbital
/// already shaped by the molecule rather than guessed at.
///
/// Returns the projected occupied blocks, alpha and beta, orthonormal in the
/// target overlap metric.
#[allow(clippy::too_many_arguments)]
pub(crate) fn project_into_target_basis(
    source: &RemovedElectronOrbitals,
    target: &Molecule,
    target_overlap: &Array2<f64>,
    target_spherical: Option<&MolecularSphericalBasis>,
    alpha_electrons: usize,
    beta_electrons: usize,
    overlap_eigenvalue_floor: f64,
) -> Result<(Array2<f64>, Array2<f64>)> {
    let linalg = LinAlg::new(Backend::Auto)
        .context("failed to initialize linear algebra for the minus-one-electron guess")?;

    // The cross overlap is built over Cartesian functions, because that is what
    // an AO integral is. If either side runs spherical it must be rotated into
    // that representation before it can be contracted with those orbitals.
    let cartesian_cross = cross_overlap_matrix(&target.ao_data_flat, &source.molecule.ao_data_flat);
    let source_spherical = (source.alpha.nrows() != source.molecule.ao_data_flat.len())
        .then(|| MolecularSphericalBasis::new(&source.molecule));
    let cross_overlap = transform_cross_overlap(
        &linalg,
        &cartesian_cross,
        target_spherical,
        source_spherical.as_ref(),
    )?;

    ensure!(
        cross_overlap.dim() == (target_overlap.nrows(), source.alpha.nrows()),
        "the minus-one-electron cross overlap is {:?} but the target has {} functions and the \
         guess {}",
        cross_overlap.dim(),
        target_overlap.nrows(),
        source.alpha.nrows()
    );

    let target_orthogonalizer = lowdin_orthogonalizer(target_overlap, overlap_eigenvalue_floor)
        .context("failed to orthogonalize the target basis for the minus-one-electron guess")?;

    let mut projected = Vec::with_capacity(2);
    for (coefficients, wanted, spin) in [
        (&source.alpha, alpha_electrons, "alpha"),
        (&source.beta, beta_electrons, "beta"),
    ] {
        ensure!(
            coefficients.ncols() >= wanted,
            "the minus-one-electron guess basis supplies {} orbitals but the target needs {wanted} \
             for {spin}; choose a larger minus_1electron_guess_basis",
            coefficients.ncols()
        );
        // Occupy the lowest `wanted` orbitals of the cation. For alpha that
        // reaches one past what the cation itself filled, which is exactly the
        // orbital the removed electron came out of.
        let mut occupations = vec![0.0f64; coefficients.ncols()];
        occupations[..wanted].fill(1.0);
        let (block, _) = project_orbitals(
            &linalg,
            target_overlap,
            &target_orthogonalizer,
            &cross_overlap,
            coefficients,
            &occupations,
            overlap_eigenvalue_floor,
        )
        .with_context(|| format!("failed to project the {spin} minus-one-electron orbitals"))?;
        projected.push(block);
    }

    let beta = projected.pop().expect("both spins were projected");
    let alpha = projected.pop().expect("both spins were projected");
    Ok((alpha, beta))
}

/// One spin density from a projected occupied block, occupancy one.
pub fn spin_density(orbitals: &Array2<f64>) -> Array2<f64> {
    orbitals.dot(&orbitals.t())
}

/// Rotates a Cartesian cross overlap into whichever representations the two
/// sides actually use, as `T_target S T_source^T`.
fn transform_cross_overlap(
    linalg: &LinAlg,
    cartesian: &Array2<f64>,
    target: Option<&MolecularSphericalBasis>,
    source: Option<&MolecularSphericalBasis>,
) -> Result<Array2<f64>> {
    let left = match target {
        Some(basis) => linalg.matmul(basis.transform_matrix(), cartesian),
        None => cartesian.clone(),
    };
    Ok(match source {
        Some(basis) => linalg.matmul_transpose_right_views(left.view(), basis.transform_matrix().view()),
        None => left,
    })
}
