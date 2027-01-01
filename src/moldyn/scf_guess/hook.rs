//! Where the SCF meets the history.
//!
//! Both halves live here because both need the current geometry's integrals,
//! which only the SCF has: the prediction needs the new overlap and
//! orthogonaliser, and the recording needs the converged matrices. The
//! dynamics driver sets the history up once and then stays out of the way,
//! which is what lets the target change without touching any driver.
//!
//! Restricted and unrestricted get separate entry points rather than one
//! function taking optional beta arguments. The spin treatment is fixed for a
//! whole trajectory, the call sites always know which they are, and an
//! `Option<&Array2>` that must be `Some` for UHF and `None` for RHF is a
//! runtime invariant where the type system will do.

use super::{ChannelMatrices, ChannelSpec, GuessContext, Snapshot};
use crate::molecule::Molecule;
use anyhow::{Context, Result};
use ndarray::{s, Array2};

/// The starting total density for a closed-shell step.
pub fn predict(
    molecule: &mut Molecule,
    overlap: &Array2<f64>,
    orthogonalizer: &Array2<f64>,
    occupied_orbitals: usize,
) -> Result<Option<Array2<f64>>> {
    let channels = [ChannelSpec::restricted(occupied_orbitals)];
    Ok(predict_channels(molecule, overlap, orthogonalizer, &channels)?
        .map(|mut densities| densities.remove(0)))
}

/// The starting alpha and beta densities for an open-shell step.
pub fn predict_unrestricted(
    molecule: &mut Molecule,
    overlap: &Array2<f64>,
    orthogonalizer: &Array2<f64>,
    alpha_electrons: usize,
    beta_electrons: usize,
) -> Result<Option<(Array2<f64>, Array2<f64>)>> {
    let channels = [
        ChannelSpec::unrestricted(alpha_electrons),
        ChannelSpec::unrestricted(beta_electrons),
    ];
    Ok(predict_channels(molecule, overlap, orthogonalizer, &channels)?.map(|mut densities| {
        let beta = densities.remove(1);
        let alpha = densities.remove(0);
        (alpha, beta)
    }))
}

fn predict_channels(
    molecule: &mut Molecule,
    overlap: &Array2<f64>,
    orthogonalizer: &Array2<f64>,
    channels: &[ChannelSpec],
) -> Result<Option<Vec<Array2<f64>>>> {
    let Some(history) = molecule.method.scf_guess_history.as_mut() else {
        return Ok(None);
    };
    let context = GuessContext { overlap, orthogonalizer, channels };
    history
        .predict(&context)
        .context("failed to extrapolate the SCF starting guess from previous steps")
}

/// Hands a converged closed-shell step back to the history.
pub fn record(
    molecule: &mut Molecule,
    density: &Array2<f64>,
    fock: &Array2<f64>,
    molecular_orbitals: &Array2<f64>,
    overlap: &Array2<f64>,
    occupied_orbitals: usize,
) {
    let Some(wants) = wanted(molecule) else { return };
    let snapshot = Snapshot::restricted(
        channel(&wants, density, fock, molecular_orbitals, occupied_orbitals),
        wants.overlap.then(|| overlap.clone()),
    );
    push(molecule, snapshot);
}

/// Hands a converged open-shell step back to the history.
///
/// Alpha and beta are stored as independent channels and extrapolated
/// independently. Nothing here assumes they are similar -- for a radical they
/// are not, and the spin density is exactly the difference that matters.
#[allow(clippy::too_many_arguments)]
pub fn record_unrestricted(
    molecule: &mut Molecule,
    alpha_density: &Array2<f64>,
    beta_density: &Array2<f64>,
    alpha_fock: &Array2<f64>,
    beta_fock: &Array2<f64>,
    alpha_orbitals: &Array2<f64>,
    beta_orbitals: &Array2<f64>,
    overlap: &Array2<f64>,
    alpha_electrons: usize,
    beta_electrons: usize,
) {
    let Some(wants) = wanted(molecule) else { return };
    let snapshot = Snapshot::unrestricted(
        channel(&wants, alpha_density, alpha_fock, alpha_orbitals, alpha_electrons),
        channel(&wants, beta_density, beta_fock, beta_orbitals, beta_electrons),
        wants.overlap.then(|| overlap.clone()),
    );
    push(molecule, snapshot);
}

fn wanted(molecule: &Molecule) -> Option<super::Wants> {
    let history = molecule.method.scf_guess_history.as_ref()?;
    history.is_active().then(|| history.wants())
}

/// Clones only the matrices the configured target will actually read, so a
/// trajectory extrapolating the density never pays to keep Fock matrices
/// alive -- which for two spin channels is twice the saving.
fn channel(
    wants: &super::Wants,
    density: &Array2<f64>,
    fock: &Array2<f64>,
    orbitals: &Array2<f64>,
    occupied: usize,
) -> ChannelMatrices {
    ChannelMatrices {
        density: wants.density.then(|| density.clone()),
        fock: wants.fock.then(|| fock.clone()),
        occupied_orbitals: wants.orbitals.then(|| {
            let columns = occupied.min(orbitals.ncols());
            orbitals.slice(s![.., ..columns]).to_owned()
        }),
    }
}

fn push(molecule: &mut Molecule, snapshot: Snapshot) {
    if let Some(history) = molecule.method.scf_guess_history.as_mut() {
        history.push(snapshot);
    }
}
