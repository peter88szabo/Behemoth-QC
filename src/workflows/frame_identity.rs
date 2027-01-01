//! Identity of one sampled QM/MM geometry and its electronic model.
//!
//! A trajectory filename and a step label are not physical identifiers.
//! Bind records to the ordered atoms, cell, charge-site topology and resolved
//! calculation. Coordinates and charges enter as binary64 bit patterns in
//! bohr and elementary charges. Replotting a set of sticks changes none of
//! these inputs and must not require new SCF or response calculations.

use super::embedded_spectra::XyzFrame;
use crate::qmmm::QmmmPartition;
use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};
use std::collections::HashSet;

/// A stable index also identifies frames without explicit MD step labels.
/// Keep the reference identity separate so a change of excited-state model
/// can still reuse compatible ground-state properties.
#[derive(Clone, Debug)]
pub struct FrameIdentity {
    pub(crate) index: usize,
    pub(crate) step: Option<usize>,
    /// Digest for ground-state observables on this frame.
    pub reference: [u8; 32],
    pub(crate) spectrum: [u8; 32],
}

/// Prefix variable-length strings or byte arrays by length to avoid
/// ambiguous boundaries between different element names and basis files.
fn add(hash: &mut Sha256, data: impl AsRef<[u8]>) {
    let bytes = data.as_ref();
    hash.update((bytes.len() as u64).to_le_bytes());
    hash.update(bytes);
}

/// Return the SHA-256 digest of the actual basis files in atom order.
/// Explicit TDDFT restarts must also reject a changed RI fit under the
/// same file name. Match the atomwise syntax used by the integral loader.
#[cfg(feature = "libxc")]
pub fn basis_file_fingerprint(name: &str) -> Result<[u8; 32]> {
    let mut hash = Sha256::new();
    basis_content(&mut hash, name)?;
    Ok(hash.finalize().into())
}

/// Resolve basis files using the same conventions as the orbital and RI
/// loaders. Replacing a custom file under the same name changes its identity.
#[cfg(feature = "libxc")]
fn basis_content(hash: &mut Sha256, name: &str) -> Result<()> {
    for basis in name.strip_prefix("atomwise:").unwrap_or(name).split('|') {
        // Hash exactly the bytes consumed by the AO or auxiliary reader.
        // This is stable in a moved Cargo installation with no source tree.
        let text=crate::basis::data(basis,crate::basis::Role::Orbital)
            .or_else(|_|crate::basis::data(basis,crate::basis::Role::Auxiliary))
            .with_context(||format!("reading basis {basis} for a checkpoint"))?;
        add(hash,text.as_bytes());
    }
    Ok(())
}

/// Hash the resolved settings used by the embedded reference and response.
/// The derived Debug forms include the nested SCF, grid, screening, solver
/// and response settings with round-trip float precision. A representation
/// change therefore invalidates the cache conservatively. Bump the domain
/// version for changes to the physical model with identical settings.
#[cfg(feature = "libxc")]
pub fn frame_identities(
    selected: &[&XyzFrame],
    partition: &QmmmPartition,
    settings: &super::embedded_spectra::SpectrumSettings,
) -> Result<Vec<FrameIdentity>> {
    use super::embedded_spectra::EnsembleResponse;
    use crate::correlation::dft::DftTwoElectronMode;
    use crate::hamiltonian::tddft::ResponseIntegralSource;
    let mut reference = Sha256::new();
    // v3 uses the MD lead-site image and restores the original QM
    // coordinates in bohr. Neither the old spectrum nor the associated
    // properties can be reused safely on the basis of raw XYZ bytes.
    add(&mut reference, b"Behemoth embedded RKS v3");
    add(&mut reference, env!("CARGO_PKG_VERSION"));
    add(&mut reference, settings.functional.as_bytes());
    add(&mut reference, settings.basis.as_bytes());
    basis_content(&mut reference, &settings.basis.to_ascii_lowercase())?;
    if let DftTwoElectronMode::Rijk(ri) = &settings.rks.two_electron_mode {
        basis_content(&mut reference, &ri.auxiliary_basis_name)?;
    }
    if settings.rks.minus_one_electron_guess {
        basis_content(
            &mut reference,
            &settings
                .rks
                .minus_one_electron_guess_basis
                .to_ascii_lowercase(),
        )?;
    }
    add(
        &mut reference,
        format!(
            "{:?}",
            (&settings.rks, settings.charge, settings.multiplicity)
        ),
    );
    let solvent = partition.solvent();
    add(
        &mut reference,
        format!(
            "{:?}",
            (
                partition.qm_atoms(),
                partition.elements(),
                solvent.model(),
                solvent.name(),
                solvent.molecules()
            )
        ),
    );
    for (atom, q) in solvent.charge_sites() {
        reference.update((atom as u64).to_le_bytes());
        reference.update(q.to_bits().to_le_bytes());
    }

    let mut response = Sha256::new();
    add(&mut response, b"Behemoth ensemble response v2");
    add(&mut response, format!("{:?}", settings.response));
    if let EnsembleResponse::Exact(exact) = &settings.response {
        if let ResponseIntegralSource::Fitted { auxiliary_basis } = &exact.integral_source {
            basis_content(&mut response, auxiliary_basis)?;
        }
    }

    // Reject ambiguous labels before writing *any* files. Spectrum and
    // property exports use these labels as filenames, even on a fresh run.
    let mut seen = HashSet::new();
    selected
        .iter()
        .enumerate()
        .map(|(index, frame)| {
            ensure!(
                frame.elements == partition.elements() && frame.x.len() == 3 * partition.natoms(),
                "selected frame {} does not match the QM/MM partition",
                index + 1
            );
            ensure!(
                frame.x.iter().all(|v| v.is_finite())
                    && frame.cell.is_none_or(|v| v.is_finite() && v > 0.0),
                "invalid geometry or cell at selected frame {}",
                index + 1
            );
            if let Some(step) = frame.step {
                ensure!(
                    seen.insert(step),
                    "duplicate selected trajectory step {step} would overwrite frame outputs"
                );
            }
            let mut geometry = reference.clone();
            add(
                &mut geometry,
                format!(
                    "{:?}",
                    (
                        settings.discard,
                        settings.stride,
                        index,
                        frame.step,
                        frame.cell.map(f64::to_bits)
                    )
                ),
            );
            for x in &frame.x {
                geometry.update(x.to_bits().to_le_bytes());
            }
            let reference: [u8; 32] = geometry.finalize().into();
            let spectrum = response.clone().chain_update(reference).finalize().into();
            Ok(FrameIdentity {
                index,
                step: frame.step,
                reference,
                spectrum,
            })
        })
        .collect()
}
