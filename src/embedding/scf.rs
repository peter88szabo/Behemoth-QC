//! Shared HF/DFT hooks. The J/K and XC providers remain unchanged.
use super::{EmbeddingGradient, PreparedGaussianEmbedding};
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;
use anyhow::{ensure, Result};
use ndarray::Array2;

pub(crate) fn prepare_scf(
    molecule: &mut Molecule,
    representation: RhfBasisRepresentation,
    core: &mut Array2<f64>,
) -> Result<Option<PreparedGaussianEmbedding>> {
    let Some(environment) = molecule.method.coulomb_embedding.clone() else {
        return Ok(None);
    };
    let field = PreparedGaussianEmbedding::new(molecule, &environment, representation)?;
    ensure!(
        core.dim() == field.potential().dim(),
        "embedding/core basis dimensions differ"
    );
    *core += field.potential();
    Ok(Some(field))
}

pub(crate) fn scf_gradient(
    molecule: &mut Molecule,
    embedding: Option<&PreparedGaussianEmbedding>,
    density: &Array2<f64>,
) -> Result<Option<EmbeddingGradient>> {
    ensure!(
        embedding.map(|field| field.environment()) == molecule.method.coulomb_embedding.as_ref(),
        "embedding environment differs from the SCF reference; rerun SCF after changing charges"
    );
    embedding
        .map(|field| {
            field.validate_molecule(molecule)?;
            field.gradient(density)
        })
        .transpose()
}
