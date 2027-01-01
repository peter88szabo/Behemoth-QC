//! Two-centre overlap/kinetic pair tables and their contracted derivatives.
//!
//! These geometry tables are built once with the energy and retained for a
//! subsequent force evaluation.  Both operators share radial transforms and
//! spherical-Bessel translations; a force is then only a density contraction.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Result};
use ndarray::{Array2, ArrayView2};

use super::basis::NaoBasis;
use super::one_electron::SymmetricAoMatrix;
use super::ri_lvl::LocalRiOptions;
use super::sbt::MomentumMesh;
use super::two_center::{
    prepare_translated_overlap_kinetic, transform_channel, TransformedChannel, TranslatedRadial,
};

#[derive(Clone, Debug)]
struct PairBlock {
    left_shell: usize,
    right_shell: usize,
    overlap: TranslatedRadial,
    kinetic: TranslatedRadial,
}

/// Stored overlap/kinetic matrices and off-site derivative pair blocks.
#[derive(Clone, Debug)]
pub(crate) struct TwoCenterOneElectronTables {
    overlap: SymmetricAoMatrix,
    kinetic: SymmetricAoMatrix,
    pairs: Vec<PairBlock>,
}

impl TwoCenterOneElectronTables {
    pub(crate) fn overlap(&self) -> &SymmetricAoMatrix {
        &self.overlap
    }

    pub(crate) fn kinetic(&self) -> &SymmetricAoMatrix {
        &self.kinetic
    }

    /// Retains the molecular-grid reference for same-atom blocks.  Those
    /// blocks are translation invariant and have no force contribution, while
    /// their kinetic high-k tail is needlessly expensive in momentum space.
    pub(crate) fn replace_on_site_from_grid(
        &mut self,
        basis: &NaoBasis,
        grid_overlap: &SymmetricAoMatrix,
        grid_kinetic: &SymmetricAoMatrix,
    ) {
        for row in 0..basis.orbital_count() {
            for column in 0..=row {
                if basis.atom_of_orbital()[row] == basis.atom_of_orbital()[column] {
                    self.overlap.set(row, column, grid_overlap.get(row, column));
                    self.kinetic.set(row, column, grid_kinetic.get(row, column));
                }
            }
        }
    }
}

/// Builds overlap and kinetic energy in one atom-pair pass.
pub(crate) fn build_two_center_one_electron(
    basis: &NaoBasis,
    options: &LocalRiOptions,
) -> Result<TwoCenterOneElectronTables> {
    if options.momentum_points < 8 || options.radial_points < 8 {
        bail!("two-centre one-electron transforms need at least eight points");
    }
    let started = Instant::now();
    let mesh = MomentumMesh::new(1.0e-6, options.momentum_max, options.momentum_points)?;

    // Equal species radial channels share one transform.  Only their centres
    // differ, and that dependence lives entirely in the translation table.
    let mut unique = HashMap::<usize, Arc<TransformedChannel>>::new();
    let mut transforms = Vec::<Arc<TransformedChannel>>::with_capacity(basis.shells().len());
    for placed in basis.shells() {
        let identity = Arc::as_ptr(&placed.shell.radial) as usize;
        let transformed = if let Some(existing) = unique.get(&identity) {
            Arc::clone(existing)
        } else {
            let built = Arc::new(transform_channel(
                placed.angular_momentum(),
                placed.r_cut(),
                options.radial_points,
                &mesh,
                |r| placed.shell.radial.eval_u(r).0 / r,
            )?);
            unique.insert(identity, Arc::clone(&built));
            built
        };
        transforms.push(transformed);
    }

    let n = basis.orbital_count();
    let mut overlap = SymmetricAoMatrix::zeros(n);
    let mut kinetic = SymmetricAoMatrix::zeros(n);
    let mut pairs = Vec::new();
    let mut translated_blocks = 0usize;
    for left_shell in 0..basis.shells().len() {
        let left = &basis.shells()[left_shell];
        for right_shell in 0..=left_shell {
            let right = &basis.shells()[right_shell];
            let displacement = [
                right.center[0] - left.center[0],
                right.center[1] - left.center[1],
                right.center[2] - left.center[2],
            ];
            let distance_squared = displacement.iter().map(|x| x * x).sum::<f64>();
            let reach = left.r_cut() + right.r_cut();
            if distance_squared >= reach * reach {
                continue;
            }
            let (overlap_translation, kinetic_translation) =
                prepare_translated_overlap_kinetic(
                    &transforms[left_shell],
                    &transforms[right_shell],
                    displacement,
                    &mesh,
                )?;
            translated_blocks += 1;
            for left_component in 0..left.component_count() {
                let right_end = if left_shell == right_shell {
                    left_component + 1
                } else {
                    right.component_count()
                };
                for right_component in 0..right_end {
                    let row = left.first_orbital + left_component;
                    let column = right.first_orbital + right_component;
                    overlap.add(
                        row,
                        column,
                        overlap_translation.contract(left_component, right_component)?,
                    );
                    kinetic.add(
                        row,
                        column,
                        kinetic_translation.contract(left_component, right_component)?,
                    );
                }
            }
            if left.atom_index != right.atom_index {
                pairs.push(PairBlock {
                    left_shell,
                    right_shell,
                    overlap: overlap_translation,
                    kinetic: kinetic_translation,
                });
            }
        }
    }
    if std::env::var_os("BEHEMOTH_NAO_PROFILE").is_some() {
        eprintln!(
            "NAO two-centre S/T: {:.3}s, {} species channels, {translated_blocks} pair blocks",
            started.elapsed().as_secs_f64(),
            unique.len(),
        );
    }
    Ok(TwoCenterOneElectronTables {
        overlap,
        kinetic,
        pairs,
    })
}

/// Contracts `D dT - W dS` from retained two-centre pair tables.
pub(crate) fn overlap_kinetic_gradient_contracted(
    basis: &NaoBasis,
    tables: &TwoCenterOneElectronTables,
    density: ArrayView2<'_, f64>,
    energy_weighted: ArrayView2<'_, f64>,
) -> Result<Array2<f64>> {
    let n = basis.orbital_count();
    if density.dim() != (n, n) || energy_weighted.dim() != (n, n) {
        bail!("two-centre S/T gradient density dimensions do not match the AO basis");
    }
    let atom_count = basis
        .shells()
        .iter()
        .map(|shell| shell.atom_index)
        .max()
        .map_or(0, |last| last + 1);
    let mut gradient = Array2::<f64>::zeros((atom_count, 3));
    for block in &tables.pairs {
        let left = &basis.shells()[block.left_shell];
        let right = &basis.shells()[block.right_shell];
        for left_component in 0..left.component_count() {
            let row = left.first_orbital + left_component;
            for right_component in 0..right.component_count() {
                let column = right.first_orbital + right_component;
                let (_, overlap_derivative) = block
                    .overlap
                    .contract_with_gradient(left_component, right_component)?;
                let (_, kinetic_derivative) = block
                    .kinetic
                    .contract_with_gradient(left_component, right_component)?;
                // Only one triangle is stored, while tr[A dM] contains both
                // symmetric off-diagonal entries.
                let density_factor = 2.0 * density[(row, column)];
                let weighted_factor = 2.0 * energy_weighted[(row, column)];
                for axis in 0..3 {
                    let value = density_factor * kinetic_derivative[axis]
                        - weighted_factor * overlap_derivative[axis];
                    gradient[(right.atom_index, axis)] += value;
                    gradient[(left.atom_index, axis)] -= value;
                }
            }
        }
    }
    Ok(gradient)
}
