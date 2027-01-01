//! Orbital-to-orbital decomposition of a Bethe-Salpeter root.
//!
//! # The same report the sTDA path prints
//!
//! Behemoth's sTDA/sTD-DFT spectra already carry a "dominant root
//! decompositions" block, and there is no reason for a BSE spectrum to be read
//! differently: the same question -- which orbital pair carries this state --
//! has the same answer in the same layout. This file reproduces that layout
//! from BSE amplitudes.
//!
//! One column is deliberately missing. The sTDA report annotates each orbital
//! with a Pipek-Mezey chemical character in brackets, which needs a localized
//! set the BSE path never builds. Printing an empty bracket would be worse
//! than printing nothing, so the column is absent rather than blank.
//!
//! # Weights, and what they are not
//!
//! ```text
//! w_ia = X_ia^2 / sum_jb X_jb^2
//! ```
//!
//! Normalising by the sum makes the percentages add to 100 per root, which is
//! what makes them readable. Note that for the **full** (non-Tamm-Dancoff)
//! problem the amplitudes stored are `X+Y`, not `X`, so the weights are a
//! decomposition of `X+Y` rather than a true probability: `X` and `Y` enter
//! the norm with opposite signs and `sum X^2 - sum Y^2 = 1` is the actual
//! normalisation. They remain the right thing to *read* -- the dominant pair
//! is the dominant pair either way -- but they are not occupation numbers, and
//! the report says so.

use crate::correlation::gw::OrbitalWindow;
use ndarray::Array2;

/// One orbital pair's share of a root.
#[derive(Clone, Copy, Debug)]
pub struct RootContribution {
    /// Zero-based molecular-orbital index of the occupied orbital.
    pub occupied: usize,
    /// Zero-based molecular-orbital index of the virtual orbital.
    pub virtual_orbital: usize,
    /// `X^2 / sum X^2` for this pair.
    pub normalized_weight: f64,
}

/// The largest contributions to one root, descending.
pub fn dominant_contributions(
    amplitudes: &Array2<f64>,
    window: &OrbitalWindow,
    root: usize,
    max_terms: usize,
    min_normalized_weight: f64,
) -> Vec<RootContribution> {
    if root >= amplitudes.nrows() {
        return Vec::new();
    }
    let occupied_count = window.active_occupied_count();
    let virtual_count = window.active_virtual_count();
    if amplitudes.ncols() != occupied_count * virtual_count {
        return Vec::new();
    }
    let core = window.frozen_core();
    let occupied_orbitals = window.occupied_orbitals();

    let row = amplitudes.row(root);
    let total: f64 = row.iter().map(|value| value * value).sum();
    if total <= 0.0 {
        return Vec::new();
    }

    let mut items: Vec<RootContribution> = (0..occupied_count)
        .flat_map(|i| (0..virtual_count).map(move |a| (i, a)))
        .map(|(i, a)| {
            let amplitude = row[i * virtual_count + a];
            RootContribution {
                occupied: core + i,
                virtual_orbital: occupied_orbitals + a,
                normalized_weight: amplitude * amplitude / total,
            }
        })
        .collect();

    items.sort_by(|left, right| right.normalized_weight.total_cmp(&left.normalized_weight));
    items.retain(|item| item.normalized_weight >= min_normalized_weight);
    items.truncate(max_terms);
    items
}

/// One spin channel's share of an open-shell root.
#[derive(Clone, Copy, Debug)]
pub struct UnrestrictedRootContribution {
    /// `0` for alpha, `1` for beta.
    pub spin: usize,
    pub occupied: usize,
    pub virtual_orbital: usize,
    pub normalized_weight: f64,
}

/// The largest contributions to one open-shell root, descending.
///
/// The pair index runs over the alpha block and then the beta block, exactly
/// as the screening builds it, so the channel a contribution belongs to is
/// read off the index rather than tracked separately.
pub fn unrestricted_dominant_contributions(
    amplitudes: &Array2<f64>,
    windows: [&OrbitalWindow; 2],
    root: usize,
    max_terms: usize,
    min_normalized_weight: f64,
) -> Vec<UnrestrictedRootContribution> {
    if root >= amplitudes.nrows() {
        return Vec::new();
    }
    let alpha_pairs = windows[0].particle_hole_dimension();
    if amplitudes.ncols() != alpha_pairs + windows[1].particle_hole_dimension() {
        return Vec::new();
    }

    let row = amplitudes.row(root);
    let total: f64 = row.iter().map(|value| value * value).sum();
    if total <= 0.0 {
        return Vec::new();
    }

    let mut items = Vec::with_capacity(row.len());
    for (pair, &amplitude) in row.iter().enumerate() {
        let (spin, local) = if pair < alpha_pairs {
            (0usize, pair)
        } else {
            (1usize, pair - alpha_pairs)
        };
        let window = windows[spin];
        let virtuals = window.active_virtual_count();
        items.push(UnrestrictedRootContribution {
            spin,
            occupied: window.frozen_core() + local / virtuals,
            virtual_orbital: window.occupied_orbitals() + local % virtuals,
            normalized_weight: amplitude * amplitude / total,
        });
    }

    items.sort_by(|left, right| right.normalized_weight.total_cmp(&left.normalized_weight));
    items.retain(|item| item.normalized_weight >= min_normalized_weight);
    items.truncate(max_terms);
    items
}

/// `HOMO`, `HOMO-1`, `LUMO`, `LUMO+2`, ... for a zero-based orbital index.
pub fn orbital_label(orbital: usize, occupied_orbitals: usize) -> String {
    let homo = occupied_orbitals.saturating_sub(1);
    if orbital < occupied_orbitals {
        match homo - orbital {
            0 => "HOMO".to_string(),
            offset => format!("HOMO-{offset}"),
        }
    } else {
        match orbital - occupied_orbitals {
            0 => "LUMO".to_string(),
            offset => format!("LUMO+{offset}"),
        }
    }
}
