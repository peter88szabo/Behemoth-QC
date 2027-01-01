use std::ops::Range;

use anyhow::{bail, Result};
use ndarray::Array2;

use super::options::FrozenCoreSelection;

/// Validated MO spaces defining a conventional frozen-core MP2 model.
///
/// The full RHF occupied space is partitioned into `frozen_occupied` and
/// `active_occupied`. Every RHF virtual remains active in this first frozen
/// core implementation. Deleted virtual orbitals are intentionally absent:
/// they require another dependent-pair block in the later gradient.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrozenCoreOrbitalSpaces {
    frozen_occupied: Vec<usize>,
    active_occupied: Vec<usize>,
    active_virtual: Vec<usize>,
    total_occupied_orbitals: usize,
    total_orbitals: usize,
}

impl FrozenCoreOrbitalSpaces {
    /// Constructs a complete, disjoint MO partition from a user selection.
    pub fn from_selection(
        selection: &FrozenCoreSelection,
        total_occupied_orbitals: usize,
        total_orbitals: usize,
    ) -> Result<Self> {
        if total_occupied_orbitals == 0 {
            bail!("frozen-core MP2 requires at least one occupied orbital");
        }
        if total_occupied_orbitals >= total_orbitals {
            bail!("frozen-core MP2 requires at least one virtual orbital");
        }

        let frozen_occupied = match selection {
            FrozenCoreSelection::LowestOccupied(count) => {
                if *count > total_occupied_orbitals {
                    bail!(
                        "frozen-core MP2 requested {count} frozen occupied orbitals, but the RHF reference has only {total_occupied_orbitals}"
                    );
                }
                (0..*count).collect()
            }
            FrozenCoreSelection::OccupiedMoIndices(indices) => {
                let mut frozen = indices.clone();
                frozen.sort_unstable();
                for &mo in &frozen {
                    if mo >= total_occupied_orbitals {
                        bail!(
                            "frozen-core MP2 orbital {} is not occupied; occupied orbitals are indexed 0 through {}",
                            mo + 1,
                            total_occupied_orbitals
                        );
                    }
                }
                if frozen.windows(2).any(|pair| pair[0] == pair[1]) {
                    bail!("frozen-core MP2 orbital selection contains a duplicate MO index");
                }
                frozen
            }
        };

        if frozen_occupied.len() >= total_occupied_orbitals {
            bail!(
                "frozen-core MP2 must retain at least one active occupied orbital; requested {} frozen orbitals from {} occupied orbitals",
                frozen_occupied.len(),
                total_occupied_orbitals
            );
        }

        let mut is_frozen = vec![false; total_occupied_orbitals];
        for &mo in &frozen_occupied {
            is_frozen[mo] = true;
        }
        let active_occupied = (0..total_occupied_orbitals)
            .filter(|&mo| !is_frozen[mo])
            .collect();
        let active_virtual = (total_occupied_orbitals..total_orbitals).collect();

        Ok(Self {
            frozen_occupied,
            active_occupied,
            active_virtual,
            total_occupied_orbitals,
            total_orbitals,
        })
    }

    /// Exact canonical RHF indices of the frozen occupied orbitals.
    pub fn frozen_occupied(&self) -> &[usize] {
        &self.frozen_occupied
    }

    /// Exact canonical RHF indices of the occupied orbitals correlated by MP2.
    pub fn active_occupied(&self) -> &[usize] {
        &self.active_occupied
    }

    /// Exact canonical RHF indices of the virtual orbitals admitted to MP2.
    pub fn active_virtual(&self) -> &[usize] {
        &self.active_virtual
    }

    /// Number of occupied orbitals in the original all-electron RHF reference.
    pub fn total_occupied_orbitals(&self) -> usize {
        self.total_occupied_orbitals
    }

    /// Number of molecular orbitals in the original RHF reference.
    pub fn total_orbitals(&self) -> usize {
        self.total_orbitals
    }

    /// True when no occupied orbital has been excluded from correlation.
    pub fn is_all_electron(&self) -> bool {
        self.frozen_occupied.is_empty()
    }

    /// Returns the active occupied range when it is contiguous in canonical MO
    /// order. The conventional lowest-core selection takes this fast path.
    pub(crate) fn active_occupied_range(&self) -> Option<Range<usize>> {
        contiguous_range(&self.active_occupied)
    }

    /// Builds a compact coefficient matrix ordered as active occupied then
    /// active virtual MOs. This supports an explicit noncontiguous frozen-MO
    /// list while retaining the range-based general AO-to-MO transformer.
    pub(crate) fn compact_active_coefficients(
        &self,
        coefficients: &Array2<f64>,
    ) -> Result<Array2<f64>> {
        if coefficients.ncols() != self.total_orbitals {
            bail!("frozen-core MP2 MO coefficients do not match the orbital partition");
        }
        let mut selected = Vec::with_capacity(
            self.active_occupied
                .len()
                .saturating_add(self.active_virtual.len()),
        );
        selected.extend_from_slice(&self.active_occupied);
        selected.extend_from_slice(&self.active_virtual);

        let mut compact = Array2::<f64>::zeros((coefficients.nrows(), selected.len()));
        for (compact_column, &mo) in selected.iter().enumerate() {
            for ao in 0..coefficients.nrows() {
                compact[(ao, compact_column)] = coefficients[(ao, mo)];
            }
        }
        Ok(compact)
    }
}

fn contiguous_range(indices: &[usize]) -> Option<Range<usize>> {
    let &start = indices.first()?;
    if indices
        .iter()
        .enumerate()
        .all(|(offset, &index)| index == start + offset)
    {
        Some(start..start + indices.len())
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lowest_occupied_selection_builds_the_standard_partition() {
        let spaces =
            FrozenCoreOrbitalSpaces::from_selection(&FrozenCoreSelection::LowestOccupied(2), 5, 11)
                .unwrap();
        assert_eq!(spaces.frozen_occupied(), &[0, 1]);
        assert_eq!(spaces.active_occupied(), &[2, 3, 4]);
        assert_eq!(spaces.active_virtual(), &[5, 6, 7, 8, 9, 10]);
        assert_eq!(spaces.active_occupied_range(), Some(2..5));
    }

    #[test]
    fn explicit_selection_preserves_a_stable_sorted_partition() {
        let spaces = FrozenCoreOrbitalSpaces::from_selection(
            &FrozenCoreSelection::OccupiedMoIndices(vec![3, 1]),
            5,
            8,
        )
        .unwrap();
        assert_eq!(spaces.frozen_occupied(), &[1, 3]);
        assert_eq!(spaces.active_occupied(), &[0, 2, 4]);
        assert_eq!(spaces.active_occupied_range(), None);
    }
}

#[test]
fn invalid_frozen_orbital_selections_are_rejected() {
    assert!(
        FrozenCoreOrbitalSpaces::from_selection(&FrozenCoreSelection::LowestOccupied(3), 3, 5,)
            .is_err()
    );
    assert!(FrozenCoreOrbitalSpaces::from_selection(
        &FrozenCoreSelection::OccupiedMoIndices(vec![0, 0]),
        3,
        5,
    )
    .is_err());
    assert!(FrozenCoreOrbitalSpaces::from_selection(
        &FrozenCoreSelection::OccupiedMoIndices(vec![3]),
        3,
        5,
    )
    .is_err());
}
