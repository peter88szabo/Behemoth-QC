//! String addressing tables: the single excitations of one spin channel.
//!
//! `E_pq` touches one spin channel at a time, and a determinant index
//! factorises as `alpha * n_beta + beta`, so excitations need only be
//! tabulated per *string* rather than per determinant. That is
//! `n_strings * n_elec * n_orb` entries -- a few hundred for CAS(6,6) --
//! against the `N_det * n_elec * n_orb` a determinant-keyed table would need.
//!
//! The phase of a beta excitation picks up a factor of `(-1)^n_alpha` twice,
//! once annihilating and once creating, so it cancels and the two channels can
//! be tabulated independently. That is the fact the whole scheme rests on.
//!
//! Both the density matrices and the sigma build use these, which is why they
//! live here rather than in either.

use std::collections::HashMap;

use anyhow::Result;

use crate::correlation::xtb_correlation_methods::casci::determinant::generate_bitstrings;

/// A single excitation within one spin channel.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StringExcitation {
    /// Creation orbital.
    pub(crate) p: u16,
    /// Annihilation orbital.
    pub(crate) q: u16,
    /// Index of the resulting string.
    pub(crate) target: u32,
    pub(crate) phase: i8,
}

/// All single excitations out of every string of one spin channel.
///
/// This is the standard CI addressing table. It replaces a hash lookup per
/// excitation with an array index, and it is small: `n_strings * n_elec *
/// n_orb` entries, a few hundred for CAS(6,6) against the hundreds of
/// thousands of determinant-keyed lookups it removes.
pub(crate) struct ExcitationTable {
    pub(crate) strings: Vec<u64>,
    pub(crate) rows: Vec<Vec<StringExcitation>>,
    /// The same excitations grouped by `(p, q)`, as `(from, to, phase)`.
    ///
    /// Applying `E_pq` to a vector needs only the excitations carrying that
    /// one orbital pair. Scanning `rows` for them instead costs a pass over
    /// every excitation in the table per application, and `E_pq` is applied
    /// `n_act^2` times per sigma build -- so the scan, not the arithmetic,
    /// dominated the first version.
    pub(crate) by_pair: Vec<Vec<(u32, u32, i8)>>,
    pub(crate) n_orbitals: usize,
}

impl ExcitationTable {
    pub(crate) fn build(n_orbitals: usize, n_electrons: usize) -> Result<Self> {
        let strings = generate_bitstrings(n_orbitals, n_electrons)?;
        let index: HashMap<u64, usize> = strings
            .iter()
            .enumerate()
            .map(|(i, &s)| (s, i))
            .collect();
        let mut rows = Vec::with_capacity(strings.len());
        for &string in &strings {
            let mut row = Vec::new();
            for q in 0..n_orbitals {
                let q_mask = 1_u64 << q;
                if string & q_mask == 0 {
                    continue;
                }
                let removed = string & !q_mask;
                // Sign from anticommuting past the occupied orbitals below q.
                let phase_q = if (string & (q_mask - 1)).count_ones() % 2 == 0 {
                    1_i8
                } else {
                    -1
                };
                for p in 0..n_orbitals {
                    let p_mask = 1_u64 << p;
                    if removed & p_mask != 0 {
                        continue;
                    }
                    let phase_p = if (removed & (p_mask - 1)).count_ones() % 2 == 0 {
                        1_i8
                    } else {
                        -1
                    };
                    let target = removed | p_mask;
                    let Some(&target_index) = index.get(&target) else {
                        continue;
                    };
                    row.push(StringExcitation {
                        p: p as u16,
                        q: q as u16,
                        target: target_index as u32,
                        phase: phase_q * phase_p,
                    });
                }
            }
            rows.push(row);
        }
        let mut by_pair = vec![Vec::new(); n_orbitals * n_orbitals];
        for (from, row) in rows.iter().enumerate() {
            for excitation in row {
                let pair = excitation.p as usize * n_orbitals + excitation.q as usize;
                by_pair[pair].push((from as u32, excitation.target, excitation.phase));
            }
        }
        Ok(Self {
            strings,
            rows,
            by_pair,
            n_orbitals,
        })
    }

    /// Excitations carrying the orbital pair `(p, q)`.
    pub(crate) fn pair(&self, p: usize, q: usize) -> &[(u32, u32, i8)] {
        &self.by_pair[p * self.n_orbitals + q]
    }

    pub(crate) fn len(&self) -> usize {
        self.strings.len()
    }
}
