//! Orbital ranges of each spin.

use std::ops::Range;

/// One spin: MOs `0..nmo`, occupied `0..nocc` of which `frozen..nocc` are
/// correlated, virtual `nocc..nmo`.
#[derive(Clone, Copy, Debug)]
pub(super) struct SpinSpace {
    pub nmo: usize,
    pub nocc: usize,
    pub frozen: usize,
}

impl SpinSpace {
    /// Correlated occupied orbitals.
    pub fn o(&self) -> usize {
        self.nocc - self.frozen
    }

    pub fn v(&self) -> usize {
        self.nmo - self.nocc
    }

    pub fn occ(&self) -> Range<usize> {
        self.frozen..self.nocc
    }

    pub fn vir(&self) -> Range<usize> {
        self.nocc..self.nmo
    }
}
