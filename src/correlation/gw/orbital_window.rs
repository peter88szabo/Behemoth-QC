//! The active orbital window: frozen core `nC` and frozen virtuals `nR`.
//!
//! # Why not the MP2 frozen-core type
//!
//! [`crate::correlation::mp2::frozen_core`] already carries a
//! `FrozenCoreOrbitalSpaces`, and reusing it was the first thing considered.
//! It does not fit: it expresses frozen *occupied* orbitals only, with no
//! notion of frozen virtuals; it admits arbitrary sets of MO indices where GW
//! wants QuAcK's contiguous `nC+1 ... nOrb-nR` convention; and it is written
//! for a single spin channel. Bending it would have cost more than this file.
//!
//! # The two windows act on different spaces
//!
//! This is the easiest thing to get backwards, so it is stated plainly:
//!
//! | | removes | shrinks |
//! |---|---|---|
//! | `nC` | lowest occupied orbitals | the occupied space |
//! | `nR` | highest virtual orbitals | the virtual space |
//!
//! Both shrink the set of orbitals that receive a quasiparticle energy, and
//! both shrink the particle-hole dimension `nS` that sizes the RPA problem,
//! `rho`, and every memory estimate for the calculation.
//!
//! **`nR` is the lever with headroom**, which is not true of MP2. Per orbital
//! the two are symmetric -- `nS` falls with the fraction of either space
//! removed -- but a real basis offers a handful of core orbitals against
//! hundreds of virtuals, so `nR` is where the reachable savings are. It is
//! also an approximation with a physical cost, so it is opt-in and reported,
//! never applied silently.
//!
//! # Frozen does not mean absent
//!
//! Frozen orbitals keep their reference eigenvalues and are passed through
//! unchanged. Downstream consumers -- a later BSE above all -- receive a
//! full-length orbital list and need not know whether a core was frozen. This
//! type therefore reports *where the active block sits* inside the full list
//! rather than renumbering it.

use anyhow::{bail, Result};
use std::ops::Range;

/// The correlated orbital window of one spin channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OrbitalWindow {
    frozen_core: usize,
    frozen_virtual: usize,
    occupied: usize,
    orbitals: usize,
}

impl OrbitalWindow {
    /// Every orbital correlated, which is the default everywhere in Behemoth.
    pub fn all_electron(occupied: usize, orbitals: usize) -> Result<Self> {
        Self::new(0, 0, occupied, orbitals)
    }

    /// A window with `frozen_core` orbitals removed from the bottom and
    /// `frozen_virtual` from the top.
    pub fn new(
        frozen_core: usize,
        frozen_virtual: usize,
        occupied: usize,
        orbitals: usize,
    ) -> Result<Self> {
        if occupied == 0 {
            bail!("a GW orbital window needs at least one occupied orbital");
        }
        if occupied >= orbitals {
            bail!(
                "a GW orbital window needs at least one virtual orbital; got {occupied} \
                 occupied of {orbitals}"
            );
        }
        if frozen_core >= occupied {
            bail!(
                "freezing {frozen_core} core orbitals leaves no active occupied orbital out \
                 of {occupied}"
            );
        }
        let virtuals = orbitals - occupied;
        if frozen_virtual >= virtuals {
            bail!(
                "freezing {frozen_virtual} virtual orbitals leaves no active virtual orbital \
                 out of {virtuals}"
            );
        }
        Ok(Self {
            frozen_core,
            frozen_virtual,
            occupied,
            orbitals,
        })
    }

    /// Frozen core count, QuAcK's `nC`.
    pub fn frozen_core(&self) -> usize {
        self.frozen_core
    }

    /// Frozen virtual count, QuAcK's `nR`.
    pub fn frozen_virtual(&self) -> usize {
        self.frozen_virtual
    }

    /// Every orbital, frozen or not.
    pub fn total_orbitals(&self) -> usize {
        self.orbitals
    }

    /// Occupied orbitals, frozen ones included.
    ///
    /// Distinct from [`Self::active_occupied_count`], which excludes the
    /// frozen core. The open-shell driver checks this one because it is what
    /// must agree with the reference's electron count; the active count is a
    /// property of the window alone.
    pub fn occupied_orbitals(&self) -> usize {
        self.occupied
    }

    /// Active occupied orbitals, as indices into the full orbital list.
    pub fn active_occupied(&self) -> Range<usize> {
        self.frozen_core..self.occupied
    }

    /// Active virtual orbitals, as indices into the full orbital list.
    pub fn active_virtual(&self) -> Range<usize> {
        self.occupied..(self.orbitals - self.frozen_virtual)
    }

    /// Every correlated orbital: QuAcK's `nC+1 ... nOrb-nR`, zero-based.
    ///
    /// This is the range `rho(p,q,m)` spans and the range that receives a
    /// quasiparticle energy.
    pub fn active_orbitals(&self) -> Range<usize> {
        self.frozen_core..(self.orbitals - self.frozen_virtual)
    }

    pub fn active_occupied_count(&self) -> usize {
        self.occupied - self.frozen_core
    }

    pub fn active_virtual_count(&self) -> usize {
        self.orbitals - self.frozen_virtual - self.occupied
    }

    pub fn active_orbital_count(&self) -> usize {
        self.active_occupied_count() + self.active_virtual_count()
    }

    /// `nS`, the particle-hole dimension of this channel.
    ///
    /// Sizes the RPA eigenproblem, `rho`, and the memory estimates. The
    /// spectral algorithm scales as `nS^2` in storage and `nS^3` in time, so
    /// this number decides whether a calculation is feasible at all.
    pub fn particle_hole_dimension(&self) -> usize {
        self.active_occupied_count() * self.active_virtual_count()
    }

    /// True when nothing is frozen.
    pub fn is_all_electron(&self) -> bool {
        self.frozen_core == 0 && self.frozen_virtual == 0
    }
}
