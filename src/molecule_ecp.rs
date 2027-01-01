//! Effective ionic charges for scalar-ECP molecular Hamiltonians.
use crate::molecule::{AtomType, Molecule};

impl AtomType {
    /// Charge of the explicit-electron Hamiltonian: Z minus replaced core.
    /// This enters Coulomb attraction, ion-ion repulsion and charge moments.
    /// Chemical tables, masses and integration-grid radii continue to use Z.
    pub fn effective_nuclear_charge(&self) -> u8 {
        if self.ghost {
            0
        } else {
            self.nproton - self.ecp.as_ref().map_or(0, |e| e.core_electrons)
        }
    }
}

impl Molecule {
    /// Whether this Gaussian molecular basis contains a real scalar ECP centre.
    pub fn has_ecp(&self) -> bool {
        self.atom.iter().any(|a| a.ecp.is_some() && !a.ghost)
    }
}
