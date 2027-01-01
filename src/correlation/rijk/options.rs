//! User options for the in-core RI-JK two-electron approximation.

/// Settings for [`super::RiJkProvider`].
///
/// RI-JK approximates both Coulomb and exchange through the selected
/// density-fitting auxiliary basis.
/// ("JKFIT") basis rather than a Coulomb-only ("JFIT") one -- see the module
/// documentation of [`crate::integrals::ri_jk`] for why.
#[derive(Clone, Debug)]
pub struct RiJkOptions {
    /// Basis-library name of the shared Coulomb/exchange-fitting basis.
    pub auxiliary_basis_name: String,
}

impl Default for RiJkOptions {
    fn default() -> Self {
        Self {
            auxiliary_basis_name: "def2-universal-jkfit".to_string(),
        }
    }
}
