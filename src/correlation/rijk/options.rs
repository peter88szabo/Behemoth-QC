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

impl RiJkOptions {
    /// Prefer a matched Coulomb/exchange fit for the four unaugmented cc-pVnZ
    /// families in the library. A -rifit set fits *correlation* and is not a
    /// substitute for a JKFIT set. For mixed, augmented, custom and def2 orbital
    /// bases use the universal fit. Keep one domain for all atoms, including
    /// the ghost centres in a counterpoise calculation.
    pub fn preferred_basis(name: &str) -> &'static str {
        let name = std::path::Path::new(name)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(name);
        match name.to_ascii_lowercase().as_str() {
            "cc-pvdz" => "cc-pvdz-ri-jk_mrcc",
            "cc-pvtz" => "cc-pvtz-ri-jk_mrcc",
            "cc-pvqz" => "cc-pvqz-ri-jk_mrcc",
            "cc-pv5z" => "cc-pv5z-ri-jk_mrcc",
            _ => "def2-universal-jkfit",
        }
    }
}
