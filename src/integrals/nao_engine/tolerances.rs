//! Named numerical tolerances for the NAO engine.
//!
//! Every tolerance has a physical name and a unit. A single shared `epsilon`
//! reused for spline accuracy, grid pruning, orbital screening, and matrix
//! symmetry checks makes convergence studies impossible to interpret, because
//! tightening one control silently moves the others.

/// Independent numerical controls for one integral build.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NaoTolerances {
    /// Orbital magnitude below which a shell is inactive on a batch.
    ///
    /// Applied to a certified upper bound, so a screened orbital is provably
    /// negligible rather than empirically small.
    pub orbital_value: f64,

    /// Largest AO-product magnitude omitted from a three-center grid batch.
    ///
    /// Unlike `orbital_value`, this is evaluated on the actual quadrature
    /// points after AO evaluation. Keeping it separate makes the pair-list
    /// approximation independently convergent and lets `REFERENCE` disable it.
    pub orbital_product: f64,

    /// Grid weight below which a quadrature point is discarded.
    pub grid_weight: f64,

    /// Largest tolerated asymmetry before a matrix is reported as suspect.
    ///
    /// Quadrature makes overlap and kinetic matrices symmetric only up to
    /// round-off; a value far above this indicates a convention or
    /// accumulation defect rather than quadrature noise.
    pub matrix_antisymmetry_alarm: f64,

    /// Largest tolerated deviation of the partition of unity from one.
    pub partition_unity: f64,
}

impl NaoTolerances {
    /// Loose settings for development and quick smoke tests.
    pub const COARSE: Self = Self {
        orbital_value: 1.0e-8,
        grid_weight: 1.0e-11,
        orbital_product: 1.0e-8,
        matrix_antisymmetry_alarm: 1.0e-8,
        partition_unity: 1.0e-10,
    };

    /// Ordinary production settings.
    pub const NORMAL: Self = Self {
        orbital_value: 1.0e-10,
        grid_weight: 1.0e-13,
        orbital_product: 1.0e-10,
        matrix_antisymmetry_alarm: 1.0e-10,
        partition_unity: 1.0e-12,
    };

    /// Tight settings for convergence studies.
    pub const TIGHT: Self = Self {
        orbital_value: 1.0e-12,
        grid_weight: 1.0e-15,
        orbital_product: 1.0e-12,
        matrix_antisymmetry_alarm: 1.0e-12,
        partition_unity: 1.0e-13,
    };

    /// No screening at all, for establishing a screening error budget.
    pub const REFERENCE: Self = Self {
        orbital_value: 0.0,
        grid_weight: 0.0,
        orbital_product: 0.0,
        matrix_antisymmetry_alarm: 1.0e-13,
        partition_unity: 1.0e-13,
    };
}

impl Default for NaoTolerances {
    fn default() -> Self {
        Self::NORMAL
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profiles_are_ordered_from_loose_to_tight() {
        let profiles = [
            NaoTolerances::COARSE,
            NaoTolerances::NORMAL,
            NaoTolerances::TIGHT,
        ];
        for pair in profiles.windows(2) {
            assert!(pair[1].orbital_value < pair[0].orbital_value);
            assert!(pair[1].grid_weight < pair[0].grid_weight);
            assert!(pair[1].orbital_product < pair[0].orbital_product);
        }
    }

    #[test]
    fn reference_profile_disables_screening() {
        assert_eq!(NaoTolerances::REFERENCE.orbital_value, 0.0);
        assert_eq!(NaoTolerances::REFERENCE.grid_weight, 0.0);
    }

    #[test]
    fn the_default_profile_is_normal() {
        assert_eq!(NaoTolerances::default(), NaoTolerances::NORMAL);
    }
}
