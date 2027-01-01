/// Evaluation strategies for the same finite OS generating-function inverse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OsZVariant {
    /// Re-evaluate the explicit factorial sum for every Cartesian component.
    Direct,
    /// Cache affine powers and one-dimensional moment polynomials per primitive.
    Cached,
    /// Factor the pairing sum into univariate moments and cross covariances.
    Factored,
    /// Build moment polynomials by a coefficient-space dependency recurrence.
    CoefficientDp,
}

impl OsZVariant {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Direct => "OS-Z coefficient inverse (direct)",
            Self::Cached => "OS-Z coefficient inverse (cached)",
            Self::Factored => "OS-Z coefficient inverse (factored)",
            Self::CoefficientDp => "OS-Z coefficient inverse (coefficient DP)",
        }
    }
}
