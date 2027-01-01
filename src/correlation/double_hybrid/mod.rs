mod method;
mod fitting;
pub use fitting::resolve_pair_auxiliary;
mod dispersion;
#[cfg(feature = "libxc")]
mod functional;
#[cfg(feature = "libxc")]
mod driver;
#[cfg(feature = "libxc")]
mod derivatives;
#[cfg(feature = "libxc")]
pub mod excited;
mod pt2;
mod result;

pub use method::{DoubleHybridMethod, DoubleHybridOptions};
#[cfg(feature = "libxc")]
pub use driver::{
    restricted, restricted_with_aux, unrestricted, unrestricted_with_aux,
    RestrictedDoubleHybridResult, UnrestrictedDoubleHybridResult,
};
#[cfg(feature = "libxc")]
pub use derivatives::{
    restricted_gradient, restricted_hessian, unrestricted_gradient, unrestricted_hessian,
    DoubleHybridReference, DoubleHybridScf,
};
pub use result::DoubleHybridEnergy;

#[cfg(all(test, feature = "libxc"))]
mod tests;
#[cfg(all(test, feature = "libxc"))]
mod derivative_tests;
#[cfg(all(test, feature = "libxc"))]
mod p86_grid_test;
