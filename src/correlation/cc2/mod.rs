//! Closed-shell second-order approximate coupled-cluster theory (CC2).
//!
//! O. Christiansen, H. Koch and P. Jørgensen, Chem. Phys. Lett. 243,
//! 409 (1995), <https://doi.org/10.1016/0009-2614(95)00841-Q>.

mod derivatives;
pub(super) mod driver;
pub(super) mod equations;
pub(super) mod fit;
pub(super) mod plan;
mod response;
mod solve;
#[cfg(test)]
mod tests;
mod types;

pub use derivatives::{
    closed_shell_cc2_gradient, closed_shell_cc2_hessian, Cc2Gradient, Cc2Hessian,
};
pub use driver::closed_shell_cc2;
pub use types::{Cc2Options, Cc2Result, Cc2Root, Cc2Spin};

// Shared second-order response machinery. The ADC recording has no T1.
pub(super) use derivatives::{gradient, hessian};
pub(super) use driver::energy;
pub(super) use types::Theory;
