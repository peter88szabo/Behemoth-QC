//! Neutral, strict second-order algebraic diagrammatic construction.
//! Restricted, closed-shell reference with independent singlet and triplet
//! sectors. The optional RI fit applies only to the ADC interaction.
mod driver;
mod equations;
mod integrals;
#[cfg(test)]
mod tests;
mod types;

pub use driver::{closed_shell_adc2, closed_shell_adc2_gradient, closed_shell_adc2_hessian};
pub(super) use equations::record;
pub(super) use integrals::Direct;
pub use types::{Adc2Options, Adc2Scaling};

// Keep the state ordering, tracking convention, derivative units and
// diagnostics identical for the two second-order response methods.
pub use super::cc2::{
    Cc2Gradient as Adc2Gradient, Cc2Hessian as Adc2Hessian, Cc2Options as Adc2ResponseOptions,
    Cc2Result as Adc2Result, Cc2Root as Adc2Root, Cc2Spin as Adc2Spin,
};
