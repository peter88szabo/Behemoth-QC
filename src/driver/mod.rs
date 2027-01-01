//! CLI-independent calculation requests and resolved method capabilities.
//!
//! Frontends translate their own syntax into [`CalculationRequest`]. Numerical
//! drivers and workflow validation can then reason about electronic methods,
//! two-electron backends, and requested tasks without depending on CLI flags.

mod capabilities;
mod execution;
mod request;

pub use capabilities::{resolve_capabilities, MethodCapabilities, ResolvedCapabilities};
pub use execution::{execute_calculation, CalculationExecutor};
pub use request::{CalculationRequest, CalculationTask, ElectronicMethod, TwoElectronModel};
