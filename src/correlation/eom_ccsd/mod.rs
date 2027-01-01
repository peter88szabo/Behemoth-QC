//! Equation-of-motion CCSD for neutral excitations of closed shells.
mod compact;
mod derivatives;
mod driver;
mod equations;
mod integrals;
mod jacobian;
mod packed;
mod response;
mod ri;
mod sigma;
mod spin;
mod star;
mod tensor;
mod types;
mod workspace;

pub use derivatives::{
    closed_shell_eom_ccsd_fd_hessian, closed_shell_eom_ccsd_gradient, EomGradient,
};
pub use driver::closed_shell_eom_ccsd;
pub use types::{EomAlgorithm, EomOptions, EomResult, EomRoot, EomSpin};

#[cfg(test)]
mod tests;
