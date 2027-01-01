mod backend;
mod native;
mod native_angular;
mod native_radial;
mod native_screen;
mod native_gaussian;
mod native_shifted;
mod native_derivatives;
mod native_hessian;
mod data;
mod integrals;
mod parser;

pub use backend::EcpBackend;
pub use integrals::{second_derivative_matrices,second_derivative_matrices_with_backend};
pub use data::{Ecp, EcpTerm};
pub use integrals::{contract_gradient, derivative_matrices, matrix, matrix_with_backend, derivative_matrices_with_backend};
pub use parser::{read_ecp_for_element, parse_ecp_for_element};

#[cfg(test)]
mod tests;

#[cfg(test)]
mod native_tests;
