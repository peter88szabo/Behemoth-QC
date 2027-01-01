//! Two-centre one-electron integrals over **Slater-type orbitals** (STOs).
//!
//! This module is an independent integral backend alongside the Gaussian
//! engines in `src/integrals/` and the numerical-orbital engine in
//! `src/integrals/nao_engine/`. It evaluates overlap, kinetic-energy and
//! nuclear-attraction integrals between two exponential (Slater) basis
//! functions placed on different centres.
//!
//! # Why a separate engine
//!
//! A Slater function `r^(n-1) e^(-zeta r) Z_l^m` has the correct nuclear cusp
//! and the correct exponential decay, neither of which a Gaussian expansion
//! reproduces exactly. For extended-Hueckel-type and other semiempirical
//! Hamiltonians the overlap matrix *is* the model, so evaluating it exactly
//! rather than through an STO-nG fit removes an approximation that the
//! parameterisation would otherwise have to absorb.
//!
//! # Method
//!
//! Two-centre integrals separate in prolate spheroidal (confocal elliptic)
//! coordinates, and that is the route taken here:
//!
//! ```text
//! xi  = (r_A + r_B) / R,   xi  in [1, inf)
//! eta = (r_A - r_B) / R,   eta in [-1, 1]
//! dV  = (R/2)^3 (xi^2 - eta^2) dxi deta dphi
//! ```
//!
//! Every factor of the integrand becomes a polynomial in `xi` and `eta` times
//! `exp(-alpha xi - beta eta)`, so the integral collapses onto the classical
//! auxiliary functions
//!
//! ```text
//! A_k(alpha) = integral_1^inf   xi^k  exp(-alpha xi) dxi
//! B_k(beta)  = integral_-1^1    eta^k exp(-beta eta) deta
//! ```
//!
//! which live in [`auxiliary`]. The polynomial bookkeeping is done with an
//! explicit bivariate polynomial type rather than the six nested `DO` loops of
//! the classical Fortran codes, so each factor of the derivation appears once
//! and can be read off the source.
//!
//! Kinetic energy and nuclear attraction are **not** integrated separately.
//! Following Fernandez Rico, Lopez and Ramirez, *J. Comput. Chem.* **9**, 790
//! (1988), Eqs. (5)-(7), both reduce to overlaps with shifted principal
//! quantum numbers; see [`kinetic`] and [`nuclear`]. That is the single
//! largest simplification in this module: one integral kernel serves all three
//! operators.
//!
//! # The axis convention, and why it has its own module
//!
//! Elliptic coordinates force both local `z` axes onto the internuclear line.
//! The classical literature (Mulliken; Roothaan; Silver and Ruedenberg 1968;
//! Jones 1978-1987) points them *at each other* — the "lined-up" or "facing"
//! frame. That frame is **not** the common molecular frame, and integrals in it
//! are not symmetric under exchanging the two centres. Getting this wrong is a
//! documented, recurring defect in extended-Hueckel codes. [`convention`]
//! states the relation, derives it, and converts between the two frames.
//!
//! # Scope
//!
//! Implemented: two-centre overlap, kinetic energy and nuclear attraction in
//! the diatomic (lined-up) frame and in the common frame, for arbitrary `n`,
//! `l` and `m` within the tabulated factorial range.
//!
//! Rotation of a diatomic-frame block into an arbitrary molecular orientation
//! is in [`rotation`], and three-centre nuclear attraction — the one operator
//! that does **not** reduce to an overlap — is in [`three_centre`].
//!
//! Multipole integrals (dipole, second moments, general solid-harmonic
//! moments) are in [`multipole`], and reduce to overlaps by the same
//! shifted-`n` trick.
//!
//! Analytic derivatives are in [`block_gradient`] (Cartesian block gradients)
//! and alongside each operator (radial derivatives).
//!
//! Not implemented here: two-electron integrals.

pub mod auxiliary;
pub mod block_gradient;
pub mod convention;
pub mod gaunt;
pub mod harmonics;
pub mod kinetic;
pub mod multipole;
pub mod nuclear;
pub mod overlap;
pub mod polynomial;
pub mod primitive;
pub mod rotation;
pub mod tables;
pub mod three_centre;

#[cfg(test)]
mod tests;

pub use auxiliary::{auxiliary_a, auxiliary_b, AuxiliaryTables};
pub use block_gradient::{
    channel_angular_momenta, dipole_block_gradient, two_centre_block_from_channels,
    two_centre_block_gradient,
};
pub use convention::{lined_up_to_common_frame_phase, AxisConvention};
pub use kinetic::{kinetic_two_centre, kinetic_two_centre_derivative};
pub use multipole::{
    dipole_block, dipole_on_centre_a, second_moments_on_centre_a,
    dipole_on_centre_a_derivative, solid_harmonic_multipole_on_centre_a,
    solid_harmonic_multipole_on_centre_a_derivative,
};
pub use nuclear::{
    nuclear_attraction_on_centre_a, nuclear_attraction_on_centre_a_derivative,
    nuclear_attraction_on_centre_b, nuclear_attraction_on_centre_b_derivative,
};
pub use overlap::{
    overlap_two_centre, overlap_two_centre_derivative, overlap_two_centre_unnormalized,
    overlap_two_centre_unnormalized_derivative,
};
pub use harmonics::{evaluate_primitive, real_spherical_harmonic};
pub use primitive::SlaterPrimitive;
pub use rotation::{
    frame_with_third_axis, harmonic_rotation_matrix, two_centre_block, SlaterShell,
    TwoCentreOperator,
};
pub use three_centre::{
    nuclear_attraction_three_centre, ThreeCentreGrid, ThreeCentreResult,
};
