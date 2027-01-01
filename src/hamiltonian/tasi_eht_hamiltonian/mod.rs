//! Tasi & Mizukami (1998) SEOEM / SEHMO (EHMO-ASED) energy + analytic gradients.
//!
//! Gy. Tasi and F. Mizukami describe the scaled effective one-electron
//! method in *J. Chem. Inf. Comput. Sci.* **38**, 632–638 (1998),
//! <https://doi.org/10.1021/ci980001z>.
//!
//! Scope (per user request):
//! - Closed-shell energies: build `S`, build `H`, solve `H C = S C ε`,
//!   compute `Eelec`, `Erep`, and `Etot`.
//! - Analytical gradients via Eq. 13 using overlap derivatives and the
//!   energy-weighted density matrix.
//! - Overlap integrals `Sµν` are computed in **exact Slater orbitals** via
//!   [`crate::integrals::slater_ao`], which is what the parameters describe.
//!
//! # Two bases, one model
//!
//! `method = tasi` evaluates the model in Slater orbitals; `method = gtasi`
//! uses the historical path, a rescaled STO-3G contraction per shell. The
//! parameters and every equation are identical — only the integrals differ.
//! For H, C, N, O and F the two overlap matrices agree to about `4e-3`, which
//! is the STO-3G fit error; see [`slater_basis`] for why S and Cl differ more.
//!
//! Tasi and Mizukami's `ζ` are ordinary Slater exponents, not scaling factors:
//! `H 1.324` and `C 5.366 / 1.820 / 1.600` are the textbook Slater's-rules and
//! Clementi-Raimondi values. The Gaussian path formerly multiplied the
//! already-element-scaled STO-3G exponents by `ζ^2`, scaling them twice; see
//! [`scaled_exponents_for_tasi`]. Parameter sets fitted before that correction
//! absorbed the error and need refitting.
//!
//! Parameter file:
//! - `parameters/tasi_eht_parameters.dat` (Tables 2–3 for H and C(sp3)).

// ---------------------------------------------------------------------------
// Module map
//
//   params            fitted constants, the parameter file, the model enums
//   result            the record a single point produces
//   geometry          distances shared by the repulsion and the Hamiltonian
//
//   engine            the boundary: which integral engine supplies S and mu
//   slater_basis        exact Slater orbitals   (method = tasi)
//   gaussian_basis      rescaled STO-3G         (method = gtasi)
//   sto3g_reference     the unit-exponent STO-3G table gaussian_basis rescales
//
//   hamiltonian_core  H_mu nu = 1/2 K_AB (H_mu mu + H_nu nu) S_mu nu
//   density           P, W and Eelec from eigenvectors and occupations
//   repulsion         atom-resolved Erep (TASI)
//   shell_repulsion   shell-resolved Erep (TASI1)
//   dispersion        Tkatchenko-Scheffler on the TASI density
//   dispersion_response / embedding   density response and the MM field
//
//   driver            assembles all of the above into E and dE/dR
//   periodic          Gamma-point matrices and the lattice repulsion sum
//
// The engine axis (Slater / Gaussian) and the repulsion axis (atom / shell)
// are independent, which is why they are separate modules rather than one
// method enum: all four combinations are reachable.
// ---------------------------------------------------------------------------

pub mod density;
pub mod dispersion;
pub mod driver;
pub mod engine;
pub mod gaussian_basis;
pub mod geometry;
pub mod hamiltonian_core;
pub mod params;
pub mod periodic;
pub mod repulsion;
pub mod result;
pub mod shell_repulsion;
pub mod slater_basis;
pub mod sto3g_reference;
mod dispersion_response;
mod embedding;

#[cfg(test)]
mod overlap_profile_tests;
#[cfg(test)]
mod shell_repulsion_tests;
#[cfg(test)]
mod slater_basis_comparison_tests;
#[cfg(test)]
mod test_support;
#[cfg(test)]
mod tests;

// Public API.
pub use params::{
    TasiAtomParams, TasiBasisKind, TasiBondParams, TasiDispersionParams, TasiEhtParams,
    TasiRepulsionKind, TasiShellParams,
};
pub use result::TasiEhtResult;

// Internal re-exports, so the submodules and the tests can keep referring to
// these by their historical `super::` paths.
pub(crate) use gaussian_basis::{
    build_overlap_from_scaled_exps, build_scaled_overlap_matrix, gaussian_ao_data,
    gaussian_dipole_matrices, scaled_exponents_for_tasi, tasi_scaled_dipole_matrices,
};
pub(crate) use hamiltonian_core::{
    build_tasi_seoem_hamiltonian, build_tasi_seoem_hamiltonian_core, AoAtomAndIonization,
};
pub(crate) use geometry::dist_bohr;
pub(crate) use params::{atom_type_label, bond_key};
pub(crate) use repulsion::repulsion_energy;
