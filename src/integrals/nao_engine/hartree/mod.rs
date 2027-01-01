//! Classical Hartree potential without resolution of the identity.
//!
//! The RI-V path in [`crate::integrals::nao_engine::ri_v`] can build the
//! Coulomb matrix, but it pays `O(N_points * N_aux^2)` to do it, and it needs
//! an auxiliary basis at all. Mature numeric-atom-centered-orbital codes do
//! not treat the classical term that way: they partition the density onto
//! atoms, expand each atom's share in spherical harmonics, and solve a
//! one-dimensional Poisson equation per angular channel. That is Delley's
//! scheme, and its cost is independent of any auxiliary basis.
//!
//! # References
//!
//! * B. Delley, *An all-electron numerical method for solving the local
//!   density functional for polyatomic molecules*, J. Chem. Phys. **92**, 508
//!   (1990). The partitioned-multipole Hartree solver implemented here.
//! * A. D. Becke, J. Chem. Phys. **88**, 2547 (1988), and R. E. Stratmann,
//!   G. E. Scuseria, M. J. Frisch, Chem. Phys. Lett. **257**, 213 (1996). The
//!   partition of unity that splits the density between centers.
//! * V. Blum et al., Comput. Phys. Commun. **180**, 2175 (2009), and
//!   V. Havu et al., J. Comput. Phys. **228**, 8367 (2009). The realization of
//!   Delley's scheme in a production NAO code, including the separation of the
//!   integration grid from the radial grid used for the Poisson solve and the
//!   distance-switched evaluation with a multipole far field.

pub mod delley;
pub mod free_atom;
#[cfg(all(feature = "nao-fftw", target_os = "linux"))]
pub mod fft_poisson;
#[cfg(all(feature = "nao-fftw", target_os = "linux"))]
pub mod fft_hartree;
#[cfg(all(feature = "nao-fftw", target_os = "linux"))]
pub mod fft_gradient;
#[cfg(all(feature = "nao-fftw", target_os = "linux"))]
pub mod ri_exchange;

pub use delley::{DelleyHartree, DelleyOptions};
pub use free_atom::{FreeAtomRadial, FreeAtomSuperposition};
