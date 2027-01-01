//! The integral engine behind TASI, and the boundary of what it owns.
//!
//! TASI is **one model** with two independent choices:
//!
//! | axis | values | selected by |
//! |------|--------|-------------|
//! | integral engine | Slater, Gaussian | [`super::TasiBasisKind`] |
//! | repulsion resolution | atom, shell | [`super::TasiRepulsionKind`] |
//!
//! All four combinations are meaningful and reachable (`tasi`, `gtasi`,
//! `tasi1`, `gtasi1`), because the two axes have nothing to do with each other.
//!
//! # What the engine owns, and what it does not
//!
//! The engine produces exactly three things:
//!
//! * the overlap matrix `S`,
//! * its Cartesian derivative,
//! * the AO dipole matrices,
//!
//! plus the per-AO `(atom index, ionization)` list that indexes them. That is
//! the complete set of quantities that depend on how an atomic orbital is
//! represented.
//!
//! **Everything else is shared and must stay outside this module**, because it
//! depends only on nuclear positions, shell occupancies and fitted parameters:
//!
//! * the short-range repulsion `E_rep` and its gradient (see
//!   [`super::shell_repulsion`]) — a classical two-body term over nuclei;
//! * the Tkatchenko-Scheffler dispersion and its density response;
//! * the SEOEM Hamiltonian `H_mu mu = -I_mu`,
//!   `H_mu nu = (1/2) K_AB (H_mu mu + H_nu nu) S_mu nu`;
//! * the generalized eigenproblem, the energy-weighted density, embedding, and
//!   the assembly of the gradient.
//!
//! Collecting the engine-dependent parts here is what makes that split visible.
//! Before this module existed the choice was matched in three separate places,
//! and the fact that repulsion and dispersion were shared was true by accident
//! rather than by construction.
//!
//! # Adding an engine
//!
//! Implement the three methods below for the new variant. Nothing else in the
//! TASI driver should need to change — which is the test of whether the
//! boundary is in the right place.

use anyhow::Result;
use ndarray::Array2;

use super::{slater_basis, TasiBasisKind, TasiEhtParams};
use crate::molecule::Molecule;

/// The overlap matrix and the per-AO data that indexes it.
pub struct TasiOverlap {
    /// Overlap matrix in the AO basis.
    pub matrix: Array2<f64>,
    /// `(atom index, ionization potential)` per AO, for the Hamiltonian.
    pub ao_data: Vec<(usize, f64)>,
}

/// The overlap together with its Cartesian derivative.
pub struct TasiOverlapWithGradient {
    /// Overlap matrix and per-AO data.
    pub overlap: TasiOverlap,
    /// `gradient[mu][nu]` is `d S_mu nu / d R_B`, the derivative with respect to
    /// the centre carrying orbital `nu`. `None` for the Gaussian engine, which
    /// differentiates per AO pair inline instead of tabulating.
    pub gradient: Option<Vec<Vec<[f64; 3]>>>,
}

impl TasiBasisKind {
    /// Overlap matrix and per-AO data for this engine.
    pub fn overlap(self, mol: &mut Molecule, params: &TasiEhtParams) -> Result<TasiOverlap> {
        // The Gaussian engine needs `ao_data_flat`; the Slater engine builds its
        // own AO list and does not. Flattening unconditionally keeps the Gaussian
        // path correct without constraining the Slater one.
        mol.flatten_atom_orbital_info_for_hamiltonian();
        match self {
            Self::Gaussian => {
                let scaled = super::scaled_exponents_for_tasi(mol, params)?;
                let matrix = super::build_overlap_from_scaled_exps(mol, &scaled)?;
                Ok(TasiOverlap {
                    matrix,
                    ao_data: super::gaussian_ao_data(mol, params)?,
                })
            }
            Self::Slater => {
                let basis = slater_basis::build_slater_basis(mol, params)?;
                Ok(TasiOverlap {
                    matrix: slater_basis::slater_overlap_from_basis(&basis),
                    ao_data: slater_basis::slater_ao_descriptors(&basis),
                })
            }
        }
    }

    /// Overlap and its derivative.
    ///
    /// The two engines differ in *where* the derivative is formed, not in what
    /// it means: the Slater engine tabulates it per AO pair up front, while the
    /// Gaussian engine differentiates each contracted pair inline inside the
    /// gradient loop. The caller handles the `None` case by taking the inline
    /// route.
    pub fn overlap_with_gradient(
        self,
        mol: &mut Molecule,
        params: &TasiEhtParams,
    ) -> Result<TasiOverlapWithGradient> {
        mol.flatten_atom_orbital_info_for_hamiltonian();
        match self {
            Self::Gaussian => Ok(TasiOverlapWithGradient {
                overlap: self.overlap(mol, params)?,
                gradient: None,
            }),
            Self::Slater => {
                let basis = slater_basis::build_slater_basis(mol, params)?;
                let (matrix, gradient) = slater_basis::slater_overlap_and_gradient(&basis);
                Ok(TasiOverlapWithGradient {
                    overlap: TasiOverlap {
                        matrix,
                        ao_data: slater_basis::slater_ao_descriptors(&basis),
                    },
                    gradient: Some(gradient),
                })
            }
        }
    }

    /// Cartesian AO dipole matrices about `origin`.
    ///
    /// These must come from the same engine as `S`, or transition moments refer
    /// to different orbitals than the eigenvectors they are contracted with.
    pub fn dipole_matrices(
        self,
        mol: &mut Molecule,
        params: &TasiEhtParams,
        origin: [f64; 3],
    ) -> Result<[Array2<f64>; 3]> {
        mol.flatten_atom_orbital_info_for_hamiltonian();
        match self {
            Self::Gaussian => super::gaussian_dipole_matrices(mol, params, origin),
            Self::Slater => {
                let basis = slater_basis::build_slater_basis(mol, params)?;
                Ok(slater_basis::slater_dipole_matrices(&basis, origin))
            }
        }
    }

    /// Human-readable name, for output headers.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Slater => "exact Slater orbitals",
            Self::Gaussian => "rescaled STO-3G expansion",
        }
    }

    /// Whether this engine needs a Gaussian basis-set file to be loaded.
    ///
    /// The Slater engine builds its basis from the parameter file alone.
    pub const fn requires_gaussian_basis_set(self) -> bool {
        matches!(self, Self::Gaussian)
    }
}
