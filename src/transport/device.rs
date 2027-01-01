//! Gaussian AO junction matrices and the interface to converged references.

use super::algebra::{eigh, hermitian, Complex, Matrix};
use anyhow::{ensure, Context, Result};
use ndarray::Array2;

/// A single spin channel of a frozen junction in its native AO basis.
/// H is in hartree and S is dimensionless. Matrices are kept private so the
/// Hermiticity, dimension and positive-metric invariants survive construction.
/// There is no implicit spin multiplier and no orbital occupation constraint.
#[derive(Clone, Debug)]
pub struct Device {
    h: Matrix,
    s: Matrix,
    minimum_overlap: f64,
}

impl Device {
    /// Validate H and S without discarding small overlap directions. A caller
    /// wishing to reduce rank must transform all physical contacts as well.
    pub fn new(h: Matrix, s: Matrix, overlap_floor: f64) -> Result<Self> {
        hermitian(&h, "device Hamiltonian")?;
        hermitian(&s, "device overlap")?;
        ensure!(
            h.dim() == s.dim(),
            "Hamiltonian and overlap dimensions differ"
        );
        ensure!(
            overlap_floor.is_finite() && overlap_floor >= 0.0,
            "invalid overlap cutoff"
        );
        let (values, _) = eigh(&s)?;
        ensure!(
            values[0] > overlap_floor,
            "device overlap minimum {:.6e} is below cutoff {overlap_floor:.6e}",
            values[0]
        );
        Ok(Self {
            h,
            s,
            minimum_overlap: values[0],
        })
    }

    /// Import Behemoth's real AO matrices, preserving their hartree units and
    /// shell order. Real matrices become complex only for the open-system solve.
    pub fn from_real(h: &Array2<f64>, s: &Array2<f64>, overlap_floor: f64) -> Result<Self> {
        Self::new(
            h.mapv(|v| Complex::new(v, 0.0)),
            s.mapv(|v| Complex::new(v, 0.0)),
            overlap_floor,
        )
    }

    /// Extract both collinear channels from a converged Behemoth reference.
    /// Closed-shell references deliberately return two channels too: either
    /// sum them once or evaluate one and explicitly apply degeneracy two.
    /// HF/hybrid matrices define a frozen model; physical lead matching and
    /// nonlocal exchange across boundaries remain the user's model choices.
    pub fn from_reference(
        reference: &crate::reference::OrbitalReference<'_>,
        overlap_floor: f64,
    ) -> Result<[Self; 2]> {
        ensure!(
            reference.converged,
            "transport requires a converged reference"
        );
        Ok([
            Self::from_real(
                reference
                    .alpha
                    .fock
                    .context("reference has no alpha AO Hamiltonian")?,
                reference.overlap,
                overlap_floor,
            )?,
            Self::from_real(
                reference
                    .beta
                    .fock
                    .context("reference has no beta AO Hamiltonian")?,
                reference.overlap,
                overlap_floor,
            )?,
        ])
    }

    /// Native AO Hamiltonian in hartree.
    pub fn hamiltonian(&self) -> &Matrix {
        &self.h
    }
    /// Native AO overlap, dimensionless.
    pub fn overlap(&self) -> &Matrix {
        &self.s
    }
    /// Number of retained AO functions in this spin channel.
    pub fn dimension(&self) -> usize {
        self.h.nrows()
    }
    /// Smallest overlap eigenvalue, useful for diffuse-basis diagnostics.
    pub fn minimum_overlap(&self) -> f64 {
        self.minimum_overlap
    }

    /// Change the energy origin H -> H + u S. Shift lead Hamiltonians and
    /// chemical potentials by the same u to leave physical predictions invariant.
    pub fn shifted(&self, u: f64) -> Result<Self> {
        ensure!(u.is_finite(), "nonfinite energy shift");
        Self::new(&self.h + &self.s.mapv(|v| v * u), self.s.clone(), 0.0)
    }

    /// Bare inverse pencil z S - H, with z in hartree.
    pub(crate) fn pencil(&self, z: Complex) -> Matrix {
        self.s.mapv(|v| z * v) - &self.h
    }
}
