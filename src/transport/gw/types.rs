//! Explicit grids and real, Coulomb-whitened vertices for steady-state GW.

use super::super::algebra::{adjoint, eigh, hermitian, norm, Matrix};
use anyhow::{ensure, Result};

/// Uniform cell-centred real-energy mesh, in hartree. Convolutions use zero
/// extension outside the finite window, never circular wraparound. Increasing
/// the window and decreasing step are independent convergence requirements.
#[derive(Clone, Copy, Debug)]
pub struct EnergyMesh {
    pub first: f64,
    pub step: f64,
    pub points: usize,
}
impl EnergyMesh {
    /// Validate finite bounds and cap dense reference storage before allocation.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.first.is_finite()
                && self.step.is_finite()
                && self.step > 0.0
                && (3..=16001).contains(&self.points)
                && self.energy(self.points - 1).is_finite(),
            "invalid GW uniform energy mesh"
        );
        Ok(())
    }
    /// Energy of cell centre i; the cell extends halfway to its neighbours.
    pub fn energy(&self, i: usize) -> f64 {
        self.first + self.step * i as f64
    }
    /// Every possible difference between two electron-grid energies. In
    /// particular zero frequency is exactly at index electron_points-1.
    pub fn transfers(&self) -> Self {
        Self {
            first: -((self.points - 1) as f64) * self.step,
            step: self.step,
            points: 2 * self.points - 1,
        }
    }
}

/// Lesser/greater matrices in one fixed orthonormal active basis. Fermions
/// obey G<=i f A, G>=-i(1-f)A. No spin factor is hidden in this container.
#[derive(Clone, Debug)]
pub struct Keldysh {
    pub lesser: Vec<Matrix>,
    pub greater: Vec<Matrix>,
}
impl Keldysh {
    /// A zero self-energy on the specified grid and matrix dimension.
    pub fn zeros(points: usize, dimension: usize) -> Self {
        Self {
            lesser: vec![Matrix::zeros((dimension, dimension)); points],
            greater: vec![Matrix::zeros((dimension, dimension)); points],
        }
    }
    /// Check anti-Hermiticity and grid/matrix consistency before a convolution.
    pub fn validate(&self, points: usize, dimension: usize) -> Result<()> {
        ensure!(
            self.lesser.len() == points && self.greater.len() == points,
            "GW Keldysh energy-grid mismatch"
        );
        for a in self.lesser.iter().chain(&self.greater) {
            ensure!(
                a.dim() == (dimension, dimension)
                    && a.iter().all(|v| v.re.is_finite() && v.im.is_finite()),
                "invalid GW Keldysh matrix"
            );
            ensure!(
                norm(&(a + adjoint(a))) <= 1e-8 * (1.0 + norm(a)),
                "GW lesser/greater matrix is not anti-Hermitian"
            );
        }
        Ok(())
    }
}

/// Real symmetric RI vertices B_P in sqrt(hartree), with
/// (ij|kl)=sum_P B_P[i,j] B_P[k,l]. The auxiliary Coulomb metric is the
/// identity after whitening. W below is consequently dimensionless, and its
/// instantaneous bare part is I. The active orbitals must be orthonormal.
#[derive(Clone, Debug)]
pub struct Interaction {
    pub(crate) vertices: Vec<Matrix>,
    pub(crate) dimension: usize,
}
impl Interaction {
    /// Validate already-whitened vertices without discarding imaginary phases
    /// of G. The initial Coulomb implementation requires REAL active orbitals;
    /// complex orbital interaction tensors need the appropriate conjugations.
    pub fn new(vertices: Vec<Matrix>) -> Result<Self> {
        ensure!(
            !vertices.is_empty() && vertices.len() <= 256,
            "GW requires 1..256 dense auxiliary vertices"
        );
        let dimension = vertices[0].nrows();
        ensure!(
            (1..=64).contains(&dimension),
            "dense GW active space must contain 1..64 orbitals"
        );
        for b in &vertices {
            hermitian(b, "GW interaction vertex")?;
            ensure!(
                b.dim() == (dimension, dimension) && b.iter().all(|v| v.im.abs() < 1e-12),
                "GW vertices must be real symmetric in one common active basis"
            );
        }
        Ok(Self {
            vertices,
            dimension,
        })
    }
    /// Whiten raw three-centre integrals using the positive auxiliary metric.
    /// Directions below relative_cutoff*lambda_max are removed consistently
    /// from every vertex. Material negative eigenvalues are rejected.
    pub fn from_metric(raw: &[Matrix], metric: &Matrix, relative_cutoff: f64) -> Result<Self> {
        ensure!(
            !raw.is_empty()
                && metric.dim() == (raw.len(), raw.len())
                && relative_cutoff.is_finite()
                && relative_cutoff > 0.0
                && relative_cutoff < 1.0,
            "invalid GW auxiliary metric input"
        );
        ensure!(
            metric.iter().all(|v| v.im.abs() < 1e-12),
            "real GW vertices require a real auxiliary metric"
        );
        let (values, vectors) = eigh(metric)?;
        let largest = *values.last().unwrap();
        ensure!(
            largest > 0.0 && values[0] >= -1e-10 * largest,
            "GW Coulomb metric is not positive semidefinite"
        );
        let mut whitened = Vec::new();
        for (p, &eigenvalue) in values.iter().enumerate() {
            if eigenvalue > relative_cutoff * largest {
                let mut b = Matrix::zeros(raw[0].dim());
                for (q, a) in raw.iter().enumerate() {
                    hermitian(a, "raw GW three-centre vertex")?;
                    ensure!(a.dim() == b.dim(), "raw GW vertex dimensions differ");
                    b += &a.mapv(|v| v * vectors[(q, p)].re / eigenvalue.sqrt());
                }
                whitened.push(b);
            }
        }
        Self::new(whitened)
    }
    /// Number of orthonormal active orbitals.
    pub fn dimension(&self) -> usize {
        self.dimension
    }
    /// Number of retained, whitened Coulomb channels.
    pub fn auxiliary_dimension(&self) -> usize {
        self.vertices.len()
    }
    /// Read-only whitened vertices, useful for independent validation/export.
    pub fn vertices(&self) -> &[Matrix] {
        &self.vertices
    }
}
