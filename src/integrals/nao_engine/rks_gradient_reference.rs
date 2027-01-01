//! Identity of the discrete NAO RKS energy differentiated by the force driver.
//!
//! The Pulay term uses the converged eigenvalues and eigenvectors. The Coulomb
//! derivative also needs the retained fit or the adjoint potential on precisely
//! the original grid. Equal matrix dimensions do not imply equal functions,
//! integration points or stationary states. Keep small records by value, share
//! the immutable radial tables via Arc and stream the large numerical buffers
//! through SHA-256. No second molecular grid or AO cache is allocated.

use super::{MolecularAuxiliary, NaoBasis, NaoGrid, NaoRhfOptions, NaoRksResult, NaoXcModel};
use crate::integrals::nao_engine::{eval::DerivativeOrder, tolerances::NaoTolerances};
use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};

/// The concrete XC implementation, component settings and exact-exchange
/// mixing jointly determine the energy and its derivative at a given density.
#[derive(Clone, Debug, PartialEq)]
struct Model {
    implementation: &'static str,
    name: &'static str,
    parameters: Option<Vec<(&'static str, u64)>>,
    exchange: f64,
    order: DerivativeOrder,
}

impl Model {
    /// Record the dimensionless exchange fraction separately from the local
    /// functional. In particular PBE with and without exact exchange differs.
    fn from_model(model: &dyn NaoXcModel) -> Self {
        Self {
            implementation: model.gradient_model_type(),
            name: model.name(),
            parameters: model.gradient_parameters(),
            exchange: model.exchange_fraction(),
            order: model.required_order(),
        }
    }
}

/// Numerical definition of the fit, screening, retained AO space, free-atom
/// reference and SCF accuracy. The iterative path, print labels and storage
/// policy can change without altering a given stationary determinant.
#[derive(Clone, Debug, PartialEq)]
struct Settings {
    screening: NaoTolerances,
    metric: [f64; 3],
    overlap_floor: f64,
    convergence: [f64; 3],
    occupations: Option<Vec<f64>>,
}

impl Settings {
    /// Copy the tolerances in their native SCF units and the per-orbital
    /// electron counts used by the FFT free-atom reference, if present.
    fn from_options(options: &NaoRhfOptions) -> Self {
        Self {
            screening: options.tolerances,
            metric: [
                options.metric.absolute_cut,
                options.metric.relative_cut,
                options.metric.screening,
            ],
            overlap_floor: options.overlap_eigenvalue_floor,
            convergence: [
                options.scf.energy_tolerance,
                options.scf.density_tolerance,
                options.scf.orbital_gradient_tolerance,
            ],
            occupations: options.atomic_occupations.as_ref().map(|a| a.0.clone()),
        }
    }
}

/// Stream the quadrature in its actual order. Each point in bohr, its final
/// and unpartitioned volume weights, angular weight, parent and shell must
/// travel together when an atom moves. Batch boundaries and enclosing spheres
/// determine screening. A different grouping may change the discrete energy.
fn grid_signature(grid: &NaoGrid) -> [u8; 32] {
    let mut sha = Sha256::new();
    sha.update(b"NAO-RKS-grid-v1");
    sha.update(grid.len().to_le_bytes());
    for (g, point) in grid.points().iter().enumerate() {
        for x in point {
            sha.update(x.to_le_bytes());
        }
        sha.update(grid.weights()[g].to_le_bytes());
        sha.update(grid.raw_weights()[g].to_le_bytes());
        sha.update(grid.angular_weight()[g].to_le_bytes());
        sha.update(grid.parent_atom()[g].to_le_bytes());
        sha.update(grid.shell_index()[g].to_le_bytes());
    }
    sha.update(grid.centers().len().to_le_bytes());
    for (atom, center) in grid.centers().iter().enumerate() {
        for x in center {
            sha.update(x.to_le_bytes());
        }
        let radii = grid.shell_radii(atom);
        sha.update(radii.len().to_le_bytes());
        for r in radii {
            sha.update(r.to_le_bytes());
        }
    }
    sha.update(grid.batches().len().to_le_bytes());
    for batch in grid.batches() {
        sha.update(batch.start.to_le_bytes());
        sha.update(batch.end.to_le_bytes());
        for x in batch.center {
            sha.update(x.to_le_bytes());
        }
        sha.update(batch.radius.to_le_bytes());
    }
    sha.finalize().into()
}

/// Protect public result fields used by the gradient, including tensor shapes
/// and occupation count. A change to C or ε changes W = 2 C_occ ε C_occᵀ
/// even if the spin-summed AO density D was left untouched. Include the
/// energy components (Hartree) so the gradient cannot be relabeled after SCF.
fn state_signature(result: &NaoRksResult) -> [u8; 32] {
    let mut sha = Sha256::new();
    sha.update(b"NAO-RKS-state-v1");
    sha.update(result.occupied_count.to_le_bytes());
    for energy in [
        result.total_energy,
        result.electronic_energy,
        result.nuclear_repulsion,
        result.exchange_correlation_energy,
    ] {
        sha.update(energy.to_le_bytes());
    }
    sha.update(result.orbital_energies.len().to_le_bytes());
    for eps in &result.orbital_energies {
        sha.update(eps.to_le_bytes());
    }
    for matrix in [&result.density, &result.molecular_orbitals] {
        sha.update(matrix.nrows().to_le_bytes());
        sha.update(matrix.ncols().to_le_bytes());
        for entry in matrix {
            sha.update(entry.to_le_bytes());
        }
    }
    sha.finalize().into()
}

#[cfg(all(feature = "nao-fftw", target_os = "linux"))]
use crate::integrals::nao_engine::hartree::fft_hartree::{FftAssignment, FftMeshOrigin};

/// The actual stencil and origin define the derivative of the FFT Hartree
/// energy. Cache availability and scratch limits only change its evaluation.
#[cfg(all(feature = "nao-fftw", target_os = "linux"))]
#[derive(Clone, Debug, PartialEq)]
struct Mesh {
    center: [f64; 3],
    size: usize,
    spacing: f64,
    origin: FftMeshOrigin,
    assignment: FftAssignment,
}

#[cfg(all(feature = "nao-fftw", target_os = "linux"))]
impl Mesh {
    /// Retain the original padded mesh geometry in bohr and its assignment
    /// rule, independently of any later reduction in cache capacity.
    fn of(result: &NaoRksResult) -> Option<Self> {
        result.fft_gradient.as_ref().map(|field| Self {
            center: field.mesh_center,
            size: field.original_dimension,
            spacing: field.spacing,
            origin: field.origin,
            assignment: field.assignment,
        })
    }
}

/// Private snapshot held by every SCF result that can supply a force.
#[derive(Clone, Debug)]
pub(super) struct GradientReference {
    basis: NaoBasis,
    auxiliary: MolecularAuxiliary,
    nuclei: Vec<([f64; 3], f64)>,
    model: Model,
    settings: Settings,
    grid: [u8; 32],
    state: [u8; 32],
    #[cfg(all(feature = "nao-fftw", target_os = "linux"))]
    mesh: Option<Mesh>,
}

impl GradientReference {
    /// Save the converged energy definition once. Orbital and auxiliary
    /// clones share their radial data and still compare by numerical value
    /// when a caller independently reconstructs an identical basis.
    pub(super) fn capture(
        basis: &NaoBasis,
        auxiliary: &MolecularAuxiliary,
        grid: &NaoGrid,
        nuclei: &[([f64; 3], f64)],
        model: &dyn NaoXcModel,
        options: &NaoRhfOptions,
        result: &NaoRksResult,
    ) -> Self {
        Self {
            basis: basis.clone(),
            auxiliary: auxiliary.clone(),
            nuclei: nuclei.to_vec(),
            model: Model::from_model(model),
            settings: Settings::from_options(options),
            grid: grid_signature(grid),
            state: state_signature(result),
            #[cfg(all(feature = "nao-fftw", target_os = "linux"))]
            mesh: Mesh::of(result),
        }
    }
}

impl NaoRksResult {
    /// Validate before constructing the energy-weighted density or reusing
    /// integrals. Matching is exact because a finite displacement requires
    /// its own converged solution even when it is below an SCF tolerance.
    /// The present gradient has one moving center per nucleus, in bohr,
    /// with the corresponding point charge in units of e.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn validate_gradient_inputs(
        &self,
        basis: &NaoBasis,
        auxiliary: &MolecularAuxiliary,
        grid: &NaoGrid,
        centers: &[[f64; 3]],
        nuclei: &[([f64; 3], f64)],
        model: &dyn NaoXcModel,
        options: &NaoRhfOptions,
    ) -> Result<()> {
        let saved = self
            .gradient_reference
            .as_ref()
            .context("NAO RKS gradient has no retained SCF reference")?;
        ensure!(
            nuclei == saved.nuclei
                && centers.len() == nuclei.len()
                && nuclei.iter().zip(centers).all(|((r, _), c)| r == c),
            "NAO RKS gradient centers or nuclear charges differ from the SCF reference"
        );
        ensure!(
            *basis == saved.basis
                && basis
                    .shells()
                    .iter()
                    .all(|s| centers.get(s.atom_index) == Some(&s.center)),
            "NAO RKS gradient orbital basis or placement differs from the SCF reference"
        );
        ensure!(
            *auxiliary == saved.auxiliary
                && auxiliary
                    .placed()
                    .iter()
                    .all(|a| centers.get(a.atom_index) == Some(&a.center)),
            "NAO RKS gradient auxiliary basis or placement differs from the SCF reference"
        );
        let supplied = Model::from_model(model);
        ensure!(
            saved.model.parameters.is_some() && supplied.parameters.is_some(),
            "NAO RKS gradients require declared gradient_parameters for a stateful XC model"
        );
        ensure!(
            supplied == saved.model,
            "NAO RKS gradient XC model or exchange fraction differs from the SCF reference"
        );
        ensure!(
            Settings::from_options(options) == saved.settings,
            "NAO RKS gradient options or tolerances differ from the SCF reference"
        );
        #[cfg(all(feature = "nao-fftw", target_os = "linux"))]
        ensure!(
            Mesh::of(self) == saved.mesh,
            "NAO RKS gradient FFT mesh or assignment differs from the SCF reference"
        );
        ensure!(
            state_signature(self) == saved.state,
            "NAO RKS gradient energy, density or orbitals changed after the SCF"
        );
        ensure!(
            grid.centers() == centers && grid_signature(grid) == saved.grid,
            "NAO RKS gradient grid, point order or batch screening differs from the SCF reference"
        );
        Ok(())
    }
}
