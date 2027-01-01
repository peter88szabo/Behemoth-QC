//! Settings for a periodic TASI calculation.

use super::kpoints::MeshOrigin;
use crate::numeric::lattice::Lattice;

/// Settings for a periodic TASI calculation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PeriodicTasiOptions {
    /// Lattice vectors in bohr.
    pub lattice: Lattice,
    /// Distance beyond which an overlap image is dropped, bohr.
    ///
    /// The overlap decays as `exp(-zeta R)`, so this is an exponential
    /// truncation, not an approximation to a slowly converging sum.
    pub overlap_cutoff: f64,
    /// Distance beyond which a repulsion image is dropped, bohr.
    pub repulsion_cutoff: f64,
    /// Electronic temperature for Fermi smearing, kelvin.
    ///
    /// Zero gives sharp occupations, which is fine for an insulator and will
    /// fail to converge sensibly for a metal.
    pub temperature_k: f64,
    /// Brillouin-zone sampling divisions along each reciprocal axis.
    ///
    /// `[1, 1, 1]` is the Gamma point alone, which takes the cheaper real
    /// eigensolver. Anything else builds complex Bloch matrices.
    pub kmesh: [usize; 3],
    /// Where the mesh is anchored; Gamma-centred by default.
    pub mesh_origin: MeshOrigin,
    /// Fold `-k` onto `k`. Halves the work and changes no result.
    pub time_reversal: bool,
    /// Distance beyond which a dispersion image pair is dropped, bohr.
    ///
    /// Unlike the overlap and repulsion cutoffs this one is *not* exponential:
    /// the pair term falls as `R^-6`, so the truncated tail goes as `R_c^-3`.
    /// It therefore has to be far larger than the others, and it is the term
    /// that sets the cost of a periodic dispersion evaluation.
    pub dispersion_cutoff: f64,
}

impl Default for PeriodicTasiOptions {
    fn default() -> Self {
        Self {
            lattice: [[0.0; 3]; 3],
            // Slater overlaps between valence shells are below 1e-10 well
            // inside 20 bohr for every element TASI covers.
            overlap_cutoff: 20.0,
            repulsion_cutoff: 20.0,
            temperature_k: 0.0,
            kmesh: [1, 1, 1],
            mesh_origin: MeshOrigin::GammaCentred,
            time_reversal: true,
            // Roughly 32 angstrom. libmbd's own default is 400 angstrom, which
            // for a molecular-crystal cell is millions of images and far too
            // slow inside a gradient; the residual at this radius is measured
            // in the convergence test rather than assumed.
            dispersion_cutoff: 60.0,
        }
    }
}
