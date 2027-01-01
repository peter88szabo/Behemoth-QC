//! Native job interface shared by library clients and the executable.
//! Electronic-structure drivers remain usable separately for advanced work.

mod calculation;
mod config;
mod corrections;
mod declaration;
#[cfg(feature = "libxc")]
mod dft;
mod geometry;
mod grid;
mod hartree_fock;
mod input;
mod method;
mod optimization;
mod post_scf;
mod response;
mod results;
mod ring;
mod solvent;
mod spectroscopy;
mod spectroscopy_options;
mod spectroscopy_result;
mod vibrations;
mod xtb;

pub use config::{Calculation, Control, Excitations, Spin, SpinChannel, Task};
pub use method::Method;
pub use results::{
    CalculationResult, Excitation, Geometry, OptimizationStep, Orbitals, Thermochemistry,
    Vibrations,
};

pub use spectroscopy::archive::{VibronicReplay, ReplayedSpectrum};
pub use spectroscopy_options::{BandSolver, SpectroscopyOptions, VibrationalAnalysis};
pub use spectroscopy_result::{
    ModeMixing, OpticalBand, SpectralLine, SpectroscopicSurface, SpectroscopyResult, StokesLine,
};
