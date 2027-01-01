//! Reading a periodic cell off the command line.
//!
//! # Units
//!
//! The lattice is given in the same units as the geometry -- angstrom by
//! default -- because a cell written in bohr next to coordinates written in
//! angstrom is not a syntax error, it is a silently wrong calculation that
//! still converges. `lattice_units` overrides both the lattice and the
//! cutoffs together, so the two can never disagree.

use anyhow::{bail, Result};

use super::Cli;
use behemoth::hamiltonian::tasi_eht_hamiltonian::periodic::{
    PeriodicTasiOptions, RelaxationMode,
};
use behemoth::numeric::lattice::{determinant, Lattice};

const ANGSTROM_TO_BOHR: f64 = 1.0 / 0.529_177_210_903;

/// Units the lattice and the periodic cutoffs are written in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum LatticeUnits {
    #[default]
    Angstrom,
    Bohr,
}

impl LatticeUnits {
    /// Multiplier that takes a length in these units to bohr.
    fn to_bohr(self) -> f64 {
        match self {
            Self::Angstrom => ANGSTROM_TO_BOHR,
            Self::Bohr => 1.0,
        }
    }
}

pub(crate) fn parse_lattice_units(value: &str) -> Result<LatticeUnits> {
    match value.trim().to_ascii_lowercase().as_str() {
        "angstrom" | "angstroms" | "ang" | "a" => Ok(LatticeUnits::Angstrom),
        "bohr" | "au" | "atomic" => Ok(LatticeUnits::Bohr),
        other => bail!("unknown lattice units `{other}`; use `angstrom` or `bohr`"),
    }
}

/// Parse a lattice from three or nine numbers.
///
/// Three numbers are the orthorhombic case `a b c`, which is what most cells
/// are and what nobody should have to write nine numbers for. Nine numbers are
/// the general case, row by row: `a1x a1y a1z a2x a2y a2z a3x a3y a3z`.
pub(crate) fn parse_lattice(value: &str, units: LatticeUnits) -> Result<Lattice> {
    let numbers = value
        .split([',', ';', ' ', '\t', '\n'])
        .filter(|token| !token.is_empty())
        .map(|token| {
            token
                .parse::<f64>()
                .map_err(|_| anyhow::anyhow!("`{token}` in the lattice is not a number"))
        })
        .collect::<Result<Vec<f64>>>()?;

    let scale = units.to_bohr();
    let lattice: Lattice = match numbers.len() {
        3 => [
            [numbers[0] * scale, 0.0, 0.0],
            [0.0, numbers[1] * scale, 0.0],
            [0.0, 0.0, numbers[2] * scale],
        ],
        9 => {
            let mut rows = [[0.0f64; 3]; 3];
            for (index, value) in numbers.iter().enumerate() {
                rows[index / 3][index % 3] = value * scale;
            }
            rows
        }
        other => bail!(
            "a lattice needs 3 numbers (orthorhombic `a b c`) or 9 (three row vectors), got {other}"
        ),
    };

    // A singular cell has no volume, so the image enumeration cannot terminate.
    let volume = determinant(&lattice);
    if volume.abs() < 1.0e-8 {
        bail!("the lattice vectors are linearly dependent (cell volume {volume:.3e} bohr^3)");
    }
    Ok(lattice)
}

/// Hartree per bohr cubed in one gigapascal.
///
/// Pressure is given in GPa because that is the unit a crystallographer
/// actually has; the model works in atomic units.
pub(crate) const GPA_PER_AU: f64 = 29421.0265;

/// What a periodic relaxation is allowed to move.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum RelaxationChoice {
    /// Atoms and cell together.
    #[default]
    Both,
    AtomsOnly,
    CellOnly,
}

impl RelaxationChoice {
    pub(crate) fn mode(self) -> RelaxationMode {
        match self {
            Self::Both => RelaxationMode::AtomsAndCell,
            Self::AtomsOnly => RelaxationMode::AtomsOnly,
            Self::CellOnly => RelaxationMode::CellOnly,
        }
    }
}

pub(crate) fn parse_relaxation(value: &str) -> Result<RelaxationChoice> {
    match value.trim().to_ascii_lowercase().replace(['-', '_'], "").as_str() {
        "both" | "atomsandcell" | "all" | "full" | "vc" | "variablecell" => {
            Ok(RelaxationChoice::Both)
        }
        "atoms" | "atomsonly" | "positions" | "ions" => Ok(RelaxationChoice::AtomsOnly),
        "cell" | "cellonly" | "lattice" => Ok(RelaxationChoice::CellOnly),
        other => bail!("unknown relaxation target `{other}`; use `both`, `atoms` or `cell`"),
    }
}

/// Parse a Brillouin-zone mesh from one or three integers.
///
/// One number is the isotropic mesh `n n n`. Three are the divisions along
/// each reciprocal axis, which is what a slab or a chain wants: sampling a
/// direction the system is not periodic in wastes work and changes nothing.
pub(crate) fn parse_kmesh(value: &str) -> Result<[usize; 3]> {
    let numbers = value
        .split([',', ';', ' ', '\t', 'x', 'X'])
        .filter(|token| !token.is_empty())
        .map(|token| {
            token
                .parse::<usize>()
                .map_err(|_| anyhow::anyhow!("`{token}` in the k-point mesh is not an integer"))
        })
        .collect::<Result<Vec<usize>>>()?;
    let mesh = match numbers.len() {
        1 => [numbers[0]; 3],
        3 => [numbers[0], numbers[1], numbers[2]],
        other => bail!("a k-point mesh needs 1 or 3 integers, got {other}"),
    };
    if mesh.iter().any(|&n| n == 0) {
        bail!("a k-point mesh needs at least one division along each axis, got {mesh:?}");
    }
    Ok(mesh)
}

/// The periodic options, or `None` when no cell was requested.
pub(crate) fn periodic_options_from_cli(cli: &Cli) -> Result<Option<PeriodicTasiOptions>> {
    let Some(text) = cli.lattice.as_deref() else {
        return Ok(None);
    };
    let units = cli.lattice_units;
    let scale = units.to_bohr();
    let defaults = PeriodicTasiOptions::default();
    Ok(Some(PeriodicTasiOptions {
        lattice: parse_lattice(text, units)?,
        overlap_cutoff: cli
            .periodic_overlap_cutoff
            .map_or(defaults.overlap_cutoff, |value| value * scale),
        repulsion_cutoff: cli
            .periodic_repulsion_cutoff
            .map_or(defaults.repulsion_cutoff, |value| value * scale),
        dispersion_cutoff: cli
            .periodic_dispersion_cutoff
            .map_or(defaults.dispersion_cutoff, |value| value * scale),
        temperature_k: cli.elec_temp,
        kmesh: match cli.kmesh.as_deref() {
            Some(text) => parse_kmesh(text)?,
            None => defaults.kmesh,
        },
        ..defaults
    }))
}

/// Relaxation settings from the command line.
pub(crate) fn cell_optimization_from_cli(
    cli: &Cli,
) -> behemoth::hamiltonian::tasi_eht_hamiltonian::periodic::CellOptimizationOptions {
    use behemoth::hamiltonian::tasi_eht_hamiltonian::periodic::CellOptimizationOptions;
    CellOptimizationOptions {
        mode: cli.relax.mode(),
        external_pressure: cli.pressure_gpa / GPA_PER_AU,
        verbosity: cli.verbosity.max(1),
        ..CellOptimizationOptions::default()
    }
}
