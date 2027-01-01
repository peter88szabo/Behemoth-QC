//! Frontend for the explicit-water QM/MM workflow: build and relax a solvated
//! cluster, sample it with GFN1-xTB QM/MM dynamics, and turn trajectory
//! snapshots into an ensemble absorption spectrum with embedded DFT response.
//!
//! Three tasks, kept as explicit stages linked by files:
//!
//! - `--qmmm-relax`: place waters, minimize, write the relaxed cluster.
//! - `--qmmm-md`: place, briefly relax, then run the requested MD; the
//!   trajectory is the input of the next stage.
//! - `--qmmm-spectra`: read a trajectory, compute embedded spectra on the
//!   selected frames, write the ensemble stick list and broadened curve.
//!
//! Sampling always uses GFN1-xTB QM/MM; spectra use the DFT method, basis and
//! functional given on the normal command line. That split is deliberate and
//! is printed with every run: the spectrum is evaluated on a different
//! potential from the one that generated the geometries.

use std::path::PathBuf;

use anyhow::{bail, ensure, Context, Result};
#[cfg(feature = "libxc")]
use behemoth::solver::minus_one_electron_guess::DEFAULT_GUESS_BASIS as MINUS_ONE_ELECTRON_GUESS_BASIS;
use behemoth::hamiltonian::xtb_hamiltonian::XtbParams;
use behemoth::molecule::Molecule;
use behemoth::optimizer::minimum_cartesian::CartesianMinimumOptions;
use behemoth::qmmm::{
    place_solvent, plan_box, relax, relax_volume, run_dynamics, BarostatOptions, BoxRequest, DropletWall, QmBackend,
    QmmmCheckpoint, QmmmPartition, QmmmSystem, SolventModel, SolventPlacement,
};

use behemoth::workflows::frame_properties::FrameProperty;

#[cfg(feature = "libxc")]
use super::TwoElectronChoice;
use super::{Cli, MethodChoice};

#[path = "qmmm_production.rs"]
mod production;

#[cfg(all(test, feature = "libxc"))]
#[path = "qmmm_property_tests.rs"]
mod property_restarts;

const ANGSTROM_TO_BOHR: f64 = 1.0 / 0.529_177_210_903;
const BOHR_TO_ANGSTROM: f64 = 0.529_177_210_903;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum QmmmTask {
    /// Constant-pressure dynamics that settles the box volume; writes a
    /// checkpoint carrying the relaxed cell. The zero phase of every periodic
    /// run, whatever the box started as.
    RelaxVolume,
    /// Place waters and minimize; writes the relaxed cluster.
    Relax,
    /// Place, briefly relax, thermostatted MD; writes a checkpoint.
    Equilibrate,
    /// Continue from a checkpoint; writes the trajectory the spectra read
    /// and a new checkpoint.
    Production,
    /// Embedded spectra along a trajectory.
    Spectra,
    /// Ground-state properties along a trajectory, with no response at all.
    /// Same frames, same embedded reference, none of the excited-state cost.
    Properties,
}

/// Which response to run on each sampled frame.
///
/// The default is exact TDA, which is what the stage did before the simplified
/// methods were wired in. `stda` and `stddft` are the reason a few hundred
/// frames is affordable: they reuse the same converged embedded orbitals and
/// reduce each frame to a small configuration problem, so the reference SCF
/// becomes the cost rather than the response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpectraResponse {
    /// Exact Tamm-Dancoff: `A X = omega X`.
    Tda,
    /// Exact coupled response, both `A` and `B` blocks.
    Tddft,
    /// Simplified Tamm-Dancoff. Global hybrids only.
    Stda,
    /// Simplified coupled response. Global hybrids only.
    Stddft,
}

impl SpectraResponse {
    #[cfg(feature = "libxc")]
    fn is_simplified(self) -> bool {
        matches!(self, Self::Stda | Self::Stddft)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct QmmmCli {
    pub task: Option<QmmmTask>,
    /// Which solvent to build the droplet from: `water` (SPC/Fw) or any
    /// solvent of the OPLS-AA library.
    pub solvent: String,
    /// How many solvent molecules to place. Under periodic boundaries this
    /// and `cell_angstrom` are alternatives: give one and the other follows
    /// from the solvent's liquid density and the solute's own volume.
    pub molecules: usize,
    /// Periodic cubic cell side, Angstrom. Setting it selects periodic
    /// boundaries; without it the system is a droplet with a wall.
    pub cell_angstrom: Option<f64>,
    /// Selects periodic boundaries while letting `molecules` set the size.
    pub periodic: bool,
    pub seed: u64,
    pub placement_radius_angstrom: Option<f64>,
    /// Radius of the droplet wall's force-free region, Angstrom. Defaults to
    /// the placement radius plus 0.5 A, so the waters start inside the flat
    /// bottom and the restraint only ever acts on the surface. See
    /// [`behemoth::qmmm::DropletWall`] for what the wall is and is not: it is
    /// a soft harmonic restraint on water oxygens, not a reflecting wall and
    /// not a periodic box.
    pub wall_radius_angstrom: Option<f64>,
    /// Wall stiffness, Hartree/bohr^2; zero disables the wall entirely and
    /// lets the droplet evaporate. This tunes how far the surface breathes
    /// (overshoot scales as `1/sqrt(k)`), not whether water can escape --
    /// the restraint is unbounded, so no finite positive value leaks.
    pub wall_force_constant: f64,
    pub relax_cycles: usize,
    pub checkpoint: Option<PathBuf>,
    pub trajectory: Option<PathBuf>,
    pub discard: usize,
    pub stride: usize,
    pub sigma_ev: f64,
    pub prefix: String,
    /// A complete starting configuration -- solute and solvent together --
    /// read from an XYZ or PDB file instead of being built. The QM molecule
    /// comes first, in the order of the `--xyz` geometry, and the rest of the
    /// file is whole solvent molecules of `solvent`. Importing always means a
    /// periodic run: the cell comes from the file when it declares one and
    /// from the atoms' bounding box when it does not, and either way the
    /// constant-pressure phase is what makes it an equilibrium box.
    pub config_file: Option<PathBuf>,
    /// Padding added to the bounding box when an imported file declares no
    /// cell of its own, Angstrom. Only a starting guess: it is generous on
    /// purpose, because a box that starts too small makes the first energy
    /// meaningless while one that starts too large is simply relaxed away.
    pub margin_angstrom: f64,
    /// Run with no quantum region at all: pure classical solvent in a box or
    /// a droplet. Everything else is unchanged -- the same force fields, the
    /// same Ewald sum, wall, barostat, checkpoints and stages -- so a
    /// classical run is this workflow with the QM term switched off, and is
    /// the natural reference for what the quantum solute actually changes.
    pub classical: bool,
    /// Response method for the spectra stage.
    pub response: SpectraResponse,
    /// Upper edge of the simplified methods' configuration window, eV.
    pub spectra_emax_ev: Option<f64>,
    /// Properties to evaluate on each sampled frame, alongside or instead of a
    /// spectrum. Empty means none.
    pub properties: Vec<FrameProperty>,
    /// Target pressure of the constant-pressure phase, bar.
    pub pressure_bar: f64,
    /// Volume moves to attempt during the constant-pressure phase.
    pub barostat_moves: usize,
    /// Dynamics steps between volume moves.
    pub barostat_frequency: usize,
}

impl Default for QmmmCli {
    fn default() -> Self {
        Self {
            task: None,
            solvent: "water".to_string(),
            molecules: 0,
            cell_angstrom: None,
            periodic: false,
            seed: 1,
            placement_radius_angstrom: None,
            wall_radius_angstrom: None,
            wall_force_constant: 0.005,
            relax_cycles: 200,
            checkpoint: None,
            trajectory: None,
            discard: 0,
            stride: 1,
            sigma_ev: 0.1,
            prefix: "qmmm".to_string(),
            config_file: None,
            margin_angstrom: 6.0,
            classical: false,
            response: SpectraResponse::Tda,
            spectra_emax_ev: None,
            properties: Vec::new(),
            pressure_bar: 1.0,
            barostat_moves: 60,
            barostat_frequency: 20,
        }
    }
}

impl QmmmCli {
    pub fn parse_argument(&mut self, args: &[String], index: &mut usize) -> Result<bool> {
        let flag = args[*index].as_str();
        match flag {
            "--qmmm-periodic" | "--qmmm-pbc" => self.periodic = true,
            "--qmmm-classical" | "--qmmm-no-qm" | "--mm" => self.classical = true,
            "--qmmm-relax-volume" | "--qmmm-barostat" => self.task = Some(QmmmTask::RelaxVolume),
            "--mm-relax-volume" => {
                self.classical = true;
                self.task = Some(QmmmTask::RelaxVolume);
            }
            "--mm-relax" => {
                self.classical = true;
                self.task = Some(QmmmTask::Relax);
            }
            "--mm-equilibrate" => {
                self.classical = true;
                self.task = Some(QmmmTask::Equilibrate);
            }
            "--mm-production" => {
                self.classical = true;
                self.task = Some(QmmmTask::Production);
            }
            "--qmmm-relax" => self.task = Some(QmmmTask::Relax),
            "--qmmm-equilibrate" => self.task = Some(QmmmTask::Equilibrate),
            "--qmmm-production" => self.task = Some(QmmmTask::Production),
            "--qmmm-spectra" => self.task = Some(QmmmTask::Spectra),
            "--qmmm-properties" => self.task = Some(QmmmTask::Properties),
            "--qmmm-cell" | "--qmmm-box"
            | "--qmmm-waters" | "--qmmm-molecules" | "--qmmm-seed" | "--qmmm-radius" | "--qmmm-wall-radius"
            | "--qmmm-wall-k" | "--qmmm-relax-cycles" | "--qmmm-checkpoint"
            | "--qmmm-solvent" | "--qmmm-trajectory" | "--qmmm-discard"
            | "--qmmm-stride" | "--qmmm-sigma-ev" | "--qmmm-prefix"
            | "--qmmm-config" | "--qmmm-margin" | "--qmmm-pressure" | "--qmmm-qm"
            | "--qmmm-response" | "--qmmm-properties-list" | "--qmmm-emax-ev"
            | "--qmmm-barostat-moves" | "--qmmm-barostat-frequency" => {
                *index += 1;
                let value = super::value(args, *index, flag)?;
                self.apply(&flag[7..], value)?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Shared by the flags (`--qmmm-<key>`) and the `@qmmm` input section.
    pub fn apply(&mut self, key: &str, value: &str) -> Result<()> {
        let key = key.trim().to_ascii_lowercase().replace('-', "_");
        match key.as_str() {
            "solvent" => {
                SolventModel::ensure_available(value)?;
                self.solvent = value.trim().to_ascii_lowercase().replace([' ', '_'], "-");
            }
            "waters" | "molecules" | "water_count" | "count" => self.molecules = value.parse()?,
            "cell" | "box" | "cell_length" => {
                self.cell_angstrom = Some(value.parse()?);
                self.periodic = true;
            }
            "periodic" | "pbc" => {
                self.periodic = matches!(
                    value.trim().to_ascii_lowercase().as_str(),
                    "true" | "yes" | "on" | "1"
                );
            }
            "seed" => self.seed = value.parse()?,
            "radius" | "placement_radius" => self.placement_radius_angstrom = Some(value.parse()?),
            "wall_radius" => self.wall_radius_angstrom = Some(value.parse()?),
            "wall_k" | "wall_force_constant" => self.wall_force_constant = value.parse()?,
            "relax_cycles" => self.relax_cycles = value.parse()?,
            "checkpoint" => self.checkpoint = Some(PathBuf::from(value)),
            "trajectory" => self.trajectory = Some(PathBuf::from(value)),
            "discard" => self.discard = value.parse()?,
            "stride" => self.stride = value.parse()?,
            "sigma_ev" | "broadening_ev" => self.sigma_ev = value.parse()?,
            "prefix" => self.prefix = value.to_string(),
            "config" | "configuration" | "structure" | "import" => {
                self.config_file = Some(PathBuf::from(value.trim()));
                self.periodic = true;
            }
            "margin" => self.margin_angstrom = value.parse()?,
            "response" => {
                self.response = match value.trim().to_ascii_lowercase().as_str() {
                    "tda" => SpectraResponse::Tda,
                    "tddft" | "rpa" | "coupled" => SpectraResponse::Tddft,
                    "stda" => SpectraResponse::Stda,
                    "stddft" | "stdddft" => SpectraResponse::Stddft,
                    other => bail!("unknown qmmm response `{other}`; use tda, tddft, stda or stddft"),
                }
            }
            "emax_ev" | "spectral_range_ev" => self.spectra_emax_ev = Some(value.parse()?),
            "properties" | "properties_list" => self.properties = FrameProperty::parse_list(value)?,
            // `qm = none` reads better in an input file than a bare boolean,
            // and refusing anything else keeps a typo from quietly leaving the
            // quantum region switched on when the user meant it off.
            "qm" => {
                self.classical = match value.trim().to_ascii_lowercase().as_str() {
                    "none" | "off" | "no" => true,
                    "solute" | "on" | "yes" => false,
                    other => bail!("qmmm `qm` takes none or solute, not `{other}`"),
                }
            }
            "classical" | "no_qm" => {
                self.classical = matches!(
                    value.trim().to_ascii_lowercase().as_str(),
                    "true" | "yes" | "on" | "1"
                )
            }
            "pressure" | "pressure_bar" => self.pressure_bar = value.parse()?,
            "barostat_moves" => self.barostat_moves = value.parse()?,
            "barostat_frequency" => self.barostat_frequency = value.parse()?,
            "task" => {
                self.task = Some(match value.trim().to_ascii_lowercase().as_str() {
                    "relax-volume" | "relax_volume" | "volume" | "barostat" | "npt" => QmmmTask::RelaxVolume,
                    "mm-relax-volume" | "mm-volume" => {
                        self.classical = true;
                        QmmmTask::RelaxVolume
                    }
                    "mm-relax" => {
                        self.classical = true;
                        QmmmTask::Relax
                    }
                    "mm-equilibrate" | "mm-eq" => {
                        self.classical = true;
                        QmmmTask::Equilibrate
                    }
                    "mm-production" | "mm-prod" => {
                        self.classical = true;
                        QmmmTask::Production
                    }
                    "relax" => QmmmTask::Relax,
                    "equilibrate" | "equilibration" | "eq" => QmmmTask::Equilibrate,
                    "production" | "prod" => QmmmTask::Production,
                    "spectra" | "spectrum" => QmmmTask::Spectra,
                    "properties" | "property" => QmmmTask::Properties,
                    other => bail!("unknown qmmm task `{other}`; use relax-volume, relax, equilibrate, production or spectra"),
                })
            }
            other => bail!("unknown qmmm setting `{other}`"),
        }
        Ok(())
    }

    pub fn validate(&self, cli: &Cli) -> Result<()> {
        let Some(task) = self.task else {
            return Ok(());
        };
        if self.classical {
            ensure!(
                task != QmmmTask::Spectra,
                "a classical run has no wavefunction, so there is nothing to excite: --qmmm-spectra needs a QM solute"
            );
            ensure!(
                self.molecules >= 1 || self.cell_angstrom.is_some() || self.config_file.is_some() || self.checkpoint.is_some(),
                "a classical run is nothing but solvent, so it needs --qmmm-molecules N, --qmmm-cell L, --qmmm-config FILE or --qmmm-checkpoint"
            );
        }
        if self.config_file.is_some() {
            ensure!(
                self.wall_radius_angstrom.is_none() && self.cell_angstrom.is_none() && self.molecules == 0,
                "--qmmm-config supplies the whole configuration: the molecule count, the box length and the wall all come from the file, not from flags"
            );
        }
        match task {
            QmmmTask::RelaxVolume => {
                ensure!(cli.moldyn == Some(behemoth::moldyn::MdEnsemble::Nvt),
                    "--qmmm-relax-volume runs thermostatted dynamics between volume moves: use --moldyn nvt");
                ensure!(self.periodic || self.cell_angstrom.is_some() || self.config_file.is_some() || self.checkpoint.is_some(),
                    "there is no volume to relax without a periodic cell: add --qmmm-periodic, --qmmm-cell L, or --qmmm-config FILE");
                ensure!(!self.periodic || self.wall_radius_angstrom.is_none(),
                    "a periodic cell and a droplet wall are alternatives: the cell has no surface to confine");
                ensure!(self.pressure_bar > 0.0, "--qmmm-pressure must be positive");
                ensure!(self.barostat_moves >= 1, "--qmmm-barostat-moves must be at least one");
                ensure!(self.barostat_frequency >= 1, "--qmmm-barostat-frequency must be at least one");
                ensure!(
                    self.molecules >= 1 || self.cell_angstrom.is_some() || self.config_file.is_some() || self.checkpoint.is_some(),
                    "the constant-pressure phase needs a system to start from: --qmmm-molecules N, --qmmm-cell L, --qmmm-config FILE, or --qmmm-checkpoint"
                );
                SolventModel::ensure_available(&self.solvent)?;
            }
            QmmmTask::Relax | QmmmTask::Equilibrate => {
                ensure!(
                    !(self.periodic && self.wall_radius_angstrom.is_some()),
                    "a periodic cell and a droplet wall are alternatives: the cell has no surface to confine"
                );
                ensure!(
                    self.molecules >= 1 || self.cell_angstrom.is_some() || self.config_file.is_some() || self.checkpoint.is_some(),
                    "QM/MM relaxation and equilibration need --qmmm-molecules N, or --qmmm-cell L to fill a box of that size, or --qmmm-config FILE to import one, or --qmmm-checkpoint to restart"
                );
                SolventModel::ensure_available(&self.solvent)?;
                ensure!(self.wall_force_constant >= 0.0, "--qmmm-wall-k must be non-negative");
                if task == QmmmTask::Equilibrate {
                    ensure!(cli.moldyn.is_some(), "--qmmm-equilibrate needs --moldyn nvt");
                }
            }
            QmmmTask::Production => {
                ensure!(cli.moldyn.is_some(), "--qmmm-production needs --moldyn nve|nvt");
            }
            QmmmTask::Spectra | QmmmTask::Properties => {
                let what = if task == QmmmTask::Spectra { "--qmmm-spectra" } else { "--qmmm-properties" };
                ensure!(cli.method == MethodChoice::Rks, "{what} evaluates an embedded RKS reference; use --method rks");
                ensure!(cli.functional.is_some(), "{what} needs --functional");
                ensure!(cli.basis.is_some(), "{what} needs --basis");
                ensure!(self.stride >= 1, "--qmmm-stride must be at least 1");
                if task == QmmmTask::Spectra {
                    ensure!(self.sigma_ev > 0.0, "--qmmm-sigma-ev must be positive");
                } else {
                    ensure!(
                        !self.properties.is_empty(),
                        "--qmmm-properties needs a `properties = ...` list; use dipole, polarizability, bond_order, charges, or all"
                    );
                }
            }
        }
        Ok(())
    }
}

/// Turns an `@qmmm` section into `--qmmm-<key> value` arguments so it is
/// parsed and validated together with everything else, as `@mdrun` is.
pub(crate) fn append_section_arguments(input: &behemoth::input_file::BehemothInput, arguments: &mut Vec<String>) -> Result<()> {
    let Some(section) = input.section("qmmm") else {
        return Ok(());
    };
    for (key, value) in &section.entries {
        let key = key.trim().to_ascii_lowercase().replace('_', "-");
        if key == "task" {
            let mut probe = QmmmCli::default();
            probe.apply("task", value)?;
            arguments.push(match probe.task.unwrap() {
                QmmmTask::RelaxVolume => "--qmmm-relax-volume",
                QmmmTask::Relax => "--qmmm-relax",
                QmmmTask::Equilibrate => "--qmmm-equilibrate",
                QmmmTask::Production => "--qmmm-production",
                QmmmTask::Spectra => "--qmmm-spectra",
                QmmmTask::Properties => "--qmmm-properties",
            }.to_string());
        } else if key == "properties" {
            // `--qmmm-properties` is the stage; the list needs its own flag so
            // the two cannot be confused on the command line.
            arguments.push("--qmmm-properties-list".to_string());
            arguments.push(value.trim().to_string());
        } else if key == "classical" || key == "no-qm" {
            // A switch on the command line, a boolean in the input file.
            let mut probe = QmmmCli::default();
            probe.apply("classical", value)?;
            if probe.classical {
                arguments.push("--qmmm-classical".to_string());
            }
        } else if key == "periodic" || key == "pbc" {
            // A switch on the command line, a boolean in the input file: an
            // input's `periodic = true` becomes the bare flag, and
            // `periodic = false` becomes nothing at all.
            let mut probe = QmmmCli::default();
            probe.apply("periodic", value)?;
            if probe.periodic {
                arguments.push("--qmmm-periodic".to_string());
            }
        } else {
            arguments.push(format!("--qmmm-{key}"));
            arguments.push(value.trim().to_string());
        }
    }
    Ok(())
}

fn gfn1_parameters(cli: &Cli) -> Result<XtbParams> {
    if let Some(path) = &cli.gfn1_json_params {
        return XtbParams::from_gfn1_json_file(path.to_str().context("GFN1 parameter path is not UTF-8")?)
            .with_context(|| format!("failed to parse GFN1 JSON parameter file {}", path.display()));
    }
    XtbParams::from_default_gfn1_json_file().context("failed to load the default GFN1 parameters")
}

/// The quantum solute, or nothing at all.
///
/// A classical run has no solute and reads no geometry file: the system is
/// whatever the solvent settings describe. Returning empty vectors here rather
/// than making the caller branch keeps every construction path identical,
/// which is the point -- a classical run must be the same workflow, not a
/// parallel one that can drift out of step with it.
fn solute(cli: &Cli) -> Result<(Vec<String>, Vec<f64>)> {
    if cli.qmmm.classical {
        return Ok((Vec::new(), Vec::new()));
    }
    let xyz = crate::advanced::cli_xyz_text(cli)?;
    let mol = Molecule::try_new(&xyz)?;
    let elements = mol.atom.iter().map(|a| a.element.clone()).collect();
    let x = mol.xyz.iter().flat_map(|c| c.iter().copied()).collect();
    Ok((elements, x))
}

fn write_xyz(path: &str, comment: &str, elements: &[String], x: &[f64]) -> Result<()> {
    use std::fmt::Write as _;
    let mut text = String::new();
    writeln!(text, "{}", elements.len())?;
    writeln!(text, "{comment}")?;
    for (i, e) in elements.iter().enumerate() {
        writeln!(
            text,
            "{e:>2} {:>16.8} {:>16.8} {:>16.8}",
            x[3 * i] * BOHR_TO_ANGSTROM,
            x[3 * i + 1] * BOHR_TO_ANGSTROM,
            x[3 * i + 2] * BOHR_TO_ANGSTROM
        )?;
    }
    std::fs::write(path, text).with_context(|| format!("could not write {path}"))
}

/// Writes the QM geometry and the solvent charge file a spectrum stage would
/// read, in the existing four-column Angstrom `.pc` format.
/// Appends one frame to a multi-frame XYZ, putting the cell on the comment
/// line in the extended-XYZ `Lattice="..."` convention. That is what ASE and
/// most viewers read, and it is what `--qmmm-config` reads back, so a frame of
/// a volume relaxation can be handed straight to the next run, box and all.
fn append_xyz_frame(
    path: &str,
    comment: &str,
    elements: &[String],
    x: &[f64],
    cell: Option<behemoth::forcefield::PeriodicCell>,
) -> Result<()> {
    use std::fmt::Write as _;
    use std::io::Write;
    let mut text = String::new();
    writeln!(text, "{}", elements.len())?;
    if let Some(cell) = cell {
        let l = cell.length() * BOHR_TO_ANGSTROM;
        text.push_str(&format!("Lattice=\"{l:.10} 0.0 0.0 0.0 {l:.10} 0.0 0.0 0.0 {l:.10}\" Properties=species:S:1:pos:R:3 "));
    }
    writeln!(text, "{comment}")?;
    for (i, e) in elements.iter().enumerate() {
        writeln!(
            text,
            "{e:>2} {:>16.8} {:>16.8} {:>16.8}",
            x[3 * i] * BOHR_TO_ANGSTROM,
            x[3 * i + 1] * BOHR_TO_ANGSTROM,
            x[3 * i + 2] * BOHR_TO_ANGSTROM
        )?;
    }
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .with_context(|| format!("could not open {path}"))?;
    file.write_all(text.as_bytes()).with_context(|| format!("could not write {path}"))
}

fn write_qm_and_charges(prefix: &str, partition: &QmmmPartition, x: &[f64]) -> Result<()> {
    let qm: Vec<usize> = partition.qm_atoms().to_vec();
    let elements: Vec<String> = qm.iter().map(|&i| partition.elements()[i].clone()).collect();
    let coords: Vec<f64> = qm.iter().flat_map(|&i| (0..3).map(move |k| x[3 * i + k])).collect();
    write_xyz(&format!("{prefix}_qm.xyz"), "QM region", &elements, &coords)?;
    let sites = partition.solvent().charge_sites();
    // ORCA's `%pointcharges` format: a count, then `charge x y z` in Angstrom.
    // Written at full precision rather than rounded: this file exists so the
    // embedded QM energy can be reproduced in another program, and a charge
    // truncated to four decimals would put a difference into that comparison
    // that has nothing to do with either code.
    let mut text = format!("{}\n", sites.len());
    for (i, q) in sites {
        text.push_str(&format!(
            "{q:.10} {:.10} {:.10} {:.10}\n",
            x[3 * i] * BOHR_TO_ANGSTROM,
            x[3 * i + 1] * BOHR_TO_ANGSTROM,
            x[3 * i + 2] * BOHR_TO_ANGSTROM
        ));
    }
    std::fs::write(format!("{prefix}_solvent.pc"), text)?;
    Ok(())
}

/// Builds the starting configuration, by whichever of the three routes the
/// flags select.
///
/// Every periodic route ends in the same state -- a cell whose volume has not
/// been relaxed -- because none of them can know the right density. A count
/// plus a tabulated liquid density is an estimate; a box length the user
/// names is a choice; an imported configuration was equilibrated for someone
/// else's force field, temperature and water model. The constant-pressure
/// phase is what turns any of the three into this run's equilibrium box, and
/// it is why [`QmmmTask::RelaxVolume`] comes before everything else.
fn build_system(cli: &Cli) -> Result<(Vec<String>, Vec<f64>, QmmmSystem)> {
    if let Some(path) = cli.qmmm.config_file.clone() {
        return import_system(cli, &path.to_string_lossy());
    }
    if cli.qmmm.periodic {
        return build_periodic_system(cli);
    }
    build_droplet_system(cli)
}

/// Reads a whole QM/MM system from an XYZ or PDB file.
///
/// The file's leading atoms must be the QM molecule in the order of the
/// `--xyz` geometry, and the rest whole solvent molecules written one after
/// another. That is checked element by element rather than guessed at: a
/// partition inferred from distances or residue names would be wrong silently,
/// and every energy afterwards would be wrong with it.
fn import_system(cli: &Cli, path: &str) -> Result<(Vec<String>, Vec<f64>, QmmmSystem)> {
    let imported = behemoth::qmmm::read_system(path)?;
    let (solute_elements, _) = solute(cli)?;
    let n_solute = solute_elements.len();
    ensure!(
        imported.natoms() > n_solute,
        "{path} holds {} atoms, which is no more than the {n_solute}-atom QM molecule: there is no solvent in it",
        imported.natoms()
    );
    for (i, expected) in solute_elements.iter().enumerate() {
        ensure!(
            imported.elements[i].eq_ignore_ascii_case(expected),
            "atom {} of {path} is {} but the QM geometry has {expected} there; an imported configuration must begin with the QM molecule, in the order of --xyz",
            i + 1,
            imported.elements[i]
        );
    }
    let (template_elements, _, _) = SolventModel::reference_molecule(&cli.qmmm.solvent)?;
    let per_molecule = template_elements.len();
    let solvent_atoms = imported.natoms() - n_solute;
    ensure!(
        solvent_atoms % per_molecule == 0,
        "{path} leaves {solvent_atoms} atoms after the QM molecule, which is not a whole number of {} molecules ({per_molecule} sites each)",
        cli.qmmm.solvent
    );
    let molecules = solvent_atoms / per_molecule;
    // What this system would occupy at the solvent's liquid density, which is
    // how a file with no declared cell is sized. Both pieces are already
    // known: the solvent's molecular volume is tabulated with its force field,
    // and the solute's is the Monte Carlo union of its Bondi spheres.
    let (_, _, molecular_volume_angstrom) = SolventModel::reference_molecule(&cli.qmmm.solvent)?;
    let liquid_volume = molecular_volume_angstrom * ANGSTROM_TO_BOHR.powi(3) * molecules as f64
        + behemoth::qmmm::solute_volume(&solute_elements, &imported.positions[..3 * n_solute])?;
    let (cell, cell_source) =
        imported.cell_or_estimate(liquid_volume, cli.qmmm.margin_angstrom * ANGSTROM_TO_BOHR)?;

    let elements = imported.elements.clone();
    let x = imported.positions.clone();
    let solvent = SolventModel::consecutive(&cli.qmmm.solvent, n_solute, molecules, &elements)?;
    let partition = QmmmPartition::new(elements.clone(), (0..n_solute).collect(), solvent)?;
    let params = gfn1_parameters(cli)?;
    let mut system = QmmmSystem::new(partition, &x, cli.charge, cli.multiplicity, None, QmBackend::Gfn1 { params })?;
    system = system.with_periodic_cell(cell)?;

    println!("QM/MM system imported from {path}");
    print_qm_region(cli, n_solute);
    println!("  solvent           : {molecules} x {} ({}), read from the file",
        system.partition().solvent().name(), system.partition().solvent().model());
    println!("  periodic cell     : {:.4} A cube, V {:.1} A^3 ({cell_source})",
        cell.length() * BOHR_TO_ANGSTROM, cell.volume() * BOHR_TO_ANGSTROM.powi(3));
    println!("  density           : {:.4} molecules/A^3 as read; the constant-pressure phase sets the equilibrium one",
        molecules as f64 / (cell.volume() * BOHR_TO_ANGSTROM.powi(3)));
    if n_solute > 0 {
        println!("  solute LJ         : DREIDING per element, geometric mixing with the solvent's LJ sites");
    }
    Ok((elements, x, system))
}

/// Fills a cubic cell, sized either from a molecule count and the solvent's
/// liquid density or from a box length the user gives.
fn build_periodic_system(cli: &Cli) -> Result<(Vec<String>, Vec<f64>, QmmmSystem)> {
    let (solute_elements, solute_x) = solute(cli)?;
    let excluded = behemoth::qmmm::solute_volume(&solute_elements, &solute_x)?;
    let request = match cli.qmmm.cell_angstrom {
        Some(length) => BoxRequest::Length(length * ANGSTROM_TO_BOHR),
        None => BoxRequest::Molecules(cli.qmmm.molecules),
    };
    let plan = plan_box(&cli.qmmm.solvent, request, excluded)?;
    // Put the solute at the centre of the cell before filling it. Nothing in
    // the physics depends on where it sits -- every interaction is minimum
    // image -- but a solute straddling a corner makes every written frame
    // look broken, and the eye is the first check on a trajectory.
    let centred = centre_in_cell(&solute_x, plan.length);
    let placement = SolventPlacement::periodic(&cli.qmmm.solvent, plan, cli.qmmm.seed)?;
    let (elements, x) = place_solvent(&solute_elements, &centred, &placement)?;
    let n_solute = solute_elements.len();
    let solvent = SolventModel::consecutive(&cli.qmmm.solvent, n_solute, plan.molecules, &elements)?;
    let partition = QmmmPartition::new(elements.clone(), (0..n_solute).collect(), solvent)?;
    let params = gfn1_parameters(cli)?;
    let mut system = QmmmSystem::new(partition, &x, cli.charge, cli.multiplicity, None, QmBackend::Gfn1 { params })?;
    let cell = behemoth::forcefield::PeriodicCell::cubic(plan.length)?;
    system = system.with_periodic_cell(cell)?;

    println!("QM/MM system");
    print_qm_region(cli, n_solute);
    println!("  solvent           : {} x {} ({}), seed {}",
        plan.molecules, system.partition().solvent().name(), system.partition().solvent().model(), cli.qmmm.seed);
    println!("  periodic cell     : {:.4} A cube, V {:.1} A^3 ({})",
        plan.length * BOHR_TO_ANGSTROM,
        plan.length.powi(3) * BOHR_TO_ANGSTROM.powi(3),
        match cli.qmmm.cell_angstrom {
            Some(_) => "given; the molecule count follows from it",
            None => "from the molecule count and the solvent's liquid density",
        });
    println!("  excluded volume   : {:.1} A^3 for the solute (Bondi spheres, Monte Carlo union)",
        plan.solute_volume * BOHR_TO_ANGSTROM.powi(3));
    if n_solute > 0 {
        println!("  solute LJ         : DREIDING per element, geometric mixing with the solvent's LJ sites");
    }
    Ok((elements, x, system))
}

/// A short summary of the ensemble properties on stdout. The full table is
/// in the file; this is what a user reads while the job is still in the
/// terminal, so it carries the spread as well as the mean -- an averaged
/// dipole without its fluctuation is half the result.
#[cfg(feature = "libxc")]
fn report_averages(
    averages: &behemoth::workflows::frame_properties::PropertyAverages,
    elements: &[String],
) {
    println!("  ensemble properties over {} frames (mean +/- stddev)", averages.frames);
    if let Some(s) = &averages.dipole_magnitude_debye {
        println!("    |mu|            : {:>10.4} +/- {:>8.4} D", s.mean, s.standard_deviation);
    }
    if let Some(v) = &averages.dipole_vector_debye {
        println!("    mu vector       : [{:>8.4}, {:>8.4}, {:>8.4}] D (the mean vector, which tumbling drives toward zero)",
            v[0].mean, v[1].mean, v[2].mean);
    }
    if let Some(s) = &averages.polarizability_bohr3 {
        const BOHR3_TO_ANGSTROM3: f64 = 0.148_184_711;
        println!("    alpha (TS)      : {:>10.4} +/- {:>8.4} bohr^3  ({:.4} A^3)",
            s.mean, s.standard_deviation, s.mean * BOHR3_TO_ANGSTROM3);
    }
    for (i, j, s) in &averages.bond_orders {
        println!("    bond {:>2}{}-{:>2}{} : {:>10.4} +/- {:>8.4}",
            elements[*i], i + 1, elements[*j], j + 1, s.mean, s.standard_deviation);
    }
}

/// How a run describes itself in its own output, and which stage keyword to
/// suggest next. A classical run should not claim to be running GFN1.
fn engine_label(cli: &Cli) -> &'static str {
    if cli.qmmm.classical {
        "classical force field"
    } else {
        "GFN1-xTB QM/MM"
    }
}

fn stage_keyword(cli: &Cli, stage: &str) -> String {
    format!("{}-{stage}", if cli.qmmm.classical { "mm" } else { "qmmm" })
}

/// One line on what the quantum region is, including when there is none.
fn print_qm_region(cli: &Cli, n_solute: usize) {
    if n_solute == 0 {
        println!("  QM atoms          : none (classical run; the force field supplies every term)");
    } else {
        println!("  QM atoms          : {n_solute} (GFN1-xTB, charge {}, multiplicity {})", cli.charge, cli.multiplicity);
    }
}

/// Shifts a geometry so its centroid sits at the centre of an `L`-sided cube.
fn centre_in_cell(x: &[f64], length: f64) -> Vec<f64> {
    let n = x.len() / 3;
    let mut centroid = [0.0; 3];
    for i in 0..n {
        for k in 0..3 {
            centroid[k] += x[3 * i + k];
        }
    }
    centroid.iter_mut().for_each(|c| *c /= n as f64);
    let mut shifted = x.to_vec();
    for i in 0..n {
        for k in 0..3 {
            shifted[3 * i + k] += 0.5 * length - centroid[k];
        }
    }
    shifted
}

fn build_droplet_system(cli: &Cli) -> Result<(Vec<String>, Vec<f64>, QmmmSystem)> {
    let (solute_elements, solute_x) = solute(cli)?;
    let mut placement = SolventPlacement::liquid_like(&cli.qmmm.solvent, cli.qmmm.molecules, cli.qmmm.seed)?;
    if let Some(r) = cli.qmmm.placement_radius_angstrom {
        placement.radius = r * ANGSTROM_TO_BOHR;
    }
    let (elements, x) = place_solvent(&solute_elements, &solute_x, &placement)?;
    let n_solute = solute_elements.len();
    let solvent = SolventModel::consecutive(&cli.qmmm.solvent, n_solute, cli.qmmm.molecules, &elements)?;
    let partition = QmmmPartition::new(elements.clone(), (0..n_solute).collect(), solvent)?;
    let params = gfn1_parameters(cli)?;
    let mut system = QmmmSystem::new(partition, &x, cli.charge, cli.multiplicity, None, QmBackend::Gfn1 { params })?;
    let wall_radius = cli
        .qmmm
        .wall_radius_angstrom
        .map(|r| r * ANGSTROM_TO_BOHR)
        .unwrap_or(placement.radius + 0.5 * ANGSTROM_TO_BOHR);
    if cli.qmmm.wall_force_constant > 0.0 {
        system = system.with_droplet_wall(DropletWall { radius: wall_radius, force_constant: cli.qmmm.wall_force_constant });
    }
    println!("QM/MM system");
    print_qm_region(cli, n_solute);
    println!("  solvent           : {} x {} ({}), placement radius {:.2} A, seed {}",
        cli.qmmm.molecules,
        system.partition().solvent().name(),
        system.partition().solvent().model(),
        placement.radius * BOHR_TO_ANGSTROM,
        cli.qmmm.seed);
    if system.droplet_wall().is_some() {
        println!("  droplet wall      : radius {:.2} A, k {:.4} Eh/bohr^2", wall_radius * BOHR_TO_ANGSTROM, cli.qmmm.wall_force_constant);
    } else {
        println!("  droplet wall      : none (free cluster)");
    }
    if n_solute > 0 {
        println!("  solute LJ         : DREIDING per element, geometric mixing with the solvent's LJ sites");
    }
    Ok((elements, x, system))
}

fn relax_and_report(cli: &Cli, elements: &[String], x: Vec<f64>, system: &mut QmmmSystem, cycles: usize) -> Result<Vec<f64>> {
    let start = system.evaluate(&x)?.energy;
    println!("  initial energy    : {:.10} Eh (QM {:.6}, solvent {:.6}, cross LJ {:.6}, wall {:.6}, Ewald {:.6}, LJ tail {:.6})",
        start.total(), start.qm_embedded, start.solvent, start.cross_lj, start.boundary, start.ewald, start.dispersion_tail);
    let result = relax(
        system,
        x,
        CartesianMinimumOptions { max_cycles: cycles, verbosity: 0, ..CartesianMinimumOptions::default() },
    )?;
    let end = system.evaluate(&result.x)?.energy;
    println!("  relaxed energy    : {:.10} Eh after {} cycles (converged: {})", end.total(), result.cycles, result.converged);
    println!("                      QM {:.6}, solvent {:.6}, cross LJ {:.6}, wall {:.6}, Ewald {:.6}, LJ tail {:.6}",
        end.qm_embedded, end.solvent, end.cross_lj, end.boundary, end.ewald, end.dispersion_tail);
    let prefix = &cli.qmmm.prefix;
    write_xyz(&format!("{prefix}_relaxed.xyz"), "relaxed QM/MM cluster", elements, &result.x)?;
    write_qm_and_charges(prefix, system.partition(), &result.x)?;
    println!("  wrote             : {prefix}_relaxed.xyz, {prefix}_qm.xyz, {prefix}_solvent.pc");
    Ok(result.x)
}

fn equilibration_checkpoint(cli: &Cli) -> String {
    format!("{}_equilibrated.chk", cli.qmmm.prefix)
}

fn production_trajectory(cli: &Cli) -> String {
    format!("{}_production.xyz", cli.qmmm.prefix)
}

/// Rebuilds the partition and system from a checkpoint's own topology
/// record, so production needs no placement settings and cannot drift from
/// the equilibration's partition.
fn system_from_checkpoint(cli: &Cli, chk: &QmmmCheckpoint) -> Result<QmmmSystem> {
    // The solvent is the checkpoint's, not this run's flags: the stored
    // velocities belong to that potential.
    let solvent = SolventModel::consecutive(&chk.solvent, chk.qm_atoms, chk.molecules, &chk.elements)?;
    let partition = QmmmPartition::new(chk.elements.clone(), (0..chk.qm_atoms).collect(), solvent)?;
    let params = gfn1_parameters(cli)?;
    let mut system = QmmmSystem::new(partition, &chk.positions, cli.charge, cli.multiplicity, None, QmBackend::Gfn1 { params })?;
    // The boundary is taken from the checkpoint, not from this run's flags: it
    // is part of the potential the checkpointed velocities belong to. This
    // matters most after a volume relaxation, whose entire output is a box
    // length -- dropping it would silently continue the run as a free cluster,
    // with no Ewald sum and no minimum image, and every energy afterwards
    // would be wrong by hundreds of kcal/mol.
    if let Some(length) = chk.cell {
        let cell = behemoth::forcefield::PeriodicCell::cubic(length)?;
        system = system.with_periodic_cell(cell)?;
        println!(
            "  periodic cell     : {:.4} A cube, V {:.1} A^3 ({}, from the checkpoint)",
            cell.length() * BOHR_TO_ANGSTROM,
            cell.volume() * BOHR_TO_ANGSTROM.powi(3),
            if chk.volume_relaxed { "relaxed at constant pressure" } else { "not yet relaxed" }
        );
    } else if let Some((radius, force_constant)) = chk.wall {
        system = system.with_droplet_wall(DropletWall { radius, force_constant });
        println!("  droplet wall      : radius {:.2} A, k {:.4} Eh/bohr^2 (from the checkpoint)", radius * BOHR_TO_ANGSTROM, force_constant);
    } else {
        println!("  boundary          : none (free cluster, from the checkpoint)");
    }
    Ok(system)
}

/// How a stage begins: either a restart from a checkpoint or a fresh droplet.
struct StageStart {
    elements: Vec<String>,
    x: Vec<f64>,
    system: QmmmSystem,
    /// Velocities to continue with. A checkpoint written by a relaxation
    /// holds a motionless state, which is not something to continue: dynamics
    /// then draws a fresh Maxwell sample instead of starting from rest.
    velocities: Option<Vec<f64>>,
    /// Steps already done by whatever wrote the checkpoint, so step counters
    /// accumulate across a chain of restarts.
    step: usize,
    /// True when the geometry has never been minimized and a fresh placement's
    /// contacts still need cleaning up.
    freshly_placed: bool,
    /// True when a constant-pressure phase has already settled this box. A
    /// freshly built system never has, whichever route built it.
    volume_relaxed: bool,
}

/// Preparatory stages can start either from a checkpoint or an initial
/// placement. Production always requires its own validated restart.
fn stage_start(cli: &Cli) -> Result<StageStart> {
    let path = cli.qmmm.checkpoint.as_ref().map(|p| p.to_string_lossy().into_owned());
    match path {
        Some(path) => {
            let chk = QmmmCheckpoint::read(&path)?;
            println!("QM/MM restart from {path}");
            println!("  QM atoms {}  solvent {} x {}  after step {}  ({})", chk.qm_atoms, chk.molecules, chk.solvent, chk.step, chk.comment);
            let system = system_from_checkpoint(cli, &chk)?;
            let moving = chk.velocities.iter().any(|v| *v != 0.0);
            if !moving {
                println!("  velocities        : none stored (relaxed state); a fresh Maxwell sample will be drawn");
            }
            Ok(StageStart {
                elements: chk.elements,
                x: chk.positions,
                system,
                velocities: moving.then_some(chk.velocities),
                step: chk.step,
                freshly_placed: false,
                volume_relaxed: chk.volume_relaxed,
            })
        }
        None => {
            let (elements, x, system) = build_system(cli)?;
            Ok(StageStart { elements, x, system, velocities: None, step: 0, freshly_placed: true, volume_relaxed: false })
        }
    }
}

/// Writes the restart state of a finished stage. Called by every stage,
/// including the ones that do no dynamics: a relaxation stores zero
/// velocities, which marks the state as one to thermalize rather than
/// continue.
fn write_stage_checkpoint(
    cli: &Cli,
    elements: &[String],
    system: &QmmmSystem,
    positions: Vec<f64>,
    velocities: Vec<f64>,
    step: usize,
    volume_relaxed: bool,
    stage: &str,
    comment: String,
) -> Result<String> {
    let path = format!("{}_{stage}.chk", cli.qmmm.prefix);
    let positions_for_pdb = positions.clone();
    let comment_for_pdb = comment.clone();
    QmmmCheckpoint {
        elements: elements.to_vec(),
        qm_atoms: system.partition().qm_atoms().len(),
        molecules: system.partition().solvent().count(),
        solvent: system.partition().solvent().name().to_string(),
        wall: system.droplet_wall().map(|w| (w.radius, w.force_constant)),
        cell: system.periodic_cell().map(|c| c.length()),
        volume_relaxed,
        positions,
        velocities,
        step,
        timestep_fs: cli.timestep_fs,
        comment,
    }
    .write(&path)?;
    println!("  checkpoint        : {path}");
    // A PDB alongside it, for looking at and for handing to other programs.
    // The checkpoint is what a restart reads -- it has the velocities and the
    // full precision; the PDB has the cell as CRYST1 and one residue per
    // molecule, neither of which a plain XYZ can express.
    let pdb_path = format!("{}_{stage}.pdb", cli.qmmm.prefix);
    behemoth::qmmm::write_pdb(&pdb_path, system.partition(), &positions_for_pdb, system.periodic_cell(), &comment_for_pdb)?;
    println!("  structure         : {pdb_path}");
    Ok(path)
}

fn run_md_stage(cli: &Cli, system: &mut QmmmSystem, elements: &[String], x: &[f64], velocities: Option<Vec<f64>>, trajectory: String, label: &str) -> Result<behemoth::moldyn::MdResult> {
    let mut config = crate::advanced::md_config(cli)?;
    config.remove_center_of_mass = system.droplet_wall().is_none();
    config.trajectory_path = trajectory;
    config.initial_velocities = velocities;
    println!("Molecular dynamics: {label} ({})", engine_label(cli));
    println!("  steps {}  dt {} fs  ensemble {:?}  thermostat {:?}  COM removal {}  velocities {}",
        config.steps, config.timestep_fs, config.ensemble, config.thermostat, config.remove_center_of_mass,
        if config.initial_velocities.is_some() { "from checkpoint" } else { "Maxwell draw" });
    let result = run_dynamics(system, elements, x, &config)?;
    println!("  trajectory        : {}", result.trajectory_path);
    Ok(result)
}

/// The zero phase of a periodic run: constant-pressure dynamics that settles
/// the box.
///
/// The box a periodic run starts with is never its equilibrium box. Built from
/// a molecule count it rests on a tabulated liquid density that knows nothing
/// of the solute; built from a length the user gave, it is a choice; imported
/// from a file, it was equilibrated for another program's force field. Running
/// at a density that is a few percent wrong shifts every solvation energy and
/// every spectral shift measured afterwards, so this phase runs first and its
/// output -- one box length -- is what the later phases hold fixed.
///
/// The scheme is Monte Carlo in the volume, as in OpenMM's `MonteCarloBarostat`:
/// short segments of ordinary dynamics, and between them a trial isotropic
/// rescaling accepted with weight
/// `dW = dU + P dV - N kT ln(V'/V)`,
/// where `N` counts *molecules*, not atoms -- each solvent molecule and the
/// solute move rigidly, their internal geometry untouched. Velocities are not
/// rescaled with the box, which is what makes the sampled distribution the
/// right one: the move is a Monte Carlo step in configuration space, not a
/// dynamical one.
fn run_volume_relaxation(cli: &Cli) -> Result<()> {
    let start = stage_start(cli)?;
    let StageStart { elements, x, mut system, velocities, step, freshly_placed, volume_relaxed } = start;
    ensure!(
        system.periodic_cell().is_some(),
        "there is no volume to relax: this system is a droplet, whose boundary is a wall rather than a cell"
    );
    if volume_relaxed {
        println!("  note              : this checkpoint's box was already relaxed; running again continues that sampling");
    }
    // A fresh placement is a random packing with contacts in it. The barostat
    // would read those contacts as pressure and blow the box up, so they are
    // minimized away first.
    let x = if freshly_placed {
        relax_and_report(cli, &elements, x, &mut system, cli.qmmm.relax_cycles.min(50))?
    } else {
        x
    };

    let options = BarostatOptions {
        pressure_bar: cli.qmmm.pressure_bar,
        temperature: cli.nvt_temp,
        frequency: cli.qmmm.barostat_frequency,
        moves: cli.qmmm.barostat_moves,
        seed: cli.qmmm.seed,
        verbosity: 1,
    };
    let trajectory = format!("{}_volume.xyz", cli.qmmm.prefix);
    let segment_path = format!("{}_volume_segment.xyz", cli.qmmm.prefix);
    std::fs::remove_file(&trajectory).ok();
    println!("Constant-pressure relaxation (Monte Carlo barostat, {})", engine_label(cli));
    println!("  pressure {} bar  temperature {} K  {} volume moves  {} dynamics steps between them  dt {} fs",
        options.pressure_bar, options.temperature, options.moves, options.frequency, cli.timestep_fs);
    println!("  scaled units      : {} solvent molecules + the solute, each moved rigidly",
        system.partition().solvent().count());

    let mut carried = velocities;
    let mut segments = 0usize;
    let relaxation = relax_volume(&mut system, x, &options, |system, x| {
        let mut config = crate::advanced::md_config(cli)?;
        config.steps = cli.qmmm.barostat_frequency;
        config.remove_center_of_mass = true;
        // Each segment builds a fresh MdConfig, and that config carries a
        // fixed seed. Left alone, every segment would replay the identical
        // stochastic forces -- the same Langevin noise sixty times over,
        // perfectly correlated where it is supposed to be independent. The
        // segment index is mixed in so the noise differs between segments
        // while the whole run stays reproducible from --qmmm-seed.
        config.random_seed = Some(
            config
                .random_seed
                .unwrap_or(42)
                .wrapping_add(cli.qmmm.seed)
                ^ (segments as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        );
        // The barostat prints its own progress; one line per segment saying
        // the same thing would bury it.
        config.print_interval = usize::MAX;
        config.trajectory_interval = usize::MAX;
        config.trajectory_path = segment_path.clone();
        config.initial_velocities = carried.clone();
        let result = run_dynamics(system, &elements, x, &config)?;
        carried = Some(result.final_velocities.clone());
        segments += 1;
        append_xyz_frame(
            &trajectory,
            &format!("volume move {segments}"),
            &elements,
            &result.final_positions,
            system.periodic_cell(),
        )?;
        Ok(result.final_positions)
    })?;
    std::fs::remove_file(&segment_path).ok();

    // The relaxed box is the mean over the second half of the run, not the
    // last accepted one: a single Metropolis step is a sample of a fluctuating
    // volume, and the fluctuation in a box this small is a percent or more.
    let relaxed = behemoth::forcefield::PeriodicCell::cubic(relaxation.mean_volume.cbrt())?;
    system.set_periodic_cell(relaxed)?;
    let molecules = system.partition().solvent().count();
    println!("  initial box       : {:.4} A, V {:.1} A^3",
        relaxation.initial_length * BOHR_TO_ANGSTROM,
        relaxation.initial_length.powi(3) * BOHR_TO_ANGSTROM.powi(3));
    println!("  relaxed box       : {:.4} A, V {:.1} A^3 (mean over the second half of the run)",
        relaxed.length() * BOHR_TO_ANGSTROM,
        relaxed.volume() * BOHR_TO_ANGSTROM.powi(3));
    println!("  volume change     : {:+.2} %",
        100.0 * (relaxed.volume() / relaxation.initial_length.powi(3) - 1.0));
    println!("  acceptance        : {:.1} % of {} volume moves", 100.0 * relaxation.acceptance(), relaxation.attempted);
    println!("  density           : {:.5} molecules/A^3", molecules as f64 / (relaxed.volume() * BOHR_TO_ANGSTROM.powi(3)));
    println!("  trajectory        : {trajectory} (one frame per volume move, Lattice on each comment line)");

    // The configuration is scaled to the mean box so the checkpoint's geometry
    // and its cell describe the same state.
    let mut groups = system.partition().solvent().molecules();
    // The solute moves as one more rigid group -- unless there is none. An
    // empty group would divide by zero computing its centre, and in the
    // barostat it would also add one to the N of `N kT ln(V'/V)`, biasing
    // the pressure by a molecule that does not exist.
    if !system.partition().qm_atoms().is_empty() {
        groups.push(system.partition().qm_atoms().to_vec());
    }
    let scale = relaxed.length() / relaxation.cell.length();
    let positions = behemoth::qmmm::scale_system(&relaxation.positions, &groups, scale);
    append_xyz_frame(&format!("{}_volume_relaxed.xyz", cli.qmmm.prefix), "relaxed box", &elements, &positions, Some(relaxed))?;

    let steps = step + segments * cli.qmmm.barostat_frequency;
    let path = write_stage_checkpoint(
        cli, &elements, &system, positions,
        carried.unwrap_or_else(|| vec![0.0; 3 * elements.len()]),
        steps, true, "volume",
        format!("volume relaxation at {} bar, {} K, {molecules} molecules", options.pressure_bar, options.temperature),
    )?;
    println!("  wrote             : {}_volume_relaxed.xyz", cli.qmmm.prefix);
    println!("  next stage        : todo = {} with checkpoint = {path}", stage_keyword(cli, "equilibrate"));
    Ok(())
}

/// A periodic run measures nothing until its box has been relaxed at constant
/// pressure. This is where that is enforced: a box from a density estimate, a
/// user's choice, or another program's equilibration is a starting point, and
/// equilibrating at a wrong density quietly biases every number that follows.
fn require_relaxed_volume(cli: &Cli, system: &QmmmSystem, volume_relaxed: bool) -> Result<()> {
    if system.periodic_cell().is_none() || volume_relaxed {
        return Ok(());
    }
    bail!(
        "this periodic system's box has not been relaxed at constant pressure. Run the volume phase first:\n\
         \n    --qmmm-relax-volume --moldyn nvt --qmmm-pressure {} ...\n\
         \nthen equilibrate from the checkpoint it writes:\n\
         \n    --qmmm-equilibrate --qmmm-checkpoint {}_volume.chk ...\n\
         \nA droplet run needs none of this: it has no volume to relax.",
        cli.qmmm.pressure_bar,
        cli.qmmm.prefix
    )
}

pub(crate) fn run(cli: &Cli) -> Result<()> {
    match cli.qmmm.task {
        None => Ok(()),
        Some(QmmmTask::RelaxVolume) => run_volume_relaxation(cli),
        Some(QmmmTask::Relax) => {
            let start = stage_start(cli)?;
            let StageStart { elements, x, mut system, step, volume_relaxed, .. } = start;
            let x = relax_and_report(cli, &elements, x, &mut system, cli.qmmm.relax_cycles)?;
            // Zero velocities: a minimized cluster is a state to thermalize,
            // not one to continue, and the equilibration stage reads it that way.
            let zero = vec![0.0; x.len()];
            let path = write_stage_checkpoint(cli, &elements, &system, x, zero, step, volume_relaxed, "relaxed",
                format!("relaxation, {} {} molecules", system.partition().solvent().count(), system.partition().solvent().name()))?;
            println!("  next stage        : todo = {} with checkpoint = {path}", stage_keyword(cli, "equilibrate"));
            Ok(())
        }
        Some(QmmmTask::Equilibrate) => {
            let start = stage_start(cli)?;
            let StageStart { elements, x, mut system, velocities, step, freshly_placed, volume_relaxed } = start;
            // Only a fresh random placement needs its contacts cleaned up; a
            // restart arrives already relaxed or already moving.
            let x = if freshly_placed {
                relax_and_report(cli, &elements, x, &mut system, cli.qmmm.relax_cycles.min(50))?
            } else {
                x
            };
            require_relaxed_volume(cli, &system, volume_relaxed)?;
            let trajectory = format!("{}_equilibration.xyz", cli.qmmm.prefix);
            let result = run_md_stage(cli, &mut system, &elements, &x, velocities, trajectory, "equilibration")?;
            let path = write_stage_checkpoint(cli, &elements, &system, result.final_positions, result.final_velocities,
                step + result.steps, volume_relaxed, "equilibrated",
                format!("equilibration seed {} {} x {}", cli.qmmm.seed, system.partition().solvent().count(), system.partition().solvent().name()))?;
            println!("  next stage        : todo = {} with checkpoint = {path}", stage_keyword(cli, "production"));
            Ok(())
        }
        Some(QmmmTask::Production) => production::run(cli),
        Some(QmmmTask::Spectra) | Some(QmmmTask::Properties) => run_spectra(cli),
    }
}

#[cfg(feature = "libxc")]
fn run_spectra(cli: &Cli) -> Result<()> {
    use behemoth::correlation::dft::RksOptions;
    use behemoth::hamiltonian::tddft::{ExactResponseMode, ExactResponseSolver, ResponseIntegralSource};
    use behemoth::hamiltonian::stddft::StddftResponseMode;
    use behemoth::workflows::embedded_spectra::{
        broaden, embedded_molecule, embedded_reference, frames_directory, read_xyz_frames, response_from, select_frames,
        write_ensemble, write_frame_index, write_frame_spectrum, Broadening, EnsembleResponse, EnsembleSpectrum,
        FrameSpectrum, SimplifiedRequest, SpectrumSettings, HARTREE_TO_EV,
    };
    use behemoth::workflows::frame_properties::{
        average, checkpoint_properties, frame_path as frame_property_path, frame_properties,
        properties_directory, resume_properties, write_averages, FrameProperties,
    };
    use behemoth::workflows::spectra_checkpoint::SpectraCheckpoint;

    let trajectory = cli.qmmm.trajectory.clone().unwrap_or_else(|| PathBuf::from(production_trajectory(cli)));
    let text = std::fs::read_to_string(&trajectory).with_context(|| format!("could not read {}", trajectory.display()))?;
    let frames = read_xyz_frames(&text)?;
    ensure!(!frames.is_empty(), "{} holds no frames", trajectory.display());
    let (solute_elements, _) = solute(cli)?;
    let n_solute = solute_elements.len();
    let natoms = frames[0].elements.len();
    // The trajectory carries no topology, so the solvent must be named the
    // same way it was for the dynamics; its molecule size then fixes the count.
    let per_molecule = SolventModel::reference_molecule(&cli.qmmm.solvent)?.0.len();
    ensure!(
        natoms >= n_solute && (natoms - n_solute) % per_molecule == 0,
        "trajectory has {natoms} atoms; expected the {n_solute} solute atoms followed by whole \
         {}-atom {} molecules -- if the trajectory is not that solvent, name it with --qmmm-solvent",
        per_molecule,
        cli.qmmm.solvent
    );
    // XYZ has no separate QM topology. Verify the input element order
    // before treating the first n atoms as the solute or reusing its data.
    ensure!(
        solute_elements
            .iter()
            .zip(&frames[0].elements)
            .all(|(a, b)| a.eq_ignore_ascii_case(b)),
        "trajectory solute elements or order disagree with the input XYZ"
    );
    let molecules = (natoms - n_solute) / per_molecule;
    let solvent = SolventModel::consecutive(&cli.qmmm.solvent, n_solute, molecules, &frames[0].elements)?;
    let partition = QmmmPartition::new(frames[0].elements.clone(), (0..n_solute).collect(), solvent)?;
    let qm_elements: Vec<String> = partition.qm_atoms().iter().map(|&i| partition.elements()[i].clone()).collect();

    let functional = super::exact_response::functional_specification(cli)?.to_string();
    // The simplified methods take the user's choices only; the exact-exchange
    // fraction their kernel needs is read from each frame's own converged
    // reference, so it can never disagree with the functional.
    let want_spectrum = cli.qmmm.task != Some(QmmmTask::Properties);
    let ensemble_response = if !want_spectrum {
        // A properties-only request should never try to load a response
        // fitting basis. Its checkpoint key uses only the reference.
        EnsembleResponse::Exact(behemoth::hamiltonian::tddft::ExactResponseOptions::default())
    } else if cli.qmmm.response.is_simplified() {
        EnsembleResponse::Simplified(SimplifiedRequest {
            mode: if cli.qmmm.response == SpectraResponse::Stddft {
                StddftResponseMode::Stddft
            } else {
                StddftResponseMode::Stda
            },
            roots: cli.exact_response.options.number_of_roots.unwrap_or(5).max(1),
            spectral_range_ev: cli.qmmm.spectra_emax_ev,
        })
    } else {
        let mut response = cli.exact_response.resolved_options(cli);
        if !cli.exact_response.enabled {
            response.solver = ExactResponseSolver::Davidson;
        }
        response.response_mode = if cli.qmmm.response == SpectraResponse::Tddft {
            ExactResponseMode::Coupled
        } else {
            ExactResponseMode::Tda
        };
        if cli.two_electron == TwoElectronChoice::Rijk {
            response.integral_source = ResponseIntegralSource::Fitted { auxiliary_basis: cli.jk_basis.clone() };
        }
        EnsembleResponse::Exact(response)
    };
    let settings = SpectrumSettings {
        functional: functional.clone(),
        basis: cli.basis.clone().context("--basis is required")?,
        charge: cli.charge,
        multiplicity: cli.multiplicity,
        rks: RksOptions {
            scf_direct_minimisation_fallback: !cli.no_scf_fallback,
            scf_stall: cli.scf_stall.clone(),
            minus_one_electron_guess: cli.minus_1electron_guess,
            minus_one_electron_guess_basis: cli
                .minus_1electron_guess_basis
                .clone()
                .unwrap_or_else(|| MINUS_ONE_ELECTRON_GUESS_BASIS.to_string()),
            grid: cli.dft_grid.clone(),
            two_electron_mode: crate::advanced::dft_two_electron_mode_from_cli(cli),
            verbosity: 0,
            ..RksOptions::default()
        },
        response: ensemble_response,
        discard: cli.qmmm.discard,
        stride: cli.qmmm.stride,
        broadening: Broadening { sigma_ev: cli.qmmm.sigma_ev, ..Broadening::default() },
    };
    println!("Ensemble spectrum from {} ({} frames; discard {}, stride {})", trajectory.display(), frames.len(), settings.discard, settings.stride);
    match frames[0].cell {
        Some(length) => println!(
            "  boundary          : periodic, {:.4} A cube (from the frames); each solvent molecule is embedded at its nearest image of the solute",
            length * BOHR_TO_ANGSTROM
        ),
        None => println!("  boundary          : droplet or free cluster (the frames declare no cell)"),
    }
    println!("  reference         : RKS {} / {} embedded in {} {} molecules ({})",
        cli.functional.as_deref().unwrap_or("?"), settings.basis, molecules,
        partition.solvent().name(), partition.solvent().model());
    println!("  response          : {}", settings.response.name());
    if !cli.qmmm.properties.is_empty() {
        println!("  properties        : {} (from the same reference, so no extra SCF)",
            cli.qmmm.properties.iter().map(|p| p.name()).collect::<Vec<_>>().join(", "));
    }
    println!("  sampling potential: GFN1-xTB QM/MM (trajectory); spectra on DFT -- different Hamiltonians");
    // Frames are solved one at a time rather than through `ensemble_spectrum`
    // so that each result is recorded as soon as it exists. Spectra are the
    // expensive stage, and an interrupted run should not repeat work.
    // A properties-only run still builds the same embedded reference for every
    // frame; it just never solves a response, which is where nearly all of the
    // excited-state cost lives.
    let selected = select_frames(&frames, settings.discard, settings.stride);
    ensure!(!selected.is_empty(), "no frames left after discarding {} and striding by {}", settings.discard, settings.stride);
    // Check every selected frame before reusing data or creating any exports.
    // The fingerprint covers the cell, solvent, basis files and electronic
    // options. Changing the broadening alone leaves the sticks compatible.
    let identities = behemoth::workflows::frame_identity::frame_identities(&selected, &partition, &settings)?;
    let trajectory_name = trajectory.to_str().context("non-UTF8 trajectory path")?;
    let checkpoint_path = format!("{}_spectra.chk", cli.qmmm.prefix);
    let mut progress = if want_spectrum {
        SpectraCheckpoint::resume_or_new(
            &checkpoint_path,
            trajectory_name,
            settings.discard,
            settings.stride,
        )
    } else {
        SpectraCheckpoint::new(trajectory_name, settings.discard, settings.stride)
    };
    let already = progress.retain_matching(&identities);
    if already > 0 {
        println!("  resuming          : {checkpoint_path} holds {already} finished frame(s)");
    }
    println!("  selected frames   : {}", selected.len());
    let frames_dir = if want_spectrum { frames_directory(&cli.qmmm.prefix)? } else { String::new() };
    let properties_dir = if cli.qmmm.properties.is_empty() {
        None
    } else {
        Some(properties_directory(&cli.qmmm.prefix)?)
    };
    println!("     step      E_ground/Eh   roots (eV; f)");
    let mut spectra = Vec::with_capacity(selected.len());
    let mut properties: Vec<FrameProperties> = Vec::new();
    for (index, frame) in selected.iter().enumerate() {
        let id = &identities[index];
        let saved_properties = properties_dir.as_ref().and_then(|dir| {
            let path = frame_property_path(dir, frame.step, index);
            resume_properties(&path, id, &qm_elements, &cli.qmmm.properties)
        });
        let saved_spectrum = want_spectrum.then(|| progress.completed(id)).flatten();
        // Compatible records must come from the same reference solution,
        // including the energy. Multiple SCF stationary points may exist.
        let compatible = match (&saved_spectrum, &saved_properties) {
            (Some(s), Some(p)) => s.ground_state_energy.to_bits() == p.ground_state_energy.to_bits(),
            _ => true,
        };
        let reused = compatible
            && (!want_spectrum || saved_spectrum.is_some())
            && (properties_dir.is_none() || saved_properties.is_some());
        let properties_only = |energy| FrameSpectrum {
            step: frame.step,
            ground_state_energy: energy,
            excitation_ev: Vec::new(),
            oscillator_strengths: Vec::new(),
        };
        let mut new_spectrum = false;
        let result = if reused {
            let result = match saved_spectrum {
                Some(s) => s,
                None => properties_only(
                    saved_properties
                        .as_ref()
                        .context("missing frame properties")?
                        .ground_state_energy,
                ),
            };
            if let Some(record) = saved_properties {
                properties.push(record);
            }
            result
        } else {
            let mut molecule = embedded_molecule(frame, &partition, &settings)?;
            let reference = embedded_reference(&mut molecule, &settings)?;
            if let Some(dir) = &properties_dir {
                let computed = frame_properties(frame, &cli.qmmm.properties, &mut molecule, &reference)?;
                checkpoint_properties(dir, &computed, &qm_elements, id, &cli.qmmm.properties)?;
                properties.push(computed);
            }
            if !want_spectrum {
                properties_only(reference.total_energy)
            } else if let Some(done) = saved_spectrum.filter(|s| {
                s.ground_state_energy.to_bits() == reference.total_energy.to_bits()
            }) {
                done
            } else {
                let (excitations, oscillator_strengths) =
                    response_from(&mut molecule, &reference, &settings)?;
                new_spectrum = true;
                FrameSpectrum {
                    step: frame.step,
                    ground_state_energy: reference.total_energy,
                    excitation_ev: excitations.iter().map(|e| e * HARTREE_TO_EV).collect(),
                    oscillator_strengths,
                }
            }
        };
        if want_spectrum {
            // Validate before export, publish the stick file before marking
            // this frame complete, and regenerate missing exports on a hit.
            if new_spectrum {
                progress.record(id, &result)?;
            }
            write_frame_spectrum(&frames_dir, &result, index)?;
            if new_spectrum {
                progress.write(&checkpoint_path)?;
            }
        }
        let roots: Vec<String> = result
            .excitation_ev
            .iter()
            .zip(&result.oscillator_strengths)
            .map(|(e, o)| format!("{e:.3}({o:.3})"))
            .collect();
        println!(
            "  {:>7} {:>16.8}   {}{}",
            result.step.map(|s| s.to_string()).unwrap_or_else(|| "-".to_string()),
            result.ground_state_energy,
            roots.join(" "),
            if reused { "   (from checkpoint)" } else { "" }
        );
        spectra.push(result);
    }
    let weight = 1.0 / spectra.len() as f64;
    let mut sticks: Vec<(f64, f64)> = spectra
        .iter()
        .flat_map(|s| s.excitation_ev.iter().zip(&s.oscillator_strengths).map(move |(&e, &f)| (e, f * weight)))
        .collect();
    sticks.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let curve = broaden(&sticks, settings.broadening);
    let spectrum = EnsembleSpectrum { frames: spectra, sticks, curve };
    if want_spectrum {
        let (sticks, curve) = write_ensemble(&cli.qmmm.prefix, &spectrum)?;
        let index_path = write_frame_index(&frames_dir, &spectrum.frames)?;
        println!("  checkpoint        : {checkpoint_path}");
        println!("  per-frame spectra : {frames_dir}/ ({} files, plus {index_path})", spectrum.frames.len());
        println!("  wrote             : {sticks}, {curve} (Gaussian sigma {} eV)", cli.qmmm.sigma_ev);
    }
    if let Some(dir) = &properties_dir {
        let averages = average(&properties, qm_elements.len())?;
        let path = write_averages(&cli.qmmm.prefix, &averages, &qm_elements)?;
        println!("  per-frame props   : {dir}/ ({} files)", properties.len());
        println!("  wrote             : {path}");
        report_averages(&averages, &qm_elements);
    }
    Ok(())
}

#[cfg(not(feature = "libxc"))]
fn run_spectra(_cli: &Cli) -> Result<()> {
    bail!("--qmmm-spectra needs the libxc feature")
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOHR: f64 = 0.529_177_210_903;

    /// `Cli::parse` validates as it goes, so these settings are refused there
    /// rather than at a later call: the test asserts where a user would meet
    /// the message.
    fn parse(extra: &[&str]) -> Result<Cli> {
        let mut args: Vec<String> = vec!["--xyz".into(), "solute.xyz".into(), "--method".into(), "xtb".into()];
        args.extend(extra.iter().map(|a| a.to_string()));
        Cli::parse(args)
    }

    /// Importing a configuration means the box comes from the file, so the
    /// flags that would name a different one have to be refused rather than
    /// silently ignored -- a user who passes both has two boxes in mind.
    #[test]
    fn importing_a_configuration_conflicts_with_building_one() {
        let cli = parse(&["--qmmm-relax-volume", "--moldyn", "nvt", "--qmmm-config", "solvated.xyz"]).unwrap();
        assert!(cli.qmmm.periodic, "an imported configuration is always a periodic run");
        assert!(cli.qmmm.validate(&cli).is_ok());

        let error = parse(&[
            "--qmmm-relax-volume", "--moldyn", "nvt",
            "--qmmm-config", "solvated.xyz", "--qmmm-molecules", "20",
        ])
        .unwrap_err()
        .to_string();
        assert!(error.contains("whole configuration"), "unhelpful message: {error}");
    }

    /// The volume moves are interleaved with thermostatted segments, so the
    /// stage is meaningless without an ensemble that has a temperature.
    #[test]
    fn the_volume_stage_requires_thermostatted_dynamics() {
        let error = parse(&["--qmmm-relax-volume", "--qmmm-periodic", "--qmmm-molecules", "20"])
            .unwrap_err()
            .to_string();
        assert!(error.contains("--moldyn nvt"), "unhelpful message: {error}");

        assert!(
            parse(&["--qmmm-relax-volume", "--moldyn", "nve", "--qmmm-periodic", "--qmmm-molecules", "20"]).is_err(),
            "NVE has no temperature for the Metropolis criterion"
        );
    }

    #[test]
    fn a_cell_length_implies_periodic_boundaries_and_needs_no_count() {
        let cli = parse(&["--qmmm-relax-volume", "--moldyn", "nvt", "--qmmm-cell", "18.5"]).unwrap();
        assert!(cli.qmmm.periodic);
        assert_eq!(cli.qmmm.cell_angstrom, Some(18.5));
        assert!(cli.qmmm.validate(&cli).is_ok());
    }

    #[test]
    fn the_solute_is_centred_in_the_cell() {
        let length = 20.0;
        // Two atoms 4 bohr apart, nowhere near the box.
        let x = vec![100.0, 0.0, 0.0, 104.0, 0.0, 0.0];
        let centred = centre_in_cell(&x, length);
        assert!((centred[0] - 8.0).abs() < 1e-12);
        assert!((centred[3] - 12.0).abs() < 1e-12);
        for k in 1..3 {
            assert!((centred[k] - 10.0).abs() < 1e-12, "the other axes centre too");
        }
        // The internal geometry is untouched: this is a shift, not a scaling.
        assert!((centred[3] - centred[0] - 4.0).abs() < 1e-12);
    }

    /// A restart must reproduce the potential it restarted from, exactly.
    ///
    /// This is the test for a bug that ran undetected end to end: the cell was
    /// written into the checkpoint but never read back out of it, so a
    /// periodic equilibration silently continued as a free cluster -- no Ewald
    /// sum, no minimum image -- and its energy was out by 0.87 Hartree, some
    /// 550 kcal/mol. Nothing crashed and nothing warned. Comparing the two
    /// energies is the only check that would have caught it, so it is the
    /// check that is kept.
    #[test]
    fn a_periodic_checkpoint_restores_the_same_potential() -> Result<()> {
        let cli = parse(&["--qmmm-relax-volume", "--moldyn", "nvt", "--qmmm-periodic", "--qmmm-molecules", "2"])?;
        // One water as the QM region, two more as solvent, well apart so the
        // minimum image matters to the answer.
        let elements: Vec<String> = ["O", "H", "H", "O", "H", "H", "O", "H", "H"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let angstrom: [f64; 27] = [
            0.000, 0.000, 0.000, 0.957, 0.000, 0.000, -0.240, 0.927, 0.000,
            3.100, 0.200, 0.100, 3.700, 0.900, 0.300, 3.500, -0.600, 0.500,
            0.500, 3.400, 0.200, 1.200, 3.900, 0.700, -0.200, 3.900, 0.600,
        ];
        let x: Vec<f64> = angstrom.iter().map(|v| v * ANGSTROM_TO_BOHR).collect();
        let cell = behemoth::forcefield::PeriodicCell::cubic(9.0 * ANGSTROM_TO_BOHR).unwrap();

        let solvent = SolventModel::consecutive("water", 3, 2, &elements)?;
        let partition = QmmmPartition::new(elements.clone(), (0..3).collect(), solvent)?;
        let mut system = QmmmSystem::new(
            partition,
            &x,
            0,
            1,
            None,
            QmBackend::Gfn1 { params: gfn1_parameters(&cli)? },
        )?
        .with_periodic_cell(cell)?;
        let reference = system.evaluate(&x)?.energy.total();

        let path = std::env::temp_dir().join(format!("behemoth-restart-{}.chk", std::process::id()));
        let path = path.to_str().unwrap().to_string();
        QmmmCheckpoint {
            elements: elements.clone(),
            qm_atoms: 3,
            molecules: 2,
            solvent: "water".into(),
            wall: None,
            cell: Some(cell.length()),
            volume_relaxed: true,
            positions: x.clone(),
            velocities: vec![0.0; x.len()],
            step: 100,
            timestep_fs: 0.5,
            comment: "restart test".into(),
        }
        .write(&path)?;
        let back = QmmmCheckpoint::read(&path)?;
        std::fs::remove_file(&path).ok();

        let mut restored = system_from_checkpoint(&cli, &back)?;
        assert!(restored.periodic_cell().is_some(), "the restart dropped the cell entirely");
        let energy = restored.evaluate(&back.positions)?.energy.total();
        assert!(
            (energy - reference).abs() < 1e-10,
            "the restart changed the potential by {:.3e} Eh ({:.1} kcal/mol)",
            energy - reference,
            (energy - reference) * 627.509_474
        );
        Ok(())
    }

    /// The frames written by a run must be readable by `--qmmm-config`, cell
    /// and all -- that is what lets one run's output start the next. Writing
    /// and reading are separate pieces of code, so the round trip is worth
    /// checking rather than assuming.
    #[test]
    fn a_written_frame_reads_back_with_its_cell() {
        let cell = behemoth::forcefield::PeriodicCell::cubic(18.5 * ANGSTROM_TO_BOHR).unwrap();
        let elements: Vec<String> = vec!["O".into(), "H".into(), "H".into()];
        let x = vec![1.0, 2.0, 3.0, 2.5, 2.0, 3.0, 1.0, 3.5, 3.0];
        let path = std::env::temp_dir().join(format!("behemoth-frame-{}.xyz", std::process::id()));
        let path = path.to_str().unwrap();
        std::fs::remove_file(path).ok();
        append_xyz_frame(path, "test frame", &elements, &x, Some(cell)).unwrap();

        let back = behemoth::qmmm::read_system(path).unwrap();
        std::fs::remove_file(path).ok();
        assert_eq!(back.elements, elements);
        let read_cell = back.cell.expect("the Lattice must survive the round trip");
        assert!((read_cell.length() - cell.length()).abs() < 1e-8);
        for (i, expected) in x.iter().enumerate() {
            // The frame is written to 8 decimals in Angstrom, so agreement is
            // to about 1e-8 A rather than to the last bit; checkpoints are
            // what carry a state exactly.
            assert!((back.positions[i] - expected).abs() < 1e-8 / BOHR, "coordinate {i} drifted");
        }
    }
}
