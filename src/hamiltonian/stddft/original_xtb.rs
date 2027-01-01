//! Adapter for the separately parametrized 2016 sTDA-xTB orbital generator.
//!
//! Behemoth supplies the preserved parameter files to upstream `xtb4stda`,
//! reads its `wfn.xtb`, and evaluates the response with Behemoth's sTDA solver.

use std::fs;
use std::io::{Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, ensure, Context, Result};
use ndarray::{Array2, ShapeBuilder};

use crate::integrals::multipole::multipole_ao_pair_mcmurchie_no_norm;
use crate::integrals::overlap::overlap_ao_pair_no_norm;
use crate::molecule::Molecule;
use crate::properties::localized_orbital_analysis::AoAngularKind;

use super::solver::stddft_spectrum;
use super::types::{StddftInput, StddftOptions, StddftResult};

const BOHR_TO_ANGSTROM: f64 = 0.529_177_210_903;

/// Orbital provider selected for an sTDA calculation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StddftOrbitalSource {
    /// Published two-stage VTB/extended sTDA-xTB model (2016 paper).
    #[default]
    OriginalStdaXtb,
    /// Behemoth's editable GFN1-xTB Hamiltonian.
    Gfn1Xtb,
    /// Behemoth's TASI SEOEM Hamiltonian and fitted TASI basis scaling.
    Tasi,
}

impl StddftOrbitalSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OriginalStdaXtb => "original",
            Self::Gfn1Xtb => "gfn1",
            Self::Tasi => "tasi",
        }
    }
}

/// Runtime settings for the original sTDA-xTB orbital generator.
#[derive(Debug, Clone)]
pub struct OriginalStdaXtbOptions {
    pub executable: PathBuf,
    /// An empty path selects the bundled parameters. VTB charge-stage parameter file (`xtb4stda -parv`).
    pub vtb_parameters: PathBuf,
    /// An empty path selects the bundled parameters. Extended orbital-stage parameter file (`xtb4stda -parx`).
    pub orbital_parameters: PathBuf,
    pub mo_write_cutoff: f64,
}

impl Default for OriginalStdaXtbOptions {
    fn default() -> Self {
        let executable = std::env::var_os("BEHEMOTH_XTB4STDA")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("xtb4stda"));
        Self {
            executable,
            vtb_parameters: PathBuf::new(),
            orbital_parameters: PathBuf::new(),
            mo_write_cutoff: 3.0,
        }
    }
}

/// Run Behemoth sTDA with the published sTDA-xTB orbitals.
pub fn stda_spectrum_from_original_xtb(
    molecule: &Molecule,
    generator: &OriginalStdaXtbOptions,
    options: StddftOptions,
) -> Result<StddftResult> {
    ensure!(
        molecule.multi == 1,
        "the original sTDA-xTB adapter currently supports closed-shell singlet references only"
    );
    OriginalXtbWavefunction::generate(molecule, generator)?.spectrum(options)
}

struct OriginalXtbWavefunction {
    overlap: Array2<f64>,
    coefficients: Array2<f64>,
    occupations: Vec<f64>,
    mo_energies: Vec<f64>,
    ao_to_atom: Vec<usize>,
    atom_labels: Vec<String>,
    atom_coords_bohr: Vec<[f64; 3]>,
    ao_kinds: Vec<AoAngularKind>,
    dipoles: [Array2<f64>; 3],
}

/// xtb4stda requires physical files. Materialize the bundled tables inside
/// this job's private scratch directory. Resolve custom filenames before
/// the child changes directories and preserve errors for missing overrides.
fn parameters(work:&TemporaryDirectory,options:&OriginalStdaXtbOptions)->Result<(PathBuf,PathBuf)>{
    let resolve=|path:&Path,name:&str,table:&[u8]|->Result<PathBuf>{
        if path.as_os_str().is_empty(){
            let temp=work.path.join(name);
            fs::write(&temp,table)?;
            Ok(temp)
        }else{
            ensure!(path.is_file(),"missing sTDA-xTB parameter file {}",path.display());
            Ok(path.canonicalize()?)
        }
    };
    Ok((
        resolve(&options.vtb_parameters,"param_stda1.xtb",include_bytes!("../../../parameters/xtb/param_stda1.xtb"))?,
        resolve(&options.orbital_parameters,"param_stda2.xtb",include_bytes!("../../../parameters/xtb/param_stda2.xtb"))?
    ))
}

impl OriginalXtbWavefunction {
    fn generate(molecule: &Molecule, options: &OriginalStdaXtbOptions) -> Result<Self> {
        ensure!(
            options.mo_write_cutoff.is_finite(),
            "sTDA-xTB MO write cutoff must be finite"
        );

        let work = TemporaryDirectory::new("behemoth-stda-xtb")?;
        let (vtb,orbital) = parameters(&work,options)?;
        let xyz = work.path.join("molecule.xyz");
        write_xyz(molecule, &xyz)?;
        let output = Command::new(&options.executable)
            .current_dir(&work.path)
            .arg(&xyz)
            .arg("-chrg").arg(molecule.charge.to_string())
            .arg("-uhf").arg("0")
            .arg("-parv").arg(vtb)
            .arg("-parx").arg(orbital)
            .arg("-mowr").arg(options.mo_write_cutoff.to_string())
            .output()
            .with_context(|| format!(
                "failed to execute original sTDA-xTB generator `{}`; install xtb4stda, set BEHEMOTH_XTB4STDA, or pass --xtb4stda-executable",
                options.executable.display()))?;
        if !output.status.success() {
            bail!(
                "original sTDA-xTB generator failed (status {}):\n{}\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        let wfn_path = work.path.join("wfn.xtb");
        ensure!(
            wfn_path.is_file(),
            "original sTDA-xTB generator completed without writing wfn.xtb"
        );
        Self::from_wfn_xtb(&wfn_path)
    }

    fn spectrum(&self, options: StddftOptions) -> Result<StddftResult> {
        stddft_spectrum(
            StddftInput {
                overlap: &self.overlap,
                coefficients: &self.coefficients,
                occupations: &self.occupations,
                mo_energies: &self.mo_energies,
                ao_to_atom: &self.ao_to_atom,
                atom_labels: &self.atom_labels,
                atom_coords_bohr: &self.atom_coords_bohr,
                ao_kinds: Some(&self.ao_kinds),
                atomic_hardnesses: None,
                dipole_matrices: Some([&self.dipoles[0], &self.dipoles[1], &self.dipoles[2]]),
                orbital_source: "original sTDA-xTB (Grimme-Bannwarth 2016)",
            },
            options,
        )
    }

    fn from_wfn_xtb(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).with_context(|| {
            format!(
                "failed to read original sTDA wavefunction {}",
                path.display()
            )
        })?;
        let mut records = FortranRecords::new(&bytes);
        ensure!(
            records.one_i32("method flag")? == 1,
            "open-shell xtb4stda wavefunctions are not supported yet"
        );
        let dims = records.i32s("dimensions")?;
        ensure!(dims.len() == 4, "invalid wfn.xtb dimensions record");
        ensure!(dims.iter().all(|&n| n > 0), "invalid wfn.xtb dimensions");
        let (ncent, nbf, nmo, nprims) = (
            dims[0] as usize,
            dims[1] as usize,
            dims[2] as usize,
            dims[3] as usize,
        );

        let mut atom_labels = Vec::with_capacity(ncent);
        for _ in 0..ncent {
            atom_labels.push(
                String::from_utf8_lossy(&records.bytes("atom label")?)
                    .trim()
                    .to_string(),
            );
        }
        let mut atom_coords_bohr = Vec::with_capacity(ncent);
        for _ in 0..ncent {
            atom_coords_bohr.push([
                records.one_f64("atom x")?,
                records.one_f64("atom y")?,
                records.one_f64("atom z")?,
            ]);
            let _atomic_number = records.one_i32("atomic number")?;
        }
        let mut ipty = Vec::with_capacity(nprims);
        let mut ipat = Vec::with_capacity(nprims);
        let mut ipao = Vec::with_capacity(nprims);
        for _ in 0..nprims {
            ipty.push(records.one_i32("primitive type")?);
        }
        for _ in 0..nprims {
            ipat.push(records.one_i32("primitive atom")?);
        }
        for _ in 0..nprims {
            ipao.push(records.one_i32("primitive AO")?);
        }
        let exponents = records.f64s_exact("primitive exponents", nprims)?;
        let contractions = records.f64s_exact("contraction coefficients", nprims)?;
        let occupations = records.f64s_exact("MO occupations", nmo)?;
        let mo_energies = records.f64s_exact("MO energies", nmo)?;
        let coefficient_values = records.f64s_exact("MO coefficients", nbf * nmo)?;
        ensure!(records.finished(), "unexpected trailing records in wfn.xtb");
        let coefficients = Array2::from_shape_vec((nbf, nmo).f(), coefficient_values)
            .context("invalid wfn.xtb coefficient matrix")?;

        let mut aos = (0..nbf)
            .map(|_| ContractedAo::default())
            .collect::<Vec<_>>();
        for primitive in 0..nprims {
            let ao = usize::try_from(ipao[primitive] - 1).context("invalid primitive AO index")?;
            let atom =
                usize::try_from(ipat[primitive] - 1).context("invalid primitive atom index")?;
            ensure!(
                ao < nbf && atom < ncent,
                "wfn.xtb primitive index out of range"
            );
            let angular = angular_components(ipty[primitive])?;
            if aos[ao].exponents.is_empty() {
                aos[ao].atom = atom;
                aos[ao].angular = angular;
            } else {
                ensure!(
                    aos[ao].atom == atom && aos[ao].angular == angular,
                    "inconsistent primitives in contracted AO {}",
                    ao + 1
                );
            }
            aos[ao].exponents.push(exponents[primitive]);
            aos[ao].coefficients.push(contractions[primitive]);
        }
        ensure!(
            aos.iter().all(|ao| !ao.exponents.is_empty()),
            "wfn.xtb contains an empty AO"
        );
        let ao_to_atom = aos.iter().map(|ao| ao.atom).collect::<Vec<_>>();
        let ao_kinds = aos
            .iter()
            .map(|ao| ao_angular_kind(ao.angular))
            .collect::<Vec<_>>();
        let (overlap, dipoles) = build_ao_matrices(&aos, &atom_coords_bohr);
        Ok(Self {
            overlap,
            coefficients,
            occupations,
            mo_energies,
            ao_to_atom,
            atom_labels,
            atom_coords_bohr,
            ao_kinds,
            dipoles,
        })
    }
}

#[derive(Default)]
struct ContractedAo {
    atom: usize,
    angular: [isize; 3],
    exponents: Vec<f64>,
    coefficients: Vec<f64>,
}

fn build_ao_matrices(
    aos: &[ContractedAo],
    coordinates: &[[f64; 3]],
) -> (Array2<f64>, [Array2<f64>; 3]) {
    let nbf = aos.len();
    let mut overlap = Array2::zeros((nbf, nbf));
    let mut dipoles = [
        Array2::zeros((nbf, nbf)),
        Array2::zeros((nbf, nbf)),
        Array2::zeros((nbf, nbf)),
    ];
    let origin = [0.0; 3];
    for mu in 0..nbf {
        let a = &aos[mu];
        for nu in 0..=mu {
            let b = &aos[nu];
            let value = overlap_ao_pair_no_norm(
                &a.angular,
                &b.angular,
                &a.exponents,
                &b.exponents,
                &a.coefficients,
                &b.coefficients,
                &coordinates[a.atom],
                &coordinates[b.atom],
            );
            overlap[(mu, nu)] = value;
            overlap[(nu, mu)] = value;
            for axis in 0..3 {
                let mut order = [0; 3];
                order[axis] = 1;
                let value = -multipole_ao_pair_mcmurchie_no_norm(
                    &a.angular,
                    &b.angular,
                    &order,
                    &a.exponents,
                    &b.exponents,
                    &a.coefficients,
                    &b.coefficients,
                    &coordinates[a.atom],
                    &coordinates[b.atom],
                    &origin,
                );
                dipoles[axis][(mu, nu)] = value;
                dipoles[axis][(nu, mu)] = value;
            }
        }
    }
    (overlap, dipoles)
}

fn angular_components(kind: i32) -> Result<[isize; 3]> {
    Ok(match kind {
        1 => [0, 0, 0],
        2 => [1, 0, 0],
        3 => [0, 1, 0],
        4 => [0, 0, 1],
        5 => [2, 0, 0],
        6 => [0, 2, 0],
        7 => [0, 0, 2],
        8 => [1, 1, 0],
        9 => [1, 0, 1],
        10 => [0, 1, 1],
        11 => [3, 0, 0],
        12 => [0, 3, 0],
        13 => [0, 0, 3],
        14 => [2, 1, 0],
        15 => [2, 0, 1],
        16 => [1, 2, 0],
        17 => [0, 2, 1],
        18 => [1, 0, 2],
        19 => [0, 1, 2],
        20 => [1, 1, 1],
        _ => bail!("unsupported xtb4stda primitive type {kind}"),
    })
}

fn ao_angular_kind(angular: [isize; 3]) -> AoAngularKind {
    match angular {
        [0, 0, 0] => AoAngularKind::S,
        [1, 0, 0] => AoAngularKind::Px,
        [0, 1, 0] => AoAngularKind::Py,
        [0, 0, 1] => AoAngularKind::Pz,
        _ => AoAngularKind::Other,
    }
}

fn write_xyz(molecule: &Molecule, path: &Path) -> Result<()> {
    ensure!(
        molecule.atom.len() == molecule.xyz.len(),
        "molecule atom/coordinate count mismatch"
    );
    let mut file = fs::File::create(path)
        .with_context(|| format!("failed to create temporary XYZ {}", path.display()))?;
    writeln!(file, "{}", molecule.natoms)?;
    writeln!(file, "Behemoth original sTDA-xTB orbital reference")?;
    for (atom, xyz) in molecule.atom.iter().zip(&molecule.xyz) {
        writeln!(
            file,
            "{} {:.16} {:.16} {:.16}",
            atom.element,
            xyz[0] * BOHR_TO_ANGSTROM,
            xyz[1] * BOHR_TO_ANGSTROM,
            xyz[2] * BOHR_TO_ANGSTROM
        )?;
    }
    Ok(())
}

struct TemporaryDirectory {
    path: PathBuf,
}

impl TemporaryDirectory {
    fn new(prefix: &str) -> Result<Self> {
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let path = std::env::temp_dir().join(format!("{prefix}-{}-{nonce}", std::process::id()));
        fs::create_dir(&path).with_context(|| format!("failed to create {}", path.display()))?;
        Ok(Self { path })
    }
}

impl Drop for TemporaryDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct FortranRecords<'a> {
    cursor: Cursor<&'a [u8]>,
}

impl<'a> FortranRecords<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            cursor: Cursor::new(bytes),
        }
    }

    fn bytes(&mut self, what: &str) -> Result<Vec<u8>> {
        let leading = read_u32(&mut self.cursor)
            .with_context(|| format!("missing Fortran record for {what}"))?
            as usize;
        let mut bytes = vec![0; leading];
        self.cursor
            .read_exact(&mut bytes)
            .with_context(|| format!("truncated Fortran record for {what}"))?;
        let trailing = read_u32(&mut self.cursor)
            .with_context(|| format!("missing trailing Fortran marker for {what}"))?
            as usize;
        ensure!(
            leading == trailing,
            "mismatched Fortran record markers for {what}"
        );
        Ok(bytes)
    }

    fn one_i32(&mut self, what: &str) -> Result<i32> {
        let values = self.i32s(what)?;
        ensure!(
            values.len() == 1,
            "invalid scalar integer record for {what}"
        );
        Ok(values[0])
    }

    fn one_f64(&mut self, what: &str) -> Result<f64> {
        Ok(self.f64s_exact(what, 1)?[0])
    }

    fn i32s(&mut self, what: &str) -> Result<Vec<i32>> {
        let bytes = self.bytes(what)?;
        ensure!(
            bytes.len() % 4 == 0,
            "invalid integer record length for {what}"
        );
        Ok(bytes
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect())
    }

    fn f64s_exact(&mut self, what: &str, count: usize) -> Result<Vec<f64>> {
        let bytes = self.bytes(what)?;
        ensure!(
            bytes.len() == 8 * count,
            "invalid real record length for {what}: got {}, expected {}",
            bytes.len(),
            8 * count
        );
        Ok(bytes
            .chunks_exact(8)
            .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
            .collect())
    }

    fn finished(&self) -> bool {
        self.cursor.position() as usize == self.cursor.get_ref().len()
    }
}

fn read_u32(reader: &mut impl Read) -> Result<u32> {
    let mut bytes = [0; 4];
    reader.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn published_orbital_parameter_files_are_present() {
        let options = OriginalStdaXtbOptions::default();
        let work = TemporaryDirectory::new("behemoth-orbital-parameters").unwrap();
        let (a,b) = parameters(&work,&options).unwrap();
        assert_eq!(fs::read(a).unwrap(), include_bytes!("../../../parameters/xtb/param_stda1.xtb"));
        assert_eq!(fs::read(b).unwrap(), include_bytes!("../../../parameters/xtb/param_stda2.xtb"));
        assert_eq!(
            StddftOrbitalSource::default(),
            StddftOrbitalSource::OriginalStdaXtb
        );
    }

    #[test]
    fn angular_mapping_covers_cartesian_spdf() {
        assert_eq!(angular_components(1).unwrap(), [0, 0, 0]);
        assert_eq!(angular_components(8).unwrap(), [1, 1, 0]);
        assert_eq!(angular_components(20).unwrap(), [1, 1, 1]);
        assert!(angular_components(21).is_err());
    }
}
