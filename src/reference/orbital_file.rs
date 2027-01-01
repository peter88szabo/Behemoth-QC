//! A plain-text orbital file that round-trips exactly: the start orbitals a
//! later calculation reads with `initguess = read_from_file`.
//!
//! Molden files stay the viewing format; reading them back would need every
//! program's basis-function ordering and normalisation. This file holds the
//! coefficients in Behemoth's own AO order at full precision, with a header the
//! reader checks against the calculation it is read into.
//!
//! ```text
//! # Behemoth orbital file 1
//! label MP2 natural orbitals
//! basis_representation Spherical
//! n_ao 28
//! n_mo 28
//! nuclear_repulsion 23.6060...
//! energies
//! <n_mo values>
//! occupations
//! <n_mo values>
//! coefficients
//! <n_ao lines of n_mo values: row mu holds C[mu, p] for every p>
//! ```
//!
//! A CASSCF run appends its wavefunction, so the file is the complete record a
//! later run starts from (as ORCA's `.gbw`): which orbitals were inactive and
//! active (one-based, as in the Molden files), and every CI block -- one per
//! multiplicity of a state average -- with its roots:
//!
//! ```text
//! casscf
//! inactive 1 2 3
//! active 4 5 6 7
//! blocks 1
//! block multiplicity 1 alpha 2 beta 2 determinants 36 roots 2
//! energies <roots>
//! spin_squared <roots>
//! weights <roots>
//! 1100 1100 <coefficient of each root>       one line per determinant: alpha
//! ...                                         and beta occupations of the
//!                                             active orbitals, in active order
//! ```
//!
//! The section is optional: orbital files without it (MP2, UHF, UMP2 natural
//! orbitals) read as before.

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use ndarray::{Array1, Array2};

const MAGIC: &str = "# Behemoth orbital file 1";

#[derive(Debug, Clone)]
pub struct OrbitalFile {
    pub label: String,
    /// `Spherical` or `Cartesian`, as `RhfBasisRepresentation`'s Debug form.
    pub basis_representation: String,
    pub nuclear_repulsion: f64,
    pub energies: Array1<f64>,
    pub occupations: Array1<f64>,
    /// AO x MO.
    pub coefficients: Array2<f64>,
    /// The CASSCF wavefunction, when the file was written by a CASSCF run.
    pub casscf: Option<CasscfWavefunction>,
}

/// The active-space part of a CASSCF wavefunction.
#[derive(Debug, Clone)]
pub struct CasscfWavefunction {
    /// Zero-based MO indices (one-based in the file).
    pub inactive: Vec<usize>,
    pub active: Vec<usize>,
    pub blocks: Vec<CiBlock>,
}

/// The roots of one multiplicity.
#[derive(Debug, Clone)]
pub struct CiBlock {
    pub multiplicity: usize,
    pub n_alpha: usize,
    pub n_beta: usize,
    pub energies: Vec<f64>,
    pub spin_squared: Vec<f64>,
    pub weights: Vec<f64>,
    /// `(alpha, beta)` occupation bit strings over the active orbitals, bit
    /// `k` = active orbital `k`.
    pub determinants: Vec<(u64, u64)>,
    /// Determinants x roots.
    pub vectors: Array2<f64>,
}

pub fn write_orbital_file(path: &Path, orbitals: &OrbitalFile) -> Result<()> {
    let (n_ao, n_mo) = orbitals.coefficients.dim();
    ensure!(orbitals.energies.len() == n_mo && orbitals.occupations.len() == n_mo, "orbital file arrays disagree");
    let file = File::create(path).with_context(|| format!("cannot create orbital file {}", path.display()))?;
    let mut out = BufWriter::new(file);
    writeln!(out, "{MAGIC}")?;
    writeln!(out, "label {}", orbitals.label)?;
    writeln!(out, "basis_representation {}", orbitals.basis_representation)?;
    writeln!(out, "n_ao {n_ao}")?;
    writeln!(out, "n_mo {n_mo}")?;
    writeln!(out, "nuclear_repulsion {:.17e}", orbitals.nuclear_repulsion)?;
    let row = |values: &mut dyn Iterator<Item = f64>| values.map(|x| format!("{x:.17e}")).collect::<Vec<_>>().join(" ");
    writeln!(out, "energies")?;
    writeln!(out, "{}", row(&mut orbitals.energies.iter().copied()))?;
    writeln!(out, "occupations")?;
    writeln!(out, "{}", row(&mut orbitals.occupations.iter().copied()))?;
    writeln!(out, "coefficients")?;
    for mu in 0..n_ao {
        writeln!(out, "{}", row(&mut orbitals.coefficients.row(mu).iter().copied()))?;
    }
    if let Some(casscf) = &orbitals.casscf {
        let indices = |list: &[usize]| list.iter().map(|p| (p + 1).to_string()).collect::<Vec<_>>().join(" ");
        writeln!(out, "casscf")?;
        writeln!(out, "inactive {}", indices(&casscf.inactive))?;
        writeln!(out, "active {}", indices(&casscf.active))?;
        writeln!(out, "blocks {}", casscf.blocks.len())?;
        let n_act = casscf.active.len();
        let bits = |string: u64| (0..n_act).map(|k| if string >> k & 1 == 1 { '1' } else { '0' }).collect::<String>();
        for block in &casscf.blocks {
            let (n_det, n_roots) = block.vectors.dim();
            ensure!(block.determinants.len() == n_det, "CI block: {} determinants, {n_det} rows", block.determinants.len());
            writeln!(
                out,
                "block multiplicity {} alpha {} beta {} determinants {n_det} roots {n_roots}",
                block.multiplicity, block.n_alpha, block.n_beta
            )?;
            writeln!(out, "energies {}", row(&mut block.energies.iter().copied()))?;
            writeln!(out, "spin_squared {}", row(&mut block.spin_squared.iter().copied()))?;
            writeln!(out, "weights {}", row(&mut block.weights.iter().copied()))?;
            for (d, &(alpha, beta)) in block.determinants.iter().enumerate() {
                writeln!(out, "{} {} {}", bits(alpha), bits(beta), row(&mut block.vectors.row(d).iter().copied()))?;
            }
        }
    }
    out.flush()?;
    Ok(())
}

/// The optional `casscf` section, after the coefficients.
fn read_casscf_section(lines: &mut dyn Iterator<Item = std::io::Result<String>>, path: &Path) -> Result<Option<CasscfWavefunction>> {
    let Some(first) = lines.next().transpose()? else { return Ok(None) };
    if first.trim().is_empty() {
        return Ok(None);
    }
    ensure!(first.trim() == "casscf", "{}: unexpected `{first}` after the coefficients", path.display());
    let mut next = |what: &str| -> Result<String> {
        lines.next().transpose()?.with_context(|| format!("{}: casscf section ends before {what}", path.display()))
    };
    let list = |line: String, key: &str| -> Result<Vec<String>> {
        let rest = line.strip_prefix(key).with_context(|| format!("casscf section: expected `{key} ...`, found `{line}`"))?;
        Ok(rest.split_whitespace().map(str::to_string).collect())
    };
    let indices = |items: Vec<String>| -> Result<Vec<usize>> {
        items
            .iter()
            .map(|x| {
                let one_based: usize = x.parse().with_context(|| format!("bad orbital index `{x}`"))?;
                ensure!(one_based >= 1, "orbital indices in the casscf section are one-based");
                Ok(one_based - 1)
            })
            .collect()
    };
    let numbers = |items: Vec<String>| -> Result<Vec<f64>> {
        items.iter().map(|x| x.parse::<f64>().with_context(|| format!("bad number `{x}`"))).collect()
    };
    let inactive = indices(list(next("inactive")?, "inactive")?)?;
    let active = indices(list(next("active")?, "active")?)?;
    let n_blocks: usize = list(next("blocks")?, "blocks")?.first().context("`blocks` needs a count")?.parse()?;
    let mut blocks = Vec::with_capacity(n_blocks);
    for _ in 0..n_blocks {
        let header = list(next("block")?, "block")?;
        let value = |key: &str| -> Result<usize> {
            let position = header.iter().position(|item| item == key).with_context(|| format!("block header lacks `{key}`"))?;
            Ok(header.get(position + 1).with_context(|| format!("block header: `{key}` without a value"))?.parse()?)
        };
        let (multiplicity, n_alpha, n_beta, n_det, n_roots) =
            (value("multiplicity")?, value("alpha")?, value("beta")?, value("determinants")?, value("roots")?);
        let energies = numbers(list(next("energies")?, "energies")?)?;
        let spin_squared = numbers(list(next("spin_squared")?, "spin_squared")?)?;
        let weights = numbers(list(next("weights")?, "weights")?)?;
        let mut determinants = Vec::with_capacity(n_det);
        let mut vectors = Array2::<f64>::zeros((n_det, n_roots));
        let parse_bits = |text: &str| -> Result<u64> {
            ensure!(text.len() == active.len() && text.chars().all(|c| c == '0' || c == '1'), "bad occupation string `{text}`");
            Ok(text.chars().enumerate().filter(|(_, c)| *c == '1').map(|(k, _)| 1u64 << k).sum())
        };
        for d in 0..n_det {
            let line = next("a determinant")?;
            let items: Vec<&str> = line.split_whitespace().collect();
            ensure!(items.len() == 2 + n_roots, "determinant line `{line}` does not hold {n_roots} coefficients");
            determinants.push((parse_bits(items[0])?, parse_bits(items[1])?));
            for (r, item) in items[2..].iter().enumerate() {
                vectors[(d, r)] = item.parse().with_context(|| format!("bad CI coefficient `{item}`"))?;
            }
        }
        blocks.push(CiBlock { multiplicity, n_alpha, n_beta, energies, spin_squared, weights, determinants, vectors });
    }
    Ok(Some(CasscfWavefunction { inactive, active, blocks }))
}

pub fn read_orbital_file(path: &Path) -> Result<OrbitalFile> {
    let file = File::open(path).with_context(|| format!("cannot open orbital file {}", path.display()))?;
    let mut lines = BufReader::new(file).lines();
    let mut next = |what: &str| -> Result<String> {
        lines
            .next()
            .transpose()?
            .with_context(|| format!("orbital file {} ends before {what}", path.display()))
    };
    let magic = next("the header")?;
    ensure!(magic.trim() == MAGIC, "{} is not a Behemoth orbital file (first line `{magic}`)", path.display());
    let field = |line: String, key: &str| -> Result<String> {
        line.strip_prefix(key)
            .map(|rest| rest.trim().to_string())
            .with_context(|| format!("orbital file: expected `{key} ...`, found `{line}`"))
    };
    let label = field(next("label")?, "label")?;
    let basis_representation = field(next("basis_representation")?, "basis_representation")?;
    let n_ao: usize = field(next("n_ao")?, "n_ao")?.parse()?;
    let n_mo: usize = field(next("n_mo")?, "n_mo")?.parse()?;
    let nuclear_repulsion: f64 = field(next("nuclear_repulsion")?, "nuclear_repulsion")?.parse()?;
    let numbers = |line: String, expected: usize, what: &str| -> Result<Vec<f64>> {
        let values = line
            .split_whitespace()
            .map(|x| x.parse::<f64>().with_context(|| format!("bad number `{x}` in orbital file {what}")))
            .collect::<Result<Vec<_>>>()?;
        ensure!(values.len() == expected, "orbital file {what}: {} values, expected {expected}", values.len());
        Ok(values)
    };
    let mut section = |name: &str, expected: usize| -> Result<Vec<f64>> {
        let heading = next(name)?;
        if heading.trim() != name {
            bail!("orbital file: expected section `{name}`, found `{heading}`");
        }
        numbers(next(name)?, expected, name)
    };
    let energies = Array1::from(section("energies", n_mo)?);
    let occupations = Array1::from(section("occupations", n_mo)?);
    let heading = next("coefficients")?;
    ensure!(heading.trim() == "coefficients", "orbital file: expected section `coefficients`, found `{heading}`");
    let mut coefficients = Array2::<f64>::zeros((n_ao, n_mo));
    for mu in 0..n_ao {
        let values = numbers(next("coefficients")?, n_mo, "coefficients")?;
        coefficients.row_mut(mu).assign(&Array1::from(values));
    }
    let casscf = read_casscf_section(&mut lines, path)?;
    Ok(OrbitalFile {
        label,
        basis_representation,
        nuclear_repulsion,
        energies,
        occupations,
        coefficients,
        casscf,
    })
}
