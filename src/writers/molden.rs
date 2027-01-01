//! Molden wavefunction writer for normalized AO references.
//!
//! The writer follows the conventional Molden sections and AO component order
//! used by PySCF and Psi4. Behemoth's internal real-spherical order is m=-l..+l;
//! Molden expects 0,+1,-1,+2,-2,..., so coefficients are reordered per shell.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use ndarray::Array2;

use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::{Molecule, Primitive};
use crate::numeric::linalg::Backend;
use crate::reference::{
    natural_orbitals_from_density, OrbitalReference, ReferenceMethod, SpinTreatment,
};
use crate::utils::orbitaltype::OrbitalType;

pub const CANONICAL_MOLDEN_FILE: &str = "canonicalMO.molden";
pub const NATURAL_MOLDEN_FILE: &str = "naturalMO.molden";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoldenWriteResult {
    pub canonical_path: PathBuf,
    pub natural_path: PathBuf,
}

/// Writes canonical and natural orbitals to the requested fixed filenames.
pub fn write_molden_files(
    molecule: &Molecule,
    reference: &OrbitalReference<'_>,
) -> Result<MoldenWriteResult> {
    write_molden_files_to(
        molecule,
        reference,
        CANONICAL_MOLDEN_FILE,
        NATURAL_MOLDEN_FILE,
    )
}

/// Path-configurable form used by library callers and tests.
pub fn write_molden_files_to(
    molecule: &Molecule,
    reference: &OrbitalReference<'_>,
    canonical_path: impl AsRef<Path>,
    natural_path: impl AsRef<Path>,
) -> Result<MoldenWriteResult> {
    let (representation, ao_order, ao_scales) = molden_layout(molecule, reference)?;
    // A reference can be valid in a reduced space but lack a full
    // S-orthonormal natural set. Complete that check before opening
    // either output so a metric error leaves both existing files intact.
    let natural_orbitals = natural_orbitals_from_density(
        reference.alpha.density.as_ref(),
        reference.beta.density.as_ref(),
        reference.overlap,
        Backend::Auto,
    )?;
    let natural_occupations = natural_orbitals
        .occupations
        .as_slice()
        .context("natural occupations are not contiguous")?;
    let natural_energies = vec![0.0; natural_orbitals.coefficients.ncols()];
    let canonical_path = write_validated_orbitals(
        molecule,
        reference,
        canonical_path.as_ref(),
        representation,
        &ao_order,
        &ao_scales,
    )?;
    let natural_path = natural_path.as_ref().to_path_buf();
    let mut natural = create_writer(&natural_path)?;
    write_header(
        &mut natural,
        molecule,
        representation,
        "Behemoth natural orbitals; Ene fields are zero because natural orbitals have no canonical eigenvalues",
    )?;
    writeln!(natural, "[MO]")?;
    write_orbital_set(
        &mut natural,
        &natural_orbitals.coefficients,
        &natural_energies,
        natural_occupations,
        "Alpha",
        &ao_order,
        &ao_scales,
    )?;
    natural.flush()?;

    Ok(MoldenWriteResult {
        canonical_path,
        natural_path,
    })
}

/// Writes only the canonical orbitals of `reference` to `path` (no natural-orbital file).
///
/// Useful for inspecting the reference orbitals of an excitation calculation.
pub fn write_canonical_molden_to(
    molecule: &Molecule,
    reference: &OrbitalReference<'_>,
    path: impl AsRef<Path>,
) -> Result<PathBuf> {
    let (representation, ao_order, ao_scales) = molden_layout(molecule, reference)?;
    write_validated_orbitals(
        molecule,
        reference,
        path.as_ref(),
        representation,
        &ao_order,
        &ao_scales,
    )
}

/// One list of orbitals of a Molden file; `label` becomes the symmetry label.
pub struct MoldenOrbitals<'a> {
    pub label: &'a str,
    pub coefficients: &'a Array2<f64>,
    pub energies: &'a [f64],
    pub occupations: &'a [f64],
    /// `Alpha` or `Beta`, the two lists a viewer can tell apart.
    pub beta: bool,
}

/// Writes arbitrary orbitals in the AO basis of `reference`, such as the hole
/// and electron orbitals of an excited state.
pub fn write_orbitals_molden_to(
    molecule: &Molecule,
    reference: &OrbitalReference<'_>,
    title: &str,
    sets: &[MoldenOrbitals<'_>],
    path: impl AsRef<Path>,
) -> Result<PathBuf> {
    let (representation, ao_order, ao_scales) = molden_layout(molecule, reference)?;
    let path = path.as_ref().to_path_buf();
    let mut writer = create_writer(&path)?;
    write_header(&mut writer, molecule, representation, title)?;
    writeln!(writer, "[MO]")?;
    for set in sets {
        write_labelled_orbitals(
            &mut writer,
            set.label,
            set.coefficients,
            set.energies,
            set.occupations,
            if set.beta { "Beta" } else { "Alpha" },
            &ao_order,
            &ao_scales,
        )?;
    }
    writer.flush()?;
    Ok(path)
}

/// Emit orbitals only after the metric, density and available eigenpairs
/// have passed validation. A paired export reuses the same AO layout.
fn write_validated_orbitals(
    molecule: &Molecule,
    reference: &OrbitalReference<'_>,
    path: &Path,
    representation: RhfBasisRepresentation,
    ao_order: &[usize],
    ao_scales: &[f64],
) -> Result<PathBuf> {
    let path = path.to_path_buf();
    let mut writer = create_writer(&path)?;
    write_header(
        &mut writer,
        molecule,
        representation,
        "Behemoth canonical molecular orbitals",
    )?;
    write_canonical_orbitals(&mut writer, reference, ao_order, ao_scales)?;
    writer.flush()?;
    Ok(path)
}

/// The validated basis representation, the Molden AO order and the AO
/// normalization scales of a reference.
fn molden_layout(
    molecule: &Molecule,
    reference: &OrbitalReference<'_>,
) -> Result<(RhfBasisRepresentation, Vec<usize>, Vec<f64>)> {
    // Ordinary SCF adapters supply both spin operators. Reordered sets
    // without an operator, ROHF and correlated references have a density-only contract.
    if matches!(
        reference.method,
        ReferenceMethod::Rhf | ReferenceMethod::Uhf | ReferenceMethod::Rks | ReferenceMethod::Uks
    ) && (reference.alpha.fock.is_some() || reference.beta.fock.is_some())
    {
        reference.validate_canonical(1.0e-5, 1.0e-5)?;
    } else {
        reference.validate(1.0e-5)?;
    }
    let representation = reference.basis_representation.context(
        "Molden export requires an explicit Gaussian AO basis; xTB references are not supported",
    )?;
    let ao_order = molden_ao_order(molecule, representation)?;
    ensure!(
        ao_order.len() == reference.overlap.nrows(),
        "Molden AO order has {} functions but the reference has {}",
        ao_order.len(),
        reference.overlap.nrows()
    );
    let ao_scales = (0..reference.overlap.nrows())
        .map(|index| reference.overlap[(index, index)].max(0.0).sqrt())
        .collect::<Vec<_>>();
    Ok((representation, ao_order, ao_scales))
}

fn create_writer(path: &Path) -> Result<BufWriter<File>> {
    let file = File::create(path)
        .with_context(|| format!("failed to create Molden file {}", path.display()))?;
    Ok(BufWriter::new(file))
}

fn write_header(
    writer: &mut impl Write,
    molecule: &Molecule,
    representation: RhfBasisRepresentation,
    title: &str,
) -> Result<()> {
    ensure!(
        !molecule.atom.is_empty(),
        "Molden export requires at least one atom"
    );
    writeln!(writer, "[Molden Format]")?;
    writeln!(writer, "[Title]")?;
    writeln!(writer, "{title}")?;
    writeln!(writer, "[Atoms] AU")?;
    for (index, atom) in molecule.atom.iter().enumerate() {
        writeln!(
            writer,
            "{:<3} {:>5} {:>5} {:>20.12} {:>20.12} {:>20.12}",
            atom.element,
            index + 1,
            atom.nproton,
            atom.coord[0],
            atom.coord[1],
            atom.coord[2]
        )?;
    }
    writeln!(writer, "[GTO]")?;
    for (atom_index, atom) in molecule.atom.iter().enumerate() {
        ensure!(
            !atom.basis.shells.is_empty(),
            "atom {} ({}) has no Gaussian basis for Molden export",
            atom_index + 1,
            atom.element
        );
        writeln!(writer, "{} 0", atom_index + 1)?;
        for shell in &atom.basis.shells {
            write_gto_shell(writer, shell)?;
        }
        writeln!(writer)?;
    }
    match representation {
        RhfBasisRepresentation::Cartesian => {
            writeln!(writer, "[6D]")?;
            writeln!(writer, "[10F]")?;
            writeln!(writer, "[15G]")?;
        }
        RhfBasisRepresentation::Spherical => {
            writeln!(writer, "[5D]")?;
            writeln!(writer, "[7F]")?;
            writeln!(writer, "[9G]")?;
        }
    }
    Ok(())
}

fn write_gto_shell(writer: &mut impl Write, shell: &Primitive) -> Result<()> {
    ensure!(
        shell.exponents.len() == shell.coefficients.len() && !shell.exponents.is_empty(),
        "Molden GTO shell has inconsistent primitive arrays"
    );
    let symbol = match shell.orbital {
        OrbitalType::S => "s",
        OrbitalType::P => "p",
        OrbitalType::D => "d",
        OrbitalType::F => "f",
        OrbitalType::G => "g",
        OrbitalType::H | OrbitalType::I => {
            bail!("Molden export currently supports Gaussian shells only through g")
        }
        OrbitalType::Unknown(ref name) => bail!("cannot export unknown AO shell {name} to Molden"),
    };
    writeln!(writer, " {symbol} {:>4} 1.00", shell.exponents.len())?;
    for (&exponent, &coefficient) in shell.exponents.iter().zip(&shell.coefficients) {
        writeln!(writer, "  {:>22.14e}  {:>22.14e}", exponent, coefficient)?;
    }
    Ok(())
}

fn write_canonical_orbitals(
    writer: &mut impl Write,
    reference: &OrbitalReference<'_>,
    ao_order: &[usize],
    ao_scales: &[f64],
) -> Result<()> {
    writeln!(writer, "[MO]")?;
    if reference.spin_treatment == SpinTreatment::Unrestricted {
        write_spin_block(writer, reference, true, ao_order, ao_scales)?;
        write_spin_block(writer, reference, false, ao_order, ao_scales)?;
    } else {
        ensure!(
            reference.alpha.coefficients == reference.beta.coefficients,
            "restricted Molden export requires common alpha/beta orbitals"
        );
        let occupations = reference
            .alpha
            .occupations
            .iter()
            .zip(reference.beta.occupations.iter())
            .map(|(alpha, beta)| alpha + beta)
            .collect::<Vec<_>>();
        let energies = orbital_energies_or_zero(
            reference.alpha.orbital_energies,
            reference.alpha.coefficients.ncols(),
        );
        write_orbital_set(
            writer,
            reference.alpha.coefficients,
            &energies,
            &occupations,
            "Alpha",
            ao_order,
            ao_scales,
        )?;
    }
    Ok(())
}

fn write_spin_block(
    writer: &mut impl Write,
    reference: &OrbitalReference<'_>,
    alpha: bool,
    ao_order: &[usize],
    ao_scales: &[f64],
) -> Result<()> {
    let block = if alpha {
        &reference.alpha
    } else {
        &reference.beta
    };
    let energies = orbital_energies_or_zero(block.orbital_energies, block.coefficients.ncols());
    write_orbital_set(
        writer,
        block.coefficients,
        &energies,
        &block.occupations,
        if alpha { "Alpha" } else { "Beta" },
        ao_order,
        ao_scales,
    )
}

fn orbital_energies_or_zero(energies: Option<&[f64]>, count: usize) -> Vec<f64> {
    energies
        .map(|values| values.to_vec())
        .unwrap_or_else(|| vec![0.0; count])
}

fn write_orbital_set(
    writer: &mut impl Write,
    coefficients: &Array2<f64>,
    energies: &[f64],
    occupations: &[f64],
    spin: &str,
    ao_order: &[usize],
    ao_scales: &[f64],
) -> Result<()> {
    write_labelled_orbitals(writer, "A", coefficients, energies, occupations, spin, ao_order, ao_scales)
}

#[allow(clippy::too_many_arguments)]
fn write_labelled_orbitals(
    writer: &mut impl Write,
    label: &str,
    coefficients: &Array2<f64>,
    energies: &[f64],
    occupations: &[f64],
    spin: &str,
    ao_order: &[usize],
    ao_scales: &[f64],
) -> Result<()> {
    ensure!(
        coefficients.nrows() == ao_order.len()
            && coefficients.ncols() == energies.len()
            && coefficients.ncols() == occupations.len(),
        "Molden orbital arrays have inconsistent dimensions"
    );
    for orbital in 0..coefficients.ncols() {
        writeln!(writer, " Sym= {label}")?;
        writeln!(writer, " Ene= {:>20.12e}", energies[orbital])?;
        writeln!(writer, " Spin= {spin}")?;
        writeln!(writer, " Occup= {:>14.8}", occupations[orbital])?;
        for (molden_index, &internal_index) in ao_order.iter().enumerate() {
            let coefficient = coefficients[(internal_index, orbital)] * ao_scales[internal_index];
            writeln!(writer, " {:>5}  {:>22.14e}", molden_index + 1, coefficient)?;
        }
    }
    Ok(())
}

fn molden_ao_order(
    molecule: &Molecule,
    representation: RhfBasisRepresentation,
) -> Result<Vec<usize>> {
    let mut order = Vec::new();
    let mut offset = 0usize;
    for atom in &molecule.atom {
        for shell in &atom.basis.shells {
            let angular_momentum = shell
                .lshells
                .first()
                .context("empty Gaussian basis shell")?
                .iter()
                .sum::<isize>() as usize;
            let local_order = match representation {
                RhfBasisRepresentation::Cartesian => cartesian_molden_order(angular_momentum)?,
                RhfBasisRepresentation::Spherical => spherical_molden_order(angular_momentum)?,
            };
            order.extend(local_order.iter().map(|index| offset + index));
            offset += local_order.len();
        }
    }
    Ok(order)
}

fn spherical_molden_order(angular_momentum: usize) -> Result<Vec<usize>> {
    if angular_momentum > 4 {
        bail!("Molden spherical AO ordering is supported only through g")
    }
    if angular_momentum <= 1 {
        return Ok((0..2 * angular_momentum + 1).collect());
    }
    let mut order = vec![angular_momentum];
    for absolute_m in 1..=angular_momentum {
        order.push(angular_momentum + absolute_m);
        order.push(angular_momentum - absolute_m);
    }
    Ok(order)
}

fn cartesian_molden_order(angular_momentum: usize) -> Result<Vec<usize>> {
    let order = match angular_momentum {
        0 => vec![0],
        1 => vec![0, 1, 2],
        2 => vec![0, 3, 5, 1, 2, 4],
        3 => vec![0, 6, 9, 3, 1, 2, 5, 8, 7, 4],
        4 => vec![0, 10, 14, 1, 2, 6, 11, 9, 13, 3, 5, 12, 4, 7, 8],
        _ => bail!("Molden Cartesian AO ordering is supported only through g"),
    };
    Ok(order)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfOptions};
    use crate::reference::OrbitalReferenceAdapter;

    #[test]
    fn component_orders_match_the_molden_convention() {
        assert_eq!(spherical_molden_order(2).unwrap(), vec![2, 3, 1, 4, 0]);
        assert_eq!(
            cartesian_molden_order(3).unwrap(),
            vec![0, 6, 9, 3, 1, 2, 5, 8, 7, 4]
        );
    }

    /// A finite but wrong virtual eigenvalue must be rejected before the
    /// existing destination is opened or truncated.
    #[test]
    fn canonical_output_requires_consistent_eigenvalues_before_opening_a_file() {
        let mut molecule = Molecule::new(
            "\
H 0 0 0
H 0 0 0.74",
        )
        .basis("sto-3g");
        let result = restricted_hartree_fock(&mut molecule, &RhfOptions::default()).unwrap();
        let mut reference = result.to_orbital_reference(&molecule).unwrap();
        let mut energies = result.orbital_energies.clone();
        energies[1] += 0.1;
        reference.beta.orbital_energies = Some(&energies);
        let path =
            std::env::temp_dir().join(format!("behemoth_invalid_molden_{}", std::process::id()));
        std::fs::write(&path, "previous output").unwrap();
        let error = write_canonical_molden_to(&molecule, &reference, &path).unwrap_err();
        assert!(error.to_string().contains("canonical Fock residual"));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "previous output");
        std::fs::remove_file(path).unwrap();
    }

    /// A valid one-dimensional retained space in a singular two-AO
    /// metric supports canonical output. Its missing direction cannot be
    /// normalized for the full natural-orbital set. Neither old file should
    /// change upon this numerical rejection.
    #[test]
    fn paired_output_preserves_both_files_when_the_full_metric_is_singular() -> Result<()> {
        use crate::reference::{MolecularMetadata, SpinOrbitalBlock};
        use std::borrow::Cow;
        let mut molecule = Molecule::new(
            "\
H 0 0 0
H 0 0 0.74",
        )
        .basis("sto-3g");
        // The synthetic reduced space bypasses SCF, which would normally
        // populate the Cartesian AO-to-atom map before exporting orbitals.
        molecule.flatten_atom_orbital_info_for_hamiltonian();
        let representation = RhfBasisRepresentation::Cartesian;
        let overlap = ndarray::array![[1., 1.], [1., 1.]];
        let c = ndarray::array![[0.5], [0.5]];
        let density = c.dot(&c.t());
        let block = || SpinOrbitalBlock {
            coefficients: &c,
            occupations: Cow::Owned(vec![1.0]),
            orbital_energies: Some(&[-0.5]),
            density: Cow::Borrowed(&density),
            fock: None,
        };
        let reference = OrbitalReference {
            method: ReferenceMethod::Rhf,
            spin_treatment: SpinTreatment::RestrictedClosedShell,
            converged: true,
            total_energy: -1.0,
            electronic_energy: None,
            nuclear_repulsion_energy: None,
            basis_representation: Some(representation),
            overlap: &overlap,
            core_hamiltonian: None,
            alpha: block(),
            beta: block(),
            metadata: MolecularMetadata::from_ao_molecule(&molecule, representation),
        };
        molden_layout(&molecule, &reference)?;
        let stem = format!("behemoth_reduced_metric_{}", std::process::id());
        let canonical = std::env::temp_dir().join(format!("{stem}_canonical.molden"));
        let natural = std::env::temp_dir().join(format!("{stem}_natural.molden"));
        std::fs::write(&canonical, "previous canonical")?;
        std::fs::write(&natural, "previous natural")?;
        let err = write_molden_files_to(&molecule, &reference, &canonical, &natural).unwrap_err();
        assert!(err.to_string().contains("overlap eigenvalue"), "{err}");
        assert_eq!(std::fs::read_to_string(&canonical)?, "previous canonical");
        assert_eq!(std::fs::read_to_string(&natural)?, "previous natural");
        std::fs::remove_file(canonical)?;
        std::fs::remove_file(natural)?;
        Ok(())
    }

    #[test]
    fn writes_canonical_and_natural_h2_files() {
        let mut molecule = Molecule::new(
            "2
H2
H 0.0 0.0 0.0
H 0.0 0.0 0.740848
",
        )
        .basis("sto-3g");
        let result = restricted_hartree_fock(
            &mut molecule,
            &RhfOptions {
                verbosity: 0,
                ..RhfOptions::default()
            },
        )
        .unwrap();
        let reference = result.to_orbital_reference(&molecule).unwrap();
        let unique = format!("behemoth_molden_writer_{}", std::process::id());
        let canonical = std::env::temp_dir().join(format!("{unique}_canonical.molden"));
        let natural = std::env::temp_dir().join(format!("{unique}_natural.molden"));
        let paths = write_molden_files_to(&molecule, &reference, &canonical, &natural).unwrap();
        let canonical_text = std::fs::read_to_string(&paths.canonical_path).unwrap();
        let natural_text = std::fs::read_to_string(&paths.natural_path).unwrap();

        assert!(canonical_text.contains("[Molden Format]"));
        assert!(canonical_text.contains("[GTO]"));
        assert!(canonical_text.contains("[MO]"));
        assert!(canonical_text.contains("Occup=     2.00000000"));
        assert!(natural_text.contains("Behemoth natural orbitals"));
        assert!(natural_text.contains("[MO]"));
        std::fs::remove_file(canonical).unwrap();
        std::fs::remove_file(natural).unwrap();
    }

    #[test]
    fn canonical_only_file_equals_the_canonical_file_of_the_pair() {
        let mut molecule = Molecule::new(
            "2
H2
H 0.0 0.0 0.0
H 0.0 0.0 0.740848
",
        )
        .basis("sto-3g");
        let result = restricted_hartree_fock(
            &mut molecule,
            &RhfOptions {
                verbosity: 0,
                ..RhfOptions::default()
            },
        )
        .unwrap();
        let reference = result.to_orbital_reference(&molecule).unwrap();
        let unique = format!("behemoth_molden_canonical_only_{}", std::process::id());
        let canonical = std::env::temp_dir().join(format!("{unique}_canonical.molden"));
        let natural = std::env::temp_dir().join(format!("{unique}_natural.molden"));
        let single = std::env::temp_dir().join(format!("{unique}_single.molden"));
        write_molden_files_to(&molecule, &reference, &canonical, &natural).unwrap();
        let written = write_canonical_molden_to(&molecule, &reference, &single).unwrap();

        assert_eq!(written, single);
        assert_eq!(
            std::fs::read_to_string(&single).unwrap(),
            std::fs::read_to_string(&canonical).unwrap()
        );
        for path in [canonical, natural, single] {
            std::fs::remove_file(path).unwrap();
        }
    }
}
