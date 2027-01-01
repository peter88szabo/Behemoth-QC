//! The point group of a `Molecule`, and the notice printed with labelled
//! excited states.

use ndarray::{Array2, ArrayView2};

use super::detection::{detect_point_group, Framework, GroupKind, PointGroup};
use super::excited_states::ExcitationSymmetry;
use super::labelling::{labelling_group, LabellingGroup};
use super::orbital_representation::orbital_representation;
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;

/// Atoms are matched within this distance (bohr), about 0.001 Angstrom:
/// geometries symmetrized to printing precision pass; a genuine distortion
/// of a hundredth of an Angstrom does not.
pub const DEFAULT_TOLERANCE: f64 = 2.0e-3;

/// The nuclear framework: atoms are equivalent if they share the element,
/// ghost status, number of basis functions and ECP presence.
pub fn framework_of(molecule: &Molecule) -> Framework {
    let mut keys: Vec<(u8, bool, usize, bool)> = Vec::new();
    let kinds: Vec<usize> = molecule
        .atom
        .iter()
        .map(|atom| {
            let key = (atom.nproton, atom.ghost, atom.nao, atom.ecp.is_some());
            keys.iter().position(|k| *k == key).unwrap_or_else(|| {
                keys.push(key);
                keys.len() - 1
            })
        })
        .collect();
    let positions: Vec<[f64; 3]> = molecule.atom.iter().map(|a| a.coord).collect();
    let weights: Vec<f64> = molecule.atom.iter().map(|a| f64::from(a.nproton) + 1.0).collect();
    Framework::new(&kinds, &positions, &weights)
}

/// The detected group and the group the labels refer to.
#[derive(Clone, Debug)]
pub struct MoleculeSymmetry {
    pub point_group: PointGroup,
    pub labelling: LabellingGroup,
}

pub fn molecule_symmetry(molecule: &Molecule, tolerance: f64) -> MoleculeSymmetry {
    let framework = framework_of(molecule);
    let point_group = detect_point_group(&framework, tolerance);
    let labelling = labelling_group(&framework, &point_group);
    MoleculeSymmetry { point_group, labelling }
}

impl MoleculeSymmetry {
    /// `true` unless the group is C1 (where every label would be A).
    pub fn labels_states(&self) -> bool {
        self.point_group.kind != GroupKind::C1
    }

    /// The lines announcing the group and the frame.
    pub fn notice(&self) -> Vec<String> {
        let group = &self.point_group;
        if !self.labels_states() {
            return vec![format!("  Symmetry: no point-group symmetry within {:.1e} bohr (C1); excited states are not labelled.", group.tolerance)];
        }
        let labelling = &self.labelling;
        let axis = |v: [f64; 3]| format!("({:+.4}, {:+.4}, {:+.4})", v[0], v[1], v[2]);
        let mut lines = vec![format!(
            "  Symmetry: point group {} detected (atoms matched within {:.1e} bohr; tolerance {:.1e} bohr).",
            labelling.full_group, group.max_deviation, group.tolerance
        )];
        let target = if labelling.name == labelling.full_group { format!("in {}", labelling.name) } else { format!("in the subgroup {}", labelling.name) };
        lines.push(format!("    Excited states and orbitals are labelled {target} from their own amplitudes; frame: {}.", labelling.frame_note));
        lines.push(format!(
            "    Frame axes in input coordinates: x = {}, y = {}, z = {}.",
            axis(labelling.frame[0]),
            axis(labelling.frame[1]),
            axis(labelling.frame[2])
        ));
        lines
    }
}

/// Detects the point group of `molecule`, prints the notice and, unless the
/// group is C1, returns what labels particle-hole states over `coefficients`
/// (AO x orbital, the `occupied` ones first), with a line of orbital irreps
/// (`orbital_energies` in the same order). A failure is printed, not raised:
/// labels never stop a calculation.
pub fn excitation_symmetry(
    molecule: &Molecule,
    representation: RhfBasisRepresentation,
    coefficients: ArrayView2<f64>,
    occupied: usize,
    orbital_energies: &[f64],
) -> Option<ExcitationSymmetry> {
    let symmetry = molecule_symmetry(molecule, DEFAULT_TOLERANCE);
    println!();
    for line in symmetry.notice() {
        println!("{line}");
    }
    if !symmetry.labels_states() {
        return None;
    }
    let orbitals = match orbital_representation(molecule, representation, coefficients, &symmetry.labelling) {
        Ok(orbitals) => orbitals,
        Err(error) => {
            println!("    note: no symmetry labels: the orbital representation failed: {error:#}");
            return None;
        }
    };
    let excitation = ExcitationSymmetry { group: symmetry.labelling, orbitals, occupied };
    let labels = excitation.orbital_labels(orbital_energies);
    let shown = |range: std::ops::Range<usize>| labels[range].iter().map(|l| l.as_deref().unwrap_or("?")).collect::<Vec<_>>().join(" ");
    let virtual_end = labels.len().min(occupied + 12);
    println!(
        "    Orbital irreps (quadrature error {:.1e}): occupied {} | lowest virtual {}",
        excitation.orbitals.quadrature_error,
        shown(0..occupied),
        shown(occupied..virtual_end)
    );
    Some(excitation)
}

/// One spectrum to label: `vectors` has one row per configuration and one
/// column per root (X, or X + Y), `energies` the roots' energies.
pub struct ConfigurationSpectrum<'a> {
    pub vectors: ArrayView2<'a, f64>,
    pub energies: &'a [f64],
    pub multiplicity: u32,
}

/// Terms of the roots of each spectrum, given over explicit configurations
/// `(occupied, virtual)` of the canonical orbitals `coefficients` (AO x all
/// orbitals, energies `orbital_energies`). The point group is detected and
/// announced once (`excitation_symmetry`); every term is `None` without
/// symmetry.
pub fn configuration_terms(
    molecule: &Molecule,
    representation: RhfBasisRepresentation,
    coefficients: ArrayView2<f64>,
    orbital_energies: &[f64],
    configurations: &[(usize, usize)],
    spectra: &[ConfigurationSpectrum<'_>],
) -> Vec<Vec<Option<String>>> {
    let unlabelled = || spectra.iter().map(|s| vec![None; s.energies.len()]).collect::<Vec<_>>();
    let mut holes: Vec<usize> = configurations.iter().map(|c| c.0).collect();
    let mut particles: Vec<usize> = configurations.iter().map(|c| c.1).collect();
    holes.sort_unstable();
    holes.dedup();
    particles.sort_unstable();
    particles.dedup();
    if holes.is_empty() || particles.is_empty() || spectra.iter().any(|s| s.vectors.nrows() != configurations.len() || s.vectors.ncols() < s.energies.len()) {
        return unlabelled();
    }
    let orbitals: Vec<usize> = holes.iter().chain(&particles).copied().collect();
    let subset = Array2::from_shape_fn((coefficients.nrows(), orbitals.len()), |(m, p)| coefficients[(m, orbitals[p])]);
    let subset_energies: Vec<f64> = orbitals.iter().map(|&p| orbital_energies[p]).collect();
    let Some(symmetry) = excitation_symmetry(molecule, representation, subset.view(), holes.len(), &subset_energies) else {
        return unlabelled();
    };
    let virtuals = particles.len();
    let pairs: Vec<usize> = configurations
        .iter()
        .map(|&(i, a)| holes.binary_search(&i).expect("hole") * virtuals + particles.binary_search(&a).expect("particle"))
        .collect();
    spectra
        .iter()
        .map(|spectrum| {
            let mut amplitudes = Array2::<f64>::zeros((spectrum.energies.len(), holes.len() * virtuals));
            for (row, &pair) in pairs.iter().enumerate() {
                for root in 0..spectrum.energies.len() {
                    amplitudes[(root, pair)] = spectrum.vectors[(row, root)];
                }
            }
            symmetry.terms(spectrum.energies, amplitudes.view(), amplitudes.view(), spectrum.multiplicity)
        })
        .collect()
}
