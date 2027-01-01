//! Labels of real orbitals and TDHF states (cc-pVDZ RHF).

use super::molecule::{configuration_terms, excitation_symmetry, molecule_symmetry, ConfigurationSpectrum, DEFAULT_TOLERANCE};
use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfOptions, RhfResult};
use crate::hamiltonian::tddft::{tdhf_from_rhf, ExactResponseOptions, ExactSpinChannel};
use crate::molecule::Molecule;

const WATER: &str = "3

O 0.000000 0.000000 0.117300
H 0.000000 0.757200 -0.469200
H 0.000000 -0.757200 -0.469200
";
const DINITROGEN: &str = "2

N 0.0 0.0 0.0
N 0.0 0.0 1.0977
";
const AMMONIA: &str = "4

N 0.0 0.0 0.1162
H 0.0 0.9397 -0.2712
H 0.8138 -0.4699 -0.2712
H -0.8138 -0.4699 -0.2712
";

fn rhf(xyz: &str) -> (Molecule, RhfResult) {
    let mut molecule = Molecule::new(xyz).charge(0).multi(1).basis("cc-pvdz");
    let options = RhfOptions { verbosity: 0, basis_representation: RhfBasisRepresentation::Spherical, ..RhfOptions::default() };
    let result = molecule.hartree_fock_closed_shell(&options).expect("RHF");
    (molecule, result)
}

fn occupied_labels(xyz: &str) -> (String, Vec<String>) {
    let (molecule, result) = rhf(xyz);
    let group = molecule_symmetry(&molecule, DEFAULT_TOLERANCE).labelling.name;
    let symmetry = excitation_symmetry(&molecule, result.basis_representation, result.molecular_orbitals.view(), result.occupied_orbitals, &result.orbital_energies)
        .expect("symmetry");
    // Economy grid: about 1e-4 (ammonia 1.2e-4); characters must be accurate
    // well below the one-dimensional tolerance 0.05 of the labels.
    assert!(symmetry.orbitals.quadrature_error < 1.0e-3, "quadrature error {}", symmetry.orbitals.quadrature_error);
    let labels = symmetry.orbital_labels(&result.orbital_energies);
    (group, labels[..result.occupied_orbitals].iter().map(|l| l.clone().unwrap_or_else(|| "?".into())).collect())
}

#[test]
fn occupied_orbitals_carry_their_mulliken_irreps() {
    assert_eq!(occupied_labels(WATER), ("C2v".into(), ["a1", "a1", "b2", "a1", "b1"].map(String::from).to_vec()));
    assert_eq!(occupied_labels(AMMONIA), ("C3v".into(), ["a1", "a1", "e", "e", "a1"].map(String::from).to_vec()));
    // RHF order: 1pi_u above 3sigma_g (the Koopmans ordering of N2).
    let n2 = ["sigma_g+", "sigma_u+", "sigma_g+", "sigma_u+", "sigma_g+", "pi_u", "pi_u"].map(String::from).to_vec();
    assert_eq!(occupied_labels(DINITROGEN), ("D∞h".into(), n2));
}

/// The lowest TDHF singlets: water's b1 -> a1 state is 1B1. In N2 TDHF puts
/// the pi -> pi* singlets below the sigma_g -> pi_g state (8.57 eV 1Sigma_u-,
/// 9.15 eV 1Delta_u, 10.01 eV 1Pi_g in cc-pVDZ); degenerate pairs share one
/// term. Root 6 (16.09 eV, sigma_u -> pi_g) is one member of a 1Pi_u pair
/// whose partner is not computed: it stays unlabelled.
#[test]
fn tdhf_singlets_get_their_terms() {
    let terms = |xyz: &str, roots: usize| {
        let (mut molecule, result) = rhf(xyz);
        let options = ExactResponseOptions { spin_channel: ExactSpinChannel::Singlet, number_of_roots: Some(roots), ..ExactResponseOptions::default() };
        let response = tdhf_from_rhf(&mut molecule, &result, options).expect("TDHF");
        let configurations: Vec<(usize, usize)> = response.configurations.iter().map(|c| (c.occupied, c.virtual_orbital)).collect();
        let spectrum = ConfigurationSpectrum { vectors: response.transition_vectors.view(), energies: &response.excitation_energies, multiplicity: 1 };
        let terms = configuration_terms(&molecule, result.basis_representation, result.molecular_orbitals.view(), &result.orbital_energies, &configurations, &[spectrum]).remove(0);
        for (root, (energy, term)) in response.excitation_energies.iter().zip(&terms).enumerate() {
            let dominant = response.transition_vectors.column(root).iter().enumerate().max_by(|a, b| a.1.abs().total_cmp(&b.1.abs())).map(|(k, _)| configurations[k]);
            println!("  root {}: {:.4} eV {:?} dominant {:?}", root + 1, energy * 27.211386245988, term, dominant);
        }
        terms
    };
    assert_eq!(terms(WATER, 4)[0].as_deref(), Some("1^1B1"));
    let n2: Vec<Option<&str>> = ["1^1Sigma_u-", "1^1Delta_u", "1^1Delta_u", "1^1Pi_g", "1^1Pi_g"].map(Some).into_iter().chain([None]).collect();
    assert_eq!(terms(DINITROGEN, 6).iter().map(|t| t.as_deref()).collect::<Vec<_>>(), n2);
}
