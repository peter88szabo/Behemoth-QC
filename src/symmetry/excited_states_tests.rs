//! Characters of model particle-hole states and their terms.

use ndarray::{array, Array1, Array2};

use super::excited_states::{irrep_labels, numbered_terms, ExcitationSymmetry};
use super::labelling::{LabelRules, LabellingGroup, Parity};
use super::operation::SymmetryOperation;
use super::orbital_representation::OrbitalRepresentation;

/// C2v with operations [E, C2, sigma(xz), sigma(yz)] and four orbitals:
/// occupied a1, b1; virtual a1, b2 (diagonal representation matrices).
fn c2v_model() -> ExcitationSymmetry {
    let characters = [[1.0, 1.0, 1.0, 1.0], [1.0, -1.0, 1.0, -1.0], [1.0, 1.0, 1.0, 1.0], [1.0, -1.0, -1.0, 1.0]];
    let matrices = (0..4).map(|r| Array2::from_diag(&Array1::from_iter(characters.iter().map(|c| c[r])))).collect();
    let rules = LabelRules::Table(vec![
        ("A1", vec![1.0, 1.0, 1.0, 1.0]),
        ("A2", vec![1.0, 1.0, -1.0, -1.0]),
        ("B1", vec![1.0, -1.0, 1.0, -1.0]),
        ("B2", vec![1.0, -1.0, -1.0, 1.0]),
    ]);
    let group = LabellingGroup {
        name: "C2v".into(),
        full_group: "C2v".into(),
        center: [0.0; 3],
        frame: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        frame_note: String::new(),
        operations: vec![SymmetryOperation::identity(); 4],
        rules,
    };
    ExcitationSymmetry { group, orbitals: OrbitalRepresentation { matrices, quadrature_error: 0.0 }, occupied: 2 }
}

#[test]
fn a_state_transforms_as_the_product_of_its_hole_and_particle() {
    let model = c2v_model();
    // Pairs (i, a) in order (a1->a1, a1->b2, b1->a1, b1->b2).
    let b1_to_a1 = array![0.0, 0.0, 1.0, 0.0];
    assert_eq!(model.set_characters(&[b1_to_a1.view()], &[b1_to_a1.view()]), vec![1.0, -1.0, 1.0, -1.0], "b1 x a1 = B1");
    let b1_to_b2 = array![0.0, 0.0, 0.0, 0.7];
    assert_eq!(model.set_characters(&[b1_to_b2.view()], &[b1_to_b2.view()]), vec![1.0, 1.0, -1.0, -1.0], "b1 x b2 = A2");
    let roots = ndarray::stack![ndarray::Axis(0), b1_to_a1, b1_to_b2];
    let terms = model.terms(&[0.30, 0.35], roots.view(), roots.view(), 1);
    assert_eq!(terms, vec![Some("1^1B1".to_string()), Some("1^1A2".to_string())]);
    assert_eq!(model.orbital_labels(&[-0.5, -0.4, 0.1, 0.2]), vec![Some("a1".into()), Some("b1".into()), Some("a1".into()), Some("b2".into())]);
}

#[test]
fn the_ground_state_counts_first_among_totally_symmetric_singlets() {
    let rules = LabelRules::Table(vec![("A1", vec![1.0, 1.0]), ("B1", vec![1.0, -1.0])]);
    let characters = [vec![1.0, 1.0], vec![1.0, -1.0], vec![1.0, 1.0]];
    let energies = [0.2, 0.3, 0.4];
    let labels = irrep_labels(&rules, &energies, |set: &[usize]| characters[set[0]].clone());
    let singlets = numbered_terms(&labels, &energies, 1, Some("A1"));
    assert_eq!(singlets, vec![Some("2^1A1".into()), Some("1^1B1".into()), Some("3^1A1".into())]);
    let triplets = numbered_terms(&labels, &energies, 3, None);
    assert_eq!(triplets[0].as_deref(), Some("1^3A1"));
}

/// An E pair of C3v [E, C3, sigma_v] in an arbitrary basis of the pair,
/// neither orthogonal nor symmetry adapted: Gamma(R) = G M(R) for the
/// irreducible matrices M(R) and a non-diagonal Gram matrix G.
#[test]
fn degenerate_pairs_are_labelled_together_whatever_their_basis() {
    let rules = LabelRules::Axial { order: 3, subscript: true, parity: Parity::None };
    let rotation = |t: f64| array![[t.cos(), -t.sin()], [t.sin(), t.cos()]];
    let gram = array![[1.3, 0.4], [0.4, 0.8]];
    let mirror = array![[1.0, 0.0], [0.0, -1.0]];
    let basis = rotation(0.37);
    let representations = [Array2::eye(2), rotation(2.0 * std::f64::consts::PI / 3.0), mirror];
    let set_characters = |set: &[usize]| -> Vec<f64> {
        if set.len() == 1 {
            // A single member: its diagonal element, not an irrep character.
            return representations.iter().map(|m| basis.t().dot(m).dot(&basis)[(set[0], set[0])]).collect();
        }
        representations
            .iter()
            .map(|m| super::excited_states::trace_over_set(&gram, &gram.dot(&basis.t().dot(m).dot(&basis))))
            .collect()
    };
    let energies = [0.25, 0.25 + 1.0e-7];
    let labels = irrep_labels(&rules, &energies, set_characters);
    assert_eq!(labels, vec![Some("E".into()), Some("E".into())]);
    let terms = numbered_terms(&labels, &energies, 1, Some("A1"));
    assert_eq!(terms, vec![Some("1^1E".into()), Some("1^1E".into())]);
}

/// A Pi_u pair of a linear molecule (pi_x, pi_y): each member alone looks
/// nearly totally symmetric under C10 (cos 36 deg = 0.81), so the pair must
/// be labelled Pi_u, not Sigma_u+ and Sigma_u-.
#[test]
fn a_pi_pair_is_labelled_pi_not_two_sigmas() {
    let rules = LabelRules::Linear { inversion: true };
    let angle = 2.0 * std::f64::consts::PI / 10.0;
    let representations = [
        Array2::eye(2),
        array![[angle.cos(), -angle.sin()], [angle.sin(), angle.cos()]],
        array![[1.0, 0.0], [0.0, -1.0]],
        -Array2::<f64>::eye(2),
    ];
    let set_characters = |set: &[usize]| -> Vec<f64> {
        representations.iter().map(|m| set.iter().map(|&k| m[(k, k)]).sum()).collect()
    };
    let energies = [0.40, 0.40];
    assert_eq!(irrep_labels(&rules, &energies, set_characters), vec![Some("Pi_u".into()), Some("Pi_u".into())]);
}

#[test]
fn an_unmatched_root_stays_unlabelled() {
    let rules = LabelRules::Table(vec![("A", vec![1.0, 1.0]), ("B", vec![1.0, -1.0])]);
    let characters = [vec![1.0, 0.1], vec![1.0, -1.0]];
    let labels = irrep_labels(&rules, &[0.1, 0.2], |set: &[usize]| characters[set[0]].clone());
    assert_eq!(labels, vec![None, Some("B".into())]);
}
