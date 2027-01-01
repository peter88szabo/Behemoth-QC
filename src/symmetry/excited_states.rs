//! Symmetry of particle-hole states from their own amplitudes.
//!
//! A state `|n> = sum_ia T_ia a_a^+ a_i |0>` goes under `R` to
//! `R T = D_occ(R) T D_vir(R)^T` (`D` the orbital representation,
//! `super::orbital_representation`). For a set of roots with right vectors
//! `T_k` (X + Y, or X) and left vectors `L_k` (X - Y, biorthonormal to the
//! right ones; or the right vectors themselves when only those are known)
//! the representation is `Gamma(R) = G^-1 <L | R T>` with `G = <L | T>`,
//! and its trace is the set's character, whatever basis of the set the
//! solver returned. Labels are therefore unaffected by how degenerate
//! orbitals or degenerate roots happen to be mixed (pi_x/pi_y, e components),
//! which defeats labels read from a dominant orbital pair.
//!
//! Terms: each root is first tried as a one-dimensional irrep; a root that
//! is none is grouped with the next root if the two are degenerate (within
//! `DEGENERACY` hartree) and their set's characters form a two-dimensional
//! irrep. Roots are numbered per irrep in energy order, the totally
//! symmetric singlet counting the closed-shell ground state as 1 (QUEST and
//! Mulliken usage: the first excited A1 singlet is 2^1A1).

use std::collections::HashMap;

use ndarray::{s, Array2, ArrayView1, ArrayView2};

use super::labelling::{LabelRules, LabellingGroup};
use super::orbital_representation::OrbitalRepresentation;

/// Energies (hartree) closer than this count as degenerate.
pub const DEGENERACY: f64 = 1.0e-4;

/// The group, the orbital representation of the particle-hole orbitals
/// (occupied first) and the number of occupied ones.
#[derive(Clone, Debug)]
pub struct ExcitationSymmetry {
    pub group: LabellingGroup,
    pub orbitals: OrbitalRepresentation,
    pub occupied: usize,
}

/// `D_occ T D_vir^T` for a particle-hole matrix `T` (occupied x virtual).
pub fn transformed(occupied_block: ArrayView2<f64>, virtual_block: ArrayView2<f64>, amplitudes: ArrayView2<f64>) -> Array2<f64> {
    occupied_block.dot(&amplitudes).dot(&virtual_block.t())
}

/// `tr(G^-1 Gamma)` for a set of one or two items (`G` and `Gamma` of that size).
pub fn trace_over_set(gram: &Array2<f64>, gamma: &Array2<f64>) -> f64 {
    match gram.nrows() {
        1 => gamma[(0, 0)] / gram[(0, 0)],
        2 => {
            let det = gram[(0, 0)] * gram[(1, 1)] - gram[(0, 1)] * gram[(1, 0)];
            let inverse = [[gram[(1, 1)] / det, -gram[(0, 1)] / det], [-gram[(1, 0)] / det, gram[(0, 0)] / det]];
            (0..2).map(|i| (0..2).map(|k| inverse[i][k] * gamma[(k, i)]).sum::<f64>()).sum()
        }
        n => panic!("sets of {n} items are not labelled"),
    }
}

/// The irrep of each item (root or orbital) in energy order; `characters`
/// gives the characters of a set of item indices (one item, or a
/// degenerate pair). Degenerate pairs share a label.
pub fn irrep_labels(rules: &LabelRules, energies: &[f64], characters: impl Fn(&[usize]) -> Vec<f64>) -> Vec<Option<String>> {
    let mut labels = vec![None; energies.len()];
    let mut k = 0;
    while k < energies.len() {
        if let Some(label) = rules.label(&characters(&[k]), 1) {
            labels[k] = Some(label);
            k += 1;
            continue;
        }
        if k + 1 < energies.len() && (energies[k + 1] - energies[k]).abs() < DEGENERACY {
            if let Some(label) = rules.label(&characters(&[k, k + 1]), 2) {
                labels[k] = Some(label.clone());
                labels[k + 1] = Some(label);
                k += 2;
                continue;
            }
        }
        k += 1;
    }
    labels
}

/// Terms `n^{2S+1}X` from the irreps of roots in energy order (degenerate
/// partners, consecutive equal two-dimensional labels at one energy, share
/// one term). `ground` is the totally symmetric irrep when the reference is
/// a closed-shell state of the same multiplicity (counted as its first state).
pub fn numbered_terms(labels: &[Option<String>], energies: &[f64], multiplicity: u32, ground: Option<&str>) -> Vec<Option<String>> {
    let mut counts: HashMap<String, usize> = HashMap::new();
    if let Some(irrep) = ground {
        counts.insert(irrep.to_string(), 1);
    }
    let mut terms: Vec<Option<String>> = vec![None; labels.len()];
    let mut k = 0;
    while k < labels.len() {
        let Some(label) = &labels[k] else {
            k += 1;
            continue;
        };
        let count = counts.entry(label.clone()).or_insert(0);
        *count += 1;
        let term = format!("{count}^{multiplicity}{label}");
        terms[k] = Some(term.clone());
        let two_dimensional = label.starts_with('E') || ["Pi", "Delta", "Phi", "Gamma"].iter().any(|p| label.starts_with(p));
        if two_dimensional && k + 1 < labels.len() && labels[k + 1].as_ref() == Some(label) && (energies[k + 1] - energies[k]).abs() < DEGENERACY {
            terms[k + 1] = Some(term);
            k += 1;
        }
        k += 1;
    }
    terms
}

impl ExcitationSymmetry {
    pub fn virtuals(&self) -> usize {
        self.orbitals.matrices[0].nrows() - self.occupied
    }

    /// The characters of a set of roots: `left[k]` and `right[k]` are the
    /// left (X - Y; or the right vector again) and right (X + Y, or X)
    /// vectors of its members in pair order `i * virtuals + a`.
    pub fn set_characters(&self, left: &[ArrayView1<f64>], right: &[ArrayView1<f64>]) -> Vec<f64> {
        let (o, v) = (self.occupied, self.virtuals());
        let n = right.len();
        let shape = |x: &ArrayView1<f64>| x.to_shape((o, v)).expect("pair layout").to_owned();
        let left: Vec<Array2<f64>> = left.iter().map(shape).collect();
        let right: Vec<Array2<f64>> = right.iter().map(shape).collect();
        let gram = Array2::from_shape_fn((n, n), |(k, l)| (&left[k] * &right[l]).sum());
        self.orbitals
            .matrices
            .iter()
            .map(|d| {
                let images: Vec<Array2<f64>> = right.iter().map(|t| transformed(d.slice(s![..o, ..o]), d.slice(s![o.., o..]), t.view())).collect();
                let gamma = Array2::from_shape_fn((n, n), |(k, l)| (&left[k] * &images[l]).sum());
                trace_over_set(&gram, &gamma)
            })
            .collect()
    }

    /// Terms of singlet (`multiplicity` 1) or triplet roots of a
    /// closed-shell reference: rows of `left` and `right` are the roots'
    /// vectors (see `set_characters`), `energies` theirs.
    pub fn terms(&self, energies: &[f64], left: ArrayView2<f64>, right: ArrayView2<f64>, multiplicity: u32) -> Vec<Option<String>> {
        let characters = |set: &[usize]| {
            let l: Vec<ArrayView1<f64>> = set.iter().map(|&k| left.row(k)).collect();
            let r: Vec<ArrayView1<f64>> = set.iter().map(|&k| right.row(k)).collect();
            self.set_characters(&l, &r)
        };
        let labels = irrep_labels(&self.group.rules, energies, characters);
        let ground = self.group.rules.totally_symmetric();
        numbered_terms(&labels, energies, multiplicity, (multiplicity == 1).then_some(ground.as_str()))
    }

    /// Lower-case irreps of the particle-hole orbitals (occupied first).
    pub fn orbital_labels(&self, energies: &[f64]) -> Vec<Option<String>> {
        let identity = &self.orbitals.matrices[0];
        let characters = |set: &[usize]| {
            let block = |d: &Array2<f64>| Array2::from_shape_fn((set.len(), set.len()), |(k, l)| d[(set[k], set[l])]);
            let gram = block(identity);
            self.orbitals.matrices.iter().map(|d| trace_over_set(&gram, &block(d))).collect()
        };
        irrep_labels(&self.group.rules, energies, characters).into_iter().map(|l| l.map(|s| s.to_lowercase())).collect()
    }
}
