//! Molecular point-group symmetry for labelling orbitals and excited states.
//!
//! * `operation`: symmetry operations as orthogonal 3x3 matrices about the
//!   molecular centre, and the atom permutation an operation induces.
//! * `detection`: the symmetry elements of the nuclear framework within a
//!   tolerance and the Schoenflies point group they form.
//! * `labelling`: the Mulliken frame, the operations the labels are read from
//!   and the rules (character tables of the abelian groups, Mulliken's rules
//!   for the axial and linear groups) that turn characters into irrep names.
//! * `orbital_representation`: `D_pq(R) = <psi_p | R psi_q>` of a set of
//!   orbitals, by quadrature on a molecular grid (no basis-ordering
//!   conventions involved).
//! * `excited_states`: the characters of a particle-hole state from its own
//!   amplitudes, the grouping of degenerate roots, and terms such as `2^1A1`.
//! * `molecule`: the adapter from `Molecule` and the printed notice.

pub mod detection;
pub mod excited_states;
pub mod geometry;
pub mod labelling;
pub mod molecule;
pub mod operation;
pub mod orbital_representation;

#[cfg(test)]
mod detection_tests;
#[cfg(test)]
mod excited_states_tests;
#[cfg(test)]
mod labelling_tests;
#[cfg(test)]
mod molecule_tests;
