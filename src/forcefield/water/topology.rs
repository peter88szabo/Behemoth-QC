//! Explicit water membership: which three atoms of the full geometry form each
//! SPC/Fw molecule. Built once and validated; never inferred per step.

use std::fmt;

use crate::molecule::Molecule;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WaterTopologyError {
    IndexOutOfRange { water: usize, index: usize, natoms: usize },
    RepeatedIndex { water: usize },
    WrongElement { water: usize, index: usize, expected: &'static str, found: String },
    SharedAtom { index: usize, first_water: usize, second_water: usize },
}

impl fmt::Display for WaterTopologyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IndexOutOfRange { water, index, natoms } => write!(
                f,
                "water {water} refers to atom {index} but the geometry has {natoms} atoms"
            ),
            Self::RepeatedIndex { water } => write!(f, "water {water} lists the same atom twice"),
            Self::WrongElement { water, index, expected, found } => write!(
                f,
                "water {water}: atom {index} must be {expected} but is {found}"
            ),
            Self::SharedAtom { index, first_water, second_water } => write!(
                f,
                "atom {index} belongs to both water {first_water} and water {second_water}"
            ),
        }
    }
}

impl std::error::Error for WaterTopologyError {}

/// Each entry is `[oxygen, hydrogen, hydrogen]` as zero-based atom indices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WaterTopology {
    waters: Vec<[usize; 3]>,
}

impl WaterTopology {
    /// Validates that every water has distinct atoms of the right elements
    /// inside the geometry and that no atom belongs to two waters.
    pub fn new(waters: Vec<[usize; 3]>, elements: &[String]) -> Result<Self, WaterTopologyError> {
        let natoms = elements.len();
        let mut owner = vec![None; natoms];
        for (water, atoms) in waters.iter().enumerate() {
            for &index in atoms {
                if index >= natoms {
                    return Err(WaterTopologyError::IndexOutOfRange { water, index, natoms });
                }
            }
            if atoms[0] == atoms[1] || atoms[0] == atoms[2] || atoms[1] == atoms[2] {
                return Err(WaterTopologyError::RepeatedIndex { water });
            }
            for (slot, expected) in [(0, "O"), (1, "H"), (2, "H")] {
                let index = atoms[slot];
                if !elements[index].eq_ignore_ascii_case(expected) {
                    return Err(WaterTopologyError::WrongElement {
                        water,
                        index,
                        expected,
                        found: elements[index].clone(),
                    });
                }
            }
            for &index in atoms {
                if let Some(first_water) = owner[index] {
                    return Err(WaterTopologyError::SharedAtom {
                        index,
                        first_water,
                        second_water: water,
                    });
                }
                owner[index] = Some(water);
            }
        }
        Ok(Self { waters })
    }

    /// Reads consecutive `O H H` triples starting at `first_atom`, the layout
    /// the solvent builder writes. Any other arrangement must be given
    /// explicitly through [`WaterTopology::new`].
    pub fn consecutive(first_atom: usize, count: usize, elements: &[String]) -> Result<Self, WaterTopologyError> {
        let waters = (0..count)
            .map(|w| {
                let o = first_atom + 3 * w;
                [o, o + 1, o + 2]
            })
            .collect();
        Self::new(waters, elements)
    }

    pub fn from_molecule(molecule: &Molecule, waters: Vec<[usize; 3]>) -> Result<Self, WaterTopologyError> {
        let elements: Vec<String> = molecule.atom.iter().map(|a| a.element.clone()).collect();
        Self::new(waters, &elements)
    }

    pub fn waters(&self) -> &[[usize; 3]] {
        &self.waters
    }

    pub fn count(&self) -> usize {
        self.waters.len()
    }

    /// Every atom that belongs to some water, in ascending order.
    pub fn atoms(&self) -> Vec<usize> {
        let mut all: Vec<usize> = self.waters.iter().flatten().copied().collect();
        all.sort_unstable();
        all
    }
}
