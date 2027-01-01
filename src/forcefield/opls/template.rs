//! A solvent template: what one molecule is made of, and every interaction
//! term that follows from it.
//!
//! A template is declared as *atom types plus connectivity plus a reference
//! geometry*, which is all OPLS needs. Angles, torsions, improper (planarity)
//! terms, the 1-2/1-3 exclusions and the scaled 1-4 pairs are then derived
//! from the bond graph, and every bonded parameter is resolved once, at build
//! time, by atom class. A template whose connectivity needs a parameter this
//! implementation does not have fails to build rather than silently dropping
//! the term.
//!
//! Everything a template stores is in atomic units; the published kcal/mol and
//! Angstrom values are converted exactly once, here.

use std::collections::BTreeSet;

use anyhow::{bail, Context, Result};

use super::bonded::{self, AROMATIC_IMPROPER, SP2_CARBON_IMPROPER};
use super::parameters::{atom_type, AtomClass, AtomType};

const KCAL_PER_MOL_TO_HARTREE: f64 = 1.0 / 627.509_474_063_1;
const ANGSTROM_TO_BOHR: f64 = 1.0 / 0.529_177_210_903;
/// OPLS scales both Coulomb and Lennard-Jones by this factor for 1-4 pairs
/// (paper Eq. 1, `f_ij = 0.5`).
pub const SCALE_14: f64 = 0.5;

/// `E = k (r - r0)^2`, Hartree and bohr.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BondTerm {
    pub i: usize,
    pub j: usize,
    pub k: f64,
    pub r0: f64,
}

/// `E = k (theta - theta0)^2`, Hartree and radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AngleTerm {
    pub i: usize,
    pub j: usize,
    pub k: usize,
    pub k_theta: f64,
    pub theta0: f64,
}

/// `E = V1/2 [1+cos p] + V2/2 [1-cos 2p] + V3/2 [1+cos 3p]`, Hartree.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TorsionTerm {
    pub atoms: [usize; 4],
    pub v1: f64,
    pub v2: f64,
    pub v3: f64,
}

/// `E = (V2/2) [1 - cos 2p]`, Hartree; keeps an sp2 centre planar.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImproperTerm {
    pub atoms: [usize; 4],
    pub v2: f64,
}

/// One site of the molecule, with its nonbonded parameters in atomic units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Site {
    pub element: &'static str,
    pub opls_type: u16,
    pub class: AtomClass,
    pub charge: f64,
    pub sigma: f64,
    pub epsilon: f64,
}

#[derive(Clone, Debug)]
pub struct SolventTemplate {
    pub name: String,
    pub sites: Vec<Site>,
    pub bonds: Vec<BondTerm>,
    pub angles: Vec<AngleTerm>,
    pub torsions: Vec<TorsionTerm>,
    pub impropers: Vec<ImproperTerm>,
    /// Intramolecular pairs exactly three bonds apart, scaled by [`SCALE_14`].
    pub pairs_14: Vec<(usize, usize)>,
    /// Intramolecular pairs four or more bonds apart, at full strength.
    pub pairs_far: Vec<(usize, usize)>,
    /// Reference geometry in bohr, in site order; used to place molecules.
    pub geometry: Vec<[f64; 3]>,
    /// Parameter-set identity and where each part of it came from.
    pub provenance: String,
}

impl SolventTemplate {
    pub fn natoms(&self) -> usize {
        self.sites.len()
    }

    /// Net charge; a neutral solvent must sum to zero.
    pub fn net_charge(&self) -> f64 {
        self.sites.iter().map(|s| s.charge).sum()
    }

    /// Builds a template from OPLS type numbers, a bond list of site index
    /// pairs, and a reference geometry in Angstrom.
    pub fn build(
        name: &str,
        type_numbers: &[u16],
        bonds: &[(usize, usize)],
        geometry_angstrom: &[[f64; 3]],
        provenance: &str,
    ) -> Result<Self> {
        let n = type_numbers.len();
        if geometry_angstrom.len() != n {
            bail!("{name}: {n} atom types but {} reference positions", geometry_angstrom.len());
        }
        let types: Vec<&'static AtomType> = type_numbers
            .iter()
            .map(|&number| atom_type(number).with_context(|| format!("in solvent template `{name}`")))
            .collect::<Result<_>>()?;
        let sites: Vec<Site> = types
            .iter()
            .map(|t| {
                let (sigma, epsilon) = t.lennard_jones();
                Site {
                    element: t.element,
                    opls_type: t.number,
                    class: t.class,
                    charge: t.charge,
                    sigma,
                    epsilon,
                }
            })
            .collect();

        let mut adjacency = vec![BTreeSet::new(); n];
        for &(i, j) in bonds {
            if i >= n || j >= n {
                bail!("{name}: bond ({i},{j}) is outside the {n} sites");
            }
            if i == j {
                bail!("{name}: bond ({i},{j}) joins an atom to itself");
            }
            adjacency[i].insert(j);
            adjacency[j].insert(i);
        }

        let class = |i: usize| sites[i].class;
        let missing = |what: &str, atoms: &[usize]| {
            let spec: Vec<String> = atoms
                .iter()
                .map(|&a| format!("{}({})", sites[a].element, sites[a].opls_type))
                .collect();
            anyhow::anyhow!("{name}: no OPLS-AA {what} parameters for {}", spec.join("-"))
        };

        let mut bond_terms = Vec::new();
        for &(i, j) in bonds {
            let p = bonded::bond(class(i), class(j)).ok_or_else(|| missing("bond", &[i, j]))?;
            bond_terms.push(BondTerm {
                i,
                j,
                k: p.k_kcal_per_angstrom2 * KCAL_PER_MOL_TO_HARTREE / (ANGSTROM_TO_BOHR * ANGSTROM_TO_BOHR),
                r0: p.r0_angstrom * ANGSTROM_TO_BOHR,
            });
        }

        // Angles: every pair of neighbours of every centre.
        let mut angle_terms = Vec::new();
        for j in 0..n {
            let neighbours: Vec<usize> = adjacency[j].iter().copied().collect();
            for a in 0..neighbours.len() {
                for b in (a + 1)..neighbours.len() {
                    let (i, k) = (neighbours[a], neighbours[b]);
                    let p = bonded::angle(class(i), class(j), class(k))
                        .ok_or_else(|| missing("angle", &[i, j, k]))?;
                    angle_terms.push(AngleTerm {
                        i,
                        j,
                        k,
                        k_theta: p.k_kcal_per_rad2 * KCAL_PER_MOL_TO_HARTREE,
                        theta0: p.theta0_degrees.to_radians(),
                    });
                }
            }
        }

        // Proper torsions: one per bonded pair (j,k), over all i-j and k-l.
        let mut torsion_terms = Vec::new();
        for &(j, k) in bonds {
            for &i in &adjacency[j] {
                if i == k {
                    continue;
                }
                for &l in &adjacency[k] {
                    if l == j || l == i {
                        continue;
                    }
                    let p = bonded::torsion(class(i), class(j), class(k), class(l))
                        .ok_or_else(|| missing("torsion", &[i, j, k, l]))?;
                    if p.v1_kcal == 0.0 && p.v2_kcal == 0.0 && p.v3_kcal == 0.0 {
                        continue;
                    }
                    torsion_terms.push(TorsionTerm {
                        atoms: [i, j, k, l],
                        v1: p.v1_kcal * KCAL_PER_MOL_TO_HARTREE,
                        v2: p.v2_kcal * KCAL_PER_MOL_TO_HARTREE,
                        v3: p.v3_kcal * KCAL_PER_MOL_TO_HARTREE,
                    });
                }
            }
        }

        // Impropers: any sp2 centre with exactly three substituents. The
        // functional form depends only on cos(2 phi), which vanishes for every
        // ordering when the four atoms are coplanar, so the neighbour order
        // does not matter as long as it is fixed.
        let mut improper_terms = Vec::new();
        for c in 0..n {
            let v2 = match class(c) {
                AtomClass::C2 | AtomClass::Cc => SP2_CARBON_IMPROPER.v2_kcal,
                AtomClass::Ca => AROMATIC_IMPROPER.v2_kcal,
                _ => continue,
            };
            let neighbours: Vec<usize> = adjacency[c].iter().copied().collect();
            if neighbours.len() != 3 {
                continue;
            }
            improper_terms.push(ImproperTerm {
                atoms: [neighbours[0], c, neighbours[1], neighbours[2]],
                v2: v2 * KCAL_PER_MOL_TO_HARTREE,
            });
        }

        // Bond-graph distances give the exclusions and the 1-4 set.
        let separation = bond_separations(&adjacency);
        let mut pairs_14 = Vec::new();
        let mut pairs_far = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                match separation[i][j] {
                    Some(1) | Some(2) => {}
                    Some(3) => pairs_14.push((i, j)),
                    _ => pairs_far.push((i, j)),
                }
            }
        }

        let geometry = geometry_angstrom
            .iter()
            .map(|p| [p[0] * ANGSTROM_TO_BOHR, p[1] * ANGSTROM_TO_BOHR, p[2] * ANGSTROM_TO_BOHR])
            .collect();

        Ok(Self {
            name: name.to_string(),
            sites,
            bonds: bond_terms,
            angles: angle_terms,
            torsions: torsion_terms,
            impropers: improper_terms,
            pairs_14,
            pairs_far,
            geometry,
            provenance: provenance.to_string(),
        })
    }
}

/// Bond-graph distance between every pair, saturating at 4 (past which the
/// distinction stops mattering: everything is a full-strength nonbonded pair).
fn bond_separations(adjacency: &[BTreeSet<usize>]) -> Vec<Vec<Option<usize>>> {
    let n = adjacency.len();
    let mut out = vec![vec![None; n]; n];
    for start in 0..n {
        let mut queue = std::collections::VecDeque::from([start]);
        out[start][start] = Some(0);
        while let Some(current) = queue.pop_front() {
            let d = out[start][current].unwrap();
            if d >= 4 {
                continue;
            }
            for &next in &adjacency[current] {
                if out[start][next].is_none() {
                    out[start][next] = Some(d + 1);
                    queue.push_back(next);
                }
            }
        }
    }
    out
}

/// Which atoms of a full geometry form each copy of one solvent template.
///
/// The generic replacement for a water-only `[O, H, H]` list: molecules may
/// have any number of sites, and the indices are stored in template site
/// order so charges and parameters line up without re-deriving anything.
#[derive(Clone, Debug)]
pub struct SolventTopology {
    template: SolventTemplate,
    molecules: Vec<Vec<usize>>,
}

impl SolventTopology {
    pub fn new(template: SolventTemplate, molecules: Vec<Vec<usize>>, elements: &[String]) -> Result<Self> {
        let width = template.natoms();
        let mut owner = vec![None; elements.len()];
        for (m, atoms) in molecules.iter().enumerate() {
            if atoms.len() != width {
                bail!("molecule {m} has {} atoms but template `{}` has {width}", atoms.len(), template.name);
            }
            for (slot, &index) in atoms.iter().enumerate() {
                if index >= elements.len() {
                    bail!("molecule {m} refers to atom {index} but the geometry has {} atoms", elements.len());
                }
                let expected = template.sites[slot].element;
                if !elements[index].eq_ignore_ascii_case(expected) {
                    bail!(
                        "molecule {m}: atom {index} must be {expected} (template `{}` site {slot}) but is {}",
                        template.name, elements[index]
                    );
                }
                if let Some(first) = owner[index] {
                    bail!("atom {index} belongs to both molecule {first} and molecule {m}");
                }
                owner[index] = Some(m);
            }
        }
        Ok(Self { template, molecules })
    }

    /// Consecutive blocks of `template.natoms()` starting at `first_atom`, the
    /// layout the solvent builder writes.
    pub fn consecutive(
        template: SolventTemplate,
        first_atom: usize,
        count: usize,
        elements: &[String],
    ) -> Result<Self> {
        let width = template.natoms();
        let molecules = (0..count)
            .map(|m| (0..width).map(|s| first_atom + width * m + s).collect())
            .collect();
        Self::new(template, molecules, elements)
    }

    pub fn template(&self) -> &SolventTemplate {
        &self.template
    }

    pub fn molecules(&self) -> &[Vec<usize>] {
        &self.molecules
    }

    pub fn count(&self) -> usize {
        self.molecules.len()
    }

    /// Every solvent atom, in ascending order.
    pub fn atoms(&self) -> Vec<usize> {
        let mut all: Vec<usize> = self.molecules.iter().flatten().copied().collect();
        all.sort_unstable();
        all
    }

    /// `(atom index, charge)` for every site, in molecule-then-site order.
    pub fn charge_sites(&self) -> Vec<(usize, f64)> {
        self.molecules
            .iter()
            .flat_map(|m| m.iter().enumerate().map(|(slot, &i)| (i, self.template.sites[slot].charge)))
            .collect()
    }
}
