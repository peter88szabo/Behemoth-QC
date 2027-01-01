//! A TraPPE-UA solvent template: sites, rigid bonds, and the terms that follow.
//!
//! Built the same way as the OPLS-AA templates -- types plus connectivity plus
//! a reference geometry, with angles, torsions and exclusions derived from the
//! bond graph -- with two differences that are the model's, not the code's.
//!
//! **Bonds are constraints, not energy terms.** TraPPE fixes every bond length,
//! so a template carries a list of distances to be held rather than a list of
//! springs to be evaluated. Nothing in the energy depends on a bond, and its
//! gradient has no component along one; holding them is the integrator's job
//! (see [`super::super::super::moldyn`]). This is why the model can be
//! integrated with a larger timestep than an all-atom one: there are no bond
//! vibrations left to resolve.
//!
//! **There are no scaled 1-4 interactions.** OPLS halves them; TraPPE excludes
//! everything up to three bonds apart outright and treats four or more bonds
//! apart exactly like an intermolecular pair. Applying one field's rule to the
//! other would be a different model.

use std::collections::BTreeSet;

use anyhow::{bail, Context, Result};

use super::bonded;
use super::parameters::{site_type, SiteClass, SiteType};

const KELVIN_TO_HARTREE: f64 = 3.166_811_563_4e-6;
const ANGSTROM_TO_BOHR: f64 = 1.0 / 0.529_177_210_903;

/// A bond held at a fixed length, in bohr.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BondConstraint {
    pub i: usize,
    pub j: usize,
    pub r0: f64,
}

/// `u = (k/2) (theta - theta0)^2`, Hartree and radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AngleTerm {
    pub i: usize,
    pub j: usize,
    pub k: usize,
    /// Half the published constant. TraPPE writes its bend with a one-half
    /// that OPLS-AA does not have, and the shared kernel evaluates
    /// `k (theta - theta0)^2`; halving once here makes the two conventions
    /// meet without a factor floating around the energy expression.
    pub k_theta: f64,
    pub theta0: f64,
}

/// `u = c0 + c1 [1+cos p] + c2 [1-cos 2p] + c3 [1+cos 3p]`, Hartree.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TorsionTerm {
    pub atoms: [usize; 4],
    pub c0: f64,
    pub c1: f64,
    pub c2: f64,
    pub c3: f64,
}

/// One united-atom site with its nonbonded parameters in atomic units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Site {
    pub name: &'static str,
    pub element: &'static str,
    pub class: SiteClass,
    pub charge: f64,
    pub sigma: f64,
    pub epsilon: f64,
    /// Mass of the whole group, atomic mass units. A `CH3` is 15.035, not
    /// carbon's 12.011: taking this from an element table would be wrong.
    pub mass_amu: f64,
}

#[derive(Clone, Debug)]
pub struct TrappeTemplate {
    pub name: String,
    pub sites: Vec<Site>,
    /// Fixed bond lengths to be constrained, not evaluated.
    pub constraints: Vec<BondConstraint>,
    pub angles: Vec<AngleTerm>,
    pub torsions: Vec<TorsionTerm>,
    /// Intramolecular pairs four or more bonds apart, at full strength; there
    /// is no scaled set.
    pub pairs_far: Vec<(usize, usize)>,
    /// Reference geometry in bohr, in site order.
    pub geometry: Vec<[f64; 3]>,
    pub provenance: String,
}

impl TrappeTemplate {
    pub fn natoms(&self) -> usize {
        self.sites.len()
    }

    pub fn net_charge(&self) -> f64 {
        self.sites.iter().map(|s| s.charge).sum()
    }

    pub fn build(
        name: &str,
        type_names: &[&str],
        bonds: &[(usize, usize)],
        geometry_angstrom: &[[f64; 3]],
        provenance: &str,
    ) -> Result<Self> {
        let n = type_names.len();
        if geometry_angstrom.len() != n {
            bail!("{name}: {n} sites but {} reference positions", geometry_angstrom.len());
        }
        let types: Vec<&'static SiteType> = type_names
            .iter()
            .map(|t| site_type(t).with_context(|| format!("in TraPPE-UA template `{name}`")))
            .collect::<Result<_>>()?;
        let sites: Vec<Site> = types
            .iter()
            .map(|t| {
                let (sigma, epsilon) = t.lennard_jones();
                Site {
                    name: t.name,
                    element: t.element,
                    class: t.class,
                    charge: t.charge,
                    sigma,
                    epsilon,
                    mass_amu: t.mass_amu,
                }
            })
            .collect();

        let mut adjacency = vec![BTreeSet::new(); n];
        for &(i, j) in bonds {
            if i >= n || j >= n {
                bail!("{name}: bond ({i},{j}) is outside the {n} sites");
            }
            if i == j {
                bail!("{name}: bond ({i},{j}) joins a site to itself");
            }
            adjacency[i].insert(j);
            adjacency[j].insert(i);
        }

        let class = |i: usize| sites[i].class;
        let describe = |atoms: &[usize]| {
            atoms.iter().map(|&a| sites[a].name).collect::<Vec<_>>().join("-")
        };

        let mut constraints = Vec::new();
        for &(i, j) in bonds {
            let b = bonded::bond(class(i), class(j)).ok_or_else(|| {
                anyhow::anyhow!("{name}: no TraPPE-UA bond length for {}", describe(&[i, j]))
            })?;
            constraints.push(BondConstraint { i, j, r0: b.r0_angstrom * ANGSTROM_TO_BOHR });
        }

        let mut angles = Vec::new();
        for j in 0..n {
            let neighbours: Vec<usize> = adjacency[j].iter().copied().collect();
            for a in 0..neighbours.len() {
                for b in (a + 1)..neighbours.len() {
                    let (i, k) = (neighbours[a], neighbours[b]);
                    let p = bonded::angle(class(i), class(j), class(k)).ok_or_else(|| {
                        anyhow::anyhow!("{name}: no TraPPE-UA angle for {}", describe(&[i, j, k]))
                    })?;
                    angles.push(AngleTerm {
                        i,
                        j,
                        k,
                        k_theta: 0.5 * p.k_kelvin * KELVIN_TO_HARTREE,
                        theta0: p.theta0_degrees.to_radians(),
                    });
                }
            }
        }

        // Torsions exist only where the model tabulates one. Unlike a bond or
        // an angle, a missing torsion is not an error: TraPPE simply has no
        // term about many bonds.
        let mut torsions = Vec::new();
        for &(j, k) in bonds {
            for &i in &adjacency[j] {
                if i == k {
                    continue;
                }
                for &l in &adjacency[k] {
                    if l == j || l == i {
                        continue;
                    }
                    let Some(p) = bonded::torsion(class(i), class(j), class(k), class(l)) else {
                        continue;
                    };
                    if p.is_zero() {
                        continue;
                    }
                    torsions.push(TorsionTerm {
                        atoms: [i, j, k, l],
                        c0: p.c0_kelvin * KELVIN_TO_HARTREE,
                        c1: p.c1_kelvin * KELVIN_TO_HARTREE,
                        c2: p.c2_kelvin * KELVIN_TO_HARTREE,
                        c3: p.c3_kelvin * KELVIN_TO_HARTREE,
                    });
                }
            }
        }

        let separation = bond_separations(&adjacency);
        let mut pairs_far = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                match separation[i][j] {
                    Some(1) | Some(2) | Some(3) => {}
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
            constraints,
            angles,
            torsions,
            pairs_far,
            geometry,
            provenance: provenance.to_string(),
        })
    }
}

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

/// Which atoms of a full geometry form each copy of one TraPPE-UA template.
#[derive(Clone, Debug)]
pub struct TrappeTopology {
    template: TrappeTemplate,
    molecules: Vec<Vec<usize>>,
}

impl TrappeTopology {
    pub fn new(template: TrappeTemplate, molecules: Vec<Vec<usize>>, elements: &[String]) -> Result<Self> {
        let width = template.natoms();
        let mut owner = vec![None; elements.len()];
        for (m, atoms) in molecules.iter().enumerate() {
            if atoms.len() != width {
                bail!("molecule {m} has {} sites but template `{}` has {width}", atoms.len(), template.name);
            }
            for (slot, &index) in atoms.iter().enumerate() {
                if index >= elements.len() {
                    bail!("molecule {m} refers to atom {index} but the geometry has {} atoms", elements.len());
                }
                let expected = template.sites[slot].element;
                if !elements[index].eq_ignore_ascii_case(expected) {
                    bail!(
                        "molecule {m}: atom {index} must be written {expected} (template `{}` site {slot}, {}) but is {}",
                        template.name, template.sites[slot].name, elements[index]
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

    pub fn consecutive(template: TrappeTemplate, first_atom: usize, count: usize, elements: &[String]) -> Result<Self> {
        let width = template.natoms();
        let molecules = (0..count)
            .map(|m| (0..width).map(|s| first_atom + width * m + s).collect())
            .collect();
        Self::new(template, molecules, elements)
    }

    pub fn template(&self) -> &TrappeTemplate {
        &self.template
    }
    pub fn molecules(&self) -> &[Vec<usize>] {
        &self.molecules
    }
    pub fn count(&self) -> usize {
        self.molecules.len()
    }
    pub fn atoms(&self) -> Vec<usize> {
        let mut all: Vec<usize> = self.molecules.iter().flatten().copied().collect();
        all.sort_unstable();
        all
    }
    pub fn charge_sites(&self) -> Vec<(usize, f64)> {
        self.molecules
            .iter()
            .flat_map(|m| m.iter().enumerate().map(|(slot, &i)| (i, self.template.sites[slot].charge)))
            .collect()
    }
    /// Every fixed bond length in the whole system, as `(i, j, r0)` over the
    /// full geometry; this is what a constraint solver holds.
    pub fn constraints(&self) -> Vec<(usize, usize, f64)> {
        self.molecules
            .iter()
            .flat_map(|m| {
                self.template
                    .constraints
                    .iter()
                    .map(move |c| (m[c.i], m[c.j], c.r0))
            })
            .collect()
    }
}
