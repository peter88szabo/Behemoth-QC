//! The classical solvent of a QM/MM system, behind one interface.
//!
//! Two models are supported and they are deliberately not merged: SPC/Fw for
//! water, which is the model that water was validated with and which the
//! design calls for keeping, and OPLS-AA for organic solvents. Everything the
//! QM/MM provider needs -- charges to embed, an energy and gradient, the
//! Lennard-Jones sites the solute sees, and what the droplet wall holds on to
//! -- is asked for through this enum, so no caller assumes a molecule is three
//! atoms in `O H H` order.
//!
//! Water's numbers are unchanged by this generalization: its charge order, its
//! oxygen-only Lennard-Jones site and its oxygen-anchored wall are what the
//! variants below return.

use anyhow::{bail, Result};

use crate::forcefield::opls::energy::opls_energy_and_gradient_in;
use crate::forcefield::opls::{solvent_template, SolventTopology};
use crate::forcefield::periodic::{Charge, Periodicity};
use crate::forcefield::trappe::energy::trappe_energy_and_gradient_in;
use crate::forcefield::water::spcfw::spcfw_energy_and_gradient_in;
use crate::forcefield::trappe::{trappe_template, TrappeTopology};
use crate::forcefield::{SpcFwParameters, WaterTopology};
use crate::utils::atomic_masses::AtomicMasses;

/// A Lennard-Jones site of the solvent, as the solute sees it.
#[derive(Clone, Copy, Debug)]
pub struct LjSite {
    pub atom: usize,
    pub sigma: f64,
    pub epsilon: f64,
}

#[derive(Clone, Debug)]
pub enum SolventModel {
    /// Flexible SPC/Fw water.
    Water {
        topology: WaterTopology,
        parameters: SpcFwParameters,
    },
    /// Any solvent from the OPLS-AA library.
    Opls { topology: SolventTopology },
    /// Any solvent from the TraPPE-UA library. United atoms with rigid bonds:
    /// its masses are the groups' and its bond lengths are constraints, both
    /// of which the caller must pass to the integrator.
    Trappe { topology: TrappeTopology },
}

/// How a solvent name selects a model. A bare name is OPLS-AA (or SPC/Fw for
/// water); the `trappe:` prefix selects TraPPE-UA, so the same solvent can be
/// requested under either force field and the two are never confused.
fn parse_solvent(name: &str) -> (bool, String) {
    let key = name.trim().to_ascii_lowercase().replace([' ', '_'], "-");
    match key.strip_prefix("trappe:").or_else(|| key.strip_prefix("trappe-ua:")) {
        Some(rest) => (true, rest.to_string()),
        None => (false, key),
    }
}

impl SolventModel {
    /// Builds the model named by `solvent` over `count` molecules laid out
    /// consecutively from `first_atom`. `"water"` selects SPC/Fw; every other
    /// name is looked up in the OPLS-AA library.
    pub fn consecutive(solvent: &str, first_atom: usize, count: usize, elements: &[String]) -> Result<Self> {
        let (trappe, key) = parse_solvent(solvent);
        if trappe {
            let template = trappe_template(&key)?;
            let topology = TrappeTopology::consecutive(template, first_atom, count, elements)?;
            return Ok(Self::Trappe { topology });
        }
        if matches!(key.as_str(), "water" | "spcfw" | "spc-fw" | "h2o") {
            let topology = WaterTopology::consecutive(first_atom, count, elements)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            return Ok(Self::Water { topology, parameters: SpcFwParameters::published() });
        }
        let template = solvent_template(&key)?;
        let topology = SolventTopology::consecutive(template, first_atom, count, elements)?;
        Ok(Self::Opls { topology })
    }

    pub fn name(&self) -> &str {
        match self {
            Self::Water { .. } => "water",
            Self::Opls { topology } => &topology.template().name,
            Self::Trappe { topology } => &topology.template().name,
        }
    }

    /// The rule this model mixes its own Lennard-Jones sites by. The long-range
    /// dispersion correction has to use the same one as the direct sum, or it
    /// corrects a slightly different force field than the one being run.
    pub fn mixing_rule(&self) -> crate::forcefield::MixingRule {
        match self {
            // Water has one Lennard-Jones site type, oxygen with itself, so
            // any rule returns the site's own parameters.
            Self::Water { .. } | Self::Opls { .. } => crate::forcefield::MixingRule::Geometric,
            Self::Trappe { .. } => crate::forcefield::MixingRule::LorentzBerthelot,
        }
    }

    /// The model it follows, for reports and checkpoints.
    pub fn model(&self) -> &str {
        match self {
            Self::Water { .. } => "SPC/Fw",
            Self::Opls { .. } => "OPLS-AA",
            Self::Trappe { .. } => "TraPPE-UA",
        }
    }

    pub fn count(&self) -> usize {
        match self {
            Self::Water { topology, .. } => topology.count(),
            Self::Opls { topology } => topology.count(),
            Self::Trappe { topology } => topology.count(),
        }
    }

    pub fn atoms_per_molecule(&self) -> usize {
        match self {
            Self::Water { .. } => 3,
            Self::Opls { topology } => topology.template().natoms(),
            Self::Trappe { topology } => topology.template().natoms(),
        }
    }

    /// Atom indices of every molecule, in template site order.
    pub fn molecules(&self) -> Vec<Vec<usize>> {
        match self {
            Self::Water { topology, .. } => topology.waters().iter().map(|w| w.to_vec()).collect(),
            Self::Opls { topology } => topology.molecules().to_vec(),
            Self::Trappe { topology } => topology.molecules().to_vec(),
        }
    }

    /// Every solvent atom, ascending.
    pub fn atoms(&self) -> Vec<usize> {
        match self {
            Self::Water { topology, .. } => topology.atoms(),
            Self::Opls { topology } => topology.atoms(),
            Self::Trappe { topology } => topology.atoms(),
        }
    }

    /// `(atom, charge)` for every site, in molecule-then-site order. This is
    /// the order the point charges are handed to the quantum method, so it is
    /// also the order their gradients come back in.
    pub fn charge_sites(&self) -> Vec<(usize, f64)> {
        match self {
            Self::Water { topology, parameters } => topology
                .waters()
                .iter()
                .flat_map(|w| {
                    w.iter().enumerate().map(|(slot, &i)| {
                        (i, if slot == 0 { parameters.q_o } else { parameters.q_h })
                    })
                })
                .collect(),
            Self::Opls { topology } => topology.charge_sites(),
            Self::Trappe { topology } => topology.charge_sites(),
        }
    }

    /// Solvent-internal energy, accumulating its gradient.
    pub fn energy_and_gradient(&self, x: &[f64], grad: &mut [f64]) -> Result<f64> {
        self.energy_and_gradient_in(x, None, grad)
    }

    /// Solvent-internal energy in a periodic cell when one is given.
    ///
    /// Under periodicity the kernels stop summing intermolecular Coulomb: that
    /// belongs to the Ewald sum, which covers every periodic image, and adding
    /// it here as well would count the nearest image twice.
    pub fn energy_and_gradient_in(
        &self,
        x: &[f64],
        periodicity: Option<Periodicity<'_>>,
        grad: &mut [f64],
    ) -> Result<f64> {
        match self {
            Self::Water { topology, parameters } => {
                Ok(spcfw_energy_and_gradient_in(x, topology, parameters, periodicity, grad)?.total())
            }
            Self::Opls { topology } => {
                Ok(opls_energy_and_gradient_in(x, topology, periodicity, grad)?.total())
            }
            Self::Trappe { topology } => {
                Ok(trappe_energy_and_gradient_in(x, topology, periodicity, grad)?.total())
            }
        }
    }

    /// The solvent charges as Ewald sites, in `charge_sites` order.
    pub fn ewald_charges(&self) -> Vec<Charge> {
        self.charge_sites()
            .into_iter()
            .map(|(atom, charge)| Charge { atom, charge })
            .collect()
    }

    /// Every intramolecular pair, as indices into [`Self::ewald_charges`].
    ///
    /// These are excluded from the Ewald real-space sum and corrected for in
    /// reciprocal space, because the force field computes its own
    /// intramolecular electrostatics -- with its own exclusions and 1-4
    /// scaling, which differ between the three models and are none of Ewald's
    /// business. Only the direct `n = 0` term is removed; a molecule's
    /// interaction with its own periodic images stays.
    pub fn intramolecular_pairs(&self) -> Vec<(usize, usize)> {
        let width = self.atoms_per_molecule();
        let mut pairs = Vec::new();
        for m in 0..self.count() {
            let base = m * width;
            for a in 0..width {
                for b in (a + 1)..width {
                    pairs.push((base + a, base + b));
                }
            }
        }
        pairs
    }

    /// The solvent's Lennard-Jones sites. SPC/Fw puts one only on oxygen;
    /// OPLS puts one on every atom that has a well depth.
    pub fn lj_sites(&self) -> Vec<LjSite> {
        match self {
            Self::Water { topology, parameters } => topology
                .waters()
                .iter()
                .map(|w| LjSite { atom: w[0], sigma: parameters.sigma_oo, epsilon: parameters.epsilon_oo })
                .collect(),
            Self::Opls { topology } => {
                let sites = &topology.template().sites;
                topology
                    .molecules()
                    .iter()
                    .flat_map(|m| {
                        m.iter().enumerate().filter_map(|(slot, &atom)| {
                            let s = sites[slot];
                            (s.epsilon > 0.0).then_some(LjSite { atom, sigma: s.sigma, epsilon: s.epsilon })
                        })
                    })
                    .collect()
            }
            Self::Trappe { topology } => {
                let sites = &topology.template().sites;
                topology
                    .molecules()
                    .iter()
                    .flat_map(|m| {
                        m.iter().enumerate().filter_map(|(slot, &atom)| {
                            let s = sites[slot];
                            (s.epsilon > 0.0).then_some(LjSite { atom, sigma: s.sigma, epsilon: s.epsilon })
                        })
                    })
                    .collect()
            }
        }
    }

    /// Per-atom masses of the solvent sites, atomic mass units, as
    /// `(atom, mass)`. A united atom carries its whole group's mass, so this
    /// must be used rather than an element table.
    pub fn site_masses(&self) -> Vec<(usize, f64)> {
        match self {
            // Water and OPLS-AA sites are real atoms; their element masses are
            // correct and nothing needs overriding.
            Self::Water { .. } | Self::Opls { .. } => Vec::new(),
            Self::Trappe { topology } => {
                let sites = &topology.template().sites;
                topology
                    .molecules()
                    .iter()
                    .flat_map(|m| m.iter().enumerate().map(|(slot, &atom)| (atom, sites[slot].mass_amu)))
                    .collect()
            }
        }
    }

    /// Rigid bond lengths the integrator must hold, `(i, j, length in bohr)`.
    /// Empty for the flexible models.
    pub fn constraints(&self) -> Vec<(usize, usize, f64)> {
        match self {
            Self::Water { .. } | Self::Opls { .. } => Vec::new(),
            Self::Trappe { topology } => topology.constraints(),
        }
    }

    /// What the droplet wall holds on to, per molecule: a list of
    /// `(atom, weight)` whose weighted mean position is restrained, with
    /// weights summing to one.
    ///
    /// Water is anchored on its oxygen, which is what it was validated with
    /// and is within 0.07 A of its centre of mass anyway. An OPLS molecule is
    /// anchored on its centre of mass, because no single atom of, say, hexane
    /// represents the molecule and restraining an arbitrary one would bias its
    /// orientation at the droplet surface.
    pub fn wall_anchors(&self) -> Vec<Vec<(usize, f64)>> {
        match self {
            Self::Water { topology, .. } => {
                topology.waters().iter().map(|w| vec![(w[0], 1.0)]).collect()
            }
            Self::Opls { topology } => {
                let masses = AtomicMasses::new();
                let sites = &topology.template().sites;
                let weights: Vec<f64> = sites.iter().map(|s| masses.get_mass(s.element)).collect();
                let total: f64 = weights.iter().sum();
                topology
                    .molecules()
                    .iter()
                    .map(|m| m.iter().enumerate().map(|(slot, &atom)| (atom, weights[slot] / total)).collect())
                    .collect()
            }
            Self::Trappe { topology } => {
                // United-atom masses come from the model, not an element table.
                let sites = &topology.template().sites;
                let total: f64 = sites.iter().map(|s| s.mass_amu).sum();
                topology
                    .molecules()
                    .iter()
                    .map(|m| {
                        m.iter()
                            .enumerate()
                            .map(|(slot, &atom)| (atom, sites[slot].mass_amu / total))
                            .collect()
                    })
                    .collect()
            }
        }
    }

    /// One molecule at its reference geometry, oriented as the template
    /// defines it and translated so its first site sits at the origin, in
    /// bohr; the builder drops copies of this.
    pub fn reference_molecule(solvent: &str) -> Result<(Vec<String>, Vec<[f64; 3]>, f64)> {
        let (trappe, key) = parse_solvent(solvent);
        if trappe {
            let template = trappe_template(&key)?;
            let spec = crate::forcefield::trappe::TRAPPE_SOLVENTS
                .iter()
                .find(|s| s.name == template.name)
                .ok_or_else(|| anyhow::anyhow!("TraPPE solvent `{key}` has no library entry"))?;
            let origin = template.geometry[0];
            let geometry = template
                .geometry
                .iter()
                .map(|p| [p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]])
                .collect();
            let elements = template.sites.iter().map(|s| s.element.to_string()).collect();
            return Ok((elements, geometry, spec.molecular_volume_angstrom3));
        }
        if matches!(key.as_str(), "water" | "spcfw" | "spc-fw" | "h2o") {
            let p = SpcFwParameters::published();
            return Ok((
                vec!["O".into(), "H".into(), "H".into()],
                vec![
                    [0.0, 0.0, 0.0],
                    [p.r0, 0.0, 0.0],
                    [p.r0 * p.theta0.cos(), p.r0 * p.theta0.sin(), 0.0],
                ],
                // Liquid water is about 30 cubic Angstrom per molecule.
                30.0,
            ));
        }
        let template = solvent_template(&key)?;
        let spec = crate::forcefield::opls::SOLVENTS
            .iter()
            .find(|s| s.name == template.name)
            .ok_or_else(|| anyhow::anyhow!("solvent `{key}` has no library entry"))?;
        let origin = template.geometry[0];
        let geometry = template
            .geometry
            .iter()
            .map(|p| [p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]])
            .collect();
        let elements = template.sites.iter().map(|s| s.element.to_string()).collect();
        Ok((elements, geometry, spec.molecular_volume_angstrom3))
    }

    /// Names every solvent that can be requested.
    pub fn available() -> Vec<String> {
        let mut names = vec!["water".to_string()];
        names.extend(crate::forcefield::opls::SOLVENTS.iter().map(|s| s.name.to_string()));
        names.extend(
            crate::forcefield::trappe::TRAPPE_SOLVENTS
                .iter()
                .map(|s| format!("trappe:{}", s.name)),
        );
        names
    }

    /// Fails with the available list, for callers validating user input.
    pub fn ensure_available(solvent: &str) -> Result<()> {
        let (trappe, key) = parse_solvent(solvent);
        let known = if trappe {
            crate::forcefield::trappe::TRAPPE_SOLVENTS.iter().any(|s| s.name == key)
        } else {
            key == "water" || crate::forcefield::opls::SOLVENTS.iter().any(|s| s.name == key)
        };
        if known {
            return Ok(());
        }
        bail!("unknown solvent `{solvent}`; available: {}", Self::available().join(", "))
    }
}
