//! The TraPPE-UA energy of a set of solvent molecules and its gradient.
//!
//! Bends, torsions and nonbonded pairs only: bond lengths are constraints, so
//! no bond appears here and the gradient has no component along one.
//!
//! Sigma is combined by the Lorentz-Berthelot arithmetic mean, which is
//! TraPPE's own rule; OPLS-AA's geometric rule would be a different model.
//! Intramolecular pairs up to three bonds apart are excluded outright, and
//! everything further apart is treated exactly like an intermolecular pair --
//! TraPPE has no scaled 1-4 set.

use anyhow::{ensure, Result};

use crate::forcefield::pairs::{accumulate_pair, intermolecular_pairs, site_places};
use crate::forcefield::parallel::add_gradient;

use crate::forcefield::internal_coordinates::{add, harmonic_bend, separation, trappe_torsion};
use crate::forcefield::lennard_jones::{LennardJonesPair, MixingRule};
use crate::forcefield::periodic::{separation as periodic_separation, Periodicity};

use super::template::TrappeTopology;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TrappeEnergy {
    pub bend: f64,
    pub torsion: f64,
    /// Intramolecular nonbonded, four or more bonds apart.
    pub intramolecular: f64,
    pub lennard_jones: f64,
    pub coulomb: f64,
}

/// Term-by-term sum, so a kernel split across threads can add its stripes
/// back together without flattening the breakdown into one number.
impl std::ops::AddAssign for TrappeEnergy {
    fn add_assign(&mut self, other: Self) {
        self.bend += other.bend;
        self.torsion += other.torsion;
        self.intramolecular += other.intramolecular;
        self.lennard_jones += other.lennard_jones;
        self.coulomb += other.coulomb;
    }
}

impl TrappeEnergy {
    pub fn total(&self) -> f64 {
        self.bend + self.torsion + self.intramolecular + self.lennard_jones + self.coulomb
    }
}

pub fn trappe_energy_and_gradient(x: &[f64], topology: &TrappeTopology, grad: &mut [f64]) -> Result<TrappeEnergy> {
    trappe_energy_and_gradient_in(x, topology, None, grad)
}

/// As [`trappe_energy_and_gradient`], in a periodic cell when one is given.
pub fn trappe_energy_and_gradient_in(
    x: &[f64],
    topology: &TrappeTopology,
    periodicity: Option<Periodicity<'_>>,
    grad: &mut [f64],
) -> Result<TrappeEnergy> {
    ensure!(
        x.len() == grad.len() && x.len() % 3 == 0,
        "TraPPE coordinate and gradient buffers must be equal 3N-length slices"
    );
    let template = topology.template();
    let molecules = topology.molecules();
    let mut energy = TrappeEnergy::default();

    for atoms in molecules {
        for a in &template.angles {
            // `k_theta` already carries TraPPE's one-half (see the template),
            // so this is `(k/2)(theta - theta0)^2` even though the kernel is
            // written `k (theta - theta0)^2`. Folding it in at build time
            // rather than here keeps the energy and its gradient consistent.
            energy.bend += harmonic_bend(x, grad, atoms[a.i], atoms[a.j], atoms[a.k], a.k_theta, a.theta0)?;
        }
        for t in &template.torsions {
            let mapped = [atoms[t.atoms[0]], atoms[t.atoms[1]], atoms[t.atoms[2]], atoms[t.atoms[3]]];
            energy.torsion += trappe_torsion(x, grad, mapped, t.c0, t.c1, t.c2, t.c3)?;
        }
        for &(a, b) in &template.pairs_far {
            energy.intramolecular += site_pair(x, grad, topology, atoms[a], atoms[b], a, b)?;
        }
    }

    // Intermolecular, from the shared cell-list walk. Under periodicity the
    // Coulomb part is Ewald's, so only Lennard-Jones is summed here, with the
    // Lorentz-Berthelot mixing tabulated once per pair of template slots.
    let slots = template.sites.len();
    let mixed: Vec<Option<LennardJonesPair>> = (0..slots * slots)
        .map(|index| {
            let (site_a, site_b) = (template.sites[index / slots], template.sites[index % slots]);
            (site_a.epsilon > 0.0 && site_b.epsilon > 0.0).then(|| {
                let (sigma, epsilon) = MixingRule::LorentzBerthelot
                    .combine((site_a.sigma, site_a.epsilon), (site_b.sigma, site_b.epsilon));
                LennardJonesPair { sigma, epsilon }
            })
        })
        .collect();
    let periodic = periodicity.is_some();
    // Under periodicity Coulomb is Ewald's, so a site with no Lennard-Jones
    // well has nothing to do in this walk and is left out of it.
    let mut sites = site_places(molecules);
    if periodic {
        sites.retain(|s| template.sites[s.slot].epsilon > 0.0);
    }
    let (inter, inter_gradient) = intermolecular_pairs::<TrappeEnergy, _>(
        x,
        &sites,
        periodicity,
        |a, b, d, r2, e, g| {
            ensure!(r2 > 0.0, "TraPPE sites {} and {} coincide", a.atom, b.atom);
            if !periodic {
                let r = r2.sqrt();
                let qq = template.sites[a.slot].charge * template.sites[b.slot].charge;
                e.coulomb += qq / r;
                let scale = -qq / (r2 * r);
                accumulate_pair(g, a.atom, b.atom, [scale * d[0], scale * d[1], scale * d[2]]);
            }
            if let Some(pair) = mixed[a.slot * slots + b.slot] {
                let mut gi = [0.0; 3];
                let mut gj = [0.0; 3];
                e.lennard_jones += pair.energy_and_gradient(d, &mut gi, &mut gj)?;
                accumulate_pair(g, a.atom, b.atom, gi);
            }
            Ok(())
        },
    )?;
    energy += inter;
    add_gradient(grad, &inter_gradient);
    Ok(energy)
}

fn site_pair(
    x: &[f64],
    grad: &mut [f64],
    topology: &TrappeTopology,
    i: usize,
    j: usize,
    slot_a: usize,
    slot_b: usize,
) -> Result<f64> {
    let template = topology.template();
    let (site_a, site_b) = (template.sites[slot_a], template.sites[slot_b]);
    let d = separation(x, i, j);
    let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    ensure!(r2 > 0.0, "TraPPE sites {i} and {j} coincide");
    let r = r2.sqrt();
    let qq = site_a.charge * site_b.charge;
    let mut energy = qq / r;
    let scale = -qq / (r2 * r);
    add(grad, i, [scale * d[0], scale * d[1], scale * d[2]]);
    add(grad, j, [-scale * d[0], -scale * d[1], -scale * d[2]]);
    if site_a.epsilon > 0.0 && site_b.epsilon > 0.0 {
        let (sigma, epsilon) = MixingRule::LorentzBerthelot
            .combine((site_a.sigma, site_a.epsilon), (site_b.sigma, site_b.epsilon));
        let mut gi = [0.0; 3];
        let mut gj = [0.0; 3];
        energy += LennardJonesPair { sigma, epsilon }.energy_and_gradient(d, &mut gi, &mut gj)?;
        add(grad, i, gi);
        add(grad, j, gj);
    }
    Ok(energy)
}
