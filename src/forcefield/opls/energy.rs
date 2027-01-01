//! The OPLS-AA energy of a set of solvent molecules and its gradient.
//!
//! Terms follow the paper exactly: harmonic bonds and angles, the three-term
//! torsion Fourier series, an out-of-plane term at sp2 centres, and Coulomb
//! plus Lennard-Jones over every pair that is intermolecular or at least three
//! bonds apart within a molecule, with 1-4 pairs scaled by one half.
//!
//! Sigma is combined geometrically, which is OPLS's own rule and not
//! Lorentz-Berthelot; using the wrong one changes the model.

use anyhow::{ensure, Result};

use crate::forcefield::pairs::{accumulate_pair, intermolecular_pairs, site_places};
use crate::forcefield::parallel::add_gradient;

use crate::forcefield::internal_coordinates::{
    add, harmonic_bend, harmonic_stretch, improper_torsion, opls_torsion, separation,
};
use crate::forcefield::lennard_jones::{LennardJonesPair, MixingRule};
use crate::forcefield::periodic::{separation as periodic_separation, Periodicity};

use super::template::{SolventTopology, SCALE_14};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OplsEnergy {
    pub stretch: f64,
    pub bend: f64,
    pub torsion: f64,
    pub improper: f64,
    /// Intramolecular nonbonded, 1-4 pairs included at half strength.
    pub intramolecular: f64,
    pub lennard_jones: f64,
    pub coulomb: f64,
}

/// Term-by-term sum, so a kernel split across threads can add its stripes
/// back together without flattening the breakdown into one number.
impl std::ops::AddAssign for OplsEnergy {
    fn add_assign(&mut self, other: Self) {
        self.stretch += other.stretch;
        self.bend += other.bend;
        self.torsion += other.torsion;
        self.improper += other.improper;
        self.intramolecular += other.intramolecular;
        self.lennard_jones += other.lennard_jones;
        self.coulomb += other.coulomb;
    }
}

impl OplsEnergy {
    pub fn total(&self) -> f64 {
        self.stretch + self.bend + self.torsion + self.improper + self.intramolecular + self.lennard_jones + self.coulomb
    }
}

/// Evaluates every molecule of `topology` at `x` (bohr, the full geometry),
/// accumulating into `grad`. Atoms outside the topology are untouched.
pub fn opls_energy_and_gradient(x: &[f64], topology: &SolventTopology, grad: &mut [f64]) -> Result<OplsEnergy> {
    opls_energy_and_gradient_in(x, topology, None, grad)
}

/// As [`opls_energy_and_gradient`], in a periodic cell when one is given.
/// Under periodicity the intermolecular Coulomb is left to Ewald; see
/// [`Periodicity`].
pub fn opls_energy_and_gradient_in(
    x: &[f64],
    topology: &SolventTopology,
    periodicity: Option<Periodicity<'_>>,
    grad: &mut [f64],
) -> Result<OplsEnergy> {
    ensure!(
        x.len() == grad.len() && x.len() % 3 == 0,
        "OPLS coordinate and gradient buffers must be equal 3N-length slices"
    );
    let template = topology.template();
    let molecules = topology.molecules();
    let mut energy = OplsEnergy::default();

    for atoms in molecules {
        for b in &template.bonds {
            energy.stretch += harmonic_stretch(x, grad, atoms[b.i], atoms[b.j], b.k, b.r0)?;
        }
        for a in &template.angles {
            energy.bend += harmonic_bend(x, grad, atoms[a.i], atoms[a.j], atoms[a.k], a.k_theta, a.theta0)?;
        }
        for t in &template.torsions {
            let mapped = [atoms[t.atoms[0]], atoms[t.atoms[1]], atoms[t.atoms[2]], atoms[t.atoms[3]]];
            energy.torsion += opls_torsion(x, grad, mapped, t.v1, t.v2, t.v3)?;
        }
        for i in &template.impropers {
            let mapped = [atoms[i.atoms[0]], atoms[i.atoms[1]], atoms[i.atoms[2]], atoms[i.atoms[3]]];
            energy.improper += improper_torsion(x, grad, mapped, i.v2)?;
        }
        // Intramolecular nonbonded: three bonds apart at half strength, four
        // or more at full strength, nearer than that excluded entirely.
        for (pairs, scale) in [(&template.pairs_14, SCALE_14), (&template.pairs_far, 1.0)] {
            for &(a, b) in pairs {
                energy.intramolecular += site_pair(x, grad, template, atoms[a], atoms[b], a, b, scale)?;
            }
        }
    }

    // Intermolecular, from the shared cell-list walk. Under periodicity the
    // Coulomb part is Ewald's, so only Lennard-Jones is summed here. The
    // mixed sigma and epsilon for every pair of template slots are tabulated
    // once per call: the geometric rule costs a square root per pair, and
    // there are far more pairs than slot combinations.
    let slots = template.sites.len();
    let mixed: Vec<Option<LennardJonesPair>> = (0..slots * slots)
        .map(|index| {
            let (site_a, site_b) = (template.sites[index / slots], template.sites[index % slots]);
            (site_a.epsilon > 0.0 && site_b.epsilon > 0.0).then(|| {
                let (sigma, epsilon) =
                    MixingRule::Geometric.combine((site_a.sigma, site_a.epsilon), (site_b.sigma, site_b.epsilon));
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
    let (inter, inter_gradient) = intermolecular_pairs::<OplsEnergy, _>(
        x,
        &sites,
        periodicity,
        |a, b, d, r2, e, g| {
            ensure!(r2 > 0.0, "OPLS sites {} and {} coincide", a.atom, b.atom);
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

/// One intramolecular nonbonded pair, Coulomb and Lennard-Jones together,
/// both multiplied by `factor`.
#[allow(clippy::too_many_arguments)]
fn site_pair(
    x: &[f64],
    grad: &mut [f64],
    template: &super::template::SolventTemplate,
    i: usize,
    j: usize,
    slot_a: usize,
    slot_b: usize,
    factor: f64,
) -> Result<f64> {
    let (site_a, site_b) = (template.sites[slot_a], template.sites[slot_b]);
    let d = separation(x, i, j);
    let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    ensure!(r2 > 0.0, "OPLS sites {i} and {j} coincide");
    let r = r2.sqrt();
    let qq = factor * site_a.charge * site_b.charge;
    let mut energy = qq / r;
    let scale = -qq / (r2 * r);
    add(grad, i, [scale * d[0], scale * d[1], scale * d[2]]);
    add(grad, j, [-scale * d[0], -scale * d[1], -scale * d[2]]);
    if site_a.epsilon > 0.0 && site_b.epsilon > 0.0 {
        let (sigma, epsilon) =
            MixingRule::Geometric.combine((site_a.sigma, site_a.epsilon), (site_b.sigma, site_b.epsilon));
        let mut gi = [0.0; 3];
        let mut gj = [0.0; 3];
        let lj = LennardJonesPair { sigma, epsilon }.energy_and_gradient(d, &mut gi, &mut gj)?;
        energy += factor * lj;
        for k in 0..3 {
            gi[k] *= factor;
            gj[k] *= factor;
        }
        add(grad, i, gi);
        add(grad, j, gj);
    }
    Ok(energy)
}
