//! Places intact solvent molecules around a solute to start from.
//!
//! Two schemes, because the two boundaries pose different problems. A droplet
//! is deliberately dilute -- its sphere is sized with slack -- so molecules are
//! simply dropped at random and rejected on contact. A periodic cell is at the
//! solvent's real liquid density, where random sequential insertion jams long
//! before the box is full: it is a well known limit of the method, not a
//! tuning problem, and no number of attempts fixes it. The cell is therefore
//! seeded on a grid whose spacing *is* the liquid density, with random
//! orientations, and the clash test there is per element pair rather than one
//! flat distance -- a 2.4 Angstrom floor between every pair of atoms would
//! forbid the hydrogen bond, whose O-H distance is 1.8 Angstrom.
//!
//! Molecules are dropped at random positions inside a sphere about the solute
//! centroid, each with a random orientation, and rejected when any atom comes
//! closer than the contact distance to an atom already placed. The result is
//! a starting configuration for relaxation and equilibration, not an
//! equilibrated one, and the seed makes it reproducible.
//!
//! The molecule dropped is whatever the solvent model defines: SPC/Fw water,
//! or any template of the OPLS-AA library. Only the rigid template geometry is
//! used here; the relaxation that follows is what gives the molecules their
//! own internal geometry in the field of the others.

use anyhow::{bail, Result};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::forcefield::periodic::PeriodicCell;

use super::solvent::SolventModel;

const ANGSTROM_TO_BOHR: f64 = 1.0 / 0.529_177_210_903;

#[derive(Clone, Debug)]
pub struct SolventPlacement {
    /// Which solvent to place; `"water"` is SPC/Fw, anything else names an
    /// OPLS-AA template.
    pub solvent: String,
    /// When present the molecules fill this periodic cell uniformly instead of
    /// being packed into a sphere, and contacts are judged by the minimum
    /// image so nothing clashes across a face.
    pub cell: Option<PeriodicCell>,
    pub count: usize,
    /// Radius of the placement sphere about the solute centroid, bohr.
    pub radius: f64,
    /// Minimum distance between any new atom and any existing atom, bohr.
    pub contact_distance: f64,
    pub seed: u64,
    /// Placement attempts per water before giving up.
    pub max_attempts: usize,
}

impl SolventPlacement {
    /// Fills a periodic cell sized by [`super::box_setup::plan_box`], which
    /// accepts either a molecule count or a box length and derives the other.
    pub fn periodic(solvent: &str, plan: super::box_setup::BoxPlan, seed: u64) -> Result<Self> {
        let cell = PeriodicCell::cubic(plan.length)?;
        Ok(Self {
            solvent: solvent.to_string(),
            cell: Some(cell),
            count: plan.molecules,
            radius: cell.length(),
            contact_distance: 2.4 * ANGSTROM_TO_BOHR,
            seed,
            max_attempts: 20_000,
        })
    }

    /// A sphere sized for the solvent's own liquid density, with a 2.4
    /// Angstrom contact floor.
    ///
    /// The per-molecule volume is the solvent's, so a droplet of hexane is
    /// packed into a correspondingly larger sphere than one of water; the
    /// extra 80 cubic Angstrom is the allowance for the solute itself.
    pub fn liquid_like(solvent: &str, count: usize, seed: u64) -> Result<Self> {
        let (_, _, molecular_volume) = SolventModel::reference_molecule(solvent)?;
        let volume = molecular_volume * count as f64 + 80.0;
        let radius_angstrom = (3.0 * volume / (4.0 * std::f64::consts::PI)).cbrt() + 1.0;
        Ok(Self {
            solvent: solvent.to_string(),
            cell: None,
            count,
            radius: radius_angstrom * ANGSTROM_TO_BOHR,
            contact_distance: 2.4 * ANGSTROM_TO_BOHR,
            seed,
            max_attempts: 5000,
        })
    }
}

fn random_unit_quaternion(rng: &mut StdRng) -> [f64; 4] {
    // Shoemake's uniform random rotation.
    let (u1, u2, u3): (f64, f64, f64) = (rng.gen(), rng.gen(), rng.gen());
    let a = (1.0 - u1).sqrt();
    let b = u1.sqrt();
    let t1 = 2.0 * std::f64::consts::PI * u2;
    let t2 = 2.0 * std::f64::consts::PI * u3;
    [a * t1.sin(), a * t1.cos(), b * t2.sin(), b * t2.cos()]
}

/// Closest approach allowed between two atoms of a freshly seeded cell, as a
/// fraction of the sum of their Bondi radii.
///
/// 0.7 puts O-O at 2.13, O-H at 1.83 and H-H at 1.54 Angstrom, which is about
/// where the first peak of a real liquid's pair distribution starts rather
/// than where it is forbidden. Anything much larger cannot reach liquid
/// density at all; anything much smaller lets molecules interpenetrate and
/// hands the minimizer a geometry it has to climb out of.
const CONTACT_FRACTION: f64 = 0.7;

/// Per-pair minimum distances for the elements present, indexed the same way
/// as the element list. Computed once: the clash test runs millions of times.
fn contact_table(elements: &[String]) -> Result<Vec<f64>> {
    elements
        .iter()
        .map(|e| crate::solvation::bondi_radius(e).map(|r| CONTACT_FRACTION * r))
        .collect()
}

fn rotate(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let [x, y, z, w] = q;
    let (xx, yy, zz) = (x * x, y * y, z * z);
    let (xy, xz, yz, wx, wy, wz) = (x * y, x * z, y * z, w * x, w * y, w * z);
    [
        (1.0 - 2.0 * (yy + zz)) * v[0] + 2.0 * (xy - wz) * v[1] + 2.0 * (xz + wy) * v[2],
        2.0 * (xy + wz) * v[0] + (1.0 - 2.0 * (xx + zz)) * v[1] + 2.0 * (yz - wx) * v[2],
        2.0 * (xz - wy) * v[0] + 2.0 * (yz + wx) * v[1] + (1.0 - 2.0 * (xx + yy)) * v[2],
    ]
}

/// Appends `placement.count` solvent molecules to `solute_x` (bohr) and
/// returns the full geometry with their elements appended to `elements`, in
/// template site order so the topology can be read off consecutively.
pub fn place_solvent(
    solute_elements: &[String],
    solute_x: &[f64],
    placement: &SolventPlacement,
) -> Result<(Vec<String>, Vec<f64>)> {
    // An empty solute is allowed: it is how a box or droplet of pure solvent
    // is built, with no quantum region at all.
    if solute_x.len() != 3 * solute_elements.len() {
        bail!("solute geometry and elements disagree");
    }
    if let Some(cell) = placement.cell {
        return place_in_cell(solute_elements, solute_x, placement, cell);
    }
    let (template_elements, template, _) = SolventModel::reference_molecule(&placement.solvent)?;
    let n_solute = solute_elements.len();
    // The placement sphere is centred on the solute, or on the origin when
    // there is no solute. Dividing by a zero atom count would give NaN
    // coordinates and a box full of nothing.
    let mut centre = [0.0; 3];
    if n_solute > 0 {
        for i in 0..n_solute {
            for k in 0..3 {
                centre[k] += solute_x[3 * i + k];
            }
        }
        centre.iter_mut().for_each(|v| *v /= n_solute as f64);
    }

    let mut rng = StdRng::seed_from_u64(placement.seed);
    let mut x = solute_x.to_vec();
    let mut elements = solute_elements.to_vec();
    let min2 = placement.contact_distance * placement.contact_distance;

    for molecule in 0..placement.count {
        let mut placed = false;
        for _ in 0..placement.max_attempts {
            let origin = match placement.cell {
                // Uniform in the box.
                Some(cell) => {
                    let l = cell.length();
                    [rng.gen::<f64>() * l, rng.gen::<f64>() * l, rng.gen::<f64>() * l]
                }
                // Uniform in the sphere.
                None => {
                    let dir = {
                        let v: [f64; 3] =
                            [rng.gen::<f64>() - 0.5, rng.gen::<f64>() - 0.5, rng.gen::<f64>() - 0.5];
                        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                        if n == 0.0 {
                            continue;
                        }
                        [v[0] / n, v[1] / n, v[2] / n]
                    };
                    let r = placement.radius * rng.gen::<f64>().cbrt();
                    [centre[0] + r * dir[0], centre[1] + r * dir[1], centre[2] + r * dir[2]]
                }
            };
            let q = random_unit_quaternion(&mut rng);
            let candidate: Vec<[f64; 3]> = template
                .iter()
                .map(|t| {
                    let v = rotate(q, *t);
                    [origin[0] + v[0], origin[1] + v[1], origin[2] + v[2]]
                })
                .collect();
            let clashes = candidate.iter().any(|c| {
                (0..x.len() / 3).any(|i| {
                    let mut d = [c[0] - x[3 * i], c[1] - x[3 * i + 1], c[2] - x[3 * i + 2]];
                    // Across a periodic face a pair can look far apart while
                    // being adjacent, so contacts are judged on the image.
                    if let Some(cell) = placement.cell {
                        d = cell.minimum_image(d);
                    }
                    d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < min2
                })
            });
            if clashes {
                continue;
            }
            for (atom, c) in candidate.iter().enumerate() {
                x.extend_from_slice(c);
                elements.push(template_elements[atom].clone());
            }
            placed = true;
            break;
        }
        if !placed {
            bail!(
                "could not place {} molecule {} of {} in a {} of {:.2} bohr after {} attempts; enlarge it",
                placement.solvent,
                molecule + 1,
                placement.count,
                if placement.cell.is_some() { "cell" } else { "sphere of radius" },
                placement.radius,
                placement.max_attempts
            );
        }
    }
    Ok((elements, x))
}

/// Fills a periodic cell at the solvent's liquid density.
///
/// Molecules are seeded on a cubic grid inside the cell, one per site, in a
/// shuffled order and with a random orientation and a small jitter. The grid
/// is what makes liquid density reachable: at that density random sequential
/// insertion jams with the box perhaps two-thirds full, whereas a grid whose
/// spacing is set by the density holds exactly as many molecules as belong
/// there. The result is not an equilibrated liquid -- it is a lattice of
/// randomly turned molecules -- but it is at the right density and free of
/// overlaps, which is all a starting configuration has to be. The minimization
/// and the constant-pressure phase that follow are what make it a liquid.
///
/// The grid site is the molecule's first template atom, which for water is the
/// oxygen and for the organic templates a carbon. That is deliberate: it puts
/// the heavy atoms, which carry the Lennard-Jones interaction, at the spacing
/// the density implies, and leaves the hydrogens to the orientation search.
fn place_in_cell(
    solute_elements: &[String],
    solute_x: &[f64],
    placement: &SolventPlacement,
    cell: PeriodicCell,
) -> Result<(Vec<String>, Vec<f64>)> {
    let (template_elements, template, _) = SolventModel::reference_molecule(&placement.solvent)?;
    let mut rng = StdRng::seed_from_u64(placement.seed);
    let mut x = solute_x.to_vec();
    let mut elements = solute_elements.to_vec();
    let mut radii = contact_table(solute_elements)?;
    let template_radii = contact_table(&template_elements)?;

    // A grid with at least as many sites as molecules, plus room for the ones
    // the solute blocks. Grown rather than guessed: how many sites the solute
    // covers depends on its shape.
    let mut divisions = (placement.count as f64).cbrt().ceil().max(1.0) as usize;
    loop {
        let spacing = cell.length() / divisions as f64;
        let jitter = 0.15 * spacing;
        let mut sites: Vec<[f64; 3]> = Vec::with_capacity(divisions.pow(3));
        for a in 0..divisions {
            for b in 0..divisions {
                for c in 0..divisions {
                    sites.push([
                        (a as f64 + 0.5) * spacing,
                        (b as f64 + 0.5) * spacing,
                        (c as f64 + 0.5) * spacing,
                    ]);
                }
            }
        }
        // Shuffle so that a box which is not exactly full is filled evenly
        // rather than from one corner outwards.
        for i in (1..sites.len()).rev() {
            sites.swap(i, rng.gen_range(0..=i));
        }

        let mut placed = 0usize;
        for site in &sites {
            if placed == placement.count {
                break;
            }
            let mut accepted = None;
            for _ in 0..placement.max_attempts.min(200) {
                let q = random_unit_quaternion(&mut rng);
                let origin = [
                    site[0] + jitter * (rng.gen::<f64>() - 0.5) * 2.0,
                    site[1] + jitter * (rng.gen::<f64>() - 0.5) * 2.0,
                    site[2] + jitter * (rng.gen::<f64>() - 0.5) * 2.0,
                ];
                let candidate: Vec<[f64; 3]> = template
                    .iter()
                    .map(|t| {
                        let v = rotate(q, *t);
                        [origin[0] + v[0], origin[1] + v[1], origin[2] + v[2]]
                    })
                    .collect();
                let clashes = candidate.iter().enumerate().any(|(site_index, c)| {
                    (0..x.len() / 3).any(|i| {
                        let d = cell.minimum_image([c[0] - x[3 * i], c[1] - x[3 * i + 1], c[2] - x[3 * i + 2]]);
                        let minimum = template_radii[site_index] + radii[i];
                        d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < minimum * minimum
                    })
                });
                if !clashes {
                    accepted = Some(candidate);
                    break;
                }
            }
            if let Some(candidate) = accepted {
                for (site_index, c) in candidate.iter().enumerate() {
                    x.extend_from_slice(c);
                    elements.push(template_elements[site_index].clone());
                    radii.push(template_radii[site_index]);
                }
                placed += 1;
            }
        }
        if placed == placement.count {
            return Ok((elements, x));
        }
        // Not every site took a molecule -- the solute covers some of them --
        // so the grid is refined to offer more. This is a trade: a finer grid
        // has more sites but a shorter spacing, so the ones finally used sit
        // closer together. It converges because the solute blocks a fixed
        // volume while the site count grows as the cube of the division,
        // and the clash test keeps the result honest either way.
        //
        // Undo this attempt rather than keep a partly filled box, so the
        // retry starts from the solute alone.
        x.truncate(solute_x.len());
        elements.truncate(solute_elements.len());
        radii.truncate(solute_elements.len());
        divisions += 1;
        if divisions > 4 * (placement.count as f64).cbrt().ceil() as usize + 8 {
            bail!(
                "could not fit {} {} molecules into a {:.2} Angstrom cell: {} of them went in. \
                 The box is too small for that many molecules of this solvent",
                placement.count,
                placement.solvent,
                cell.length() * 0.529_177_210_903,
                placed
            );
        }
    }
}
