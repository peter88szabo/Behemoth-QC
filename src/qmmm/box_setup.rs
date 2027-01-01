//! Sizing a periodic box and filling it.
//!
//! Two ways to set a cell up, and they are the same relation solved for
//! different unknowns:
//!
//! ```text
//! V_box = N v_solvent + V_solute
//! ```
//!
//! * give the **number of solvent molecules** and the box length follows;
//! * give the **box length** and the number of molecules follows.
//!
//! Because it is one equation either way, the two round-trip: sizing a box for
//! `N` molecules and then asking how many molecules that box holds returns
//! `N`. A test asserts it.
//!
//! `v_solvent` is the solvent's own molecular volume in the liquid, which the
//! force-field libraries carry. `V_solute` is the volume the solute displaces,
//! and that needs computing rather than guessing -- see [`solute_volume`].

use anyhow::{ensure, Result};

use crate::solvation::bondi_radius;

use super::solvent::SolventModel;

const ANGSTROM_CUBED_TO_BOHR_CUBED: f64 =
    1.0 / (0.529_177_210_903 * 0.529_177_210_903 * 0.529_177_210_903);

/// Volume displaced by the solute, bohr^3: the volume of the *union* of its
/// van der Waals spheres.
///
/// The union matters. Summing the spheres would double-count every overlap,
/// which for a bonded molecule is most of them -- propanal's spheres sum to
/// nearly twice the volume they actually enclose. The union has no closed
/// form for arbitrary overlaps, so it is sampled: points are drawn in the
/// bounding box and the fraction falling inside any sphere gives the volume.
/// A fixed seed makes it reproducible, and the error falls as one over the
/// square root of the sample count, so 200000 samples give about three
/// figures, far finer than the density assumption it feeds.
pub fn solute_volume(elements: &[String], x: &[f64]) -> Result<f64> {
    // No solute displaces no volume; the Monte Carlo below would have no
    // bounding box to sample.
    if elements.is_empty() {
        return Ok(0.0);
    }
    ensure!(
        x.len() == 3 * elements.len() && !elements.is_empty(),
        "solute geometry and element list disagree"
    );
    let radii: Vec<f64> = elements.iter().map(|e| bondi_radius(e)).collect::<Result<_>>()?;
    let mut low = [f64::INFINITY; 3];
    let mut high = [f64::NEG_INFINITY; 3];
    for (i, &r) in radii.iter().enumerate() {
        for k in 0..3 {
            low[k] = low[k].min(x[3 * i + k] - r);
            high[k] = high[k].max(x[3 * i + k] + r);
        }
    }
    let extent = [high[0] - low[0], high[1] - low[1], high[2] - low[2]];
    let box_volume = extent[0] * extent[1] * extent[2];

    // A small deterministic generator: this needs to be reproducible and
    // cheap, not statistically pristine.
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    const SAMPLES: usize = 200_000;
    let mut inside = 0usize;
    for _ in 0..SAMPLES {
        let p = [
            low[0] + extent[0] * next(),
            low[1] + extent[1] * next(),
            low[2] + extent[2] * next(),
        ];
        let covered = radii.iter().enumerate().any(|(i, &r)| {
            let d = [p[0] - x[3 * i], p[1] - x[3 * i + 1], p[2] - x[3 * i + 2]];
            d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < r * r
        });
        if covered {
            inside += 1;
        }
    }
    Ok(box_volume * inside as f64 / SAMPLES as f64)
}

/// How the periodic cell is to be sized.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BoxRequest {
    /// Place this many solvent molecules; the box length follows from the
    /// solvent's liquid density and the solute's volume.
    Molecules(usize),
    /// Use this box length in bohr; the number of molecules follows.
    Length(f64),
}

/// A sized cell and the number of molecules that fill it.
#[derive(Clone, Copy, Debug)]
pub struct BoxPlan {
    pub length: f64,
    pub molecules: usize,
    /// Volume displaced by the solute, bohr^3.
    pub solute_volume: f64,
    /// The solvent's molecular volume in the liquid, bohr^3.
    pub molecular_volume: f64,
}

impl BoxPlan {
    /// Density actually achieved, molecules per bohr^3 of free volume.
    pub fn solvent_number_density(&self) -> f64 {
        self.molecules as f64 / (self.length.powi(3) - self.solute_volume).max(f64::MIN_POSITIVE)
    }
}

/// Resolves a box request into a concrete length and molecule count.
pub fn plan_box(solvent: &str, request: BoxRequest, solute_volume: f64) -> Result<BoxPlan> {
    let (_, _, molecular_volume_angstrom) = SolventModel::reference_molecule(solvent)?;
    let molecular_volume = molecular_volume_angstrom * ANGSTROM_CUBED_TO_BOHR_CUBED;
    ensure!(solute_volume >= 0.0, "the solute volume cannot be negative");
    match request {
        BoxRequest::Molecules(count) => {
            ensure!(count >= 1, "a periodic box needs at least one solvent molecule");
            let volume = molecular_volume * count as f64 + solute_volume;
            Ok(BoxPlan {
                length: volume.cbrt(),
                molecules: count,
                solute_volume,
                molecular_volume,
            })
        }
        BoxRequest::Length(length) => {
            ensure!(length > 0.0, "a periodic box needs a positive length, got {length}");
            let free = length.powi(3) - solute_volume;
            ensure!(
                free > molecular_volume,
                "a box of {:.2} bohr has {:.1} bohr^3 free after the solute, which does not hold \\
                 even one {solvent} molecule at {:.1} bohr^3; enlarge the box",
                length,
                free,
                molecular_volume
            );
            Ok(BoxPlan {
                length,
                molecules: (free / molecular_volume).round().max(1.0) as usize,
                solute_volume,
                molecular_volume,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ANGSTROM: f64 = 1.0 / 0.529_177_210_903;

    fn propanal() -> (Vec<String>, Vec<f64>) {
        let atoms: &[(&str, [f64; 3])] = &[
            ("C", [-1.385370, 0.268065, 0.0]),
            ("O", [-1.385370, 1.478065, 0.0]),
            ("C", [-0.147048, -0.576661, 0.0]),
            ("H", [-2.344926, -0.285935, 0.0]),
            ("C", [1.145089, 0.237041, 0.0]),
            ("H", [-0.144675, -1.221809, 0.884762]),
            ("H", [-0.144675, -1.221809, -0.884762]),
            ("H", [2.014541, -0.425304, 0.0]),
            ("H", [1.196217, 0.874173, 0.886622]),
            ("H", [1.196217, 0.874173, -0.886622]),
        ];
        (
            atoms.iter().map(|(e, _)| e.to_string()).collect(),
            atoms.iter().flat_map(|(_, p)| p.iter().map(|v| v * ANGSTROM)).collect(),
        )
    }

    /// The union is much smaller than the sum of the spheres, which is the
    /// whole reason for sampling it rather than adding radii up.
    #[test]
    fn the_solute_volume_is_the_union_not_the_sum_of_its_spheres() {
        let (elements, x) = propanal();
        let volume = solute_volume(&elements, &x).unwrap();
        let summed: f64 = elements
            .iter()
            .map(|e| {
                let r = bondi_radius(e).unwrap();
                4.0 / 3.0 * std::f64::consts::PI * r * r * r
            })
            .sum();
        assert!(volume > 0.0);
        assert!(
            volume < 0.75 * summed,
            "a bonded molecule's spheres overlap heavily: union {volume:.1} against sum {summed:.1}"
        );
        // Propanal occupies roughly 90 cubic Angstrom of van der Waals volume.
        let angstrom3 = volume / ANGSTROM.powi(3);
        assert!((60.0..120.0).contains(&angstrom3), "propanal came out at {angstrom3:.1} A^3");
        // And it is reproducible.
        assert!((solute_volume(&elements, &x).unwrap() - volume).abs() < 1e-12);
    }

    /// The two ways of asking are one equation, so they must round-trip.
    #[test]
    fn sizing_by_count_and_by_length_are_inverse() {
        let (elements, x) = propanal();
        let v = solute_volume(&elements, &x).unwrap();
        for count in [20, 64, 216] {
            let by_count = plan_box("water", BoxRequest::Molecules(count), v).unwrap();
            let by_length = plan_box("water", BoxRequest::Length(by_count.length), v).unwrap();
            assert_eq!(
                by_length.molecules, count,
                "a box sized for {count} molecules should hold {count}, not {}",
                by_length.molecules
            );
        }
    }

    #[test]
    fn a_box_sized_for_water_has_the_right_density() {
        // 216 waters and no solute is the classic 18.65 A box.
        let plan = plan_box("water", BoxRequest::Molecules(216), 0.0).unwrap();
        let side = plan.length / ANGSTROM;
        assert!((side - 18.65).abs() < 0.02, "got {side:.3} A");
        // Adding a solute must make the box larger, not smaller.
        let (elements, x) = propanal();
        let v = solute_volume(&elements, &x).unwrap();
        let with_solute = plan_box("water", BoxRequest::Molecules(216), v).unwrap();
        assert!(with_solute.length > plan.length);
    }

    #[test]
    fn a_box_too_small_to_hold_anything_is_rejected() {
        let tiny = plan_box("water", BoxRequest::Length(1.0), 0.0);
        assert!(tiny.is_err(), "a 1 bohr box cannot hold a water molecule");
        assert!(plan_box("water", BoxRequest::Molecules(0), 0.0).is_err());
        // Hexane molecules are far larger, so the same box holds fewer.
        let l = plan_box("water", BoxRequest::Molecules(216), 0.0).unwrap().length;
        let waters = plan_box("water", BoxRequest::Length(l), 0.0).unwrap().molecules;
        let hexanes = plan_box("hexane", BoxRequest::Length(l), 0.0).unwrap().molecules;
        assert!(hexanes < waters, "hexane is bulkier: {hexanes} against {waters}");
    }
}
