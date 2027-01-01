//! A cubic periodic cell.
//!
//! The simulation box is a cube of side `L` repeated infinitely in all three
//! directions. Two operations follow from that and are all the rest of the
//! code needs.
//!
//! **Minimum image.** The interaction between two sites is taken with the
//! nearest periodic image of the second, so a displacement is folded into
//! `[-L/2, L/2)` in each direction. This is only single-valued when the
//! interaction range is at most `L/2`, which is why cutoffs are capped there.
//!
//! **Wrapping, by molecule and not by atom.** A molecule that straddles a face
//! must not be cut in half: if its atoms were wrapped individually its bonds
//! would suddenly span the box. Whole molecules are therefore translated
//! together, positioned by their first site, which leaves every intramolecular
//! term -- bonds, angles, torsions, the scaled pairs -- free of any
//! minimum-image logic at all. It also means a written trajectory shows intact
//! molecules rather than fragments.

use anyhow::{ensure, Result};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PeriodicCell {
    /// Box length, bohr.
    length: f64,
}

impl PeriodicCell {
    pub fn cubic(length: f64) -> Result<Self> {
        ensure!(length > 0.0 && length.is_finite(), "a periodic cell needs a positive length, got {length}");
        Ok(Self { length })
    }

    pub fn length(&self) -> f64 {
        self.length
    }

    pub fn volume(&self) -> f64 {
        self.length.powi(3)
    }

    /// The largest interaction range the minimum-image convention supports.
    pub fn maximum_cutoff(&self) -> f64 {
        0.5 * self.length
    }

    /// Folds a displacement onto its nearest periodic image.
    #[inline]
    pub fn minimum_image(&self, d: [f64; 3]) -> [f64; 3] {
        let l = self.length;
        let mut out = [0.0; 3];
        for k in 0..3 {
            out[k] = d[k] - l * (d[k] / l).round();
        }
        out
    }

    /// Minimum-image separation of two sites of a flat geometry.
    #[inline]
    pub fn separation(&self, x: &[f64], i: usize, j: usize) -> [f64; 3] {
        self.minimum_image([
            x[3 * i] - x[3 * j],
            x[3 * i + 1] - x[3 * j + 1],
            x[3 * i + 2] - x[3 * j + 2],
        ])
    }

    /// Translates each molecule as a rigid unit so that its first site lies in
    /// `[0, L)`, leaving the molecule itself intact.
    pub fn wrap_molecules(&self, x: &mut [f64], molecules: &[Vec<usize>]) {
        let l = self.length;
        for atoms in molecules {
            let Some(&first) = atoms.first() else { continue };
            let mut shift = [0.0; 3];
            for k in 0..3 {
                let p = x[3 * first + k];
                shift[k] = -l * (p / l).floor();
            }
            if shift.iter().all(|s| *s == 0.0) {
                continue;
            }
            for &atom in atoms {
                for k in 0..3 {
                    x[3 * atom + k] += shift[k];
                }
            }
        }
    }

    /// The side of a cube holding `count` molecules of the given molecular
    /// volume, plus an allowance for a solute.
    pub fn for_density(molecular_volume: f64, count: usize, solute_volume: f64) -> Result<Self> {
        let volume = molecular_volume * count as f64 + solute_volume;
        Self::cubic(volume.cbrt())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minimum_image_folds_into_the_half_box() {
        let cell = PeriodicCell::cubic(10.0).unwrap();
        for (input, expected) in [
            ([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
            ([6.0, 0.0, 0.0], [-4.0, 0.0, 0.0]),
            ([-6.0, 0.0, 0.0], [4.0, 0.0, 0.0]),
            ([11.0, -13.0, 27.0], [1.0, -3.0, -3.0]),
        ] {
            let got = cell.minimum_image(input);
            for k in 0..3 {
                assert!((got[k] - expected[k]).abs() < 1e-12, "{input:?} -> {got:?}, expected {expected:?}");
            }
        }
        // Every folded component must lie within half a box.
        for d in [[4.99, -5.01, 15.0], [-100.0, 100.0, 0.0]] {
            for c in cell.minimum_image(d) {
                assert!(c.abs() <= cell.maximum_cutoff() + 1e-12, "{c} exceeds L/2");
            }
        }
    }

    /// The point of wrapping whole molecules: a molecule straddling a face
    /// keeps its internal geometry exactly.
    #[test]
    fn wrapping_moves_molecules_without_deforming_them() {
        fn internal_distances(x: &[f64]) -> Vec<f64> {
            let n = x.len() / 3;
            let mut out = Vec::new();
            for i in 0..n {
                for j in (i + 1)..n {
                    let d = [
                        x[3 * i] - x[3 * j],
                        x[3 * i + 1] - x[3 * j + 1],
                        x[3 * i + 2] - x[3 * j + 2],
                    ];
                    out.push((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt());
                }
            }
            out
        }
        let cell = PeriodicCell::cubic(10.0).unwrap();
        // A three-site molecule sitting across the x = 10 face.
        let mut x: Vec<f64> = vec![10.3, 1.0, 1.0, 9.6, 1.0, 1.0, 10.3, 1.9, 1.0];
        let before = internal_distances(&x);
        cell.wrap_molecules(&mut x, &[vec![0, 1, 2]]);
        let after = internal_distances(&x);
        for (a, b) in before.iter().zip(&after) {
            assert!((a - b).abs() < 1e-14, "wrapping changed an internal distance");
        }
        assert!((x[0] - 0.3).abs() < 1e-12, "the leading site should land in [0, L)");
        assert!(
            (x[3] - (-0.4)).abs() < 1e-12,
            "its partner must follow it rather than be wrapped on its own"
        );
        // A molecule already inside is left exactly alone.
        let mut inside: Vec<f64> = vec![1.0, 2.0, 3.0, 1.5, 2.0, 3.0];
        let copy = inside.clone();
        cell.wrap_molecules(&mut inside, &[vec![0, 1]]);
        assert_eq!(inside, copy);
    }

    #[test]
    fn a_box_is_sized_from_the_liquid_density() {
        // 216 waters at 30 cubic Angstrom each: 6480 A^3, so an 18.65 A box.
        const ANGSTROM: f64 = 1.0 / 0.529_177_210_903;
        let cell = PeriodicCell::for_density(30.0 * ANGSTROM.powi(3), 216, 0.0).unwrap();
        let side_angstrom = cell.length() / ANGSTROM;
        assert!((side_angstrom - 6480f64.cbrt()).abs() < 1e-9, "got {side_angstrom} A");
        assert!(PeriodicCell::cubic(-1.0).is_err());
    }
}
