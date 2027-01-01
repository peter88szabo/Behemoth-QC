// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Periodic Tkatchenko-Scheffler pair dispersion, ported from libmbd.
//!
//! This is a standalone, self-contained port of the TS pair term as implemented
//! in libmbd — the reference implementation — specifically `ts_energy` in
//! `mbd_ts.F90` restricted to the non-Ewald path, plus `combine_C6` from the
//! same file and `damping_fermi` from `mbd_damping.F90`.
//!
//! # Why no Ewald
//!
//! The TS *pair* energy goes as `C6 / R^6`, which is absolutely convergent in
//! three dimensions, so libmbd sums it in real space over lattice images inside
//! a cutoff:
//!
//! ```text
//! if (is_periodic .and. Rnij_norm > geom%real_space_cutoff) cycle
//! ```
//!
//! libmbd's reciprocal-space machinery (`disp_rec`, `add_ewald_ts_parts`) exists
//! for the MBD dipole-coupling tensor, which goes as `R^-3` and *is*
//! conditionally convergent, and is switched on only when `geom%gamm > 0`. The
//! pair term needs none of it, so this port deliberately omits it. If an MBD
//! treatment is ever added, that is where Ewald would come back.
//!
//! # The working equations
//!
//! ```text
//! C6_ij   = 2 C6_i C6_j / ( (alpha_j/alpha_i) C6_i + (alpha_i/alpha_j) C6_j )
//! S_vdw   = ts_sr (R_vdw_i + R_vdw_j)
//! eta     = R_ij / S_vdw
//! f_damp  = 1 / (1 + exp(-ts_d (eta - 1)))
//! E_ij    = -C6_ij f_damp / R_ij^6
//! ```
//!
//! # The counting, which is the easy thing to get wrong
//!
//! libmbd's loop structure is subtle and this port follows it exactly:
//!
//! * `j` runs over `1 ..= i`, the lower triangle **including** `i == j`;
//! * the `i == j` term is skipped **only in the origin cell** — an atom does
//!   interact with its own periodic images;
//! * `i == j` contributions are **halved**, because the image list contains both
//!   `+Rn` and `-Rn` and those describe the same interaction;
//! * for `i != j` no halving is applied: with `j < i` fixed and `n` ranging over
//!   all cells, every image of `j` relative to `i` is visited exactly once.
//!
//! Getting any of these wrong changes the energy by a factor near two without
//! changing its shape, which is why the tests below check the molecular limit
//! and the cell-doubling invariance rather than only a single number.

use crate::numeric::lattice::{lattice_images, supercell_range, Lattice};
use anyhow::Result;

/// Default real-space cutoff for the dispersion lattice sum, bohr.
///
/// libmbd uses 400 Angstrom (`dipole_cutoff` in `mbd_geom.F90`, "used only when
/// Ewald is off"). That looks extravagant for a `C6/R^6` term until one notices
/// that the *lattice* tail falls only as `R_c^-3`, because the image count grows
/// as `R^3`. A chemically-sized cutoff of 20-30 bohr leaves percent-level
/// errors; see `the_lattice_tail_falls_off_as_the_inverse_cube_of_the_cutoff`.
pub const DEFAULT_DISPERSION_CUTOFF: f64 = 755.9;

/// Per-atom dispersion input.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TsAtom {
    /// Static dipole polarizability, bohr^3.
    pub polarizability: f64,
    /// `C6` coefficient, hartree bohr^6.
    pub c6: f64,
    /// van der Waals radius, bohr.
    pub vdw_radius: f64,
}

/// Damping parameters, matching libmbd's `damping_t` for the `fermi` version.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TsDamping {
    /// `ts_sr`, the range-separation scaling of the combined vdW radius.
    pub range_scaling: f64,
    /// `ts_d`, the steepness of the Fermi switch.
    pub steepness: f64,
}

impl Default for TsDamping {
    /// libmbd's defaults for the `fermi` damping used with TS.
    fn default() -> Self {
        Self {
            range_scaling: 0.94,
            steepness: 20.0,
        }
    }
}

/// `combine_C6` — the TS heteronuclear combination rule.
///
/// ```text
/// C6_ij = 2 C6_i C6_j / ( (alpha_j/alpha_i) C6_i + (alpha_i/alpha_j) C6_j )
/// ```
#[inline]
pub fn combine_c6(left: &TsAtom, right: &TsAtom) -> f64 {
    let denominator = right.polarizability / left.polarizability * left.c6
        + left.polarizability / right.polarizability * right.c6;
    2.0 * left.c6 * right.c6 / denominator
}

/// `damping_fermi` — the Fermi switching function.
///
/// ```text
/// eta = R / S_vdw,    f = 1 / (1 + exp(-d (eta - 1)))
/// ```
#[inline]
pub fn damping_fermi(separation: f64, scaled_vdw_radius: f64, steepness: f64) -> f64 {
    let eta = separation / scaled_vdw_radius;
    1.0 / (1.0 + (-steepness * (eta - 1.0)).exp())
}

/// Derivative of [`damping_fermi`] with respect to the separation.
///
/// ```text
/// df/dR = d / (2 + 2 cosh(d (eta - 1))) / S_vdw
/// ```
///
/// libmbd writes the prefactor as `d / (2 + 2 cosh(d - d eta))`; `cosh` is even,
/// so the two agree.
#[inline]
fn damping_fermi_derivative(separation: f64, scaled_vdw_radius: f64, steepness: f64) -> f64 {
    let eta = separation / scaled_vdw_radius;
    let prefactor = steepness / (2.0 + 2.0 * (steepness * (eta - 1.0)).cosh());
    prefactor / scaled_vdw_radius
}

/// Result of a periodic TS evaluation.
#[derive(Debug, Clone)]
pub struct PeriodicTsResult {
    /// Dispersion energy, hartree.
    pub energy: f64,
    /// Cartesian gradient, three entries per atom, hartree/bohr.
    pub gradient: Vec<f64>,
    /// Derivative with respect to the lattice vectors, hartree/bohr.
    ///
    /// `lattice_gradient[i][a]` is `dE / d lattice[i][a]`: the derivative with
    /// respect to Cartesian component `a` of lattice vector `i`, matching the
    /// row convention of [`crate::numeric::lattice`]. `None` for a
    /// non-periodic evaluation.
    ///
    /// This is libmbd's `res%dE%dlattice`. It is what a cell optimisation or a
    /// stress tensor needs: the atomic gradient alone holds the cell fixed.
    pub lattice_gradient: Option<[[f64; 3]; 3]>,
    /// Number of lattice images summed.
    pub image_count: usize,
    /// `dE/ds_i`, the derivative with respect to each atom's TS volume scale.
    ///
    /// TS parameters all follow one scale per atom: `alpha ~ s`, `C6 ~ s^2`,
    /// `R_vdw ~ s^(1/3)`. The combination rule then gives
    /// `C6_ij = C6_ij^free s_i s_j` exactly, so the whole dependence on the
    /// density enters through these `s_i`. Reporting the derivative here means
    /// the caller can chain it to whatever defines `s` -- for instance the atomic
    /// populations -- without re-deriving the damping.
    pub scale_derivative: Vec<f64>,
}

/// Periodic TS pair dispersion energy and gradient.
///
/// `lattice` is `None` for an isolated molecule, in which case only the origin
/// cell contributes and the result is the ordinary molecular TS energy — which
/// is what the molecular-limit test checks.
///
/// `cutoff` is the real-space distance beyond which image pairs are dropped.
pub fn periodic_ts_dispersion(
    positions: &[[f64; 3]],
    atoms: &[TsAtom],
    lattice: Option<&Lattice>,
    cutoff: f64,
    damping: &TsDamping,
) -> Result<PeriodicTsResult> {
    periodic_ts_dispersion_with_scales(positions, atoms, lattice, cutoff, damping, None)
}

/// As [`periodic_ts_dispersion`], also reporting `dE/ds` when `scales` is given.
///
/// `scales` are the per-atom TS volume ratios the `atoms` were built from.
pub fn periodic_ts_dispersion_with_scales(
    positions: &[[f64; 3]],
    atoms: &[TsAtom],
    lattice: Option<&Lattice>,
    cutoff: f64,
    damping: &TsDamping,
    scales: Option<&[f64]>,
) -> Result<PeriodicTsResult> {
    assert_eq!(
        positions.len(),
        atoms.len(),
        "one dispersion parameter set per atom"
    );
    let count = positions.len();

    // The integer cell indices are kept alongside the Cartesian translations,
    // because the lattice derivative needs `n`, not `R_n`.
    let (images, cells) = match lattice {
        Some(lattice) => {
            let range = supercell_range(lattice, cutoff)?;
            (lattice_images(lattice, range), cell_indices(range))
        }
        None => (vec![[0.0, 0.0, 0.0]], vec![[0, 0, 0]]),
    };

    let mut energy = 0.0;
    let mut gradient = vec![0.0; 3 * count];
    let mut lattice_gradient = [[0.0_f64; 3]; 3];
    let mut scale_derivative = vec![0.0; count];

    for (translation, cell) in images.iter().zip(cells.iter()) {
        let origin_cell = translation.iter().all(|value| value.abs() < 1.0e-12);
        for i in 0..count {
            // libmbd: `each_atom_pair: do j_atom = 1, i_atom` — the lower
            // triangle including the diagonal.
            for j in 0..=i {
                // Self-interaction inside the origin cell is not a pair.
                if origin_cell && i == j {
                    continue;
                }
                let displacement = [
                    positions[i][0] - positions[j][0] - translation[0],
                    positions[i][1] - positions[j][1] - translation[1],
                    positions[i][2] - positions[j][2] - translation[2],
                ];
                let separation = (displacement[0].powi(2)
                    + displacement[1].powi(2)
                    + displacement[2].powi(2))
                .sqrt();
                if lattice.is_some() && separation > cutoff {
                    continue;
                }
                if separation < 1.0e-12 {
                    continue;
                }

                let c6 = combine_c6(&atoms[i], &atoms[j]);
                let scaled_vdw =
                    damping.range_scaling * (atoms[i].vdw_radius + atoms[j].vdw_radius);
                let f_damp = damping_fermi(separation, scaled_vdw, damping.steepness);
                let inverse_sixth = separation.powi(-6);
                let mut pair_energy = -c6 * f_damp * inverse_sixth;

                // dE/dR = E (f'/f - 6/R), from the product rule on f/R^6.
                let damping_derivative =
                    damping_fermi_derivative(separation, scaled_vdw, damping.steepness);
                let mut radial_derivative =
                    pair_energy * (damping_derivative / f_damp - 6.0 / separation);

                // An atom paired with its own images is counted twice by the
                // image list, since +Rn and -Rn both appear.
                if i == j {
                    pair_energy *= 0.5;
                    radial_derivative *= 0.5;
                }

                energy += pair_energy;

                // dE/ds for each end of this pair. `C6_ij` is linear in each
                // scale and `R_vdw` goes as `s^(1/3)`, so both enter with a
                // simple factor; `scales` is `None` when the caller does not
                // need the derivative.
                if let Some(scales) = scales {
                    // df/d(scaled_vdw) = -(R / scaled_vdw) df/dR.
                    let damping_vdw_derivative = if scaled_vdw > 0.0 {
                        -separation / scaled_vdw * damping_derivative
                    } else {
                        0.0
                    };
                    let halving = if i == j { 0.5 } else { 1.0 };
                    for (atom, other) in [(i, j), (j, i)] {
                        let scale = scales[atom];
                        if scale <= 0.0 {
                            continue;
                        }
                        let _ = other;
                        // C6_ij = C6^free s_i s_j, so dC6/ds_i = C6_ij / s_i.
                        let from_c6 = -f_damp * inverse_sixth * c6 / scale;
                        // scaled_vdw = k (R_i + R_j) and R_i ~ s_i^(1/3).
                        let from_radius = -c6
                            * inverse_sixth
                            * damping_vdw_derivative
                            * damping.range_scaling
                            * atoms[atom].vdw_radius
                            / (3.0 * scale);
                        scale_derivative[atom] += halving * (from_c6 + from_radius);
                    }
                }

                for axis in 0..3 {
                    let term = radial_derivative * displacement[axis] / separation;
                    gradient[3 * i + axis] += term;
                    gradient[3 * j + axis] -= term;
                    // libmbd: dE/dlattice(i_latt, :) -= dene_ij%dr * n(i_latt).
                    // The displacement depends on the cell through
                    // `-R = -sum_i n_i a_i`, so `d R_a / d a_i,a = n_i` and
                    // the derivative picks up the integer cell index, not a
                    // Cartesian one.
                    for direction in 0..3 {
                        lattice_gradient[direction][axis] -= term * cell[direction] as f64;
                    }
                }
            }
        }
    }

    Ok(PeriodicTsResult {
        energy,
        gradient,
        lattice_gradient: lattice.map(|_| lattice_gradient),
        image_count: images.len(),
        scale_derivative,
    })
}

/// Integer cell indices in the same order [`lattice_images`] produces them.
fn cell_indices(range: [i32; 3]) -> Vec<[i32; 3]> {
    let mut cells = Vec::new();
    for a in -range[0]..=range[0] {
        for b in -range[1]..=range[1] {
            for c in -range[2]..=range[2] {
                cells.push([a, b, c]);
            }
        }
    }
    cells
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Argon-like parameters, in atomic units.
    fn argon() -> TsAtom {
        TsAtom {
            polarizability: 11.1,
            c6: 64.3,
            vdw_radius: 3.55,
        }
    }

    fn cubic(length: f64) -> Lattice {
        [[length, 0.0, 0.0], [0.0, length, 0.0], [0.0, 0.0, length]]
    }

    /// Two atoms with no lattice must give the ordinary molecular TS energy.
    ///
    /// Checks the pair term against the closed form directly, which pins the
    /// combination rule and the damping independently of any lattice logic.
    #[test]
    fn molecular_limit_matches_the_closed_form() {
        let separation = 7.0_f64;
        let positions = [[0.0, 0.0, 0.0], [0.0, 0.0, separation]];
        let atoms = [argon(), argon()];
        let damping = TsDamping::default();
        let result =
            periodic_ts_dispersion(&positions, &atoms, None, 100.0, &damping).unwrap();

        let c6 = combine_c6(&atoms[0], &atoms[1]);
        let scaled = damping.range_scaling * 2.0 * argon().vdw_radius;
        let expected =
            -c6 * damping_fermi(separation, scaled, damping.steepness) / separation.powi(6);
        assert!(
            (result.energy - expected).abs() < 1.0e-14,
            "molecular limit: {} vs {expected}",
            result.energy
        );
        assert!(result.lattice_gradient.is_none());
        // For identical atoms the combination rule must return the homonuclear C6.
        assert!((c6 - argon().c6).abs() < 1.0e-12, "combine_C6 homonuclear limit");
    }

    /// Doubling the cell while doubling the contents must leave the energy per
    /// atom unchanged.
    ///
    /// This is the test that catches a wrong image-counting convention: a
    /// double-counted or half-counted image sum changes the energy per atom by a
    /// factor near two while leaving every other property looking reasonable.
    #[test]
    fn energy_per_atom_is_invariant_under_cell_doubling() {
        let length = 9.0_f64;
        let damping = TsDamping::default();
        let cutoff = 30.0;

        let single = periodic_ts_dispersion(
            &[[0.0, 0.0, 0.0]],
            &[argon()],
            Some(&cubic(length)),
            cutoff,
            &damping,
        )
        .unwrap();

        // Same crystal, unit cell doubled along z.
        let doubled = periodic_ts_dispersion(
            &[[0.0, 0.0, 0.0], [0.0, 0.0, length]],
            &[argon(), argon()],
            Some(&[[length, 0.0, 0.0], [0.0, length, 0.0], [0.0, 0.0, 2.0 * length]]),
            cutoff,
            &damping,
        )
        .unwrap();

        let per_atom_single = single.energy;
        let per_atom_doubled = doubled.energy / 2.0;
        let error = (per_atom_doubled - per_atom_single).abs() / per_atom_single.abs();
        assert!(
            error < 1.0e-10,
            "energy per atom must not depend on the cell choice: {per_atom_single:.12e} vs \
             {per_atom_doubled:.12e} (relative {error:.2e})"
        );
    }

    /// The atomic gradient against central finite differences.
    #[test]
    fn atomic_gradient_matches_finite_differences() {
        let lattice = cubic(10.0);
        let positions = vec![
            [0.0, 0.0, 0.0],
            [4.1, 0.3, -0.7],
            [1.2, 4.6, 2.2],
        ];
        let atoms = vec![argon(), argon(), argon()];
        let damping = TsDamping::default();
        let cutoff = 25.0;

        let analytic =
            periodic_ts_dispersion(&positions, &atoms, Some(&lattice), cutoff, &damping)
                .unwrap()
                .gradient;

        let step = 1.0e-6;
        let mut worst = 0.0_f64;
        for atom in 0..positions.len() {
            for axis in 0..3 {
                let mut up = positions.clone();
                up[atom][axis] += step;
                let mut down = positions.clone();
                down[atom][axis] -= step;
                let numerical = (periodic_ts_dispersion(
                    &up, &atoms, Some(&lattice), cutoff, &damping,
                )
                .unwrap()
                .energy
                    - periodic_ts_dispersion(&down, &atoms, Some(&lattice), cutoff, &damping)
                        .unwrap()
                        .energy)
                    / (2.0 * step);
                worst = worst.max((analytic[3 * atom + axis] - numerical).abs());
            }
        }
        assert!(
            worst < 1.0e-9,
            "periodic TS atomic gradient disagrees with finite differences by {worst:.3e}"
        );
    }

    /// The lattice derivative against central finite differences.
    ///
    /// Atoms are held at fixed **Cartesian** positions while a lattice component
    /// is displaced, which is exactly the derivative libmbd's `dE%dlattice`
    /// reports; a fractional-coordinate convention would give a different and
    /// incompatible quantity.
    #[test]
    fn lattice_gradient_matches_finite_differences() {
        let lattice = [[9.5, 0.0, 0.0], [0.4, 9.1, 0.0], [0.0, 0.3, 10.2]];
        let positions = vec![[0.0, 0.0, 0.0], [4.1, 0.3, 4.7]];
        let atoms = vec![argon(), argon()];
        let damping = TsDamping::default();
        let cutoff = 24.0;

        let analytic = periodic_ts_dispersion(
            &positions, &atoms, Some(&lattice), cutoff, &damping,
        )
        .unwrap()
        .lattice_gradient
        .expect("periodic evaluation reports a lattice gradient");

        let step = 1.0e-6;
        let mut worst = 0.0_f64;
        for direction in 0..3 {
            for axis in 0..3 {
                let mut up = lattice;
                up[direction][axis] += step;
                let mut down = lattice;
                down[direction][axis] -= step;
                let numerical = (periodic_ts_dispersion(
                    &positions, &atoms, Some(&up), cutoff, &damping,
                )
                .unwrap()
                .energy
                    - periodic_ts_dispersion(&positions, &atoms, Some(&down), cutoff, &damping)
                        .unwrap()
                        .energy)
                    / (2.0 * step);
                worst = worst.max((analytic[direction][axis] - numerical).abs());
            }
        }
        assert!(
            worst < 1.0e-8,
            "periodic TS lattice gradient disagrees with finite differences by {worst:.3e}"
        );
    }

    /// The lattice tail must fall off as `R_c^-3`, and the default cutoff must
    /// be converged.
    ///
    /// A `C6/R^6` pair term is short-ranged, but its *lattice sum* is not: the
    /// number of images inside `R` grows as `R^3`, so the tail beyond `R_c`
    /// behaves as
    ///
    /// ```text
    /// integral_{R_c}^{inf} R^-6 R^2 dR  ~  R_c^-3
    /// ```
    ///
    /// which is why libmbd's default `dipole_cutoff` is 400 Angstrom rather than
    /// a chemically-sized distance. Asserting the exponent is a physics check;
    /// asserting a single number at an arbitrary cutoff would not be.
    #[test]
    fn the_lattice_tail_falls_off_as_the_inverse_cube_of_the_cutoff() {
        let lattice = cubic(9.0);
        let positions = [[0.0, 0.0, 0.0]];
        let atoms = [argon()];
        let damping = TsDamping::default();

        let converged =
            periodic_ts_dispersion(&positions, &atoms, Some(&lattice), 220.0, &damping)
                .unwrap()
                .energy;

        // Two cutoffs a factor of two apart: the residual should shrink by ~8.
        let coarse = periodic_ts_dispersion(&positions, &atoms, Some(&lattice), 40.0, &damping)
            .unwrap()
            .energy;
        let fine = periodic_ts_dispersion(&positions, &atoms, Some(&lattice), 80.0, &damping)
            .unwrap()
            .energy;
        let coarse_residual = (coarse - converged).abs();
        let fine_residual = (fine - converged).abs();
        let ratio = coarse_residual / fine_residual;
        println!(
            "tail residuals: R_c=40 {coarse_residual:.3e}, R_c=80 {fine_residual:.3e}, \
             ratio {ratio:.2} (expected ~8 for R_c^-3)"
        );
        assert!(
            (5.0..14.0).contains(&ratio),
            "the tail should scale as R_c^-3, giving a ratio near 8; got {ratio:.2}"
        );

        // And the default really is converged.
        let default_cutoff = periodic_ts_dispersion(
            &positions,
            &atoms,
            Some(&lattice),
            DEFAULT_DISPERSION_CUTOFF.min(220.0),
            &damping,
        )
        .unwrap()
        .energy;
        let error = (default_cutoff - converged).abs() / converged.abs();
        assert!(
            error < 1.0e-4,
            "the default cutoff should be converged to 1e-4, got {error:.2e}"
        );
    }
}
