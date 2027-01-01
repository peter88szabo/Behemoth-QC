//! Non-resonant Raman activities from polarizability derivatives.
//!
//! Off resonance, a vibration scatters light in proportion to how much the
//! molecule's polarizability changes as it moves along that mode. With
//! `alpha'_k = d alpha / d Q_k` the tensor derivative along mass-weighted
//! normal coordinate `k`, the two rotational invariants are the mean and the
//! anisotropy,
//!
//! ```text
//! a'  = (alpha'_xx + alpha'_yy + alpha'_zz) / 3
//! g'^2 = 1/2 [ (alpha'_xx - alpha'_yy)^2 + (alpha'_yy - alpha'_zz)^2
//!            + (alpha'_zz - alpha'_xx)^2
//!            + 6 (alpha'_xy^2 + alpha'_yz^2 + alpha'_zx^2) ]
//! ```
//!
//! and the Raman activity and depolarisation ratio are
//!
//! ```text
//! A_k   = 45 a'^2 + 7 g'^2
//! rho_k = 3 g'^2 / (45 a'^2 + 4 g'^2)
//! ```
//!
//! `A_k` is what Gaussian and ORCA print, in A^4/amu once converted from
//! atomic units. `rho_k` distinguishes totally symmetric modes (`rho < 3/4`)
//! from the rest (`rho = 3/4` exactly), which is a symmetry check for free.
//!
//! # Getting the derivatives
//!
//! `d alpha / d Q_k` is taken by central difference along each normal mode:
//! two polarizability evaluations per vibration, rather than six per atom for
//! a Cartesian derivative followed by a projection. For `3N - 6` modes that
//! is `6N - 12` evaluations against `6N`, and each is already a finite-field
//! calculation, so the saving is real.
//!
//! The polarizability itself comes from whatever the caller supplies; the
//! finite-field routine in `properties` is the natural source, but the
//! analysis does not depend on it.

use anyhow::{ensure, Result};
use ndarray::Array2;

/// Electron masses per amu.
const AMU_TO_ELECTRON_MASS: f64 = 1_822.888_486_209;
/// Bohr to angstrom, for the conventional activity unit.
const BOHR_TO_ANGSTROM: f64 = 0.529_177_210_9;

/// One mode's Raman activity.
#[derive(Debug, Clone, PartialEq)]
#[derive(serde::Serialize)]
pub struct RamanActivity {
    /// Index into the mode list.
    pub index: usize,
    pub frequency_cm1: f64,
    /// `d alpha / d Q_k` in atomic units, `Q_k` mass-weighted.
    pub polarizability_derivative: [[f64; 3]; 3],
    /// `45 a'^2 + 7 g'^2` in atomic units (`bohr^4 / electron mass`).
    pub activity_au: f64,
    /// The same in `A^4 / amu`, the conventional unit.
    pub activity_angstrom4_amu: f64,
    /// `3 g'^2 / (45 a'^2 + 4 g'^2)`, between 0 and 3/4.
    pub depolarisation_ratio: f64,
}

/// Raman activities from tensor derivatives already taken along each mode.
///
/// `derivatives[k]` is `d alpha / d Q_k` for `which[k]`, in atomic units with
/// `Q_k` mass-weighted. This is the pure-arithmetic half, kept separate so it
/// can be checked against known tensors without any electronic structure.
pub fn raman_activities(
    derivatives: &[[[f64; 3]; 3]],
    frequencies_cm1: &[f64],
    which: &[usize],
) -> Result<Vec<RamanActivity>> {
    ensure!(
        derivatives.len() == which.len(),
        "{} derivatives for {} modes",
        derivatives.len(),
        which.len()
    );
    let mut out = Vec::with_capacity(which.len());
    for (derivative, &k) in derivatives.iter().zip(which) {
        ensure!(k < frequencies_cm1.len(), "mode index {k} is out of range");
        ensure!(frequencies_cm1[k].is_finite() && frequencies_cm1[k] > 0.,
            "Raman mode {k} needs a positive frequency");
        let d = derivative;
        ensure!(
            d.iter().flatten().all(|v| v.is_finite()),
            "the polarizability derivative of mode {k} is not finite"
        );
        // Static Raman scattering uses the symmetric polarizability.
        // Remove last-bit asymmetry without hiding a different tensor.
        let mut d = *d;
        let scale = d.iter().flatten().map(|x| x.abs()).fold(1.0, f64::max);
        for i in 0..3 {
            for j in 0..i {
                ensure!((d[i][j]-d[j][i]).abs() < 1e-7*scale,
                    "static Raman tensor for mode {k} is not symmetric");
                d[i][j] = 0.5*(d[i][j]+d[j][i]);
                d[j][i] = d[i][j];
            }
        }
        let mean = (d[0][0] + d[1][1] + d[2][2]) / 3.0;
        let anisotropy_squared = 0.5
            * ((d[0][0] - d[1][1]).powi(2)
                + (d[1][1] - d[2][2]).powi(2)
                + (d[2][2] - d[0][0]).powi(2)
                + 6.0 * (d[0][1].powi(2) + d[1][2].powi(2) + d[2][0].powi(2)));
        let activity_au = 45.0 * mean * mean + 7.0 * anisotropy_squared;
        let denominator = 45.0 * mean * mean + 4.0 * anisotropy_squared;
        let depolarisation_ratio = if denominator > 0.0 {
            3.0 * anisotropy_squared / denominator
        } else {
            0.0
        };
        // bohr^4 / m_e  ->  A^4 / amu: the length converts by bohr^4 and the
        // mass by one amu per 1822.888 electron masses.
        let activity_angstrom4_amu =
            activity_au * BOHR_TO_ANGSTROM.powi(4) * AMU_TO_ELECTRON_MASS;
        out.push(RamanActivity {
            index: k,
            frequency_cm1: frequencies_cm1[k],
            polarizability_derivative: d,
            activity_au,
            activity_angstrom4_amu,
            depolarisation_ratio,
        });
    }
    Ok(out)
}

/// Takes `d alpha / d Q_k` by central difference along each selected mode.
///
/// `modes` are Cartesian columns normalised so `sum_i m_i L_ik^2 = 1`, so a
/// step of `delta` in the mass-weighted coordinate `Q_k` is a Cartesian
/// displacement of `delta * L_ik` on every coordinate. `polarizability` is
/// called with the displaced Cartesian coordinates in bohr and must return the
/// tensor in atomic units. `step` is in mass-weighted units,
/// `sqrt(electron mass) * bohr`.
pub fn polarizability_derivatives_along_modes<F>(
    coords_bohr: &[f64],
    modes: &Array2<f64>,
    which: &[usize],
    step: f64,
    mut polarizability: F,
) -> Result<Vec<[[f64; 3]; 3]>>
where
    F: FnMut(&[f64]) -> Result<[[f64; 3]; 3]>,
{
    ensure!(step > 0.0 && step.is_finite(), "the step must be positive and finite");
    ensure!(coords_bohr.iter().all(|x| x.is_finite()) && modes.iter().all(|x| x.is_finite()),
        "Raman displacements need finite coordinates and modes");
    let dimensions = coords_bohr.len();
    ensure!(
        modes.nrows() == dimensions,
        "the modes have {} coordinates but the geometry has {dimensions}",
        modes.nrows()
    );

    let mut out = Vec::with_capacity(which.len());
    for &k in which {
        ensure!(k < modes.ncols(), "mode index {k} is out of range");
        let displaced = |sign: f64| -> Vec<f64> {
            (0..dimensions)
                .map(|i| coords_bohr[i] + sign * step * modes[(i, k)])
                .collect()
        };
        let plus = polarizability(&displaced(1.0))?;
        let minus = polarizability(&displaced(-1.0))?;
        ensure!(plus.iter().chain(&minus).flatten().all(|x| x.is_finite()),
            "nonfinite polarizability for Raman mode {k}");
        let mut derivative = [[0.0f64; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                derivative[a][b] = (plus[a][b] - minus[a][b]) / (2.0 * step);
            }
        }
        out.push(derivative);
    }
    Ok(out)
}
