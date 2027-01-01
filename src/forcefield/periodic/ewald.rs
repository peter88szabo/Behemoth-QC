//! Ewald summation of the Coulomb energy in a cubic periodic cell.
//!
//! A bare `1/r` cutoff is not an acceptable way to do electrostatics under
//! periodic boundaries: the sum is only conditionally convergent, and
//! truncating it distorts exactly the long-range structure that a solvent
//! model exists to reproduce. Ewald splits each charge into a screened point
//! and a compensating smooth Gaussian, so that
//!
//! ```text
//! E = E_real + E_reciprocal + E_self + E_excluded
//! ```
//!
//! with
//!
//! ```text
//! E_real        = sum_{i<j} q_i q_j erfc(alpha r_ij) / r_ij        (minimum image, r < cutoff)
//! E_reciprocal  = (2 pi / V) sum_{k != 0} exp(-k^2 / 4 alpha^2) / k^2 |S(k)|^2
//! E_self        = -(alpha / sqrt(pi)) sum_i q_i^2
//! E_excluded    = -sum_{(i,j) excluded} q_i q_j erf(alpha r_ij) / r_ij
//! ```
//!
//! `S(k) = sum_j q_j exp(i k . r_j)` is the structure factor. The real-space
//! part converges quickly because `erfc` decays as a Gaussian; the reciprocal
//! part converges quickly because of the `exp(-k^2/4 alpha^2)` damping. The
//! splitting parameter `alpha` trades one against the other and changes no
//! result, which is asserted in the tests.
//!
//! The excluded term is the piece that is easy to get wrong. The reciprocal
//! sum runs over *all* pairs, including the intramolecular ones whose Coulomb
//! interaction the force field handles itself (or excludes outright). Their
//! smooth, Gaussian-screened part is therefore present in the reciprocal sum
//! and has to be taken back out; what remains subtracted is `erf`, not
//! `erfc`, because only the smooth half was spuriously included.
//!
//! This is direct Ewald, not particle-mesh. Its cost grows as `N^{3/2}` with
//! optimal parameters rather than `N log N`, which for the few hundred charges
//! of a solvated small molecule is the simpler and faster choice. The real
//! space part runs over a cell list and the reciprocal part from tabulated
//! phases, both on every core; see [`ewald_energy_and_gradient`].

use anyhow::{ensure, Result};

use super::cell::PeriodicCell;
use super::cell_list::CellList;
use crate::forcefield::parallel::{add_gradient, striped_reduce, striped_reduce_with_scratch};

const SQRT_PI: f64 = 1.772_453_850_905_516;

/// Ewald parameters for one cell.
#[derive(Clone, Copy, Debug)]
pub struct EwaldParameters {
    /// Splitting parameter, inverse bohr.
    pub alpha: f64,
    /// Real-space cutoff, bohr.
    pub real_cutoff: f64,
    /// Largest `|n|` of the reciprocal lattice vectors `k = 2 pi n / L`.
    pub k_max: usize,
}

impl EwaldParameters {
    /// Parameters for a target accuracy of about `10^-precision`, chosen
    /// automatically so a caller never has to pick `alpha` or a cutoff.
    ///
    /// Two things set `alpha`. The first is cost. Making `alpha` larger cheapens
    /// the real-space sum and dearer the reciprocal one, and the balance that
    /// minimises the total work depends on how many charges are packed into the
    /// cell:
    ///
    /// ```text
    /// eta_optimal = (1 / sqrt(2 pi)) (V^2 / N)^(1/6),   alpha = 1 / (sqrt(2) eta)
    /// ```
    ///
    /// The second is a constraint this implementation has and a general one
    /// does not. Its real-space sum uses the minimum image, which sees a single
    /// periodic image, so the real-space cutoff cannot exceed half the box.
    /// That puts a *floor* under `alpha`:
    ///
    /// ```text
    /// alpha >= sqrt(-ln tol) / (L / 2)
    /// ```
    ///
    /// For a densely packed cell -- 216 waters in an 18.6 A box, say -- the
    /// cost-optimal `alpha` would want a real-space cutoff of about 25 bohr
    /// where only 17.6 is available, so the floor binds and is what gets used.
    /// The result is a slightly dearer reciprocal sum than a multi-image code
    /// would need, which is the price of the simpler real-space loop. The
    /// larger of the two is taken, and the reciprocal cutoff follows from
    /// whichever won.
    ///
    /// The formulas are those of the `ewald-summation` Fortran implementation,
    /// converted from its Gaussian width `eta` by `alpha = 1 / (sqrt(2) eta)`.
    pub fn for_system(cell: &PeriodicCell, charge_count: usize, precision: f64) -> Self {
        let direct = Self::for_direct_sum(cell, charge_count, precision);
        if ReciprocalMethod::wants_particle_mesh(charge_count) {
            Self::for_particle_mesh(cell, precision, direct)
        } else {
            direct
        }
    }

    /// Parameters when the reciprocal sum is a mesh: a short real-space
    /// cutoff and a large alpha.
    ///
    /// The direct sum balances real and reciprocal cost, which for a dense
    /// box means a real cutoff of half the box and a great many pairs. A mesh
    /// makes the reciprocal side cheap almost regardless of alpha, so the
    /// balance shifts: cut real space at about ten Angstrom, the shortest
    /// distance at which erfc has decayed to the target, and let the mesh
    /// absorb the rest. That is what turns real space from every pair in the
    /// box into a neighbourhood per charge -- the cell list only pays off
    /// once the box is several cutoffs wide.
    pub fn for_particle_mesh(cell: &PeriodicCell, precision: f64, fallback: Self) -> Self {
        const TEN_ANGSTROM: f64 = 10.0 / 0.529_177_210_903;
        let precision = precision.max(1.0);
        let tolerance = 10f64.powf(-precision);
        let decay = (-tolerance.ln()).sqrt();
        let real_cutoff = TEN_ANGSTROM.min(cell.maximum_cutoff());
        // Never a larger real cutoff than the direct choice would take.
        if real_cutoff >= fallback.real_cutoff {
            return fallback;
        }
        let alpha = decay / real_cutoff;
        let k_max = ((alpha * cell.length() / std::f64::consts::PI) * decay).ceil().max(1.0) as usize;
        Self { alpha, real_cutoff, k_max }
    }

    /// Parameters balanced for the direct structure-factor sum.
    pub fn for_direct_sum(cell: &PeriodicCell, charge_count: usize, precision: f64) -> Self {
        // The accuracy is an exponent -- 6 means 10^-6 -- and anything below 1
        // would mean a tolerance near unity, an alpha near zero, and a real
        // cutoff near zero. That is not a setting anyone means, so it is
        // pulled up to the least demanding one that is.
        let precision = precision.max(1.0);
        let tolerance = 10f64.powf(-precision);
        let decay = (-tolerance.ln()).sqrt();
        let minimum_image_floor = decay / cell.maximum_cutoff();
        let cost_optimal = if charge_count == 0 {
            0.0
        } else {
            let eta = (cell.volume().powi(2) / charge_count as f64).powf(1.0 / 6.0)
                / (2.0 * std::f64::consts::PI).sqrt();
            1.0 / (2f64.sqrt() * eta)
        };
        let alpha = cost_optimal.max(minimum_image_floor);
        let real_cutoff = (decay / alpha).min(cell.maximum_cutoff());
        // n_max = alpha L sqrt(-ln tol) / pi, from the reciprocal-space cutoff
        // k_max = 2 alpha sqrt(-ln tol) and k = 2 pi n / L.
        let k_max = ((alpha * cell.length() / std::f64::consts::PI) * decay).ceil().max(1.0) as usize;
        Self { alpha, real_cutoff, k_max }
    }

    /// As [`Self::for_system`] without a charge count, which falls back to the
    /// minimum-image floor alone.
    pub fn for_accuracy(cell: &PeriodicCell, precision: f64) -> Self {
        Self::for_system(cell, 0, precision)
    }
}

/// One Coulomb site.
#[derive(Clone, Copy, Debug)]
pub struct Charge {
    pub atom: usize,
    pub charge: f64,
}

/// How the reciprocal-space sum is evaluated.
///
/// Both give the same energy; they differ only in cost and in how that cost
/// grows. The direct sum is `O(N^1.5)` with optimal alpha and has no
/// approximation beyond the cutoffs; particle-mesh Ewald is `O(N log N)` and
/// trades a controllable interpolation error for that scaling. Below a few
/// hundred charges the direct sum wins outright -- the mesh and its two
/// transforms cost more than the structure factors do -- so the default
/// chooses between them by size rather than preferring one.
#[derive(Clone, Copy, Debug)]
pub enum ReciprocalMethod {
    /// Sum structure factors over reciprocal lattice vectors.
    Direct,
    /// Spread onto a mesh and transform. See [`super::pme`].
    ParticleMesh(super::pme::PmeParameters),
}

impl ReciprocalMethod {
    /// The cheaper method for a system of this size.
    ///
    /// The crossover measured here is a few hundred charges: below it the
    /// mesh, its forward and inverse transforms and the spreading cost more
    /// than summing structure factors directly. The threshold is deliberately
    /// set where the two are close, so a misjudgement either way costs little.
    pub fn for_system(parameters: &EwaldParameters, charge_count: usize) -> Self {
        if Self::wants_particle_mesh(charge_count) {
            Self::ParticleMesh(super::pme::PmeParameters::for_ewald(parameters))
        } else {
            Self::Direct
        }
    }

    /// Whether a system of this size is better served by the mesh.
    ///
    /// `BEHEMOTH_EWALD=direct` or `=pme` overrides the choice, which is how
    /// the threshold was measured and how it can be re-measured on another
    /// machine.
    pub fn wants_particle_mesh(charge_count: usize) -> bool {
        const PARTICLE_MESH_FROM: usize = 400;
        match std::env::var("BEHEMOTH_EWALD").as_deref() {
            Ok("direct") => false,
            Ok("pme") => true,
            _ => charge_count >= PARTICLE_MESH_FROM,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::ParticleMesh(_) => "particle mesh",
        }
    }
}

/// Total Coulomb energy under periodic boundaries, accumulating the gradient.
///
/// `excluded` lists the intramolecular pairs whose direct Coulomb interaction
/// is *not* part of this sum, by index into `charges`.
///
/// # How the work is laid out
///
/// Both sums run on every core through [`striped_reduce`], each stripe with
/// its own gradient buffer, summed back in a fixed order so the result is
/// reproducible. The real-space sum walks a [`CellList`] built over the charge
/// sites, so its cost is linear in the number of charges at a fixed cutoff
/// rather than quadratic. The reciprocal sum evaluates every structure factor
/// from per-axis phase tables -- `exp(i 2 pi m x / L)` tabulated once per
/// charge for `m = 0..k_max` -- so the inner loop is three complex products
/// per charge and no trigonometry, and it runs over half of reciprocal space
/// only, since `S(-k)` is the conjugate of `S(k)` and `|S|^2` is the same.
pub fn ewald_energy_and_gradient(
    x: &[f64],
    charges: &[Charge],
    excluded: &[(usize, usize)],
    cell: &PeriodicCell,
    parameters: EwaldParameters,
    grad: &mut [f64],
) -> Result<f64> {
    let method = ReciprocalMethod::for_system(&parameters, charges.len());
    ewald_energy_and_gradient_with(x, charges, excluded, cell, parameters, method, grad)
}

/// As [`ewald_energy_and_gradient`], with the reciprocal method chosen
/// explicitly. Exists so the two can be compared against each other.
pub fn ewald_energy_and_gradient_with(
    x: &[f64],
    charges: &[Charge],
    excluded: &[(usize, usize)],
    cell: &PeriodicCell,
    parameters: EwaldParameters,
    method: ReciprocalMethod,
    grad: &mut [f64],
) -> Result<f64> {
    ensure!(
        parameters.real_cutoff <= cell.maximum_cutoff() + 1e-12,
        "an Ewald real-space cutoff of {} exceeds half the {} bohr box, so the minimum image is ambiguous",
        parameters.real_cutoff,
        cell.length()
    );
    let alpha = parameters.alpha;
    let cutoff2 = parameters.real_cutoff * parameters.real_cutoff;
    let n = charges.len();
    let gradient_len = grad.len();

    // An excluded pair contributes nothing in total: the reciprocal sum adds
    // its smooth erf part because it cannot tell pairs apart, and the
    // exclusion loop below takes exactly that back. The real-space sum must
    // therefore never see it at all. It used to -- every pair went through
    // this loop -- which left `q_i q_j erfc(alpha r)/r` per intramolecular
    // pair in the energy: an alpha-dependent term that for liquid water came
    // to about 0.1 Hartree per molecule, and that drove every constant-
    // pressure box to expand. Found by asking whether the energy moved when
    // alpha did; nothing that compares the sum against itself could see it.
    //
    // Exclusions are intramolecular, so each charge has only a handful; a
    // short sorted list per charge is faster to test than a hash of pairs.
    let mut excluded_of: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &(a, b) in excluded {
        excluded_of[a].push(b);
        excluded_of[b].push(a);
    }
    for list in &mut excluded_of {
        list.sort_unstable();
    }

    // The charge sites' own coordinates, compact, so the cell list bins
    // charges rather than atoms and every pair index is a charge index.
    let xc: Vec<f64> = charges
        .iter()
        .flat_map(|c| [x[3 * c.atom], x[3 * c.atom + 1], x[3 * c.atom + 2]])
        .collect();

    // --- real space -------------------------------------------------------
    let list = CellList::build(cell, &xc, parameters.real_cutoff);
    let cell_pairs = list.cell_pairs();
    let (real, real_gradient) = crate::profile::timed(crate::profile::Kernel::EwaldReal, || {
    striped_reduce::<f64, _>(cell_pairs.len(), gradient_len, |index, energy, g| {
        list.for_each_pair_in_cell_pair(cell_pairs[index], |a, b| {
            // Two or three entries per charge: a scan beats a binary search.
            if excluded_of[a].contains(&b) {
                return;
            }
            let (i, j) = (charges[a].atom, charges[b].atom);
            let d = cell.separation(x, i, j);
            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if r2 > cutoff2 || r2 <= 0.0 {
                return;
            }
            let r = r2.sqrt();
            let qq = charges[a].charge * charges[b].charge;
            // erfc and its own Gaussian in one call: the approximation
            // computes exp(-z^2) anyway, and the gradient needs the same one.
            let (erfc, gauss) = erfc_and_gaussian(alpha * r);
            *energy += qq * erfc / r;
            // d/dr [ q erfc(a r)/r ] = -q [ erfc(a r)/r^2 + 2a/sqrt(pi) exp(-a^2 r^2)/r ]
            let de_dr = -qq * (erfc / r2 + 2.0 * alpha / SQRT_PI * gauss / r);
            accumulate(g, i, j, d, de_dr / r);
        });
        Ok(())
    })
    })?;

    // --- excluded pairs: remove the smooth part the reciprocal sum added ---
    // A few pairs per molecule: cheaper to do in one thread straight into
    // the caller's gradient than to fork the pool and reduce for it.
    let mut excluded_energy = 0.0;
    for &(a, b) in excluded {
        let (i, j) = (charges[a].atom, charges[b].atom);
        let d = cell.separation(x, i, j);
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        ensure!(r2 > 0.0, "an excluded Ewald pair has zero separation");
        let r = r2.sqrt();
        let qq = charges[a].charge * charges[b].charge;
        let (erfc_value, gauss) = erfc_and_gaussian(alpha * r);
        let erf_value = 1.0 - erfc_value;
        excluded_energy -= qq * erf_value / r;
        let de_dr = -qq * (-erf_value / r2 + 2.0 * alpha / SQRT_PI * gauss / r);
        accumulate(grad, i, j, d, de_dr / r);
    }

    // --- self energy ------------------------------------------------------
    let self_energy: f64 = charges.iter().map(|c| c.charge * c.charge).sum();
    let self_term = -alpha / SQRT_PI * self_energy;

    // --- reciprocal space -------------------------------------------------
    let (reciprocal, reciprocal_gradient) = crate::profile::timed(crate::profile::Kernel::EwaldReciprocal, || {
        match method {
            ReciprocalMethod::Direct => reciprocal_sum(&xc, charges, cell, parameters, gradient_len),
            ReciprocalMethod::ParticleMesh(pme) => {
                let mut g = vec![0.0; gradient_len];
                let e = super::pme::pme_reciprocal(x, charges, cell, parameters.alpha, pme, &mut g)?;
                Ok((e, g))
            }
        }
    })?;

    add_gradient(grad, &real_gradient);
    add_gradient(grad, &reciprocal_gradient);
    Ok(real + excluded_energy + self_term + reciprocal)
}

/// The reciprocal-space sum and its gradient.
///
/// `(2 pi / V) sum_{k != 0} exp(-k^2 / 4 alpha^2) / k^2 |S(k)|^2`, evaluated
/// over half of reciprocal space with a factor of two, from tabulated phases.
fn reciprocal_sum(
    xc: &[f64],
    charges: &[Charge],
    cell: &PeriodicCell,
    parameters: EwaldParameters,
    gradient_len: usize,
) -> Result<(f64, Vec<f64>)> {
    let n = charges.len();
    let l = cell.length();
    let two_pi_over_l = 2.0 * std::f64::consts::PI / l;
    let factor = 2.0 * std::f64::consts::PI / cell.volume();
    let alpha = parameters.alpha;
    let k_max = parameters.k_max;

    // Phase tables: phase[axis][charge * (k_max + 1) + m] = exp(i 2 pi m x / L),
    // stored as (cos, sin). A negative m is the conjugate, taken on the fly.
    let stride = k_max + 1;
    let mut phase = [vec![(1.0f64, 0.0f64); n * stride], vec![(1.0, 0.0); n * stride], vec![(1.0, 0.0); n * stride]];
    for (c, table) in phase.iter_mut().enumerate() {
        for a in 0..n {
            let base = two_pi_over_l * xc[3 * a + c];
            let (sin1, cos1) = base.sin_cos();
            // Recurrence: e^{i (m+1) t} = e^{i m t} e^{i t}. Exact enough for
            // k_max of a few tens; the tables are rebuilt every call anyway.
            let mut re = 1.0;
            let mut im = 0.0;
            for m in 0..stride {
                table[a * stride + m] = (re, im);
                let next_re = re * cos1 - im * sin1;
                let next_im = re * sin1 + im * cos1;
                re = next_re;
                im = next_im;
            }
        }
    }
    let lookup = |axis: usize, a: usize, m: isize| -> (f64, f64) {
        let (re, im) = phase[axis][a * stride + m.unsigned_abs()];
        if m < 0 {
            (re, -im)
        } else {
            (re, im)
        }
    };

    // Half of reciprocal space, walked as columns: one (nx, ny) with every
    // nz. The leading nonzero component is positive, so each k appears once
    // and its partner -k -- whose |S| is identical -- is the factor of two.
    // Within a column each charge's xy-phase is fixed, and its phase at the
    // next nz is the previous one times e^{i 2 pi z / L}: one complex product
    // per charge per k instead of three, and no trigonometry anywhere.
    let k_max_i = k_max as isize;
    let k_max2 = (k_max * k_max) as isize;
    let mut columns: Vec<[isize; 2]> = Vec::new();
    for nx in 0..=k_max_i {
        for ny in -k_max_i..=k_max_i {
            if nx == 0 && ny < 0 {
                continue;
            }
            if nx * nx + ny * ny > k_max2 {
                continue;
            }
            columns.push([nx, ny]);
        }
    }
    let nz_count = (2 * k_max + 1) as usize;
    let z_step: Vec<(f64, f64)> = (0..n).map(|a| phase[2][a * stride + 1]).collect();

    struct Scratch {
        /// The xy-phase of every charge in the current column.
        xy: Vec<(f64, f64)>,
        /// S(k) for every nz of the current column, indexed nz + k_max.
        structure: Vec<(f64, f64)>,
    }
    let make_scratch = || Scratch { xy: vec![(0.0, 0.0); n], structure: vec![(0.0, 0.0); nz_count] };

    striped_reduce_with_scratch::<f64, Scratch, _, _>(columns.len(), gradient_len, make_scratch, |index, scratch, energy, g| {
        let [nx, ny] = columns[index];
        // nz runs over the whole range except that for the nx = ny = 0 column
        // only nz > 0 belongs to this half of reciprocal space.
        let nz_lo = if nx == 0 && ny == 0 { 1 } else { -k_max_i };
        let kx = two_pi_over_l * nx as f64;
        let ky = two_pi_over_l * ny as f64;

        for a in 0..n {
            let (xr, xi) = lookup(0, a, nx);
            let (yr, yi) = lookup(1, a, ny);
            scratch.xy[a] = (xr * yr - xi * yi, xr * yi + xi * yr);
        }
        for entry in scratch.structure.iter_mut() {
            *entry = (0.0, 0.0);
        }
        // Pass 1: structure factors for the whole column, sweeping nz from
        // its lowest value with a running phase per charge.
        for a in 0..n {
            let q = charges[a].charge;
            let (zs_r, zs_i) = z_step[a];
            let (z0_r, z0_i) = lookup(2, a, nz_lo);
            let (xy_r, xy_i) = scratch.xy[a];
            let (mut pr, mut pi) = (xy_r * z0_r - xy_i * z0_i, xy_r * z0_i + xy_i * z0_r);
            for nz in nz_lo..=k_max_i {
                let slot = (nz + k_max_i) as usize;
                let (sr, si) = scratch.structure[slot];
                scratch.structure[slot] = (sr + q * pr, si + q * pi);
                let next = (pr * zs_r - pi * zs_i, pr * zs_i + pi * zs_r);
                pr = next.0;
                pi = next.1;
            }
        }
        // Energy, and the per-k weight kept for the gradient pass.
        let mut weights = [0.0f64; 64];
        let mut weight_vec: Vec<f64>;
        let weight_slice: &mut [f64] = if nz_count <= 64 {
            &mut weights[..nz_count]
        } else {
            weight_vec = vec![0.0; nz_count];
            &mut weight_vec
        };
        for nz in nz_lo..=k_max_i {
            if nx * nx + ny * ny + nz * nz > k_max2 {
                continue;
            }
            let slot = (nz + k_max_i) as usize;
            let kz = two_pi_over_l * nz as f64;
            let k2 = kx * kx + ky * ky + kz * kz;
            let weight = 2.0 * factor * (-k2 / (4.0 * alpha * alpha)).exp() / k2;
            weight_slice[slot] = weight;
            let (sr, si) = scratch.structure[slot];
            *energy += weight * (sr * sr + si * si);
        }
        // Pass 2: the gradient, sweeping nz again with the running phase and
        // accumulating each charge's force over the column before touching
        // the shared buffer once.
        for a in 0..n {
            let q = charges[a].charge;
            let (zs_r, zs_i) = z_step[a];
            let (z0_r, z0_i) = lookup(2, a, nz_lo);
            let (xy_r, xy_i) = scratch.xy[a];
            let (mut pr, mut pi) = (xy_r * z0_r - xy_i * z0_i, xy_r * z0_i + xy_i * z0_r);
            let mut force = [0.0f64; 3];
            for nz in nz_lo..=k_max_i {
                let slot = (nz + k_max_i) as usize;
                if nx * nx + ny * ny + nz * nz <= k_max2 {
                    let (sr, si) = scratch.structure[slot];
                    // d|S|^2 / dr_a = 2 q_a (Im S cos(phi_a) - Re S sin(phi_a)) k
                    let scale = 2.0 * weight_slice[slot] * q * (si * pr - sr * pi);
                    force[0] += scale * kx;
                    force[1] += scale * ky;
                    force[2] += scale * two_pi_over_l * nz as f64;
                }
                let next = (pr * zs_r - pi * zs_i, pr * zs_i + pi * zs_r);
                pr = next.0;
                pi = next.1;
            }
            let atom = charges[a].atom;
            for c in 0..3 {
                g[3 * atom + c] += force[c];
            }
        }
        Ok(())
    })
}

#[inline]
fn accumulate(grad: &mut [f64], i: usize, j: usize, d: [f64; 3], de_over_r: f64) {
    for a in 0..3 {
        let g = de_over_r * d[a];
        grad[3 * i + a] += g;
        grad[3 * j + a] -= g;
    }
}

/// Complementary error function, Abramowitz and Stegun 7.1.26.
fn erfc(x: f64) -> f64 {
    erfc_and_gaussian(x).0
}

/// `(erfc(x), exp(-x^2))` from one exponential. The Abramowitz-Stegun form
/// is `erfc(z) = P(t) exp(-z^2)`, so the Gaussian the Ewald gradient needs
/// falls out of the same evaluation.
#[inline]
fn erfc_and_gaussian(x: f64) -> (f64, f64) {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let z = x.abs();
    let gauss = (-z * z).exp();
    let t = 1.0 / (1.0 + 0.327_591_1 * z);
    let y = 1.0
        - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t
            + 0.254_829_592)
            * t
            * gauss;
    (1.0 - sign * y, gauss)
}
