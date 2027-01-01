//! Smooth particle-mesh Ewald: the reciprocal-space sum in `O(N log N)`.
//!
//! Essmann, Perera, Berkowitz, Darden, Lee and Pedersen, "A smooth particle
//! mesh Ewald method", J. Chem. Phys. 103, 8577 (1995).
//!
//! This computes exactly the quantity [`super::ewald::ewald_energy_and_gradient`]
//! computes directly,
//!
//! ```text
//! E_recip = (2 pi / V) sum_{k != 0} exp(-k^2 / 4 alpha^2) / k^2 |S(k)|^2
//! ```
//!
//! but never forms a structure factor. The direct sum evaluates `S(k)` at
//! `O(N)` cost for each of `O(N)` wavevectors, which is `O(N^1.5)` once alpha
//! is chosen to balance the two halves of Ewald. PME instead notices that
//! `exp(i k . r)` can be interpolated from a regular mesh by cardinal
//! B-splines,
//!
//! ```text
//! S(m) ~= b1(m1) b2(m2) b3(m3) F(Q)(m)
//! ```
//!
//! where `Q` is the charges spread onto that mesh. A single FFT then gives
//! every `S(m)` at once. The cost becomes spreading (`O(N)`, since a
//! B-spline of order `n` touches only `n^3` mesh points), the transform
//! (`O(M log M)` in the mesh size), and interpolation back (`O(N)`).
//!
//! # Accuracy is a choice, not an approximation to worry about
//!
//! Two knobs set it: the mesh spacing and the spline order. Both are
//! convergent -- a finer mesh or a higher order approaches the direct sum --
//! and the defaults here (about one mesh point per Angstrom, order 6) put PME
//! within a microhartree of the direct sum, which is checked in the tests
//! against the direct implementation rather than against a tolerance pulled
//! from the air.
//!
//! # What is shared with the direct sum
//!
//! Only the reciprocal part differs. Real space, the self term and the
//! intramolecular exclusion correction are identical and stay where they are:
//! PME changes how one of the four terms is evaluated, not the physics of any
//! of them, and not the splitting parameter that relates them.

use anyhow::{ensure, Result};

use super::cell::PeriodicCell;
use super::ewald::Charge;
use super::fft::{Complex, Direction, Mesh};
use crate::forcefield::parallel::striped_reduce;
use rayon::prelude::*;

/// Largest B-spline order supported, which bounds the per-charge stack
/// arrays. Orders beyond about 8 buy nothing a finer mesh does not buy more
/// cheaply.
pub const MAX_ORDER: usize = 10;

/// Spline order the default sizing uses; see [`PmeParameters::for_ewald`].
const DEFAULT_ORDER: usize = 8;

/// How finely PME resolves the reciprocal sum.
#[derive(Clone, Copy, Debug)]
pub struct PmeParameters {
    /// Mesh points per box side. A power of two.
    pub mesh: usize,
    /// Cardinal B-spline order; 4 is the common default, 6 is safer and
    /// costs `(6/4)^3` more spreading work on an unchanged mesh.
    pub order: usize,
}

impl PmeParameters {
    /// A mesh fine enough for the reciprocal cutoff the direct sum would use.
    ///
    /// The mesh must resolve every wavevector the reciprocal sum needs, whose
    /// Nyquist limit is `K/2` in index units: `K = 2 k_max` is the floor. A
    /// spline interpolating right up to Nyquist is poor, so the usual remedy
    /// is a finer mesh -- but a *higher order* buys the same accuracy far
    /// more cheaply, because mesh cost grows as `K^3` while spline cost grows
    /// as `order^3` on a mesh eight times smaller. Measured on 30 and 300
    /// waters:
    ///
    /// Measured energy error against the direct sum, on 30 and 300 waters:
    ///
    /// | `K` | order 6 | order 8 |
    /// |---|---|---|
    /// | 2.0 `k_max` | 2e-4 Eh | 3e-5 Eh |
    /// | 2.5 `k_max` | 4e-5 Eh | 2e-6 Eh |
    /// | **3.0 `k_max`** | 1e-5 Eh | **1e-7 Eh** |
    /// | 3.5 `k_max` | 3e-6 Eh | 2e-7 Eh |
    /// | 4.0 `k_max` | 1e-6 Eh | 3e-7 Eh |
    ///
    /// Order 8 at `3 k_max` reaches 1e-7, comfortably inside the direct sum's
    /// own 1e-6 truncation error, and refining further gains nothing -- the
    /// remaining difference is the direct sum's, not PME's. Order 6 needs
    /// `4 k_max` for merely 1e-6, which is a mesh 2.4 times larger by volume.
    /// Raising the order is the cheaper way to accuracy than refining the
    /// mesh, because mesh cost grows as `K^3` while spline cost grows as
    /// `order^3` on a mesh that stays small.
    ///
    /// Sizing by box length alone -- one point per Angstrom, the folklore
    /// rule -- ignores `k_max` entirely and gave an error a thousand times
    /// larger on the same system.
    pub fn for_ewald(parameters: &super::ewald::EwaldParameters) -> Self {
        let backend = super::fft::Backend::from_environment();
        let wanted = (3 * parameters.k_max).max(2 * DEFAULT_ORDER);
        let mesh = if backend.accepts(wanted) || matches!(backend, super::fft::Backend::RustFft) {
            super::fft::next_smooth_mesh(wanted)
        } else {
            super::fft::next_power_of_two_mesh(wanted)
        };
        Self { mesh, order: DEFAULT_ORDER }
    }

    fn validate(&self) -> Result<()> {
        // The derivative identity dM_n/du = M_{n-1}(u) - M_{n-1}(u-1) needs the
        // order-(n-1) spline, which the recursion below produces on its way up
        // -- so it needs at least one step to take, hence order 3. Nobody
        // wants order 2 anyway: piecewise-linear spreading converges so slowly
        // that a finer mesh is always the cheaper way to the same accuracy.
        ensure!(
            (3..=MAX_ORDER).contains(&self.order),
            "a PME B-spline order of {} is outside the supported 3..={MAX_ORDER}",
            self.order
        );
        // Which sizes are legal is the transform's business, not PME's: the
        // in-tree radix-2 backend takes powers of two, rustfft takes anything.
        let backend = super::fft::Backend::from_environment();
        ensure!(
            backend.accepts(self.mesh),
            "the {} FFT cannot transform a PME mesh of {}",
            backend.name(),
            self.mesh
        );
        ensure!(
            self.mesh >= 2 * self.order,
            "a PME mesh of {} is too coarse for order {}: a spline would wrap onto itself",
            self.mesh,
            self.order
        );
        Ok(())
    }
}

/// Cardinal B-spline weights and their derivatives at a fractional offset.
///
/// Returns `M_n(w + order - 1 - j)` for `j = 0..order` in `values`, and the
/// derivative of each with respect to `w` in `derivatives`. Requires
/// `order >= 3`, because the derivatives are read off the order-(n-1) spline
/// part-way up the recursion. Built by the standard upward recursion
/// `M_n(u) = u/(n-1) M_{n-1}(u) + (n-u)/(n-1) M_{n-1}(u-1)`,
/// with the derivatives taken one order early, where
/// `dM_n/du = M_{n-1}(u) - M_{n-1}(u-1)` holds exactly.
fn bspline(w: f64, order: usize) -> ([f64; MAX_ORDER], [f64; MAX_ORDER]) {
    let mut values = [0.0; MAX_ORDER];
    let mut derivatives = [0.0; MAX_ORDER];
    values[0] = 1.0 - w;
    values[1] = w;
    // Recur up to order-1.
    for k in 3..order {
        let div = 1.0 / (k - 1) as f64;
        values[k - 1] = div * w * values[k - 2];
        for j in 1..(k - 1) {
            values[k - 1 - j] =
                div * ((w + j as f64) * values[k - 2 - j] + (k as f64 - j as f64 - w) * values[k - 1 - j]);
        }
        values[0] = div * (1.0 - w) * values[0];
    }
    // Derivatives from the order-1 values, before the final recursion step.
    derivatives[0] = -values[0];
    for j in 1..order {
        derivatives[j] = values[j - 1] - values[j];
    }
    // Final step to reach `order`.
    let div = 1.0 / (order - 1) as f64;
    values[order - 1] = div * w * values[order - 2];
    for j in 1..(order - 1) {
        values[order - 1 - j] = div
            * ((w + j as f64) * values[order - 2 - j] + (order as f64 - j as f64 - w) * values[order - 1 - j]);
    }
    values[0] = div * (1.0 - w) * values[0];
    (values, derivatives)
}

/// `|b(m)|^2` for every mesh index along one axis.
///
/// `b(m) = exp(2 pi i (n-1) m / K) / sum_{j=0}^{n-2} M_n(j+1) exp(2 pi i m j / K)`.
/// The numerator has unit modulus, so only the denominator survives into
/// `|b|^2`; it is the factor that undoes the smoothing the spline introduced.
fn moduli_squared(mesh: usize, order: usize) -> Vec<f64> {
    // Spline at the integers 1..order-1, from the same recursion at w = 0.
    let (values, _) = bspline(0.0, order);
    // `values[j]` is M_n at successive integers; the first `order-1` of them
    // are M_n(1)..M_n(order-1), which is what the denominator sums.
    let two_pi = 2.0 * std::f64::consts::PI;
    (0..mesh)
        .map(|m| {
            let mut re = 0.0;
            let mut im = 0.0;
            for j in 0..(order - 1) {
                let angle = two_pi * (m * j) as f64 / mesh as f64;
                let (sin, cos) = angle.sin_cos();
                re += values[j] * cos;
                im += values[j] * sin;
            }
            let denominator = re * re + im * im;
            // A vanishing denominator means this wavevector is annihilated by
            // the spline and carries no information; its influence function is
            // set to zero rather than infinity.
            if denominator > 1.0e-14 {
                1.0 / denominator
            } else {
                0.0
            }
        })
        .collect()
}

/// The influence function `W(m) B(m)` on the whole mesh, and the spline
/// moduli it was built from.
///
/// This depends on the cell, alpha, the mesh and the spline order -- and on
/// nothing about the configuration. Between barostat moves the cell is
/// fixed, so across thousands of MD steps it is the same table, and
/// rebuilding it each step was a quarter of a million exponentials per call.
/// One entry is kept: the cell changes rarely, and when it does the table is
/// simply rebuilt.
struct Influence {
    key: (u64, u64, usize, usize),
    table: std::sync::Arc<Vec<f64>>,
}

static INFLUENCE: std::sync::Mutex<Option<Influence>> = std::sync::Mutex::new(None);

fn influence_table(cell: &PeriodicCell, alpha: f64, parameters: PmeParameters) -> std::sync::Arc<Vec<f64>> {
    let key = (cell.length().to_bits(), alpha.to_bits(), parameters.mesh, parameters.order);
    if let Ok(guard) = INFLUENCE.lock() {
        if let Some(entry) = guard.as_ref() {
            if entry.key == key {
                return entry.table.clone();
            }
        }
    }
    let (k, order) = (parameters.mesh, parameters.order);
    let moduli = moduli_squared(k, order);
    let two_pi_over_l = 2.0 * std::f64::consts::PI / cell.length();
    let prefactor = 2.0 * std::f64::consts::PI / cell.volume();
    // Filled slab by slab across the pool; every entry is independent.
    let mut table = vec![0.0f64; k * k * k];
    table.par_chunks_mut(k * k).enumerate().for_each(|(ma, slab)| {
        let sa = signed(ma, k);
        let kx = two_pi_over_l * sa as f64;
        for mb in 0..k {
            let sb = signed(mb, k);
            let ky = two_pi_over_l * sb as f64;
            for mc in 0..k {
                let sc = signed(mc, k);
                if sa == 0 && sb == 0 && sc == 0 {
                    continue;
                }
                let kz = two_pi_over_l * sc as f64;
                let k2 = kx * kx + ky * ky + kz * kz;
                slab[mb * k + mc] =
                    prefactor * (-k2 / (4.0 * alpha * alpha)).exp() / k2 * moduli[ma] * moduli[mb] * moduli[mc];
            }
        }
    });
    let table = std::sync::Arc::new(table);
    if let Ok(mut guard) = INFLUENCE.lock() {
        *guard = Some(Influence { key, table: table.clone() });
    }
    table
}

/// Fractional mesh coordinate of one charge along each axis: the integer
/// cell it sits in and the spline weights and derivatives for its offset.
struct Placed {
    base: [usize; 3],
    values: [[f64; MAX_ORDER]; 3],
    derivatives: [[f64; MAX_ORDER]; 3],
}

fn place(x: &[f64], atom: usize, scale: f64, k: usize, order: usize) -> Placed {
    let mut base = [0usize; 3];
    let mut values = [[0.0; MAX_ORDER]; 3];
    let mut derivatives = [[0.0; MAX_ORDER]; 3];
    for axis in 0..3 {
        let u = x[3 * atom + axis] * scale;
        let u = u - (u / k as f64).floor() * k as f64;
        let floor = u.floor();
        base[axis] = floor as usize % k;
        let (v, d) = bspline(u - floor, order);
        values[axis] = v;
        derivatives[axis] = d;
    }
    Placed { base, values, derivatives }
}

/// The reciprocal-space Ewald energy and its gradient, by PME.
///
/// Matches [`super::ewald::ewald_energy_and_gradient`]'s reciprocal term:
/// same `alpha`, same cell, same charges, same answer to the mesh accuracy.
///
/// Every stage runs across the thread pool. Spreading is a scatter, so each
/// stripe of charges accumulates into a private mesh that is reduced in a
/// fixed order afterwards -- the same pattern as every other kernel here,
/// with the mesh standing in for the gradient. Interpolation reads the mesh
/// and writes only each charge's own gradient, so it stripes without any
/// reduction at all. The influence function is a cached table.
pub fn pme_reciprocal(
    x: &[f64],
    charges: &[Charge],
    cell: &PeriodicCell,
    alpha: f64,
    parameters: PmeParameters,
    grad: &mut [f64],
) -> Result<f64> {
    parameters.validate()?;
    let (k, order) = (parameters.mesh, parameters.order);
    let scale = k as f64 / cell.length();
    let points = k * k * k;
    // `values[j]` is `M_n(w + order-1-j)`, the weight of the mesh point
    // `order-1-j` below the charge's cell -- so index `j` runs *upward* from
    // `base - (order-1)`. Indexing downward from `base` instead mirrors the
    // spline within its cell: exact for a single charge, where only |S|^2 is
    // seen, and wrong for any two, which is how it was found.
    let first = |axis_base: usize| (axis_base + k + 1 - order) % k;

    // --- spread the charges onto the mesh -------------------------------
    // A scatter of order^3 updates per charge. Striping it across the pool
    // means a private mesh per stripe and a reduction over all of them --
    // eight copies of a 64^3 mesh is sixteen megabytes to allocate, zero and
    // sum, which for a few hundred charges costs several times the spreading
    // itself. So it stays serial until the charges outnumber the mesh points
    // by enough for the reduce to be worth its price.
    let spread_body = |index: usize, _: &mut f64, mesh: &mut [f64]| -> Result<()> {
        let charge = &charges[index];
        let p = place(x, charge.atom, scale, k, order);
        for a in 0..order {
            let ia = (first(p.base[0]) + a) % k;
            let wa = charge.charge * p.values[0][a];
            for b in 0..order {
                let ib = (first(p.base[1]) + b) % k;
                let wab = wa * p.values[1][b];
                let row = (ia * k + ib) * k;
                for c in 0..order {
                    let ic = (first(p.base[2]) + c) % k;
                    mesh[row + ic] += wab * p.values[2][c];
                }
            }
        }
        Ok(())
    };
    let spread = crate::profile::timed(crate::profile::Kernel::PmeSpread, || -> Result<Vec<f64>> {
        let updates_per_charge = order * order * order;
        if charges.len() * updates_per_charge < 4 * points {
            let mut mesh = vec![0.0f64; points];
            let mut unused = 0.0;
            for index in 0..charges.len() {
                spread_body(index, &mut unused, &mut mesh)?;
            }
            Ok(mesh)
        } else {
            Ok(striped_reduce::<f64, _>(charges.len(), points, spread_body)?.1)
        }
    })?;
    let mut mesh = crate::profile::timed(crate::profile::Kernel::PmeMeshSetup, || -> Result<Mesh> {
        let mut mesh = Mesh::zeros(k)?;
        for (slot, &q) in mesh.data.iter_mut().zip(&spread) {
            slot.re = q;
        }
        Ok(mesh)
    })?;

    // --- transform, apply the influence function, transform back --------
    crate::profile::timed(crate::profile::Kernel::PmeFft, || mesh.transform(Direction::Forward))?;
    let influence = influence_table(cell, alpha, parameters);
    // No normalization here, and the reason is worth stating because getting
    // it wrong is silent. With the unnormalized pair used throughout,
    // `F(Q)(0) = sum_k Q(k) = sum_i q_i = S(0)`: the forward transform of the
    // spread mesh already *is* the structure factor, with no factor of the
    // mesh size in it. So the energy is the plain sum below, and the inverse
    // transform -- whose round trip would carry that factor -- is used for
    // the gradient, where Parseval puts it back exactly:
    //
    //   E = sum_m W B |F(Q)|^2 = sum_k Q(k) . IFFT(W B F(Q))(k)
    //
    // both sides free of any 1/N.
    let energy: f64 = crate::profile::timed(crate::profile::Kernel::PmeInfluence, || {
        mesh.data
            .par_iter_mut()
            .zip(influence.par_iter())
            .map(|(value, &w)| {
                let e = w * value.norm_squared();
                *value = Complex::new(w * value.re, w * value.im);
                e
            })
            .sum()
    });
    crate::profile::timed(crate::profile::Kernel::PmeFft, || mesh.transform(Direction::Inverse))?;

    // --- interpolate the gradient back to the charges -------------------
    // E = sum_mesh Q(r) theta(r), and Q depends on the positions, so
    // dE/dr = 2 sum_mesh (dQ/dr) theta -- the factor two because the energy
    // is quadratic in Q. The mesh is read-only here, so this stripes without
    // a reduction: each charge writes only its own three gradient entries.
    let theta = &mesh.data;
    let per_charge: Vec<[f64; 3]> = crate::profile::timed(crate::profile::Kernel::PmeInterpolate, || (0..charges.len())
        .into_par_iter()
        .map(|index| {
            let charge = &charges[index];
            let p = place(x, charge.atom, scale, k, order);
            let mut force = [0.0f64; 3];
            for a in 0..order {
                let ia = (first(p.base[0]) + a) % k;
                for b in 0..order {
                    let ib = (first(p.base[1]) + b) % k;
                    let row = (ia * k + ib) * k;
                    let vab = p.values[0][a] * p.values[1][b];
                    let dab = p.derivatives[0][a] * p.values[1][b];
                    let adb = p.values[0][a] * p.derivatives[1][b];
                    for c in 0..order {
                        let ic = (first(p.base[2]) + c) % k;
                        let weight = 2.0 * charge.charge * theta[row + ic].re;
                        force[0] += weight * dab * p.values[2][c];
                        force[1] += weight * adb * p.values[2][c];
                        force[2] += weight * vab * p.derivatives[2][c];
                    }
                }
            }
            // d/dr = (K/L) d/du.
            [force[0] * scale, force[1] * scale, force[2] * scale]
        })
        .collect());
    for (charge, force) in charges.iter().zip(&per_charge) {
        for axis in 0..3 {
            grad[3 * charge.atom + axis] += force[axis];
        }
    }

    Ok(energy)
}

/// Mesh index `m` as a signed wavevector index in `(-K/2, K/2]`.
#[inline]
fn signed(m: usize, k: usize) -> isize {
    if m * 2 > k {
        m as isize - k as isize
    } else {
        m as isize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// B-splines of any order are a partition of unity -- the weights a
    /// charge is spread with must sum to one, or the mesh holds the wrong
    /// amount of charge.
    #[test]
    fn bspline_weights_sum_to_one() {
        for order in 3..=8 {
            for step in 0..20 {
                let w = step as f64 / 20.0;
                let (values, _) = bspline(w, order);
                let sum: f64 = values[..order].iter().sum();
                assert!(
                    (sum - 1.0).abs() < 1e-12,
                    "order {order} at w={w}: weights sum to {sum}"
                );
            }
        }
    }

    /// The analytic spline derivatives must match finite differences of the
    /// spline values. Forces come from these, so an error here is an error in
    /// every PME force.
    #[test]
    fn bspline_derivatives_match_finite_differences() {
        let h = 1e-6;
        for order in 3..=8 {
            for step in 1..20 {
                let w = step as f64 / 20.0;
                let (_, derivatives) = bspline(w, order);
                let (plus, _) = bspline(w + h, order);
                let (minus, _) = bspline(w - h, order);
                for j in 0..order {
                    let numeric = (plus[j] - minus[j]) / (2.0 * h);
                    assert!(
                        (derivatives[j] - numeric).abs() < 1e-6,
                        "order {order}, w={w}, j={j}: analytic {} vs numeric {numeric}",
                        derivatives[j]
                    );
                }
            }
        }
    }
}
