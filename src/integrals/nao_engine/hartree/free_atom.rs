//! Free-atom radial densities and their Hartree potentials.
//!
//! Delley's scheme is applied to the *difference* density
//! `delta_rho = rho - sum_A n_A^free`, because the difference carries no
//! nuclear cusp and its multipole expansion converges far faster than the
//! total density's. The subtracted part is added back analytically, one
//! spherical radial function per atom.
//!
//! Evaluation uses the logarithmic-mesh trick that OpenMX's fast radial
//! interpolator relies on: because the mesh is uniform in `ln r`, locating the
//! interpolation interval is one affine map and a floor rather than a binary
//! search, and the caller can pass `ln r` computed as `0.5 * ln(r^2)` to avoid
//! a square root entirely.
//!
//! # References
//!
//! * B. Delley, J. Chem. Phys. **92**, 508 (1990), for the difference-density
//!   formulation.
//! * T. Ozaki and co-workers' OpenMX radial interpolation strategy (see
//!   T. Ozaki, Phys. Rev. B **67**, 155108 (2003) and the code's `KumoF`
//!   routine) for the log-mesh `O(1)` index and branchless cubic.

use anyhow::{bail, Result};

use super::super::log_mesh::{lagrange_cubic, stencil};

/// One species' spherically averaged free-atom density and its potential,
/// tabulated on a mesh uniform in `ln r`.
#[derive(Clone, Debug)]
pub struct FreeAtomRadial {
    pub atomic_number: u32,
    first_radius: f64,
    log_step: f64,
    /// `n(r)`, the number density.
    density: Vec<f64>,
    /// `v_H[n](r)`, the Hartree potential of that density alone.
    potential: Vec<f64>,
    outer_radius: f64,
}

impl FreeAtomRadial {
    /// Builds the table from a converged spherical atomic solution.
    ///
    /// `radii` must be uniform in `ln r`, which every mesh the atomic solver
    /// produces is; the constructor verifies it rather than assuming.
    pub fn new(
        atomic_number: u32,
        radii: &[f64],
        density: &[f64],
        potential: &[f64],
    ) -> Result<Self> {
        if radii.len() < 8 {
            bail!("a free-atom table needs at least eight radii");
        }
        if radii.len() != density.len() || radii.len() != potential.len() {
            bail!(
                "free-atom table has {} radii but {} densities and {} potentials",
                radii.len(),
                density.len(),
                potential.len()
            );
        }
        if radii[0] <= 0.0 {
            bail!("a logarithmic radial mesh needs strictly positive radii");
        }
        let log_step = (radii[1] / radii[0]).ln();
        if !(log_step > 0.0) {
            bail!("the radial mesh must be increasing");
        }
        // The O(1) index is only valid on a uniform ln r mesh, so check it.
        for index in 1..radii.len() {
            let step = (radii[index] / radii[index - 1]).ln();
            if (step - log_step).abs() > 1.0e-8 * log_step {
                bail!(
                    "free-atom radii are not uniform in ln r: step {step} versus {log_step} \
                     at index {index}"
                );
            }
        }
        Ok(Self {
            atomic_number,
            first_radius: radii[0],
            log_step,
            density: density.to_vec(),
            potential: potential.to_vec(),
            outer_radius: radii[radii.len() - 1],
        })
    }

    #[inline]
    pub fn outer_radius(&self) -> f64 {
        self.outer_radius
    }

    /// Free-atom number density at radius `r`.
    #[inline]
    pub fn density_at(&self, r: f64) -> f64 {
        self.interpolate(&self.density, r, 0.0)
    }

    /// Free-atom Hartree potential at radius `r`.
    ///
    /// Beyond the tabulated range the atom is neutral only if the mesh reached
    /// far enough; the caller keeps the mesh long enough that the residual
    /// charge is negligible, and the tail is treated as the monopole of the
    /// enclosed charge, which is what the tabulated end value already encodes.
    #[inline]
    pub fn potential_at(&self, r: f64) -> f64 {
        if r >= self.outer_radius {
            // Monopole tail: v ~ v(r_max) * r_max / r.
            let edge = self.potential[self.potential.len() - 1];
            return edge * self.outer_radius / r;
        }
        self.interpolate(&self.potential, r, self.potential[0])
    }

    /// Derivative of the *same interpolant* as `density_at`, not a separately
    /// interpolated derivative table. Defined within each log-mesh interval.
    pub fn density_derivative_at(&self, r: f64) -> f64 {
        self.interpolate_derivative(&self.density, r)
    }

    /// Radial derivative, including the exact monopole continuation.
    pub fn potential_derivative_at(&self, r: f64) -> f64 {
        if r >= self.outer_radius {
            return -self.potential[self.potential.len() - 1] * self.outer_radius / (r * r);
        }
        self.interpolate_derivative(&self.potential, r)
    }

    fn interpolate_derivative(&self, table: &[f64], r: f64) -> f64 {
        if r <= self.first_radius || r >= self.outer_radius {
            return 0.0;
        }
        let (base, x) = stencil(r, self.first_radius, self.log_step, table.len());
        lagrange_cubic(
            x,
            table[base],
            table[base + 1],
            table[base + 2],
            table[base + 3],
        )
        .1 / (r * self.log_step)
    }

    #[inline]
    fn interpolate(&self, table: &[f64], r: f64, inside: f64) -> f64 {
        if r <= self.first_radius {
            return if inside != 0.0 { inside } else { table[0] };
        }
        if r >= self.outer_radius {
            return 0.0;
        }
        let (base, x) = stencil(r, self.first_radius, self.log_step, table.len());
        lagrange_cubic(
            x,
            table[base],
            table[base + 1],
            table[base + 2],
            table[base + 3],
        )
        .0
    }
}

/// The superposition of free-atom densities and potentials over a molecule.
#[derive(Clone, Debug)]
pub struct FreeAtomSuperposition {
    centers: Vec<[f64; 3]>,
    /// One table per atom; atoms of the same element share the same data.
    tables: Vec<usize>,
    distinct: Vec<FreeAtomRadial>,
}

impl FreeAtomSuperposition {
    /// `centers` and `atomic_numbers` are parallel; `distinct` supplies one
    /// table per element present.
    pub fn new(
        centers: &[[f64; 3]],
        atomic_numbers: &[u32],
        distinct: Vec<FreeAtomRadial>,
    ) -> Result<Self> {
        if centers.len() != atomic_numbers.len() {
            bail!(
                "{} centers but {} atomic numbers",
                centers.len(),
                atomic_numbers.len()
            );
        }
        let mut tables = Vec::with_capacity(centers.len());
        for &z in atomic_numbers {
            match distinct.iter().position(|table| table.atomic_number == z) {
                Some(index) => tables.push(index),
                None => bail!("no free-atom table supplied for element {z}"),
            }
        }
        Ok(Self {
            centers: centers.to_vec(),
            tables,
            distinct,
        })
    }

    /// `sum_A n_A^free(|r - R_A|)` at one point.
    pub fn density_at(&self, point: [f64; 3]) -> f64 {
        let mut total = 0.0;
        for (atom, &table) in self.tables.iter().enumerate() {
            let radial = &self.distinct[table];
            let r = distance(point, self.centers[atom]);
            if r < radial.outer_radius() {
                total += radial.density_at(r);
            }
        }
        total
    }

    /// `sum_A v_H[n_A^free](|r - R_A|)` at one point.
    pub fn potential_at(&self, point: [f64; 3]) -> f64 {
        let mut total = 0.0;
        for (atom, &table) in self.tables.iter().enumerate() {
            let radial = &self.distinct[table];
            total += radial.potential_at(distance(point, self.centers[atom]).max(1.0e-12));
        }
        total
    }

    pub(crate) fn centers(&self) -> &[[f64; 3]] {
        &self.centers
    }

    /// Spatial derivatives of one atom's contribution at a molecular point.
    /// Nuclear translation has the opposite sign; point-parent motion has
    /// the same sign. The potential's small-radius clamp matches `potential_at`.
    pub(crate) fn atom_gradients(&self, atom: usize, point: [f64; 3]) -> ([f64; 3], [f64; 3]) {
        let d: [f64; 3] = std::array::from_fn(|a| point[a] - self.centers[atom][a]);
        let r = d.iter().map(|v| v * v).sum::<f64>().sqrt();
        if r == 0.0 {
            return ([0.0; 3], [0.0; 3]);
        }
        let radial = &self.distinct[self.tables[atom]];
        let drho = radial.density_derivative_at(r) / r;
        let dv = if r > 1.0e-12 {
            radial.potential_derivative_at(r) / r
        } else {
            0.0
        };
        (d.map(|v| v * drho), d.map(|v| v * dv))
    }
}

#[inline]
fn distance(left: [f64; 3], right: [f64; 3]) -> f64 {
    let dx = left[0] - right[0];
    let dy = left[1] - right[1];
    let dz = left[2] - right[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[cfg(test)]
mod derivative_tests {
    use super::*;

    #[test]
    fn free_atom_derivatives_match_the_energy_interpolant_and_tail() {
        let radii: Vec<_> = (0..90).map(|i| 1e-4 * (i as f64 * 0.14).exp()).collect();
        let rho: Vec<_> = radii.iter().map(|r| (-2.0 * r).exp()).collect();
        let v: Vec<_> = radii.iter().map(|r| 1.0 / (1.0 + r)).collect();
        let table = FreeAtomRadial::new(1, &radii, &rho, &v).unwrap();
        for r in [
            0.0,
            5e-5,
            0.003217,
            0.157,
            1.373,
            10.39,
            2.0 * table.outer_radius(),
        ] {
            let h = 1e-6 * r.max(1e-4);
            let fd_rho = (table.density_at(r + h) - table.density_at(r - h)) / (2.0 * h);
            let fd_v = (table.potential_at(r + h) - table.potential_at(r - h)) / (2.0 * h);
            assert!(
                (fd_rho - table.density_derivative_at(r)).abs() < 2e-7,
                "rho at {r}"
            );
            assert!(
                (fd_v - table.potential_derivative_at(r)).abs() < 2e-7,
                "potential at {r}"
            );
        }
        // At a logarithmic knot test the selected right branch, not an
        // assumed smooth interpolation derivative across both stencils.
        let r = radii[40] * (1.0 + 1e-8);
        let h = r * 1e-9;
        let fd = (table.density_at(r + h) - table.density_at(r - h)) / (2.0 * h);
        assert!((fd - table.density_derivative_at(r)).abs() < 3e-5);
        let free = FreeAtomSuperposition::new(&[[0.3, -0.2, 0.5]], &[1], vec![table]).unwrap();
        let p = [0.73, 0.24, -0.16];
        let (dr, dv) = free.atom_gradients(0, p);
        for a in 0..3 {
            let mut plus = p;
            let mut minus = p;
            plus[a] += 1e-6;
            minus[a] -= 1e-6;
            assert!(((free.density_at(plus) - free.density_at(minus)) / 2e-6 - dr[a]).abs() < 2e-9);
            assert!(
                ((free.potential_at(plus) - free.potential_at(minus)) / 2e-6 - dv[a]).abs() < 2e-9
            );
        }
    }
}
