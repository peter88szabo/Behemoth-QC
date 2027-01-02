//! Value and first-derivative batches for semilocal XC quadrature.
//!
//! The spatial support bound only excludes whole shells that cannot pass
//! the subsequent per-AO test. For a surviving shell we evaluate *every*
//! point, even when some individual values are very small.

use super::{
    evaluate_shell_with_gradient, screening, AoValuesAndGradient, MolecularGridBatch,
    PreparedAoBasis, PreparedAoShell,
};

impl PreparedAoBasis {
    /// Upper bound in bytes for the four retained AO planes and their
    /// maps. Count candidate shells before doing any Gaussian work. This
    /// is useful when the dense estimate fails the cache budget. Stop as
    /// soon as a partial sum rules out the cache. Data are charged even
    /// for rows that the final per-AO test may subsequently discard.
    pub(crate) fn xc_cache_bytes(
        &self,
        grid: &super::super::molecular_grid::MolecularGrid,
        batch_size: usize,
        threshold: f64,
        allowance: usize,
    ) -> Option<usize> {
        let mut bytes = 0_usize;
        for start in (0..grid.len()).step_by(batch_size) {
            let batch = grid.batch(start..(start + batch_size).min(grid.len()));
            let rows = self
                .xc_shells(batch, threshold)
                .map(|shell| shell.output_count)
                .sum::<usize>();
            let entries = batch.len().checked_mul(4 * std::mem::size_of::<f64>())?;
            // Include capacity rounding for the growing u32 row map, four
            // ndarray headers and per-batch metadata, even on empty batches.
            let row_bytes = entries.checked_add(2 * std::mem::size_of::<u32>())?;
            let metadata = std::mem::size_of::<AoValuesAndGradient>()
                + std::mem::size_of::<Vec<u32>>()
                + 2 * std::mem::size_of::<usize>()
                + 4 * std::mem::size_of::<u32>();
            bytes = bytes
                .checked_add(rows.checked_mul(row_bytes)?)?
                .checked_add(metadata)?;
            if bytes > allowance {
                return None;
            }
        }
        Some(bytes)
    }

    /// The bound and evaluator must consider the exact same shell list
    /// on the already ordered spatial grid. A bounding box gives a lower
    /// bound on the squared distance (bohr²) of every point to a centre.
    fn xc_shells(
        &self,
        batch: MolecularGridBatch<'_>,
        threshold: f64,
    ) -> impl Iterator<Item = &PreparedAoShell> {
        let mut lower = [f64::INFINITY; 3];
        let mut upper = [f64::NEG_INFINITY; 3];
        for (axis, points) in [batch.x, batch.y, batch.z].iter().enumerate() {
            for &x in *points {
                lower[axis] = lower[axis].min(x);
                upper[axis] = upper[axis].max(x);
            }
        }
        self.shells.iter().filter(move |s| {
            threshold <= screening::DERIVATIVE_BOUND
                || screening::batch_distance_squared(s.center, lower, upper)
                    <= s.derivative_support_squared
        })
    }

    /// Evaluate whole candidate shells in original AO order. Return the global
    /// row map plus contiguous (AO, point) values and Cartesian derivatives
    /// in atomic units. A bounding box gives a lower bound on squared distance
    /// in bohr² for all points, regardless of spatial ordering. The support
    /// bound covers both spherical mixing and derivatives. Bypass it for
    /// thresholds below the bound, including tests with screening disabled.
    pub(crate) fn xc_gradient_candidates(
        &self,
        batch: MolecularGridBatch<'_>,
        threshold: f64,
    ) -> (Vec<usize>, AoValuesAndGradient) {
        let shells: Vec<_> = self.xc_shells(batch, threshold).collect();
        let count = shells.iter().map(|s| s.output_count).sum();
        let mut out = AoValuesAndGradient::zeros(count, batch.len());
        let mut rows = Vec::with_capacity(count);
        for shell in shells {
            let start = rows.len();
            rows.extend(shell.first_ao..shell.first_ao + shell.output_count);
            if shell.angular_momentum == 0 {
                sp::<false>(shell, batch, &mut out, start);
            } else if shell.angular_momentum == 1
                && shell
                    .normalized_coefficients
                    .chunks_exact(shell.exponents.len())
                    .all(|cs| cs == &shell.normalized_coefficients[..shell.exponents.len()])
            {
                sp::<true>(shell, batch, &mut out, start);
            } else {
                evaluate_shell_with_gradient(shell, self.representation, batch, &mut out, start);
            }
        }
        (rows, out)
    }
}

/// For contracted s and p shells the real spherical functions have the
/// same axes as the Cartesian ones. At each point form R = sum c exp(-a r²)
/// and T = sum a c exp(-a r²) just once. The p component u_j R has derivative
/// delta_ij R - 2 u_i u_j T, where u is the displacement from the centre
/// in bohr. Preserve primitive order and the original angular products.
/// Every coefficient already includes the primitive normalization. The p
/// contraction is shared only after checking all three coefficient rows.
fn sp<const P: bool>(
    shell: &PreparedAoShell,
    batch: MolecularGridBatch<'_>,
    out: &mut AoValuesAndGradient,
    start: usize,
) {
    let n = batch.len();
    let axes = if P {
        std::array::from_fn(|i| {
            shell.angular_components[i]
                .iter()
                .position(|&l| l == 1)
                .unwrap()
        })
    } else {
        [0; 3]
    };
    let values = out.values.as_slice_mut().unwrap();
    let [gx, gy, gz] = out.gradient.each_mut().map(|a| a.as_slice_mut().unwrap());
    for point in 0..n {
        let x = batch.x[point] - shell.center[0];
        let y = batch.y[point] - shell.center[1];
        let z = batch.z[point] - shell.center[2];
        let r2 = x * x + y * y + z * z;
        let mut radial = 0.0;
        let mut weighted = 0.0;
        for (&a, &c) in shell.exponents.iter().zip(&shell.normalized_coefficients) {
            let value = c * (-a * r2).exp();
            radial += value;
            weighted += a * value;
        }
        let d = [x, y, z];
        let offset = start * n + point;
        if P {
            let g = [
                -2.0 * x * weighted,
                -2.0 * y * weighted,
                -2.0 * z * weighted,
            ];
            for (j, &axis) in axes.iter().enumerate() {
                let idx = offset + j * n;
                let u = d[axis];
                let along = radial - 2.0 * (u * u) * weighted;
                values[idx] = u * radial;
                gx[idx] = if axis == 0 { along } else { u * g[0] };
                gy[idx] = if axis == 1 { along } else { u * g[1] };
                gz[idx] = if axis == 2 { along } else { u * g[2] };
            }
        } else {
            values[offset] = radial;
            gx[offset] = -2.0 * x * weighted;
            gy[offset] = -2.0 * y * weighted;
            gz[offset] = -2.0 * z * weighted;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
    use crate::molecule::Molecule;

    /// Compare the compact implementation with the independent general
    /// evaluator, including nodal planes, a nuclear centre, diffuse tails
    /// and a batch that does not retain any shell. A missing row must have
    /// negligible values *and* derivatives at every point.
    #[test]
    fn xc_candidate_rows_equal_unscreened_cartesian_and_spherical_rows() {
        let mol = Molecule::new(
            "3
water
O 0.0 0.0 0.0
H 0.95 0.0 0.0
H -0.24 0.92 0.0
",
        )
        .basis("def2-tzvp");
        for representation in [
            RhfBasisRepresentation::Cartesian,
            RhfBasisRepresentation::Spherical,
        ] {
            let basis = PreparedAoBasis::new(&mol, representation).unwrap();
            for offset in [0.0, 7.5, 26.0, 400.0] {
                let x = [offset, offset + 0.45, offset + 1.2, offset + 2.4];
                let batch = MolecularGridBatch {
                    x: &x,
                    y: &[0., -0.2, 0., 1.4],
                    z: &[0., 0.26, 0.61, -2.0],
                    owners: &[0; 4],
                    weights: &[1.; 4],
                };
                let expected = basis.evaluate_batch_with_gradient(batch);
                for threshold in [0., 1e-14] {
                    let (rows, actual) = basis.xc_gradient_candidates(batch, threshold);
                    assert!(rows.windows(2).all(|p| p[0] < p[1]));
                    if threshold == 0. {
                        assert_eq!(rows.len(), basis.number_of_aos());
                    }
                    if offset == 400. && threshold > 0. {
                        assert!(rows.is_empty());
                    }
                    for (reference, compact) in std::iter::once((&expected.values, &actual.values))
                        .chain(expected.gradient.iter().zip(&actual.gradient))
                    {
                        for i in 0..reference.nrows() {
                            if let Ok(local) = rows.binary_search(&i) {
                                assert_eq!(reference.row(i), compact.row(local));
                            } else {
                                assert!(reference.row(i).iter().all(|v| v.abs() < threshold));
                            }
                        }
                    }
                }
            }
        }
    }
    /// The cache planner may decline a fitting layout but must never
    /// admit one above the cap. A widely separated dimer makes the gap
    /// between dense and compact estimates large enough to test both.
    #[test]
    fn spatial_cache_bound_covers_all_candidate_rows_and_honours_the_cap() {
        use crate::correlation::dft::{MolecularGrid, MolecularGridOptions};
        let mol = Molecule::new(
            "2
separated helium atoms
He 0 0 0
He 40 0 0
",
        )
        .basis("cc-pvdz");
        let basis = PreparedAoBasis::new(&mol, RhfBasisRepresentation::Spherical).unwrap();
        let grid = MolecularGrid::build(
            &mol,
            &MolecularGridOptions {
                radial_points: 40,
                angular_points: 50,
                ..MolecularGridOptions::default()
            },
        )
        .unwrap()
        .spatially_ordered(64);
        let full = grid.len() * basis.number_of_aos() * 32;
        let bound = basis.xc_cache_bytes(&grid, 64, 1e-14, usize::MAX).unwrap();
        assert!(bound < full);
        assert!(basis.xc_cache_bytes(&grid, 64, 1e-14, bound - 1).is_none());
        assert_eq!(basis.xc_cache_bytes(&grid, 64, 1e-14, bound), Some(bound));
        let mut elements = 0;
        for start in (0..grid.len()).step_by(64) {
            let batch = grid.batch(start..(start + 64).min(grid.len()));
            let (rows, ao) = basis.xc_gradient_candidates(batch, 1e-14);
            elements += ao.values.len() * 32 + rows.len() * 4;
        }
        assert!(elements <= bound);
    }
}
