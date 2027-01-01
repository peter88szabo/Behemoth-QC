//! Electron density and its gradient on a batch of grid points.

use ndarray::ArrayView2;

use super::super::eval::BatchValues;

use crate::numeric::tensor_contractions::row_major_matrix_product;
/// Density and optional density gradient across one batch.
#[derive(Clone, Debug, Default)]
pub struct BatchDensity {
    /// Total electron density at each point.
    pub density: Vec<f64>,
    /// Cartesian components of `grad rho`, empty when not requested.
    pub gradient: [Vec<f64>; 3],
    /// `sum_j D_ij phi_j` per point, kept because the density gradient and the
    /// nuclear gradient both need it and it costs a matrix product to rebuild.
    pub contracted: Vec<f64>,
}

impl BatchDensity {
    /// `contracted` entry for active orbital `column` at `point`.
    #[inline]
    pub fn contracted_at(&self, column: usize, point: usize, point_count: usize) -> f64 {
        self.contracted[column * point_count + point]
    }
}

/// Evaluates `rho = sum_uv D_uv phi_u phi_v` and optionally `grad rho`.
///
/// `density_matrix` is the full spin-summed matrix in the molecular AO
/// ordering; only the rows and columns named by `values.active_orbitals` are
/// touched, which is what makes the screened batch loop worthwhile.
pub fn batch_density(
    values: &BatchValues,
    density_matrix: ArrayView2<'_, f64>,
    need_gradient: bool,
) -> BatchDensity {
    let orbital_count = values.orbital_count();
    let point_count = values.point_count;
    let mut result = BatchDensity {
        density: vec![0.0; point_count],
        gradient: [
            if need_gradient {
                vec![0.0; point_count]
            } else {
                Vec::new()
            },
            if need_gradient {
                vec![0.0; point_count]
            } else {
                Vec::new()
            },
            if need_gradient {
                vec![0.0; point_count]
            } else {
                Vec::new()
            },
        ],
        contracted: vec![0.0; orbital_count * point_count],
    };
    if orbital_count == 0 || point_count == 0 {
        return result;
    }
    // Gather the screened density block once, then contract all points with a
    // size-thresholded dense kernel. The previous scalar left/right/point loop
    // repeated this matrix-vector product independently at every grid point.
    let mut active_density = vec![0.0; orbital_count * orbital_count];
    for left in 0..orbital_count {
        let global_left = values.active_orbitals[left];
        for right in 0..orbital_count {
            active_density[left * orbital_count + right] =
                density_matrix[(global_left, values.active_orbitals[right])];
        }
    }
    row_major_matrix_product(
        orbital_count,
        orbital_count,
        point_count,
        &active_density,
        &values.values,
        &mut result.contracted,
    );

    finish_density(values, need_gradient, &mut result);
    result
}

/// Project all three AO derivative blocks with one gathered active matrix.
/// This is the same row-major dense kernel used by the energy/Fock path.
/// It replaces repeated scalar AXPY loops in kinetic and GGA force assembly.
pub(crate) fn batch_projected_gradients(
    values: &BatchValues,
    matrix: ArrayView2<'_, f64>,
) -> [Vec<f64>; 3] {
    let n = values.orbital_count();
    let points = values.point_count;
    let mut result = std::array::from_fn(|_| vec![0.0; n * points]);
    if n == 0 || points == 0 {
        return result;
    }
    let mut active = vec![0.0; n * n];
    for (i, &gi) in values.active_orbitals.iter().enumerate() {
        for (j, &gj) in values.active_orbitals.iter().enumerate() {
            active[i * n + j] = matrix[(gi, gj)];
        }
    }
    for (input, output) in [&values.gradient_x, &values.gradient_y, &values.gradient_z]
        .into_iter()
        .zip(&mut result)
    {
        row_major_matrix_product(n, n, points, &active, input, output);
    }
    result
}

/// Evaluates the same density from its closed-shell occupied-orbital factor.
///
/// With `D = 2 C_occ C_occ^T`, first form `psi = C_occ^T phi` and then
/// `D phi = 2 C_occ psi`. When the occupied space is much smaller than the AO
/// space this replaces one active-AO-square product with two rectangular
/// products. The returned `contracted` field has exactly the same meaning as
/// in [`batch_density`].
pub fn batch_density_from_occupied(
    values: &BatchValues,
    occupied: ArrayView2<'_, f64>,
    need_gradient: bool,
) -> BatchDensity {
    let orbital_count = values.orbital_count();
    let point_count = values.point_count;
    let occupied_count = occupied.ncols();
    assert!(
        values
            .active_orbitals
            .iter()
            .all(|&global| global < occupied.nrows()),
        "occupied coefficients do not span every active AO"
    );

    let mut result = BatchDensity {
        density: vec![0.0; point_count],
        gradient: std::array::from_fn(|_| {
            if need_gradient {
                vec![0.0; point_count]
            } else {
                Vec::new()
            }
        }),
        contracted: vec![0.0; orbital_count * point_count],
    };
    if orbital_count == 0 || point_count == 0 || occupied_count == 0 {
        return result;
    }

    let mut coefficients = vec![0.0; orbital_count * occupied_count];
    let mut transposed = vec![0.0; occupied_count * orbital_count];
    for local in 0..orbital_count {
        let global = values.active_orbitals[local];
        for orbital in 0..occupied_count {
            let coefficient = occupied[(global, orbital)];
            coefficients[local * occupied_count + orbital] = 2.0 * coefficient;
            transposed[orbital * orbital_count + local] = coefficient;
        }
    }
    let mut orbital_values = vec![0.0; occupied_count * point_count];
    row_major_matrix_product(
        occupied_count,
        orbital_count,
        point_count,
        &transposed,
        &values.values,
        &mut orbital_values,
    );
    row_major_matrix_product(
        orbital_count,
        occupied_count,
        point_count,
        &coefficients,
        &orbital_values,
        &mut result.contracted,
    );

    finish_density(values, need_gradient, &mut result);
    result
}

/// Share each D*phi load across rho and all three derivatives, as in the
/// Gaussian GGA integrator. Point-contiguous slices allow vectorization and
/// avoid three extra passes over the contracted block. Its public meaning is
/// unchanged: nuclear-gradient callers can still reuse result.contracted.
fn finish_density(values: &BatchValues, need_gradient: bool, result: &mut BatchDensity) {
    let points = values.point_count;
    if need_gradient {
        debug_assert!(values.has_gradients());
        let [gx, gy, gz] = &mut result.gradient;
        for local in 0..values.orbital_count() {
            let phi = values.column(local);
            let dx = values.gradient_column(0, local);
            let dy = values.gradient_column(1, local);
            let dz = values.gradient_column(2, local);
            let contracted = &result.contracted[local * points..(local + 1) * points];
            for p in 0..points {
                let c = contracted[p];
                result.density[p] += phi[p] * c;
                gx[p] += dx[p] * c;
                gy[p] += dy[p] * c;
                gz[p] += dz[p] * c;
            }
        }
        for component in &mut result.gradient {
            for value in component {
                *value *= 2.0;
            }
        }
    } else {
        for local in 0..values.orbital_count() {
            let phi = values.column(local);
            let contracted = &result.contracted[local * points..(local + 1) * points];
            for p in 0..points {
                result.density[p] += phi[p] * contracted[p];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn projected_gradients_match_scalar_with_screening_and_strided_matrix() {
        let full = Array2::from_shape_fn((14, 14), |(i, j)| {
            if (i + j) % 6 == 0 {
                0.0
            } else {
                ((i * 14 + j) as f64 * 0.37).sin()
            }
        });
        let matrix = full.slice(ndarray::s![..;2, ..;2]);
        for points in [0, 3, 192] {
            let values = BatchValues {
                point_count: points,
                active_orbitals: vec![0, 1, 3, 5, 6],
                gradient_x: (0..5 * points).map(|i| (i as f64 * 0.17).cos()).collect(),
                gradient_y: (0..5 * points).map(|i| (i as f64 * 0.21).sin()).collect(),
                gradient_z: (0..5 * points).map(|i| (i as f64 * 0.47).cos()).collect(),
                ..Default::default()
            };
            let projected = batch_projected_gradients(&values, matrix);
            for axis in 0..3 {
                for (i, &gi) in values.active_orbitals.iter().enumerate() {
                    for p in 0..points {
                        let reference: f64 = values
                            .active_orbitals
                            .iter()
                            .enumerate()
                            .map(|(j, &gj)| matrix[(gi, gj)] * values.gradient_column(axis, j)[p])
                            .sum();
                        assert!((projected[axis][i * points + p] - reference).abs() < 2e-13);
                    }
                }
            }
        }
        assert!(batch_projected_gradients(&BatchValues::default(), matrix)
            .iter()
            .all(Vec::is_empty));
    }

    #[test]
    fn fused_density_gradient_matches_direct_pair_sums() {
        let points = 11;
        let values = BatchValues {
            point_count: points,
            active_orbitals: vec![0, 2, 4],
            values: (0..3 * points).map(|i| (0.37 * i as f64).sin()).collect(),
            gradient_x: (0..3 * points).map(|i| (0.23 * i as f64).cos()).collect(),
            gradient_y: (0..3 * points).map(|i| (0.19 * i as f64).sin()).collect(),
            gradient_z: (0..3 * points).map(|i| (0.47 * i as f64).cos()).collect(),
            ..Default::default()
        };
        let full = Array2::from_shape_fn((5, 4), |(i, j)| (0.29 * (4 * i + j) as f64).cos());
        let occupied = full.slice(ndarray::s![.., ..;2]);
        let d = 2.0 * occupied.dot(&occupied.t());
        for gradient in [false, true] {
            for result in [
                batch_density(&values, d.view(), gradient),
                batch_density_from_occupied(&values, occupied, gradient),
            ] {
                for p in 0..points {
                    let mut expected = [0.0; 4];
                    for (a, &ga) in values.active_orbitals.iter().enumerate() {
                        let mut contracted = 0.0;
                        for (b, &gb) in values.active_orbitals.iter().enumerate() {
                            let c = d[(ga, gb)] * values.column(b)[p];
                            contracted += c;
                            expected[0] += values.column(a)[p] * c;
                            for axis in 0..3 {
                                expected[axis + 1] += 2.0 * values.gradient_column(axis, a)[p] * c;
                            }
                        }
                        assert!((result.contracted_at(a, p, points) - contracted).abs() < 2e-13);
                    }
                    assert!((result.density[p] - expected[0]).abs() < 2e-13);
                    if gradient {
                        for axis in 0..3 {
                            assert!((result.gradient[axis][p] - expected[axis + 1]).abs() < 2e-13);
                        }
                    } else {
                        assert!(result.gradient.iter().all(Vec::is_empty));
                    }
                }
            }
        }
    }
}
