//! GGA exchange-correlation energy and matrix on the NAO grid.

use anyhow::{ensure, Result};
use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;

use crate::correlation::dft::functionals::{GgaFunctional, GgaOutput};
use crate::numeric::tensor_contractions::row_major_matrix_product_right_transposed;

use super::super::eval::{DerivativeOrder, GridAoCache};
use super::super::tolerances::NaoTolerances;
use super::super::{NaoBasis, NaoGrid};
use super::density::{batch_density, batch_density_from_occupied};

/// Exchange-correlation energy, matrix, and integrated electron count.
#[derive(Clone, Debug)]
pub struct GgaXcResult {
    pub energy: f64,
    pub matrix: Array2<f64>,
    pub integrated_electrons: f64,
}

/// Assembles `E_xc` and `V_xc` for a closed-shell density with a GGA.
///
/// The gradient term uses the spin-summed form. Writing `sigma = |grad rho|^2`
/// and holding `grad rho_alpha = grad rho_beta = grad rho / 2`, the chain rule
/// through the three spin-resolved invariants LibXC reports collapses to a
/// single coefficient `(v_sigma_aa + v_sigma_ab + v_sigma_bb) / 2` multiplying
/// `grad rho . grad(phi_u phi_v)`. That matches the spin-resolved convention
/// the Gaussian GGA integrator already uses, evaluated at zero polarization.
pub fn gga_exchange_correlation<F: GgaFunctional>(
    basis: &NaoBasis,
    grid: &NaoGrid,
    density_matrix: ArrayView2<'_, f64>,
    functional: &F,
    tolerances: &NaoTolerances,
) -> GgaXcResult {
    gga_exchange_correlation_cached(
        basis,
        grid,
        density_matrix,
        None,
        functional,
        tolerances,
        None,
    )
}

/// As [`gga_exchange_correlation`], reusing precomputed orbital values.
///
/// The cache must have been built from the same basis and grid, and must carry
/// gradients: a generalized-gradient functional needs `grad rho`.
pub fn gga_exchange_correlation_cached<F: GgaFunctional>(
    basis: &NaoBasis,
    grid: &NaoGrid,
    density_matrix: ArrayView2<'_, f64>,
    occupied_orbitals: Option<ArrayView2<'_, f64>>,
    functional: &F,
    tolerances: &NaoTolerances,
    cache: Option<&GridAoCache>,
) -> GgaXcResult {
    gga_with_local_potential_cached(
        basis,
        grid,
        density_matrix,
        occupied_orbitals,
        functional,
        tolerances,
        cache,
        None,
    )
    .expect("GGA without a local-potential provider is infallible")
    .0
}

/// Share the density and matrix pass with an optional local-potential provider.
/// The provider returns `(v_local, E_local)` for the supplied spin-summed rho.
/// The result's energy is XC only, its matrix is `V_xc + V_local`, and the
/// separately returned energy is `E_local` (not necessarily half Tr[D V_local]).
pub(crate) fn gga_with_local_potential_cached<F: GgaFunctional>(
    basis: &NaoBasis,
    grid: &NaoGrid,
    density_matrix: ArrayView2<'_, f64>,
    occupied_orbitals: Option<ArrayView2<'_, f64>>,
    functional: &F,
    tolerances: &NaoTolerances,
    cache: Option<&GridAoCache>,
    local_provider: Option<&mut dyn FnMut(&[f64]) -> Result<(Vec<f64>, f64)>>,
) -> Result<(GgaXcResult, f64)> {
    let orbital_count = basis.orbital_count();
    // Keep the RI-LVL/global-RI paths unchanged. FFT's independent spatial
    // batches share read-only AO/density data and own all output scratch.
    let parallel = local_provider.is_some() && rayon::current_num_threads() > 1;
    let _blas_guard = parallel.then(crate::numeric::blas_threads::SingleThreadedBlas::acquire);
    let mut matrix = Array2::<f64>::zeros((orbital_count, orbital_count));
    let profile_enabled = std::env::var_os("BEHEMOTH_NAO_PROFILE").is_some();
    let density_start = profile_enabled.then(std::time::Instant::now);

    // LibXC is pointwise, so invoking it once for the whole molecular grid is
    // mathematically identical to one invocation per spatial batch. Keep the
    // spatial batches for sparse AO work, but decouple them from the functional
    // call to avoid thousands of tiny FFI calls during an SCF calculation.
    let owned_cache = cache.is_none().then(|| {
        GridAoCache::build(
            basis,
            grid,
            tolerances.orbital_value,
            DerivativeOrder::Gradient,
        )
    });
    let cache = cache
        .or(owned_cache.as_ref())
        .expect("a borrowed or locally built GGA AO cache must exist");

    let total_points = grid.len();
    let mut density_values = vec![0.0; total_points];
    let mut density_gradient: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; total_points]);

    // Exact-zero AO packing can make a spatial batch smaller than twice the
    // occupied space. There one D_active * phi product costs less than the
    // two products C^T * phi and 2 C * psi. Keep the existing RI route intact.
    // The SCF contract supplies C only when D = 2 C C^T (never for mixed D).
    let fft_density = local_provider.is_some();
    let evaluate_density = |values: &super::super::eval::BatchValues| match occupied_orbitals {
        Some(c) if !fft_density || values.orbital_count() > 2 * c.ncols() => {
            batch_density_from_occupied(values, c, true)
        }
        _ => batch_density(values, density_matrix, true),
    };

    if parallel {
        let fields: Vec<_> = grid
            .batches()
            .par_iter()
            .enumerate()
            .map(|(bi, _)| {
                let values = cache.batch(bi);
                let density = evaluate_density(values);
                // Discard the large D*phi scratch before collecting grid fields.
                (density.density, density.gradient)
            })
            .collect();
        for (batch, (rho, grad)) in grid.batches().iter().zip(fields) {
            density_values[batch.start..batch.end].copy_from_slice(&rho);
            for axis in 0..3 {
                density_gradient[axis][batch.start..batch.end].copy_from_slice(&grad[axis]);
            }
        }
    } else {
        for (batch_index, batch) in grid.batches().iter().enumerate() {
            let values = cache.batch(batch_index);
            if values.orbital_count() == 0 {
                continue;
            }
            let density = evaluate_density(values);
            density_values[batch.start..batch.end].copy_from_slice(&density.density);
            for axis in 0..3 {
                density_gradient[axis][batch.start..batch.end]
                    .copy_from_slice(&density.gradient[axis]);
            }
        }
    }

    let mut sigma = vec![0.0; total_points];
    for point in 0..total_points {
        sigma[point] = (0..3)
            .map(|axis| density_gradient[axis][point] * density_gradient[axis][point])
            .sum();
    }
    let density_seconds = density_start.map_or(0.0, |start| start.elapsed().as_secs_f64());
    let evaluate_functional = || {
        let start = profile_enabled.then(std::time::Instant::now);
        let mut outputs = vec![GgaOutput::default(); total_points];
        if parallel {
            outputs
                .par_chunks_mut(8192)
                .enumerate()
                .for_each(|(i, out)| {
                    let start = i * 8192;
                    functional.evaluate_restricted_batch(
                        &density_values[start..start + out.len()],
                        &sigma[start..start + out.len()],
                        out,
                    );
                });
        } else {
            functional.evaluate_restricted_batch(&density_values, &sigma, &mut outputs);
        }
        (
            outputs,
            start.map_or(0.0, |start| start.elapsed().as_secs_f64()),
        )
    };
    let ((local_potential, local_energy), (outputs, functional_seconds)) = match local_provider {
        Some(provider) if parallel => {
            // Both tasks depend only on the completed density. Keep FFTW and
            // its non-Send provider on the caller; only the pointwise XC task
            // is spawned. Both nested loops share the existing Rayon pool.
            let mut xc = None;
            let (potential, energy) = rayon::in_place_scope(|scope| {
                scope.spawn(|_| xc = Some(evaluate_functional()));
                provider(&density_values)
            })?;
            if profile_enabled {
                eprintln!(
                    "NAO GGA profile: Poisson and LibXC overlap; component clocks are not additive"
                );
            }
            (
                (Some(potential), energy),
                xc.expect("scoped XC task completed"),
            )
        }
        Some(provider) => {
            let (potential, energy) = provider(&density_values)?;
            ((Some(potential), energy), evaluate_functional())
        }
        None => ((None, 0.0), evaluate_functional()),
    };
    if let Some(potential) = &local_potential {
        ensure!(
            potential.len() == total_points,
            "local potential grid mismatch"
        );
    }
    let assembly_start = profile_enabled.then(std::time::Instant::now);

    let weights = grid.weights();
    let mut energy = 0.0;
    let mut integrated_electrons = 0.0;
    let mut weighted_potential = vec![0.0; total_points];
    // Reuse the gradient fields for pointwise coefficients after sigma/LibXC.
    // These weights are independent of the AO, like the Gaussian GGA kernel.
    let mut axis_weight = density_gradient;
    for point in 0..total_points {
        let output = outputs[point];
        energy += weights[point] * output.energy_density;
        integrated_electrons += weights[point] * density_values[point];
        weighted_potential[point] =
            0.5 * (weights[point] * 0.5 * (output.potential_alpha + output.potential_beta));
        if let Some(potential) = &local_potential {
            // Symmetric completion below supplies the other half of V_local.
            weighted_potential[point] += 0.5 * weights[point] * potential[point];
        }
        let gradient_coefficient = weights[point]
            * 0.5
            * (output.potential_sigma_aa + output.potential_sigma_ab + output.potential_sigma_bb);
        for axis in &mut axis_weight {
            axis[point] *= gradient_coefficient;
        }
    }

    // FFT combines two local matrices in this pass. Reuse its temporary blocks
    // across spatial batches instead of allocating and zeroing each full block.
    // The non-FFT XC route retains its ordinary per-batch ndarray product.
    let shared_local_matrix = local_potential.is_some();
    let assemble = |first: usize, end: usize, matrix: &mut Array2<f64>| {
        let (mut weighted_scratch, mut cross_scratch) = if shared_local_matrix {
            let mut max_weighted = 0;
            let mut max_cross = 0;
            for bi in first..end {
                let v = cache.batch(bi);
                max_weighted = max_weighted.max(v.orbital_count() * v.point_count);
                max_cross = max_cross.max(v.orbital_count() * v.orbital_count());
            }
            (vec![0.0; max_weighted], vec![0.0; max_cross])
        } else {
            (Vec::new(), Vec::new())
        };
        for batch_index in first..end {
            let batch = &grid.batches()[batch_index];
            let values = cache.batch(batch_index);
            let active = values.orbital_count();
            if active == 0 {
                continue;
            }
            let point_count = values.point_count;
            let potential = &weighted_potential[batch.start..batch.end];
            let wx = &axis_weight[0][batch.start..batch.end];
            let wy = &axis_weight[1][batch.start..batch.end];
            let wz = &axis_weight[2][batch.start..batch.end];

            // V = X W^T + W X^T, where
            // W = v_rho X / 2 + v_sigma (grad rho . grad X).
            // AO values are already function-major in the cache, so view them
            // directly instead of copying an orbital block for every batch.
            let orbital_block =
                ArrayView2::from_shape((active, point_count), values.values.as_slice())
                    .expect("cached GGA AO values must be rectangular");
            let mut owned_weighted =
                (!shared_local_matrix).then(|| vec![0.0; active * point_count]);
            let weighted = match owned_weighted.as_mut() {
                Some(v) => v.as_mut_slice(),
                None => &mut weighted_scratch[..active * point_count],
            };
            for (column, row) in weighted.chunks_exact_mut(point_count).enumerate() {
                let values_row = values.column(column);
                let dx = values.gradient_column(0, column);
                let dy = values.gradient_column(1, column);
                let dz = values.gradient_column(2, column);
                for p in 0..point_count {
                    row[p] = wx[p] * dx[p]
                        + wy[p] * dy[p]
                        + wz[p] * dz[p]
                        + potential[p] * values_row[p];
                }
            }

            let owned_cross;
            let cross = if shared_local_matrix {
                let output = &mut cross_scratch[..active * active];
                row_major_matrix_product_right_transposed(
                    active,
                    point_count,
                    active,
                    &values.values,
                    weighted,
                    output,
                );
                ArrayView2::from_shape((active, active), &*output).expect("rectangular GGA product")
            } else {
                let weighted_block = ArrayView2::from_shape((active, point_count), &*weighted)
                    .expect("rectangular weighted AO block");
                owned_cross = orbital_block.dot(&weighted_block.t());
                owned_cross.view()
            };
            for left in 0..active {
                let global_left = values.active_orbitals[left];
                for right in 0..=left {
                    let global_right = values.active_orbitals[right];
                    let sum = cross[(left, right)] + cross[(right, left)];
                    matrix[(global_left, global_right)] += sum;
                    if global_left != global_right {
                        matrix[(global_right, global_left)] += sum;
                    }
                }
            }
        }
    };
    if parallel {
        // Keep only one dense partial per worker at a time. The 64-batch
        // groups and their merge order remain unchanged across worker counts.
        const GROUP: usize = 64;
        let groups = cache.batch_count().div_ceil(GROUP);
        let workers = rayon::current_num_threads();
        for first in (0..groups).step_by(workers) {
            let parts: Vec<_> = (first..groups.min(first + workers))
                .into_par_iter()
                .map(|group| {
                    let mut part = Array2::zeros((orbital_count, orbital_count));
                    assemble(
                        group * GROUP,
                        ((group + 1) * GROUP).min(cache.batch_count()),
                        &mut part,
                    );
                    part
                })
                .collect();
            for part in parts {
                matrix += &part;
            }
        }
    } else {
        assemble(0, cache.batch_count(), &mut matrix);
    }

    if let Some(start) = assembly_start {
        eprintln!(
            "NAO GGA profile: density {:.3} ms LibXC {:.3} ms matrix {:.3} ms",
            1.0e3 * density_seconds,
            1.0e3 * functional_seconds,
            1.0e3 * start.elapsed().as_secs_f64(),
        );
    }

    Ok((
        GgaXcResult {
            energy,
            matrix,
            integrated_electrons,
        },
        local_energy,
    ))
}
