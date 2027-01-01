//! Nuclear gradients of the grid-based one-electron matrices.
//!
//! These return the gradient already contracted with a caller-supplied matrix,
//! `sum_uv A_uv dM_uv/dR`, rather than the full `(n, n, atoms, 3)` derivative
//! tensor, which would be both enormous and immediately contracted anyway.
//! The energy needs `A = D` for the core Hamiltonian and `A = W` (the
//! energy-weighted density) for the Pulay overlap term.
//!
//! For `M_uv = sum_g W_g phi_u o_g phi_v` the design notes give
//!
//! ```text
//! d_C M_uv = sum_g { (d_C W_g) phi_u o phi_v
//!                  + W_g (d_C phi_u) o phi_v
//!                  + W_g phi_u (d_C o) phi_v
//!                  + W_g phi_u o (d_C phi_v) }
//! ```
//!
//! with `d_C phi_u = (delta_{C,H} - delta_{C,A(u)}) grad phi_u`, where `H` is
//! the point's parent atom and `A(u)` the orbital's center. Both indicators
//! matter: keeping only the second is the standard way to get a gradient that
//! is wrong by exactly the grid's own motion.

use ndarray::{Array2, ArrayView2};

use super::eval::{evaluate_batch, evaluate_batch_to_order, DerivativeOrder, GridAoCache};
use super::gradient_batches::contract_gradient_batches;
use super::tolerances::NaoTolerances;
use super::xc::density::{batch_density, batch_projected_gradients, BatchDensity};
use super::{NaoBasis, NaoGrid};

/// Which local operator sits between the orbitals.
pub enum LocalOperator<'a> {
    /// The identity, giving the overlap matrix.
    Identity,
    /// `-sum_B Z_B / |r - R_B|`, giving nuclear attraction.
    ///
    /// The nuclei listed here need not be the basis centers, which is what
    /// lets external point charges reuse the same path.
    NuclearAttraction(&'a [([f64; 3], f64)]),
}

/// `sum_uv A_uv dM_uv/dR`, shaped `(atoms, 3)`.
pub fn local_operator_gradient_contracted(
    basis: &NaoBasis,
    grid: &NaoGrid,
    centers: &[[f64; 3]],
    matrix: ArrayView2<'_, f64>,
    operator: &LocalOperator<'_>,
    tolerances: &NaoTolerances,
) -> Array2<f64> {
    local_operator_gradient_contracted_cached(
        basis, grid, centers, matrix, operator, tolerances, None,
    )
}

pub(crate) fn local_operator_gradient_contracted_cached(
    basis: &NaoBasis,
    grid: &NaoGrid,
    centers: &[[f64; 3]],
    matrix: ArrayView2<'_, f64>,
    operator: &LocalOperator<'_>,
    tolerances: &NaoTolerances,
    cache: Option<&GridAoCache>,
) -> Array2<f64> {
    let atom_count = centers.len();
    let atom_of_orbital = basis.atom_of_orbital();

    contract_gradient_batches(grid, centers, |batch_index, batch, partition, gradient| {
        let points = &grid.points()[batch.start..batch.end];
        let weights = &grid.weights()[batch.start..batch.end];
        let raw_weights = &grid.raw_weights()[batch.start..batch.end];
        let parents = &grid.parent_atom()[batch.start..batch.end];
        let fresh;
        let values = if let Some(cache) = cache {
            cache.batch(batch_index)
        } else {
            fresh = evaluate_batch(basis, points, batch, tolerances.orbital_value, true);
            &fresh
        };
        let active = values.orbital_count();
        if active == 0 {
            return;
        }
        let point_count = values.point_count;

        // `contracted` becomes (A phi)_u, `density` becomes phi.A.phi, and
        // `gradient` becomes 2 sum_u (grad phi_u)(A phi)_u -- exactly the
        // three quantities this derivative needs.
        let contracted = batch_density(&values, matrix, true);

        for point in 0..point_count {
            let parent = parents[point] as usize;
            let weight = weights[point];
            let quadratic = contracted.density[point];

            let operator_value = match operator {
                LocalOperator::Identity => 1.0,
                LocalOperator::NuclearAttraction(nuclei) => {
                    nuclear_potential(points[point], nuclei)
                }
            };

            // 1. Weight motion.
            if quadratic != 0.0 {
                let derivatives = partition.evaluate(points[point], parent);
                let scale = raw_weights[point] * quadratic * operator_value;
                if scale != 0.0 {
                    for atom in 0..atom_count {
                        for alpha in 0..3 {
                            gradient[(atom, alpha)] += scale * derivatives[atom][alpha];
                        }
                    }
                }
            }

            // 2. Operator motion, which only the nuclear term has.
            if let LocalOperator::NuclearAttraction(nuclei) = operator {
                if quadratic != 0.0 {
                    for &(position, charge) in nuclei.iter() {
                        let d = [
                            points[point][0] - position[0],
                            points[point][1] - position[1],
                            points[point][2] - position[2],
                        ];
                        let distance = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                        if distance <= 0.0 {
                            continue;
                        }
                        // d/dR_C of (-Z/|r - R_B|) with r moving with H.
                        let factor = charge / (distance * distance * distance);
                        let nucleus = nucleus_index(centers, position);
                        for alpha in 0..3 {
                            let term = weight * quadratic * factor * d[alpha];
                            gradient[(parent, alpha)] += term;
                            if let Some(index) = nucleus {
                                gradient[(index, alpha)] -= term;
                            }
                        }
                    }
                }
            }

            // 3. Basis motion, charged to each orbital's own center.
            let weighted = weight * operator_value;
            if weighted != 0.0 {
                for column in 0..active {
                    let global = values.active_orbitals[column];
                    let atom = atom_of_orbital[global];
                    let projected = contracted.contracted[column * point_count + point];
                    if projected == 0.0 {
                        continue;
                    }
                    for alpha in 0..3 {
                        let derivative = values.gradient_column(alpha, column)[point];
                        gradient[(atom, alpha)] -= 2.0 * weighted * derivative * projected;
                    }
                }

                // 4. Point motion, charged to the parent atom.
                for alpha in 0..3 {
                    gradient[(parent, alpha)] += weighted * contracted.gradient[alpha][point];
                }
            }
        }
    })
}

/// Packed-Hessian slot for a pair of Cartesian axes.
#[inline]
fn hessian_slot(a: usize, b: usize) -> usize {
    match (a.min(b), a.max(b)) {
        (0, 0) => 0,
        (1, 1) => 1,
        (2, 2) => 2,
        (0, 1) => 3,
        (0, 2) => 4,
        _ => 5,
    }
}

/// Contract `D d(T + V_nuc) - W dS` in one spatial pass. Each batch evaluates
/// AO Hessians once and shares the partition derivative across all three
/// operators; only batch-local scratch is retained. The separate kernels stay
/// available as independent references and for callers requesting one term.
#[allow(clippy::too_many_arguments)]
pub(crate) fn one_electron_pulay_gradient_contracted_cached(
    basis: &NaoBasis,
    grid: &NaoGrid,
    centers: &[[f64; 3]],
    nuclei: &[([f64; 3], f64)],
    density: ArrayView2<'_, f64>,
    energy_weighted: ArrayView2<'_, f64>,
    tolerances: &NaoTolerances,
    cache: Option<&GridAoCache>,
) -> Array2<f64> {
    one_electron_pulay_gradient_with_fields(
        basis,
        grid,
        centers,
        nuclei,
        density,
        energy_weighted,
        tolerances,
        cache,
        false,
        |_| Vec::new(),
    )
}

/// A local functional's coefficients before the shared force contraction.
/// `gradient_potential` is d e / d(grad rho), not d e / d sigma.
#[derive(Clone, Copy, Default)]
pub(crate) struct LocalGradientFields {
    pub energy_density: f64,
    pub potential: f64,
    pub gradient_potential: [f64; 3],
}

/// Combine local-functional coefficients with T+V+Pulay before contracting
/// AO derivatives. This shares both the point/AO pass and the SSF derivative,
/// retaining only batch-local fields. An empty field vector gives T+V+Pulay.
#[allow(clippy::too_many_arguments)]
pub(crate) fn one_electron_pulay_gradient_with_fields<F>(
    basis: &NaoBasis,
    grid: &NaoGrid,
    centers: &[[f64; 3]],
    nuclei: &[([f64; 3], f64)],
    density: ArrayView2<'_, f64>,
    energy_weighted: ArrayView2<'_, f64>,
    tolerances: &NaoTolerances,
    cache: Option<&GridAoCache>,
    need_density_gradient: bool,
    fields: F,
) -> Array2<f64>
where
    F: Fn(&BatchDensity) -> Vec<LocalGradientFields> + Sync,
{
    let atom_of_orbital = basis.atom_of_orbital();
    let nucleus_atoms: Vec<_> = nuclei
        .iter()
        .map(|&(position, _)| nucleus_index(centers, position))
        .collect();

    contract_gradient_batches(grid, centers, |batch_index, batch, partition, gradient| {
        let points = &grid.points()[batch.start..batch.end];
        let weights = &grid.weights()[batch.start..batch.end];
        let raw_weights = &grid.raw_weights()[batch.start..batch.end];
        let parents = &grid.parent_atom()[batch.start..batch.end];
        let fresh;
        let values = if let Some(cache) = cache {
            cache.batch(batch_index)
        } else {
            fresh = evaluate_batch_to_order(
                basis,
                points,
                batch,
                tolerances.orbital_value,
                DerivativeOrder::Hessian,
            );
            &fresh
        };
        let active = values.orbital_count();
        if active == 0 {
            return;
        }
        let point_count = values.point_count;
        // Parent and orbital motion are contracted together below, so no
        // separate spatial density-gradient arrays are needed for D or W.
        let d = batch_density(values, density, need_density_gradient);
        let w = batch_density(values, energy_weighted, false);
        let projected = batch_projected_gradients(values, density);
        let fields = fields(&d);
        assert!(fields.is_empty() || fields.len() == point_count);

        for point in 0..point_count {
            let field = fields.get(point).copied().unwrap_or_default();
            let parent = parents[point] as usize;
            let weight = weights[point];
            let rho = d.density[point];
            let mut potential = 0.0;
            // Share nuclear distances between V_nuc and its derivative.
            for (&(position, charge), &nucleus) in nuclei.iter().zip(&nucleus_atoms) {
                let delta = std::array::from_fn::<_, 3, _>(|a| points[point][a] - position[a]);
                let radius = delta.iter().map(|x| x * x).sum::<f64>().sqrt();
                if radius <= 0.0 {
                    continue;
                }
                potential -= charge / radius;
                if rho != 0.0 && nucleus != Some(parent) {
                    let factor = weight * rho * charge / (radius * radius * radius);
                    for alpha in 0..3 {
                        let term = factor * delta[alpha];
                        gradient[(parent, alpha)] += term;
                        if let Some(atom) = nucleus {
                            gradient[(atom, alpha)] -= term;
                        }
                    }
                }
            }

            let mut kinetic = 0.0;
            for beta in 0..3 {
                for column in 0..active {
                    kinetic += values.gradient_column(beta, column)[point]
                        * projected[beta][column * point_count + point];
                }
            }
            let scale = raw_weights[point]
                * (0.5 * kinetic + potential * rho - w.density[point] + field.energy_density);
            if scale != 0.0 {
                let derivatives = partition.evaluate(points[point], parent);
                for atom in 0..centers.len() {
                    for alpha in 0..3 {
                        gradient[(atom, alpha)] += scale * derivatives[atom][alpha];
                    }
                }
            }

            for column in 0..active {
                let atom = atom_of_orbital[values.active_orbitals[column]];
                if atom == parent {
                    continue;
                }
                let offset = column * point_count + point;
                let contracted = d.contracted[offset];
                let projected_dot = (0..3)
                    .map(|b| field.gradient_potential[b] * projected[b][offset])
                    .sum::<f64>();
                let local = 2.0
                    * ((potential + field.potential) * contracted - w.contracted[offset]
                        + projected_dot);
                let curvature = std::array::from_fn::<_, 3, _>(|b| {
                    projected[b][offset] + 2.0 * field.gradient_potential[b] * contracted
                });
                for alpha in 0..3 {
                    let mut term = local * values.gradient_column(alpha, column)[point];
                    for beta in 0..3 {
                        term += values.hessian_column(hessian_slot(alpha, beta), column)[point]
                            * curvature[beta];
                    }
                    term *= weight;
                    gradient[(parent, alpha)] += term;
                    gradient[(atom, alpha)] -= term;
                }
            }
        }
    })
}

/// `sum_uv A_uv dT_uv/dR` for the weak-form kinetic matrix, shaped `(atoms, 3)`.
///
/// `T_uv = 1/2 sum_g W_g grad phi_u . grad phi_v` is already a gradient-form
/// matrix, so differentiating it needs AO *Hessians*: the derivative of an AO
/// gradient with respect to a nuclear coordinate is a second derivative. That
/// is the one place a force cannot be assembled from first derivatives alone.
pub fn kinetic_gradient_contracted(
    basis: &NaoBasis,
    grid: &NaoGrid,
    centers: &[[f64; 3]],
    matrix: ArrayView2<'_, f64>,
    tolerances: &NaoTolerances,
) -> Array2<f64> {
    kinetic_gradient_contracted_cached(basis, grid, centers, matrix, tolerances, None)
}

pub(crate) fn kinetic_gradient_contracted_cached(
    basis: &NaoBasis,
    grid: &NaoGrid,
    centers: &[[f64; 3]],
    matrix: ArrayView2<'_, f64>,
    tolerances: &NaoTolerances,
    cache: Option<&GridAoCache>,
) -> Array2<f64> {
    let atom_count = centers.len();
    let atom_of_orbital = basis.atom_of_orbital();

    contract_gradient_batches(grid, centers, |batch_index, batch, partition, gradient| {
        let points = &grid.points()[batch.start..batch.end];
        let weights = &grid.weights()[batch.start..batch.end];
        let raw_weights = &grid.raw_weights()[batch.start..batch.end];
        let parents = &grid.parent_atom()[batch.start..batch.end];
        let fresh;
        let values = if let Some(cache) = cache {
            cache.batch(batch_index)
        } else {
            fresh = evaluate_batch_to_order(
                basis,
                points,
                batch,
                tolerances.orbital_value,
                DerivativeOrder::Hessian,
            );
            &fresh
        };
        let active = values.orbital_count();
        if active == 0 {
            return;
        }
        let point_count = values.point_count;

        // projected[beta][u][p] = sum_v A_uv d_beta phi_v(p)
        let projected = batch_projected_gradients(&values, matrix);

        for point in 0..point_count {
            let parent = parents[point] as usize;
            let weight = weights[point];

            // q = sum_uv A_uv grad phi_u . grad phi_v
            let mut quadratic = 0.0;
            for beta in 0..3 {
                for column in 0..active {
                    quadratic += values.gradient_column(beta, column)[point]
                        * projected[beta][column * point_count + point];
                }
            }

            // 1. Weight motion, carrying the 1/2 of the weak form.
            if quadratic != 0.0 {
                let derivatives = partition.evaluate(points[point], parent);
                let scale = 0.5 * raw_weights[point] * quadratic;
                for atom in 0..atom_count {
                    for alpha in 0..3 {
                        gradient[(atom, alpha)] += scale * derivatives[atom][alpha];
                    }
                }
            }

            // 2. Basis and point motion. The two derivative terms of the
            //    symmetric product are equal, which cancels the 1/2.
            for column in 0..active {
                let global = values.active_orbitals[column];
                let atom = atom_of_orbital[global];
                if atom == parent {
                    continue;
                }
                for alpha in 0..3 {
                    let mut sum = 0.0;
                    for beta in 0..3 {
                        sum += values.hessian_column(hessian_slot(alpha, beta), column)[point]
                            * projected[beta][column * point_count + point];
                    }
                    let term = weight * sum;
                    gradient[(parent, alpha)] += term;
                    gradient[(atom, alpha)] -= term;
                }
            }
        }
    })
}

#[inline]
fn nuclear_potential(point: [f64; 3], nuclei: &[([f64; 3], f64)]) -> f64 {
    let mut total = 0.0;
    for &(position, charge) in nuclei {
        let d = [
            point[0] - position[0],
            point[1] - position[1],
            point[2] - position[2],
        ];
        let distance = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if distance > 0.0 {
            total -= charge / distance;
        }
    }
    total
}

/// Matches a nucleus to a basis center so its motion is charged correctly.
///
/// A nucleus that is not a basis center -- an external point charge -- returns
/// `None`, and only the grid-motion half of its contribution is recorded here.
#[inline]
fn nucleus_index(centers: &[[f64; 3]], position: [f64; 3]) -> Option<usize> {
    centers.iter().position(|center| {
        let d = [
            center[0] - position[0],
            center[1] - position[1],
            center[2] - position[2],
        ];
        d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < 1.0e-20
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::integrals::nao_engine::basis::SpeciesBasis;
    use crate::integrals::nao_engine::grid::molecular_grid::NaoGridOptions;
    use crate::integrals::nao_engine::numerical_gaussian::{
        species_bases_from_molecule, TabulationOptions,
    };
    use crate::integrals::nao_engine::one_electron::{
        kinetic_matrix, nuclear_attraction_matrix, overlap_matrix,
    };
    use crate::integrals::nao_engine::scf::symmetric_to_dense;
    use crate::molecule::Molecule;
    use ndarray::Array2;

    fn exact_tolerances() -> NaoTolerances {
        NaoTolerances {
            orbital_value: 0.0,
            grid_weight: 0.0,
            ..NaoTolerances::default()
        }
    }

    fn grid_options() -> NaoGridOptions {
        NaoGridOptions {
            radial_shells: 60,
            angular_exactness: 17,
            tolerances: exact_tolerances(),
            ..Default::default()
        }
    }

    fn pieces(geometry: &str) -> (Vec<[f64; 3]>, Vec<u32>, Vec<Arc<SpeciesBasis>>) {
        let mut molecule = Molecule::new(geometry).charge(0).multi(1).basis("sto-3g");
        let species =
            species_bases_from_molecule(&mut molecule, &TabulationOptions::default()).unwrap();
        let centers: Vec<[f64; 3]> = molecule.atom.iter().map(|atom| atom.coord).collect();
        let numbers: Vec<u32> = molecule
            .atom
            .iter()
            .map(|atom| u32::from(atom.nproton))
            .collect();
        (centers, numbers, species)
    }

    fn build(
        centers: &[[f64; 3]],
        numbers: &[u32],
        species: &[Arc<SpeciesBasis>],
    ) -> (NaoBasis, NaoGrid) {
        let basis = NaoBasis::new(centers, species).unwrap();
        let cutoffs: Vec<f64> = basis.shells().iter().map(|shell| shell.r_cut()).collect();
        let grid = NaoGrid::build(centers, numbers, &grid_options().covering(cutoffs)).unwrap();
        (basis, grid)
    }

    /// A fixed, non-symmetric-free probe matrix.
    ///
    /// Contracting against an arbitrary symmetric matrix rather than a density
    /// keeps the test independent of any SCF, so a failure points at the
    /// derivative and nothing else.
    fn probe_matrix(n: usize) -> Array2<f64> {
        let mut matrix = Array2::<f64>::zeros((n, n));
        for row in 0..n {
            for column in 0..n {
                let value = ((row * 7 + column * 3) % 11) as f64 * 0.05 + 0.1;
                matrix[(row, column)] = value;
                matrix[(column, row)] = value;
            }
        }
        matrix
    }

    #[test]
    fn rayon_grid_gradients_match_serial_cached_and_uncached() {
        use crate::correlation::dft::functionals::Pbe;
        use crate::integrals::nao_engine::xc::gradient::gga_xc_gradient_cached;

        let (centers, numbers, species) = pieces(
            "3
water asymmetric orientation
O 0.11 -0.07 0.03
H 0.86 0.13 0.61
H -0.62 -0.17 0.69
",
        );
        let (basis, grid) = build(&centers, &numbers, &species);
        let matrix = probe_matrix(basis.orbital_count());
        let nuclei: Vec<_> = centers
            .iter()
            .zip(&numbers)
            .map(|(&center, &z)| (center, f64::from(z)))
            .collect();
        let tolerance = exact_tolerances();
        let cache = GridAoCache::build(&basis, &grid, 0.0, DerivativeOrder::Hessian);
        let evaluate = |cache: Option<&GridAoCache>| {
            vec![
                kinetic_gradient_contracted_cached(
                    &basis,
                    &grid,
                    &centers,
                    matrix.view(),
                    &tolerance,
                    cache,
                ),
                local_operator_gradient_contracted_cached(
                    &basis,
                    &grid,
                    &centers,
                    matrix.view(),
                    &LocalOperator::Identity,
                    &tolerance,
                    cache,
                ),
                local_operator_gradient_contracted_cached(
                    &basis,
                    &grid,
                    &centers,
                    matrix.view(),
                    &LocalOperator::NuclearAttraction(&nuclei),
                    &tolerance,
                    cache,
                ),
                gga_xc_gradient_cached(
                    &basis,
                    &grid,
                    &centers,
                    matrix.view(),
                    &Pbe,
                    &tolerance,
                    cache,
                ),
            ]
        };
        let serial_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let expected = serial_pool.install(|| evaluate(None));
        for threads in [1, 4, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            for cached in [false, true] {
                let actual = pool.install(|| evaluate(cached.then_some(&cache)));
                for (kind, (reference, value)) in expected.iter().zip(&actual).enumerate() {
                    let error = reference
                        .iter()
                        .zip(value)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f64, f64::max);
                    assert!(
                        error < 2e-10,
                        "threads={threads}, cached={cached}, kind={kind}, error={error:e}"
                    );
                }
            }
        }
    }

    #[test]
    fn fused_one_electron_matches_separate_terms_cached_and_uncached() {
        let (centers, numbers, species) = pieces(
            "3
water asymmetric orientation
O 0.11 -0.07 0.03
H 0.86 0.13 0.61
H -0.62 -0.17 0.69
",
        );
        let (basis, grid) = build(&centers, &numbers, &species);
        let n = basis.orbital_count();
        let density = probe_matrix(n);
        let weighted = Array2::from_shape_fn((n, n), |(i, j)| {
            -0.7 * density[(i, j)] + if i == j { 0.3 } else { 0.0 }
        });
        // Do not assume that the nucleus list follows basis-center order.
        let nuclei: Vec<_> = centers
            .iter()
            .zip(&numbers)
            .rev()
            .map(|(&center, &z)| (center, f64::from(z)))
            .collect();
        for threads in [1, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            for cutoff in [0.0, 1e-6] {
                let tolerance = NaoTolerances {
                    orbital_value: cutoff,
                    ..exact_tolerances()
                };
                let cache = pool.install(|| {
                    GridAoCache::build_parallel(&basis, &grid, cutoff, DerivativeOrder::Hessian)
                });
                for cached in [false, true] {
                    pool.install(|| {
                    let cache = cached.then_some(&cache);
                    let expected = kinetic_gradient_contracted_cached(
                        &basis,
                        &grid,
                        &centers,
                        density.view(),
                        &tolerance,
                        cache,
                    ) + local_operator_gradient_contracted_cached(
                        &basis,
                        &grid,
                        &centers,
                        density.view(),
                        &LocalOperator::NuclearAttraction(&nuclei),
                        &tolerance,
                        cache,
                    ) - local_operator_gradient_contracted_cached(
                        &basis,
                        &grid,
                        &centers,
                        weighted.view(),
                        &LocalOperator::Identity,
                        &tolerance,
                        cache,
                    );
                    let actual = one_electron_pulay_gradient_contracted_cached(
                        &basis,
                        &grid,
                        &centers,
                        &nuclei,
                        density.view(),
                        weighted.view(),
                        &tolerance,
                        cache,
                    );
                    for (a, e) in actual.iter().zip(&expected) {
                        assert!(a.is_finite() && e.is_finite());
                        assert!(
                            (a - e).abs() < 2e-10,
                            "cached={cached}, cutoff={cutoff}, actual={a:e}, expected={e:e}"
                        );
                    }
                    for axis in 0..3 {
                        assert!(actual.column(axis).sum().abs() < 2e-10);
                    }
                    use crate::correlation::dft::functionals::Pbe;
                    use crate::integrals::nao_engine::xc::gradient::{
                        gga_xc_gradient_cached, one_electron_pulay_gga_gradient_cached,
                    };
                    let separate_xc = gga_xc_gradient_cached(
                        &basis, &grid, &centers, density.view(), &Pbe, &tolerance, cache,
                    );
                    let combined = one_electron_pulay_gga_gradient_cached(
                        &basis, &grid, &centers, &nuclei, density.view(), weighted.view(),
                        &Pbe, &tolerance, cache,
                    );
                    for ((a, e), x) in combined.iter().zip(&expected).zip(&separate_xc) {
                        assert!(a.is_finite() && (a - (e + x)).abs() < 2e-10,
                            "combined cached={cached}, cutoff={cutoff}, actual={a:e}, expected={:e}", e+x);
                    }
                    for axis in 0..3 {
                        assert!(combined.column(axis).sum().abs() < 2e-10);
                    }
                });
                }
            }
        }
    }

    #[derive(Clone, Copy, PartialEq)]
    enum Which {
        Overlap,
        Nuclear,
        Kinetic,
    }

    fn contracted_energy(
        centers: &[[f64; 3]],
        numbers: &[u32],
        species: &[Arc<SpeciesBasis>],
        matrix: &Array2<f64>,
        which: Which,
    ) -> f64 {
        let (basis, grid) = build(centers, numbers, species);
        let n = basis.orbital_count();
        let dense = match which {
            Which::Nuclear => {
                let nuclei: Vec<([f64; 3], f64)> = centers
                    .iter()
                    .zip(numbers)
                    .map(|(&center, &z)| (center, f64::from(z)))
                    .collect();
                symmetric_to_dense(
                    &nuclear_attraction_matrix(&basis, &grid, &nuclei, &exact_tolerances())
                        .unwrap(),
                    n,
                )
            }
            Which::Overlap => {
                symmetric_to_dense(&overlap_matrix(&basis, &grid, &exact_tolerances()), n)
            }
            Which::Kinetic => {
                symmetric_to_dense(&kinetic_matrix(&basis, &grid, &exact_tolerances()), n)
            }
        };
        matrix.iter().zip(dense.iter()).map(|(a, m)| a * m).sum()
    }

    fn check(geometry: &str, which: Which, tolerance: f64) {
        let (centers, numbers, species) = pieces(geometry);
        let (basis, grid) = build(&centers, &numbers, &species);
        let matrix = probe_matrix(basis.orbital_count());

        let nuclei: Vec<([f64; 3], f64)> = centers
            .iter()
            .zip(&numbers)
            .map(|(&center, &z)| (center, f64::from(z)))
            .collect();
        let analytic = match which {
            Which::Kinetic => kinetic_gradient_contracted(
                &basis,
                &grid,
                &centers,
                matrix.view(),
                &exact_tolerances(),
            ),
            Which::Nuclear => local_operator_gradient_contracted(
                &basis,
                &grid,
                &centers,
                matrix.view(),
                &LocalOperator::NuclearAttraction(&nuclei),
                &exact_tolerances(),
            ),
            Which::Overlap => local_operator_gradient_contracted(
                &basis,
                &grid,
                &centers,
                matrix.view(),
                &LocalOperator::Identity,
                &exact_tolerances(),
            ),
        };

        let step = 1.0e-4;
        let mut worst: f64 = 0.0;
        for atom in 0..centers.len() {
            for alpha in 0..3 {
                let mut plus = centers.clone();
                plus[atom][alpha] += step;
                let mut minus = centers.clone();
                minus[atom][alpha] -= step;
                let numeric = (contracted_energy(&plus, &numbers, &species, &matrix, which)
                    - contracted_energy(&minus, &numbers, &species, &matrix, which))
                    / (2.0 * step);
                worst = worst.max((numeric - analytic[(atom, alpha)]).abs());
            }
        }
        assert!(worst < tolerance, "worst gradient error {worst:.3e}");
    }

    #[test]
    fn overlap_gradient_matches_finite_differences() {
        check(
            "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
",
            Which::Overlap,
            5.0e-6,
        );
    }

    #[test]
    fn nuclear_attraction_gradient_matches_finite_differences() {
        check(
            "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
",
            Which::Nuclear,
            5.0e-4,
        );
    }

    #[test]
    fn kinetic_gradient_matches_finite_differences() {
        check(
            "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
",
            Which::Kinetic,
            5.0e-4,
        );
    }

    #[test]
    fn the_kinetic_gradient_is_translationally_invariant() {
        let geometry = "2
co
C 0.0 0.0 0.0
O 0.0 0.0 1.1282
";
        let (centers, numbers, species) = pieces(geometry);
        let (basis, grid) = build(&centers, &numbers, &species);
        let matrix = probe_matrix(basis.orbital_count());
        let gradient = kinetic_gradient_contracted(
            &basis,
            &grid,
            &centers,
            matrix.view(),
            &exact_tolerances(),
        );
        for alpha in 0..3 {
            let sum: f64 = (0..centers.len()).map(|atom| gradient[(atom, alpha)]).sum();
            assert!(
                sum.abs() < 1.0e-8,
                "net kinetic gradient {alpha} = {sum:.3e}"
            );
        }
    }

    #[test]
    fn both_operators_give_translationally_invariant_gradients() {
        let geometry = "2
co
C 0.0 0.0 0.0
O 0.0 0.0 1.1282
";
        let (centers, numbers, species) = pieces(geometry);
        let (basis, grid) = build(&centers, &numbers, &species);
        let matrix = probe_matrix(basis.orbital_count());
        let nuclei: Vec<([f64; 3], f64)> = centers
            .iter()
            .zip(&numbers)
            .map(|(&center, &z)| (center, f64::from(z)))
            .collect();

        for operator in [
            LocalOperator::Identity,
            LocalOperator::NuclearAttraction(&nuclei),
        ] {
            let gradient = local_operator_gradient_contracted(
                &basis,
                &grid,
                &centers,
                matrix.view(),
                &operator,
                &exact_tolerances(),
            );
            for alpha in 0..3 {
                let sum: f64 = (0..centers.len()).map(|atom| gradient[(atom, alpha)]).sum();
                assert!(sum.abs() < 1.0e-8, "net gradient along {alpha} = {sum:.3e}");
            }
        }
    }
}
