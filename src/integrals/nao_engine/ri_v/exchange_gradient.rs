//! Nuclear gradient of the RI-V exact-exchange energy.
//!
//! Working in the occupied molecular-orbital basis is what makes this
//! affordable. Writing `psi_i` for an occupied orbital on the grid and
//!
//! ```text
//! (P|ij) = sum_g W_g v_P(g) psi_i(g) psi_j(g),
//! ```
//!
//! one spin channel's exchange energy at occupation one is
//!
//! ```text
//! E_x = -1/2 sum_PQ W_PQ sum_ij (P|ij)(Q|ij),      W = V^-1.
//! ```
//!
//! With `Gamma_(P,ij) = sum_Q W_PQ (Q|ij)` and `M_RS = sum_ij Gamma_(R,ij)
//! Gamma_(S,ij)`, the same `dW = -W dV W` identity used for the Coulomb term
//! gives
//!
//! ```text
//! dE_x/dR = - sum_ij sum_P Gamma_(P,ij) d(P|ij)/dR
//!           + 1/2 sum_RS M_RS dV_RS/dR.
//! ```
//!
//! Both pieces are grid integrals of coefficient-weighted fields, so they use
//! the same weight/basis/point decomposition as everything else here. The AO
//! form of this contraction would need an `n x n` matrix per auxiliary
//! function; the occupied basis replaces that with an `n_occ x n_occ` block,
//! which is what brings the cost down to something a molecule can afford.

use anyhow::{bail, Result};
use ndarray::Array2;

use super::super::auxiliary_basis::{
    evaluate_auxiliary_batch_with_gradients, AuxiliaryQuantity, MolecularAuxiliary,
};
use super::super::eval::evaluate_batch;
use super::super::grid::partition_derivative::partition_derivative;
use super::super::tolerances::NaoTolerances;
use super::super::{NaoBasis, NaoGrid};
use super::metric::CoulombMetric;
use super::three_center::ThreeCenterTensor;

/// `d/dR` of `-1/2 tr[D_s K[D_s]]` for one spin channel at occupation one.
///
/// `occupied` holds the occupied orbital coefficients, `(n, n_occ)`. Callers
/// scale by the exact-exchange fraction and sum over spins.
pub fn exchange_gradient_spin(
    basis: &NaoBasis,
    auxiliary: &MolecularAuxiliary,
    grid: &NaoGrid,
    metric: &CoulombMetric,
    tensor: &ThreeCenterTensor,
    centers: &[[f64; 3]],
    occupied: &Array2<f64>,
    tolerances: &NaoTolerances,
) -> Result<Array2<f64>> {
    let atom_count = centers.len();
    let n = basis.orbital_count();
    let (rows, occupied_count) = occupied.dim();
    if rows != n {
        bail!("occupied coefficients have {rows} rows but the basis has {n} orbitals");
    }
    let mut gradient = Array2::<f64>::zeros((atom_count, 3));
    if occupied_count == 0 {
        return Ok(gradient);
    }
    let auxiliary_count = auxiliary.function_count();

    // Gamma = V^+ (P|ij) is obtained exactly from the already-built whitened
    // three-centre tensor. Reintegrating (P|ij) over the whole grid here used
    // to duplicate the most expensive part of the energy calculation.
    let flat = tensor.orbital_pair_fitting_coefficients(occupied, metric)?;
    // M = Gamma Gamma^T is never formed. Term B only ever needs M times a
    // vector, and applying Gamma twice costs n_aux * n_occ^2 * points instead
    // of the n_aux^2 * points an explicit M would, which is the cheaper order
    // whenever the occupied space is smaller than the auxiliary set.

    for batch in grid.batches() {
        let points = &grid.points()[batch.start..batch.end];
        let weights = &grid.weights()[batch.start..batch.end];
        let raw_weights = &grid.raw_weights()[batch.start..batch.end];
        let parents = &grid.parent_atom()[batch.start..batch.end];
        let point_count = points.len();

        let orbitals = evaluate_batch(basis, points, batch, tolerances.orbital_value, true);
        let active = orbitals.orbital_count();
        if active == 0 {
            continue;
        }
        let psi = occupied_values(&orbitals, occupied, occupied_count);

        let functions = evaluate_auxiliary_batch_with_gradients(
            auxiliary,
            points,
            AuxiliaryQuantity::Function,
            tolerances.orbital_value,
            true,
        );
        let potentials = evaluate_auxiliary_batch_with_gradients(
            auxiliary,
            points,
            AuxiliaryQuantity::Potential,
            tolerances.orbital_value,
            true,
        );

        // Term B needs sum_RS M_RS a_R b_S and its derivatives. Forming
        // M b and M a once per *batch* as two dense products turns every
        // later per-atom piece into a scatter over that atom's own functions.
        // Doing it per point, per axis, per atom instead -- which is how this
        // reads if written straight from the formula -- costs one
        // n_aux-by-n_aux product per grid point per atom, and dominated the
        // entire gradient.
        let mut function_block = Array2::<f64>::zeros((auxiliary_count, point_count));
        let mut potential_block = Array2::<f64>::zeros((auxiliary_count, point_count));
        for column in 0..functions.function_count() {
            let global = functions.active_functions[column];
            let row = functions.column(column);
            for point in 0..point_count {
                function_block[(global, point)] = row[point];
            }
        }
        for column in 0..potentials.function_count() {
            let global = potentials.active_functions[column];
            let row = potentials.column(column);
            for point in 0..point_count {
                potential_block[(global, point)] = row[point];
            }
        }
        let potential_in_pairs = flat.t().dot(&potential_block);
        let function_in_pairs = flat.t().dot(&function_block);
        let metric_times_potential = flat.dot(&potential_in_pairs);
        let metric_times_function = flat.dot(&function_in_pairs);

        // Everything the point loop needs from Gamma is a matrix product in
        // disguise. Writing them straight from the formula costs
        // O(n_aux * n_occ^2) *per grid point*, four times over, which measured
        // at 282 s of a 316 s gradient on propenal. As batch-level products
        // the same quantities cost one GEMM each.
        let occupied_pairs = occupied_count * occupied_count;

        // psi_i psi_j at every point.
        let mut pair_values = Array2::<f64>::zeros((occupied_pairs, point_count));
        for i in 0..occupied_count {
            for j in 0..occupied_count {
                let slot = i * occupied_count + j;
                for point in 0..point_count {
                    pair_values[(slot, point)] =
                        psi[i * point_count + point] * psi[j * point_count + point];
                }
            }
        }

        // field[ij](g) = sum_P Gamma_(P,ij) v_P(g) is exactly the projection
        // already formed for Term B, so it is reused rather than recomputed.
        let field = &potential_in_pairs;
        // owned[P](g) = sum_ij Gamma_(P,ij) psi_i psi_j, the coefficient the
        // auxiliary-motion term needs.
        let owned = flat.dot(&pair_values);

        // fieldpsi[i](g) = sum_j field[ij](g) psi_j(g), for orbital motion.
        let mut field_psi = Array2::<f64>::zeros((occupied_count, point_count));
        for i in 0..occupied_count {
            for j in 0..occupied_count {
                let slot = i * occupied_count + j;
                for point in 0..point_count {
                    field_psi[(i, point)] += field[(slot, point)] * psi[j * point_count + point];
                }
            }
        }

        // The coefficient of each active AO derivative is independent of the
        // Cartesian direction. Form all of it once with GEMM instead of
        // repeating the occupied-orbital sum inside the x/y/z point loops.
        let mut active_occupied = Array2::<f64>::zeros((active, occupied_count));
        for column in 0..active {
            let global = orbitals.active_orbitals[column];
            for i in 0..occupied_count {
                active_occupied[(column, i)] = occupied[(global, i)];
            }
        }
        let owned_orbitals = active_occupied.dot(&field_psi);

        for point in 0..point_count {
            let parent = parents[point] as usize;
            let weight = weights[point];

            let mut integrand = 0.0;
            for slot in 0..occupied_pairs {
                integrand += field[(slot, point)] * pair_values[(slot, point)];
            }
            let mut metric_integrand = 0.0;
            for column in 0..functions.function_count() {
                let global = functions.active_functions[column];
                metric_integrand +=
                    functions.column(column)[point] * metric_times_potential[(global, point)];
            }

            // 1. Weight motion of the whole integrand.
            let total_integrand = -integrand + 0.5 * metric_integrand;
            if total_integrand != 0.0 {
                let partition = partition_derivative(centers, points[point], parent);
                let scale = raw_weights[point] * total_integrand;
                for atom in 0..atom_count {
                    for alpha in 0..3 {
                        gradient[(atom, alpha)] +=
                            scale * partition.derivative(parent, atom, alpha);
                    }
                }
            }

            for alpha in 0..3 {
                // Term A, auxiliary-potential motion.
                for column in 0..potentials.function_count() {
                    let global = potentials.active_functions[column];
                    let atom = potentials.active_atoms[column];
                    let derivative = potentials.gradient_column(alpha, column)[point];
                    if derivative == 0.0 {
                        continue;
                    }
                    let term = weight * derivative * owned[(global, point)];
                    gradient[(parent, alpha)] -= term;
                    gradient[(atom, alpha)] += term;
                }

                // Term A, occupied-orbital motion.
                for column in 0..active {
                    let global = orbitals.active_orbitals[column];
                    let atom = basis.atom_of_orbital()[global];
                    let derivative = orbitals.gradient_column(alpha, column)[point];
                    if derivative == 0.0 {
                        continue;
                    }
                    let term = 2.0 * weight * derivative * owned_orbitals[(column, point)];
                    gradient[(parent, alpha)] -= term;
                    gradient[(atom, alpha)] += term;
                }

                // Term B, both auxiliary factors.
                for column in 0..functions.function_count() {
                    let global = functions.active_functions[column];
                    let atom = functions.active_atoms[column];
                    let derivative = functions.gradient_column(alpha, column)[point];
                    if derivative == 0.0 {
                        continue;
                    }
                    let term = 0.5 * weight * derivative * metric_times_potential[(global, point)];
                    gradient[(parent, alpha)] += term;
                    gradient[(atom, alpha)] -= term;
                }
                for column in 0..potentials.function_count() {
                    let global = potentials.active_functions[column];
                    let atom = potentials.active_atoms[column];
                    let derivative = potentials.gradient_column(alpha, column)[point];
                    if derivative == 0.0 {
                        continue;
                    }
                    let term = 0.5 * weight * derivative * metric_times_function[(global, point)];
                    gradient[(parent, alpha)] += term;
                    gradient[(atom, alpha)] -= term;
                }
            }
        }
    }

    Ok(gradient)
}

/// Occupied orbital values on a batch, laid out `[orbital][point]`.
fn occupied_values(
    orbitals: &super::super::eval::BatchValues,
    occupied: &Array2<f64>,
    occupied_count: usize,
) -> Vec<f64> {
    let point_count = orbitals.point_count;
    let mut psi = vec![0.0; occupied_count * point_count];
    for column in 0..orbitals.orbital_count() {
        let global = orbitals.active_orbitals[column];
        let row = orbitals.column(column);
        for i in 0..occupied_count {
            let coefficient = occupied[(global, i)];
            if coefficient == 0.0 {
                continue;
            }
            let out = &mut psi[i * point_count..(i + 1) * point_count];
            for point in 0..point_count {
                out[point] += coefficient * row[point];
            }
        }
    }
    psi
}

/// `grad psi_i`, laid out `[(axis, orbital)][point]`.
fn occupied_gradients(
    orbitals: &super::super::eval::BatchValues,
    occupied: &Array2<f64>,
    occupied_count: usize,
) -> Vec<f64> {
    let point_count = orbitals.point_count;
    let mut result = vec![0.0; 3 * occupied_count * point_count];
    for axis in 0..3 {
        for column in 0..orbitals.orbital_count() {
            let global = orbitals.active_orbitals[column];
            let row = orbitals.gradient_column(axis, column);
            for i in 0..occupied_count {
                let coefficient = occupied[(global, i)];
                if coefficient == 0.0 {
                    continue;
                }
                let start = (axis * occupied_count + i) * point_count;
                for point in 0..point_count {
                    result[start + point] += coefficient * row[point];
                }
            }
        }
    }
    result
}

/// The part of `grad psi_i` carried by orbitals on one atom.
fn occupied_gradients_per_atom(
    basis: &NaoBasis,
    orbitals: &super::super::eval::BatchValues,
    occupied: &Array2<f64>,
    occupied_count: usize,
    atom_count: usize,
) -> Vec<f64> {
    let point_count = orbitals.point_count;
    let atom_of_orbital = basis.atom_of_orbital();
    let mut result = vec![0.0; atom_count * 3 * occupied_count * point_count];
    for axis in 0..3 {
        for column in 0..orbitals.orbital_count() {
            let global = orbitals.active_orbitals[column];
            let atom = atom_of_orbital[global];
            let row = orbitals.gradient_column(axis, column);
            for i in 0..occupied_count {
                let coefficient = occupied[(global, i)];
                if coefficient == 0.0 {
                    continue;
                }
                let start = ((atom * 3 + axis) * occupied_count + i) * point_count;
                for point in 0..point_count {
                    result[start + point] += coefficient * row[point];
                }
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::integrals::nao_engine::auxiliary::{
        generate_species_auxiliary, AuxiliaryOptions, SpeciesAuxiliary,
    };
    use crate::integrals::nao_engine::basis::SpeciesBasis;
    use crate::integrals::nao_engine::grid::molecular_grid::NaoGridOptions;
    use crate::integrals::nao_engine::numerical_gaussian::{
        auxiliary_generator_from_molecule, species_bases_from_molecule, AuxiliaryEnrichment,
        TabulationOptions,
    };
    use crate::integrals::nao_engine::ri_v::metric::MetricOptions;
    use crate::integrals::nao_engine::ri_v::three_center::ThreeCenterTensor;
    use crate::molecule::Molecule;

    fn exact_tolerances() -> NaoTolerances {
        NaoTolerances {
            orbital_value: 0.0,
            grid_weight: 0.0,
            ..NaoTolerances::default()
        }
    }

    fn grid_options() -> NaoGridOptions {
        NaoGridOptions {
            radial_shells: 70,
            angular_exactness: 23,
            tolerances: exact_tolerances(),
            ..Default::default()
        }
    }

    #[allow(clippy::type_complexity)]
    fn pieces(
        geometry: &str,
    ) -> (
        Vec<[f64; 3]>,
        Vec<u32>,
        Vec<Arc<SpeciesBasis>>,
        Vec<Arc<SpeciesAuxiliary>>,
    ) {
        let mut molecule = Molecule::new(geometry).charge(0).multi(1).basis("sto-3g");
        let orbital =
            species_bases_from_molecule(&mut molecule, &TabulationOptions::default()).unwrap();
        let generators = auxiliary_generator_from_molecule(
            &mut molecule,
            &TabulationOptions::default(),
            &AuxiliaryEnrichment::default(),
        )
        .unwrap();
        let auxiliary: Vec<Arc<_>> = generators
            .iter()
            .map(|s| Arc::new(generate_species_auxiliary(s, &AuxiliaryOptions::default()).unwrap()))
            .collect();
        let centers: Vec<[f64; 3]> = molecule.atom.iter().map(|a| a.coord).collect();
        let numbers: Vec<u32> = molecule.atom.iter().map(|a| u32::from(a.nproton)).collect();
        (centers, numbers, orbital, auxiliary)
    }

    #[allow(clippy::type_complexity)]
    fn assemble(
        centers: &[[f64; 3]],
        numbers: &[u32],
        orbital: &[Arc<SpeciesBasis>],
        auxiliary_species: &[Arc<SpeciesAuxiliary>],
    ) -> (NaoBasis, MolecularAuxiliary, NaoGrid, CoulombMetric) {
        let basis = NaoBasis::new(centers, orbital).unwrap();
        let auxiliary = MolecularAuxiliary::new(centers, auxiliary_species).unwrap();
        let cutoffs: Vec<f64> = basis
            .shells()
            .iter()
            .map(|s| s.r_cut())
            .chain(auxiliary.placed().iter().map(|p| p.channel.r_cut()))
            .collect();
        let grid = NaoGrid::build(centers, numbers, &grid_options().covering(cutoffs)).unwrap();
        let metric = CoulombMetric::build(&auxiliary, &grid, &MetricOptions::default()).unwrap();
        (basis, auxiliary, grid, metric)
    }

    /// `-1/2 tr[D_s K[D_s]]` through the production exchange contraction.
    fn exchange_energy(
        centers: &[[f64; 3]],
        numbers: &[u32],
        orbital: &[Arc<SpeciesBasis>],
        auxiliary_species: &[Arc<SpeciesAuxiliary>],
        occupied: &Array2<f64>,
    ) -> f64 {
        let (basis, auxiliary, grid, metric) =
            assemble(centers, numbers, orbital, auxiliary_species);
        let tensor =
            ThreeCenterTensor::build(&basis, &auxiliary, &grid, &metric, &exact_tolerances())
                .unwrap();
        let density = occupied.dot(&occupied.t());
        let exchange = tensor.exchange_matrix_from_density(&density).unwrap();
        -0.5 * density
            .iter()
            .zip(exchange.iter())
            .map(|(d, k)| d * k)
            .sum::<f64>()
    }

    /// A fixed, normalized occupied orbital, independent of any SCF.
    fn probe_orbital(n: usize) -> Array2<f64> {
        let mut coefficients = Array2::<f64>::zeros((n, 1));
        for row in 0..n {
            coefficients[(row, 0)] = 0.4 + 0.1 * (row as f64);
        }
        coefficients
    }

    #[test]
    fn exchange_gradient_matches_finite_differences() {
        let geometry = "2
h2
H 0.0 0.0 0.0
H 0.0 0.0 1.4
";
        let (centers, numbers, orbital, auxiliary_species) = pieces(geometry);
        let (basis, auxiliary, grid, metric) =
            assemble(&centers, &numbers, &orbital, &auxiliary_species);
        let occupied = probe_orbital(basis.orbital_count());
        let tensor =
            ThreeCenterTensor::build(&basis, &auxiliary, &grid, &metric, &exact_tolerances())
                .unwrap();

        let analytic = exchange_gradient_spin(
            &basis,
            &auxiliary,
            &grid,
            &metric,
            &tensor,
            &centers,
            &occupied,
            &exact_tolerances(),
        )
        .unwrap();

        let step = 5.0e-4;
        let mut worst: f64 = 0.0;
        for atom in 0..centers.len() {
            for alpha in 0..3 {
                let mut plus = centers.clone();
                plus[atom][alpha] += step;
                let mut minus = centers.clone();
                minus[atom][alpha] -= step;
                let numeric =
                    (exchange_energy(&plus, &numbers, &orbital, &auxiliary_species, &occupied)
                        - exchange_energy(
                            &minus,
                            &numbers,
                            &orbital,
                            &auxiliary_species,
                            &occupied,
                        ))
                        / (2.0 * step);
                worst = worst.max((numeric - analytic[(atom, alpha)]).abs());
            }
        }
        assert!(
            worst < 1.0e-4,
            "worst exchange gradient error {worst:.3e} Ha/bohr"
        );
    }

    #[test]
    fn the_exchange_gradient_is_translationally_invariant() {
        let geometry = "2
h2
H 0.0 0.0 0.0
H 0.0 0.0 1.4
";
        let (centers, numbers, orbital, auxiliary_species) = pieces(geometry);
        let (basis, auxiliary, grid, metric) =
            assemble(&centers, &numbers, &orbital, &auxiliary_species);
        let occupied = probe_orbital(basis.orbital_count());
        let tensor =
            ThreeCenterTensor::build(&basis, &auxiliary, &grid, &metric, &exact_tolerances())
                .unwrap();
        let gradient = exchange_gradient_spin(
            &basis,
            &auxiliary,
            &grid,
            &metric,
            &tensor,
            &centers,
            &occupied,
            &exact_tolerances(),
        )
        .unwrap();
        for alpha in 0..3 {
            let sum: f64 = (0..centers.len()).map(|a| gradient[(a, alpha)]).sum();
            assert!(
                sum.abs() < 1.0e-7,
                "net exchange gradient {alpha} = {sum:.3e}"
            );
        }
    }
}
