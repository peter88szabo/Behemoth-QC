//! Nuclear gradient of the RI-V Coulomb energy.
//!
//! With `d_P = sum_(mu nu) D_(mu nu) (P|mu nu)`, `W = V^-1` and `c = W d`, the
//! fitted Coulomb energy is `E_J = 1/2 d^T W d`, so
//!
//! ```text
//! dE_J/dR = sum_P c_P (d d_P/dR) - 1/2 sum_PQ c_P c_Q (dV_PQ/dR).
//! ```
//!
//! This is the design notes' RI derivative specialized to a symmetric
//! contraction, and it differentiates `B` and `V` rather than the whitening
//! eigenvectors, which the notes single out as the numerically safe choice:
//! derivatives of a truncated pseudoinverse would also need projector
//! derivatives, and a rank change is not differentiable at all.
//!
//! Both terms reduce to grid integrals of products of three scalar fields,
//!
//! ```text
//! rho(g) = sum_(mu nu) D_(mu nu) phi_mu phi_nu    (electron density)
//! a(g)   = sum_P c_P P(g)                         (fitted density)
//! b(g)   = sum_P c_P v_P(g)                       (fitted potential)
//! ```
//!
//! so `E_J = sum_g W_g b rho - 1/2 sum_g W_g a b`, and each field is
//! differentiated with the same weight/basis/point decomposition used
//! everywhere else in the engine.

use anyhow::{bail, Result};
use ndarray::{Array1, Array2, ArrayView2};

use super::super::auxiliary_basis::{
    evaluate_auxiliary_batch_with_gradients, AuxiliaryQuantity, MolecularAuxiliary,
};
use super::super::eval::evaluate_batch;
use super::super::grid::partition_derivative::partition_derivative;
use super::super::tolerances::NaoTolerances;
use super::super::xc::density::batch_density;
use super::super::{NaoBasis, NaoGrid};
use super::metric::CoulombMetric;
use super::three_center::ThreeCenterTensor;

/// Per-point value and gradient of a coefficient-weighted auxiliary field.
struct FittedField {
    /// Field value at each point.
    value: Vec<f64>,
    /// Full gradient at each point, summed over every auxiliary function.
    gradient: [Vec<f64>; 3],
    /// Gradient restricted to the functions on one atom,
    /// `[atom][axis][point]`, which is the part that moves with that atom.
    per_atom: Vec<[Vec<f64>; 3]>,
}

/// `dE_J/dR` for the fitted Coulomb energy, shaped `(atoms, 3)`.
pub fn coulomb_gradient_contracted(
    basis: &NaoBasis,
    auxiliary: &MolecularAuxiliary,
    grid: &NaoGrid,
    metric: &CoulombMetric,
    tensor: &ThreeCenterTensor,
    centers: &[[f64; 3]],
    density: ArrayView2<'_, f64>,
    tolerances: &NaoTolerances,
) -> Result<Array2<f64>> {
    let atom_count = centers.len();
    // c = W d = X (X^T d), recovered from the whitened fit vector.
    let gamma = tensor.fit_vector(&density);
    let coefficients: Array1<f64> = metric.whitening().dot(&gamma);
    if coefficients.len() != auxiliary.function_count() {
        bail!(
            "{} fitting coefficients for {} auxiliary functions",
            coefficients.len(),
            auxiliary.function_count()
        );
    }

    let mut gradient = Array2::<f64>::zeros((atom_count, 3));
    let atom_of_orbital = basis.atom_of_orbital();

    for batch in grid.batches() {
        let points = &grid.points()[batch.start..batch.end];
        let weights = &grid.weights()[batch.start..batch.end];
        let raw_weights = &grid.raw_weights()[batch.start..batch.end];
        let parents = &grid.parent_atom()[batch.start..batch.end];
        let point_count = points.len();

        let orbitals = evaluate_batch(basis, points, batch, tolerances.orbital_value, true);
        if orbitals.orbital_count() == 0 {
            continue;
        }
        let electron = batch_density(&orbitals, density, true);

        let fitted_density = fitted_field(
            auxiliary,
            points,
            AuxiliaryQuantity::Function,
            &coefficients,
            atom_count,
            tolerances.orbital_value,
        );
        let fitted_potential = fitted_field(
            auxiliary,
            points,
            AuxiliaryQuantity::Potential,
            &coefficients,
            atom_count,
            tolerances.orbital_value,
        );

        for point in 0..point_count {
            let parent = parents[point] as usize;
            let weight = weights[point];
            let rho = electron.density[point];
            let a = fitted_density.value[point];
            let b = fitted_potential.value[point];

            // Weight motion of the whole integrand, b*rho - a*b/2.
            let integrand = b * rho - 0.5 * a * b;
            if integrand != 0.0 {
                let partition = partition_derivative(centers, points[point], parent);
                let scale = raw_weights[point] * integrand;
                for atom in 0..atom_count {
                    for alpha in 0..3 {
                        gradient[(atom, alpha)] +=
                            scale * partition.derivative(parent, atom, alpha);
                    }
                }
            }

            // Point motion: every field's full gradient, charged to the parent.
            for alpha in 0..3 {
                let d_rho = electron.gradient[alpha][point];
                let d_a = fitted_density.gradient[alpha][point];
                let d_b = fitted_potential.gradient[alpha][point];
                gradient[(parent, alpha)] +=
                    weight * (d_b * rho + b * d_rho - 0.5 * (d_a * b + a * d_b));
            }

            // Basis motion of the auxiliary fields, charged to their centers.
            for atom in 0..atom_count {
                for alpha in 0..3 {
                    let d_a = fitted_density.per_atom[atom][alpha][point];
                    let d_b = fitted_potential.per_atom[atom][alpha][point];
                    gradient[(atom, alpha)] -= weight * (d_b * rho - 0.5 * (d_a * b + a * d_b));
                }
            }

            // Basis motion of the orbitals, through rho only.
            let orbital_weight = weight * b;
            if orbital_weight != 0.0 {
                for column in 0..orbitals.orbital_count() {
                    let global = orbitals.active_orbitals[column];
                    let atom = atom_of_orbital[global];
                    let projected = electron.contracted[column * point_count + point];
                    if projected == 0.0 {
                        continue;
                    }
                    for alpha in 0..3 {
                        let derivative = orbitals.gradient_column(alpha, column)[point];
                        gradient[(atom, alpha)] -= 2.0 * orbital_weight * derivative * projected;
                    }
                }
            }
        }
    }

    Ok(gradient)
}

/// Builds one coefficient-weighted auxiliary field and its gradients.
fn fitted_field(
    auxiliary: &MolecularAuxiliary,
    points: &[[f64; 3]],
    quantity: AuxiliaryQuantity,
    coefficients: &Array1<f64>,
    atom_count: usize,
    screening: f64,
) -> FittedField {
    let point_count = points.len();
    let values =
        evaluate_auxiliary_batch_with_gradients(auxiliary, points, quantity, screening, true);
    let mut field = FittedField {
        value: vec![0.0; point_count],
        gradient: std::array::from_fn(|_| vec![0.0; point_count]),
        per_atom: (0..atom_count)
            .map(|_| std::array::from_fn(|_| vec![0.0; point_count]))
            .collect(),
    };

    for column in 0..values.function_count() {
        let coefficient = coefficients[values.active_functions[column]];
        if coefficient == 0.0 {
            continue;
        }
        let atom = values.active_atoms[column];
        let row = values.column(column);
        for point in 0..point_count {
            field.value[point] += coefficient * row[point];
        }
        for axis in 0..3 {
            let gradient_row = values.gradient_column(axis, column);
            for point in 0..point_count {
                let term = coefficient * gradient_row[point];
                field.gradient[axis][point] += term;
                field.per_atom[atom][axis][point] += term;
            }
        }
    }

    field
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
            radial_shells: 60,
            angular_exactness: 17,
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
            .map(|species| {
                Arc::new(generate_species_auxiliary(species, &AuxiliaryOptions::default()).unwrap())
            })
            .collect();
        let centers: Vec<[f64; 3]> = molecule.atom.iter().map(|atom| atom.coord).collect();
        let numbers: Vec<u32> = molecule
            .atom
            .iter()
            .map(|atom| u32::from(atom.nproton))
            .collect();
        (centers, numbers, orbital, auxiliary)
    }

    #[allow(clippy::type_complexity)]
    fn assemble(
        centers: &[[f64; 3]],
        numbers: &[u32],
        orbital: &[Arc<SpeciesBasis>],
        auxiliary_species: &[Arc<SpeciesAuxiliary>],
    ) -> (
        NaoBasis,
        MolecularAuxiliary,
        NaoGrid,
        CoulombMetric,
        ThreeCenterTensor,
    ) {
        let basis = NaoBasis::new(centers, orbital).unwrap();
        let auxiliary = MolecularAuxiliary::new(centers, auxiliary_species).unwrap();
        let cutoffs: Vec<f64> = basis
            .shells()
            .iter()
            .map(|shell| shell.r_cut())
            .chain(auxiliary.placed().iter().map(|p| p.channel.r_cut()))
            .collect();
        let grid = NaoGrid::build(centers, numbers, &grid_options().covering(cutoffs)).unwrap();
        let metric = CoulombMetric::build(&auxiliary, &grid, &MetricOptions::default()).unwrap();
        let tensor =
            ThreeCenterTensor::build(&basis, &auxiliary, &grid, &metric, &exact_tolerances())
                .unwrap();
        (basis, auxiliary, grid, metric, tensor)
    }

    /// `E_J = 1/2 sum_(mu nu) D_(mu nu) J_(mu nu)`, rebuilt from scratch at a
    /// displaced geometry. This is the finite-grid function the analytic
    /// gradient claims to differentiate.
    fn coulomb_energy(
        centers: &[[f64; 3]],
        numbers: &[u32],
        orbital: &[Arc<SpeciesBasis>],
        auxiliary_species: &[Arc<SpeciesAuxiliary>],
        density: &Array2<f64>,
    ) -> f64 {
        let (_, _, _, _, tensor) = assemble(centers, numbers, orbital, auxiliary_species);
        let coulomb = tensor.coulomb_matrix(density).unwrap();
        0.5 * density
            .iter()
            .zip(coulomb.iter())
            .map(|(d, j)| d * j)
            .sum::<f64>()
    }

    /// A smooth, fixed density matrix, independent of any SCF.
    fn probe_density(n: usize) -> Array2<f64> {
        let mut matrix = Array2::<f64>::zeros((n, n));
        for row in 0..n {
            for column in 0..=row {
                let value = 0.35 / (1.0 + (row as f64 - column as f64).abs());
                matrix[(row, column)] = value;
                matrix[(column, row)] = value;
            }
        }
        matrix
    }

    #[test]
    fn coulomb_gradient_matches_finite_differences() {
        let geometry = "2
h2
H 0.0 0.0 0.0
H 0.0 0.0 1.4
";
        let (centers, numbers, orbital, auxiliary_species) = pieces(geometry);
        let (basis, auxiliary, grid, metric, tensor) =
            assemble(&centers, &numbers, &orbital, &auxiliary_species);
        let density = probe_density(basis.orbital_count());

        let analytic = coulomb_gradient_contracted(
            &basis,
            &auxiliary,
            &grid,
            &metric,
            &tensor,
            &centers,
            density.view(),
            &exact_tolerances(),
        )
        .unwrap();

        let step = 2.0e-4;
        let mut worst: f64 = 0.0;
        for atom in 0..centers.len() {
            for alpha in 0..3 {
                let mut plus = centers.clone();
                plus[atom][alpha] += step;
                let mut minus = centers.clone();
                minus[atom][alpha] -= step;
                let numeric =
                    (coulomb_energy(&plus, &numbers, &orbital, &auxiliary_species, &density)
                        - coulomb_energy(&minus, &numbers, &orbital, &auxiliary_species, &density))
                        / (2.0 * step);
                worst = worst.max((numeric - analytic[(atom, alpha)]).abs());
            }
        }
        assert!(worst < 2.0e-3, "worst Coulomb gradient error {worst:.3e}");
    }

    #[test]
    fn the_coulomb_gradient_is_translationally_invariant() {
        let geometry = "2
h2
H 0.0 0.0 0.0
H 0.0 0.0 1.4
";
        let (centers, numbers, orbital, auxiliary_species) = pieces(geometry);
        let (basis, auxiliary, grid, metric, tensor) =
            assemble(&centers, &numbers, &orbital, &auxiliary_species);
        let density = probe_density(basis.orbital_count());
        let gradient = coulomb_gradient_contracted(
            &basis,
            &auxiliary,
            &grid,
            &metric,
            &tensor,
            &centers,
            density.view(),
            &exact_tolerances(),
        )
        .unwrap();
        for alpha in 0..3 {
            let sum: f64 = (0..centers.len()).map(|atom| gradient[(atom, alpha)]).sum();
            assert!(
                sum.abs() < 1.0e-7,
                "net Coulomb gradient {alpha} = {sum:.3e}"
            );
        }
    }
}
