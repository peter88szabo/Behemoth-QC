//! LDA exchange-correlation energy and matrix on the NAO grid.

use ndarray::{Array2, ArrayView2};

use crate::correlation::dft::functionals::{LdaFunctional, LdaOutput};

use super::super::eval::evaluate_batch;
use super::super::tolerances::NaoTolerances;
use super::super::{NaoBasis, NaoGrid};
use super::density::batch_density;

/// Exchange-correlation energy, matrix, and the integrated electron count.
#[derive(Clone, Debug)]
pub struct XcResult {
    pub energy: f64,
    pub matrix: Array2<f64>,
    /// `sum_g W_g rho_g`, the quadrature's own view of the electron count.
    ///
    /// This is the cheapest available diagnostic of grid quality: it must
    /// reproduce the true electron count, and a drift here explains an energy
    /// error before anything else is suspected.
    pub integrated_electrons: f64,
}

/// Assembles `E_xc` and `V_xc` for a closed-shell density.
pub fn lda_exchange_correlation<F: LdaFunctional>(
    basis: &NaoBasis,
    grid: &NaoGrid,
    density_matrix: ArrayView2<'_, f64>,
    functional: &F,
    tolerances: &NaoTolerances,
) -> XcResult {
    let orbital_count = basis.orbital_count();
    let mut matrix = Array2::<f64>::zeros((orbital_count, orbital_count));
    let mut energy = 0.0;
    let mut integrated_electrons = 0.0;

    for batch in grid.batches() {
        let points = &grid.points()[batch.start..batch.end];
        let weights = &grid.weights()[batch.start..batch.end];
        let values = evaluate_batch(basis, points, batch, tolerances.orbital_value, false);
        let active = values.orbital_count();
        if active == 0 {
            continue;
        }
        let point_count = values.point_count;
        let density = batch_density(&values, density_matrix, false);

        let mut outputs = vec![LdaOutput::default(); point_count];
        functional.evaluate_restricted_batch(&density.density, &mut outputs);

        // Weighted potential, so the matrix loop multiplies once per point.
        let mut weighted_potential = vec![0.0; point_count];
        for point in 0..point_count {
            energy += weights[point] * outputs[point].energy_density;
            integrated_electrons += weights[point] * density.density[point];
            weighted_potential[point] = weights[point] * outputs[point].restricted_potential();
        }

        for left in 0..active {
            let left_row = values.column(left);
            let global_left = values.active_orbitals[left];
            for right in 0..=left {
                let right_row = values.column(right);
                let mut sum = 0.0;
                for point in 0..point_count {
                    sum += weighted_potential[point] * left_row[point] * right_row[point];
                }
                let global_right = values.active_orbitals[right];
                matrix[(global_left, global_right)] += sum;
                if global_left != global_right {
                    matrix[(global_right, global_left)] += sum;
                }
            }
        }
    }

    XcResult {
        energy,
        matrix,
        integrated_electrons,
    }
}
