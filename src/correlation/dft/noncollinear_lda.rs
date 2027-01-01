//! Rotationally covariant local XC for a full complex two-component density.
//! The eigenvalues of the pointwise 2x2 spin density are (n +/- |m|)/2.
//! Evaluating polarized LDA on these eigenvalues and differentiating them
//! gives V=v0 I+b.mhat.sigma. This construction is specific to local density
//! functionals; substituting collinear GGA gradients would not be equivalent.
use super::functionals::{LdaFunctional, LdaOutput};
use super::PreparedXcIntegrator;
use crate::numeric::complex_linalg::Complex;
use anyhow::{ensure, Result};
use ndarray::Array2;

/// Integrate E_xc and dE_xc/dP in [alpha AOs, beta AOs] order. AO functions
/// are real; the density and returned operator retain complex spin coherence.
/// Work proceeds over existing bounded AO batches, with four real contractions
/// for n,mx,my,mz. The caller budgets extra spinor scratch separately from the
/// scalar integrator cache. No orbital/current dependence is introduced.
pub(crate) fn integrate<F: LdaFunctional>(
    xc: &PreparedXcIntegrator<F>,
    density: &Array2<Complex>,
) -> Result<(f64, Array2<Complex>)> {
    let n = xc.number_of_aos();
    ensure!(
        density.dim() == (2 * n, 2 * n),
        "invalid noncollinear density dimension"
    );
    ensure!(
        density.indexed_iter().all(|((i, j), z)| z.re.is_finite()
            && z.im.is_finite()
            && (*z - density[(j, i)].conj()).norm() < 1e-9),
        "noncollinear density must be finite and Hermitian"
    );
    let blocks: [Array2<f64>; 4] = std::array::from_fn(|k| {
        Array2::from_shape_fn((n, n), |(i, j)| match k {
            0 => density[(i, j)].re + density[(n + i, n + j)].re,
            1 => 2.0 * density[(i, n + j)].re,
            2 => -2.0 * density[(i, n + j)].im,
            _ => density[(i, j)].re - density[(n + i, n + j)].re,
        })
    });
    let mut energy = 0.0;
    let mut operators: [Array2<f64>; 4] = std::array::from_fn(|_| Array2::zeros((n, n)));
    let mut batch = |start: usize, ao: &Array2<f64>| -> Result<()> {
        let points = ao.ncols();
        let rho: [Vec<f64>; 4] = std::array::from_fn(|k| {
            let contracted = blocks[k].dot(ao);
            (0..points)
                .map(|p| ao.column(p).dot(&contracted.column(p)))
                .collect()
        });
        let magnitudes: Vec<f64> = (0..points)
            .map(|p| (rho[1][p].powi(2) + rho[2][p].powi(2) + rho[3][p].powi(2)).sqrt())
            .collect();
        // A positive density has |m|<=n. Only floating-point noise can be
        // clamped; reject a materially unphysical local spin-density matrix.
        ensure!(
            (0..points).all(|p| rho[0][p] >= -1e-10 && magnitudes[p] <= rho[0][p].max(0.0) + 1e-9),
            "noncollinear local density is not positive semidefinite"
        );
        let plus: Vec<f64> = (0..points)
            .map(|p| 0.5 * (rho[0][p] + magnitudes[p]).max(0.0))
            .collect();
        let minus: Vec<f64> = (0..points)
            .map(|p| 0.5 * (rho[0][p] - magnitudes[p]).max(0.0))
            .collect();
        let mut values = vec![LdaOutput::default(); points];
        xc.functional.evaluate_batch(&plus, &minus, &mut values);
        let mut potentials: [Vec<f64>; 4] = std::array::from_fn(|_| vec![0.0; points]);
        for p in 0..points {
            let w = xc.grid.weights()[start + p];
            energy += w * values[p].energy_density;
            potentials[0][p] = w * 0.5 * (values[p].potential_alpha + values[p].potential_beta);
            // At m=0 spin rotational symmetry gives b=0. Taking a direction
            // from roundoff would generate an arbitrary magnetic field.
            if magnitudes[p] > 1e-20 {
                let factor = w * 0.5 * (values[p].potential_alpha - values[p].potential_beta)
                    / magnitudes[p];
                for k in 1..4 {
                    potentials[k][p] = factor * rho[k][p];
                }
            }
        }
        for k in 0..4 {
            let weighted = Array2::from_shape_fn(ao.dim(), |(i, p)| ao[(i, p)] * potentials[k][p]);
            operators[k] += &weighted.dot(&ao.t());
        }
        Ok(())
    };
    if let Some(cached) = xc.ao_storage_batches() {
        for (start, ao) in cached {
            batch(start, ao)?;
        }
    } else {
        for start in (0..xc.grid.len()).step_by(xc.batch_size) {
            let end = (start + xc.batch_size).min(xc.grid.len());
            batch(start, &xc.basis.evaluate_batch(xc.grid.batch(start..end)))?;
        }
    }
    let potential = Array2::from_shape_fn((2 * n, 2 * n), |(i, j)| {
        let (s, t, mu, nu) = (i / n, j / n, i % n, j % n);
        if s == t {
            Complex::new(
                operators[0][(mu, nu)]
                    + if s == 0 {
                        operators[3][(mu, nu)]
                    } else {
                        -operators[3][(mu, nu)]
                    },
                0.0,
            )
        } else {
            Complex::new(
                operators[1][(mu, nu)],
                if s == 0 {
                    -operators[2][(mu, nu)]
                } else {
                    operators[2][(mu, nu)]
                },
            )
        }
    });
    ensure!(
        energy.is_finite()
            && potential
                .iter()
                .all(|z| z.re.is_finite() && z.im.is_finite()),
        "nonfinite noncollinear XC energy/potential"
    );
    Ok((energy, potential))
}
