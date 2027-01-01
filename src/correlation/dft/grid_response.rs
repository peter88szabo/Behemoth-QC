//! Analytic response of atom-centered XC quadrature at fixed AO density.
//!
//! Complements the fixed-grid AO-center derivative: move each point with its
//! owner atom and differentiate its normalized Becke weight. No MM sites enter
//! the grid. The retained radial/angular topology is held fixed.
use super::functionals::{GgaFunctional, LdaFunctional, MggaFunctional, MggaOutput};
use super::partition::BeckeGradientScratch;
use super::{BeckePartition, MolecularGrid, PreparedAoBasis, RksOptions};
use crate::molecule::Molecule;
use crate::numeric::blas_threads::SingleThreadedBlas;
use crate::numeric::linalg::{Backend, LinAlg};
use anyhow::{ensure, Result};
use ndarray::Array2;
use rayon::prelude::*;

struct Descriptors {
    rho: [Vec<f64>; 2],
    sigma: [Vec<f64>; 3],
    tau: [Vec<f64>; 2],
    grad: [Vec<[f64; 3]>; 2],
    hess: [Vec<[f64; 6]>; 2],
    tau_grad: [Vec<[f64; 3]>; 2],
}

pub(super) fn lda<F: LdaFunctional>(
    m: &Molecule,
    o: &RksOptions,
    grid: &MolecularGrid,
    f: &F,
    pa: &Array2<f64>,
    pb: &Array2<f64>,
) -> Result<Vec<[f64; 3]>> {
    response(m, o, grid, pa, pb, |d| {
        let mut values = vec![super::functionals::LdaOutput::default(); d.rho[0].len()];
        f.evaluate_batch(&d.rho[0], &d.rho[1], &mut values);
        values
            .into_iter()
            .map(|v| MggaOutput {
                energy_density: v.energy_density,
                potential_alpha: v.potential_alpha,
                potential_beta: v.potential_beta,
                ..MggaOutput::default()
            })
            .collect()
    })
}

pub(super) fn gga<F: GgaFunctional>(
    m: &Molecule,
    o: &RksOptions,
    grid: &MolecularGrid,
    f: &F,
    pa: &Array2<f64>,
    pb: &Array2<f64>,
) -> Result<Vec<[f64; 3]>> {
    response(m, o, grid, pa, pb, |d| {
        let mut values = vec![super::functionals::GgaOutput::default(); d.rho[0].len()];
        f.evaluate_batch(
            &d.rho[0],
            &d.rho[1],
            &d.sigma[0],
            &d.sigma[1],
            &d.sigma[2],
            &mut values,
        );
        values
            .into_iter()
            .map(|v| MggaOutput {
                energy_density: v.energy_density,
                potential_alpha: v.potential_alpha,
                potential_beta: v.potential_beta,
                potential_sigma_aa: v.potential_sigma_aa,
                potential_sigma_ab: v.potential_sigma_ab,
                potential_sigma_bb: v.potential_sigma_bb,
                ..MggaOutput::default()
            })
            .collect()
    })
}

pub(super) fn mgga<F: MggaFunctional>(
    m: &Molecule,
    o: &RksOptions,
    grid: &MolecularGrid,
    f: &F,
    pa: &Array2<f64>,
    pb: &Array2<f64>,
) -> Result<Vec<[f64; 3]>> {
    response(m, o, grid, pa, pb, |d| {
        let mut values = vec![MggaOutput::default(); d.rho[0].len()];
        f.evaluate_batch(
            &d.rho[0],
            &d.rho[1],
            &d.sigma[0],
            &d.sigma[1],
            &d.sigma[2],
            &d.tau[0],
            &d.tau[1],
            &mut values,
        );
        values
    })
}

fn response<E>(
    m: &Molecule,
    o: &RksOptions,
    grid: &MolecularGrid,
    pa: &Array2<f64>,
    pb: &Array2<f64>,
    evaluate: E,
) -> Result<Vec<[f64; 3]>>
where
    E: Fn(&Descriptors) -> Vec<MggaOutput> + Sync,
{
    let n = m.atom.len();
    let basis = PreparedAoBasis::new(m, o.basis_representation)?;
    let nao = basis.number_of_aos();
    ensure!(
        pa.dim() == (nao, nao) && pb.dim() == (nao, nao),
        "grid-response density dimensions differ from basis"
    );
    let partition = BeckePartition::for_molecule(m, o.grid.radius_adjustment)?;
    let ranges = (0..grid.len())
        .step_by(256)
        .map(|start| (start, (start + 256).min(grid.len())))
        .collect::<Vec<_>>();
    let _guard = SingleThreadedBlas::acquire();
    let partials = ranges
        .par_iter()
        .map(|&(start, end)| -> Result<Vec<[f64; 3]>> {
            let ao = basis.evaluate_batch_with_hessian(grid.batch(start..end));
            let count = end - start;
            let linalg = LinAlg::new(Backend::Auto)?;
            let mut d = Descriptors {
                rho: std::array::from_fn(|_| vec![0.0; count]),
                sigma: std::array::from_fn(|_| vec![0.0; count]),
                tau: std::array::from_fn(|_| vec![0.0; count]),
                grad: std::array::from_fn(|_| vec![[0.0; 3]; count]),
                hess: std::array::from_fn(|_| vec![[0.0; 6]; count]),
                tau_grad: std::array::from_fn(|_| vec![[0.0; 3]; count]),
            };
            const HI: [[usize; 3]; 3] = [[0, 1, 2], [1, 3, 4], [2, 4, 5]];
            const PAIRS: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];
            for (spin, p) in [pa, pb].into_iter().enumerate() {
                let c = linalg.matmul(p, &ao.values);
                let dg: [Array2<f64>; 3] =
                    std::array::from_fn(|k| linalg.matmul(p, &ao.gradient[k]));
                for mu in 0..nao {
                    for point in 0..count {
                        let c0 = c[(mu, point)];
                        d.rho[spin][point] += ao.values[(mu, point)] * c0;
                        for k in 0..3 {
                            d.grad[spin][point][k] += 2.0 * ao.gradient[k][(mu, point)] * c0;
                            d.tau[spin][point] +=
                                0.5 * ao.gradient[k][(mu, point)] * dg[k][(mu, point)];
                            for j in 0..3 {
                                d.tau_grad[spin][point][k] +=
                                    ao.hessian[HI[k][j]][(mu, point)] * dg[j][(mu, point)];
                            }
                        }
                        for (ij, &(i, j)) in PAIRS.iter().enumerate() {
                            d.hess[spin][point][ij] += 2.0
                                * (ao.hessian[ij][(mu, point)] * c0
                                    + ao.gradient[i][(mu, point)] * dg[j][(mu, point)]);
                        }
                    }
                }
            }
            for point in 0..count {
                for s in 0..2 {
                    d.rho[s][point] = d.rho[s][point].max(0.0);
                    d.tau[s][point] = d.tau[s][point].max(0.0);
                }
                for (s, &(a, b)) in [(0, 0), (0, 1), (1, 1)].iter().enumerate() {
                    d.sigma[s][point] = (0..3)
                        .map(|k| d.grad[a][point][k] * d.grad[b][point][k])
                        .sum();
                }
            }
            let output = evaluate(&d);
            let mut gradient = vec![[0.0; 3]; n];
            let mut scratch = BeckeGradientScratch::new(n);
            let mut dw = vec![[0.0; 3]; n];
            for point in 0..count {
                let global = start + point;
                let owner = grid.owners()[global];
                let v = output[point];
                partition.owner_weight_gradient(grid.point(global), owner, &mut scratch, &mut dw);
                for k in 0..3 {
                    let mut spatial = v.potential_alpha * d.grad[0][point][k]
                        + v.potential_beta * d.grad[1][point][k]
                        + v.potential_tau_alpha * d.tau_grad[0][point][k]
                        + v.potential_tau_beta * d.tau_grad[1][point][k];
                    for j in 0..3 {
                        spatial += 2.0
                            * v.potential_sigma_aa
                            * d.hess[0][point][HI[k][j]]
                            * d.grad[0][point][j]
                            + v.potential_sigma_ab
                                * (d.hess[0][point][HI[k][j]] * d.grad[1][point][j]
                                    + d.hess[1][point][HI[k][j]] * d.grad[0][point][j])
                            + 2.0
                                * v.potential_sigma_bb
                                * d.hess[1][point][HI[k][j]]
                                * d.grad[1][point][j];
                    }
                    gradient[owner][k] += grid.weights()[global] * spatial;
                    for atom in 0..n {
                        gradient[atom][k] +=
                            grid.base_weights()[global] * dw[atom][k] * v.energy_density;
                    }
                }
            }
            ensure!(
                gradient.iter().flatten().all(|x| x.is_finite()),
                "non-finite XC grid-response gradient"
            );
            Ok(gradient)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut result = vec![[0.0; 3]; n];
    for part in partials {
        for (g, p) in result.iter_mut().zip(part) {
            for k in 0..3 {
                g[k] += p[k];
            }
        }
    }
    Ok(result)
}

pub(super) fn add(target: &mut [[f64; 3]], correction: &[[f64; 3]]) {
    assert_eq!(target.len(), correction.len());
    for (target, extra) in target.iter_mut().zip(correction) {
        for k in 0..3 {
            target[k] += extra[k];
        }
    }
}
