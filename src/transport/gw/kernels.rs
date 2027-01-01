//! Dense real-axis GW kernels with explicit lesser/greater convolutions.
//!
//! Small meshes and general matrix contractions use explicit reference sums.
//! Scalar GW convolutions and all matrix Hilbert transforms use zero-padded
//! FFTs on larger meshes. Every frequency difference uses zero extension;
//! circular convolution cannot feed high-energy tails back into the spectrum.

use super::super::algebra::{adjoint, hermitian, inverse, trace, Complex, Matrix};
use super::fft_energy::{EnergyFilter, FFT_MIN_POINTS};
use super::types::{EnergyMesh, Interaction, Keldysh};
use anyhow::{ensure, Result};
use std::f64::consts::PI;

/// Trace(A B) without forming the matrix product. A and B have already been
/// checked at the enclosing kernel boundary; no conjugation belongs here.
fn trace_product(a: &Matrix, b: &Matrix) -> Complex {
    let mut value = Complex::new(0.0, 0.0);
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            value += a[(i, j)] * b[(j, i)];
        }
    }
    value
}

/// Causal reconstruction F^r(E)=F_infinity+PV int C(x)/(E-x) dx/(2 pi)
/// -i C(E)/2, where C=i(F^>-F^<). C is constant inside each energy cell,
/// so the PV integral is analytic: C_j ln|(E-left_j)/(E-right_j)|/(2 pi).
/// This preserves F^r-F^a=F^>-F^< EXACTLY on the grid, unlike adding a
/// second finite broadening to the Hilbert transform. F_infinity is handled
/// separately (exchange for Sigma, bare identity for W) by the caller.
pub fn causal_retarded(mesh: EnergyMesh, functions: &Keldysh) -> Result<Vec<Matrix>> {
    mesh.validate()?;
    ensure!(!functions.lesser.is_empty(), "empty causal input");
    let n = functions.lesser[0].nrows();
    functions.validate(mesh.points, n)?;
    let spectral: Vec<_> = functions
        .greater
        .iter()
        .zip(&functions.lesser)
        .map(|(g, l)| (g - l).mapv(|v| Complex::new(0.0, 1.0) * v))
        .collect();
    if mesh.points >= FFT_MIN_POINTS {
        // Uniform cell-integrated PV weights depend only on i-j. Their FFT
        // computes the same logarithmic quadrature as the direct sum below,
        // including exactly zero self-cell PV weight. No 1/(i-j) approximation
        // or additional imaginary broadening is introduced.
        let kernel: Vec<_> = (0..2 * mesh.points - 1)
            .map(|k| {
                let d = k as f64 - (mesh.points - 1) as f64;
                Complex::new(((d + 0.5) / (d - 0.5)).abs().ln() / (2.0 * PI), 0.0)
            })
            .collect();
        let filter = EnergyFilter::new(mesh.points, &kernel);
        let mut retarded: Vec<_> = spectral
            .iter()
            .map(|c| c.mapv(|v| Complex::new(0.0, -0.5) * v))
            .collect();
        for row in 0..n {
            for col in 0..n {
                let values: Vec<_> = spectral.iter().map(|c| c[(row, col)]).collect();
                let transformed = filter.apply(&values);
                for (i, r) in retarded.iter_mut().enumerate() {
                    r[(row, col)] += transformed[i + mesh.points - 1];
                }
            }
        }
        return Ok(retarded);
    }
    // The single-level reference model needs no matrix temporaries per cell.
    // This is the identical cellwise PV sum, with scalar accumulation only.
    if n == 1 {
        return Ok((0..mesh.points)
            .map(|i| {
                let mut r = Complex::new(0.0, -0.5) * spectral[i][(0, 0)];
                for (j, c) in spectral.iter().enumerate() {
                    let d = i as f64 - j as f64;
                    r += c[(0, 0)] * ((d + 0.5) / (d - 0.5)).abs().ln() / (2.0 * PI);
                }
                Matrix::from_elem((1, 1), r)
            })
            .collect());
    }
    let mut retarded = Vec::with_capacity(mesh.points);
    for i in 0..mesh.points {
        let mut r = spectral[i].mapv(|v| Complex::new(0.0, -0.5) * v);
        for (j, c) in spectral.iter().enumerate() {
            let difference = i as f64 - j as f64;
            let weight = ((difference + 0.5) / (difference - 0.5)).abs().ln() / (2.0 * PI);
            r += &c.mapv(|v| v * weight);
        }
        retarded.push(r);
    }
    Ok(retarded)
}

/// Explicit collinear-spin bubble in the whitened auxiliary basis:
/// Pi_PQ^<(w)=-i sum_sigma int dE/(2pi) Tr[B_P G^<(E+w) B_Q G^>(E)],
/// with < and > interchanged for Pi^>. Both spin channels are supplied and
/// summed once. The result uses all 2*N-1 possible transfer frequencies.
pub fn polarization(
    mesh: EnergyMesh,
    interaction: &Interaction,
    greens: &[Keldysh; 2],
) -> Result<Keldysh> {
    mesh.validate()?;
    let n = interaction.dimension;
    let m = interaction.vertices.len();
    for g in greens {
        g.validate(mesh.points, n)?;
    }
    ensure!(
        mesh.points
            .checked_mul(m)
            .and_then(|v| v.checked_mul(n * n))
            .map_or(false, |v| v <= 8_000_000),
        "GW bubble cache exceeds dense reference memory budget"
    );
    let mut result = Keldysh::zeros(2 * mesh.points - 1, m);
    let weight = Complex::new(0.0, -mesh.step / (2.0 * PI));
    if n == 1 && m == 1 {
        let factor = weight * interaction.vertices[0][(0, 0)].powi(2);
        if mesh.points >= FFT_MIN_POINTS {
            // Pi(w_k) is a correlation: reverse the second electron array,
            // without conjugating it. k=N-1 represents zero transfer. Sum the
            // two supplied spin channels once, preserving unequal occupations.
            for g in greens {
                for (a, b, target) in [
                    (&g.lesser, &g.greater, &mut result.lesser),
                    (&g.greater, &g.lesser, &mut result.greater),
                ] {
                    let signal: Vec<_> = a.iter().map(|v| v[(0, 0)]).collect();
                    let kernel: Vec<_> = b.iter().rev().map(|v| v[(0, 0)]).collect();
                    let values = EnergyFilter::new(mesh.points, &kernel).apply(&signal);
                    for (r, value) in target.iter_mut().zip(values) {
                        r[(0, 0)] += factor * value;
                    }
                }
            }
            result.validate(2 * mesh.points - 1, m)?;
            return Ok(result);
        }
        for g in greens {
            for i in 0..mesh.points {
                for j in 0..mesh.points {
                    let w = i + mesh.points - 1 - j;
                    result.lesser[w][(0, 0)] += factor * g.lesser[i][(0, 0)] * g.greater[j][(0, 0)];
                    result.greater[w][(0, 0)] +=
                        factor * g.greater[i][(0, 0)] * g.lesser[j][(0, 0)];
                }
            }
        }
        return Ok(result);
    }
    for g in greens {
        let left: Vec<Vec<_>> = interaction
            .vertices
            .iter()
            .map(|b| g.lesser.iter().map(|a| b.dot(a)).collect())
            .collect();
        let right: Vec<Vec<_>> = interaction
            .vertices
            .iter()
            .map(|b| g.greater.iter().map(|a| b.dot(a)).collect())
            .collect();
        for i in 0..mesh.points {
            for j in 0..mesh.points {
                let w = i + mesh.points - 1 - j;
                for p in 0..m {
                    for q in 0..m {
                        result.lesser[w][(p, q)] +=
                            weight * trace_product(&left[p][i], &right[q][j]);
                        result.greater[w][(p, q)] +=
                            weight * trace_product(&right[p][i], &left[q][j]);
                    }
                }
            }
        }
    }
    result.validate(2 * mesh.points - 1, m)?;
    Ok(result)
}

/// Screened interaction W^r=(I-Pi^r)^-1 and W^x=W^r Pi^x W^a.
/// The bare identity has no lesser/greater component. A singular dielectric
/// matrix is an error, not a screened interaction with arbitrarily clipped poles.
pub fn screened_interaction(
    transfer_mesh: EnergyMesh,
    pi: &Keldysh,
) -> Result<(Vec<Matrix>, Keldysh)> {
    let pr = causal_retarded(transfer_mesh, pi)?;
    let m = pr[0].nrows();
    let mut retarded = Vec::new();
    let mut w = Keldysh::zeros(transfer_mesh.points, m);
    for i in 0..transfer_mesh.points {
        let wr = inverse(&(Matrix::eye(m) - &pr[i]))?;
        let wa = adjoint(&wr);
        w.lesser[i] = wr.dot(&pi.lesser[i]).dot(&wa);
        w.greater[i] = wr.dot(&pi.greater[i]).dot(&wa);
        retarded.push(wr);
    }
    w.validate(transfer_mesh.points, m)?;
    Ok((retarded, w))
}

/// Correlation Sigma^x(E)=i int dw/(2pi) sum_PQ W_PQ^x(w)
/// B_P G^x(E-w) B_Q. Exchange is deliberately separate; including the bare
/// identity again here would double count it. All matrices share one fixed
/// orthonormal active basis, and W uses the matching full transfer grid.
pub fn correlation_self_energy(
    mesh: EnergyMesh,
    interaction: &Interaction,
    g: &Keldysh,
    w: &Keldysh,
) -> Result<Keldysh> {
    mesh.validate()?;
    let n = interaction.dimension;
    let m = interaction.vertices.len();
    g.validate(mesh.points, n)?;
    w.validate(2 * mesh.points - 1, m)?;
    let mut result = Keldysh::zeros(mesh.points, n);
    let weight = Complex::new(0.0, mesh.step / (2.0 * PI));
    if n == 1 && m == 1 {
        let factor = weight * interaction.vertices[0][(0, 0)].powi(2);
        if mesh.points >= FFT_MIN_POINTS {
            // W contains the full signed transfer mesh, so each frequency cell
            // (including zero) occurs once. The middle N convolution entries
            // give Sigma(E_i); zero padding removes all wraparound aliases.
            for (a, b, target) in [
                (&g.lesser, &w.lesser, &mut result.lesser),
                (&g.greater, &w.greater, &mut result.greater),
            ] {
                let signal: Vec<_> = a.iter().map(|v| v[(0, 0)]).collect();
                let kernel: Vec<_> = b.iter().map(|v| v[(0, 0)]).collect();
                let values = EnergyFilter::new(mesh.points, &kernel).apply(&signal);
                for (i, r) in target.iter_mut().enumerate() {
                    r[(0, 0)] = factor * values[i + mesh.points - 1];
                }
            }
            result.validate(mesh.points, n)?;
            return Ok(result);
        }
        for i in 0..mesh.points {
            for j in 0..mesh.points {
                let frequency = i + mesh.points - 1 - j;
                result.lesser[i][(0, 0)] +=
                    factor * g.lesser[j][(0, 0)] * w.lesser[frequency][(0, 0)];
                result.greater[i][(0, 0)] +=
                    factor * g.greater[j][(0, 0)] * w.greater[frequency][(0, 0)];
            }
        }
        return Ok(result);
    }
    // Contract W with the right vertex first, avoiding storage of all P,Q
    // products and retaining the exact matrix ordering for multi-orbital G.
    for i in 0..mesh.points {
        for j in 0..mesh.points {
            let frequency = i + mesh.points - 1 - j;
            for p in 0..m {
                let mut right_l = Matrix::zeros((n, n));
                let mut right_g = Matrix::zeros((n, n));
                for q in 0..m {
                    right_l += &interaction.vertices[q].mapv(|v| v * w.lesser[frequency][(p, q)]);
                    right_g += &interaction.vertices[q].mapv(|v| v * w.greater[frequency][(p, q)]);
                }
                result.lesser[i] += &interaction.vertices[p]
                    .dot(&g.lesser[j])
                    .dot(&right_l)
                    .mapv(|v| weight * v);
                result.greater[i] += &interaction.vertices[p]
                    .dot(&g.greater[j])
                    .dot(&right_g)
                    .mapv(|v| weight * v);
            }
        }
    }
    result.validate(mesh.points, n)?;
    Ok(result)
}

/// Same-spin instantaneous Fock exchange Sigma_x=-sum_P B_P P_sigma B_P.
/// P is obtained from -i int G^< dE/(2pi), with no imposed integer filling.
pub fn exchange(interaction: &Interaction, density: &Matrix) -> Result<Matrix> {
    hermitian(density, "GW spin density")?;
    ensure!(
        density.dim() == (interaction.dimension, interaction.dimension),
        "GW exchange density shape mismatch"
    );
    let mut sigma = Matrix::zeros(density.dim());
    for b in &interaction.vertices {
        sigma -= &b.dot(density).dot(b);
    }
    Ok(sigma)
}

/// Active-space Hartree change sum_P B_P Tr[B_P delta_P_total]. This provides
/// a model interaction or localized active response. A full Gaussian junction
/// instead supplies the electrode-boundary Poisson response from its AO density.
pub fn hartree_change(interaction: &Interaction, delta_total: &Matrix) -> Result<Matrix> {
    hermitian(delta_total, "GW charge difference")?;
    ensure!(
        delta_total.dim() == (interaction.dimension, interaction.dimension),
        "GW Hartree density shape mismatch"
    );
    let mut v = Matrix::zeros(delta_total.dim());
    for b in &interaction.vertices {
        v += &b.mapv(|x| x * trace(&b.dot(delta_total)).re);
    }
    Ok(v)
}
