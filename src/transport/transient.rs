//! Isolated finite-junction wavepacket diagnostics from the transport notes.
//! These unitary checks do not represent reservoir-driven transient NEGF or a
//! steady current. Time is atomic time (hbar/Eh); Hamiltonians are hartree.

use super::algebra::{adjoint, hermitian, metric_power, norm, solve_panel, trace, Complex, Matrix};
use anyhow::{ensure, Result};

/// Generalized Crank-Nicolson step U=(S+i dt H/2)^-1(S-i dt H/2).
/// H is the midpoint Hamiltonian for a time-dependent field. For Hermitian H
/// and positive S, U† S U=S, so electron number and pure-state S norm are
/// conserved without an artificial renormalization at each step. Negative dt
/// is permitted for an explicit reversibility test.
pub fn crank_nicolson(overlap: &Matrix, hamiltonian: &Matrix, dt: f64) -> Result<Matrix> {
    hermitian(overlap, "wavepacket overlap")?;
    hermitian(hamiltonian, "wavepacket Hamiltonian")?;
    ensure!(
        overlap.dim() == hamiltonian.dim() && dt.is_finite(),
        "invalid wavepacket dimensions/time step"
    );
    metric_power(overlap, -0.5, 1e-12)?;
    let imaginary_h = hamiltonian.mapv(|v| Complex::new(0.0, dt / 2.0) * v);
    solve_panel(&(overlap + &imaginary_h), &(overlap - &imaginary_h))
}

/// Propagate contravariant AO density coefficients as P'=U P U†. There is no
/// extra S inside this transform; inserting one would violate N=Tr(PS).
pub fn propagate_density(
    overlap: &Matrix,
    hamiltonian: &Matrix,
    density: &Matrix,
    dt: f64,
) -> Result<Matrix> {
    hermitian(density, "wavepacket density")?;
    ensure!(
        density.dim() == overlap.dim(),
        "wavepacket density shape mismatch"
    );
    let u = crank_nicolson(overlap, hamiltonian, dt)?;
    Ok(u.dot(density).dot(&adjoint(&u)))
}

/// Prepare an electron wavepacket orthogonal to the initially occupied
/// per-spin subspace: c=(I-P_occ S)v, normalized by c† S c. P_occ must be an
/// idempotent zero/one occupied projector. A fractional open-system density
/// is not that projector and is rejected rather than silently misinterpreted.
pub fn unoccupied_wavepacket(overlap: &Matrix, occupied: &Matrix, seed: &Matrix) -> Result<Matrix> {
    hermitian(occupied, "occupied wavepacket projector")?;
    metric_power(overlap, -0.5, 1e-12)?;
    let n = overlap.nrows();
    ensure!(
        occupied.dim() == (n, n)
            && seed.dim() == (n, 1)
            && seed.iter().all(|v| v.re.is_finite() && v.im.is_finite()),
        "invalid wavepacket seed/projector"
    );
    ensure!(
        norm(&(occupied.dot(overlap).dot(occupied) - occupied)) < 1e-9 * (1.0 + norm(occupied)),
        "wavepacket occupied density is not an idempotent per-spin projector"
    );
    let c = (Matrix::eye(n) - occupied.dot(overlap)).dot(seed);
    let weight = trace(&adjoint(&c).dot(overlap).dot(&c));
    ensure!(
        weight.im.abs() < 1e-10 && weight.re > 1e-14,
        "wavepacket seed has no nonzero unoccupied component"
    );
    Ok(c.mapv(|v| v / weight.re.sqrt()))
}

/// Löwdin fragment populations sum |S^1/2 c|² over the supplied AO-to-fragment
/// map. They are positive and sum to the S norm. In an isolated propagation
/// their time derivative is a population-transfer diagnostic, not a steady
/// Landauer current or a replacement for reservoir injection/removal.
pub fn fragment_populations(
    overlap: &Matrix,
    coefficients: &Matrix,
    ao_fragment: &[usize],
    fragments: usize,
) -> Result<Vec<f64>> {
    ensure!(
        coefficients.dim() == (overlap.nrows(), 1)
            && ao_fragment.len() == overlap.nrows()
            && fragments > 0
            && ao_fragment.iter().all(|&f| f < fragments),
        "invalid wavepacket fragment map"
    );
    ensure!(
        coefficients
            .iter()
            .all(|v| v.re.is_finite() && v.im.is_finite()),
        "nonfinite wavepacket coefficients"
    );
    let c = metric_power(overlap, 0.5, 1e-12)?.dot(coefficients);
    let mut populations = vec![0.0; fragments];
    for (ao, &fragment) in ao_fragment.iter().enumerate() {
        populations[fragment] += c[(ao, 0)].norm_sqr();
    }
    Ok(populations)
}
