//! The **off-diagonal** correlation self-energy, `Sig_c(p,q)`.
//!
//! # Why the diagonal is not enough
//!
//! One-shot and eigenvalue-self-consistent GW only ever ask what a
//! quasiparticle energy is, and that is a diagonal question: `Sig_c(p,p)`
//! evaluated at `w = e_p`. The orbitals are whatever the reference produced
//! and stay that way.
//!
//! Quasiparticle-self-consistent GW asks a different question. It replaces the
//! exchange-correlation potential of the reference with a static, Hermitian
//! effective self-energy and **re-diagonalises**, so the orbitals themselves
//! relax. That needs the whole matrix: the off-diagonal elements are precisely
//! the part that rotates one orbital into another, and dropping them would
//! leave `qsGW` unable to change anything `evGW` could not.
//!
//! # The expression, and where it is evaluated
//!
//! ```text
//! Sig_c(p,q) = sum_r sum_m  f * rho(p,r,m) rho(q,r,m) * eps / (eps^2 + eta^2)
//!
//!   eps = e_p - e_r + Om_m    for r occupied
//!   eps = e_p - e_r - Om_m    for r virtual
//! ```
//!
//! with `f = 2` for a closed shell and `1` per spin channel otherwise, exactly
//! the prefactors the diagonal form carries.
//!
//! Note which energy sits in the numerator of `eps`: **`e_p`, the row index**,
//! for every column `q`. The matrix is therefore *not* symmetric as built --
//! `Sig_c(p,q)` is evaluated at `w = e_p` while `Sig_c(q,p)` is evaluated at
//! `w = e_q`. That asymmetry is physical, not a bug: the self-energy is
//! frequency dependent and these two elements are samples at different
//! frequencies. It is [`symmetrised`] that turns it into something that can be
//! added to a Fock matrix.
//!
//! This is QuAcK's `RGW_self_energy` convention, followed so the two codes'
//! `qsGW` numbers are comparable element by element.

use anyhow::{ensure, Result};
use ndarray::linalg::general_mat_mul;
use ndarray::{Array2, Array3};

use super::orbital_window::OrbitalWindow;

/// Builds `Sig_c(p,q)` over the active window.
///
/// The returned matrix is `active x active`; frozen orbitals have no
/// self-energy and the caller places this block inside a full-size matrix of
/// zeros.
///
/// # Errors
///
/// Fails when the excitation density does not match the window and spectrum it
/// is supposed to span.
pub fn correlation_matrix(
    orbital_energies: &[f64],
    window: &OrbitalWindow,
    excitations: &[f64],
    density: &Array3<f64>,
    broadening: f64,
    prefactor: f64,
) -> Result<Array2<f64>> {
    let orbitals = window.active_orbital_count();
    ensure!(
        orbital_energies.len() == window.total_orbitals(),
        "the self-energy matrix was given {} orbital energies for {} orbitals",
        orbital_energies.len(),
        window.total_orbitals()
    );
    ensure!(
        density.dim() == (orbitals, orbitals, excitations.len()),
        "the excitation density is {:?} but this window and spectrum need {:?}",
        density.dim(),
        (orbitals, orbitals, excitations.len())
    );
    ensure!(
        broadening >= 0.0,
        "the self-energy broadening must not be negative, got {broadening}"
    );

    let start = window.active_orbitals().start;
    let occupied = window.active_occupied_count();
    let poles = excitations.len();
    let eta_squared = broadening * broadening;
    let energy = |local: usize| orbital_energies[start + local];

    // # Why this is a matrix product rather than four nested loops
    //
    // Written out, the expression looks like four loops over `p`, `q`, `r` and
    // `m`. Done that way it is `N^3 nS` scalar operations whose innermost
    // access, `rho(q,r,m)`, strides by `N nS` -- a cache miss per multiply.
    // At 129 orbitals that is `10^13` operations at memory latency.
    //
    // But `q` appears in exactly one factor, so for each `(r,m)` the update is
    // an outer product in `(p,q)`. Collapsing `(r,m)` into one index makes the
    // whole sum a single product of two `N x (N nS)` matrices:
    //
    //   A(p,(r,m)) = w(p,r,m) rho(p,r,m),   B(q,(r,m)) = rho(q,r,m)
    //   Sig = A B^T
    //
    // Restrict the weighted buffer to a band of external orbitals.
    // Every p,q entry still contracts the full (r,m) range in one call.
    let contiguous = density.as_standard_layout();
    let flat = contiguous.view().into_shape((orbitals, orbitals * poles))?;
    let mut matrix = Array2::<f64>::zeros((orbitals, orbitals));
    let rows = ((256 * 1024) / (orbitals * poles).max(1)).max(1);
    for start in (0..orbitals).step_by(rows) {
        let end = (start + rows).min(orbitals);
        let mut weighted = flat.slice(ndarray::s![start..end, ..]).to_owned();
        for (i, mut row) in weighted.outer_iter_mut().enumerate() {
            let frequency = energy(start + i);
            for r in 0..orbitals {
                let sign = if r < occupied { 1.0 } else { -1.0 };
                let energy_r = energy(r);
                for (m, excitation) in excitations.iter().enumerate() {
                    let gap = frequency - energy_r + sign * excitation;
                    let denominator = gap * gap + eta_squared;
                    let factor = if denominator == 0.0 { 0.0 } else { prefactor * gap / denominator };
                    row[r * poles + m] *= factor;
                }
            }
        }
        let mut target = matrix.slice_mut(ndarray::s![start..end, ..]);
        general_mat_mul(1.0, &weighted, &flat.t(), 0.0, &mut target);
    }
    Ok(matrix)
}

/// How the static `qsGW` self-energy is regularised against intruder poles.
///
/// Unregularised `qsGW` (`Broadening` with `eta = 0`) divides by
/// `e_p - e_r +- Om_m`, which passes through zero whenever a quasiparticle
/// energy crosses a satellite; the effective Fock matrix then jumps between
/// cycles and the iteration has no fixed point. Measured on water/cc-pVDZ
/// (2026-10-03): Behemoth 64 cycles and QuAcK 256 cycles, both "convergence
/// failed", the commutator wandering between 0.2 and 4000 eV, for RHF and
/// Kohn-Sham references alike. QuAcK's SRG option converges the same case in
/// 7 cycles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum QsRegularization {
    /// `eps / (eps^2 + eta^2)` with the G0W0 broadening `eta` (0 by default:
    /// no regularisation). QuAcK's default `qsRGW` (`reg = F`).
    Broadening,
    /// The similarity-renormalisation-group form of Marie and Loos (JCTC
    /// 2023), QuAcK's `RGW_SRG_self_energy` with flow parameter `s`:
    ///
    /// ```text
    /// Sig(p,q) = sum_rm f rho(p,r,m) rho(q,r,m)
    ///            (1 - e^{-s D_p^2} e^{-s D_q^2}) (D_p + D_q) / (D_p^2 + D_q^2)
    /// D_p = e_p - e_r + Om_m (r occupied),  e_p - e_r - Om_m (r virtual)
    /// ```
    ///
    /// Already symmetric in `(p,q)`, and it goes smoothly to zero at an
    /// intruder pole instead of diverging. Far from the poles (`s -> inf`) the
    /// diagonal is the unregularised `1/D_p`, but off the diagonal the kernel
    /// is `(D_p + D_q)/(D_p^2 + D_q^2)` -- not the van Schilfgaarde average
    /// `(1/D_p + 1/D_q)/2` of [`symmetrised`]; the two agree only when
    /// `D_p = D_q`. SRG-qsGW is therefore a (slightly) different static
    /// Hermitian self-energy, the one QuAcK's `reg = T` implements; Behemoth
    /// matches QuAcK's SRG-qsGW to 1e-6 eV on water (`qsgw_tests`).
    Srg { flow: f64 },
}

impl Default for QsRegularization {
    /// SRG with QuAcK's flow parameter, `s = 500` (hard-coded in its `qsRGW`).
    fn default() -> Self {
        Self::Srg { flow: 500.0 }
    }
}

/// The SRG-regularised `Sig_c(p,q)` over the active window ([`QsRegularization::Srg`]).
///
/// The kernel couples `p` and `q` through both denominators, so it is not the
/// single outer-product GEMM of [`correlation_matrix`]; rows are summed in
/// parallel, `O(N^3 nS)` with the innermost loop over the poles of one `r`,
/// which are contiguous in `rho`.
pub fn correlation_matrix_srg(
    orbital_energies: &[f64],
    window: &OrbitalWindow,
    excitations: &[f64],
    density: &Array3<f64>,
    flow: f64,
    prefactor: f64,
) -> Result<Array2<f64>> {
    let orbitals = window.active_orbital_count();
    ensure!(
        orbital_energies.len() == window.total_orbitals(),
        "the self-energy matrix was given {} orbital energies for {} orbitals",
        orbital_energies.len(),
        window.total_orbitals()
    );
    ensure!(
        density.dim() == (orbitals, orbitals, excitations.len()),
        "the excitation density is {:?} but this window and spectrum need {:?}",
        density.dim(),
        (orbitals, orbitals, excitations.len())
    );
    ensure!(flow > 0.0, "the SRG flow parameter must be positive, got {flow}");
    let start = window.active_orbitals().start;
    let occupied = window.active_occupied_count();
    let poles = excitations.len();
    let energy = |local: usize| orbital_energies[start + local];
    let rho = density.as_standard_layout();
    let rho = rho.as_slice().expect("standard layout");
    // MolGW's analytic self-energy loops over internal Green orbitals.
    // Apply that blocking to the two-energy SRG kernel. Reuse an O(g m)
    // pole panel for each r instead of caching two O(g² m) arrays.
    // Only the upper triangle is independent even for different p,q
    // denominators. Each element still sums in the original (r,m) order.
    use ndarray::parallel::prelude::*;
    let mut matrix = Array2::<f64>::zeros((orbitals, orbitals));
    let mut gap = vec![0.0; orbitals * poles];
    let mut decay = vec![0.0; orbitals * poles];
    for r in 0..orbitals {
        let sign = if r < occupied { 1.0 } else { -1.0 };
        for p in 0..orbitals {
            let difference = energy(p) - energy(r);
            for (m, excitation) in excitations.iter().enumerate() {
                let d = difference + sign * excitation;
                gap[p * poles + m] = d;
                decay[p * poles + m] = (-flow * d * d).exp();
            }
        }
        matrix.axis_iter_mut(ndarray::Axis(0)).into_par_iter()
            .enumerate().for_each(|(p, mut row)| {
                let bp = (p * orbitals + r) * poles;
                for q in p..orbitals {
                    let bq = (q * orbitals + r) * poles;
                    let mut sum = row[q];
                    for m in 0..poles {
                        let ip = p * poles + m;
                        let iq = q * poles + m;
                        let (dp, dq) = (gap[ip], gap[iq]);
                        let squares = dp * dp + dq * dq;
                        if squares == 0.0 {
                            continue;
                        }
                        let kernel = (1.0 - decay[ip] * decay[iq]) * (dp + dq) / squares;
                        sum += rho[bp + m] * rho[bq + m] * kernel;
                    }
                    row[q] = sum;
                }
            });
    }
    for p in 0..orbitals {
        for q in p..orbitals {
            matrix[(p, q)] *= prefactor;
            matrix[(q, p)] = matrix[(p, q)];
        }
    }
    Ok(matrix)
}

/// `(Sig + Sig^T) / 2`, the static Hermitian self-energy `qsGW` adds to the
/// Fock matrix.
///
/// # Why an average rather than a choice
///
/// `Sig_c(p,q)` was sampled at `w = e_p` and `Sig_c(q,p)` at `w = e_q`. Adding
/// either one to a Fock matrix would give a non-Hermitian operator with
/// complex eigenvalues, so something must be done; taking the average is the
/// symmetrisation van Schilfgaarde, Kotani and Faleev introduced with `qsGW`
/// and the one QuAcK implements. It is an approximation with a clear meaning:
/// the effective static potential is the self-energy sampled midway between
/// the two quasiparticle energies it connects.
pub fn symmetrised(matrix: &Array2<f64>) -> Array2<f64> {
    let n = matrix.nrows();
    let mut out = Array2::<f64>::zeros((n, n));
    for p in 0..n {
        for q in 0..n {
            out[(p, q)] = 0.5 * (matrix[(p, q)] + matrix[(q, p)]);
        }
    }
    out
}

/// Places an active-window block inside a full-size matrix of zeros.
///
/// Frozen orbitals carry no self-energy, so they keep whatever the mean-field
/// Fock matrix gives them. That is what freezing them means.
pub fn embed_in_full_basis(block: &Array2<f64>, window: &OrbitalWindow) -> Array2<f64> {
    let total = window.total_orbitals();
    let start = window.active_orbitals().start;
    let mut full = Array2::<f64>::zeros((total, total));
    for p in 0..block.nrows() {
        for q in 0..block.ncols() {
            full[(start + p, start + q)] = block[(p, q)];
        }
    }
    full
}

/// Transforms a molecular-orbital matrix into the atomic-orbital basis.
///
/// ```text
/// Sig_AO = S C Sig_MO C^T S
/// ```
///
/// because the molecular orbitals are orthonormal in the overlap metric,
/// `C^T S C = I`, so `C^-1 = C^T S`. Using `C^T Sig_MO C` instead -- the
/// transform that is right for an *operator expressed in* the AO basis -- is
/// the natural mistake here and gives a matrix that is wrong by two factors of
/// the overlap.
pub fn molecular_to_atomic(
    matrix: &Array2<f64>,
    coefficients: &Array2<f64>,
    overlap: &Array2<f64>,
) -> Array2<f64> {
    let sc = overlap.dot(coefficients);
    sc.dot(matrix).dot(&sc.t())
}
