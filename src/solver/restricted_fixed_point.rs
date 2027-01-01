//! Final occupied-space check for zero-temperature Aufbau references.

use anyhow::{ensure, Result};
use ndarray::{s, Array2};

use crate::numeric::linalg::{symmetrize_in_place_array2, LinAlg};
use crate::solver::direct_minimisation::canonicalise_in_mo_basis;

/// Compare the current determinant with an independent, undamped occupation
/// of the *rebuilt*, unshifted Fock or Kohn-Sham matrix (Hartree). The input
/// C is S-orthonormal. Consequently CᵀFC is the physical eigenproblem in a
/// basis in which the trial spin-summed density is D = 2 diag(I_occ, 0).
///
/// If V diagonalises CᵀFC, the new density in that basis is 2 V_o V_oᵀ.
/// Expanding the squared Frobenius norm of the difference gives
/// 8 ||V_vo||²_F. This subblock measures the sines of the principal angles
/// without subtracting nearly equal traces. Its RMS density interpretation
/// uses the same dimensionless tolerance as the AO step. Test *both* sides
/// of a numerically degenerate frontier, where only strictly lower and
/// strictly higher eigenspaces are uniquely defined. A rotation within the
/// unresolved frontier is immaterial. A complete swap must always fail,
/// even with a loose user tolerance or many spectator orbitals.
///
/// On success diagonalise the physical occupied and virtual blocks separately.
/// This preserves the determinant that produced the energy and build exactly
/// up to roundoff. Occupied-virtual elements are bounded separately by the
/// orthonormal commutator test. A mismatch returns `None` and SCF continues.
/// Fractional occupations and state-following algorithms have other contracts.
pub(crate) fn physical_orbitals(
    linalg: &LinAlg,
    fock: &Array2<f64>,
    orbitals: &Array2<f64>,
    occupied: usize,
    density_tolerance: f64,
) -> Result<Option<(Vec<f64>, Array2<f64>)>> {
    let n = orbitals.ncols();
    ensure!(occupied <= n, "restricted occupation exceeds orbital count");
    let fc = linalg.matmul(fock, orbitals);
    let mut f_mo = linalg.matmul_views(orbitals.t(), fc.view());
    symmetrize_in_place_array2(&mut f_mo);
    if occupied > 0 && occupied < n {
        let (values, vectors) = linalg.eigh_divide_conquer(&f_mo)?;
        // A roundoff-scale allowance in Hartree, independent of SCF thresholds.
        // Anchor the frontier in the middle to avoid chaining adjacent gaps.
        let scale = values[0].abs().max(values[n - 1].abs()).max(1.0);
        let roundoff = 32.0 * f64::EPSILON * scale;
        let frontier = (values[occupied - 1] + values[occupied]) * 0.5;
        let lower = values
            .iter()
            .take_while(|&&e| e < frontier - roundoff)
            .count();
        let upper = values
            .iter()
            .take_while(|&&e| e <= frontier + roundoff)
            .count();
        let lower_leak = vectors
            .slice(s![occupied.., ..lower])
            .iter()
            .map(|x| x * x)
            .sum::<f64>();
        let upper_leak = vectors
            .slice(s![..occupied, upper..])
            .iter()
            .map(|x| x * x)
            .sum::<f64>();
        // At most half a spatial orbital of squared overlap may be lost.
        // Ordinary tolerances are far tighter. This cap also protects against
        // accidentally accepting a complete inversion at a loose setting.
        let limit = ((n as f64 * density_tolerance).powi(2) / 8.0).min(0.5);
        if !(lower_leak < limit && upper_leak < limit) {
            return Ok(None);
        }
    }
    Ok(Some(canonicalise_in_mo_basis(
        linalg, orbitals, &f_mo, occupied,
    )?))
}
