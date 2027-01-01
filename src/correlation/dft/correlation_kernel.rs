//! Adiabatic correlation-only kernel for real closed-shell excitations.
//!
//! Holzer and Klopper, J. Chem. Phys. 149, 101101 (2018), Eq. (4),
//! doi:10.1063/1.5051028. Only the local correlation functional is
//! differentiated. Neither the exchange kernel nor the classical Coulomb
//! kernel is part of the result. All matrix elements are in hartree.

use super::RksResult;
use crate::molecule::Molecule;
use anyhow::Result;
use ndarray::Array2;
use std::ops::Range;

/// Restricted spin projection in the caller's occupied-major order ia.
/// The density is always the full RKS density, even when some occupied
/// orbitals are frozen in the excitation calculation. Only external
/// transition products are restricted to the supplied absolute MO ranges.
///
/// With unit-normalized spin-adapted excitations, K_S = K_aa + K_ab,
/// K_T = K_aa - K_ab. The existing polarized GGA integrator includes all
/// density-gradient derivatives and both transition-product gradients.
/// Do not apply a second factor of two to the returned blocks.
#[cfg(feature = "libxc")]
pub(crate) fn pbe_correlation(
    molecule: &Molecule,
    rks: &RksResult,
    rotated: Option<&Array2<f64>>,
    occupied: Range<usize>,
    virtuals: Range<usize>,
    need_triplet: bool,
) -> Result<(Array2<f64>, Option<Array2<f64>>)> {
    use super::{functionals::LibxcGga, PreparedGgaXcIntegrator};
    use crate::numeric::memory::default_max_memory_mb;
    use anyhow::ensure;
    use ndarray::s;

    ensure!(
        rks.converged,
        "correlation response requires a converged RKS reference"
    );
    ensure!(
        !occupied.is_empty()
            && occupied.end <= rks.occupied_orbitals
            && !virtuals.is_empty()
            && virtuals.start >= rks.occupied_orbitals
            && virtuals.end <= rks.molecular_orbitals.ncols(),
        "invalid occupied or virtual range in the PBE correlation kernel"
    );
    let grid = rks
        .gradient_reference
        .pbe_correlation_grid(molecule, rks.basis_representation)?;
    ensure!(
        grid.len() == rks.grid_points,
        "correlation response grid differs from the SCF grid"
    );
    let integrator = PreparedGgaXcIntegrator::new(
        molecule,
        rks.basis_representation,
        grid,
        LibxcGga::new("gga_c_pbe")?,
        default_max_memory_mb(),
    )?;
    let c = rotated.unwrap_or(&rks.molecular_orbitals);
    ensure!(
        c.dim() == rks.molecular_orbitals.dim(),
        "incompatible cBSE orbital rotation"
    );
    let co = c.slice(s![.., occupied]);
    let cv = c.slice(s![.., virtuals]);
    let relaxed;
    let density = if rotated.is_some() {
        let all_occ = c.slice(s![.., ..rks.occupied_orbitals]);
        relaxed = 2.0 * all_occ.dot(&all_occ.t());
        &relaxed
    } else {
        &rks.density
    };
    let (singlet, triplet) = if need_triplet {
        let (s, t) = integrator.build_closed_shell_spin_ov_kernel_matrices(density, co, cv)?;
        (s, Some(t))
    } else {
        (
            integrator.build_closed_shell_ov_kernel_matrix(density, co, cv)?,
            None,
        )
    };
    ensure!(
        singlet
            .iter()
            .chain(triplet.iter().flatten())
            .all(|v| v.is_finite()),
        "nonfinite PBE correlation kernel in the occupied-virtual basis"
    );
    Ok((singlet, triplet))
}

/// A build without LibXC must never silently return an unaugmented spectrum.
#[cfg(not(feature = "libxc"))]
pub(crate) fn pbe_correlation(
    _: &Molecule,
    _: &RksResult,
    _: Option<&Array2<f64>>,
    _: Range<usize>,
    _: Range<usize>,
    _: bool,
) -> Result<(Array2<f64>, Option<Array2<f64>>)> {
    anyhow::bail!("the PBE correlation response requires Behemoth's libxc feature")
}
