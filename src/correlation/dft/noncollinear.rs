//! Noncollinear local-density energies with a scalar one-electron operator.
use super::functionals::{libxc_semilocal_family, LibxcAssembledLda, LibxcSemilocalFamily};
use super::{DftTwoElectronMode, MolecularGrid, PreparedXcIntegrator, RksOptions};
use crate::hamiltonian::hartree_fock::{generalized_scf, GeneralizedHfResult, RhfOptions};
use crate::molecule::Molecule;
use anyhow::{ensure, Result};

/// Spin components use the same ordering as the generalized HF solution.
pub type NoncollinearLdaResult = GeneralizedHfResult;

/// Compute E = Tr(P h) + E_H[n] + E_LDA[n,|m|] + E_nuc.
/// This method fixes the total electron number. It does not constrain S_z.
/// Use a pure local LibXC functional and conventional Coulomb integrals.
pub fn noncollinear_lda_energy(
    m: &mut Molecule,
    o: &RksOptions,
    spec: &str,
) -> Result<NoncollinearLdaResult> {
    o.validate()?;
    ensure!(
        o.range_cholesky_threshold.is_none(),
        "spinor Cholesky is not connected"
    );
    ensure!(
        matches!(libxc_semilocal_family(spec)?, LibxcSemilocalFamily::Lda),
        "spinor KS currently supports pure noncollinear LDA only"
    );
    ensure!(
        matches!(o.two_electron_mode, DftTwoElectronMode::Exact),
        "spinor KS requires exact ERIs"
    );
    ensure!(
        o.nonlocal_correlation.is_none()
            && !o.molecular_corrections.chg
            && o.molecular_corrections.d3.is_none()
            && o.molecular_corrections.d4.is_none()
            && o.molecular_corrections.gcp.is_none(),
        "spinor KS nonlocal/composite molecular corrections are not connected"
    );
    ensure!(
        o.max_memory_mb >= 32,
        "spinor KS needs at least 32 MiB for bounded grid/matrix storage"
    );
    m.flatten_atom_orbital_info_for_hamiltonian();
    let grid = MolecularGrid::build(m, &o.grid)?;
    // One eighth for the scalar AO cache leaves room for four density and
    // potential blocks; half is reserved for the retained-ERI spinor solver.
    let xc = PreparedXcIntegrator::new(
        m,
        o.basis_representation,
        grid,
        LibxcAssembledLda::parse(spec)?,
        o.max_memory_mb / 8,
    )?;
    let options = RhfOptions {
        max_memory_mb: o.max_memory_mb / 2,
        basis_representation: o.basis_representation,
        eri_algorithm: o.eri_algorithm,
        eri_screening_tolerance: o.eri_screening_tolerance,
        eri_shell_screening: o.eri_shell_screening,
        max_iterations: o.max_iterations,
        energy_tolerance: o.energy_tolerance,
        density_tolerance: o.orbital_gradient_tolerance.min(o.density_tolerance),
        overlap_eigenvalue_floor: o.overlap_eigenvalue_floor,
        diis_subspace: o.diis_subspace,
        verbosity: o.verbosity,
        ..Default::default()
    };
    let integrate = |p: &ndarray::Array2<crate::numeric::complex_linalg::Complex>| {
        super::noncollinear_lda::integrate(&xc, p)
    };
    let result = generalized_scf(m, &options, Some(&integrate))?;
    m.energy = result.total_energy;
    Ok(result)
}
