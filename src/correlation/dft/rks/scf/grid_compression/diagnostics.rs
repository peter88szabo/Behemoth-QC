//! Ground-state benchmarks that distinguish energy agreement from
//! convergence of the electronic state. No force on a compressed rule is
//! assumed to be analytical. Its energies are differentiated independently.
use super::*;

/// A positive Treutler/Lebedev product grid for the matched-size control.
/// The default rounds to the nearest radial count for 26 angular points
/// and 8192 molecular points. The weight cutoff may remove additional nodes.
pub(super) fn ordinary_order(n: usize) -> Result<(usize, usize)> {
    if let Ok(spec) = std::env::var("BEHEMOTH_GRID_ORDINARY") {
        let (r, a) = spec.split_once(',').context("use radial,angular")?;
        let (r, a) = (r.parse()?, a.parse()?);
        ensure!(r > 0 && a > 0, "invalid ordinary grid");
        Ok((r, a))
    } else {
        Ok((((8192.0 / (26 * n) as f64).round() as usize).max(1), 26))
    }
}

/// Displace one Cartesian nuclear coordinate, in bohr, before basis
/// flattening or any grid setup. This allows independent central differences
/// that rebuild every grid and repeat every preliminary SCF at each geometry.
pub(super) fn displace(m: &mut Molecule) -> Result<()> {
    if let Ok(spec) = std::env::var("BEHEMOTH_GRID_DISPLACE") {
        let (j, h) = spec.split_once(',').context("use component,step_bohr")?;
        let (j, h) = (j.parse::<usize>()?, h.parse::<f64>()?);
        ensure!(
            j / 3 < m.atom.len() && h.is_finite() && h.abs() <= 0.1,
            "bad displacement"
        );
        m.atom[j / 3].coord[j % 3] += h;
        eprintln!("displacement coordinate={j} step_bohr={h:.15e}");
    }
    Ok(())
}

/// Ordinary moving-grid gradient and energy as independent references to
/// the energy-only comparison. Sign convention dE/dR in hartree/bohr.
/// An optional spin-summed initial density only seeds a fresh production
/// SCF. The derivative always uses that solver's converged parent orbitals.
pub(super) fn analytical(
    m: &mut Molecule,
    method: Method,
    grid: MolecularGridOptions,
    initial_density: Option<Mat>,
) -> Result<RksResult> {
    use crate::correlation::dft::rks::{
        restricted_kohn_sham_gga_gradient, restricted_kohn_sham_hybrid_gga_gradient,
        restricted_kohn_sham_mgga_gradient,
    };
    let opts = RksOptions {
        two_electron_mode: DftTwoElectronMode::Rijk(Default::default()),
        grid,
        grid_response: true,
        initial_density,
        max_memory_mb: MB,
        verbosity: 0,
        ..RksOptions::default()
    };
    let result = match method {
        Method::Pbe => restricted_kohn_sham_gga_gradient(m, &opts, Pbe, "PBE")?,
        Method::Pbe0 => restricted_kohn_sham_hybrid_gga_gradient(
            m,
            &opts,
            LibxcHybridGga::new("hyb_gga_xc_pbeh")?,
            "PBE0",
            0.25,
        )?,
        Method::Scan => restricted_kohn_sham_mgga_gradient(m, &opts, scan()?, "r2SCAN")?,
    };
    ensure!(
        result.rks.converged,
        "unconverged analytical force reference"
    );
    print_gradient(&result);
    Ok(result.rks)
}

pub(super) fn print_gradient(result: &crate::correlation::dft::rks::RksGradientResult) {
    eprintln!(
        "analytical energy={:.14} atoms={}",
        result.rks.total_energy,
        result.gradient.len()
    );
    for (i, [x, y, z]) in result.gradient.iter().enumerate() {
        eprintln!("gradient atom={i} x={x:.15e} y={y:.15e} z={z:.15e}");
    }
}

/// Evaluate the *actual* occupied-virtual block on the parent grid, not
/// only the XC difference. F and D refer to a common final determinant.
/// X orthonormalizes the AO basis. The commutator RMS uses the production
/// SCF convention X^T (F D S - S D F) X for the spin-summed density D.
/// Returns (occupied-virtual Frobenius norm, commutator RMS) in hartree.
pub(super) fn stationarity(
    sys: &System<'_>,
    s: &RestrictedScfResult<KohnShamBuild>,
    delta: Option<&Mat>,
) -> Result<(f64, f64)> {
    let mut f = s.final_build.effective_matrix.clone();
    if let Some(change) = delta {
        f += change;
    }
    let c = &s.molecular_orbitals;
    let ov = c
        .slice(s![.., ..sys.occ])
        .t()
        .dot(&f)
        .dot(&c.slice(s![.., sys.occ..]));
    let norm = ov.iter().map(|x| x * x).sum::<f64>().sqrt();
    let err = crate::numeric::linalg::orthonormal_commutator_error_array2(
        &LinAlg::new(Backend::Auto)?,
        &f,
        &s.density,
        &sys.overlap,
        &sys.orth,
    )?;
    let rms = (err.iter().map(|x| x * x).sum::<f64>() / err.len() as f64).sqrt();
    ensure!(
        norm.is_finite() && rms.is_finite(),
        "nonfinite orbital check"
    );
    eprintln!("orbital parent_ov_norm={norm:.10e} parent_rms={rms:.10e}");
    Ok((norm, rms))
}

/// Report the full electric dipole vector in debye, using analytic AO
/// dipole integrals and nuclear charges. This does not integrate a dipole
/// on the XC grid and cannot inherit an artificial origin error from it.
pub(super) fn dipole(m: &mut Molecule, d: &Mat) -> Result<()> {
    let spin = d * 0.5;
    let mu = crate::properties::dipolemoment::ab_initio_dipole_moment(
        m,
        RhfBasisRepresentation::Spherical,
        &spin,
        &spin,
    )?;
    let [x, y, z] = mu.mu_total_debye;
    ensure!(
        x.is_finite() && y.is_finite() && z.is_finite(),
        "nonfinite dipole"
    );
    eprintln!("dipole mu_x={x:.12e} mu_y={y:.12e} mu_z={z:.12e}");
    Ok(())
}
