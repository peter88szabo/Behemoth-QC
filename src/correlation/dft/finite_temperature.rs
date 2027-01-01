//! Canonical, fixed-magnetization molecular KS with Fermi occupations.
//!
//! This is occupation smearing with a ground-state XC approximation, not a
//! temperature-dependent XC functional. The stationary quantity is F=E-TS.
//! Its result type is deliberately separate from integer-occupation RksResult/
//! UksResult, so PT2, response and integer-occupation gradients cannot consume
//! an ensemble as if it were a single Slater determinant.
use anyhow::{ensure, Context, Result};
use ndarray::Array2;

use super::functionals::*;
use super::thermal_occupations::{self, ThermalOccupations};
use super::uks::scf::{build_uks_with_range_separation, SpinXcDriver};
use super::{
    DftTwoElectronMode, MolecularGrid, PreparedGgaXcIntegrator, PreparedMggaXcIntegrator,
    PreparedXcIntegrator, RksOptions, RksTimings,
};
use crate::lowdin_gendiag::{diag_in_orthonormal_basis_with_linalg, lowdin_orthogonalizer};
use crate::molecule::Molecule;
use crate::numeric::linalg::{orthonormal_commutator_error_array2, Backend, LinAlg};
use crate::numeric::memory::{packed_eri_bytes, MemoryBudget};
use crate::solver::diis::Diis;

/// Thermodynamic and orbital quantities for fixed integer N_alpha/N_beta.
/// Orbitals have fractional occupations; no determinant spin-square is given.
#[derive(Clone, Debug)]
pub struct FiniteTemperatureResult {
    pub temperature_kelvin: f64,
    pub internal_energy: f64,
    pub entropy_hartree_per_kelvin: f64,
    pub entropy_term: f64,
    pub free_energy: f64,
    pub occupations: [ThermalOccupations; 2],
    pub orbital_energies: [Vec<f64>; 2],
    pub molecular_orbitals: [Array2<f64>; 2],
    pub density: [Array2<f64>; 2],
    pub overlap: Array2<f64>,
    pub integrated_electrons: [f64; 2],
    pub iterations: usize,
    /// RMS difference D-Fermi(`F[D]`), not just the orbital commutator.
    pub occupation_residual: f64,
}

/// A density is C diag(f) C^T in a one-spin convention. Every orbital can
/// contribute; truncating to the integer occupied block would erase smearing.
fn density(c: &Array2<f64>, occupations: &[f64]) -> Array2<f64> {
    let weighted = Array2::from_shape_fn(c.dim(), |(i, p)| c[(i, p)] * occupations[p]);
    weighted.dot(&c.t())
}

/// Prepare the same polarized LibXC machinery as ordinary UKS, but always
/// contract the density matrix, including fractional tau for meta-GGAs.
fn integrator(m: &Molecule, o: &RksOptions, spec: &str) -> Result<(Box<dyn SpinXcDriver>, f64)> {
    super::hf_density::validate_functional(spec).context(
        "finite-temperature DFT requires a complete supported semilocal/global-hybrid recipe",
    )?;
    let grid = MolecularGrid::build(m, &o.grid)?;
    let memory = (o.max_memory_mb / 2).max(1);
    macro_rules! prepare {
        ($kind:ident,$f:expr,$fraction:expr) => {
            Ok((
                Box::new($kind::new(m, o.basis_representation, grid, $f, memory)?)
                    as Box<dyn SpinXcDriver>,
                $fraction,
            ))
        };
    }
    match libxc_semilocal_family(spec)? {
        LibxcSemilocalFamily::Lda => {
            prepare!(PreparedXcIntegrator, LibxcAssembledLda::parse(spec)?, 0.0)
        }
        LibxcSemilocalFamily::Gga => prepare!(
            PreparedGgaXcIntegrator,
            LibxcAssembledGga::parse(spec)?,
            0.0
        ),
        LibxcSemilocalFamily::Mgga => prepare!(
            PreparedMggaXcIntegrator,
            LibxcAssembledMgga::parse(spec)?,
            0.0
        ),
        LibxcSemilocalFamily::HybridGga => {
            let f = LibxcHybridGga::new(spec)?;
            let fraction = f.exact_exchange_fraction();
            prepare!(PreparedGgaXcIntegrator, f, fraction)
        }
        LibxcSemilocalFamily::HybridMgga => {
            let f = LibxcAssembledHybridMgga::parse(spec)?;
            let fraction = f.exact_exchange_fraction();
            prepare!(PreparedMggaXcIntegrator, f, fraction)
        }
    }
}

/// Converge fixed-spin thermal KS on a Gaussian molecular basis. The initial
/// implementation starts from a converged ordinary UKS reference and reuses
/// its full Hamiltonian/ERIs. This costs a zero-temperature SCF and therefore
/// does not yet rescue cases whose initial ordinary SCF cannot converge.
/// `restricted=true` enforces identical alpha/beta densities at every update.
/// Exact ERIs only; isolated molecule; no gradients/response/nonlocal recipes.
pub fn run(
    m: &mut Molecule,
    o: &RksOptions,
    spec: &str,
    temperature: f64,
    restricted: bool,
) -> Result<FiniteTemperatureResult> {
    ensure!(
        temperature.is_finite() && temperature > 0.0,
        "electronic temperature must be positive Kelvin"
    );
    run_with_potential(m, o, spec, temperature, restricted, None)
}

/// Shared fixed-spin solver for thermal KS and zero-temperature constrained
/// KS. An external spin-resolved multiplier operator enters the variational
/// Fock and convergence functional. Reported E/F exclude its fictitious
/// linear energy. No potential-dependent nuclear derivative is implied.
pub(crate) fn run_with_potential(
    m: &mut Molecule,
    o: &RksOptions,
    spec: &str,
    temperature: f64,
    restricted: bool,
    potential: Option<&[Array2<f64>; 2]>,
) -> Result<FiniteTemperatureResult> {
    ensure!(
        temperature.is_finite() && temperature >= 0.0,
        "invalid electronic temperature"
    );
    ensure!(
        !restricted || m.multi == 1,
        "restricted thermal KS requires equal spin populations"
    );
    ensure!(
        m.method.coulomb_embedding.is_none()
            && m.method.point_charge_embedding.is_none()
            && m.method.elec_field == [0.0; 3],
        "thermal KS currently requires no external field or embedding"
    );
    ensure!(
        matches!(o.two_electron_mode, DftTwoElectronMode::Exact),
        "thermal KS currently requires exact ERIs"
    );
    ensure!(
        o.nonlocal_correlation.is_none(),
        "thermal nonlocal correlation is not connected"
    );
    ensure!(
        !o.molecular_corrections.chg
            && o.molecular_corrections.d3.is_none()
            && o.molecular_corrections.d4.is_none()
            && o.molecular_corrections.gcp.is_none(),
        "thermal molecular corrections are not connected"
    );
    super::hf_density::validate_functional(spec)?;
    m.flatten_atom_orbital_info_for_hamiltonian();
    let bytes = packed_eri_bytes(m.ao_data_flat.len()).context("thermal ERI size overflow")?;
    ensure!(
        bytes < MemoryBudget::from_megabytes(o.max_memory_mb)?.max_bytes() / 2,
        "thermal packed ERIs exceed half the memory budget"
    );
    let mut initial = o.clone();
    initial.verbosity = 0;
    initial.use_open_shell_root_following = false;
    let reference = m.density_functional_unrestricted_libxc(&initial, spec)?;
    ensure!(
        reference.converged
            && reference.embedding.is_none()
            && reference.molecular_corrections.energy == 0.0,
        "thermal KS currently requires an isolated reference without molecular corrections"
    );
    let (xc, fraction) = integrator(m, o, spec)?;
    let eri = reference
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .context("missing thermal ERIs")?;
    let linalg = LinAlg::new(Backend::Auto)?;
    let x = lowdin_orthogonalizer(&reference.overlap, o.overlap_eigenvalue_floor)?;
    let metric_root = reference.overlap.dot(&x);
    let n = reference.overlap.nrows();
    if let Some(potential) = potential {
        ensure!(
            potential.iter().all(|v| v.dim() == (n, n)
                && v.iter().all(|x| x.is_finite())
                && (v - &v.t()).iter().all(|x| x.abs() < 1e-10)),
            "invalid constrained one-electron potential"
        );
        ensure!(
            !restricted
                || (&potential[0] - &potential[1])
                    .iter()
                    .all(|v| v.abs() < 1e-12),
            "restricted constraints require identical spin potentials"
        );
    }
    let numbers = [reference.alpha_electrons, reference.beta_electrons];
    let mut ds = [
        reference.alpha_density.clone(),
        reference.beta_density.clone(),
    ];
    if restricted {
        let half = (&ds[0] + &ds[1]) * 0.5;
        ds = [half.clone(), half];
    }
    let mut occupations: [ThermalOccupations; 2] = std::array::from_fn(|s| ThermalOccupations {
        occupations: (0..n)
            .map(|p| if p < numbers[s] { 1.0 } else { 0.0 })
            .collect(),
        chemical_potential: None,
        entropy_hartree_per_kelvin: 0.0,
    });
    let mut previous: Option<f64> = None;
    let mut diis = Diis::new(o.diis_subspace.max(2));
    let mut timings = RksTimings::default();
    for iteration in 1..=o.max_iterations {
        let b = build_uks_with_range_separation(
            m,
            &ds[0],
            &ds[1],
            &reference.core_hamiltonian,
            Some(super::direct_fock::ExactTwoElectron::Stored(eri)),
            None,
            xc.as_ref(),
            None,
            false,
            fraction,
            &mut timings,
            None,
            None,
        )?;
        let energy = b.electronic_energy + reference.nuclear_repulsion_energy;
        let entropy = occupations
            .iter()
            .map(|f| f.entropy_hartree_per_kelvin)
            .sum::<f64>();
        let multiplier_energy =
            potential.map_or(0.0, |v| (0..2).map(|s| (&ds[s] * &v[s]).sum()).sum::<f64>());
        let free = energy + multiplier_energy - temperature * entropy;
        let mut focks = [b.alpha_kohn_sham_matrix, b.beta_kohn_sham_matrix];
        if let Some(potential) = potential {
            for s in 0..2 {
                focks[s] += &potential[s];
            }
        }
        if restricted {
            let average = (&focks[0] + &focks[1]) * 0.5;
            focks = [average.clone(), average];
        }
        let errors = (0..2)
            .map(|s| {
                orthonormal_commutator_error_array2(
                    &linalg,
                    &focks[s],
                    &ds[s],
                    &reference.overlap,
                    &x,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let mut raw_energies = Vec::new();
        let mut raw_cs = Vec::new();
        let mut raw_occ = Vec::new();
        let mut raw_ds = Vec::new();
        for s in 0..2 {
            let (e, c) = diag_in_orthonormal_basis_with_linalg(&linalg, &focks[s], &x, 1)?;
            let e = e.to_vec();
            let f = ensemble_occupations(&e, numbers[s], temperature)?;
            raw_ds.push(density(&c, &f.occupations));
            raw_energies.push(e);
            raw_cs.push(c);
            raw_occ.push(f);
        }
        let residual = (raw_ds
            .iter()
            .zip(&ds)
            .map(|(a, b)| (a - b).iter().map(|v| v * v).sum::<f64>())
            .sum::<f64>()
            / (2 * n * n) as f64)
            .sqrt();
        let commutator =
            (errors.iter().flatten().map(|v| v * v).sum::<f64>() / (2 * n * n) as f64).sqrt();
        if o.verbosity > 0 {
            println!("Thermal KS {iteration:3}: E={energy:.12} F={free:.12} Eh, density residual={residual:.3e}");
        }
        if previous.is_some_and(|p| (free - p).abs() < o.energy_tolerance)
            && residual < o.density_tolerance
            && commutator < o.orbital_gradient_tolerance
        {
            // Return the occupied eigenstates of the physical KS Fock, then
            // reevaluate their energy so reported E/F/density are consistent.
            let ds: [Array2<f64>; 2] = raw_ds.try_into().unwrap();
            let occ: [ThermalOccupations; 2] = raw_occ.try_into().unwrap();
            let final_build = build_uks_with_range_separation(
                m,
                &ds[0],
                &ds[1],
                &reference.core_hamiltonian,
                Some(super::direct_fock::ExactTwoElectron::Stored(eri)),
                None,
                xc.as_ref(),
                None,
                false,
                fraction,
                &mut timings,
                None,
                None,
            )?;
            let internal = final_build.electronic_energy + reference.nuclear_repulsion_energy;
            let entropy = occ
                .iter()
                .map(|f| f.entropy_hartree_per_kelvin)
                .sum::<f64>();
            let result = FiniteTemperatureResult {
                temperature_kelvin: temperature,
                internal_energy: internal,
                entropy_hartree_per_kelvin: entropy,
                entropy_term: temperature * entropy,
                free_energy: internal - temperature * entropy,
                occupations: occ,
                orbital_energies: raw_energies.try_into().unwrap(),
                molecular_orbitals: raw_cs.try_into().unwrap(),
                density: ds,
                overlap: reference.overlap.clone(),
                iterations: iteration,
                occupation_residual: residual,
                integrated_electrons: [
                    final_build.integrated_alpha_electrons,
                    final_build.integrated_beta_electrons,
                ],
            };
            m.energy = result.free_energy;
            return Ok(result);
        }
        let fvec = focks.iter().flat_map(|f| f.iter().copied()).collect();
        // A commutator alone cannot see wrong diagonal occupations. Include
        // the Fermi fixed-point residual in the orthonormal AO metric, where
        // its norm is independent of basis scaling. Extrapolate Focks, never
        // mix densities: each trial still has known Fermi eigenvalues and an
        // exact ensemble entropy, avoiding entropy from a fictitious mixture.
        let mut diis_error: Vec<f64> = errors.into_iter().flatten().collect();
        for s in 0..2 {
            let thermal_error = metric_root.dot(&(&raw_ds[s] - &ds[s])).dot(&metric_root);
            diis_error.extend(thermal_error.iter().copied());
        }
        diis.push(fvec, diis_error);
        let extrapolated = if o.use_diis && iteration >= o.diis_start_iteration {
            // Scaling the Gram block preserves Pulay coefficients while
            // avoiding an absolute pivot cutoff at tight thermal residuals.
            diis.extrapolate_conditioned(0.0, 0.0, true)
        } else {
            None
        };
        for s in 0..2 {
            if let Some(ref values) = extrapolated {
                focks[s] =
                    Array2::from_shape_vec((n, n), values[s * n * n..(s + 1) * n * n].to_vec())?;
            }
            let (e, c) = diag_in_orthonormal_basis_with_linalg(&linalg, &focks[s], &x, 1)?;
            occupations[s] = ensemble_occupations(&e.to_vec(), numbers[s], temperature)?;
            ds[s] = density(&c, &occupations[s].occupations);
        }
        previous = Some(free);
    }
    anyhow::bail!(
        "thermal KS did not converge in {} iterations",
        o.max_iterations
    )
}

/// The zero-temperature internal branch fills the lowest eigenvalues of the
/// constrained Fock. Public thermal KS still requires T>0. Degenerate levels
/// are not assigned an artificial thermal entropy in this determinant branch.
fn ensemble_occupations(
    energies: &[f64],
    electrons: usize,
    temperature: f64,
) -> Result<ThermalOccupations> {
    if temperature > 0.0 {
        return thermal_occupations::solve(energies, electrons, temperature);
    }
    ensure!(
        electrons <= energies.len(),
        "occupation exceeds orbital capacity"
    );
    Ok(ThermalOccupations {
        occupations: (0..energies.len())
            .map(|p| if p < electrons { 1.0 } else { 0.0 })
            .collect(),
        chemical_potential: None,
        entropy_hartree_per_kelvin: 0.0,
    })
}
