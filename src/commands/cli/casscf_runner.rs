//! Runs CASSCF on a converged RHF or ROHF reference, from the input-file settings.

use anyhow::{ensure, Result};

use behemoth::correlation::casci::AbInitioCasciActiveSpace;
use behemoth::correlation::casscf::{restricted_casscf, CasscfOptions, CiBasis, SpinPenalty};
use behemoth::correlation::xtb_correlation_methods::casci::CasciOptions;
use behemoth::hamiltonian::hartree_fock::{build_packed_eris_for_reference, RhfOptions, RhfResult, RohfResult};
use behemoth::molecule::Molecule;
use behemoth::numeric::linalg::{Backend, LinAlg};

use super::casscf::{
    CasscfInitialGuess, CASSCF_ORBITAL_SUFFIX, MP2_NATURAL_ORBITAL_SUFFIX, PCCD_ORBITAL_SUFFIX, UHF_NATURAL_ORBITAL_SUFFIX,
    UMP2_NATURAL_ORBITAL_SUFFIX,
};
use super::Cli;

/// `<input stem>.<suffix>` in the working directory, next to the Molden files;
/// the xyz name stands in when there is no input file.
use super::output_files::orbital_file_path;

/// Occupations of the orbitals around the frontier, one-based, as ORCA prints
/// them, so the active space can be judged before CASSCF starts.
fn print_frontier_occupations(occupations: &[f64], occupied: usize, options: &CasscfOptions) {
    let active = &options.active_space.active_orbitals;
    let low = active.iter().min().copied().unwrap_or(occupied).saturating_sub(3);
    let high = (active.iter().max().copied().unwrap_or(occupied) + 4).min(occupations.len());
    println!("  natural-orbital occupations (one-based MO, * = active):");
    for p in low..high {
        let mark = if active.contains(&p) { "*" } else { " " };
        println!("    {:4}{mark} {:10.6}", p + 1, occupations[p]);
    }
}

/// `initguess = MP2-natorb`: natural orbitals of the unrelaxed MP2 density,
/// saved to `path` for a later `read_from_file`.
fn mp2_natural_orbital_start(
    reference: &RhfResult,
    eris: Option<&behemoth::molecule_integrals::PackedAoEri>,
    factors: Option<&behemoth::integrals::cholesky_eri::CholeskyFactors>,
    options: &CasscfOptions,
    path: &std::path::Path,
) -> Result<RhfResult> {
    use behemoth::correlation::mp2::natural_orbitals::{
        closed_shell_mp2_natural_orbitals, closed_shell_mp2_natural_orbitals_from_factors,
    };
    use behemoth::reference::orbital_file::{write_orbital_file, OrbitalFile};
    println!();
    println!("CASSCF initial guess: natural orbitals of the unrelaxed MP2 density (all electrons)");
    let natural = match (factors, eris) {
        (Some(factors), _) => closed_shell_mp2_natural_orbitals_from_factors(reference, factors)?,
        (None, Some(eris)) => closed_shell_mp2_natural_orbitals(reference, eris, options.max_memory_mb)?,
        (None, None) => anyhow::bail!("no integrals for the MP2 natural orbitals"),
    };
    println!("  MP2 correlation energy    {:20.10} Eh", natural.correlation_energy);
    print_frontier_occupations(natural.occupations.as_slice().unwrap_or(&[]), reference.occupied_orbitals, options);
    write_orbital_file(
        path,
        &OrbitalFile {
            label: "MP2 natural orbitals (unrelaxed density, all electrons)".to_string(),
            casscf: None,
            basis_representation: format!("{:?}", reference.basis_representation),
            nuclear_repulsion: reference.nuclear_repulsion_energy,
            energies: ndarray::Array1::from(natural.orbital_energies.clone()),
            occupations: natural.occupations.clone(),
            coefficients: natural.coefficients.clone(),
        },
    )?;
    println!("  wrote MP2 natural orbitals: {}", path.display());
    println!(
        "  timings/s: transform {:.3}  density + diagonalisation {:.3}  wall {:.3}",
        natural.transform_seconds, natural.density_seconds, natural.wall_seconds
    );
    behemoth::correlation::casscf::initial_guess::reference_with_orbitals(reference, natural.coefficients, natural.orbital_energies)
}

/// `initguess = UHF-natorb | UMP2-natorb`: natural orbitals of the UHF or the
/// unrelaxed UMP2 spin-summed density -- one set of spatial orbitals from an
/// unrestricted calculation, the open-shell counterpart of `MP2-natorb`.
/// UHF runs here on the same molecule and basis; UMP2 uses `factors` (the
/// CASSCF's) or decomposes the four-index integrals to 1e-8.
#[allow(clippy::too_many_arguments)]
fn unrestricted_natural_orbital_start(
    molecule: &mut Molecule,
    reference_options: &RhfOptions,
    reference: &RhfResult,
    eris: Option<&behemoth::molecule_integrals::PackedAoEri>,
    factors: Option<&behemoth::integrals::cholesky_eri::CholeskyFactors>,
    options: &CasscfOptions,
    with_mp2: bool,
    path: &std::path::Path,
) -> Result<RhfResult> {
    use behemoth::correlation::mp2::unrestricted_natural_orbitals::{uhf_natural_orbitals, ump2_natural_orbitals_from_factors};
    use behemoth::reference::orbital_file::{write_orbital_file, OrbitalFile};
    let label = if with_mp2 { "unrelaxed UMP2" } else { "UHF" };
    println!();
    println!("CASSCF initial guess: natural orbitals of the {label} spin-summed density (all electrons)");
    let mut uhf_options = reference_options.clone();
    uhf_options.verbosity = 0;
    let uhf = behemoth::hamiltonian::hartree_fock::unrestricted_hartree_fock(molecule, &uhf_options)?;
    println!("  UHF energy                {:20.10} Eh   converged {}", uhf.total_energy, uhf.converged);
    let natural = if with_mp2 {
        let decomposed;
        let factors = match factors {
            Some(factors) => factors,
            None => {
                let eris = eris.ok_or_else(|| anyhow::anyhow!("no integrals for the UMP2 natural orbitals"))?;
                decomposed = behemoth::integrals::cholesky_eri::two_step::cholesky_two_step(eris, 1.0e-8)?;
                &decomposed
            }
        };
        let natural = ump2_natural_orbitals_from_factors(&uhf, factors)?;
        println!("  UMP2 correlation energy   {:20.10} Eh", natural.correlation_energy);
        natural
    } else {
        uhf_natural_orbitals(&uhf)?
    };
    print_frontier_occupations(natural.occupations.as_slice().unwrap_or(&[]), reference.occupied_orbitals, options);
    write_orbital_file(
        path,
        &OrbitalFile {
            label: format!("{label} natural orbitals (spin-summed density, all electrons)"),
            casscf: None,
            basis_representation: format!("{:?}", reference.basis_representation),
            nuclear_repulsion: reference.nuclear_repulsion_energy,
            energies: ndarray::Array1::from(natural.orbital_energies.clone()),
            occupations: natural.occupations.clone(),
            coefficients: natural.coefficients.clone(),
        },
    )?;
    println!("  wrote {label} natural orbitals: {}", path.display());
    println!(
        "  timings/s: transform {:.3}  density + diagonalisation {:.3}  wall {:.3}",
        natural.transform_seconds, natural.density_seconds, natural.wall_seconds
    );
    behemoth::correlation::casscf::initial_guess::reference_with_orbitals(reference, natural.coefficients, natural.orbital_energies)
}

/// `initguess = read_from_file`: orbitals from an orbital file, checked
/// against this basis.
fn start_from_file(
    reference: &RhfResult,
    path: &std::path::Path,
) -> Result<(RhfResult, Option<behemoth::reference::orbital_file::CasscfWavefunction>)> {
    use behemoth::correlation::casscf::initial_guess::{orbitals_from_file, reference_with_orbitals};
    use behemoth::reference::orbital_file::read_orbital_file;
    let orbitals = read_orbital_file(path).map_err(|error| {
        error.context("`initguess = read_from_file`: set `initguess_file`, or run once with `initguess = MP2-natorb`")
    })?;
    println!();
    println!("CASSCF initial guess: {} from {}", orbitals.label, path.display());
    if (orbitals.nuclear_repulsion - reference.nuclear_repulsion_energy).abs() > 1.0e-6 {
        println!(
            "  note: the file was written at another geometry (nuclear repulsion {:.8} vs {:.8} Eh)",
            orbitals.nuclear_repulsion, reference.nuclear_repulsion_energy
        );
    }
    let (coefficients, deviation) = orbitals_from_file(reference, &orbitals)?;
    println!("  max |C^T S C - 1| = {deviation:.2e}{}", if deviation > 1.0e-8 { " (re-orthonormalised)" } else { "" });
    if let Some(wavefunction) = &orbitals.casscf {
        let roots: usize = wavefunction.blocks.iter().map(|b| b.vectors.ncols()).sum();
        println!(
            "  the file holds a CASSCF wavefunction: active MOs {} (one-based), {} CI block(s), {roots} root(s)",
            super::casscf_report::ranges(&wavefunction.active),
            wavefunction.blocks.len()
        );
    }
    Ok((reference_with_orbitals(reference, coefficients, orbitals.energies.to_vec())?, orbitals.casscf))
}

/// The converged orbitals (canonical inactive and virtual, natural active) in
/// `path`, so a later run can start from them.
fn save_casscf_orbitals(
    reference: &RhfResult,
    result: &behemoth::correlation::casscf::CasscfResult,
    options: &CasscfOptions,
    path: &std::path::Path,
) -> Result<()> {
    use behemoth::reference::orbital_file::{write_orbital_file, CasscfWavefunction, CiBlock, OrbitalFile};
    let multiplicity = |spin_squared: f64| (1.0 + 4.0 * spin_squared.max(0.0)).sqrt().round() as usize;
    let blocks = if result.ci_blocks.is_empty() {
        let n_states = result.state_energies.len();
        let first = result.determinants.first();
        vec![CiBlock {
            multiplicity: multiplicity(result.state_spin_squared.first().copied().unwrap_or(0.0)),
            n_alpha: first.map_or(0, |d| d.alpha_bits.count_ones() as usize),
            n_beta: first.map_or(0, |d| d.beta_bits.count_ones() as usize),
            energies: result.state_energies.clone(),
            spin_squared: result.state_spin_squared.clone(),
            weights: options.state_weights.clone(),
            determinants: result.determinants.iter().map(|d| (d.alpha_bits, d.beta_bits)).collect(),
            vectors: result.ci_vectors.slice(ndarray::s![.., 0..n_states.min(result.ci_vectors.ncols())]).to_owned(),
        }]
    } else {
        result
            .ci_blocks
            .iter()
            .zip(&options.spin_blocks)
            .map(|(block, setting)| {
                let first = block.determinants.first();
                let n_roots = block.energies.len().min(block.vectors.ncols());
                CiBlock {
                    multiplicity: block.multiplicity,
                    n_alpha: first.map_or(0, |d| d.alpha_bits.count_ones() as usize),
                    n_beta: first.map_or(0, |d| d.beta_bits.count_ones() as usize),
                    energies: block.energies[..n_roots].to_vec(),
                    spin_squared: block.spin_squared.iter().take(n_roots).copied().collect(),
                    weights: setting.weights.iter().take(n_roots).copied().collect(),
                    determinants: block.determinants.iter().map(|d| (d.alpha_bits, d.beta_bits)).collect(),
                    vectors: block.vectors.slice(ndarray::s![.., 0..n_roots]).to_owned(),
                }
            })
            .collect()
    };
    let wavefunction = CasscfWavefunction {
        inactive: result.inactive_orbitals.clone(),
        active: result.active_orbitals.clone(),
        blocks,
    };
    let n_mo = result.molecular_orbitals.ncols();
    let mut occupations = ndarray::Array1::<f64>::zeros(n_mo);
    for &i in &result.inactive_orbitals {
        occupations[i] = 2.0;
    }
    for (local, &u) in result.active_orbitals.iter().enumerate() {
        occupations[u] = result.rdms.one_particle[(local, local)];
    }
    let energies = if result.orbital_energies.len() == n_mo {
        ndarray::Array1::from(result.orbital_energies.clone())
    } else {
        ndarray::Array1::zeros(n_mo)
    };
    write_orbital_file(
        path,
        &OrbitalFile {
            label: "CASSCF wavefunction (canonical inactive/virtual, natural active orbitals; CI vectors)".to_string(),
            casscf: Some(wavefunction),
            basis_representation: format!("{:?}", reference.basis_representation),
            nuclear_repulsion: reference.nuclear_repulsion_energy,
            energies,
            occupations,
            coefficients: result.molecular_orbitals.clone(),
        },
    )?;
    println!(
        "  wrote CASSCF wavefunction (orbitals, CAS, CI vectors) for initguess = read_from_file: {}",
        path.display()
    );
    Ok(())
}

/// The active orbitals: the explicit list, or `orbitals` MOs centred on the
/// frontier with `electrons / 2` of them doubly occupied in the reference.
/// For an open-shell reference (`open_shell` = total `(n_alpha, n_beta)`) the
/// window starts after `(N - electrons) / 2` doubly occupied orbitals and must
/// hold every singly occupied one.
fn active_space(cli: &Cli, n_mo: usize, occupied: usize, open_shell: Option<(usize, usize)>) -> Result<AbInitioCasciActiveSpace> {
    let settings = &cli.casscf;
    let with_occupations = |space: AbInitioCasciActiveSpace| match open_shell {
        Some((n_alpha, n_beta)) => space.with_open_shell_occupations(n_alpha, n_beta),
        None => space,
    };
    if !settings.active_orbitals.is_empty() {
        ensure!(
            settings.active_orbitals.iter().all(|&p| p < n_mo),
            "`active_space` lists MO {} but there are {n_mo}",
            settings.active_orbitals.iter().max().map_or(0, |p| p + 1)
        );
        return Ok(with_occupations(AbInitioCasciActiveSpace::new(settings.active_orbitals.clone())));
    }
    let electrons = settings.electrons.expect("validated");
    let orbitals = settings.orbitals.expect("validated");
    if let Some((n_alpha, n_beta)) = open_shell {
        let total = n_alpha + n_beta;
        ensure!(
            electrons <= total && (total - electrons) % 2 == 0,
            "CAS({electrons},{orbitals}) leaves an odd number of the {total} electrons outside the active space"
        );
        let first = (total - electrons) / 2;
        ensure!(first <= n_beta, "CAS({electrons},{orbitals}) needs more doubly occupied orbitals than ROHF has");
        ensure!(
            first + orbitals >= n_alpha,
            "CAS({electrons},{orbitals}) leaves singly occupied ROHF orbitals outside the active space"
        );
        ensure!(first + orbitals <= n_mo, "CAS({electrons},{orbitals}) runs past the last MO");
        return Ok(with_occupations(AbInitioCasciActiveSpace::new((first..first + orbitals).collect())));
    }
    ensure!(electrons % 2 == 0, "a closed-shell CAS needs an even electron count, got {electrons}");
    let active_occupied = electrons / 2;
    ensure!(active_occupied <= occupied, "CAS({electrons},{orbitals}) needs more occupied orbitals than RHF has");
    ensure!(active_occupied <= orbitals, "CAS({electrons},{orbitals}) has more electron pairs than orbitals");
    let first = occupied - active_occupied;
    ensure!(first + orbitals <= n_mo, "CAS({electrons},{orbitals}) runs past the last MO");
    Ok(AbInitioCasciActiveSpace::new((first..first + orbitals).collect()))
}

/// OO-pCCD orbital-gradient threshold for the selection. The orbitals only
/// start a CASSCF that re-optimises them, and the occupations the selection
/// reads are settled long before 1e-6 (pCCD's own default): on dHPALD/cc-pVDZ
/// the diagonal Newton step needs ~75 iterations to 1e-4 and ~170 to 1e-6.
const AUTO_PCCD_GRADIENT: f64 = 1.0e-4;
/// CSF count above which `CASSCF[auto]` refuses the space it selected.
const MAX_AUTO_CSFS: u128 = 50_000_000;

/// `method = HF CASSCF[auto]`: OO-pCCD on the CASSCF's own integrals (PyBEST's
/// optimiser, chemical frozen core), the active space selected from its
/// response occupations, partners and entanglement
/// ([`behemoth::correlation::pccd::select_active_space`]), and the OO-pCCD
/// orbitals reordered (inactive, active, external) as the start, saved to
/// `path` for a later `initguess = read_from_file`.
fn pccd_active_space_start(
    molecule: &Molecule,
    cli: &Cli,
    reference: &RhfResult,
    eris: Option<&behemoth::molecule_integrals::PackedAoEri>,
    factors: Option<&behemoth::integrals::cholesky_eri::CholeskyFactors>,
    options: &mut CasscfOptions,
    path: &std::path::Path,
) -> Result<(RhfResult, behemoth::correlation::pccd::SelectedActiveSpace)> {
    use behemoth::correlation::pccd::{
        closed_shell_oo_pccd_on_eris, closed_shell_oo_pccd_on_factors, print_active_space_selection, select_active_space,
        threshold_sensitivity, PccdOptions,
    };
    use behemoth::reference::orbital_file::{write_orbital_file, OrbitalFile};
    let frozen = cli.pccd.frozen_core.frozen_occupied(molecule, reference.occupied_orbitals)?;
    let pccd_options = PccdOptions {
        frozen_occupied_orbitals: frozen,
        orbital_threshold: AUTO_PCCD_GRADIENT,
        verbosity: 1,
        max_memory_mb: cli.max_memory_mb.unwrap_or_else(|| PccdOptions::default().max_memory_mb),
        ..PccdOptions::default()
    };
    println!();
    println!(
        "CASSCF[auto]: orbital-optimised pCCD to choose the active space ({frozen} frozen core orbitals; {}; max|g| < {AUTO_PCCD_GRADIENT:.0e})",
        if factors.is_some() { "on the CASSCF factors" } else { "exact integrals" }
    );
    let pccd = match (factors, eris) {
        (Some(factors), _) => closed_shell_oo_pccd_on_factors(reference, factors, &pccd_options)?,
        (None, Some(eris)) => closed_shell_oo_pccd_on_eris(reference, eris, &pccd_options)?,
        (None, None) => anyhow::bail!("no two-electron integrals for the OO-pCCD active-space selection"),
    };
    let entanglement = pccd.orbital_entanglement();
    let selection_options = &cli.casscf.auto_selection;
    let selection = select_active_space(&pccd, &entanglement, selection_options)?;
    let sensitivity = threshold_sensitivity(&pccd, &entanglement, selection_options, &[0.01, 0.02, 0.05]);
    print_active_space_selection(&pccd, &entanglement, selection_options, &selection, &sensitivity);
    let csfs = behemoth::correlation::casscf::csf_basis::weyl_dimension(selection.active.len(), selection.electrons, 0);
    ensure!(
        csfs <= MAX_AUTO_CSFS,
        "the selected CASSCF[{}e,{}o] has {csfs} singlet CSFs, beyond a conventional CASSCF: raise @casscf auto_threshold, \
         lower @casscf auto_partners, or give CASSCF[ne,mo] from the table above",
        selection.electrons,
        selection.active.len()
    );

    let order: Vec<usize> = selection
        .inactive
        .iter()
        .copied()
        .chain(selection.active.iter().map(|&(p, _)| p))
        .chain(selection.external.iter().copied())
        .collect();
    let occupations_all = pccd.response_occupations();
    let energies: Vec<f64> = (0..order.len())
        .map(|p| {
            let column = selection.orbitals.column(p);
            column.dot(&reference.fock.dot(&column))
        })
        .collect();
    write_orbital_file(
        path,
        &OrbitalFile {
            label: format!(
                "OO-pCCD orbitals ordered (inactive, active, external) for CASSCF[{}e,{}o]",
                selection.electrons,
                selection.active.len()
            ),
            casscf: None,
            basis_representation: format!("{:?}", reference.basis_representation),
            nuclear_repulsion: reference.nuclear_repulsion_energy,
            energies: ndarray::Array1::from(energies.clone()),
            occupations: order.iter().map(|&p| occupations_all[p]).collect(),
            coefficients: selection.orbitals.clone(),
        },
    )?;
    println!(
        "  wrote the OO-pCCD start orbitals: {} (active MOs {}-{} there; reuse with initguess = read_from_file and CASSCF[{}e,{}o])",
        path.display(),
        selection.inactive.len() + 1,
        selection.inactive.len() + selection.active.len(),
        selection.electrons,
        selection.active.len()
    );
    options.active_space = AbInitioCasciActiveSpace::new(selection.active_columns().collect());
    let start = behemoth::correlation::casscf::initial_guess::reference_with_orbitals(reference, selection.orbitals.clone(), energies)?;
    Ok((start, selection))
}

/// `(electrons, orbitals)` of a CASSCF with a given active space: the
/// bracket, or for an explicit `active_space` list the electrons its occupied
/// orbitals carry in the reference (as the CI resolves them), checked against
/// a bracket given as well. `None` for `CASSCF[auto]`, decided later.
fn requested_size(cli: &Cli, occupied: usize, open_shell: Option<(usize, usize)>) -> Result<Option<(usize, usize)>> {
    let settings = &cli.casscf;
    if settings.auto_active_space {
        return Ok(None);
    }
    if settings.active_orbitals.is_empty() {
        return Ok(Some((settings.electrons.expect("validated"), settings.orbitals.expect("validated"))));
    }
    let list = &settings.active_orbitals;
    let electrons = match open_shell {
        None => 2 * list.iter().filter(|&&p| p < occupied).count(),
        Some((n_alpha, n_beta)) => list.iter().filter(|&&p| p < n_alpha).count() + list.iter().filter(|&&p| p < n_beta).count(),
    };
    if let Some(given) = settings.electrons {
        ensure!(
            given == electrons,
            "CASSCF[{given}e,..] but the active_space list holds {electrons} electrons: its orbitals below the \
             reference's {occupied} occupied ones are {} (one-based); drop the bracket (method = HF CASSCF) or fix the list",
            list.iter().filter(|&&p| p < occupied).map(|p| (p + 1).to_string()).collect::<Vec<_>>().join(",")
        );
    }
    Ok(Some((electrons, list.len())))
}

pub(crate) fn run_rhf(
    molecule: &mut Molecule,
    cli: &Cli,
    reference_options: &RhfOptions,
    reference: &RhfResult,
) -> Result<()> {
    run_on_reference(molecule, cli, reference_options, reference, None)
}

/// CASSCF on an ROHF reference: one set of spatial orbitals for both spins,
/// canonical within the closed, open and virtual blocks
/// ([`behemoth::correlation::casscf::open_shell::reference_from_rohf`]).
pub(crate) fn run_rohf(
    molecule: &mut Molecule,
    cli: &Cli,
    reference_options: &RhfOptions,
    reference: &RohfResult,
) -> Result<()> {
    if !cli.casscf.enabled {
        return Ok(());
    }
    let view = behemoth::correlation::casscf::open_shell::reference_from_rohf(molecule, reference, None)?;
    run_on_reference(
        molecule,
        cli,
        reference_options,
        &view,
        Some((reference.alpha_electrons, reference.beta_electrons)),
    )
}

/// With no explicit `active_orbitals`, a CASSCF started from a CASSCF
/// wavefunction file keeps that file's CAS -- the orbitals it chose, wherever
/// they sit -- when the CAS size and the inactive count match; otherwise the
/// frontier window stands and the reason is printed.
fn adopt_file_active_space(
    cli: &Cli,
    options: &mut CasscfOptions,
    wavefunction: &behemoth::reference::orbital_file::CasscfWavefunction,
    n_mo: usize,
    occupied: usize,
    open_shell: Option<(usize, usize)>,
) {
    let settings = &cli.casscf;
    if !settings.active_orbitals.is_empty() {
        println!("  the explicit active_orbitals list is used, not the file's CAS");
        return;
    }
    let electrons = settings.electrons.unwrap_or(0);
    let orbitals = settings.orbitals.unwrap_or(0);
    let total = open_shell.map_or(2 * occupied, |(a, b)| a + b);
    let inactive = total.saturating_sub(electrons) / 2;
    let fits = wavefunction.active.len() == orbitals
        && wavefunction.inactive.len() == inactive
        && wavefunction.active.iter().chain(&wavefunction.inactive).all(|&p| p < n_mo);
    if !fits {
        println!(
            "  the file's CAS ({} inactive, {} active) does not fit CAS({electrons},{orbitals}) here ({inactive} inactive); \
             the frontier window is used",
            wavefunction.inactive.len(),
            wavefunction.active.len()
        );
        return;
    }
    let space = behemoth::correlation::casci::AbInitioCasciActiveSpace::new(wavefunction.active.clone());
    options.active_space = match open_shell {
        Some((n_alpha, n_beta)) => space.with_open_shell_occupations(n_alpha, n_beta),
        None => space,
    };
    println!(
        "  active space taken from the file: MOs {} (one-based); the CI is re-solved at these orbitals",
        super::casscf_report::ranges(&wavefunction.active)
    );
}

/// One line per spin block: the CI dimension in CSFs and in determinants,
/// whichever basis is used, so the saving (or its absence) is visible.
fn print_ci_dimensions(electrons: Option<usize>, options: &CasscfOptions, open_shell: Option<(usize, usize)>) {
    use behemoth::correlation::casscf::csf_basis::weyl_dimension;
    let n = options.active_space.active_orbitals.len();
    let Some(electrons) = electrons else { return };
    let unpaired = open_shell.map_or(0, |(a, b)| a - b);
    let multiplicities: Vec<usize> = if options.spin_blocks.is_empty() {
        vec![unpaired + 1]
    } else {
        options.spin_blocks.iter().map(|b| b.multiplicity).collect()
    };
    let binomial = |n: usize, r: usize| -> u128 {
        if r > n {
            return 0;
        }
        (0..r).fold(1_u128, |acc, i| acc * (n - i) as u128 / (i + 1) as u128)
    };
    for multiplicity in multiplicities {
        let twice_spin = multiplicity - 1;
        if twice_spin > electrons {
            continue;
        }
        // the determinant CI runs in the M_s = S sector (M_s of the reference
        // for one block)
        let (n_alpha, n_beta) = match options.active_space.spin_sector {
            Some(sector) if options.spin_blocks.is_empty() => sector,
            _ => ((electrons + twice_spin) / 2, (electrons - twice_spin) / 2),
        };
        let determinants = binomial(n, n_alpha) * binomial(n, n_beta);
        let csfs = weyl_dimension(n, electrons, twice_spin);
        println!(
            "  CI space (multiplicity {multiplicity}): {csfs} CSFs, {determinants} determinants (M_s = {:.1}); solved in {}",
            (n_alpha as f64 - n_beta as f64) / 2.0,
            match options.ci_basis {
                CiBasis::Csf => "CSFs (the default; @casscf ci_basis = determinants for the earlier CI)",
                CiBasis::Determinants => "determinants (@casscf ci_basis = csf, the default, for the spin-adapted CI)",
            }
        );
    }
}

fn run_on_reference(
    molecule: &mut Molecule,
    cli: &Cli,
    reference_options: &RhfOptions,
    reference: &RhfResult,
    open_shell: Option<(usize, usize)>,
) -> Result<()> {
    let settings = &cli.casscf;
    if !settings.enabled {
        return Ok(());
    }
    let n_mo = reference.molecular_orbitals.ncols();
    let size = requested_size(cli, reference.occupied_orbitals, open_shell)?;
    let frozen_core = settings
        .frozen_core
        .frozen_occupied(molecule, reference.occupied_orbitals)?;
    let mut options = CasscfOptions {
        // CASSCF[auto]: set once OO-pCCD has chosen it, below.
        active_space: if settings.auto_active_space {
            AbInitioCasciActiveSpace::new(Vec::new())
        } else {
            active_space(cli, n_mo, reference.occupied_orbitals, open_shell)?
        },
        ci: CasciOptions {
            build_dense_hamiltonian: false,
            ..CasciOptions::default()
        },
        orbital_solver: settings.orbital_solver,
        frozen_core,
        // In CSFs the CI holds only the requested spin: no shift to apply.
        spin_penalty: match settings.ci_basis {
            CiBasis::Csf => None,
            CiBasis::Determinants => settings.spin_shift.map(|shift| SpinPenalty { shift, target_spin: None }),
        },
        ci_basis: settings.ci_basis,
        ci_pspace: settings.ci_pspace,
        ci_root_check: settings.root_check,
        ci_pspace_preconditioner: settings.pspace_preconditioner,
        state_weights: settings.weights.clone(),
        stability: settings.stability,
        analytic_relaxed_hessian: settings.analytic_stability_products,
        stability_algorithm: settings.stability_algorithm,
        root_tracking: settings.root_tracking,
        spin_blocks: settings.spin_blocks()?,
        max_iterations: settings.max_iterations,
        gradient_threshold: settings.gradient_threshold,
        energy_threshold: settings.energy_threshold,
        hessian_product: settings.hessian_product,
        verbosity: settings.verbosity,
        ..CasscfOptions::default()
    };
    // The input file's `memory` is the calculation's limit, CASSCF included.
    if let Some(memory) = cli.max_memory_mb {
        options.max_memory_mb = memory;
    }
    if let Some(radius) = settings.trust_radius {
        options.trust_radius = radius;
    }
    println!();
    println!(
        "CASSCF{} on the {} reference: solver {:?}, frozen core {}, {} state(s){}",
        match size {
            None => "[auto] (active space chosen by OO-pCCD below)".to_string(),
            Some((electrons, orbitals)) if !settings.active_orbitals.is_empty() => format!(
                "({electrons},{orbitals}) from active_space = [{}] (one-based)",
                super::casscf_report::ranges(&settings.active_orbitals)
            ),
            Some((electrons, orbitals)) => format!("({electrons},{orbitals})"),
        },
        match open_shell {
            Some((n_alpha, n_beta)) => format!("ROHF (multiplicity {}, {n_alpha} alpha / {n_beta} beta electrons)", n_alpha - n_beta + 1),
            None => "RHF".to_string(),
        },
        options.orbital_solver,
        options.frozen_core,
        if options.spin_blocks.is_empty() {
            options.state_weights.len()
        } else {
            options.spin_blocks.iter().map(|b| b.weights.len()).sum()
        },
        match (options.ci_basis, options.spin_penalty) {
            (CiBasis::Csf, _) => ", CI in spin-adapted CSFs".to_string(),
            (CiBasis::Determinants, Some(p)) => format!(", S^2 shift {:.3}", p.shift),
            (CiBasis::Determinants, None) => String::new(),
        }
    );
    if let Some((electrons, _)) = size {
        print_ci_dimensions(Some(electrons), &options, open_shell);
    }
    if options.ci_root_check {
        println!("  NOTE: CI root check ON (the default): cold CI solves start from the eigenvectors of H in a P space of");
        println!("        ~{} functions (the lowest configurations) and are probed for roots the start missed (the CI has no point-group symmetry, and", options.ci_pspace);
        println!("        Davidson cannot reach a symmetry its start vectors lack); after convergence one cold CI at the final");
        println!("        orbitals confirms the optimised roots are the lowest. Cost: about one extra CI solve (naphthalene");
        println!("        CAS(10,10)/cc-pVDZ 0.7 of 24 s; N2 CAS(10,10)/cc-pVDZ 0.7 of 3.2 s); @casscf root_check = off skips it.");
    }
    if options.ci_basis == CiBasis::Csf && settings.spin_shift_explicit && settings.spin_shift.is_some() {
        println!("  NOTE: @casscf spin_shift is not used with @casscf ci_basis = csf: the CSF space holds only the");
        println!("        requested spin, so there is nothing to shift.");
    }
    if options.spin_penalty.is_some() && !settings.spin_shift_explicit {
        println!("  NOTE: S^2 level shift ON (the default, PySCF's fix_spin_): shift * (S^2 - S(S+1)) is added inside");
        println!("        the CI so every root stays at the requested multiplicity (a determinant CI at fixed M_s also");
        println!("        holds higher spins). Requested-spin energies are unchanged. Cost: CASSCF ~10% slower (naphthalene");
        println!("        CAS(10,10)/cc-pVDZ 19.7 vs 17.9 s; CAS(6,6) no change); @casscf spin_shift = off disables it.");
        println!("        @casscf ci_basis = csf (spin-adapted CI) needs no shift and has only the requested spin; its CI");
        println!("        is 1.3x faster for one singlet root and 2.2-2.8x for four (N2 CAS(10,10)/CAS(12,12)).");
    }
    {
        use behemoth::correlation::casscf::StabilityAction;
        match options.stability {
            StabilityAction::Restart => {
                println!("  NOTE: stability check ON (@casscf stability = restart, the default). After convergence the");
                println!("        CI-relaxed orbital Hessian is checked; a saddle point is left for the lower minimum, as");
                println!("        CASSCF is variational. Without it CASSCF can be 2-3x faster: @casscf stability = off skips");
                println!("        it, @casscf stability = report only checks.");
            }
            StabilityAction::Report => {
                println!("  NOTE: stability check in report mode (@casscf stability = report): a saddle point is reported");
                println!("        but not left; @casscf stability = restart (the default) also leaves it.");
            }
            StabilityAction::Off => {
                println!("  NOTE: stability check OFF (@casscf stability = off): the result can be a saddle point above the");
                println!("        lowest solution; @casscf stability = restart (the default) checks and leaves it.");
            }
        }
    }
    use super::casscf::CasscfIntegralChoice;
    use behemoth::correlation::casscf::integral_source::CasscfIntegralSource;
    // The four-index array only when something needs it: exact CASSCF, the
    // Cholesky decomposition, or a NEVPT2 asked for its own Cholesky vectors.
    // Cholesky vectors come straight from the integral engine (spherical
    // bases) when the reference holds no four-index array.
    let spherical = reference.basis_representation == behemoth::hamiltonian::hartree_fock::RhfBasisRepresentation::Spherical;
    let direct_cholesky = settings.integrals == CasscfIntegralChoice::Cholesky
        && reference.packed_ao_electron_repulsion_integrals.is_none()
        && spherical;
    let packed_needed = match settings.integrals {
        CasscfIntegralChoice::Exact => true,
        CasscfIntegralChoice::Cholesky => !direct_cholesky,
        CasscfIntegralChoice::Ri => false,
    } || (settings.nevpt2 && settings.nevpt2_cholesky_threshold.is_some() && settings.nevpt2_auxiliary_basis.is_none())
        || (settings.ac.requested() && settings.ac.cholesky_threshold.is_some());
    let built;
    let eris: Option<&behemoth::molecule_integrals::PackedAoEri> = match &reference.packed_ao_electron_repulsion_integrals {
        Some(eris) => Some(eris),
        None if packed_needed => {
            built = build_packed_eris_for_reference(molecule, reference_options);
            Some(&built)
        }
        None => None,
    };
    // Three-index factors, decomposed or fitted once; NEVPT2 reuses them.
    let factor_start = std::time::Instant::now();
    let factors = match settings.integrals {
        CasscfIntegralChoice::Exact => None,
        CasscfIntegralChoice::Cholesky if direct_cholesky => Some(behemoth::integrals::cholesky_eri::direct::cholesky_direct(
            molecule,
            reference_options,
            settings.cholesky_threshold,
        )?),
        CasscfIntegralChoice::Cholesky => Some(behemoth::integrals::cholesky_eri::two_step::cholesky_two_step(
            eris.expect("packed integrals are built for the Cholesky choice"),
            settings.cholesky_threshold,
        )?),
        CasscfIntegralChoice::Ri => Some(behemoth::integrals::cholesky_eri::from_ri::ri_factors(
            molecule,
            &settings.auxiliary_basis,
            reference.basis_representation,
        )?),
    };
    if let Some(factors) = &factors {
        println!(
            "  CASSCF integrals: {}{} ({:.1} x {} AOs, {:.0} MB), {:.3} s",
            factors.describe(),
            if direct_cholesky { ", integral-direct" } else { "" },
            factors.rank() as f64 / factors.number_of_aos as f64,
            factors.number_of_aos,
            (factors.vectors.len() * 8) as f64 / 1.0e6,
            factor_start.elapsed().as_secs_f64()
        );
    }
    let integrals: &dyn CasscfIntegralSource = match (&factors, eris) {
        (Some(factors), _) => factors,
        (None, Some(eris)) => eris,
        (None, None) => anyhow::bail!("no two-electron integrals for CASSCF"),
    };
    let guessed;
    let mut selected = None;
    let start = if settings.auto_active_space {
        ensure!(
            open_shell.is_none(),
            "CASSCF[auto] selects from closed-shell OO-pCCD, which has no open-shell form; give CASSCF[ne,mo] for an ROHF reference"
        );
        let (orbitals, selection) =
            pccd_active_space_start(molecule, cli, reference, eris, factors.as_ref(), &mut options, &orbital_file_path(cli, PCCD_ORBITAL_SUFFIX))?;
        print_ci_dimensions(Some(selection.electrons), &options, None);
        guessed = orbitals;
        selected = Some(selection);
        &guessed
    } else {
        match settings.initial_guess {
        CasscfInitialGuess::Rhf => reference,
        CasscfInitialGuess::Mp2NaturalOrbitals if open_shell.is_some() => {
            anyhow::bail!(
                "initguess = MP2-natorb uses closed-shell MP2; for an open-shell CASSCF use UHF-natorb, UMP2-natorb, \
                 rhf (the canonicalised ROHF orbitals) or read_from_file"
            )
        }
        CasscfInitialGuess::UhfNaturalOrbitals | CasscfInitialGuess::Ump2NaturalOrbitals => {
            let with_mp2 = settings.initial_guess == CasscfInitialGuess::Ump2NaturalOrbitals;
            let suffix = if with_mp2 { UMP2_NATURAL_ORBITAL_SUFFIX } else { UHF_NATURAL_ORBITAL_SUFFIX };
            guessed = unrestricted_natural_orbital_start(
                molecule,
                reference_options,
                reference,
                eris,
                factors.as_ref(),
                &options,
                with_mp2,
                &orbital_file_path(cli, suffix),
            )?;
            &guessed
        }
        CasscfInitialGuess::Mp2NaturalOrbitals => {
            guessed = mp2_natural_orbital_start(reference, eris, factors.as_ref(), &options, &orbital_file_path(cli, MP2_NATURAL_ORBITAL_SUFFIX))?;
            &guessed
        }
        CasscfInitialGuess::ReadFromFile => {
            let path = match &settings.initial_guess_file {
                Some(file) => std::path::PathBuf::from(file),
                None => orbital_file_path(cli, MP2_NATURAL_ORBITAL_SUFFIX),
            };
            let (orbitals, wavefunction) = start_from_file(reference, &path)?;
            if let Some(wavefunction) = wavefunction {
                adopt_file_active_space(cli, &mut options, &wavefunction, n_mo, reference.occupied_orbitals, open_shell);
            }
            guessed = orbitals;
            &guessed
        }
        }
    };
    let result = restricted_casscf(start, integrals, &options)?;
    save_casscf_orbitals(reference, &result, &options, &orbital_file_path(cli, CASSCF_ORBITAL_SUFFIX))?;
    if let Some(selection) = &selected {
        let initial = selection.orbitals.slice(ndarray::s![.., selection.active_columns()]).to_owned();
        let optimised = result.molecular_orbitals.select(ndarray::Axis(1), &result.active_orbitals);
        let cosines = behemoth::correlation::pccd::subspace_cosines(&initial, &reference.overlap, &optimised)?;
        println!(
            "  CASSCF active space vs the OO-pCCD selection: cosines of the principal angles (1 = unchanged) {}",
            cosines.iter().map(|c| format!("{c:.4}")).collect::<Vec<_>>().join(" ")
        );
    }

    println!();
    println!("CASSCF summary");
    println!("  total energy              {:20.10} Eh", result.energy);
    crate::advanced::records::collect(|out| {
        out.insert("casscf".into(), serde_json::json!({
            "energy_hartree": result.energy,
            "state_energies_hartree": result.state_energies,
            "spin_squared": result.state_spin_squared,
            "iterations": result.iterations, "converged": result.converged,
        }));
    });
    println!("  CASSCF - RHF              {:20.10} Eh", result.energy - reference.total_energy);
    // (multiplicity, weight) per state, in the order the energies come back.
    let labels: Vec<(Option<usize>, f64)> = if options.spin_blocks.is_empty() {
        options.state_weights.iter().map(|w| (None, *w)).collect()
    } else {
        options
            .spin_blocks
            .iter()
            .flat_map(|b| b.weights.iter().map(move |w| (Some(b.multiplicity), *w)))
            .collect()
    };
    // Spin of every converged state against the requested one: the CI is a
    // determinant space at fixed M_s, which also holds higher spins, so a root
    // can converge to the wrong multiplicity (e.g. the M_s = 0 component of a
    // triplet in a singlet calculation) unless the S^2 shift keeps it out.
    let requested = match open_shell {
        Some((n_alpha, n_beta)) => n_alpha - n_beta + 1,
        None => 1,
    };
    let mut wrong_spin = Vec::new();
    for (state, ((energy, spin), (multiplicity, weight))) in result
        .state_energies
        .iter()
        .zip(&result.state_spin_squared)
        .zip(&labels)
        .enumerate()
    {
        let tag = multiplicity.map_or(String::new(), |m| format!("mult {m}  "));
        let target = multiplicity.unwrap_or(requested);
        let s_value = behemoth::correlation::casscf::spin_penalty::spin_from_expectation(*spin);
        let found = (2.0 * s_value + 1.0).round() as usize;
        let target_s = (target as f64 - 1.0) / 2.0;
        let ok = (spin - target_s * (target_s + 1.0)).abs() < 1.0e-3;
        if !ok {
            wrong_spin.push((state, *spin, found, target));
        }
        // the spin names of the CASCI module's output (`SpinLabel`)
        let label = behemoth::correlation::xtb_correlation_methods::casci::types::SpinLabel::from_spin_squared(*spin);
        println!(
            "  state {state:<3} {tag}weight {weight:5.3}  E = {energy:18.10} Eh   <S^2> = {spin:8.5}  {label:<9} S = {s_value:.3} (mult {found}; requested {target}) {}",
            if ok { "ok" } else { "WRONG SPIN" }
        );
    }
    if !wrong_spin.is_empty() {
        println!();
        for (state, spin, found, target) in &wrong_spin {
            println!(
                "  WARNING: state {state} converged to multiplicity {found} (<S^2> = {spin:.5}), not the requested {target}."
            );
        }
        match options.spin_penalty {
            None => println!(
                "  WARNING: the S^2 level shift is off (@casscf spin_shift = off). Turn it on (@casscf spin_shift = 0.2, PySCF's \
                 fix_spin_) so wrong-spin roots are pushed out of the CI, or check the active space / state count."
            ),
            Some(p) => println!(
                "  WARNING: even with the S^2 level shift {:.3} Eh. Raise it (@casscf spin_shift = 0.5 or 1.0), add roots to \
                 the state average, or check the active space: the requested spin may not be the lowest one in it.",
                p.shift
            ),
        }
        println!("  Correlation methods run on these states inherit their spin.");
    }
    let (occupations, _) = LinAlg::new(Backend::Auto)?.eigh(&result.rdms.one_particle)?;
    let listed: Vec<String> = occupations.iter().rev().map(|n| format!("{n:.5}")).collect();
    println!("  active natural occupations: {}", listed.join(" "));
    if !result.orbital_energies.is_empty() {
        // The frontier region: the last inactive orbitals, the active ones,
        // the first virtual ones.
        let first_active = *result.active_orbitals.iter().min().unwrap_or(&0);
        let last_active = *result.active_orbitals.iter().max().unwrap_or(&0);
        let low = first_active.saturating_sub(3);
        let high = (last_active + 4).min(result.orbital_energies.len());
        println!("  canonical/natural orbitals (one-based):   MO   class      occupation   energy/Eh");
        for p in low..high {
            let class = if result.active_orbitals.contains(&p) {
                "active"
            } else if result.inactive_orbitals.contains(&p) {
                "inactive"
            } else {
                "virtual"
            };
            println!(
                "                                          {:4}   {:<9} {:10.5}   {:12.6}",
                p + 1,
                class,
                result.orbital_occupations[p],
                result.orbital_energies[p]
            );
        }
    }
    println!(
        "  macro-iterations {}   max|g| {:.3e}   {}",
        result.iterations,
        result.max_gradient,
        if result.converged { "converged" } else { "NOT converged" }
    );
    write_molden(molecule, cli, reference, &result)?;
    // With NEVPT2 the CASSCF spectrum is printed at the very end, above the
    // NEVPT2 ones, so the tables can be read side by side.
    const CASSCF_SPECTRUM: &str = "CASSCF absorption spectrum via transition electric dipole moments";
    let casscf_spectrum = if result.state_energies.len() > 1 {
        let ao_dipoles = behemoth::properties::dipolemoment::ao_dipole_matrices(molecule, reference.basis_representation)?;
        Some(behemoth::correlation::casscf::absorption_spectrum(&result, &ao_dipoles)?)
    } else {
        None
    };
    // NEVPT2 and multi-root AC print their spectra at the very end, under the
    // CASSCF one, so the tables can be read side by side.
    let ac_roots_spectra = settings.ac.requested() && settings.ac.roots > 1;
    let deferred_spectra = settings.nevpt2 || ac_roots_spectra;
    if let (false, Some(lines)) = (deferred_spectra, &casscf_spectrum) {
        print_absorption_spectrum(CASSCF_SPECTRUM, lines);
    }
    let mut nevpt2_spectra: Vec<(String, Vec<behemoth::correlation::casscf::Transition>)> = Vec::new();
    if let Some(report) = &result.stability {
        println!("  stability: {}", report.summary());
    }
    if settings.nevpt2 {
        use behemoth::correlation::nevpt2::{
            qd_nevpt2, qd_nevpt2_from_eris, sc_nevpt2_roots, sc_nevpt2_roots_from_eris, FactorSource, NevptOptions,
        };
        let frozen_core = settings.nevpt2_frozen_core.frozen_occupied(molecule, reference.occupied_orbitals)?;
        println!(
            "  NEVPT2 frozen core: {frozen_core} occupied orbital(s) not correlated ({} electrons, frozen_core = {})",
            2 * frozen_core, settings.nevpt2_frozen_core
        );
        // NEVPT2's factors: an RI-C basis if named (or, after RI CASSCF, the
        // orbital basis's `-rifit` companion when the library has it); its own
        // Cholesky vectors if a threshold was given; else the CASSCF factors.
        let companion = || {
            let orbital = cli.basis.as_deref()?.trim().to_ascii_lowercase();
            let name = format!("{orbital}-rifit");
            behemoth::basis::data(&name, behemoth::basis::Role::Auxiliary).is_ok().then_some(name)
        };
        let rifit = match (&settings.nevpt2_auxiliary_basis, settings.integrals) {
            (Some(name), _) => Some(name.clone()),
            (None, CasscfIntegralChoice::Ri) if settings.nevpt2_cholesky_threshold.is_none() => companion(),
            _ => None,
        };
        let nevpt_factors = match &rifit {
            Some(name) => {
                let fit_start = std::time::Instant::now();
                let fitted = behemoth::integrals::cholesky_eri::from_ri::ri_factors(molecule, name, reference.basis_representation)?;
                println!("  NEVPT2 integrals: {}, {:.3} s", fitted.describe(), fit_start.elapsed().as_secs_f64());
                Some(fitted)
            }
            None => None,
        };
        let reuse = match (&nevpt_factors, &factors, settings.nevpt2_cholesky_threshold) {
            (Some(f), _, _) => Some(f),
            (None, Some(f), None) => Some(f),
            (None, Some(f), Some(t)) if f.auxiliary_basis.is_none() && f.threshold == t => Some(f),
            _ => None,
        };
        let threshold = settings.nevpt2_cholesky_threshold.unwrap_or(1.0e-6);
        // Every root, the single-state case included, is canonicalised with its
        // own density and gets its Fock matrices from the same factors as its
        // integrals; no four-index array is used past the decomposition.
        let nevpt_options = NevptOptions {
            factors: FactorSource::Cholesky { threshold },
            frozen_core,
            roots: settings.nevpt2_roots,
            orbital_energies: settings.nevpt2_orbital_energies,
            variant: settings.nevpt2_variant,
            casscf_frozen_core: options.frozen_core,
            fix_degenerate_orbitals: options.fix_degenerate_orbitals,
            max_memory_mb: options.max_memory_mb,
            densities: settings.nevpt2_densities,
            ..NevptOptions::default()
        };
        let (states, quasi_degenerate) = match (reuse, settings.nevpt2_qd) {
            (Some(factors), false) => (sc_nevpt2_roots(reference, &result, factors, &nevpt_options)?, None),
            (Some(factors), true) => (Vec::new(), Some(qd_nevpt2(reference, &result, factors, &nevpt_options)?)),
            (None, qd) => {
                let eris = eris.ok_or_else(|| anyhow::anyhow!("NEVPT2's own Cholesky vectors need the four-index integrals"))?;
                if qd {
                    (Vec::new(), Some(qd_nevpt2_from_eris(reference, &result, eris, &nevpt_options)?))
                } else {
                    (sc_nevpt2_roots_from_eris(reference, &result, eris, &nevpt_options)?, None)
                }
            }
        };
        // Spectra whenever more than one root is corrected: CASSCF transition
        // dipoles with NEVPT2 energies, and for QD the mixed states as well.
        let states = quasi_degenerate.as_ref().map_or(states.as_slice(), |qd| qd.state_specific.as_slice());
        crate::advanced::records::collect(|out| {
            let energies: Vec<_> = states.iter().map(|s| s.total_energy).collect();
            out.insert("nevpt2".into(), serde_json::json!({
                "variant": settings.nevpt2_variant.label(),
                "state_energies_hartree": energies,
                "qd_energies_hartree": quasi_degenerate.as_ref().map(|qd| &qd.energies),
            }));
        });
        if states.len() > 1 {
            use behemoth::correlation::nevpt2::{qd_nevpt2_spectrum, sc_nevpt2_spectrum};
            let spectrum_start = std::time::Instant::now();
            let ao_dipoles = behemoth::properties::dipolemoment::ao_dipole_matrices(molecule, reference.basis_representation)?;
            let diagonal = sc_nevpt2_spectrum(&result, states, &ao_dipoles)?;
            let mixed = quasi_degenerate.as_ref().map(|qd| qd_nevpt2_spectrum(&result, qd, &ao_dipoles)).transpose()?;
            let seconds = spectrum_start.elapsed().as_secs_f64();
            nevpt2_spectra.push((
                format!(
                    "{label} absorption spectrum: CASSCF transition dipoles, {label} energies (CASSCF root numbers; {seconds:.3} s)",
                    label = settings.nevpt2_variant.label()
                ),
                diagonal,
            ));
            if let Some(mixed) = mixed {
                nevpt2_spectra.push((
                    "QD-NEVPT2 absorption spectrum: dipoles of the QD-mixed states, QD-NEVPT2 energies (QD state numbers)".to_string(),
                    mixed,
                ));
            }
        }
    }
    let mut ac_spectra = Vec::new();
    if settings.ac.requested() {
        let ao_dipoles = if ac_roots_spectra {
            Some(behemoth::properties::dipolemoment::ao_dipole_matrices(molecule, reference.basis_representation)?)
        } else {
            None
        };
        // Frozen core: the chemical core by default for every correlation
        // method (the basis sets are not built to correlate the core).
        let ac_frozen = settings.ac.frozen_core.frozen_occupied(molecule, reference.occupied_orbitals)?;
        // The fit used for the pair fluctuations may differ from that
        // used to optimize the reference. Reuse an identical RI metric.
        let own_ac_factors = match &settings.ac.auxiliary_basis {
            Some(name) if !factors.as_ref().and_then(|f| f.auxiliary_basis.as_deref())
                .is_some_and(|basis| basis.eq_ignore_ascii_case(name)) =>
                Some(behemoth::integrals::cholesky_eri::from_ri::ri_factors(
                    molecule, name, reference.basis_representation,
                )?),
            _ => None,
        };
        ac_spectra = super::ac_runner::run(
            &settings.ac,
            reference,
            &result,
            own_ac_factors.as_ref().or(factors.as_ref()),
            eris,
            options.max_memory_mb,
            options.frozen_core,
            ao_dipoles.as_ref(),
            ac_frozen,
        )?;
    }
    let t = &result.timings;
    println!(
        "  timings/s: transform {:.3}  CI {:.3}  densities {:.3}  gradient {:.3}  Hessian products {:.3} ({})  energy evaluations {}  stability {:.3}  root check {:.3}  wall {:.3}",
        t.transformation_seconds,
        t.ci_seconds,
        t.density_seconds,
        t.gradient_seconds,
        t.hessian_seconds,
        t.hessian_products,
        t.energy_evaluations,
        t.stability_seconds,
        t.root_check_seconds,
        t.wall_seconds
    );
    if t.stability_seconds > 0.0 {
        println!(
            "  stability check: {:.1} s of {:.1} s CASSCF wall ({:.0}%); @casscf stability = off skips it",
            t.stability_seconds,
            t.wall_seconds,
            100.0 * t.stability_seconds / t.wall_seconds.max(1.0e-12)
        );
    }
    if deferred_spectra {
        println!();
        println!(
            "Spectra: CASSCF, then {} (when more than one root is corrected)",
            match (settings.nevpt2, ac_roots_spectra) {
                (true, true) => "the NEVPT2 and the AC states",
                (true, false) => "the NEVPT2 states",
                _ => "the AC states",
            }
        );
        match &casscf_spectrum {
            Some(lines) => print_absorption_spectrum(CASSCF_SPECTRUM, lines),
            None => println!("  CASSCF: a single state ({:.10} Eh), no transitions", result.energy),
        }
        if settings.nevpt2 && nevpt2_spectra.is_empty() {
            println!("  NEVPT2: one root corrected (@nevpt2 roots = N for a NEVPT2 spectrum)");
        }
        for (title, lines) in &nevpt2_spectra {
            print_absorption_spectrum(title, lines);
        }
        // AC: CASSCF transition dipoles with each AC variant's energies
        for spectrum in &ac_spectra {
            if spectrum.missing.is_empty() {
                print_absorption_spectrum(
                    &format!(
                        "{v} absorption from the lowest corrected state of each multiplicity (CASSCF root numbers and dipoles)",
                        v = spectrum.variant
                    ),
                    &spectrum.lines,
                );
            } else {
                println!();
                println!(
                    "  {} spectrum withheld because root(s) {:?} lack a validated energy for this variant",
                    spectrum.variant, spectrum.missing
                );
            }
        }
    }
    Ok(())
}

/// One absorption table, the columns of ORCA's "ABSORPTION SPECTRUM VIA
/// TRANSITION ELECTRIC DIPOLE MOMENTS".
fn print_absorption_spectrum(title: &str, lines: &[behemoth::correlation::casscf::Transition]) {
    if lines.is_empty() {
        return;
    }
    const HARTREE_TO_EV: f64 = 27.211_386_245_988;
    const HARTREE_TO_WAVENUMBER: f64 = 219_474.631_363_2;
    println!();
    println!("  {title}");
    println!("  Transition        Energy     Energy  Wavelength   fosc         D2        DX        DY        DZ");
    println!("                     (eV)      (cm-1)    (nm)                  (au**2)    (au)      (au)      (au)");
    for l in lines {
        let tag = l.multiplicity.map_or(String::new(), |m| format!(" mult {m}"));
        let d2: f64 = l.dipole.iter().map(|d| d * d).sum();
        println!(
            "  {:>2} -> {:>2}{:<8} {:10.6} {:10.1} {:8.1}  {:.9} {:9.5} {:9.5} {:9.5} {:9.5}",
            l.from,
            l.to,
            tag,
            l.excitation_energy * HARTREE_TO_EV,
            l.excitation_energy * HARTREE_TO_WAVENUMBER,
            1.0e7 / (l.excitation_energy * HARTREE_TO_WAVENUMBER),
            l.oscillator_strength,
            d2,
            l.dipole[0],
            l.dipole[1],
            l.dipole[2]
        );
    }
}

/// The canonical and natural-orbital Molden files of every CASSCF run, named
/// after the input like the orbital files, and the CAS table that says where
/// the active orbitals are in them.
fn write_molden(molecule: &Molecule, cli: &Cli, reference: &RhfResult, result: &behemoth::correlation::casscf::CasscfResult) -> Result<()> {
    use std::borrow::Cow;
    use behemoth::reference::{MolecularMetadata, OrbitalReference, ReferenceMethod, SpinOrbitalBlock, SpinTreatment};
    let orbitals = &result.molecular_orbitals;
    let (n_ao, n_mo) = orbitals.dim();
    // Without canonicalisation there are no orbital energies; occupations come
    // from the partition and gamma.
    let occupations: Vec<f64> = if result.orbital_occupations.len() == n_mo {
        result.orbital_occupations.clone()
    } else {
        let mut occupations = vec![0.0; n_mo];
        for &i in &result.inactive_orbitals {
            occupations[i] = 2.0;
        }
        for (local, &u) in result.active_orbitals.iter().enumerate() {
            occupations[u] = result.rdms.one_particle[(local, local)];
        }
        occupations
    };
    let energies: Vec<f64> = if result.orbital_energies.len() == n_mo { result.orbital_energies.clone() } else { vec![0.0; n_mo] };
    // D = 2 C_I C_I^T + C_A gamma C_A^T, spin-summed.
    let mut density = ndarray::Array2::<f64>::zeros((n_ao, n_ao));
    for &i in &result.inactive_orbitals {
        let column = orbitals.column(i);
        for mu in 0..n_ao {
            for nu in 0..n_ao {
                density[(mu, nu)] += 2.0 * column[mu] * column[nu];
            }
        }
    }
    for (u_local, &u) in result.active_orbitals.iter().enumerate() {
        for (v_local, &v) in result.active_orbitals.iter().enumerate() {
            let gamma = result.rdms.one_particle[(u_local, v_local)];
            if gamma == 0.0 {
                continue;
            }
            for mu in 0..n_ao {
                for nu in 0..n_ao {
                    density[(mu, nu)] += gamma * orbitals[(mu, u)] * orbitals[(nu, v)];
                }
            }
        }
    }
    let half = &density * 0.5;
    let spin_occupations: Vec<f64> = occupations.iter().map(|n| (0.5 * n).clamp(0.0, 1.0)).collect();
    let block = || SpinOrbitalBlock {
        coefficients: orbitals,
        occupations: Cow::Owned(spin_occupations.clone()),
        orbital_energies: Some(&energies),
        density: Cow::Owned(half.clone()),
        fock: None,
    };
    let casscf_reference = OrbitalReference {
        method: ReferenceMethod::Casscf,
        spin_treatment: SpinTreatment::RestrictedClosedShell,
        converged: result.converged,
        total_energy: result.energy,
        electronic_energy: Some(result.energy - reference.nuclear_repulsion_energy),
        nuclear_repulsion_energy: Some(reference.nuclear_repulsion_energy),
        basis_representation: Some(reference.basis_representation),
        overlap: &reference.overlap,
        core_hamiltonian: Some(&reference.core_hamiltonian),
        alpha: block(),
        beta: block(),
        metadata: MolecularMetadata::from_ao_molecule(molecule, reference.basis_representation),
    };
    let canonical_file = orbital_file_path(cli, "casscf_canonicalMO.molden");
    let natural_file = orbital_file_path(cli, "casscf_naturalMO.molden");
    let written = behemoth::writers::molden::write_molden_files_to(molecule, &casscf_reference, &canonical_file, &natural_file)?;
    println!("  wrote CASSCF canonical orbitals: {}", written.canonical_path.display());
    println!("  wrote CASSCF natural orbitals:   {}", written.natural_path.display());
    // The natural orbitals exactly as the writer computes them, to locate the
    // active orbitals in that file.
    let natural = behemoth::reference::natural_orbitals_from_density(&half, &half, &reference.overlap, Backend::Auto)?;
    super::casscf_report::print_cas_orbitals(
        molecule,
        reference,
        result,
        &canonical_file.display().to_string(),
        &natural_file.display().to_string(),
        &natural.coefficients,
    )
}
