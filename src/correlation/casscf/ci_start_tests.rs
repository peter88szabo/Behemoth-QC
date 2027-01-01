//! The CI start (P space), the missed-root probe and the dispatcher, checked
//! against the sigma build and against dense spin-projected spectra.

use anyhow::Result;
use ndarray::{Array1, Array2};

use super::ci::DirectCasHamiltonian;
use super::ci_guess::{determinant_element, determinant_pspace};
use super::ci_root_probe::probe_for_missed_root;
use super::ci_solve::solve_ci;
use super::csf_basis::{determinant_strings, CsfBasis};
use super::options::{CiBasis, CiMethod};
use super::spin_penalty::{SpinPenalty, SpinSquared};
use super::spin_penalty_tests::water_cas_4_4;
use crate::correlation::casci::common::build_common_orbital_active_space_hamiltonian;
use crate::correlation::casci::AbInitioCasciActiveSpace;
use crate::correlation::xtb_correlation_methods::casci::ActiveSpaceIntegrals;
use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfBasisRepresentation, RhfOptions};
use crate::molecule::Molecule;
use crate::numeric::davidson::{DavidsonOperator, DavidsonOptions};
use crate::numeric::linalg::{Backend, LinAlg};

/// Dense `H` from the sigma build on unit vectors.
fn dense_hamiltonian(integrals: &ActiveSpaceIntegrals) -> Result<Array2<f64>> {
    let hamiltonian = DirectCasHamiltonian::new(integrals)?;
    let n = hamiltonian.dimension();
    let mut h = Array2::<f64>::zeros((n, n));
    for k in 0..n {
        let mut unit = Array1::<f64>::zeros(n);
        unit[k] = 1.0;
        h.column_mut(k).assign(&DavidsonOperator::apply(&hamiltonian, &unit)?);
    }
    Ok(h)
}

/// Lowest eigenvalues of `H` inside the `S(S+1)` eigenspace of the dense `S^2`.
fn projected_spectrum(integrals: &ActiveSpaceIntegrals, spin: f64) -> Result<Vec<f64>> {
    let h = dense_hamiltonian(integrals)?;
    let s2 = SpinSquared::new(integrals.n_orbitals, integrals.n_alpha, integrals.n_beta)?;
    let n = h.nrows();
    let mut s = Array2::<f64>::zeros((n, n));
    for k in 0..n {
        let mut unit = vec![0.0; n];
        unit[k] = 1.0;
        s.column_mut(k).assign(&Array1::from(s2.apply(&unit)));
    }
    let linalg = LinAlg::new(Backend::Auto)?;
    let (values, vectors) = linalg.eigh(&s)?;
    let keep: Vec<usize> = (0..n).filter(|&k| (values[k] - spin * (spin + 1.0)).abs() < 1.0e-8).collect();
    let mut p = Array2::<f64>::zeros((n, keep.len()));
    for (j, &k) in keep.iter().enumerate() {
        p.column_mut(j).assign(&vectors.column(k));
    }
    Ok(linalg.eigh(&p.t().dot(&h).dot(&p))?.0.to_vec())
}

fn water_sector(n_alpha: usize, n_beta: usize) -> Result<ActiveSpaceIntegrals> {
    let mut integrals = water_cas_4_4()?;
    integrals.n_alpha = n_alpha;
    integrals.n_beta = n_beta;
    Ok(integrals)
}

#[test]
fn slater_condon_matches_the_sigma_build() -> Result<()> {
    for (n_alpha, n_beta) in [(2, 2), (3, 1), (2, 1), (3, 2)] {
        let integrals = water_sector(n_alpha, n_beta)?;
        let h = dense_hamiltonian(&integrals)?;
        let (alpha, beta) = determinant_strings(integrals.n_orbitals, n_alpha, n_beta)?;
        let nb = beta.len();
        let mut worst = 0.0_f64;
        for i in 0..h.nrows() {
            for j in 0..h.ncols() {
                let element = determinant_element(&integrals, (alpha[i / nb], beta[i % nb]), (alpha[j / nb], beta[j % nb]));
                worst = worst.max((element - h[(i, j)]).abs());
            }
        }
        println!("  ({n_alpha},{n_beta}): {} determinants, max |Slater-Condon - sigma| = {worst:.2e}", h.nrows());
        assert!(worst < 1.0e-12, "Slater-Condon differs from the sigma build by {worst:.2e}");
    }
    Ok(())
}

fn method(basis: CiBasis, pspace: usize, root_check: bool) -> CiMethod {
    CiMethod { basis, pspace, root_check, pspace_preconditioner: false }
}

/// One electron in two disconnected sectors. The three lowest diagonal
/// entries span exact roots at 0, 2, 2 Eh. The omitted 2x2 block with
/// diagonal 3 and coupling 2 has roots 1 and 5 Eh. Hence the middle root
/// must change while the third energy remains 2 in either solution.
#[test]
fn the_probe_recovers_an_interior_root_below_a_degenerate_upper_pair() -> Result<()> {
    let mut h = Array2::from_diag(&Array1::from_vec(vec![0.0, 2.0, 2.0, 3.0, 3.0]));
    h[(3, 4)] = 2.0;
    h[(4, 3)] = 2.0;
    let integrals = ActiveSpaceIntegrals::new(5, 1, 0, 0.0, h, ndarray::Array4::zeros((5, 5, 5, 5)))?;
    let hamiltonian = DirectCasHamiltonian::new(&integrals)?;
    let options = DavidsonOptions { initial_subspace: 3, tolerance: 1.0e-10, ..DavidsonOptions::default() };
    let penalty = SpinPenalty { shift: 0.2, target_spin: Some(0.5) };
    for (basis, shift) in [
        (CiBasis::Csf, None),
        (CiBasis::Determinants, None),
        (CiBasis::Determinants, Some(penalty)),
    ] {
        let run = |check| solve_ci(&integrals, 3, false, options.clone(), method(basis, 0, check), shift, 0.5, None);
        let (original, _) = run(false)?;
        assert!(original.converged);
        assert!(original.energies.iter().zip([0.0, 2.0, 2.0]).all(|(e, target)| (e - target).abs() < 1.0e-12));
        let (solved, report) = run(true)?;
        println!("  {basis:?} shift {shift:?}, before {:?}, after {:?}, probes {:?}", original.energies, solved.energies, report.probes);
        assert!(report.converged && solved.converged);
        assert_eq!(report.recovered, 1);
        assert!((report.probes[0] - 1.0).abs() < 1.0e-10);
        assert!((report.probes[1] - 2.0).abs() < 1.0e-10);
        for (root, target) in [0.0, 1.0, 2.0].into_iter().enumerate() {
            assert!((solved.energies[root] - target).abs() < 1.0e-10);
            let v = solved.vectors.column(root).to_owned();
            let residual = hamiltonian.apply(&v)? - target * &v;
            assert!(residual.dot(&residual).sqrt() < options.tolerance);
        }
        let gram = solved.vectors.t().dot(&solved.vectors);
        assert!((gram - Array2::<f64>::eye(3)).iter().all(|x| x.abs() < 1.0e-12));
    }
    Ok(())
}

/// Check the decision separately from the solver. Energy ties and noise
/// within the existing margin should not cause another round. A bad later
/// rank must still be detected after an earlier improvement.
#[test]
fn recovery_requires_a_converged_improvement_without_losing_any_rank() -> Result<()> {
    use super::ci::DirectCasSolution;
    use super::ci_root_probe::MISSED_MARGIN;
    use super::ci_solve::{accept_recovery, CiStartReport};

    let before = [0.0, 2.0, 2.0];
    let mut report = CiStartReport::default();
    let mut check = |energies: &[f64], converged| {
        let candidate = DirectCasSolution {
            energies: energies.to_vec(),
            vectors: Array2::eye(energies.len()),
            determinants: vec![],
            iterations: 1,
            converged,
        };
        accept_recovery(&mut report, &before, &candidate, None, 1.0)
    };
    assert!(!check(&[2.0, 0.0, 2.0], true)?);
    assert!(!check(&[0.0, 2.0 - 0.5 * MISSED_MARGIN, 2.0], true)?);
    assert!(check(&[0.0, 1.0, 2.0], false).is_err());
    assert!(check(&[0.0, 1.0, 2.1], true).is_err());
    assert!(check(&[0.0, 1.0], true).is_err());
    assert!(check(&[0.0, 1.0, f64::NAN], true).is_err());
    assert!(check(&[2.0, 0.0, 1.0], true)?);
    assert!(check(&[0.0, 1.0, 1.5], true)?);
    assert_eq!(report.recovered, 2);
    Ok(())
}

/// Four doublets
/// of water CAS(4,4) with M_s = 1/2, two of which the unit-vector start
/// skipped in every basis.
#[test]
fn the_default_start_finds_every_doublet_root() -> Result<()> {
    let integrals = water_sector(2, 1)?;
    let reference = projected_spectrum(&integrals, 0.5)?;
    let options = DavidsonOptions { tolerance: 1.0e-10, ..DavidsonOptions::default() };
    let penalty = Some(SpinPenalty { shift: 0.2, target_spin: Some(0.5) });
    println!("  {:>32} {:>10} {:>9} {:>10} {:>9}  energies - dense", "start", "basis", "P space", "recovered", "max diff");
    for (label, pspace, check, must_be_right) in [
        ("unit vectors (earlier)", 0, false, false),
        ("unit vectors + root probe", 0, true, true),
        ("P space (default)", 400, false, true),
        ("P space + root probe (default)", 400, true, true),
    ] {
        for (basis, penalty) in [(CiBasis::Csf, None), (CiBasis::Determinants, penalty)] {
            let (solved, report) = solve_ci(&integrals, 4, false, options.clone(), method(basis, pspace, check), penalty, 0.5, None)?;
            let diffs: Vec<f64> = solved.energies.iter().zip(&reference).map(|(e, r)| e - r).collect();
            let worst = diffs.iter().fold(0.0_f64, |w, d| w.max(d.abs()));
            println!(
                "  {:>32} {:>10} {:>9} {:>10} {:>9.1e}  {:?}",
                label,
                format!("{basis:?}"),
                report.pspace.map_or("-".to_string(), |p| format!("{}{}", p.dimension, if p.complete { " (all)" } else { "" })),
                report.recovered,
                worst,
                diffs.iter().map(|d| format!("{d:.1e}")).collect::<Vec<_>>()
            );
            if must_be_right {
                assert!(worst < 1.0e-8, "{label}, {basis:?}: a doublet root is wrong by {worst:.2e}");
            }
        }
    }
    Ok(())
}

#[test]
fn the_probe_does_not_raise_false_alarms() -> Result<()> {
    // The exact lowest roots (dense) of several sectors: the probe must find
    // nothing below the highest one. With the whole space as P space it is an
    // exact Rayleigh-Ritz in the complement and returns the next eigenvalue;
    // with a partial one, an upper bound to it.
    for (n_alpha, n_beta, roots) in [(2, 2, 3), (2, 1, 4), (3, 1, 2)] {
        let integrals = water_sector(n_alpha, n_beta)?;
        let h = dense_hamiltonian(&integrals)?;
        let (values, vectors) = LinAlg::new(Backend::Auto)?.eigh(&h)?;
        let found = vectors.slice(ndarray::s![.., ..roots]).to_owned();
        let energies: Vec<f64> = values.iter().take(roots).copied().collect();
        let diagonal = DavidsonOperator::diagonal(&DirectCasHamiltonian::new(&integrals)?)?;
        let configurations = CsfBasis::cached(integrals.n_orbitals, n_alpha, n_beta, n_alpha - n_beta)?;
        for size in [6, 400] {
            let pspace = determinant_pspace(&integrals, &configurations, &diagonal, size)?;
            let probe = probe_for_missed_root(&pspace, &found, &energies)?;
            println!(
                "  ({n_alpha},{n_beta}) {roots} exact roots, P space {:>3}{}: highest {:.10}, probe {:.10} (next exact {:.10}), missed = {}",
                pspace.info.dimension,
                if pspace.info.complete { " (all)" } else { "      " },
                energies[roots - 1],
                probe.lowest_outside,
                values[roots],
                probe.missed
            );
            assert!(!probe.missed);
            assert!(probe.lowest_outside >= values[roots] - 1.0e-9, "the probe went below the next exact eigenvalue");
            if pspace.info.complete {
                assert!((probe.lowest_outside - values[roots]).abs() < 1.0e-9, "complete P space: not the next eigenvalue");
            }
        }
    }
    Ok(())
}

/// N2/cc-pVDZ CAS(6,6) (D-infinity-h: many symmetries), 8 singlet roots,
/// against the dense projected spectrum: a P space far too small to hold them
/// all, and the probe must make up for it.
#[test]
fn n2_singlet_roots_with_a_small_p_space_and_the_probe() -> Result<()> {
    let mut molecule = Molecule::new("2
N2
N 0.0 0.0 0.0
N 0.0 0.0 1.0977
").charge(0).multi(1).basis("cc-pvdz");
    let rhf = restricted_hartree_fock(
        &mut molecule,
        &RhfOptions { verbosity: 0, basis_representation: RhfBasisRepresentation::Spherical, ..RhfOptions::default() },
    )?;
    let resolved =
        AbInitioCasciActiveSpace::new((4..10).collect()).validate_and_resolve_rhf(rhf.molecular_orbitals.ncols(), rhf.occupied_orbitals)?;
    let integrals = build_common_orbital_active_space_hamiltonian(
        &rhf.molecular_orbitals,
        &rhf.core_hamiltonian,
        rhf.nuclear_repulsion_energy,
        rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap(),
        resolved,
        2048,
    )?
    .integrals;
    let roots = 8;
    let reference = projected_spectrum(&integrals, 0.0)?;
    let options = DavidsonOptions { tolerance: 1.0e-9, ..DavidsonOptions::default() };
    // 8 roots span 0.7 Eh: the default 0.2 Eh shift leaves triplets
    // (pushed up by 0.4 Eh) among them, so the determinant CI gets 1.0 Eh.
    let penalty = Some(SpinPenalty { shift: 1.0, target_spin: Some(0.0) });
    println!("  dense singlets: {:?}", reference.iter().take(roots).map(|e| format!("{e:.8}")).collect::<Vec<_>>());
    println!("  {:>28} {:>13} {:>8} {:>8} {:>9} {:>9} {:>8}", "start", "basis", "P space", "probe P", "recovered", "max diff", "probe s");
    for (label, pspace, check, must_be_right) in [
        ("unit vectors", 0, false, false),
        ("unit vectors + probe", 0, true, true),
        ("P space 12", 12, false, false),
        ("P space 12 + probe", 12, true, true),
        ("P space 400 + probe", 400, true, true),
    ] {
        for (basis, penalty) in [(CiBasis::Csf, None), (CiBasis::Determinants, penalty)] {
            let (solved, report) = solve_ci(&integrals, roots, false, options.clone(), method(basis, pspace, check), penalty, 0.0, None)?;
            let worst = solved.energies.iter().zip(&reference).fold(0.0_f64, |w, (e, r)| w.max((e - r).abs()));
            println!(
                "  {:>28} {:>13} {:>8} {:>8} {:>9} {:>9.1e} {:>8.3}",
                label,
                format!("{basis:?}"),
                report.pspace.map_or("-".to_string(), |p| p.dimension.to_string()),
                report.probe_pspace.map_or("-".to_string(), |p| p.dimension.to_string()),
                report.recovered,
                worst,
                report.probe_seconds
            );
            if must_be_right {
                assert!(worst < 1.0e-7, "{label}, {basis:?}: root error {worst:.2e}");
            }
        }
    }
    Ok(())
}


/// The final check ([`super::root_check`]): a clean run triggers nothing; a
/// result whose optimised roots sit above the lowest roots at its own orbitals
/// (simulated by raising the reported second root 10 mEh, deterministic,
/// where a real case depends on thread-order ties) is re-optimised once.
#[test]
fn the_final_root_check_reoptimises_only_when_lower_roots_appear() -> Result<()> {
    use super::driver::optimise;
    use super::options::CasscfOptions;
    use super::root_check::optimise_with_root_check;
    use super::stability::StabilityAction;
    use crate::correlation::xtb_correlation_methods::casci::CasciOptions;
    use std::cell::Cell;

    let mut molecule = Molecule::new(super::open_shell_tests::CH2).charge(0).multi(1).basis("cc-pvdz");
    let rhf = restricted_hartree_fock(
        &mut molecule,
        &RhfOptions { verbosity: 0, basis_representation: RhfBasisRepresentation::Spherical, ..RhfOptions::default() },
    )?;
    let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let mut ci = CasciOptions { build_dense_hamiltonian: false, ..CasciOptions::default() };
    ci.davidson.tolerance = 1.0e-10;
    let options = CasscfOptions {
        active_space: AbInitioCasciActiveSpace::new((1..7).collect()),
        ci,
        state_weights: vec![0.5, 0.5],
        stability: StabilityAction::Off,
        gradient_threshold: 1.0e-6,
        verbosity: 1,
        ..CasscfOptions::default()
    };
    let calls = Cell::new(0);
    let clean = optimise_with_root_check(&rhf, eris, &options, |start, o| {
        calls.set(calls.get() + 1);
        optimise(start, eris, o)
    })?;
    println!("  clean run: {} optimisation(s), E = {:.10}, root check {:.3} s", calls.get(), clean.energy, clean.timings.root_check_seconds);
    assert_eq!(calls.get(), 1, "the check re-optimised a clean run");
    assert!(clean.timings.root_check_seconds > 0.0);

    calls.set(0);
    let rescued = optimise_with_root_check(&rhf, eris, &options, |start, o| {
        calls.set(calls.get() + 1);
        let mut result = optimise(start, eris, o)?;
        if calls.get() == 1 {
            result.state_energies[1] += 0.01;
        }
        Ok(result)
    })?;
    println!("  tampered run: {} optimisation(s), E = {:.10}", calls.get(), rescued.energy);
    assert_eq!(calls.get(), 2, "the check did not re-optimise");
    assert!((rescued.energy - clean.energy).abs() < 1.0e-8, "the re-optimised result moved: {} vs {}", rescued.energy, clean.energy);

    let mut off = options.clone();
    off.ci_root_check = false;
    calls.set(0);
    optimise_with_root_check(&rhf, eris, &off, |start, o| {
        calls.set(calls.get() + 1);
        let mut result = optimise(start, eris, o)?;
        result.state_energies[1] += 0.01;
        Ok(result)
    })?;
    assert_eq!(calls.get(), 1, "casscf_root_check = off still checked");
    Ok(())
}

/// An unconverged CI is reported (the flag used to be dropped).
#[test]
fn an_unconverged_ci_is_reported() -> Result<()> {
    let integrals = water_sector(2, 2)?;
    let method = CiMethod { basis: CiBasis::Csf, pspace: 0, root_check: false, pspace_preconditioner: false };
    let tight = DavidsonOptions { tolerance: 1.0e-12, max_iter: 1, ..DavidsonOptions::default() };
    let (_, report) = solve_ci(&integrals, 3, false, tight, method, None, 0.0, None)?;
    assert!(!report.converged, "one Davidson iteration cannot reach 1e-12");
    let (_, report) = solve_ci(&integrals, 3, false, DavidsonOptions::default(), method, None, 0.0, None)?;
    assert!(report.converged);
    Ok(())
}

/// The P-space preconditioner inverts `M - theta` exactly (`M` = `H_PP` on
/// the P space, the diagonal elsewhere), and a preconditioned CSF solve gives
/// the same roots as the diagonal one, in fewer iterations when the P space
/// is not the whole space.
#[test]
fn the_pspace_preconditioner_inverts_its_block_and_keeps_the_roots() -> Result<()> {
    use super::ci_csf::{solve_csf_operator, CsfHamiltonian};
    use super::ci_guess::csf_pspace;
    use super::ci_pspace_precondition::PSpacePreconditioner;

    let mut molecule = Molecule::new("2
N2
N 0.0 0.0 0.0
N 0.0 0.0 1.0977
").charge(0).multi(1).basis("cc-pvdz");
    let rhf = restricted_hartree_fock(
        &mut molecule,
        &RhfOptions { verbosity: 0, basis_representation: RhfBasisRepresentation::Spherical, ..RhfOptions::default() },
    )?;
    let resolved =
        AbInitioCasciActiveSpace::new((4..10).collect()).validate_and_resolve_rhf(rhf.molecular_orbitals.ncols(), rhf.occupied_orbitals)?;
    let integrals = build_common_orbital_active_space_hamiltonian(
        &rhf.molecular_orbitals,
        &rhf.core_hamiltonian,
        rhf.nuclear_repulsion_energy,
        rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap(),
        resolved,
        2048,
    )?
    .integrals;
    let mut hamiltonian = CsfHamiltonian::new(&integrals, 0)?;
    let basis = hamiltonian.basis_arc();
    let pspace = csf_pspace(&integrals, &basis, &hamiltonian.determinant_diagonal()?, 50)?;
    let (values, vectors) = pspace.eigensystem()?;
    let preconditioner = PSpacePreconditioner::new(&pspace, values, vectors, 1.0e-8);

    // (M - theta) v by its definition, then the preconditioner must return v
    let theta = -108.7;
    let diagonal = DavidsonOperator::diagonal(&hamiltonian)?;
    let n = basis.n_csf;
    let v = Array1::from_shape_fn(n, |i| ((i as f64 + 1.0) * 0.37).sin());
    let mut mv = Array1::from_shape_fn(n, |i| (diagonal[i] - theta) * v[i]);
    for (a, &i) in pspace.indices.iter().enumerate() {
        mv[i] = pspace.indices.iter().enumerate().map(|(b, &j)| pspace.hamiltonian[(a, b)] * v[j]).sum::<f64>() - theta * v[i];
    }
    let back = preconditioner.apply(&mv, &diagonal, theta);
    let worst = back.iter().zip(v.iter()).fold(0.0_f64, |w, (a, b)| w.max((a - b).abs()));
    println!("  P space {} of {} CSFs: max |(M - theta)^-1 (M - theta) v - v| = {worst:.2e}", pspace.indices.len(), n);
    assert!(worst < 1.0e-10);

    // Four roots: inside what a 53-CSF P space covers (with 8 roots, the 8th
    // singlet's symmetry is missing from this start -- the root probe's job,
    // not the preconditioner's), and no degenerate pair cut at the 4th.
    let roots = 4;
    let reference = projected_spectrum(&integrals, 0.0)?;
    let options = DavidsonOptions { tolerance: 1.0e-9, ..DavidsonOptions::default() };
    let guess = pspace.start_vectors(8)?;
    let (plain, _) = solve_csf_operator(&hamiltonian, &integrals, roots, false, options.clone(), Some(&guess))?;
    hamiltonian.set_preconditioner(preconditioner);
    let (preconditioned, _) = solve_csf_operator(&hamiltonian, &integrals, roots, false, options, Some(&guess))?;
    let error = |e: &[f64]| e.iter().zip(&reference).fold(0.0_f64, |w, (a, b)| w.max((a - b).abs()));
    println!(
        "  {roots} singlet roots from the P-space start: diagonal {} iterations (error {:.1e}), P-space preconditioner {} iterations (error {:.1e})",
        plain.iterations,
        error(&plain.energies),
        preconditioned.iterations,
        error(&preconditioned.energies)
    );
    assert!(error(&plain.energies) < 1.0e-8 && error(&preconditioned.energies) < 1.0e-8);
    assert!(preconditioned.iterations <= plain.iterations);
    Ok(())
}
