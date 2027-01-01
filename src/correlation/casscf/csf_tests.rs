//! The spin-adapted (CSF) CI, checked four ways:
//!
//! 1. CSF counts against Weyl's dimension formula;
//! 2. `T` against `S^2` itself: orthonormal columns, each an eigenvector with
//!    `S(S+1)` under the determinant CI's own [`SpinSquared`];
//! 3. CSF-CI roots against an independent spin-projected dense diagonalisation
//!    (eigenvectors of the dense `S^2` from LAPACK, `H` diagonalised inside);
//! 4. end to end: CASSCF in CSFs against the PySCF open-shell references the
//!    determinant CI is already validated on, and the CH2 singlet that the
//!    determinant CI without a shift misses.

use anyhow::Result;
use ndarray::{Array1, Array2};

use super::casci_reference::casci_at_reference_orbitals;
use super::ci::DirectCasHamiltonian;
use super::ci_csf::solve_csf_from;
use super::csf_basis::{csf_count, CsfBasis};
use super::driver::restricted_casscf;
use super::open_shell_tests::{options, reference, CH2, NH2};
use super::options::CiBasis;
use super::spin_blocks::SpinBlock;
use super::spin_penalty::{SpinPenalty, SpinSquared};
use super::spin_penalty_tests::water_cas_4_4;
use super::stability::StabilityAction;
use crate::correlation::casci::AbInitioCasciActiveSpace;
use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfBasisRepresentation, RhfOptions};
use crate::molecule::Molecule;
use crate::numeric::davidson::{DavidsonOperator, DavidsonOptions};
use crate::numeric::linalg::{Backend, LinAlg};

/// Weyl-Paldus: `N(n, N, S) = (2S+1)/(n+1) C(n+1, N/2 - S) C(n+1, N/2 + S + 1)`.
fn weyl(n: usize, electrons: usize, twice_spin: usize) -> usize {
    let binomial = |n: usize, r: usize| -> u128 {
        if r > n {
            return 0;
        }
        (0..r).fold(1_u128, |acc, i| acc * (n - i) as u128 / (i + 1) as u128)
    };
    let lower = (electrons - twice_spin) / 2;
    let upper = (electrons + twice_spin) / 2 + 1;
    ((twice_spin as u128 + 1) * binomial(n + 1, lower) * binomial(n + 1, upper) / (n as u128 + 1)) as usize
}

#[test]
fn csf_counts_match_weyl() -> Result<()> {
    // genealogical count per open-shell number
    assert_eq!((csf_count(0, 0), csf_count(2, 0), csf_count(4, 0), csf_count(6, 0)), (1, 1, 2, 5));
    assert_eq!((csf_count(3, 1), csf_count(3, 3), csf_count(4, 2)), (2, 1, 3));
    println!("  {:>10} {:>6} {:>6} {:>10} {:>10}", "space", "M_s", "S", "CSFs", "Weyl");
    for &(n, n_alpha, n_beta) in &[(10, 5, 5), (6, 3, 3), (6, 4, 2), (6, 3, 2), (8, 5, 3)] {
        let mut total = 0;
        let twice_projection = n_alpha - n_beta;
        for twice_spin in (twice_projection..=(n_alpha + n_beta).min(2 * n - n_alpha - n_beta)).step_by(2) {
            let basis = CsfBasis::build(n, n_alpha, n_beta, twice_spin)?;
            let expected = weyl(n, n_alpha + n_beta, twice_spin);
            println!(
                "  {:>10} {:>6.1} {:>6.1} {:>10} {:>10}",
                format!("CAS({},{})", n_alpha + n_beta, n),
                twice_projection as f64 / 2.0,
                twice_spin as f64 / 2.0,
                basis.n_csf,
                expected
            );
            assert_eq!(basis.n_csf, expected, "CAS({},{}) 2S = {twice_spin}", n_alpha + n_beta, n);
            total += basis.n_csf;
            if twice_spin == twice_projection {
                assert!(basis.n_determinants > basis.n_csf || basis.n_determinants == basis.n_csf);
            }
        }
        // every spin S >= |M_s| together spans the whole sector
        let determinants = CsfBasis::build(n, n_alpha, n_beta, twice_projection)?.n_determinants;
        assert_eq!(total, determinants, "the spins do not add up to the M_s sector");
    }
    // the case the CASSCF docs quote
    assert_eq!(CsfBasis::build(10, 5, 5, 0)?.n_csf, 19_404);
    Ok(())
}

/// Dense `T` from unit CSF vectors.
fn dense_transform(basis: &CsfBasis) -> Array2<f64> {
    let mut t = Array2::<f64>::zeros((basis.n_determinants, basis.n_csf));
    for k in 0..basis.n_csf {
        let mut unit = vec![0.0; basis.n_csf];
        unit[k] = 1.0;
        t.column_mut(k).assign(&Array1::from(basis.to_determinants(&unit)));
    }
    t
}

#[test]
fn csf_columns_are_orthonormal_spin_eigenvectors() -> Result<()> {
    println!("  {:>10} {:>6} {:>6} {:>6} {:>12} {:>12} {:>12}", "space", "M_s", "S", "CSFs", "|T^T T - 1|", "|S^2 T - sT|", "|T^T x-T^T|");
    for &(n, n_alpha, n_beta) in &[(6, 3, 3), (6, 4, 2), (6, 3, 2), (5, 4, 1)] {
        let s2 = SpinSquared::new(n, n_alpha, n_beta)?;
        let twice_projection = n_alpha - n_beta;
        for twice_spin in (twice_projection..=(n_alpha + n_beta).min(2 * n - n_alpha - n_beta)).step_by(2) {
            let basis = CsfBasis::build(n, n_alpha, n_beta, twice_spin)?;
            let t = dense_transform(&basis);
            let gram = t.t().dot(&t);
            let orthonormality = gram.indexed_iter().fold(0.0_f64, |w, ((i, j), v)| w.max((v - if i == j { 1.0 } else { 0.0 }).abs()));
            let s = twice_spin as f64 / 2.0;
            let mut eigen = 0.0_f64;
            for k in 0..basis.n_csf {
                let column = t.column(k).to_vec();
                let applied = s2.apply(&column);
                for (a, c) in applied.iter().zip(&column) {
                    eigen = eigen.max((a - s * (s + 1.0) * c).abs());
                }
            }
            // to_csfs is the transpose of to_determinants
            let x: Vec<f64> = (0..basis.n_determinants).map(|i| ((i as f64 + 0.3) * 0.71).cos()).collect();
            let via_transpose = t.t().dot(&Array1::from(x.clone()));
            let transpose = Array1::from(basis.to_csfs(&x))
                .iter()
                .zip(via_transpose.iter())
                .fold(0.0_f64, |w, (a, b)| w.max((a - b).abs()));
            println!(
                "  {:>10} {:>6.1} {:>6.1} {:>6} {:>12.2e} {:>12.2e} {:>12.2e}",
                format!("CAS({},{})", n_alpha + n_beta, n),
                twice_projection as f64 / 2.0,
                s,
                basis.n_csf,
                orthonormality,
                eigen,
                transpose
            );
            assert!(orthonormality < 1.0e-12, "T^T T != 1");
            assert!(eigen < 1.0e-12, "a CSF is not an S^2 eigenvector");
            assert!(transpose < 1.0e-12, "to_csfs is not T^T");
        }
    }
    Ok(())
}

/// Lowest eigenvalues of `H` inside the `S(S+1)` eigenspace of the dense
/// `S^2` (LAPACK eigenvectors; nothing from the CSF construction).
fn spin_projected_spectrum(integrals: &crate::correlation::xtb_correlation_methods::casci::ActiveSpaceIntegrals, spin: f64) -> Result<Vec<f64>> {
    let hamiltonian = DirectCasHamiltonian::new(integrals)?;
    let s2 = SpinSquared::new(integrals.n_orbitals, integrals.n_alpha, integrals.n_beta)?;
    let n = hamiltonian.dimension();
    let mut h = Array2::<f64>::zeros((n, n));
    let mut s = Array2::<f64>::zeros((n, n));
    for k in 0..n {
        let mut unit = Array1::<f64>::zeros(n);
        unit[k] = 1.0;
        h.column_mut(k).assign(&DavidsonOperator::apply(&hamiltonian, &unit)?);
        s.column_mut(k).assign(&Array1::from(s2.apply(unit.as_slice().unwrap())));
    }
    let linalg = LinAlg::new(Backend::Auto)?;
    let (values, vectors) = linalg.eigh(&s)?;
    let keep: Vec<usize> = (0..n).filter(|&k| (values[k] - spin * (spin + 1.0)).abs() < 1.0e-8).collect();
    let mut p = Array2::<f64>::zeros((n, keep.len()));
    for (j, &k) in keep.iter().enumerate() {
        p.column_mut(j).assign(&vectors.column(k));
    }
    let projected = p.t().dot(&h).dot(&p);
    let (energies, _) = linalg.eigh(&projected)?;
    Ok(energies.to_vec())
}

#[test]
fn csf_roots_equal_the_spin_projected_dense_spectrum() -> Result<()> {
    let water = water_cas_4_4()?;
    // Start from the whole space: from the default 8 lowest-diagonal vectors
    // Davidson (CSF and shifted determinants alike) never reaches doublet
    // roots 3-4 of this C2v space, whose symmetry is absent from the start
    // vectors. That is a property of the guess, not of the basis.
    let options = DavidsonOptions { tolerance: 1.0e-11, initial_subspace: 36, ..DavidsonOptions::default() };
    let mut worst = 0.0_f64;
    println!("  {:>8} {:>5} {:>5} {:>18} {:>18} {:>10} {:>9}", "sector", "S", "root", "CSF CI", "dense projected", "diff", "<S^2>");
    // (n_alpha, n_beta, S): singlets and triplets at M_s = 0, the same
    // triplets from M_s = 1, the quintet; then an odd-electron space.
    for &(n_alpha, n_beta, spin, roots) in &[(2, 2, 0.0, 5), (2, 2, 1.0, 4), (3, 1, 1.0, 4), (2, 2, 2.0, 1), (2, 1, 0.5, 4), (2, 1, 1.5, 2)] {
        let mut integrals = water.clone();
        integrals.n_alpha = n_alpha;
        integrals.n_beta = n_beta;
        let reference = spin_projected_spectrum(&integrals, spin)?;
        let solved = solve_csf_from(&integrals, roots, false, options.clone(), spin, None)?;
        let s2 = SpinSquared::new(integrals.n_orbitals, n_alpha, n_beta)?;
        for r in 0..roots {
            let expectation = s2.expectation(&solved.vectors.column(r).to_vec());
            let diff = solved.energies[r] - reference[r];
            println!(
                "  {:>8} {:>5.1} {:>5} {:>18.12} {:>18.12} {:>10.1e} {:>9.6}",
                format!("({n_alpha},{n_beta})"),
                spin,
                r,
                solved.energies[r],
                reference[r],
                diff,
                expectation
            );
            worst = worst.max(diff.abs());
            assert!((expectation - spin * (spin + 1.0)).abs() < 1.0e-10, "root {r} has <S^2> {expectation}");
        }
    }
    assert!(worst < 1.0e-9, "CSF CI differs from the projected spectrum by {worst:.2e}");
    Ok(())
}

/// The PySCF open-shell CASSCF references (`open_shell_tests`), now with the
/// CI in CSFs and no `S^2` penalty at all.
#[test]
fn csf_casscf_matches_pyscf_for_a_triplet_a_doublet_and_a_quartet() -> Result<()> {
    let cases: [(&str, &str, usize, Vec<usize>, Option<(usize, usize)>, StabilityAction, f64, f64); 3] = [
        ("CH2 3B1 CAS(6,6)", CH2, 3, (1..7).collect(), None, StabilityAction::Off, -38.960510806337, 2.0),
        ("NH2 2B1 CAS(5,4)", NH2, 2, (2..6).collect(), None, StabilityAction::Restart, -55.584137921927, 0.75),
        ("NH2 quartet CAS(5,4)", NH2, 2, (2..6).collect(), Some((4, 1)), StabilityAction::Restart, -55.297077890178, 3.75),
    ];
    println!("  {:>22} {:>18} {:>18} {:>9} {:>9}", "case", "CSF CASSCF", "PySCF", "diff", "<S^2>");
    for (label, xyz, multiplicity, active, sector, stability, pyscf, spin_squared) in cases {
        let (rhf, space, _) = reference(xyz, multiplicity, active, sector)?;
        let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
        let mut csf = options(space, stability);
        csf.ci_basis = CiBasis::Csf;
        csf.spin_penalty = None;
        let result = restricted_casscf(&rhf, eris, &csf)?;
        println!(
            "  {:>22} {:>18.10} {:>18.10} {:>9.1e} {:>9.6}",
            label,
            result.energy,
            pyscf,
            result.energy - pyscf,
            result.state_spin_squared[0]
        );
        assert!((result.energy - pyscf).abs() < 1.0e-7, "{label}: CASSCF energy");
        assert!((result.state_spin_squared[0] - spin_squared).abs() < 1.0e-10, "{label}: <S^2>");
    }
    Ok(())
}

/// Three doublet roots of NH2 CAS(5,4) at the ROHF orbitals, against PySCF
/// (`pyscf_open_shell_multiroot_refs.py`).
#[test]
fn csf_casci_matches_pyscf_for_three_doublet_roots() -> Result<()> {
    let (rhf, space, _) = reference(NH2, 2, (2..6).collect(), None)?;
    let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let mut csf = options(space, StabilityAction::Off);
    csf.state_weights = vec![1.0 / 3.0; 3];
    csf.ci_basis = CiBasis::Csf;
    csf.spin_penalty = None;
    let result = casci_at_reference_orbitals(&rhf, eris, &csf)?;
    let pyscf = [-55.563365147151, -55.471775606559, -55.292583515449];
    for (root, expected) in pyscf.iter().enumerate() {
        let energy = result.state_energies[root];
        println!("  root {root}: CSF {energy:.10}  PySCF {expected:.10}  diff {:+.1e}  <S^2> {:.6}", energy - expected, result.state_spin_squared[root]);
        assert!((energy - expected).abs() < 5.0e-8);
        assert!((result.state_spin_squared[root] - 0.75).abs() < 1.0e-10);
    }
    Ok(())
}

/// CH2 singlet CAS(6,6): the lowest `M_s = 0` root is the triplet, so the
/// determinant CI without a shift converges to it. In CSFs the triplet is not
/// in the space; the CSF CASSCF must equal the shifted determinant one.
#[test]
fn csf_casscf_finds_the_ch2_singlet_without_a_shift() -> Result<()> {
    let mut molecule = Molecule::new(CH2).charge(0).multi(1).basis("cc-pvdz");
    let rhf = restricted_hartree_fock(
        &mut molecule,
        &RhfOptions { verbosity: 0, basis_representation: RhfBasisRepresentation::Spherical, ..RhfOptions::default() },
    )?;
    let space = AbInitioCasciActiveSpace::new((1..7).collect());
    let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let mut free = options(space.clone(), StabilityAction::Off);
    free.spin_penalty = None;
    free.ci_basis = CiBasis::Determinants;
    let mut shifted = options(space.clone(), StabilityAction::Off);
    shifted.spin_penalty = Some(SpinPenalty::default());
    shifted.ci_basis = CiBasis::Determinants;
    let mut csf = options(space, StabilityAction::Off);
    csf.spin_penalty = None;
    csf.ci_basis = CiBasis::Csf;
    println!("  {:>28} {:>18} {:>9} {:>9}", "CI", "E(CASSCF)", "<S^2>", "seconds");
    let mut results = Vec::new();
    for (label, options) in [("determinants, no shift", &free), ("determinants + S^2 shift", &shifted), ("CSF (singlet)", &csf)] {
        let start = std::time::Instant::now();
        let result = restricted_casscf(&rhf, eris, options)?;
        println!("  {:>28} {:>18.10} {:>9.6} {:>9.2}", label, result.energy, result.state_spin_squared[0], start.elapsed().as_secs_f64());
        results.push(result);
    }
    assert!(results[0].state_spin_squared[0] > 1.0, "the unshifted determinant CI did not drift to the triplet; the test proves nothing");
    assert!(results[2].state_spin_squared[0].abs() < 1.0e-10, "the CSF CASSCF is not a singlet");
    assert!((results[2].energy - results[1].energy).abs() < 1.0e-8, "CSF {} vs shifted determinants {}", results[2].energy, results[1].energy);
    Ok(())
}


/// Singlets and triplets averaged together (ORCA `mult 1,3`): one CI per
/// multiplicity in the same orbitals. In CSFs each block holds only its own
/// spin; the result must equal the penalised determinant blocks.
#[test]
fn csf_singlet_triplet_state_average_matches_penalised_determinants() -> Result<()> {
    let mut molecule = Molecule::new(CH2).charge(0).multi(1).basis("cc-pvdz");
    let rhf = restricted_hartree_fock(
        &mut molecule,
        &RhfOptions { verbosity: 0, basis_representation: RhfBasisRepresentation::Spherical, ..RhfOptions::default() },
    )?;
    let space = AbInitioCasciActiveSpace::new((1..7).collect());
    let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let blocks = SpinBlock::from_orca(&[1, 3], &[2, 2], &[1.0, 1.0])?;
    let mut determinants = options(space.clone(), StabilityAction::Off);
    determinants.spin_blocks = blocks.clone();
    determinants.spin_penalty = Some(SpinPenalty::default());
    determinants.ci_basis = CiBasis::Determinants;
    let mut csf = options(space, StabilityAction::Off);
    csf.spin_blocks = blocks;
    csf.spin_penalty = None;
    csf.ci_basis = CiBasis::Csf;
    let reference = restricted_casscf(&rhf, eris, &determinants)?;
    let result = restricted_casscf(&rhf, eris, &csf)?;
    println!("  {:>6} {:>18} {:>18} {:>9} {:>9}", "state", "det + shift", "CSF", "diff", "<S^2>");
    for (k, (e_det, e_csf)) in reference.state_energies.iter().zip(&result.state_energies).enumerate() {
        println!("  {:>6} {:>18.10} {:>18.10} {:>9.1e} {:>9.6}", k, e_det, e_csf, e_csf - e_det, result.state_spin_squared[k]);
        assert!((e_csf - e_det).abs() < 1.0e-8, "state {k}");
    }
    println!("  averaged: det + shift {:.10}  CSF {:.10}", reference.energy, result.energy);
    assert!((result.energy - reference.energy).abs() < 1.0e-8);
    for (k, expected) in [0.0, 0.0, 2.0, 2.0].iter().enumerate() {
        assert!((result.state_spin_squared[k] - expected).abs() < 1.0e-10, "state {k} <S^2>");
    }
    Ok(())
}

/// CI-only timing at fixed orbitals (release, 8 cores):
/// `cargo test --release --lib csf_ci_speed -- --ignored --nocapture`.
/// N2/cc-pVDZ at RHF orbitals, CAS(10,10) and CAS(12,12), singlet and
/// triplet, one and four roots; determinants without and with the `S^2`
/// shift against CSFs, cold start, Davidson tolerance 1e-8.
#[test]
#[ignore]
fn csf_ci_speed_benchmark() -> Result<()> {
    use super::ci::solve_direct;
    use super::spin_penalty::solve_direct_with_spin_penalty;
    use crate::correlation::casci::common::build_common_orbital_active_space_hamiltonian;
    let mut molecule = Molecule::new("2
N2
N 0.0 0.0 0.0
N 0.0 0.0 1.0977
").charge(0).multi(1).basis("cc-pvdz");
    let rhf = restricted_hartree_fock(
        &mut molecule,
        &RhfOptions { verbosity: 0, basis_representation: RhfBasisRepresentation::Spherical, ..RhfOptions::default() },
    )?;
    let options = DavidsonOptions { tolerance: 1.0e-8, ..DavidsonOptions::default() };
    println!(
        "  {:>10} {:>4} {:>5} {:>26} {:>9} {:>5} {:>9} {:>9} {:>18} {:>9}",
        "space", "S", "roots", "CI", "dim", "iter", "wall s", "ms/iter", "E(root 0)", "<S^2>"
    );
    for (label, active) in [("CAS(10,10)", (2..12).collect::<Vec<_>>()), ("CAS(12,12)", (1..13).collect())] {
        let resolved = AbInitioCasciActiveSpace::new(active).validate_and_resolve_rhf(rhf.molecular_orbitals.ncols(), rhf.occupied_orbitals)?;
        let prepared = build_common_orbital_active_space_hamiltonian(
            &rhf.molecular_orbitals,
            &rhf.core_hamiltonian,
            rhf.nuclear_repulsion_energy,
            rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap(),
            resolved,
            8000,
        )?;
        for spin in [0.0_f64, 1.0] {
            let mut integrals = prepared.integrals.clone();
            let electrons = integrals.n_alpha + integrals.n_beta;
            integrals.n_alpha = (electrons + 2 * spin as usize) / 2;
            integrals.n_beta = (electrons - 2 * spin as usize) / 2;
            let s2 = SpinSquared::new(integrals.n_orbitals, integrals.n_alpha, integrals.n_beta)?;
            for roots in [1, 4, 5] {
                let kinds: &[&str] = if std::env::var("CSF_BENCH_CSF_ONLY").is_ok() {
                    &["CSF", "CSF, P space", "CSF, P space + precond", "CSF, P space + precond + probe"]
                } else {
                    &["determinants", "determinants + S^2 shift", "CSF", "CSF, P space", "CSF, P space + precond", "CSF, P space + precond + probe"]
                };
                for &kind in kinds {
                    let start = std::time::Instant::now();
                    let (solved, dimension) = match kind {
                        "determinants" => {
                            let s = solve_direct(&integrals, roots, false, options.clone())?;
                            let d = s.vectors.nrows();
                            (s, d)
                        }
                        "determinants + S^2 shift" => {
                            let s = solve_direct_with_spin_penalty(
                                &integrals,
                                roots,
                                false,
                                options.clone(),
                                SpinPenalty { shift: 0.2, target_spin: Some(spin) },
                                None,
                            )?;
                            let d = s.vectors.nrows();
                            (s, d)
                        }
                        "CSF" => {
                            let s = solve_csf_from(&integrals, roots, false, options.clone(), spin, None)?;
                            let d = CsfBasis::cached(integrals.n_orbitals, integrals.n_alpha, integrals.n_beta, (2.0 * spin) as usize)?.n_csf;
                            (s, d)
                        }
                        _ => {
                            use super::ci_solve::solve_ci;
                            use super::options::CiMethod;
                            let method = CiMethod {
                                basis: CiBasis::Csf,
                                pspace: 400,
                                root_check: kind.ends_with("probe"),
                                pspace_preconditioner: kind.contains("precond"),
                            };
                            let (s, report) = solve_ci(&integrals, roots, false, options.clone(), method, None, spin, None)?;
                            println!(
                                "  {:>10} {:>4} {:>5} {:>26}   P space {} CSFs {:.3} s, probe P {} CSFs {:.3} s, probe total {:.3} s (lowest outside {:?}), recovered {}, roots {:?}",
                                "", "", "", "",
                                report.pspace.map_or(0, |p| p.dimension),
                                report.pspace.map_or(0.0, |p| p.seconds),
                                report.probe_pspace.map_or(0, |p| p.dimension),
                                report.probe_pspace.map_or(0.0, |p| p.seconds),
                                report.probe_seconds,
                                report.probes.iter().map(|e| format!("{e:.6}")).collect::<Vec<_>>(),
                                report.recovered,
                                s.energies.iter().map(|e| format!("{e:.6}")).collect::<Vec<_>>()
                            );
                            let d = CsfBasis::cached(integrals.n_orbitals, integrals.n_alpha, integrals.n_beta, (2.0 * spin) as usize)?.n_csf;
                            (s, d)
                        }
                    };
                    let seconds = start.elapsed().as_secs_f64();
                    println!(
                        "  {:>10} {:>4.1} {:>5} {:>26} {:>9} {:>5} {:>9.3} {:>9.1} {:>18.10} {:>9.5}",
                        label,
                        spin,
                        roots,
                        kind,
                        dimension,
                        solved.iterations,
                        seconds,
                        1.0e3 * seconds / solved.iterations.max(1) as f64,
                        solved.energies[0],
                        s2.expectation(&solved.vectors.column(0).to_vec())
                    );
                }
            }
        }
    }
    Ok(())
}
