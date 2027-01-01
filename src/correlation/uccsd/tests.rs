//! Tests of the unrestricted CCSD.

use crate::correlation::ccsd::{closed_shell_ccsd, CcsdOptions};
use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfBasisRepresentation, RhfOptions};
use crate::molecule::Molecule;

use super::reference_spin_orbital::{reference_ccsd, spin_orbital_hamiltonian};

const WATER: &str = "3
water
O 0.000000 0.000000 0.117300
H 0.000000 0.757200 -0.469200
H 0.000000 -0.757200 -0.469200
";

fn rhf_options() -> RhfOptions {
    RhfOptions { verbosity: 0, basis_representation: RhfBasisRepresentation::Spherical, ..RhfOptions::default() }
}

/// The spin-orbital reference on a closed shell (alpha = beta orbitals)
/// reproduces the independently validated closed-shell CCSD.
#[test]
fn spin_orbital_reference_matches_closed_shell_ccsd() {
    let mut molecule = Molecule::new(WATER).charge(0).multi(1).basis("6-31g");
    let rhf = restricted_hartree_fock(&mut molecule, &rhf_options()).expect("RHF");
    let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().expect("packed AO ERIs");
    let n = rhf.occupied_orbitals;
    let h = spin_orbital_hamiltonian(
        &rhf.molecular_orbitals,
        &rhf.molecular_orbitals,
        &rhf.fock,
        &rhf.fock,
        n,
        n,
        1,
        eris,
    )
    .expect("spin-orbital Hamiltonian");
    let (energy, _, _) = reference_ccsd(&h, 200, 1.0e-11);
    let closed = closed_shell_ccsd(
        &rhf,
        &CcsdOptions {
            frozen_occupied_orbitals: 1,
            energy_threshold: 1.0e-11,
            amplitude_threshold: 1.0e-9,
            verbosity: 0,
            ..CcsdOptions::default()
        },
    )
    .expect("closed-shell CCSD");
    println!("  spin-orbital reference {energy:.12}  closed-shell CCSD {:.12}", closed.correlation_energy);
    assert!((energy - closed.correlation_energy).abs() < 1.0e-9);
}

const HYDROXYL: &str = "2
OH radical
O 0.000000 0.000000 0.000000
H 0.000000 0.000000 0.970000
";

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    }
}

/// Open-shell reference of the OH radical/6-31G, its Cholesky factors (1e-12)
/// and the spin-orbital Hamiltonian built from the same factors.
fn hydroxyl(rohf: bool, frozen: usize) -> (super::OpenShellReference, crate::integrals::cholesky_eri::CholeskyFactors, super::reference_spin_orbital::SpinOrbitalHamiltonian) {
    use crate::hamiltonian::hartree_fock::{build_packed_eris_for_reference, restricted_open_shell_hartree_fock, unrestricted_hartree_fock};
    use crate::integrals::cholesky_eri::full_pivoted::cholesky_from_packed;
    let mut molecule = Molecule::new(HYDROXYL).charge(0).multi(2).basis("6-31g");
    let options = rhf_options();
    let reference = if rohf {
        super::OpenShellReference::from_rohf(&restricted_open_shell_hartree_fock(&mut molecule, &options).expect("ROHF"))
    } else {
        super::OpenShellReference::from_uhf(&unrestricted_hartree_fock(&mut molecule, &options).expect("UHF"))
    };
    let eris = build_packed_eris_for_reference(&mut molecule, &options);
    let factors = cholesky_from_packed(&eris, 1.0e-12, 4000).expect("Cholesky");
    let h = super::reference_spin_orbital::spin_orbital_hamiltonian_from_factors(
        &reference.coefficients[0],
        &reference.coefficients[1],
        &reference.fock_ao[0],
        &reference.fock_ao[1],
        reference.electrons[0],
        reference.electrons[1],
        frozen,
        &factors,
    )
    .expect("spin-orbital Hamiltonian");
    (reference, factors, h)
}

/// Random amplitudes with the antisymmetry of the same-spin blocks.
fn random_amplitudes(o: [usize; 2], v: [usize; 2], seed: u64) -> super::amplitudes::Amplitudes {
    let mut random = Lcg(seed);
    let mut t = super::amplitudes::Amplitudes::zeros(o, v);
    for s in 0..2 {
        t.t1[s].iter_mut().for_each(|x| *x = 0.1 * random.next());
    }
    for (s, block) in [(0usize, &mut t.t2aa), (1, &mut t.t2bb)] {
        for i in 0..o[s] {
            for j in 0..i {
                for a in 0..v[s] {
                    for b in 0..a {
                        let x = 0.1 * random.next();
                        block[[i, j, a, b]] = x;
                        block[[j, i, a, b]] = -x;
                        block[[i, j, b, a]] = -x;
                        block[[j, i, b, a]] = x;
                    }
                }
            }
        }
    }
    t.t2ab.iter_mut().for_each(|x| *x = 0.1 * random.next());
    t
}

/// The spin blocks laid out over spin orbitals (alpha first in both the
/// occupied and the virtual range).
fn to_spin_orbital(t: &super::amplitudes::Amplitudes, o: [usize; 2], v: [usize; 2]) -> (ndarray::Array2<f64>, ndarray::Array4<f64>) {
    let (no, nv) = (o[0] + o[1], v[0] + v[1]);
    let mut t1 = ndarray::Array2::<f64>::zeros((no, nv));
    let mut t2 = ndarray::Array4::<f64>::zeros((no, no, nv, nv));
    for i in 0..o[0] {
        for a in 0..v[0] {
            t1[[i, a]] = t.t1[0][[i, a]];
        }
    }
    for i in 0..o[1] {
        for a in 0..v[1] {
            t1[[o[0] + i, v[0] + a]] = t.t1[1][[i, a]];
        }
    }
    for ((i, j, a, b), &x) in t.t2aa.indexed_iter() {
        t2[[i, j, a, b]] = x;
    }
    for ((i, j, a, b), &x) in t.t2bb.indexed_iter() {
        t2[[o[0] + i, o[0] + j, v[0] + a, v[0] + b]] = x;
    }
    for ((i, j, a, b), &x) in t.t2ab.indexed_iter() {
        let (big_j, big_b) = (o[0] + j, v[0] + b);
        t2[[i, big_j, a, big_b]] = x;
        t2[[big_j, i, big_b, a]] = x;
        t2[[i, big_j, big_b, a]] = -x;
        t2[[big_j, i, a, big_b]] = -x;
    }
    (t1, t2)
}

fn check_residual(rohf: bool) {
    // The stored ladder (4000 MB) and the factor-direct fallback (no
    // memory for the stored integrals).
    for memory in [4000, 0] {
        check_residual_with(rohf, memory);
    }
}

fn check_residual_with(rohf: bool, memory: usize) {
    let frozen = 1;
    let (reference, factors, h) = hydroxyl(rohf, frozen);
    let constants = super::residual::Constants::new(&reference, &factors, frozen, memory).expect("constants");
    assert_eq!(constants.stored_ladder.is_some(), memory > 0);
    let (o, v) = (constants.o(), constants.v());
    let t = random_amplitudes(o, v, 11);
    let mut times = super::residual::ResidualTimes::default();
    let omega = super::residual::residual(&constants, &t, &mut times);
    if let (Some(blocks), Some(ladder)) = (&constants.stored_blocks, &constants.stored_ladder) {
        // The rank-free residual on stored blocks against the factor-based one.
        let stored = super::residual_stored::residual_stored(&constants, blocks, ladder, &t, &mut times);
        let (x1, x2) = to_spin_orbital(&stored, o, v);
        let (y1, y2) = to_spin_orbital(&omega, o, v);
        let gap = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max);
        let (g1, g2) = (gap(x1.as_slice().unwrap(), y1.as_slice().unwrap()), gap(x2.as_slice().unwrap(), y2.as_slice().unwrap()));
        println!("  {} rank-free residual vs factor-based: max |dO1| = {g1:.2e}, max |dO2| = {g2:.2e}", reference.label);
        assert!(g1 < 1.0e-10 && g2 < 1.0e-10);
    }
    let (t1, t2) = to_spin_orbital(&t, o, v);
    let (r1, r2) = super::reference_spin_orbital::reference_residual(&h, &t1, &t2);
    let (expected1, expected2) = to_spin_orbital(&omega, o, v);
    let difference = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max);
    let d1 = difference(r1.as_slice().unwrap(), expected1.as_slice().unwrap());
    // Compare only the blocks the spin blocks define (the mapping writes all of them).
    let d2 = difference(r2.as_slice().unwrap(), expected2.as_slice().unwrap());
    let scale = r2.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    println!(
        "  {} residual ({} ladder): max |dO1| = {d1:.2e}, max |dO2| = {d2:.2e} (max |O2| = {scale:.2e})",
        reference.label,
        if memory > 0 { "stored" } else { "factor-direct" }
    );
    assert!(d1 < 1.0e-10 && d2 < 1.0e-10);
}

/// The dressed spin-blocked residual equals the spin-orbital Stanton–Gauss
/// residual for arbitrary amplitudes (UHF reference, same factors).
#[test]
fn dressed_residual_matches_spin_orbital_uhf() {
    check_residual(false);
}

/// The same with an ROHF reference, whose `f_ov` is not zero.
#[test]
fn dressed_residual_matches_spin_orbital_rohf() {
    check_residual(true);
}

/// Converged UCCSD equals the converged spin-orbital reference.
#[test]
fn converged_uccsd_matches_spin_orbital_reference() {
    for rohf in [false, true] {
        let frozen = 1;
        let (reference, factors, h) = hydroxyl(rohf, frozen);
        let options = super::UccsdOptions {
            frozen_occupied_orbitals: frozen,
            energy_threshold: 1.0e-11,
            amplitude_threshold: 1.0e-9,
            verbosity: 0,
            ..super::UccsdOptions::default()
        };
        let result = super::unrestricted_ccsd(&reference, &factors, &options).expect("UCCSD");
        let (expected, _, _) = reference_ccsd(&h, 300, 1.0e-11);
        println!(
            "  {}: UCCSD {:.12} ({} iterations)  spin-orbital reference {expected:.12}",
            reference.label, result.correlation_energy, result.iterations
        );
        assert!(result.converged);
        assert!((result.correlation_energy - expected).abs() < 1.0e-9);
    }
}

/// (T) of random amplitudes against the spin-orbital formula, in the
/// semicanonical orbitals of the reference, with the stored integral blocks
/// (4000 MB) and with blocks rebuilt from the factors (no memory).
fn check_triples(rohf: bool) {
    let frozen = 1;
    let (reference, factors, _) = hydroxyl(rohf, frozen);
    let reference = reference.semicanonical(frozen).expect("semicanonical orbitals");
    let h = super::reference_spin_orbital::spin_orbital_hamiltonian_from_factors(
        &reference.coefficients[0],
        &reference.coefficients[1],
        &reference.fock_ao[0],
        &reference.fock_ao[1],
        reference.electrons[0],
        reference.electrons[1],
        frozen,
        &factors,
    )
    .expect("spin-orbital Hamiltonian");
    for memory in [4000, 0] {
        let mut constants = super::residual::Constants::new(&reference, &factors, frozen, memory).expect("constants");
        assert_eq!(constants.stored_blocks.is_some(), memory > 0);
        // No stored blocks, but memory for the (T) itself.
        constants.max_memory_mb = 4000;
        let (o, v) = (constants.o(), constants.v());
        let t = random_amplitudes(o, v, 23);
        let (t1, t2) = to_spin_orbital(&t, o, v);
        let expected = super::reference_spin_orbital::reference_triples(&h, &t1, &t2);
        // All operands at once, one and two occupied orbitals per batch, and
        // GEMMs on small output blocks.
        for (batch, chunk) in [(0, 0), (1, 0), (2, 0), (0, 7), (2, 7)] {
            let settings = super::triples::TriplesSettings { workers: 2, batch, chunk, verbosity: 0 };
            let triples = super::triples::unrestricted_triples(&constants, &t, settings).expect("(T)");
            println!(
                "  {} (T) of random amplitudes ({} blocks, batch {batch} -> {:?} batches, chunk {chunk}): {:.14} (aaa {:.3e}, bbb {:.3e}, aab {:.3e}, bba {:.3e}), spin-orbital {expected:.14}",
                reference.label,
                if memory > 0 { "stored" } else { "rebuilt" },
                triples.batches,
                triples.energy,
                triples.by_spin_case[0],
                triples.by_spin_case[1],
                triples.by_spin_case[2],
                triples.by_spin_case[3]
            );
            assert!((triples.energy - expected).abs() < 1.0e-12 * expected.abs().max(1.0));
        }
    }
}

/// UHF: the four spin cases of (T) against the spin-orbital formula.
#[test]
fn triples_match_spin_orbital_reference_uhf() {
    check_triples(false);
}

/// ROHF (semicanonical, `f_ov != 0`): the same, with the `f_ia t_jk^bc` term.
#[test]
fn triples_match_spin_orbital_reference_rohf() {
    check_triples(true);
}

/// Converged UCCSD(T) equals the converged spin-orbital CCSD plus the
/// spin-orbital (T), for UHF and semicanonical ROHF.
#[test]
fn converged_uccsd_t_matches_spin_orbital_reference() {
    for rohf in [false, true] {
        let frozen = 1;
        let (reference, factors, _) = hydroxyl(rohf, frozen);
        let options = super::UccsdOptions {
            frozen_occupied_orbitals: frozen,
            energy_threshold: 1.0e-11,
            amplitude_threshold: 1.0e-9,
            triples: true,
            verbosity: 0,
            ..super::UccsdOptions::default()
        };
        let result = super::unrestricted_ccsd(&reference, &factors, &options).expect("UCCSD(T)");
        let semicanonical = reference.semicanonical(frozen).expect("semicanonical orbitals");
        let h = super::reference_spin_orbital::spin_orbital_hamiltonian_from_factors(
            &semicanonical.coefficients[0],
            &semicanonical.coefficients[1],
            &semicanonical.fock_ao[0],
            &semicanonical.fock_ao[1],
            semicanonical.electrons[0],
            semicanonical.electrons[1],
            frozen,
            &factors,
        )
        .expect("spin-orbital Hamiltonian");
        let (expected_ccsd, t1, t2) = reference_ccsd(&h, 300, 1.0e-12);
        let expected = super::reference_spin_orbital::reference_triples(&h, &t1, &t2);
        let triples = result.triples.expect("(T) requested").energy;
        println!(
            "  {}: UCCSD {:.12}, (T) {:.12}; spin-orbital CCSD {expected_ccsd:.12}, (T) {expected:.12}",
            reference.label, result.correlation_energy, triples
        );
        assert!((result.correlation_energy - expected_ccsd).abs() < 1.0e-9);
        assert!((triples - expected).abs() < 1.0e-9);
    }
}

/// A closed shell run as an unrestricted determinant: UCCSD(T) equals the
/// independently validated closed-shell CCSD(T) on the same factors.
#[test]
fn closed_shell_uccsd_t_matches_ccsd_t() {
    use crate::hamiltonian::hartree_fock::build_packed_eris_for_reference;
    use crate::integrals::cholesky_eri::full_pivoted::cholesky_from_packed;
    let mut molecule = Molecule::new(WATER).charge(0).multi(1).basis("6-31g");
    let options = rhf_options();
    let rhf = restricted_hartree_fock(&mut molecule, &options).expect("RHF");
    let n = rhf.occupied_orbitals;
    let reference = super::OpenShellReference {
        label: "UHF",
        coefficients: [rhf.molecular_orbitals.clone(), rhf.molecular_orbitals.clone()],
        fock_ao: [rhf.fock.clone(), rhf.fock.clone()],
        electrons: [n, n],
        total_energy: rhf.total_energy,
        converged: true,
    };
    let eris = build_packed_eris_for_reference(&mut molecule, &options);
    let factors = cholesky_from_packed(&eris, 1.0e-12, 4000).expect("Cholesky");
    let unrestricted = super::unrestricted_ccsd(
        &reference,
        &factors,
        &super::UccsdOptions {
            frozen_occupied_orbitals: 1,
            energy_threshold: 1.0e-11,
            amplitude_threshold: 1.0e-9,
            triples: true,
            verbosity: 0,
            ..super::UccsdOptions::default()
        },
    )
    .expect("UCCSD(T)");
    let closed = closed_shell_ccsd(
        &rhf,
        &CcsdOptions {
            frozen_occupied_orbitals: 1,
            energy_threshold: 1.0e-11,
            amplitude_threshold: 1.0e-9,
            perturbative_triples: true,
            verbosity: 0,
            ..CcsdOptions::default()
        },
    )
    .expect("closed-shell CCSD(T)");
    let (u, c) = (unrestricted.triples.expect("(T)").energy, closed.triples_correction.expect("(T)"));
    println!("  water/6-31G (T): unrestricted {u:.12}, closed-shell {c:.12}");
    assert!((u - c).abs() < 1.0e-8);
}

const PHENYL: &str = "11
phenyl radical
C 1.390000 0.000000 0.000000
C 0.695000 1.203775 0.000000
C -0.695000 1.203775 0.000000
C -1.390000 0.000000 0.000000
C -0.695000 -1.203775 0.000000
C 0.695000 -1.203775 0.000000
H 1.240000 2.147743 0.000000
H -1.240000 2.147743 0.000000
H -2.480000 0.000000 0.000000
H -1.240000 -2.147743 0.000000
H 1.240000 -2.147743 0.000000
";

/// Factor-based against rank-free residual on phenyl/cc-pVDZ (ROHF, Cholesky
/// 1e-10, frozen core 6), alternating in one process so that both see the
/// same power state of the machine.
#[test]
#[ignore]
fn phenyl_residual_ab_probe() {
    use crate::hamiltonian::hartree_fock::build_packed_eris_for_reference;
    use crate::integrals::cholesky_eri::full_pivoted::cholesky_from_packed;
    let mut molecule = Molecule::new(PHENYL).charge(0).multi(2).basis("cc-pvdz");
    let eris = build_packed_eris_for_reference(&mut molecule, &rhf_options());
    let factors = cholesky_from_packed(&eris, 1.0e-10, 16000).expect("Cholesky");
    residual_ab_probe(&mut molecule, &factors);
}

/// The same with RI factors (cc-pvdz-rifit, about 4 times the basis).
#[test]
#[ignore]
fn phenyl_residual_ab_probe_ri() {
    use crate::integrals::cholesky_eri::from_ri::ri_correlation_factors;
    let mut molecule = Molecule::new(PHENYL).charge(0).multi(2).basis("cc-pvdz");
    let factors = ri_correlation_factors(&molecule, "cc-pvdz-rifit", rhf_options().basis_representation).expect("RI factors");
    residual_ab_probe(&mut molecule, &factors);
}

fn residual_ab_probe(molecule: &mut Molecule, factors: &crate::integrals::cholesky_eri::CholeskyFactors) {
    use crate::hamiltonian::hartree_fock::restricted_open_shell_hartree_fock;
    use std::time::Instant;
    let reference = super::OpenShellReference::from_rohf(&restricted_open_shell_hartree_fock(molecule, &rhf_options()).expect("ROHF"));
    let constants = super::residual::Constants::new(&reference, factors, 6, 16000).expect("constants");
    let (o, v) = (constants.o(), constants.v());
    let mut t = super::amplitudes::Amplitudes::mp2(&constants.compound_coulomb(), &constants.fock_active);
    t.t1.iter_mut().for_each(|block| block.iter_mut().for_each(|x| *x += 0.002));
    println!("  rank {}, o {:?}, v {:?}", factors.rank(), o, v);
    let (blocks, ladder) = (constants.stored_blocks.as_ref().unwrap(), constants.stored_ladder.as_ref().unwrap());
    for round in 0..3 {
        for stored in [false, true] {
            let mut times = super::residual::ResidualTimes::default();
            let clock = Instant::now();
            let _ = if stored {
                super::residual_stored::residual_stored(&constants, blocks, ladder, &t, &mut times)
            } else {
                super::residual::residual(&constants, &t, &mut times)
            };
            println!(
                "  round {round} {:11} {:.3} s  (dressing {:.3}, singles+F {:.3}, hole-hole {:.3}, ladder {:.3}, rings {:.3})",
                if stored { "rank-free" } else { "factor-based" },
                clock.elapsed().as_secs_f64(),
                times.dressing,
                times.singles_and_fock,
                times.hole_hole,
                times.ladder,
                times.rings
            );
        }
    }
}

/// (T) variants alternating in one process on phenyl/cc-pVDZ (ROHF,
/// semicanonical, Cholesky 1e-10, frozen core 6), so that all see the same
/// power state: whole GEMM outputs, output blocks of 1 MB and 256 kB, and
/// forced batches of 5 occupied orbitals.
#[test]
#[ignore]
fn phenyl_triples_ab_probe() {
    use crate::hamiltonian::hartree_fock::{build_packed_eris_for_reference, restricted_open_shell_hartree_fock};
    use crate::integrals::cholesky_eri::full_pivoted::cholesky_from_packed;
    use std::time::Instant;
    let mut molecule = Molecule::new(PHENYL).charge(0).multi(2).basis("cc-pvdz");
    let options = rhf_options();
    let rohf = restricted_open_shell_hartree_fock(&mut molecule, &options).expect("ROHF");
    let reference = super::OpenShellReference::from_rohf(&rohf).semicanonical(6).expect("semicanonical orbitals");
    let eris = build_packed_eris_for_reference(&mut molecule, &options);
    let factors = cholesky_from_packed(&eris, 1.0e-10, 16000).expect("Cholesky");
    let mut constants = super::residual::Constants::new(&reference, &factors, 6, 16000).expect("constants");
    constants.stored_ladder = None;
    let mut t = super::amplitudes::Amplitudes::mp2(&constants.compound_coulomb(), &constants.fock_active);
    t.t1.iter_mut().for_each(|block| block.iter_mut().for_each(|x| *x += 0.002));
    let workers = rayon::current_num_threads();
    for round in 0..2 {
        for (batch, chunk) in [(0, 0), (0, 128 * 1024), (0, 32 * 1024), (5, 0)] {
            let clock = Instant::now();
            let r = super::triples::unrestricted_triples(&constants, &t, super::triples::TriplesSettings { workers, batch, chunk, verbosity: 0 }).expect("(T)");
            println!(
                "  round {round} batch {batch:>2} chunk {chunk:>6}: {:7.3} s (setup {:.3}, same-spin {:.3}, mixed {:.3}; GEMM {:.1}, energy step {:.1} core-s) batches {:?} E(T) {:.12}",
                clock.elapsed().as_secs_f64(),
                r.setup,
                r.same_spin,
                r.mixed_spin,
                r.gemm,
                r.energy_step,
                r.batches,
                r.energy
            );
        }
    }
}
