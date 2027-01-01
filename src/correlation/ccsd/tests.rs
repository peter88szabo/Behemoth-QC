//! Closed-shell CCSD tests.
//!
//! The amplitude update is checked against an independent formulation
//! (`reference_residual.rs`, PySCF's rccsd/Hirata form) on arbitrary
//! amplitudes, with canonical and with rotated (non-canonical, `f_ov != 0`)
//! orbitals, so every term is exercised before any converged energy is
//! compared. The converged energy is then compared with QuAcK.

use ndarray::{s, Array2, Array4};

use super::driver::closed_shell_ccsd;
use super::integrals::{CcsdIntegrals, RawBlocks};
use super::ladder::{Ladder, PackedLadder};
use super::options::CcsdOptions;
use super::reference_residual::reference_update;
use super::residual::update_amplitudes;
use super::timings::CcsdTimings;
use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfOptions, RhfResult};
use crate::integrals::ao_to_mo::transform_ao_eri_block_with_memory;
use crate::molecule::Molecule;

const WATER: &str = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";

/// QuAcK's `tests/feather_bench.py` water (Angstrom).
const QUACK_WATER: &str = "3
water
O 0.0000 0.0000 0.0000
H 0.7571 0.0000 0.5861
H -0.7571 0.0000 0.5861
";

fn rhf(xyz: &str, basis: &str) -> RhfResult {
    let mut molecule = Molecule::new(xyz).charge(0).multi(1).basis(basis);
    molecule
        .hartree_fock_closed_shell(&RhfOptions {
            verbosity: 0,
            basis_representation: RhfBasisRepresentation::Spherical,
            ..RhfOptions::default()
        })
        .expect("RHF")
}

/// Active Fock matrix and full active `(pq|rs)` for orbitals `coefficients`.
fn full_active(reference: &RhfResult, coefficients: &Array2<f64>, frozen: usize) -> (Array2<f64>, Array4<f64>) {
    let n = coefficients.ncols();
    let active = coefficients.slice(s![.., frozen..]);
    let fock = active.t().dot(&reference.fock).dot(&active);
    let eris = reference.packed_ao_electron_repulsion_integrals.as_ref().expect("packed ERIs");
    let eri = transform_ao_eri_block_with_memory(eris, coefficients, frozen..n, frozen..n, frozen..n, frozen..n, 4000)
        .expect("transform");
    (fock, eri)
}

fn integrals_from_full(fock: &Array2<f64>, eri: &Array4<f64>, o: usize) -> CcsdIntegrals {
    let v = fock.nrows() - o;
    let raw = RawBlocks {
        fock: fock.clone(),
        oooo: eri.slice(s![..o, ..o, ..o, ..o]).to_owned(),
        ovoo: eri.slice(s![..o, o.., ..o, ..o]).to_owned(),
        ovov: eri.slice(s![..o, o.., ..o, o..]).to_owned(),
        oovv: eri.slice(s![..o, ..o, o.., o..]).to_owned(),
        vovv: eri.slice(s![o.., ..o, o.., o..]).to_owned(),
    };
    CcsdIntegrals::assemble(raw, o, Ladder::Stored(PackedLadder::from_packed(v, &packed_vvvv(eri, o))))
}

/// `(xy|zw)` over virtual `x >= y`, `z >= w`.
fn packed_vvvv(eri: &Array4<f64>, o: usize) -> Vec<f64> {
    let v = eri.dim().0 - o;
    let pairs: Vec<(usize, usize)> = (0..v).flat_map(|x| (0..=x).map(move |y| (x, y))).collect();
    let mut packed = Vec::with_capacity(pairs.len() * pairs.len());
    for &(x, y) in &pairs {
        for &(z, w) in &pairs {
            packed.push(eri[[o + x, o + y, o + z, o + w]]);
        }
    }
    packed
}

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    }
}

/// Arbitrary amplitudes with the closed-shell symmetry `t_ij^ab = t_ji^ba`.
fn random_amplitudes(o: usize, v: usize, seed: u64) -> (Array2<f64>, Array4<f64>) {
    let mut random = Lcg(seed);
    let t1 = Array2::from_shape_fn((o, v), |_| 0.1 * random.next());
    let mut t2 = Array4::<f64>::zeros((o, o, v, v));
    for i in 0..o {
        for j in 0..=i {
            for a in 0..v {
                for b in 0..v {
                    let value = 0.1 * random.next();
                    t2[[i, j, a, b]] = value;
                    t2[[j, i, b, a]] = value;
                }
            }
        }
    }
    (t1, t2)
}

fn max_difference<D: ndarray::Dimension>(a: &ndarray::Array<f64, D>, b: &ndarray::Array<f64, D>) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

fn compare_with_reference(fock: &Array2<f64>, eri: &Array4<f64>, o: usize, seed: u64) {
    let ints = integrals_from_full(fock, eri, o);
    let (t1, t2) = random_amplitudes(o, fock.nrows() - o, seed);
    let mut timings = CcsdTimings::default();
    let (fast_t1, fast_t2) = update_amplitudes(&ints, &t1, &t2, &mut timings);
    let (ref_t1, ref_t2) = reference_update(fock, eri, o, &t1, &t2);
    let (d1, d2) = (max_difference(&fast_t1, &ref_t1), max_difference(&fast_t2, &ref_t2));
    println!(
        "  max |t1 - ref| = {d1:.2e} (|t1| max {:.3}),  max |t2 - ref| = {d2:.2e} (|t2| max {:.3})",
        ref_t1.iter().fold(0.0f64, |m, x| m.max(x.abs())),
        ref_t2.iter().fold(0.0f64, |m, x| m.max(x.abs()))
    );
    assert!(d1 < 1.0e-10 && d2 < 1.0e-10, "t1 {d1:.2e}, t2 {d2:.2e}");
}

/// `L_ij^ab = sum_cd (ac|bd) tau_ij^cd` over packed pairs against the plain sum.
#[test]
fn packed_ladder_matches_the_plain_sum() {
    let reference = rhf(WATER, "6-31g");
    let (fock, eri) = full_active(&reference, &reference.molecular_orbitals, 1);
    let o = reference.occupied_orbitals - 1;
    let v = fock.nrows() - o;
    let ladder = PackedLadder::from_packed(v, &packed_vvvv(&eri, o));
    let (t1, t2) = random_amplitudes(o, v, 7);
    let tau = super::intermediates::form_tau(&t1, &t2, 1.0);
    let packed = ladder.apply(&tau);
    let mut plain = Array4::<f64>::zeros((o, o, v, v));
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    let mut sum = 0.0;
                    for c in 0..v {
                        for d in 0..v {
                            sum += eri[[o + a, o + c, o + b, o + d]] * tau[[i, j, c, d]];
                        }
                    }
                    plain[[i, j, a, b]] = sum;
                }
            }
        }
    }
    let difference = max_difference(&packed, &plain);
    assert!(difference < 1.0e-12, "ladder differs by {difference:.2e}");
}

/// Independent Hirata-form update on the *returned* T1 and T2, with
/// symmetry-related doubles counted explicitly. This checks both a
/// rejected early iterate and a converged water/STO-3G state.
#[test]
fn returned_residual_matches_independent_full_equations() {
    let reference = rhf(WATER, "sto-3g");
    let (fock, eri) = full_active(&reference, &reference.molecular_orbitals, 1);
    let mut energies = Vec::new();
    for depth in [0, 8] {
        for limit in [2, 100] {
            let options = CcsdOptions {
                max_iterations: limit,
                diis_depth: depth,
                frozen_occupied_orbitals: 1,
                energy_threshold: 1.0e-11,
                amplitude_threshold: 1.0e-9,
                verbosity: 0,
                ..Default::default()
            };
            let r = closed_shell_ccsd(&reference, &options).unwrap();
            let (j1, j2) = reference_update(&fock, &eri, r.active_occupied_orbitals, &r.t1, &r.t2);
            let norm = j1.iter().zip(&r.t1).chain(j2.iter().zip(&r.t2))
                .map(|(new, old)| (new - old).powi(2)).sum::<f64>().sqrt();
            assert!((r.amplitude_residual_norm - norm).abs() < 1e-13);
            assert_eq!(r.converged, limit > 2);
            if r.converged {
                assert!(norm < options.amplitude_threshold);
                energies.push(r.correlation_energy);
            }
        }
    }
    assert!((energies[0] - energies[1]).abs() < 1.0e-10);
}

/// Canonical RHF orbitals, frozen 1s, water/6-31G (o = 4, v = 8).
#[test]
fn update_matches_rccsd_formulation_canonical() {
    let reference = rhf(WATER, "6-31g");
    let (fock, eri) = full_active(&reference, &reference.molecular_orbitals, 1);
    compare_with_reference(&fock, &eri, reference.occupied_orbitals - 1, 11);
}

/// Orbitals rotated by `exp(K)` across all spaces: `f_ov`, off-diagonal
/// `f_oo` and `f_vv` all nonzero, which canonical orbitals never test.
#[test]
fn update_matches_rccsd_formulation_non_canonical() {
    let reference = rhf(WATER, "6-31g");
    let n = reference.molecular_orbitals.ncols();
    let mut random = Lcg(3);
    let mut generator = Array2::<f64>::zeros((n, n));
    for p in 0..n {
        for q in 0..p {
            let value = 0.15 * random.next();
            generator[[p, q]] = value;
            generator[[q, p]] = -value;
        }
    }
    let mut rotation = Array2::<f64>::eye(n);
    let mut term = Array2::<f64>::eye(n);
    for order in 1..30 {
        term = term.dot(&generator) / order as f64;
        rotation += &term;
    }
    let coefficients = reference.molecular_orbitals.dot(&rotation);
    let (fock, eri) = full_active(&reference, &coefficients, 1);
    let o = reference.occupied_orbitals - 1;
    assert!(fock.slice(s![..o, o..]).iter().any(|f| f.abs() > 1.0e-3), "rotation should give f_ov != 0");
    compare_with_reference(&fock, &eri, o, 23);
}

/// QuAcK `tests/feather_bench.py`: water/cc-pVDZ, all electrons, spherical.
#[test]
fn water_cc_pvdz_all_electron_matches_quack() {
    let reference = rhf(QUACK_WATER, "cc-pvdz");
    let electronic = reference.total_energy - reference.nuclear_repulsion_energy;
    println!("  RHF electronic {electronic:.12} (QuAcK -85.219358175018)");
    // Behemoth and PySCF (QuAcK's integral source) differ by ~7e-7 Eh here from
    // the geometry conversion alone; the correlation energies are compared below.
    assert!((electronic + 85.21935817501823).abs() < 1.0e-6);
    let options = CcsdOptions {
        energy_threshold: 1.0e-11,
        amplitude_threshold: 1.0e-9,
        verbosity: 1,
        ..CcsdOptions::default()
    };
    let result = closed_shell_ccsd(&reference, &options).expect("CCSD");
    println!(
        "  MP2 {:.12} (QuAcK -0.203978216775)  CCSD {:.12} (QuAcK -0.213302190846)",
        result.mp2_correlation_energy, result.correlation_energy
    );
    assert!(result.converged);
    assert!((result.mp2_correlation_energy + 0.203978216774657).abs() < 1.0e-6);
    assert!((result.correlation_energy + 0.213302190845899).abs() < 1.0e-6);
}

/// CCSD(T) on QuAcK's water against PySCF 2.12 `ccsd_t()` (all electrons,
/// CCSD converged to 1e-10): E(T) = -0.003056900433.
#[test]
fn water_cc_pvdz_triples_match_pyscf() {
    let reference = rhf(QUACK_WATER, "cc-pvdz");
    let options = CcsdOptions {
        energy_threshold: 1.0e-11,
        amplitude_threshold: 1.0e-9,
        perturbative_triples: true,
        verbosity: 0,
        ..CcsdOptions::default()
    };
    let result = closed_shell_ccsd(&reference, &options).expect("CCSD(T)");
    let triples = result.triples_correction.expect("(T)");
    println!("  (T) {triples:.12} (PySCF -0.003056900433)");
    assert!((triples + 0.003056900433).abs() < 1.0e-9);
}

const PROPENAL: &str = "8
propenal
C 0.000000 0.000000 0.000000
C 0.000000 0.000000 1.335000
H 0.943102 0.000000 -0.544500
H 0.943102 0.000000 1.879500
H -0.943102 0.000000 1.879500
C -1.299038 0.000000 -0.750000
O -1.299038 0.000000 -1.970000
H -2.242140 0.000000 -0.205500
";

/// Speed benchmark against PySCF 2.12 and ORCA 6.1.1, propenal/cc-pVDZ,
/// chemical frozen core (4 orbitals). PySCF: E_HF -190.7752956440,
/// E_corr -0.6069798755. Run with `--release --ignored --nocapture`.
#[test]
#[ignore]
fn propenal_cc_pvdz_frozen_core_benchmark() {
    use crate::correlation::frozen_core::FrozenCorePolicy;
    let mut molecule = Molecule::new(PROPENAL).charge(0).multi(1).basis("cc-pvdz");
    let reference = molecule
        .hartree_fock_closed_shell(&RhfOptions {
            verbosity: 0,
            basis_representation: RhfBasisRepresentation::Spherical,
            ..RhfOptions::default()
        })
        .expect("RHF");
    let frozen = FrozenCorePolicy::ChemicalCore
        .frozen_occupied(&molecule, reference.occupied_orbitals)
        .expect("frozen core");
    println!("  E_HF {:.10} (PySCF -190.7752956440), frozen {frozen}", reference.total_energy);
    use super::driver::closed_shell_ccsd_factors;
    use crate::integrals::cholesky_eri::from_ri::ri_correlation_factors;
    use crate::integrals::cholesky_eri::full_pivoted::cholesky_from_packed;
    use std::time::Instant;
    let quiet = CcsdOptions { frozen_occupied_orbitals: frozen, max_memory_mb: 4000, verbosity: 0, ..CcsdOptions::default() };
    let tight = CcsdOptions { energy_threshold: 1.0e-10, amplitude_threshold: 1.0e-8, ..quiet.clone() };
    let line = |label: &str, result: &super::result::CcsdResult, prep: f64| {
        println!(
            "  {label:<26} E_corr {:.10}  it {:>2}  {:>6.1} ms/it  ints {:.3} s  prep {:.3} s  total {:.3} s",
            result.correlation_energy,
            result.iterations,
            1.0e3 * result.timings.seconds_per_iteration(),
            result.timings.integral_transform,
            prep,
            result.timings.total + prep
        );
    };
    let options = CcsdOptions { verbosity: 1, ..quiet.clone() };
    let result = closed_shell_ccsd(&reference, &options).expect("CCSD");
    line("exact (default conv)", &result, 0.0);
    let with_triples = CcsdOptions { perturbative_triples: true, ..tight.clone() };
    let result = closed_shell_ccsd(&reference, &with_triples).expect("CCSD(T)");
    line("exact (1e-10 / 1e-8)", &result, 0.0);
    println!(
        "  (T) {:.12} in {:.3} s  (PySCF -0.021855631465, 0.84 s)",
        result.triples_correction.unwrap(),
        result.timings.triples
    );

    println!("  PySCF exact tight -0.606979906266, PySCF DF(cc-pVDZ-RI) tight -0.607371422069");
    let clock = Instant::now();
    let fitted = ri_correlation_factors(&molecule, "cc-pvdz-rifit", RhfBasisRepresentation::Spherical).expect("RI");
    let prep = clock.elapsed().as_secs_f64();
    let result = closed_shell_ccsd_factors(&reference, &fitted, &quiet).expect("RI CCSD");
    line(&format!("RI ({} fns)", fitted.rank()), &result, prep);
    let result = closed_shell_ccsd_factors(&reference, &fitted, &tight).expect("RI CCSD");
    line("RI (1e-10 / 1e-8)", &result, prep);
    for threshold in [1.0e-5, 1.0e-8] {
        let clock = Instant::now();
        let eris = reference.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
        let cholesky = cholesky_from_packed(eris, threshold, 4000).expect("Cholesky");
        let prep = clock.elapsed().as_secs_f64();
        let result = closed_shell_ccsd_factors(&reference, &cholesky, &quiet).expect("Cholesky CCSD");
        line(&format!("Cholesky {threshold:.0e} (rank {})", cholesky.rank()), &result, prep);
    }
}

const BENZENE: &str = "12
benzene
C 1.390000 0.000000 0.000000
C 0.695000 1.203775 0.000000
C -0.695000 1.203775 0.000000
C -1.390000 0.000000 0.000000
C -0.695000 -1.203775 0.000000
C 0.695000 -1.203775 0.000000
H 2.480000 0.000000 0.000000
H 1.240000 2.147743 0.000000
H -1.240000 2.147743 0.000000
H -2.480000 0.000000 0.000000
H -1.240000 -2.147743 0.000000
H 1.240000 -2.147743 0.000000
";

/// Per-term residual timings on benzene/cc-pVDZ (frozen core 6); run with
/// 1 and with 8 threads to see which terms do not scale.
#[test]
#[ignore]
fn benzene_residual_profile_probe() {
    residual_profile(BENZENE, 6);
}

#[test]
#[ignore]
fn propenal_residual_profile_probe() {
    residual_profile(PROPENAL, 4);
}

fn residual_profile(xyz: &str, frozen: usize) {
    use super::energy::{correlation_energy, mp2_amplitudes};
    use super::integrals_exact::{exact_integrals, ActiveWindow};
    use super::intermediates::*;
    use super::rings::*;
    use std::time::Instant;
    let mut molecule = Molecule::new(xyz).charge(0).multi(1).basis("cc-pvdz");
    let reference = molecule
        .hartree_fock_closed_shell(&RhfOptions {
            verbosity: 0,
            basis_representation: RhfBasisRepresentation::Spherical,
            ..RhfOptions::default()
        })
        .expect("RHF");
    let n = reference.molecular_orbitals.ncols();
    let window = ActiveWindow { occupied: frozen..reference.occupied_orbitals, virtuals: reference.occupied_orbitals..n };
    let ints = exact_integrals(
        &reference.molecular_orbitals,
        &reference.fock,
        reference.packed_ao_electron_repulsion_integrals.as_ref().unwrap(),
        &window,
    )
    .unwrap();
    let (o, v) = (ints.nocc, ints.nvir);
    let (t1, t2) = mp2_amplitudes(&ints);
    let t1 = t1.mapv(|x| x + 0.001);
    let mut rows: Vec<(&str, f64)> = Vec::new();
    let repeat = 5;
    macro_rules! time {
        ($label:expr, $body:expr) => {{
            let clock = Instant::now();
            for _ in 0..repeat {
                let _ = std::hint::black_box($body);
            }
            rows.push(($label, 1.0e3 * clock.elapsed().as_secs_f64() / repeat as f64));
        }};
    }
    let tau = form_tau(&t1, &t2, 1.0);
    time!("form_tau", form_tau(&t1, &t2, 1.0));
    time!("ladder.apply", ints.ladder.apply(&tau));
    time!("form_fock_intermediates", form_fock_intermediates(&ints, &t1));
    time!("exchange_ring_from_ovvv", exchange_ring_from_ovvv(&ints, &t1));
    time!("add_ovvv_fock_terms", { let mut f = ints.fvv.clone(); add_ovvv_fock_terms(&ints, &t1, &mut f); f });
    time!("add_ovvv_tau_term", { let mut r = Array4::<f64>::zeros((o, o, v, v)); add_ovvv_tau_term(&ints, &t1, &tau, &mut r); r });
    time!("direct_ring_from_ovvv", direct_ring_from_ovvv(&ints, &t1));
    time!("add_ovvv_singles_term", { let mut r = t1.clone(); add_ovvv_singles_term(&ints, &t2, &mut r); r });
    time!("form_woooo", form_woooo(&ints, &t1, &tau));
    let mut w_d = direct_ring_from_ovvv(&ints, &t1);
    let mut w_x = exchange_ring_from_ovvv(&ints, &t1);
    time!("add_ovoo_terms", { let mut f = ints.foo.clone(); let mut r = Array4::<f64>::zeros((o, o, v, v)); add_ovoo_terms(&ints, &t1, &mut f, &mut w_d, &mut w_x, &mut r); r });
    time!("add_oovv_terms", { let mut r1 = t1.clone(); let mut f = ints.fov.clone(); let mut r = Array4::<f64>::zeros((o, o, v, v)); add_oovv_terms(&ints, &t1, &mut r1, &mut f, &mut w_d, &mut w_x, &mut r); r });
    time!("add_t1_t1_terms", { let mut r = Array4::<f64>::zeros((o, o, v, v)); add_t1_t1_terms(&ints, &t1, &mut r); r });
    time!("add_theta_fock_terms", { let mut a = ints.foo.clone(); let mut b = ints.fvv.clone(); add_theta_fock_terms(&ints, &t1, &t2, &mut a, &mut b); b });
    time!("grow_exchange_ring", grow_exchange_ring(&ints, &t1, &t2, &mut w_x));
    time!("apply_exchange_ring", { let mut r = Array4::<f64>::zeros((o, o, v, v)); apply_exchange_ring(&t2, &w_x, &mut r); r });
    time!("grow_direct_ring", grow_direct_ring(&ints, &t1, &t2, &mut w_d));
    time!("apply_direct_ring", { let mut r = Array4::<f64>::zeros((o, o, v, v)); apply_direct_ring(&t2, &w_d, &mut r); r });
    time!("add_closing_singles_terms", { let mut r = t1.clone(); add_closing_singles_terms(&ints, &t2, &ints.fov, &mut r); r });
    let fock = form_fock_intermediates(&ints, &t1);
    time!("add_fock_closing_terms", { let mut r1 = t1.clone(); let mut r = Array4::<f64>::zeros((o, o, v, v)); add_fock_closing_terms(&t1, &t2, &fock, &mut r1, &mut r); r });
    time!("correlation_energy", correlation_energy(&ints, &t1, &t2));
    time!("zeros o2v2", Array4::<f64>::zeros((o, o, v, v)));
    {
        use super::integrals::axes;
        use super::tensor_ops::{add_permuted, build4, flat, flat_mut, gemm, permuted, View4};
        let t2v = View4::new(&t2);
        time!("build4 T[j,a,c,k]=t2[j,k,c,a]", build4((o, v, v, o), |j, a, c, k| t2v.at(j, k, c, a)));
        time!("build4 tau[k,c,j,a] (b-unit)", build4((o, v, o, v), |k, c, j, a| t2v.at(j, k, c, a)));
        let ovov_shaped = Array4::<f64>::ones((o, v, o, v));
        time!("permuted ijab<-jaib", permuted(&ovov_shaped, axes("ijab", "jaib")));
        let mut target = Array4::<f64>::zeros((o, o, v, v));
        time!("add_permuted ijab<-jaib", add_permuted(&mut target, 1.0, &ovov_shaped, axes("ijab", "jaib")));
        time!("add_permuted ijab<-iajb", add_permuted(&mut target, 1.0, &ovov_shaped, axes("ijab", "iajb")));
        let a = build4((o, v, v, o), |j, a, c, k| t2v.at(j, k, c, a));
        let mut c = Array4::<f64>::zeros((o, v, o, v));
        time!("gemm 671^3 into existing", gemm(false, false, o * v, o * v, v * o, 1.0, flat(&a), flat(&ovov_shaped), 0.0, flat_mut(&mut c)));
        time!("gemm 671^3 fresh output", { let mut c = Array4::<f64>::zeros((o, v, o, v)); gemm(false, false, o * v, o * v, v * o, 1.0, flat(&a), flat(&ovov_shaped), 0.0, flat_mut(&mut c)); c });
    }
    let mut timings = CcsdTimings::default();
    time!("update_amplitudes (all)", super::residual::update_amplitudes(&ints, &t1, &t2, &mut timings));
    for (label, ms) in rows {
        println!("  {label:<28} {ms:>8.2} ms");
    }
}

/// Cholesky vectors at 1e-10 reproduce the exact-integral CCSD energy, and
/// the RI route matches PySCF's DF-CCSD with the same auxiliary basis
/// (water/cc-pVDZ, all electrons; PySCF 2.12 `dfccsd.RCCSD`, cc-pVDZ-RI,
/// 84 functions, converged to 1e-10: -0.213439929886, exact -0.213302193157).
#[test]
fn cholesky_and_ri_factor_routes() {
    use super::driver::closed_shell_ccsd_factors;
    use crate::integrals::cholesky_eri::from_ri::ri_correlation_factors;
    use crate::integrals::cholesky_eri::full_pivoted::cholesky_from_packed;
    let molecule = Molecule::new(QUACK_WATER).charge(0).multi(1).basis("cc-pvdz");
    let reference = rhf(QUACK_WATER, "cc-pvdz");
    let options = CcsdOptions {
        energy_threshold: 1.0e-11,
        amplitude_threshold: 1.0e-9,
        verbosity: 0,
        ..CcsdOptions::default()
    };
    let exact = closed_shell_ccsd(&reference, &options).expect("exact CCSD");
    let eris = reference.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let cholesky = cholesky_from_packed(eris, 1.0e-10, 4000).expect("Cholesky");
    let from_cholesky = closed_shell_ccsd_factors(&reference, &cholesky, &options).expect("Cholesky CCSD");
    let fitted = ri_correlation_factors(&molecule, "cc-pvdz-rifit", RhfBasisRepresentation::Spherical).expect("RI");
    let from_ri = closed_shell_ccsd_factors(&reference, &fitted, &options).expect("RI CCSD");
    println!(
        "  exact {:.12}  Cholesky(1e-10, rank {}) {:.12}  RI({}) {:.12} (PySCF DF -0.213439929886)",
        exact.correlation_energy,
        cholesky.rank(),
        from_cholesky.correlation_energy,
        fitted.rank(),
        from_ri.correlation_energy
    );
    assert!((from_cholesky.correlation_energy - exact.correlation_energy).abs() < 1.0e-8);
    assert!((from_ri.correlation_energy + 0.213439929886).abs() < 2.0e-8);
}

/// Iteration 0 of CCSD is frozen-core MP2: it must equal Behemoth's own MP2
/// on the same reference (end-to-end check against an existing method).
#[test]
fn mp2_start_equals_behemoth_frozen_core_mp2() {
    use crate::correlation::mp2::{closed_shell_mp2, Mp2Options};
    let reference = rhf(WATER, "cc-pvdz");
    let mp2 = closed_shell_mp2(
        &reference,
        &Mp2Options { frozen_occupied_orbitals: 1, verbosity: 0, ..Mp2Options::default() },
    )
    .expect("MP2");
    let ccsd = closed_shell_ccsd(
        &reference,
        &CcsdOptions { frozen_occupied_orbitals: 1, max_iterations: 1, verbosity: 0, ..CcsdOptions::default() },
    )
    .expect("CCSD");
    println!("  MP2 module {:.14}  CCSD iteration 0 {:.14}", mp2.correlation_energy, ccsd.mp2_correlation_energy);
    // CCSD's denominators are diag(C^T F C), as in PySCF; the MP2 module uses
    // the SCF eigenvalues. They agree to the SCF convergence (~1e-10), and the
    // two energies to 4e-11 here.
    assert!((mp2.correlation_energy - ccsd.mp2_correlation_energy).abs() < 1.0e-9);
}

/// The occupied-triple (T) against the literal PySCF virtual-triple port, on
/// arbitrary amplitudes; rotated orbitals make `f_ov` (the V term) nonzero.
#[test]
fn triples_match_the_pyscf_reference_formulation() {
    use super::reference_triples::reference_triples;
    use super::{triples_occupied, triples_occupied_fused, triples_virtual};
    let reference = rhf(WATER, "6-31g");
    let n = reference.molecular_orbitals.ncols();
    let mut random = Lcg(5);
    let mut generator = Array2::<f64>::zeros((n, n));
    for p in 0..n {
        for q in 0..p {
            let value = 0.15 * random.next();
            generator[[p, q]] = value;
            generator[[q, p]] = -value;
        }
    }
    let mut rotation = Array2::<f64>::eye(n);
    let mut term = Array2::<f64>::eye(n);
    for order in 1..30 {
        term = term.dot(&generator) / order as f64;
        rotation += &term;
    }
    let o = reference.occupied_orbitals - 1;
    for (label, coefficients) in [
        ("canonical", reference.molecular_orbitals.clone()),
        ("rotated", reference.molecular_orbitals.dot(&rotation)),
    ] {
        let (fock, eri) = full_active(&reference, &coefficients, 1);
        let ints = integrals_from_full(&fock, &eri, o);
        let (t1, t2) = random_amplitudes(o, fock.nrows() - o, 13);
        let slow = reference_triples(&ints, &t1, &t2);
        let occupied = triples_occupied::triples_correction(&ints, &t1, &t2);
        let virtual_loop = triples_virtual::triples_correction(&ints, &t1, &t2).0;
        let fused = triples_occupied_fused::triples_correction(&ints, &t1, &t2).0;
        println!(
            "  {label}: PySCF-slow port {slow:.15}  occupied loop diff {:.2e}  virtual loop diff {:.2e}  fused occupied diff {:.2e}",
            occupied - slow,
            virtual_loop - slow,
            fused - slow
        );
        assert!((occupied - slow).abs() < 1.0e-12 * slow.abs().max(1.0), "{label}: {occupied} vs {slow}");
        assert!((fused - slow).abs() < 1.0e-12 * slow.abs().max(1.0), "{label}: {fused} vs {slow}");
        assert!((virtual_loop - slow).abs() < 1.0e-12 * slow.abs().max(1.0), "{label}: {virtual_loop} vs {slow}");
    }
}

/// A/B timing of the two (T) loops (MRCC's `talg=occ` against `talg=virt`).
#[test]
#[ignore]
fn propenal_triples_loop_comparison() {
    triples_loop_profile(PROPENAL, 4);
}

/// The same on benzene/cc-pVDZ (frozen core 6); run with 1 and 8 threads.
#[test]
#[ignore]
fn benzene_triples_loop_comparison() {
    triples_loop_profile(BENZENE, 6);
}

/// Times both (T) loops on MP2 amplitudes (plus a constant `t1`, so the
/// `V` term is exercised); the timing does not depend on convergence.
fn triples_loop_profile(xyz: &str, frozen: usize) {
    use super::energy::mp2_amplitudes;
    use super::integrals_exact::{exact_integrals, ActiveWindow};
    use super::{triples_occupied, triples_occupied_fused, triples_virtual};
    use std::time::Instant;
    let mut molecule = Molecule::new(xyz).charge(0).multi(1).basis("cc-pvdz");
    let reference = molecule
        .hartree_fock_closed_shell(&RhfOptions {
            verbosity: 0,
            basis_representation: RhfBasisRepresentation::Spherical,
            ..RhfOptions::default()
        })
        .expect("RHF");
    let n = reference.molecular_orbitals.ncols();
    let window = ActiveWindow { occupied: frozen..reference.occupied_orbitals, virtuals: reference.occupied_orbitals..n };
    let ints = exact_integrals(
        &reference.molecular_orbitals,
        &reference.fock,
        reference.packed_ao_electron_repulsion_integrals.as_ref().unwrap(),
        &window,
    )
    .unwrap();
    let (t1, t2) = mp2_amplitudes(&ints);
    let t1 = t1.mapv(|x| x + 0.001);
    println!("  o = {}, v = {}, {} threads", ints.nocc, ints.nvir, rayon::current_num_threads());
    for round in 0..2 {
        let clock = Instant::now();
        let (occupied, occupied_workers) = triples_occupied::triples_correction_timed(&ints, &t1, &t2);
        let t_occ = clock.elapsed().as_secs_f64();
        let clock = Instant::now();
        let (virtual_loop, workers) = triples_virtual::triples_correction(&ints, &t1, &t2);
        let t_vir = clock.elapsed().as_secs_f64();
        let clock = Instant::now();
        let (fused, fused_workers) = triples_occupied_fused::triples_correction(&ints, &t1, &t2);
        let t_fused = clock.elapsed().as_secs_f64();
        println!(
            "           fused occupied {fused:.12} {t_fused:.3} s (summed: GEMMs {:.3}, W {:.3}, energy {:.3})",
            fused_workers[0], fused_workers[1], fused_workers[2]
        );
        println!(
            "  round {round}: occupied loop {occupied:.12} {t_occ:.3} s (summed: GEMMs {:.3}, W {:.3}, energy {:.3})",
            occupied_workers[0], occupied_workers[1], occupied_workers[2]
        );
        println!(
            "           virtual loop  {virtual_loop:.12} {t_vir:.3} s (summed: GEMMs {:.3}, W {:.3}, energy {:.3})",
            workers[0], workers[1], workers[2]
        );
    }
}

/// Cost of the ring-stage building blocks at naphthalene/cc-pVDZ size
/// (o = 24, v = 146): permuted copies against one (ov)^3 GEMM.
#[test]
#[ignore]
fn ring_kernel_size_probe() {
    use super::integrals::axes;
    use super::tensor_ops::{add_permuted, flat, flat_mut, gemm, permuted, permuted_scaled};
    use std::time::Instant;
    let (o, v) = (24usize, 146usize);
    let mut random = Lcg(17);
    let t2 = Array4::from_shape_fn((o, o, v, v), |_| random.next());
    let w = Array4::from_shape_fn((v, o, o, v), |_| random.next());
    let time = |label: &str, f: &mut dyn FnMut()| {
        f();
        let clock = Instant::now();
        for _ in 0..3 {
            f();
        }
        println!("  {label:<46} {:>8.1} ms", 1.0e3 * clock.elapsed().as_secs_f64() / 3.0);
    };
    time("permuted_scaled t2 iack<-ikac (tiled)", &mut || {
        std::hint::black_box(permuted_scaled(&t2, 2.0, axes("iack", "ikac")));
    });
    let mut theta = permuted_scaled(&t2, 2.0, axes("iack", "ikac"));
    time("add_permuted theta iack<-ikca (tiled)", &mut || add_permuted(&mut theta, -1.0, &t2, axes("iack", "ikca")));
    time("permuted t2 jack<-jkca (tiled)", &mut || {
        std::hint::black_box(permuted(&t2, axes("jack", "jkca")));
    });
    let tmp = Array4::from_shape_fn((o, v, o, v), |_| 0.5);
    let mut r2h = Array4::<f64>::zeros((o, o, v, v));
    time("add_permuted r2h ijab<-jaib", &mut || add_permuted(&mut r2h, 1.0, &tmp, axes("ijab", "jaib")));
    time("add_permuted r2h ijab<-iajb", &mut || add_permuted(&mut r2h, 0.5, &tmp, axes("ijab", "iajb")));
    let mut out = Array4::<f64>::zeros((o, v, o, v));
    let n = o * v;
    let clock = Instant::now();
    gemm(false, false, n, n, n, 1.0, flat(&theta), flat(&w), 0.0, flat_mut(&mut out));
    let seconds = clock.elapsed().as_secs_f64();
    println!("  {:<46} {:>8.1} ms  {:.0} GFlop/s", "ring GEMM (ov)^3 = 3504^3", 1e3 * seconds, 2.0 * (n * n * n) as f64 / seconds / 1e9);
}

/// The factor-direct ladder (rebuilt from the RI factors every iteration)
/// gives the stored ladder's CCSD energy; block rows of 3 exercise the
/// blocking. Water/cc-pVDZ, all electrons, cc-pVDZ-RIFIT.
#[test]
fn factor_direct_ladder_matches_the_stored_ladder() {
    use super::driver::closed_shell_ccsd_factors;
    use super::ladder_factor_direct::FactorLadder;
    use super::options::CcsdLadder;
    use crate::integrals::mo_factors::MoFactors;
    use crate::integrals::cholesky_eri::from_ri::ri_correlation_factors;
    let molecule = Molecule::new(QUACK_WATER).charge(0).multi(1).basis("cc-pvdz");
    let reference = rhf(QUACK_WATER, "cc-pvdz");
    let fitted = ri_correlation_factors(&molecule, "cc-pvdz-rifit", RhfBasisRepresentation::Spherical).expect("RI");
    // Ladder level: same tau, both variants.
    let o = reference.occupied_orbitals;
    let n = reference.molecular_orbitals.ncols();
    let virtuals: Vec<usize> = (o..n).collect();
    let b_vv = MoFactors::transform(&fitted, &reference.molecular_orbitals, &virtuals, &virtuals).expect("factors").values;
    let v = n - o;
    let rank = b_vv.nrows();
    let packed: Vec<f64> = {
        let pairs: Vec<(usize, usize)> = (0..v).flat_map(|x| (0..=x).map(move |y| (x, y))).collect();
        let mut out = Vec::with_capacity(pairs.len() * pairs.len());
        for &(x, y) in &pairs {
            for &(z, w) in &pairs {
                out.push((0..rank).map(|q| b_vv[[q, x * v + y]] * b_vv[[q, z * v + w]]).sum());
            }
        }
        out
    };
    let stored = PackedLadder::from_packed(v, &packed);
    let (t1, t2) = random_amplitudes(o, v, 29);
    let tau = super::intermediates::form_tau(&t1, &t2, 1.0);
    let reference_ladder = stored.apply(&tau);
    // Triangle blocks built from the factors, uneven blocks included (v = 19).
    for rows in [1, 3, 4] {
        let built = PackedLadder::from_factors(v, b_vv.as_slice().unwrap(), rank, rows);
        let difference = max_difference(&reference_ladder, &built.apply(&tau));
        println!("  ladder: max |from_factors({rows}) - from_packed| = {difference:.2e}");
        assert!(difference < 1.0e-12);
    }
    let direct = FactorLadder::new(b_vv, v, 3);
    let difference = max_difference(&reference_ladder, &direct.apply(&tau));
    println!("  ladder: max |direct - stored| = {difference:.2e}");
    assert!(difference < 1.0e-12);
    // End to end.
    let base = CcsdOptions { energy_threshold: 1.0e-11, amplitude_threshold: 1.0e-9, verbosity: 0, ..CcsdOptions::default() };
    let stored = closed_shell_ccsd_factors(&reference, &fitted, &CcsdOptions { ladder: CcsdLadder::Stored, ..base.clone() }).expect("stored");
    let direct = closed_shell_ccsd_factors(&reference, &fitted, &CcsdOptions { ladder: CcsdLadder::Direct, ..base }).expect("direct");
    println!("  CCSD stored {:.12}  direct {:.12}", stored.correlation_energy, direct.correlation_energy);
    assert!((stored.correlation_energy - direct.correlation_energy).abs() < 1.0e-10);
}

/// Fresh allocation against a reused buffer for one benzene-sized o^2 v^2
/// write (o = 15, v = 93): are the small terms paying for page faults?
#[test]
#[ignore]
fn fresh_versus_reused_buffer_probe() {
    use rayon::prelude::*;
    use std::time::Instant;
    let n = 15 * 15 * 93 * 93;
    let source = vec![0.25f64; n];
    let write = |out: &mut [f64]| {
        out.par_chunks_mut(93 * 93).zip(source.par_chunks(93 * 93)).for_each(|(o, s)| {
            o.iter_mut().zip(s).for_each(|(x, &y)| *x = y + 1.0)
        })
    };
    let reps = 20;
    let clock = Instant::now();
    for _ in 0..reps {
        let mut fresh = vec![0.0f64; n];
        write(&mut fresh);
        std::hint::black_box(&fresh);
    }
    let fresh = 1e3 * clock.elapsed().as_secs_f64() / reps as f64;
    let mut reused = vec![0.0f64; n];
    let clock = Instant::now();
    for _ in 0..reps {
        write(&mut reused);
        std::hint::black_box(&reused);
    }
    let reused_ms = 1e3 * clock.elapsed().as_secs_f64() / reps as f64;
    println!("  15 MB write: fresh allocation {fresh:.2} ms, reused buffer {reused_ms:.2} ms");
    let (o, v) = (15usize, 93usize);
    let mut random = Lcg(3);
    let t1 = Array2::from_shape_fn((o, v), |_| random.next());
    let t2 = Array4::from_shape_fn((o, o, v, v), |_| random.next());
    let clock = Instant::now();
    for _ in 0..reps {
        std::hint::black_box(super::intermediates::form_tau(&t1, &t2, 1.0));
    }
    println!("  form_tau at benzene size: {:.2} ms", 1e3 * clock.elapsed().as_secs_f64() / reps as f64);
}

/// GFLOP/s per worker of the (T) GEMM shapes against a square DGEMM, with one
/// worker and with every rayon worker busy at once (benzene cc-pVDZ and
/// cc-pVTZ sizes, o = 15). Separates the GEMM shape from the data flow.
#[test]
#[ignore]
fn triples_gemm_shape_probe() {
    use crate::numeric::blas_threads::SingleThreadedBlas;
    use crate::numeric::tensor_contractions::row_major_gemm;
    use rayon::prelude::*;
    use std::time::Instant;
    let o = 15;
    let shapes: Vec<(&str, usize, usize, usize)> = vec![
        ("square 1500", 1500, 1500, 1500),
        ("DZ fused wide  v x v^2 x (v+o)", 93, 93 * 93, 93 + o),
        ("DZ fused tall  v^2 x v x (v+o)", 93 * 93, 93, 93 + o),
        ("DZ virtual     o^2 x 14o x (v+o)", o * o, 14 * o, 93 + o),
        ("TZ fused wide  v x v^2 x (v+o)", 243, 243 * 243, 243 + o),
        ("TZ fused tall  v^2 x v x (v+o)", 243 * 243, 243, 243 + o),
        ("TZ virtual     o^2 x 14o x (v+o)", o * o, 14 * o, 243 + o),
        ("TZ wide, K = 256", 243, 243 * 243, 256),
        ("TZ wide, K = 258 (= v+o)", 243, 243 * 243, 258),
        ("TZ wide, K = 129", 243, 243 * 243, 129),
    ];
    let _single = SingleThreadedBlas::acquire();
    let workers = rayon::current_num_threads();
    for (label, m, n, k) in shapes {
        let mut line = format!("  {label:34}");
        for busy in [1, workers] {
            let rates: Vec<f64> = (0..busy)
                .into_par_iter()
                .map(|w| {
                    let a = vec![1.0e-3 * (w + 1) as f64; m * k];
                    let b = vec![1.0e-3; n * k];
                    let mut c = vec![0.0; m * n];
                    let clock = Instant::now();
                    let mut reps = 0usize;
                    while reps == 0 || clock.elapsed().as_secs_f64() < 2.0 {
                        row_major_gemm(false, true, m, n, k, 1.0, &a, k, &b, k, 1.0, &mut c, n);
                        reps += 1;
                    }
                    2.0 * (m * n * k * reps) as f64 / clock.elapsed().as_secs_f64() / 1.0e9
                })
                .collect();
            let mean = rates.iter().sum::<f64>() / rates.len() as f64;
            line += &format!("  {busy} busy: {mean:6.1} GFLOP/s per worker");
        }
        println!("{line}");
    }
}
