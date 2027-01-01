//! pp stage 1 gates: the particle-particle ERPA matrix against brute force.
//!
//! * the brute-force oracle's two routes (literal operator products and the
//!   cached all-pairs matrices) agree;
//! * the spin-orbital densities of the singlet completion
//!   (`pp_spin_orbital::singlet_spin_orbital_densities`) equal the brute-force
//!   `<a+_q a_p>`, `<a+_r a+_s a_q a_p>` of the determinant expansion;
//! * JPCL 2024 SI eq S.2 (`SpinOrbitalPpKernel`) equals the brute-force
//!   **symmetrised** double commutator `<[a_r a_s, H, a+_q a+_p]>` (Rowe's
//!   `1/2 ([X,[H,Y]] + [[X,H],Y])`) for every spin-orbital pair `p > q`, `r > s`,
//!   and the metric `<[a_r a_s, a+_q a+_p]>` is `(1 - n_p - n_q)`. Note the
//!   creation order `a+_q a+_p = (a_p a_q)+`: eq S.1 prints `a+_p a+_q`, which
//!   flips the sign of both `A` and `S`. On this CASCI at RHF orbitals the
//!   plain and symmetrised commutators differ by 1.6e-3 (the orbital gradient);
//!   with `h` or `g` alone by 0.85 (`|Psi>` is then far from an eigenstate).
//!
//! Water/STO-3G CAS(4,3) at the RHF orbitals (`oracle_tests`): inactive, active
//! and virtual orbitals all occur; N-2 / N / N+2 full spaces of at most 1225
//! determinants.

use anyhow::Result;
use ndarray::Array2;

use super::oracle_tests::{max_abs_difference, mo_hamiltonian, oracle_for, tight_factors, water_casci, water_rhf};
use super::pp_determinant_oracle::PpOracle;
use super::pp_spin_orbital::{singlet_spin_orbital_densities, spin_orbital_integrals, SpinOrbitalPpKernel};

/// All spin-orbital pairs `p > q`.
fn ordered_pairs(m: usize) -> Vec<(usize, usize)> {
    (0..m).flat_map(|p| (0..p).map(move |q| (p, q))).collect()
}

#[test]
fn pp_oracle_routes_and_singlet_spin_orbital_densities_agree() -> Result<()> {
    let rhf = water_rhf()?;
    let factors = tight_factors(&rhf)?;
    let casci = water_casci(&rhf)?;
    let (h, g) = mo_hamiltonian(&rhf, &factors, &casci.molecular_orbitals)?;
    let base = oracle_for(&casci, &h, &g)?;
    let oracle = PpOracle::new(&base, &h, &g);
    let m = oracle.spin_orbitals();

    // literal vs cached brute force on a spread of pairs
    let pairs: Vec<(usize, usize)> = vec![(4, 3), (11, 3), (12, 5), (6, 0), (13, 7), (5, 4), (10, 9), (8, 1)];
    let (a, s) = oracle.pp_matrices(&pairs);
    let mut worst = 0.0_f64;
    for (i, &(p, q)) in pairs.iter().enumerate() {
        for (j, &(r, t)) in pairs.iter().enumerate() {
            worst = worst.max((a[(i, j)] - oracle.pp_double_commutator(p, q, r, t)).abs());
            worst = worst.max((s[(i, j)] - oracle.pp_metric(p, q, r, t)).abs());
        }
    }
    println!("  pp oracle: literal vs cached routes {worst:.2e}");
    assert!(worst < 1.0e-12);

    // singlet completion of the spin-orbital densities
    let (gamma, gamma2) = base.densities();
    let (gamma_so, gamma2_so) = singlet_spin_orbital_densities(&gamma, &gamma2);
    let (gamma_brute, gamma2_brute) = oracle.spin_orbital_densities();
    let d1 = max_abs_difference(&gamma_so, &gamma_brute);
    let d2 = max_abs_difference(&gamma2_so, &gamma2_brute);
    println!("  spin-orbital densities ({m} spin orbitals): singlet completion vs brute force gamma {d1:.2e}, Gamma {d2:.2e}");
    assert!(d1 < 1.0e-10 && d2 < 1.0e-10, "singlet spin-orbital densities differ: {d1:.2e} {d2:.2e}");
    Ok(())
}

#[test]
fn pp_kernel_s2_matches_brute_force_commutators() -> Result<()> {
    let rhf = water_rhf()?;
    let factors = tight_factors(&rhf)?;
    let casci = water_casci(&rhf)?;
    let (h, g) = mo_hamiltonian(&rhf, &factors, &casci.molecular_orbitals)?;
    let base = oracle_for(&casci, &h, &g)?;
    let oracle = PpOracle::new(&base, &h, &g);
    let m = oracle.spin_orbitals();
    let pairs = ordered_pairs(m);
    let (plain, metric) = oracle.pp_matrices(&pairs);
    let correction = oracle.pp_hamiltonian_metric_commutators(&pairs);
    // eq S.2 convention: symmetrised, creation a+_q a+_p = -(a+_p a+_q)
    let brute = (&plain - &correction.mapv(|v| 0.5 * v)).mapv(|v| -v);
    let plain_s2 = plain.mapv(|v| -v);

    let (gamma, gamma2) = base.densities();
    let (gamma_so, gamma2_so) = singlet_spin_orbital_densities(&gamma, &gamma2);
    let (h_so, g_so) = spin_orbital_integrals(&h, &g);
    let kernel = SpinOrbitalPpKernel::new(h_so, &g_so, gamma_so.clone(), gamma2_so)?;
    let k = pairs.len();
    let mut formula = Array2::<f64>::zeros((k, k));
    for (i, &(p, q)) in pairs.iter().enumerate() {
        for (j, &(r, s)) in pairs.iter().enumerate() {
            formula[(i, j)] = kernel.element(p, q, r, s);
        }
    }
    let largest = brute.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    let direct = max_abs_difference(&formula, &brute);
    let versus_plain = max_abs_difference(&formula, &plain_s2);
    let asymmetry = max_abs_difference(&formula, &formula.t().to_owned());
    println!(
        "  {k} x {k} spin-orbital pp elements (largest {largest:.3}): |S.2 - symmetrised brute| {direct:.2e}; \
         |S.2 - plain brute| {versus_plain:.2e}; |S.2 - S.2^T| {asymmetry:.2e}"
    );

    // metric <[a_r a_s, a+_q a+_p]> = -(our a+_p a+_q metric): diagonal 1 - n_p - n_q
    let mut worst_metric = 0.0_f64;
    for (i, &(p, q)) in pairs.iter().enumerate() {
        for (j, _) in pairs.iter().enumerate() {
            let expected = if i == j { 1.0 - gamma_so[(p, p)] - gamma_so[(q, q)] } else { 0.0 };
            worst_metric = worst_metric.max((-metric[(i, j)] - expected).abs());
        }
    }
    println!("  metric <[a_r a_s, a+_q a+_p]> vs (1 - n_p - n_q) delta: {worst_metric:.2e}");
    assert!(worst_metric < 1.0e-12);
    assert!(direct < 1.0e-10, "JPCL SI eq S.2 differs from the symmetrised double commutator by {direct:.2e}");
    assert!(asymmetry < 1.0e-10, "eq S.2 is not symmetric: {asymmetry:.2e}");
    Ok(())
}

/// Diagnostic (ignored): S.2 against brute force with only `h` or only `g`
/// switched on, and the worst elements labelled by orbital class and spin.
#[test]
#[ignore]
fn diagnose_pp_kernel_by_hamiltonian_part() -> Result<()> {
    let rhf = water_rhf()?;
    let factors = tight_factors(&rhf)?;
    let casci = water_casci(&rhf)?;
    let (h, g) = mo_hamiltonian(&rhf, &factors, &casci.molecular_orbitals)?;
    let base = oracle_for(&casci, &h, &g)?;
    let (gamma, gamma2) = base.densities();
    let (gamma_so, gamma2_so) = singlet_spin_orbital_densities(&gamma, &gamma2);
    let n = h.nrows();
    let class = |p: usize| {
        let s = p % n;
        let c = if casci.inactive_orbitals.contains(&s) {
            'o'
        } else if casci.active_orbitals.contains(&s) {
            'a'
        } else {
            'v'
        };
        format!("{c}{s}{}", if p < n { "A" } else { "B" })
    };
    let zero_h = Array2::<f64>::zeros(h.dim());
    let zero_g = ndarray::Array4::<f64>::zeros(g.dim());
    for (label, h_part, g_part) in [("h only", &h, &zero_g), ("g only", &zero_h, &g)] {
        let oracle = PpOracle::new(&base, h_part, g_part);
        let pairs = ordered_pairs(oracle.spin_orbitals());
        let (plain, _) = oracle.pp_matrices(&pairs);
        let brute = &plain - &oracle.pp_hamiltonian_metric_commutators(&pairs).mapv(|v| 0.5 * v);
        let (h_so, g_so) = spin_orbital_integrals(h_part, g_part);
        let kernel = SpinOrbitalPpKernel::new(h_so, &g_so, gamma_so.clone(), gamma2_so.clone())?;
        let mut rows = Vec::new();
        for (i, &(p, q)) in pairs.iter().enumerate() {
            for (j, &(r, s)) in pairs.iter().enumerate() {
                // S.2 is the symmetrised <[a_r a_s, H, a+_q a+_p]> = -brute
                let diff = kernel.element(p, q, r, s) + brute[(i, j)];
                rows.push((diff.abs(), diff, p, q, r, s, -brute[(i, j)]));
            }
        }
        rows.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        println!("  {label}: max |S.2 + brute| {:.2e}; worst elements:", rows[0].0);
        for &(_, diff, p, q, r, s, expected) in rows.iter().take(12) {
            println!(
                "    ({}, {} | {}, {})  expected {expected:+.6e}  S.2 - expected {diff:+.6e}",
                class(p),
                class(q),
                class(r),
                class(s)
            );
        }
    }
    Ok(())
}

#[test]
fn pp_kernel_dense_tensor_equals_the_literal_elements() -> Result<()> {
    let rhf = water_rhf()?;
    let factors = tight_factors(&rhf)?;
    let casci = water_casci(&rhf)?;
    let (h, g) = mo_hamiltonian(&rhf, &factors, &casci.molecular_orbitals)?;
    let base = oracle_for(&casci, &h, &g)?;
    let (gamma, gamma2) = base.densities();
    let (gamma_so, gamma2_so) = singlet_spin_orbital_densities(&gamma, &gamma2);
    let (h_so, g_so) = spin_orbital_integrals(&h, &g);
    let kernel = SpinOrbitalPpKernel::new(h_so, &g_so, gamma_so, gamma2_so)?;
    let tensor = kernel.dense_tensor();
    let mut worst = 0.0_f64;
    for ((p, q, r, s), &value) in tensor.indexed_iter() {
        worst = worst.max((value - kernel.element(p, q, r, s)).abs());
    }
    println!("  pp dense tensor vs literal eq S.2, all {} quadruples: {worst:.2e}", tensor.len());
    assert!(worst < 1.0e-11);
    Ok(())
}
