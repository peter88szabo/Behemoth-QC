//! Controlled electronic-structure examples. Only a *single* translated
//! auxiliary per site gives a scalar Toeplitz block. The full auxiliary
//! basis also has inter-shell couplings and cannot be solved this way.

use super::solve_real_in_place;
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::integrals::ri_auxiliary_basis::RiAuxiliaryBasis;
use crate::integrals::ri_j::packed_density;
use crate::integrals::ri_metric::CoulombMetricFactor;
use crate::integrals::ri_three_center::{build_ri_coulomb_integrals, build_ri_coulomb_metric};
use crate::integrals::ri_three_center_gradient::contract_ri_j_derivatives;
use crate::molecule::Molecule;
use crate::numeric::krylov::{solve_with_pcg_and_gmres, KrylovOptions};
use anyhow::Result;
use ndarray::{Array1, Array2, Axis};

const N: usize = 9;
const REP: RhfBasisRepresentation = RhfBasisRepresentation::Spherical;

/// Nine identical sites 1 Å apart. Extract the same real spherical
/// component of the first shell of angular momentum l at every site.
/// The test never changes the molecular basis in a user calculation.
fn chain(l: usize) -> Result<(Molecule, RiAuxiliaryBasis, Vec<usize>)> {
    use std::fmt::Write as _;
    let mut xyz = crate::utils::xyzparser::xyz_header(N, "RI translation test");
    for i in 0..N {
        writeln!(xyz, "H 0 0 {i}.0").unwrap();
    }
    let molecule = Molecule::new(&xyz).multi(2).basis("sto-3g");
    let aux = RiAuxiliaryBasis::load_coulomb_exchange(&molecule, "def2-universal-jkfit", REP)?;
    let ids = (0..N)
        .map(|i| {
            aux.shells()
                .iter()
                .find(|s| s.atom_index == i && s.shell.l == l)
                .unwrap()
                .first_function
        })
        .collect();
    Ok((molecule, aux, ids))
}

/// Check the RI-J part of an SCF build at fixed trial density D = I, then
/// its nuclear derivative q'·d - dᵀV'd/2, d = V⁻¹q. Zero coefficients on
/// the unused auxiliaries restrict both derivative contractions to the
/// same subspace. This is a metric test, not a converged H9 calculation.
#[test]
fn translated_ri_j_coefficients_energy_and_gradient() -> Result<()> {
    let (mol, aux, ids) = chain(0)?;
    let ints = build_ri_coulomb_integrals(&mol, &aux, REP)?;
    let v = ints.metric.select(Axis(0), &ids).select(Axis(1), &ids);
    let t = v.row(0).to_vec();
    for ((i, j), value) in v.indexed_iter() {
        assert!((value - t[i.abs_diff(j)]).abs() < 1e-12);
    }
    let pairs = packed_density(&Array2::eye(N));
    let q = ints
        .three_center
        .pair_matrix()
        .t()
        .dot(&Array1::from(pairs.clone()))
        .select(Axis(0), &ids);
    let reference = CoulombMetricFactor::factor(&v)?.solve(&q)?;
    let mut x = q.to_vec();
    solve_real_in_place(&t, &mut x)?;
    let x = Array1::from(x);
    let delta_e = 0.5 * (x.dot(&q) - reference.dot(&q)).abs();
    let gradient = |coeff: &Array1<f64>| {
        let mut d = Array1::zeros(aux.number_of_functions());
        for (i, &id) in ids.iter().enumerate() {
            d[id] = coeff[i];
        }
        contract_ri_j_derivatives(&mol, &aux, REP, &pairs, &d, 0., None)
    };
    let a = gradient(&x)?;
    let b = gradient(&reference)?;
    let mut delta_g = 0.0_f64;
    for i in 0..N {
        for k in 0..3 {
            let g = |d: &crate::integrals::ri_three_center_gradient::RiFittedDerivativeGradient| {
                d.three_center[i][k] + d.metric[i][k]
            };
            delta_g = delta_g.max((g(&a) - g(&b)).abs());
        }
    }
    eprintln!("Translated s block, |ΔEJ|={delta_e:e} Eh, max |Δg|={delta_g:e} Eh/bohr");
    assert!(x.iter().zip(&reference).all(|(a, b)| (a - b).abs() < 1e-11));
    assert!(delta_e < 1e-11 && delta_g < 1e-11);
    Ok(())
}

/// Static direct-RPA model with one identical local p-like transition
/// density per site and a common gap of 0.3 Eh. The singlet A+B action
/// is gap*I + 4*(rho_i|rho_j). Compare a first-row solve to the ordinary
/// matrix-free Krylov action using independent integrals at every site pair.
/// This checks a linear solve, not the TDDFT excitation eigenproblem.
#[test]
fn translated_transition_response_matches_krylov() -> Result<()> {
    let (_, aux, ids) = chain(1)?;
    let v = build_ri_coulomb_metric(&aux, REP)?;
    let entry = |i: usize, j: usize| {
        let gap = if i == j { 0.3 } else { 0. };
        gap + 4.0 * v[(ids[i], ids[j])]
    };
    let row: Vec<_> = (0..N).map(|j| entry(0, j)).collect();
    let mut field = vec![0.0; N];
    field[1] = 1.0;
    let krylov = solve_with_pcg_and_gmres(
        &field,
        &[row[0]; N],
        1e-12,
        KrylovOptions {
            maximum_iterations: 40,
            relative_tolerance: 1e-12,
            maximum_tolerance: 1e-12,
            gmres_restart: N,
        },
        |x| {
            Ok((0..N)
                .map(|i| (0..N).map(|j| entry(i, j) * x[j]).sum())
                .collect())
        },
    )?;
    solve_real_in_place(&row, &mut field)?;
    let difference = field
        .iter()
        .zip(krylov.vector)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    eprintln!("Translated p response, max |Δx|={difference:e}");
    assert!(difference < 1e-11);
    Ok(())
}

/// Time one RHS of a *genuinely* translation-invariant Coulomb metric.
/// A normalized monopole exp(-r^2)/pi^(3/2) every 2 bohr gives the entry
/// sqrt(2/pi) F_0(2 k^2) at separation k sites. This is a deliberately
/// favourable control, not a basis for a molecular SCF calculation.
/// Exclude matrix construction, the dense working copy and verification.
/// Include all Rust/C++ conversion and workspace costs. Report separate
/// medians after a warmup so an existing Cholesky factor gets a fair trial.
#[test]
#[ignore = "release microbenchmark, run with one BLAS thread"]
fn uniform_gaussian_metric_timings() -> Result<()> {
    use crate::numeric::boys::boys_scalar;
    use crate::numeric::linalg::{Backend, LinAlg};
    use std::time::Instant;

    let la = LinAlg::new(Backend::Auto)?;
    for n in [129usize, 513, 2049, 4097] {
        let row: Vec<_> = (0..n)
            .map(|k| (2. / std::f64::consts::PI).sqrt() * boys_scalar(0, 2. * (k * k) as f64))
            .collect();
        let matrix = Array2::from_shape_fn((n, n), |(i, j)| row[i.abs_diff(j)]);
        let b = Array1::from_shape_fn(n, |i| (0.1 * i as f64).cos());
        let mut times = [[0.; 5]; 3];
        let mut max_error: f64 = 0.;
        for trial in 0..=5 {
            let mut factor = matrix.clone();
            let start = Instant::now();
            la.cholesky_lower_in_place(factor.view_mut())?;
            let factor_ms = start.elapsed().as_secs_f64() * 1e3;
            let start = Instant::now();
            let expected = la.solve_cholesky_vector(&factor, &b)?;
            let cached_ms = start.elapsed().as_secs_f64() * 1e3;
            let start = Instant::now();
            let mut x = b.to_vec();
            solve_real_in_place(&row, &mut x)?;
            let cpp_ms = start.elapsed().as_secs_f64() * 1e3;
            if trial > 0 {
                times[0][trial - 1] = factor_ms + cached_ms;
                times[1][trial - 1] = cached_ms;
                times[2][trial - 1] = cpp_ms;
            }
            for (xi, yi) in x.iter().zip(expected) {
                max_error = max_error.max((xi - yi).abs());
            }
            if trial == 5 {
                let residual = matrix.dot(&Array1::from_vec(x)) - &b;
                assert!(residual.iter().all(|ri| ri.abs() < 1e-10));
            }
        }
        assert!(max_error < 1e-10);
        let [fresh, cached, cpp] = times.map(|mut t| {
            t.sort_by(f64::total_cmp);
            t[2]
        });
        eprintln!(
            "gaussian n={n} fresh_ms={fresh:.6} cached_ms={cached:.6} cpp_ms={cpp:.6} max_delta={max_error:e}"
        );
    }
    Ok(())
}
