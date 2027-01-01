//! Opt-in comparison of exact J algorithms on the same converged density.
//! Timings exclude the SCF and the build of the symmetry-packed AO integrals.

use super::*;
use crate::correlation::dft::RksOptions;
use crate::hamiltonian::hartree_fock::build_fock_matrix_with_exact_exchange_fraction;
use crate::molecule::Molecule;
use std::time::Instant;

/// Reproduce the indexed scalar traversal before the local row reduction.
/// The order of the packed density and per-worker sums matches the production
/// layout, including the factor of two for each distinct AO pair. The old
/// code is used only in this test to measure the cost of the inner loop.
fn indexed_coulomb(density: &Array2<f64>, eris: &PackedAoEri) -> Array2<f64> {
    let n = density.nrows();
    let mut d = Vec::with_capacity(n * (n + 1) / 2);
    for i in 0..n {
        for j in 0..=i {
            d.push(if i == j {
                density[(i, j)]
            } else {
                2.0 * density[(i, j)]
            });
        }
    }
    let workers = rayon::current_num_threads().min(d.len());
    let parts: Vec<_> = (0..workers)
        .into_par_iter()
        .map(|worker| {
            let mut j = vec![0.0; d.len()];
            for p in (worker..d.len()).step_by(workers) {
                let row = eris.pair_row(p);
                for q in 0..p {
                    let integral = row[q];
                    j[p] += integral * d[q];
                    j[q] += integral * d[p];
                }
                j[p] += row[p] * d[p];
            }
            j
        })
        .collect();
    let mut j = vec![0.0; d.len()];
    for part in parts {
        for (sum, value) in j.iter_mut().zip(part) {
            *sum += value;
        }
    }
    finish_coulomb_build(n, &d, j).unwrap().matrix
}

/// Compare the old and new exact Coulomb paths and the hybrid J/K builder
/// with the exchange coefficient set to zero. A converged spin-summed
/// LibXC PBE density and a single cc-pVDZ integral tensor are shared.
/// Set BEHEMOTH_COULOMB_TIMING_XYZ to an XYZ file in angstroms for a
/// closed-shell singlet. The default water case also works in a clean tree.
/// Each route is warmed up and then visits each ordering position twice.
#[test]
#[ignore = "timing study on a fixed LibXC PBE density"]
fn compare_packed_coulomb_algorithms() -> Result<()> {
    let xyz = match std::env::var_os("BEHEMOTH_COULOMB_TIMING_XYZ") {
        Some(path) => std::fs::read_to_string(path)?,
        None => "3
water
O 0 0 0
H 0 0.755 0.59
H 0 -0.755 0.59
"
        .into(),
    };
    let mut molecule = Molecule::new(&xyz).charge(0).multi(1).basis("cc-pvdz");
    let options = RksOptions {
        verbosity: 0,
        max_memory_mb: 20000,
        ..RksOptions::default()
    };
    let scf = molecule.density_functional_closed_shell_libxc(&options, "gga_x_pbe+gga_c_pbe")?;
    assert!(scf.converged);
    let density = &scf.density;
    let eris = scf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let core = Array2::zeros(density.dim());
    let names = ["indexed", "local", "hybrid_zero_exchange"];
    println!(
        "COULOMB_REFERENCE {} {:.12}",
        density.nrows(),
        scf.total_energy
    );
    let reference = indexed_coulomb(density, eris);
    let energy = 0.5 * (&reference * density).sum();
    let orders = [
        [0, 1, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
        [1, 0, 2],
        [0, 2, 1],
    ];
    for (round, order) in std::iter::once([0, 1, 2]).chain(orders).enumerate() {
        for index in order {
            let clock = Instant::now();
            let matrix = match index {
                0 => indexed_coulomb(density, eris),
                1 => build_coulomb_matrix(density, eris)?.matrix,
                _ => build_fock_matrix_with_exact_exchange_fraction(
                    &core,
                    density,
                    eris,
                    std::hint::black_box(0.0),
                )?,
            };
            let seconds = clock.elapsed().as_secs_f64();
            let error = (&matrix - &reference)
                .iter()
                .fold(0.0_f64, |max, x| max.max(x.abs()));
            let delta = 0.5 * (&matrix * density).sum() - energy;
            assert!(matrix.iter().all(|v| v.is_finite()));
            assert!(
                error < 1e-10 && delta.abs() < 1e-9,
                "{} {error} {delta}",
                names[index]
            );
            if index == 1 {
                assert_eq!(error, 0.0);
            }
            if round > 0 {
                println!(
                    "COULOMB {round} {} {seconds:.9} {error:.6e} {delta:.6e}",
                    names[index]
                );
            }
        }
    }
    Ok(())
}
