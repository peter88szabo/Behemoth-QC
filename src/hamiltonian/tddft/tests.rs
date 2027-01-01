use anyhow::Result;
use ndarray::{array, Array4};

use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfOptions};
use crate::molecule::Molecule;

use super::{
    build_exact_hybrid_gga_response_matrices, build_exact_lda_response_matrices,
    build_exact_rhf_response_matrices, build_exact_unrestricted_gga_response_matrices,
    build_exact_unrestricted_hybrid_gga_response_matrices, solve_exact_response, tdhf_from_rhf,
    ExactReferenceMethod, ExactResponseMode, ExactResponseOptions, ExactResponseSolver,
    ExactSpinChannel,
};

fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "actual={actual:.16e}, expected={expected:.16e}, error={:.3e}",
        (actual - expected).abs()
    );
}

#[test]
fn exact_rhf_matrices_follow_documented_chemist_index_order() -> Result<()> {
    let energies = [-0.8, -0.5, 0.2, 0.6];
    let mut ovov = Array4::<f64>::zeros((2, 2, 2, 2));
    // Symmetric configuration-pair values (ia|jb).
    for i in 0..2 {
        for a in 0..2 {
            for j in 0..2 {
                for b in 0..2 {
                    let left = i * 2 + a;
                    let right = j * 2 + b;
                    ovov[(i, a, j, b)] = 0.01 * (1 + left.min(right) + 4 * left.max(right)) as f64;
                }
            }
        }
    }
    let mut oovv = Array4::<f64>::zeros((2, 2, 2, 2));
    for i in 0..2 {
        for j in 0..2 {
            for a in 0..2 {
                for b in 0..2 {
                    // Symmetric separately in i/j and a/b, as (ij|ab) must be.
                    oovv[(i, j, a, b)] = 0.1 + 0.02 * i.max(j) as f64 + 0.003 * a.max(b) as f64;
                }
            }
        }
    }

    let singlet =
        build_exact_rhf_response_matrices(&energies, 2, &ovov, &oovv, ExactSpinChannel::Singlet)?;
    // row=(i=0,a=1), column=(j=1,b=0)
    let row = 1;
    let column = 2;
    assert_close(
        singlet.a[(row, column)],
        2.0 * ovov[(0, 1, 1, 0)] - oovv[(0, 1, 1, 0)],
        1.0e-15,
    );
    assert_close(
        singlet.b[(row, column)],
        2.0 * ovov[(0, 1, 1, 0)] - ovov[(0, 0, 1, 1)],
        1.0e-15,
    );
    assert_close(
        singlet.a[(row, row)],
        energies[3] - energies[0] + 2.0 * ovov[(0, 1, 0, 1)] - oovv[(0, 0, 1, 1)],
        1.0e-15,
    );
    for i in 0..4 {
        for j in 0..4 {
            assert_close(singlet.a[(i, j)], singlet.a[(j, i)], 1.0e-15);
            assert_close(singlet.b[(i, j)], singlet.b[(j, i)], 1.0e-15);
        }
    }

    let triplet =
        build_exact_rhf_response_matrices(&energies, 2, &ovov, &oovv, ExactSpinChannel::Triplet)?;
    assert_close(triplet.a[(row, column)], -oovv[(0, 1, 1, 0)], 1.0e-15);
    assert_close(triplet.b[(row, column)], -ovov[(0, 0, 1, 1)], 1.0e-15);
    Ok(())
}

#[test]
fn exact_lda_matrices_apply_the_closed_shell_spin_factors_once() -> Result<()> {
    let energies = [-0.7, -0.4, 0.1, 0.5];
    let mut ovov = Array4::<f64>::zeros((2, 2, 2, 2));
    for i in 0..2 {
        for a in 0..2 {
            for j in 0..2 {
                for b in 0..2 {
                    let left = i * 2 + a;
                    let right = j * 2 + b;
                    ovov[(i, a, j, b)] = 0.01 * (1 + left.min(right) + 4 * left.max(right)) as f64;
                }
            }
        }
    }
    let xc = array![
        [-0.20, -0.03, -0.02, -0.01],
        [-0.03, -0.18, -0.04, -0.02],
        [-0.02, -0.04, -0.16, -0.05],
        [-0.01, -0.02, -0.05, -0.14],
    ];

    let singlet =
        build_exact_lda_response_matrices(&energies, 2, &ovov, &xc, ExactSpinChannel::Singlet)?;
    let row = 1;
    let column = 2;
    assert_close(
        singlet.a[(row, column)],
        2.0 * ovov[(0, 1, 1, 0)] + xc[(row, column)],
        1.0e-15,
    );
    assert_close(singlet.b[(row, column)], singlet.a[(row, column)], 1.0e-15);
    assert_close(
        singlet.a[(row, row)],
        energies[3] - energies[0] + 2.0 * ovov[(0, 1, 0, 1)] + xc[(row, row)],
        1.0e-15,
    );

    let triplet =
        build_exact_lda_response_matrices(&energies, 2, &ovov, &xc, ExactSpinChannel::Triplet)?;
    assert_close(triplet.a[(row, column)], xc[(row, column)], 1.0e-15);
    assert_close(triplet.b[(row, column)], xc[(row, column)], 1.0e-15);
    assert_close(
        triplet.a[(row, row)],
        energies[3] - energies[0] + xc[(row, row)],
        1.0e-15,
    );
    Ok(())
}

#[test]
fn unrestricted_hybrid_gga_exchange_changes_only_equal_spin_blocks_with_correct_indices(
) -> Result<()> {
    let alpha_energies = [-0.7, 0.1, 0.4];
    let beta_energies = [-0.6, 0.2, 0.5];
    let mut aa_ovov = Array4::<f64>::zeros((1, 2, 1, 2));
    let mut ab_ovov = Array4::<f64>::zeros((1, 2, 1, 2));
    let mut bb_ovov = Array4::<f64>::zeros((1, 2, 1, 2));
    let mut aa_oovv = Array4::<f64>::zeros((1, 1, 2, 2));
    let mut bb_oovv = Array4::<f64>::zeros((1, 1, 2, 2));
    for a in 0..2 {
        for b in 0..2 {
            aa_ovov[(0, a, 0, b)] = 0.11 + 0.03 * a as f64 + 0.007 * b as f64;
            ab_ovov[(0, a, 0, b)] = 0.08 + 0.02 * a as f64 + 0.005 * b as f64;
            bb_ovov[(0, a, 0, b)] = 0.13 + 0.04 * a as f64 + 0.009 * b as f64;
            aa_oovv[(0, 0, a, b)] = 0.19 + 0.05 * a.max(b) as f64;
            bb_oovv[(0, 0, a, b)] = 0.23 + 0.06 * a.max(b) as f64;
        }
    }
    let xc = array![
        [-0.20, -0.03, -0.02, -0.01],
        [-0.03, -0.18, -0.04, -0.02],
        [-0.02, -0.04, -0.16, -0.05],
        [-0.01, -0.02, -0.05, -0.14],
    ];
    let pure = build_exact_unrestricted_gga_response_matrices(
        &alpha_energies,
        &beta_energies,
        1,
        1,
        &aa_ovov,
        &ab_ovov,
        &bb_ovov,
        &xc,
    )?;
    let fraction = 0.25;
    let hybrid = build_exact_unrestricted_hybrid_gga_response_matrices(
        &alpha_energies,
        &beta_energies,
        1,
        1,
        &aa_ovov,
        &ab_ovov,
        &bb_ovov,
        &aa_oovv,
        &bb_oovv,
        &xc,
        fraction,
    )?;
    assert_eq!(
        hybrid.reference_method,
        ExactReferenceMethod::UnrestrictedHybridGga
    );
    for a in 0..2 {
        for b in 0..2 {
            assert_close(
                hybrid.a[(a, b)] - pure.a[(a, b)],
                -fraction * aa_oovv[(0, 0, a, b)],
                1.0e-15,
            );
            assert_close(
                hybrid.b[(a, b)] - pure.b[(a, b)],
                -fraction * aa_ovov[(0, b, 0, a)],
                1.0e-15,
            );
            assert_close(
                hybrid.a[(2 + a, 2 + b)] - pure.a[(2 + a, 2 + b)],
                -fraction * bb_oovv[(0, 0, a, b)],
                1.0e-15,
            );
            assert_close(
                hybrid.b[(2 + a, 2 + b)] - pure.b[(2 + a, 2 + b)],
                -fraction * bb_ovov[(0, b, 0, a)],
                1.0e-15,
            );
            assert_close(hybrid.a[(a, 2 + b)], pure.a[(a, 2 + b)], 1.0e-15);
            assert_close(hybrid.b[(a, 2 + b)], pure.b[(a, 2 + b)], 1.0e-15);
        }
    }
    Ok(())
}

#[test]
fn exact_hybrid_gga_matrices_apply_exchange_fraction_with_rhf_index_order() -> Result<()> {
    let energies = [-0.7, -0.4, 0.1, 0.5];
    let mut ovov = Array4::<f64>::zeros((2, 2, 2, 2));
    let mut oovv = Array4::<f64>::zeros((2, 2, 2, 2));
    for i in 0..2 {
        for a in 0..2 {
            for j in 0..2 {
                for b in 0..2 {
                    let left = i * 2 + a;
                    let right = j * 2 + b;
                    ovov[(i, a, j, b)] = 0.01 * (1 + left.min(right) + 4 * left.max(right)) as f64;
                    oovv[(i, j, a, b)] = 0.1 + 0.02 * i.max(j) as f64 + 0.003 * a.max(b) as f64;
                }
            }
        }
    }
    let xc = array![
        [-0.20, -0.03, -0.02, -0.01],
        [-0.03, -0.18, -0.04, -0.02],
        [-0.02, -0.04, -0.16, -0.05],
        [-0.01, -0.02, -0.05, -0.14],
    ];
    let fraction = 0.25;
    let matrices = build_exact_hybrid_gga_response_matrices(
        &energies,
        2,
        &ovov,
        &oovv,
        &xc,
        fraction,
        ExactSpinChannel::Singlet,
    )?;
    let row = 1; // i=0, a=1
    let column = 2; // j=1, b=0
    assert_close(
        matrices.a[(row, column)],
        2.0 * ovov[(0, 1, 1, 0)] + xc[(row, column)] - fraction * oovv[(0, 1, 1, 0)],
        1.0e-15,
    );
    assert_close(
        matrices.b[(row, column)],
        2.0 * ovov[(0, 1, 1, 0)] + xc[(row, column)] - fraction * ovov[(0, 0, 1, 1)],
        1.0e-15,
    );
    assert_close(
        matrices.a[(row, row)],
        energies[3] - energies[0] + 2.0 * ovov[(0, 1, 0, 1)] + xc[(row, row)]
            - fraction * oovv[(0, 0, 1, 1)],
        1.0e-15,
    );
    Ok(())
}

#[test]
fn one_configuration_tdhf_matches_closed_form_frequency() -> Result<()> {
    let energies = [-0.5, 0.5];
    let ovov = Array4::from_elem((1, 1, 1, 1), 0.2);
    let oovv = Array4::from_elem((1, 1, 1, 1), 0.1);
    let matrices =
        build_exact_rhf_response_matrices(&energies, 1, &ovov, &oovv, ExactSpinChannel::Singlet)?;
    let a = matrices.a[(0, 0)];
    let b = matrices.b[(0, 0)];
    let options = ExactResponseOptions {
        response_mode: ExactResponseMode::Coupled,
        number_of_roots: None,
        max_memory_mb: 64,
        ..ExactResponseOptions::default()
    };
    let result = solve_exact_response(matrices, &options, None)?;
    assert_close(
        result.excitation_energies[0],
        (a * a - b * b).sqrt(),
        2.0e-14,
    );
    Ok(())
}

#[test]
fn zero_b_makes_tdhf_identical_to_tda() -> Result<()> {
    let configurations = vec![
        super::ExactConfiguration {
            spin: None,
            occupied: 0,
            virtual_orbital: 1,
            energy_gap: 0.8,
        },
        super::ExactConfiguration {
            spin: None,
            occupied: 0,
            virtual_orbital: 2,
            energy_gap: 1.1,
        },
    ];
    let matrices = super::ExactResponseMatrices {
        reference_method: super::ExactReferenceMethod::Rhf,
        configurations,
        a: array![[0.9, 0.12], [0.12, 1.2]],
        b: array![[0.0, 0.0], [0.0, 0.0]],
    };
    let tda = solve_exact_response(
        matrices.clone(),
        &ExactResponseOptions {
            response_mode: ExactResponseMode::Tda,
            number_of_roots: None,
            max_memory_mb: 64,
            ..ExactResponseOptions::default()
        },
        None,
    )?;
    let tdhf = solve_exact_response(
        matrices,
        &ExactResponseOptions {
            response_mode: ExactResponseMode::Coupled,
            number_of_roots: None,
            max_memory_mb: 64,
            ..ExactResponseOptions::default()
        },
        None,
    )?;
    for root in 0..2 {
        assert_close(
            tdhf.excitation_energies[root],
            tda.excitation_energies[root],
            2.0e-14,
        );
    }
    Ok(())
}

#[test]
fn exact_tda_davidson_lowest_roots_match_dense_reference() -> Result<()> {
    let dimension = 18;
    let configurations = (0..dimension)
        .map(|index| super::ExactConfiguration {
            spin: None,
            occupied: index / 6,
            virtual_orbital: 3 + index % 6,
            energy_gap: 0.4 + 0.03 * index as f64,
        })
        .collect::<Vec<_>>();
    let mut a = ndarray::Array2::<f64>::zeros((dimension, dimension));
    for row in 0..dimension {
        for column in 0..=row {
            let value = if row == column {
                0.55 + 0.04 * row as f64
            } else {
                0.006 * ((1 + row + 3 * column) as f64).sin()
            };
            a[(row, column)] = value;
            a[(column, row)] = value;
        }
    }
    let matrices = super::ExactResponseMatrices {
        reference_method: ExactReferenceMethod::Gga,
        configurations,
        a,
        b: ndarray::Array2::zeros((dimension, dimension)),
    };
    let dense = solve_exact_response(
        matrices.clone(),
        &ExactResponseOptions {
            solver: ExactResponseSolver::Dense,
            number_of_roots: Some(5),
            ..ExactResponseOptions::default()
        },
        None,
    )?;
    let davidson = solve_exact_response(
        matrices.clone(),
        &ExactResponseOptions {
            solver: ExactResponseSolver::Davidson,
            number_of_roots: Some(5),
            davidson_tolerance: 1.0e-11,
            ..ExactResponseOptions::default()
        },
        None,
    )?;
    for root in 0..5 {
        assert_close(
            davidson.excitation_energies[root],
            dense.excitation_energies[root],
            2.0e-10,
        );
    }
    assert!(davidson.diagnostics.davidson_iterations.is_some());
    assert!(davidson.diagnostics.maximum_davidson_residual.unwrap() < 1.0e-11);

    let coupled_error = solve_exact_response(
        matrices,
        &ExactResponseOptions {
            response_mode: ExactResponseMode::Coupled,
            solver: ExactResponseSolver::Davidson,
            number_of_roots: Some(2),
            ..ExactResponseOptions::default()
        },
        None,
    )
    .unwrap_err();
    assert!(coupled_error.to_string().contains("supports TDA only"));
    Ok(())
}

#[test]
fn singlet_transition_dipole_has_closed_shell_sqrt_two_factor() -> Result<()> {
    let energies = [-0.5, 0.4];
    let ovov = Array4::zeros((1, 1, 1, 1));
    let oovv = Array4::zeros((1, 1, 1, 1));
    let matrices =
        build_exact_rhf_response_matrices(&energies, 1, &ovov, &oovv, ExactSpinChannel::Singlet)?;
    let dipoles = [array![[0.3]], array![[-0.2]], array![[0.1]]];
    let result = solve_exact_response(
        matrices,
        &ExactResponseOptions {
            number_of_roots: None,
            max_memory_mb: 64,
            ..ExactResponseOptions::default()
        },
        Some(&dipoles),
    )?;
    let transition = result.transition_dipoles.unwrap()[0];
    let factor = 2.0_f64.sqrt();
    assert_close(transition[0].abs(), factor * 0.3, 1.0e-14);
    assert_close(transition[1].abs(), factor * 0.2, 1.0e-14);
    assert_close(transition[2].abs(), factor * 0.1, 1.0e-14);
    Ok(())
}

#[test]
fn h2_rhf_adapter_matches_an_independent_ao_contraction() -> Result<()> {
    let mut molecule = Molecule::new(
        "2
H2 at 1.4 bohr
H 0.0 0.0 0.0
H 0.0 0.0 0.740848
",
    )
    .charge(0)
    .multi(1)
    .basis("sto-3g");
    let rhf = restricted_hartree_fock(
        &mut molecule,
        &RhfOptions {
            verbosity: 0,
            ..RhfOptions::default()
        },
    )?;
    let packed = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let coefficients = &rhf.molecular_orbitals;
    let mut iaia = 0.0;
    let mut iiaa = 0.0;
    for mu in 0..2 {
        for nu in 0..2 {
            for lambda in 0..2 {
                for sigma in 0..2 {
                    let eri = packed.get(mu, nu, lambda, sigma);
                    iaia += coefficients[(mu, 0)]
                        * coefficients[(nu, 1)]
                        * coefficients[(lambda, 0)]
                        * coefficients[(sigma, 1)]
                        * eri;
                    iiaa += coefficients[(mu, 0)]
                        * coefficients[(nu, 0)]
                        * coefficients[(lambda, 1)]
                        * coefficients[(sigma, 1)]
                        * eri;
                }
            }
        }
    }
    let a = rhf.orbital_energies[1] - rhf.orbital_energies[0] + 2.0 * iaia - iiaa;
    let b = iaia;
    let expected = (a * a - b * b).sqrt();
    let response = tdhf_from_rhf(
        &mut molecule,
        &rhf,
        ExactResponseOptions {
            response_mode: ExactResponseMode::Coupled,
            number_of_roots: Some(1),
            max_memory_mb: 64,
            ..ExactResponseOptions::default()
        },
    )?;
    assert_close(response.excitation_energies[0], expected, 2.0e-12);
    assert!(response.oscillator_strengths.as_ref().unwrap()[0].is_finite());

    // Independent PySCF RHF response references for this geometry/basis.
    for (mode, spin, reference) in [
        (
            ExactResponseMode::Tda,
            ExactSpinChannel::Singlet,
            0.947_422_694_642_989,
        ),
        (
            ExactResponseMode::Tda,
            ExactSpinChannel::Triplet,
            0.584_906_875_722_665,
        ),
        (
            ExactResponseMode::Coupled,
            ExactSpinChannel::Singlet,
            0.929_922_218_566_001,
        ),
        (
            ExactResponseMode::Coupled,
            ExactSpinChannel::Triplet,
            0.556_112_959_321_917,
        ),
    ] {
        let result = tdhf_from_rhf(
            &mut molecule,
            &rhf,
            ExactResponseOptions {
                response_mode: mode,
                spin_channel: spin,
                number_of_roots: Some(1),
                max_memory_mb: 64,
                ..ExactResponseOptions::default()
            },
        )?;
        assert_close(result.excitation_energies[0], reference, 2.0e-7);
        if mode == ExactResponseMode::Tda {
            let matrix_free = tdhf_from_rhf(
                &mut molecule,
                &rhf,
                ExactResponseOptions {
                    response_mode: mode,
                    spin_channel: spin,
                    solver: ExactResponseSolver::Davidson,
                    number_of_roots: Some(1),
                    max_memory_mb: 64,
                    davidson_tolerance: 1.0e-11,
                    ..ExactResponseOptions::default()
                },
            )?;
            assert_close(
                matrix_free.excitation_energies[0],
                result.excitation_energies[0],
                2.0e-10,
            );
            assert!(
                matrix_free
                    .diagnostics
                    .operator_timings
                    .unwrap()
                    .applications
                    > 0
            );
        }
    }
    Ok(())
}

#[cfg(feature = "libxc")]
#[test]
fn water_svwn5_exact_response_matches_pyscf_2_12_1() -> Result<()> {
    use crate::correlation::dft::{
        restricted_kohn_sham_lda, GridPruning, MolecularGridOptions, RksOptions,
    };

    use super::lda_tddft_from_rks;

    const WATER: &str = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";
    let mut molecule = Molecule::new(WATER)
        .name("exact_lda_tddft_water_reference")
        .charge(0)
        .multi(1)
        .basis("sto-3g");
    let rks_options = RksOptions {
        grid: MolecularGridOptions {
            radial_points: 75,
            angular_points: 302,
            pruning: GridPruning::None,
            weight_cutoff: 0.0,
            ..MolecularGridOptions::default()
        },
        verbosity: 0,
        ..RksOptions::default()
    };
    let rks = restricted_kohn_sham_lda(&mut molecule, &rks_options)?;
    assert!(rks.converged);
    // PySCF 2.12.1: RKS LDA,VWN5, identical unpruned 75x302 grid,
    // Treutler-Ahlrichs radial rule and original Becke partition.
    assert_close(rks.total_energy, -74.725_018_627_324_45, 5.0e-7);

    let references = [
        (
            ExactResponseMode::Tda,
            [
                0.452_230_974_496_223,
                0.525_877_380_283_789,
                0.553_563_094_428_733,
                0.681_584_730_319_190,
                0.825_972_524_558_930,
                1.019_641_329_127_232,
                1.365_214_391_459_087,
                1.427_455_537_510_861,
            ],
            [
                0.002_561_224_858_013,
                0.0,
                0.084_281_759_691_475,
                0.072_100_304_087_051,
                1.010_358_192_929_106,
                0.503_424_514_209_976,
                0.109_563_549_526_173,
                0.425_904_322_844_996,
            ],
        ),
        (
            ExactResponseMode::Coupled,
            [
                0.449_607_596_083_761,
                0.525_379_658_444_659,
                0.548_495_719_383_368,
                0.676_558_056_299_238,
                0.815_431_975_561_493,
                0.997_386_936_664_848,
                1.361_708_529_936_545,
                1.387_424_908_306_841,
            ],
            [
                0.002_285_749_804_398,
                0.0,
                0.071_969_450_229_555,
                0.069_251_857_493_906,
                0.822_355_725_237_799,
                0.401_070_916_169_569,
                0.096_283_906_204_454,
                0.214_639_845_414_358,
            ],
        ),
    ];
    for (mode, energy_reference, oscillator_reference) in references {
        let result = lda_tddft_from_rks(
            &mut molecule,
            &rks,
            &rks_options,
            ExactResponseOptions {
                response_mode: mode,
                spin_channel: ExactSpinChannel::Singlet,
                number_of_roots: Some(energy_reference.len()),
                max_memory_mb: 256,
                ..ExactResponseOptions::default()
            },
        )?;
        println!(
            "{} roots (Hartree): {:?}",
            result.reference_method.response_name(mode),
            result.excitation_energies
        );
        println!(
            "{} oscillator strengths: {:?}",
            result.reference_method.response_name(mode),
            result.oscillator_strengths.as_ref().unwrap()
        );
        for (root, (&actual, expected)) in result
            .excitation_energies
            .iter()
            .zip(energy_reference)
            .enumerate()
        {
            assert!(
                (actual - expected).abs() < 5.0e-6,
                "{} root {}: Behemoth={actual:.12}, PySCF={expected:.12}, difference={:.3e} Hartree",
                result.reference_method.response_name(mode),
                root + 1,
                (actual - expected).abs()
            );
        }
        for (root, (&actual, expected)) in result
            .oscillator_strengths
            .as_ref()
            .unwrap()
            .iter()
            .zip(oscillator_reference)
            .enumerate()
        {
            assert!(
                (actual - expected).abs() < 2.0e-5,
                "{} root {} oscillator strength: Behemoth={actual:.12}, PySCF={expected:.12}, difference={:.3e}",
                result.reference_method.response_name(mode),
                root + 1,
                (actual - expected).abs()
            );
        }
    }
    Ok(())
}

#[cfg(feature = "libxc")]
#[test]
fn water_pbe_exact_response_matches_pyscf_2_12_1() -> Result<()> {
    use crate::correlation::dft::{
        restricted_kohn_sham_pbe, GridPruning, MolecularGridOptions, RksOptions,
    };

    use super::pbe_tddft_from_rks;

    const WATER: &str = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";
    let mut molecule = Molecule::new(WATER)
        .name("exact_pbe_tddft_water_reference")
        .charge(0)
        .multi(1)
        .basis("sto-3g");
    let rks_options = RksOptions {
        grid: MolecularGridOptions {
            radial_points: 75,
            angular_points: 302,
            pruning: GridPruning::None,
            weight_cutoff: 0.0,
            ..MolecularGridOptions::default()
        },
        verbosity: 0,
        ..RksOptions::default()
    };
    let rks = restricted_kohn_sham_pbe(&mut molecule, &rks_options)?;
    assert!(rks.converged);
    assert_close(rks.total_energy, -75.218_368_874_164_50, 5.0e-7);

    let references = [
        (
            ExactResponseMode::Tda,
            [
                0.449_982_327_332_821,
                0.524_374_851_797_528,
                0.559_347_032_867_559,
                0.683_574_540_981_761,
                0.824_407_866_006_948,
                1.019_399_857_109_385,
                1.367_127_002_802_941,
                1.422_012_077_160_743,
            ],
            [
                0.002_300_763_273_985,
                0.0,
                0.087_385_630_387_039,
                0.067_064_781_271_790,
                1.043_038_902_914_445,
                0.530_926_416_367_075,
                0.091_097_219_187_503,
                0.400_196_080_824_378,
            ],
        ),
        (
            ExactResponseMode::Coupled,
            [
                0.447_807_658_919_716,
                0.524_025_205_389_117,
                0.554_261_333_651_001,
                0.679_031_579_553_339,
                0.814_156_240_731_069,
                0.996_561_304_604_251,
                1.363_998_578_212_027,
                1.384_567_146_287_968,
            ],
            [
                0.002_074_840_308_242,
                0.0,
                0.074_768_514_692_102,
                0.065_052_954_114_739,
                0.853_397_947_185_346,
                0.419_897_336_338_055,
                0.082_065_956_405_675,
                0.199_331_893_653_293,
            ],
        ),
    ];
    for (mode, energy_reference, oscillator_reference) in references {
        let result = pbe_tddft_from_rks(
            &mut molecule,
            &rks,
            &rks_options,
            ExactResponseOptions {
                response_mode: mode,
                spin_channel: ExactSpinChannel::Singlet,
                number_of_roots: Some(energy_reference.len()),
                max_memory_mb: 256,
                ..ExactResponseOptions::default()
            },
        )?;
        println!(
            "{} PBE roots (Hartree): {:?}",
            result.reference_method.response_name(mode),
            result.excitation_energies
        );
        println!(
            "{} PBE oscillator strengths: {:?}",
            result.reference_method.response_name(mode),
            result.oscillator_strengths.as_ref().unwrap()
        );
        for (root, (&actual, expected)) in result
            .excitation_energies
            .iter()
            .zip(energy_reference)
            .enumerate()
        {
            assert!(
                (actual - expected).abs() < 8.0e-6,
                "{} PBE root {}: Behemoth={actual:.12}, PySCF={expected:.12}, difference={:.3e} Hartree",
                result.reference_method.response_name(mode),
                root + 1,
                (actual - expected).abs()
            );
        }
        for (root, (&actual, expected)) in result
            .oscillator_strengths
            .as_ref()
            .unwrap()
            .iter()
            .zip(oscillator_reference)
            .enumerate()
        {
            assert!(
                (actual - expected).abs() < 3.0e-5,
                "{} PBE root {} oscillator strength: Behemoth={actual:.12}, PySCF={expected:.12}, difference={:.3e}",
                result.reference_method.response_name(mode),
                root + 1,
                (actual - expected).abs()
            );
        }
    }
    Ok(())
}

#[cfg(feature = "libxc")]
#[test]
fn water_pbe_triplet_response_matches_pyscf_2_12_1() -> Result<()> {
    use crate::correlation::dft::{
        restricted_kohn_sham_pbe, GridPruning, MolecularGridOptions, RksOptions,
    };

    use super::pbe_tddft_from_rks;

    const WATER: &str = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";
    let mut molecule = Molecule::new(WATER)
        .name("exact_pbe_triplet_tddft_water_reference")
        .charge(0)
        .multi(1)
        .basis("sto-3g");
    let rks_options = RksOptions {
        grid: MolecularGridOptions {
            radial_points: 75,
            angular_points: 302,
            pruning: GridPruning::None,
            weight_cutoff: 0.0,
            ..MolecularGridOptions::default()
        },
        verbosity: 0,
        ..RksOptions::default()
    };
    let rks = restricted_kohn_sham_pbe(&mut molecule, &rks_options)?;
    assert!(rks.converged);

    let references = [
        (
            ExactResponseMode::Tda,
            [
                0.375_414_773_125_097,
                0.470_227_660_496_636,
                0.476_326_385_508_116,
                0.556_424_772_950_321,
                0.677_591_747_411_574,
                0.748_629_485_951_994,
                1.143_794_505_407_770,
                1.254_976_480_771_596,
            ],
        ),
        (
            ExactResponseMode::Coupled,
            [
                0.374_183_386_812_074,
                0.467_207_729_122_579,
                0.475_448_706_044_321,
                0.552_904_771_636_021,
                0.675_054_958_459_101,
                0.743_713_937_426_764,
                1.141_896_586_725_176,
                1.253_789_979_658_090,
            ],
        ),
    ];
    for (mode, energy_reference) in references {
        let result = pbe_tddft_from_rks(
            &mut molecule,
            &rks,
            &rks_options,
            ExactResponseOptions {
                response_mode: mode,
                spin_channel: ExactSpinChannel::Triplet,
                number_of_roots: Some(energy_reference.len()),
                max_memory_mb: 256,
                ..ExactResponseOptions::default()
            },
        )?;
        println!(
            "triplet {} PBE roots (Hartree): {:?}",
            result.reference_method.response_name(mode),
            result.excitation_energies
        );
        for (root, (&actual, expected)) in result
            .excitation_energies
            .iter()
            .zip(energy_reference)
            .enumerate()
        {
            assert!(
                (actual - expected).abs() < 8.0e-6,
                "triplet {} PBE root {}: Behemoth={actual:.12}, PySCF={expected:.12}, difference={:.3e} Hartree",
                result.reference_method.response_name(mode),
                root + 1,
                (actual - expected).abs()
            );
        }
        assert!(result
            .oscillator_strengths
            .as_ref()
            .unwrap()
            .iter()
            .all(|strength| strength.abs() < 1.0e-20));
    }
    Ok(())
}

#[cfg(feature = "libxc")]
#[test]
fn water_pbe0_exact_response_matches_pyscf_2_12_1() -> Result<()> {
    use crate::correlation::dft::{GridPruning, MolecularGridOptions, RksOptions};

    use super::hybrid_gga_tddft_from_rks;

    const WATER: &str = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";
    let mut molecule = Molecule::new(WATER)
        .name("exact_pbe0_tddft_water_reference")
        .charge(0)
        .multi(1)
        .basis("sto-3g");
    let rks_options = RksOptions {
        grid: MolecularGridOptions {
            radial_points: 75,
            angular_points: 302,
            pruning: GridPruning::None,
            weight_cutoff: 0.0,
            ..MolecularGridOptions::default()
        },
        verbosity: 0,
        ..RksOptions::default()
    };
    let functional = "hyb_gga_xc_pbeh";
    let rks = molecule.density_functional_closed_shell_libxc(&rks_options, functional)?;
    assert!(rks.converged);
    assert_close(rks.exact_exchange_fraction, 0.25, 1.0e-14);
    assert_close(rks.total_energy, -75.239_492_987_155_02, 8.0e-7);

    let references = [
        (
            ExactResponseMode::Tda,
            [
                0.468_420_995_343_488,
                0.539_043_733_388_253,
                0.585_515_678_810_691,
                0.697_899_021_192_809,
                0.830_478_965_026_608,
                1.042_411_934_248_987,
                1.410_535_593_124_854,
                1.443_686_760_133_160,
            ],
            [
                0.002_581_035_449_749,
                0.0,
                0.086_769_896_945_129,
                0.065_041_385_195_334,
                1.061_089_255_966_028,
                0.595_814_534_005_488,
                0.066_362_417_725_789,
                0.330_851_709_834_380,
            ],
        ),
        (
            ExactResponseMode::Coupled,
            [
                0.466_379_027_127_600,
                0.538_628_483_950_182,
                0.580_962_824_935_131,
                0.694_165_856_916_386,
                0.822_425_725_920_511,
                1.019_189_637_777_344,
                1.408_079_365_812_738,
                1.413_136_996_491_395,
            ],
            [
                0.002_340_299_215_404,
                0.0,
                0.074_946_182_606_645,
                0.062_694_139_067_545,
                0.893_129_855_513_957,
                0.470_382_117_857_867,
                0.062_194_955_895_082,
                0.163_247_493_807_097,
            ],
        ),
    ];
    for (mode, energy_reference, oscillator_reference) in references {
        let result = hybrid_gga_tddft_from_rks(
            &mut molecule,
            &rks,
            &rks_options,
            functional,
            ExactResponseOptions {
                response_mode: mode,
                spin_channel: ExactSpinChannel::Singlet,
                number_of_roots: Some(energy_reference.len()),
                max_memory_mb: 256,
                ..ExactResponseOptions::default()
            },
        )?;
        if mode == ExactResponseMode::Tda {
            let matrix_free = hybrid_gga_tddft_from_rks(
                &mut molecule,
                &rks,
                &rks_options,
                functional,
                ExactResponseOptions {
                    response_mode: mode,
                    spin_channel: ExactSpinChannel::Singlet,
                    solver: ExactResponseSolver::Davidson,
                    number_of_roots: Some(energy_reference.len()),
                    max_memory_mb: 256,
                    davidson_tolerance: 1.0e-10,
                    ..ExactResponseOptions::default()
                },
            )?;
            for root in 0..energy_reference.len() {
                assert_close(
                    matrix_free.excitation_energies[root],
                    result.excitation_energies[root],
                    3.0e-9,
                );
                assert_close(
                    matrix_free.oscillator_strengths.as_ref().unwrap()[root],
                    result.oscillator_strengths.as_ref().unwrap()[root],
                    3.0e-8,
                );
            }
            assert!(
                matrix_free
                    .diagnostics
                    .operator_timings
                    .unwrap()
                    .applications
                    > 0
            );
        }
        println!(
            "{} PBE0 roots (Hartree): {:?}",
            result.reference_method.response_name(mode),
            result.excitation_energies
        );
        println!(
            "{} PBE0 oscillator strengths: {:?}",
            result.reference_method.response_name(mode),
            result.oscillator_strengths.as_ref().unwrap()
        );
        for (root, (&actual, expected)) in result
            .excitation_energies
            .iter()
            .zip(energy_reference)
            .enumerate()
        {
            assert!(
                (actual - expected).abs() < 8.0e-6,
                "{} PBE0 root {}: Behemoth={actual:.12}, PySCF={expected:.12}, difference={:.3e} Hartree",
                result.reference_method.response_name(mode),
                root + 1,
                (actual - expected).abs()
            );
        }
        for (root, (&actual, expected)) in result
            .oscillator_strengths
            .as_ref()
            .unwrap()
            .iter()
            .zip(oscillator_reference)
            .enumerate()
        {
            assert!(
                (actual - expected).abs() < 3.0e-5,
                "{} PBE0 root {} oscillator strength: Behemoth={actual:.12}, PySCF={expected:.12}, difference={:.3e}",
                result.reference_method.response_name(mode),
                root + 1,
                (actual - expected).abs()
            );
        }
    }
    Ok(())
}

#[cfg(feature = "libxc")]
#[test]
fn methyl_radical_unrestricted_lda_response_matches_pyscf_2_12_1() -> Result<()> {
    use crate::correlation::dft::{
        unrestricted_kohn_sham_lda, GridPruning, MolecularGridOptions, RksOptions,
    };

    use super::unrestricted_lda_tddft_from_uks;

    const METHYL: &str = "4
planar methyl radical
C 0.000000 0.000000 0.000000
H 0.000000 1.080000 0.000000
H 0.935307 -0.540000 0.000000
H -0.935307 -0.540000 0.000000
";
    let mut molecule = Molecule::new(METHYL)
        .name("exact_unrestricted_lda_tddft_methyl_reference")
        .charge(0)
        .multi(2)
        .basis("sto-3g");
    let uks_options = RksOptions {
        grid: MolecularGridOptions {
            radial_points: 50,
            angular_points: 194,
            pruning: GridPruning::None,
            weight_cutoff: 0.0,
            ..MolecularGridOptions::default()
        },
        verbosity: 0,
        ..RksOptions::default()
    };
    let uks = unrestricted_kohn_sham_lda(&mut molecule, &uks_options)?;
    assert!(uks.converged);
    assert_eq!((uks.alpha_electrons, uks.beta_electrons), (5, 4));
    assert_close(uks.total_energy, -38.924_776_927_786_446, 5.0e-6);

    let references = [
        (
            ExactResponseMode::Tda,
            [
                0.309_510_758_172_669,
                0.309_510_979_924_817,
                0.466_280_927_250_015,
                0.558_439_476_651_486,
                0.558_439_949_029_094,
            ],
            [0.0, 0.0, 0.002_569_125_562_985, 0.0, 0.0],
        ),
        (
            ExactResponseMode::Coupled,
            [
                0.309_224_901_657_342,
                0.309_225_123_297_158,
                0.465_041_461_245_940,
                0.558_170_395_111_026,
                0.558_170_867_989_190,
            ],
            [0.0, 0.0, 0.003_344_401_473_022, 0.0, 0.0],
        ),
    ];
    for (mode, energy_reference, oscillator_reference) in references {
        let result = unrestricted_lda_tddft_from_uks(
            &mut molecule,
            &uks,
            &uks_options,
            ExactResponseOptions {
                response_mode: mode,
                spin_channel: ExactSpinChannel::Unrestricted,
                number_of_roots: Some(energy_reference.len()),
                max_memory_mb: 256,
                ..ExactResponseOptions::default()
            },
        )?;
        println!(
            "{} CH3 roots (Hartree): {:?}",
            result.reference_method.response_name(mode),
            result.excitation_energies
        );
        println!(
            "{} CH3 oscillator strengths: {:?}",
            result.reference_method.response_name(mode),
            result.oscillator_strengths.as_ref().unwrap()
        );
        for (root, (&actual, expected)) in result
            .excitation_energies
            .iter()
            .zip(energy_reference)
            .enumerate()
        {
            assert!(
                (actual - expected).abs() < 8.0e-6,
                "{} CH3 root {}: Behemoth={actual:.12}, PySCF={expected:.12}, difference={:.3e} Hartree",
                result.reference_method.response_name(mode),
                root + 1,
                (actual - expected).abs()
            );
        }
        for (root, (&actual, expected)) in result
            .oscillator_strengths
            .as_ref()
            .unwrap()
            .iter()
            .zip(oscillator_reference)
            .enumerate()
        {
            assert!(
                (actual - expected).abs() < 3.0e-5,
                "{} CH3 root {} oscillator strength: Behemoth={actual:.12}, PySCF={expected:.12}, difference={:.3e}",
                result.reference_method.response_name(mode),
                root + 1,
                (actual - expected).abs()
            );
        }
    }
    Ok(())
}

#[cfg(feature = "libxc")]
#[test]
fn methyl_radical_unrestricted_pbe_response_matches_pyscf_2_12_1() -> Result<()> {
    use crate::correlation::dft::{GridPruning, MolecularGridOptions, RksOptions};

    use super::unrestricted_gga_tddft_from_uks;

    const METHYL: &str = "4
planar methyl radical
C 0.000000 0.000000 0.000000
H 0.000000 1.080000 0.000000
H 0.935307 -0.540000 0.000000
H -0.935307 -0.540000 0.000000
";
    let mut molecule = Molecule::new(METHYL)
        .name("exact_unrestricted_pbe_tddft_methyl_reference")
        .charge(0)
        .multi(2)
        .basis("sto-3g");
    let uks_options = RksOptions {
        grid: MolecularGridOptions {
            radial_points: 50,
            angular_points: 194,
            pruning: GridPruning::None,
            weight_cutoff: 0.0,
            ..MolecularGridOptions::default()
        },
        verbosity: 0,
        ..RksOptions::default()
    };
    let functional_specification = "gga_x_pbe+gga_c_pbe";
    let uks =
        molecule.density_functional_unrestricted_libxc(&uks_options, functional_specification)?;
    assert!(uks.converged);
    assert_eq!((uks.alpha_electrons, uks.beta_electrons), (5, 4));
    assert_close(uks.total_energy, -39.274_711_899_903_98, 5.0e-6);

    let references = [
        (
            ExactResponseMode::Tda,
            [
                0.329_507_488_955_262,
                0.329_508_694_408_412,
                0.462_323_653_390_988,
                0.562_446_992_469_321,
                0.562_447_586_566_797,
            ],
            [0.0, 0.0, 0.000_944_716_349_372, 0.0, 0.0],
        ),
        (
            ExactResponseMode::Coupled,
            [
                0.328_817_285_288_021,
                0.328_818_555_498_446,
                0.459_987_348_272_254,
                0.562_088_724_441_580,
                0.562_089_318_953_422,
            ],
            [0.0, 0.0, 0.001_882_021_004_788, 0.0, 0.0],
        ),
    ];
    for (mode, energy_reference, oscillator_reference) in references {
        let result = unrestricted_gga_tddft_from_uks(
            &mut molecule,
            &uks,
            &uks_options,
            functional_specification,
            ExactResponseOptions {
                response_mode: mode,
                spin_channel: ExactSpinChannel::Unrestricted,
                number_of_roots: Some(energy_reference.len()),
                max_memory_mb: 256,
                ..ExactResponseOptions::default()
            },
        )?;
        println!(
            "{} CH3 roots (Hartree): {:?}",
            result.reference_method.response_name(mode),
            result.excitation_energies
        );
        println!(
            "{} CH3 oscillator strengths: {:?}",
            result.reference_method.response_name(mode),
            result.oscillator_strengths.as_ref().unwrap()
        );
        for (root, (&actual, expected)) in result
            .excitation_energies
            .iter()
            .zip(energy_reference)
            .enumerate()
        {
            assert!(
                (actual - expected).abs() < 8.0e-6,
                "{} CH3 root {}: Behemoth={actual:.12}, PySCF={expected:.12}, difference={:.3e} Hartree",
                result.reference_method.response_name(mode),
                root + 1,
                (actual - expected).abs()
            );
        }
        for (root, (&actual, expected)) in result
            .oscillator_strengths
            .as_ref()
            .unwrap()
            .iter()
            .zip(oscillator_reference)
            .enumerate()
        {
            assert!(
                (actual - expected).abs() < 3.0e-5,
                "{} CH3 root {} oscillator strength: Behemoth={actual:.12}, PySCF={expected:.12}, difference={:.3e}",
                result.reference_method.response_name(mode),
                root + 1,
                (actual - expected).abs()
            );
        }
    }
    Ok(())
}

#[cfg(feature = "libxc")]
#[test]
fn methyl_radical_unrestricted_pbe0_response_matches_pyscf_2_12_1() -> Result<()> {
    use crate::correlation::dft::{GridPruning, MolecularGridOptions, RksOptions};

    use super::unrestricted_hybrid_gga_tddft_from_uks;

    const METHYL: &str = "4
planar methyl radical
C 0.000000 0.000000 0.000000
H 0.000000 1.080000 0.000000
H 0.935307 -0.540000 0.000000
H -0.935307 -0.540000 0.000000
";
    let mut molecule = Molecule::new(METHYL)
        .name("exact_unrestricted_pbe0_tddft_methyl_reference")
        .charge(0)
        .multi(2)
        .basis("sto-3g");
    let uks_options = RksOptions {
        grid: MolecularGridOptions {
            radial_points: 50,
            angular_points: 194,
            pruning: GridPruning::None,
            weight_cutoff: 0.0,
            ..MolecularGridOptions::default()
        },
        verbosity: 0,
        ..RksOptions::default()
    };
    let functional_specification = "hyb_gga_xc_pbeh";
    let uks =
        molecule.density_functional_unrestricted_libxc(&uks_options, functional_specification)?;
    assert!(uks.converged);
    assert_eq!((uks.alpha_electrons, uks.beta_electrons), (5, 4));
    assert_close(uks.exact_exchange_fraction, 0.25, 1.0e-14);
    assert_close(uks.total_energy, -39.291_970_163_855, 5.0e-6);

    let references = [
        (
            ExactResponseMode::Tda,
            [
                0.339_580_381_287_343,
                0.339_581_321_769_404,
                0.479_631_862_866_262,
                0.577_965_723_568_477,
                0.577_966_073_631_508,
            ],
            [0.0, 0.0, 0.000_276_339_103_375, 0.0, 0.0],
        ),
        (
            ExactResponseMode::Coupled,
            [
                0.339_069_073_140_283,
                0.339_070_048_031_790,
                0.477_056_300_683_383,
                0.577_625_575_165_989,
                0.577_625_923_698_184,
            ],
            [0.0, 0.0, 0.000_925_550_444_286, 0.0, 0.0],
        ),
    ];
    for (mode, energy_reference, oscillator_reference) in references {
        let result = unrestricted_hybrid_gga_tddft_from_uks(
            &mut molecule,
            &uks,
            &uks_options,
            functional_specification,
            ExactResponseOptions {
                response_mode: mode,
                spin_channel: ExactSpinChannel::Unrestricted,
                number_of_roots: Some(energy_reference.len()),
                max_memory_mb: 256,
                ..ExactResponseOptions::default()
            },
        )?;
        if mode == ExactResponseMode::Tda {
            let davidson = unrestricted_hybrid_gga_tddft_from_uks(
                &mut molecule,
                &uks,
                &uks_options,
                functional_specification,
                ExactResponseOptions {
                    response_mode: mode,
                    spin_channel: ExactSpinChannel::Unrestricted,
                    solver: ExactResponseSolver::Davidson,
                    number_of_roots: Some(energy_reference.len()),
                    max_memory_mb: 256,
                    davidson_tolerance: 1.0e-10,
                    ..ExactResponseOptions::default()
                },
            )?;
            for root in 0..energy_reference.len() {
                assert_close(
                    davidson.excitation_energies[root],
                    result.excitation_energies[root],
                    2.0e-9,
                );
            }
            assert!(davidson.diagnostics.davidson_iterations.is_some());
            assert!(davidson.diagnostics.maximum_davidson_residual.unwrap() <= 1.0e-10);
        }
        println!(
            "{} CH3 roots (Hartree): {:?}",
            result.reference_method.response_name(mode),
            result.excitation_energies
        );
        println!(
            "{} CH3 oscillator strengths: {:?}",
            result.reference_method.response_name(mode),
            result.oscillator_strengths.as_ref().unwrap()
        );
        for (root, (&actual, expected)) in result
            .excitation_energies
            .iter()
            .zip(energy_reference)
            .enumerate()
        {
            assert!(
                (actual - expected).abs() < 8.0e-6,
                "{} CH3 root {}: Behemoth={actual:.12}, PySCF={expected:.12}, difference={:.3e} Hartree",
                result.reference_method.response_name(mode),
                root + 1,
                (actual - expected).abs()
            );
        }
        for (root, (&actual, expected)) in result
            .oscillator_strengths
            .as_ref()
            .unwrap()
            .iter()
            .zip(oscillator_reference)
            .enumerate()
        {
            assert!(
                (actual - expected).abs() < 3.0e-5,
                "{} CH3 root {} oscillator strength: Behemoth={actual:.12}, PySCF={expected:.12}, difference={:.3e}",
                result.reference_method.response_name(mode),
                root + 1,
                (actual - expected).abs()
            );
        }
    }
    Ok(())
}
