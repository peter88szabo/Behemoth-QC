use super::*;
use crate::correlation::dft::functionals::Pbe;
use crate::correlation::dft::{GridPruning, MolecularGridOptions};

#[test]
fn uks_gga_fused_response_matches_separate_oracle() {
    let molecule = Molecule::new(
        "3
distorted water
O .12 -.07 .18
H .04 .77 -.43
H -.08 -.68 -.57
",
    )
    .basis("def2-tzvp");
    for representation in [
        RhfBasisRepresentation::Spherical,
        RhfBasisRepresentation::Cartesian,
    ] {
        let options = RksOptions {
            basis_representation: representation,
            grid: MolecularGridOptions {
                radial_points: 30,
                angular_points: 110,
                pruning: GridPruning::None,
                weight_cutoff: 0.0,
                ..MolecularGridOptions::default()
            },
            ..RksOptions::default()
        };
        let grid = MolecularGrid::build(&molecule, &options.grid).unwrap();
        let nao = PreparedAoBasis::new(&molecule, representation)
            .unwrap()
            .number_of_aos();
        let coefficients = Array2::from_shape_fn((nao, 3), |(mu, i)| {
            0.07 * ((mu * 7 + i * 3 + 1) as f64).sin()
        });
        let alpha = coefficients.dot(&coefficients.t());
        let beta_base = &alpha * 0.37;
        let partition = BeckePartition::new(
            &molecule.atom.iter().map(|a| a.coord).collect::<Vec<_>>(),
            &molecule.atom.iter().map(|a| a.nproton).collect::<Vec<_>>(),
            options.grid.radius_adjustment,
        )
        .unwrap();
        for (beta, nb) in [(beta_base, 3), (Array2::zeros((nao, nao)), 0)] {
            let cb = coefficients
                .slice(ndarray::s![.., ..nb])
                .mapv(|x| x * 0.37_f64.sqrt());
            let mut oracle = build_gga_xc_gradient(
                &molecule,
                representation,
                &grid,
                &Pbe,
                &alpha,
                &beta,
                molecule.atom.len(),
                None,
                None,
            )
            .unwrap();
            let response = super::super::super::grid_response::gga(
                &molecule, &options, &grid, &Pbe, &alpha, &beta,
            )
            .unwrap();
            super::super::super::grid_response::add(&mut oracle, &response);
            for leaf in [0, 64, 128, 256] {
                let candidate = if leaf != 0 {
                    grid.clone().spatially_ordered(leaf)
                } else {
                    grid.clone()
                };
                let fused = build_gga_xc_gradient(
                    &molecule,
                    representation,
                    &candidate,
                    &Pbe,
                    &alpha,
                    &beta,
                    molecule.atom.len(),
                    Some(&partition),
                    None,
                )
                .unwrap();
                let error = fused
                    .iter()
                    .flatten()
                    .zip(oracle.iter().flatten())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max);
                assert!(error < 2e-10, "fused grid response differs by {error:e}");
                let factored = build_gga_xc_gradient(
                    &molecule,
                    representation,
                    &candidate,
                    &Pbe,
                    &alpha,
                    &beta,
                    molecule.atom.len(),
                    Some(&partition),
                    Some([(&coefficients, 3), (&cb, nb)]),
                )
                .unwrap();
                let error = factored
                    .iter()
                    .flatten()
                    .zip(oracle.iter().flatten())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max);
                assert!(error < 2e-10, "factorized gradient differs by {error:e}");
                for axis in 0..3 {
                    assert!(fused.iter().map(|g| g[axis]).sum::<f64>().abs() < 2e-11);
                }
            }
        }
    }
}

#[cfg(feature = "libxc")]
#[test]
fn uks_mgga_fused_response_matches_separate_oracle() {
    for representation in [RhfBasisRepresentation::Spherical, RhfBasisRepresentation::Cartesian] {
        for empty_beta in [false, true] {
            check_mgga_fused_response(representation, empty_beta);
        }
    }
}

#[cfg(feature = "libxc")]
fn check_mgga_fused_response(representation: RhfBasisRepresentation, empty_beta: bool) {
    use crate::correlation::dft::functionals::LibxcAssembledMgga;
    let molecule = Molecule::new(
        "3
distorted water
O .12 -.07 .18
H .04 .77 -.43
H -.08 -.68 -.57
",
    )
    .basis("def2-tzvp");
    let options = RksOptions {
        basis_representation: representation,
        grid: MolecularGridOptions {
            radial_points: 30,
            angular_points: 110,
            pruning: GridPruning::None,
            weight_cutoff: 0.0,
            ..MolecularGridOptions::default()
        },
        ..RksOptions::default()
    };
    let grid = MolecularGrid::build(&molecule, &options.grid).unwrap();
    let nao = PreparedAoBasis::new(&molecule, representation)
        .unwrap()
        .number_of_aos();
    let alpha = Array2::from_shape_fn((nao, nao), |(i, j)| {
        if i == j {
            0.23 + 0.01 * i as f64
        } else {
            0.0
        }
    });
    let beta = &alpha * if empty_beta { 0.0 } else { 0.37 };
    let functional = LibxcAssembledMgga::parse("mgga_x_r2scan+mgga_c_r2scan").unwrap();
    let partition = BeckePartition::new(
        &molecule.atom.iter().map(|a| a.coord).collect::<Vec<_>>(),
        &molecule.atom.iter().map(|a| a.nproton).collect::<Vec<_>>(),
        options.grid.radius_adjustment,
    )
    .unwrap();
    let mut oracle = build_mgga_xc_gradient(
        &molecule,
        representation,
        &grid,
        &functional,
        &alpha,
        &beta,
        molecule.atom.len(),
        None,
    )
    .unwrap();
    let response = super::super::super::grid_response::mgga(
        &molecule,
        &options,
        &grid,
        &functional,
        &alpha,
        &beta,
    )
    .unwrap();
    super::super::super::grid_response::add(&mut oracle, &response);
    for leaf in [0, 64, 128, 256] {
        let candidate = if leaf == 0 {
            grid.clone()
        } else {
            grid.clone().spatially_ordered(leaf)
        };
        let fused = build_mgga_xc_gradient(
            &molecule,
            representation,
            &candidate,
            &functional,
            &alpha,
            &beta,
            molecule.atom.len(),
            Some(&partition),
        )
        .unwrap();
        let error = fused
            .iter()
            .flatten()
            .zip(oracle.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            error < 2e-10,
            "fused meta-GGA grid response differs by {error:e}"
        );
        for axis in 0..3 {
            assert!(fused.iter().map(|g| g[axis]).sum::<f64>().abs() < 2e-11);
        }
    }
}
