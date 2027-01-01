//! Moving a ghost translates its orbitals and quadrature center. This tests
//! the derivative of the discrete energy in that enlarged basis only. It
//! does not enable a counterpoise optimizer or define a mass for the ghost.

use super::{BeckePartition, BeckeRadiusAdjustment};
use crate::molecule::Molecule;
use anyhow::Result;

/// A non-collinear off-axis center gives a nonzero ghost derivative. The
/// input is angstrom, then the displacement is applied in internal bohr.
fn fragment(dx: f64) -> Molecule {
    let mut m = Molecule::new(
        "3
H2 plus ghost
H 0 0 0
H 0 0 0.74
Gh(He) 0.71 0.2 0.45
",
    )
    .basis("sto-3g");
    m.atom[2].coord[0] += dx;
    m.xyz[2][0] += dx;
    m
}

/// Quadrature radii and weights must be identical to those of the parent
/// element at the same position. Electrostatics still see zero protons.
#[test]
fn the_ghost_uses_the_parent_grid_radius_only() -> Result<()> {
    let m = fragment(0.0);
    assert_eq!(m.atom[2].nproton, 0);
    assert_eq!(m.atom[2].grid_charge(), 2);
    let centers: Vec<_> = m.atom.iter().map(|atom| atom.coord).collect();
    for adjustment in [
        BeckeRadiusAdjustment::BraggSlater,
        BeckeRadiusAdjustment::None,
    ] {
        let partition = BeckePartition::for_molecule(&m, adjustment)?;
        let parent = BeckePartition::new(&centers, &[1, 1, 2], adjustment)?;
        let point = [0.2, 0.3, 0.5];
        let mut a = [0.0; 3];
        let mut b = [0.0; 3];
        let mut da = [0.0; 36];
        let mut db = [0.0; 36];
        partition.weights_and_derivatives(point, &mut a, &mut da);
        parent.weights_and_derivatives(point, &mut b, &mut db);
        assert_eq!(a, b);
        assert_eq!(da, db);
    }
    Ok(())
}

/// Hold the radial/angular topology fixed so central differences isolate
/// the derivative of the same discrete functional. The reference methods
/// exercise the independent LDA and GGA moving-grid implementations.
#[cfg(feature = "libxc")]
#[test]
fn ghost_grid_response_reproduces_displaced_rks_and_uks_energies() -> Result<()> {
    use crate::correlation::dft::{GridPruning, RksOptions};
    let mut options = RksOptions {
        energy_tolerance: 1e-11,
        density_tolerance: 1e-9,
        grid_response: true,
        verbosity: 0,
        ..Default::default()
    };
    options.grid.pruning = GridPruning::None;
    options.grid.weight_cutoff = 0.0;
    options.grid.radial_points = 35;
    options.grid.angular_points = 110;
    let h = 2e-4;
    for spec in ["lda_x+lda_c_vwn", "gga_x_pbe+gga_c_pbe"] {
        for unrestricted in [false, true] {
            let at = |dx| -> Result<f64> {
                let mut m = fragment(dx);
                if unrestricted {
                    Ok(m.density_functional_unrestricted_libxc(&options, spec)?
                        .total_energy)
                } else {
                    Ok(m.density_functional_closed_shell_libxc(&options, spec)?
                        .total_energy)
                }
            };
            let mut m = fragment(0.0);
            let gradient = if unrestricted {
                m.density_functional_unrestricted_libxc_gradient(&options, spec)?
                    .gradient
            } else {
                m.density_functional_closed_shell_libxc_gradient(&options, spec)?
                    .gradient
            };
            let numeric = (at(h)? - at(-h)?) / (2.0 * h);
            let analytic = gradient[2][0];
            assert!(numeric.abs() > 1e-6);
            assert!(
                (numeric - analytic).abs() < 5e-6,
                "{spec}, UKS={unrestricted}, finite difference {numeric}, analytic {analytic}"
            );
            assert!(gradient.iter().map(|v| v[0]).sum::<f64>().abs() < 1e-7);
        }
    }
    Ok(())
}

/// Check the first excitation and total energy derivatives independently
/// with an off-axis quadrature center. Each value uses a new SCF solution.
/// The RKS singlet and first unrestricted root need not be the same state.
/// Differentiation follows a single energy branch at each fixed spin model.
#[cfg(feature = "libxc")]
#[test]
#[ignore = "48 complete excited-state calculations for the off-axis ghost finite differences"]
fn displaced_excited_ghost() -> Result<()> {
    use crate::correlation::dft::{DftTwoElectronMode, GridPruning, RksOptions};
    use crate::correlation::rijk::RiJkOptions;
    use crate::hamiltonian::tddft::{
        restricted_kohn_sham_excited_state_gradient, unrestricted_kohn_sham_excited_state_gradient,
        ExactResponseMode, ExactResponseOptions, ExactResponseSolver, ExactSpinChannel,
        ResponseIntegralSource,
    };
    const AUX: &str = "def2-universal-jkfit";
    let h = 2e-4;
    for fitted in [false, true] {
        let mut scf = RksOptions {
            grid_response: true,
            energy_tolerance: 1e-11,
            density_tolerance: 1e-9,
            orbital_gradient_tolerance: 1e-10,
            max_memory_mb: 800,
            verbosity: 0,
            two_electron_mode: if fitted {
                DftTwoElectronMode::Rijk(RiJkOptions {
                    auxiliary_basis_name: AUX.to_string(),
                })
            } else {
                DftTwoElectronMode::Exact
            },
            ..RksOptions::default()
        };
        scf.grid.radial_points = 35;
        scf.grid.angular_points = 110;
        scf.grid.pruning = GridPruning::None;
        scf.grid.weight_cutoff = 0.0;
        for spec in ["lda_x+lda_c_vwn", "gga_x_pbe+gga_c_pbe"] {
            for mode in [ExactResponseMode::Tda, ExactResponseMode::Coupled] {
                for uks in [false, true] {
                    let response = ExactResponseOptions {
                        spin_channel: if uks {
                            ExactSpinChannel::Unrestricted
                        } else {
                            ExactSpinChannel::Singlet
                        },
                        response_mode: mode,
                        solver: ExactResponseSolver::Dense,
                        number_of_roots: Some(1),
                        max_memory_mb: 800,
                        gradient_response_tolerance: 1e-10,
                        zvector_tolerance: 1e-10,
                        integral_source: if fitted {
                            ResponseIntegralSource::Fitted {
                                auxiliary_basis: AUX.to_string(),
                            }
                        } else {
                            ResponseIntegralSource::Exact
                        },
                        ..Default::default()
                    };
                    let at = |dx| -> Result<[f64; 6]> {
                        let mut m = fragment(dx);
                        let (ground, omega, excitation, total) = if uks {
                            let r = unrestricted_kohn_sham_excited_state_gradient(
                                &mut m, &scf, &response, spec, AUX, 0,
                            )?;
                            (
                                r.ground_state_energy,
                                r.excitation_energy,
                                r.excitation,
                                r.total,
                            )
                        } else {
                            let r = restricted_kohn_sham_excited_state_gradient(
                                &mut m, &scf, &response, spec, AUX, 0,
                            )?;
                            (
                                r.ground_state_energy,
                                r.excitation_energy,
                                r.excitation,
                                r.total,
                            )
                        };
                        Ok([
                            omega,
                            ground + omega,
                            excitation[2][0],
                            total[2][0],
                            excitation.iter().map(|r| r[0]).sum::<f64>(),
                            total.iter().map(|r| r[0]).sum::<f64>(),
                        ])
                    };
                    let center = at(0.0)?;
                    let plus = at(h)?;
                    let minus = at(-h)?;
                    for i in [0, 1] {
                        let fd = (plus[i] - minus[i]) / (2.0 * h);
                        let a = center[2 + i];
                        let drift = center[4 + i];
                        println!("GHOST {spec} {mode:?} fitted={fitted} uks={uks} term={i} analytic={a:.11} fd={fd:.11} diff={:.5e} drift={:.5e}",(a-fd).abs(),drift.abs());
                        assert!(fd.abs() > 1e-6 && (fd - a).abs() < 5e-6 && drift.abs() < 1e-7);
                    }
                }
            }
        }
    }
    Ok(())
}
