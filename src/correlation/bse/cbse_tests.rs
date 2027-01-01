//! Independent tests of spin adaptation, KS versus quasiparticle screening,
//! and the mapping between the GW and BSE active spaces.
use super::{
    bse_coupling_matrix, bse_tda_matrix, closed_shell_kohn_sham_bse_tda,
    closed_shell_kohn_sham_bse_tda_fitted, solve_bse_tda, solve_linear_response,
    static_screened_kernel, BseOptions, BseSpin,
};
use crate::correlation::{
    dft::{
        correlation_kernel::pbe_correlation, functionals::LibxcGga, MolecularGrid,
        PreparedGgaXcIntegrator, RksOptions, RksResult,
    },
    gw::{
        kohn_sham_windows_for, reference_from_restricted_kohn_sham, EvGwOptions,
        FourCentreGwIntegrals, QuasiparticleSolver, ResponseKernel,
    },
};
use crate::integrals::ri_jk::InCoreRiJk;
use crate::molecule::Molecule;
use anyhow::Result;
use ndarray::{s, Array2};

/// Water has two distinct virtuals in the minimal basis, so a transposition
/// of the two virtual indices of the attraction affects the spectrum.
fn water(functional: &str) -> Result<(Molecule, RksResult, RksOptions)> {
    let mut m = Molecule::new(
        "3
water
O 0.0 0.0 0.0
H 0.0 0.757 0.586
H 0.0 -0.757 0.586
",
    )
    .basis("sto-3g");
    let o = RksOptions {
        verbosity: 0,
        ..Default::default()
    };
    let r = m.density_functional_closed_shell_libxc(&o, functional)?;
    Ok((m, r, o))
}

/// Differentiate the spin-alpha AO correlation potential in the two spin
/// directions. Rotating one occupied MO into a virtual by theta/2 keeps
/// each density positive and gives d rho_alpha/d theta = phi_i phi_a.
/// This tests the final normalization, not just the raw LibXC derivatives.
#[test]
fn cbse_spin_blocks_differentiate_correlation_potentials() -> Result<()> {
    for spec in ["gga_x_pbe+gga_c_pbe", "hyb_gga_xc_pbeh"] {
        let (m, r, o) = water(spec)?;
        let no = r.occupied_orbitals;
        let c = &r.molecular_orbitals;
        let co = c.slice(s![.., 1..no]);
        let cv = c.slice(s![.., no..]);
        let (s, t) = pbe_correlation(&m, &r, None, 1..no, no..c.ncols(), true)?;
        let fast = pbe_correlation(&m, &r, None, 1..no, no..c.ncols(), false)?.0;
        assert!((&fast - &s).iter().all(|v| v.abs() < 1e-10));
        let integrator = PreparedGgaXcIntegrator::new(
            &m,
            r.basis_representation,
            MolecularGrid::build(&m, &o.grid)?,
            LibxcGga::new("gga_c_pbe")?,
            256,
        )?;
        let i = c.column(no - 1);
        let a = c.column(no);
        let rotate = |theta: f64| {
            let (sin, cos) = (0.5 * theta).sin_cos();
            let x = &i * cos + &a * sin;
            &r.density * 0.5
                + Array2::from_shape_fn(r.density.dim(), |(p, q)| x[p] * x[q] - i[p] * i[q])
        };
        let h = 2e-5;
        let column = (no - 2) * cv.ncols();
        for (sign, block) in [(1.0, s), (-1.0, t.unwrap())] {
            let potential = |theta| -> Result<_> {
                let v = integrator.integrate_unrestricted(&rotate(theta), &rotate(sign * theta))?;
                Ok(co.t().dot(&v.alpha_xc_matrix).dot(&cv))
            };
            let fd = (potential(h)? - potential(-h)?) / (2.0 * h);
            let error = fd
                .iter()
                .zip(block.column(column))
                .map(|(x, y)| (x - y).abs())
                .fold(0., f64::max);
            assert!(error < 1e-7, "{spec}, spin {sign}: {error:e} Eh");
        }
    }
    Ok(())
}

/// Construct an independent cBSE problem from a standalone G0W0 density
/// and final evGW energies. The reference B block uses explicit pole sums,
/// whereas cBSE contracts the KS spectrum before it leaves the first cycle.
/// An offset in G relative to W makes incorrect slicing observable.
#[test]
fn cbse_uses_initial_screening_and_final_gaps() -> Result<()> {
    let (mut m, r, _) = water("hyb_gga_xc_pbeh")?;
    let mut op = BseOptions {
        triplet: true,
        roots: 3,
        kernel_broadening: 0.013,
        ..Default::default()
    };
    op.gw.screening_frozen_core = Some(1);
    op.gw.g0w0.quasiparticle.solver = QuasiparticleSolver::SpectralScan;
    let reference = reference_from_restricted_kohn_sham(&r)?;
    let windows = kohn_sham_windows_for(&r, &op.gw)?;
    let eri = FourCentreGwIntegrals::with_split_windows(
        r.packed_ao_electron_repulsion_integrals.as_ref().unwrap(),
        &reference,
        [windows.clone(), windows.clone()],
    )?;
    let w = windows.screening();
    let (fc_s, fc_t) = pbe_correlation(&m, &r, None, w.active_occupied(), w.active_virtual(), true)?;
    let g0 = closed_shell_kohn_sham_bse_tda(&mut m, &r, &op)?.gw;
    let rho = g0
        .excitation_densities
        .as_ref()
        .unwrap()
        .slice(s![1.., 1.., ..]);
    let kernel = static_screened_kernel(&rho, &g0.excitations, w, op.kernel_broadening)?;
    op.self_consistency = Some(EvGwOptions::default());
    let ev = closed_shell_kohn_sham_bse_tda(&mut m, &r, &op)?;
    assert!(ev.self_consistency.as_ref().unwrap().converged);
    assert!((ev.gw.excitations[0] - g0.excitations[0]).abs() > 1e-4);
    let qp = &ev.gw.quasiparticle.energies;
    op.cbse = true;
    for tda in [false, true] {
        op.tamm_dancoff = tda;
        let result = closed_shell_kohn_sham_bse_tda(&mut m, &r, &op)?;
        assert!(result.cbse);
        assert!(result
            .gw
            .quasiparticle
            .energies
            .iter()
            .zip(qp)
            .all(|(x, y)| (x - y).abs() < 1e-10));
        for (spin, fc, observed) in [
            (BseSpin::Singlet, &fc_s, result.singlet.unwrap()),
            (
                BseSpin::Triplet,
                fc_t.as_ref().unwrap(),
                result.triplet.unwrap(),
            ),
        ] {
            let a = bse_tda_matrix(&eri, &qp[1..], w, &kernel, spin)? + fc;
            let expected = if tda {
                solve_bse_tda(&a, spin)?.excitations
            } else {
                let b = bse_coupling_matrix(
                    &eri,
                    w,
                    &rho,
                    &g0.excitations,
                    op.kernel_broadening,
                    spin,
                )? + fc;
                solve_linear_response(&a, &b)?.excitations
            };
            assert_eq!(observed.excitations.len(), expected.len());
            assert!(observed
                .excitations
                .iter()
                .zip(&expected)
                .all(|(x, y)| (x - y).abs() < 1e-10));
        }
    }
    Ok(())
}

/// An RI solve must leave G0W0 unchanged, while adding a nonzero triplet
/// term even in TDA. Reject accidentally selected derivative surfaces.
#[test]
fn cbse_ri_and_unsupported_combinations() -> Result<()> {
    let (mut m, r, _) = water("gga_x_pbe+gga_c_pbe")?;
    let fit = InCoreRiJk::new(&m, "cc-pvdz-rifit", r.basis_representation)?;
    let mut op = BseOptions {
        triplet: true,
        singlet: false,
        roots: 2,
        ..Default::default()
    };
    let ordinary = closed_shell_kohn_sham_bse_tda_fitted(&mut m, &r, &fit, &op)?;
    op.cbse = true;
    let corrected = closed_shell_kohn_sham_bse_tda_fitted(&mut m, &r, &fit, &op)?;
    assert!(corrected
        .gw
        .quasiparticle
        .energies
        .iter()
        .zip(&ordinary.gw.quasiparticle.energies)
        .all(|(x, y)| (x - y).abs() < 1e-10));
    assert!(corrected.triplet.unwrap().excitations[0] > ordinary.triplet.unwrap().excitations[0]);
    assert!(op.require_standard_derivatives().is_err());
    op.dynamical = true;
    assert!(op.validate_screening().is_err());
    op.dynamical = false;
    Ok(())
}
