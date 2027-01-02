//! Finite-difference checks of global and fixed-range double-hybrid Lagrangians.
//! The displaced *energies* use the original canonical spin-sector driver,
//! independently of the stationary amplitudes used in the derivatives.
use super::{tests::scf, DoubleHybridMethod as Dh, *};
use crate::correlation::frozen_core::FrozenCorePolicy;
use crate::molecule::Molecule;
use crate::properties::dipolemoment::ab_initio_dipole_moment;
use anyhow::Result;
use ndarray::Array2;

/// Bent water or amidogen in reduced symmetry. Input is in Angstrom,
/// displacements are applied to both stored geometries in bohr.
pub(super) fn molecule(open: bool, basis: &str, x: usize, step: f64) -> Molecule {
    let heavy = if open { "N" } else { "O" };
    let mut m = Molecule::new(&format!(
        "3
bent
{heavy} 0 0 0
H 0.76 -0.05 0.57
H -0.83 0.04 0.60
"
    ))
    .multi(if open { 2 } else { 1 })
    .basis(basis);
    m.xyz[x / 3][x % 3] += step;
    m.atom[x / 3].coord[x % 3] += step;
    m.flatten_atom_orbital_info_for_hamiltonian();
    m
}

/// Compare a Cartesian subset against separate analytical gradients
/// and relaxed dipoles. Compare those gradients against total energies.
/// A deliberately small unpruned grid isolates exact quadrature derivatives.
fn compare(method: Dh, open: bool, frozen: bool, basis: &str, rows: &[usize]) -> Result<()> {
    compare_fit(method, open, frozen, basis, rows, false, None)
}

/// Compare analytic PT2 and dipole response against independently
/// displaced S0 energies, with separate controls for both fit domains.
fn compare_fit(
    method: Dh,
    open: bool,
    frozen: bool,
    basis: &str,
    rows: &[usize],
    rijk: bool,
    aux: Option<&str>,
) -> Result<()> {
    let mut o = scf();
    if rijk {
        o.two_electron_mode = crate::correlation::dft::DftTwoElectronMode::Rijk(Default::default());
    }
    o.max_iterations = 180;
    // Central differences amplify SCF noise by 1/h. Converge both displaced
    // densities tightly for the dipole Jacobian, especially for UKS/cc-pVDZ.
    o.density_tolerance = 1e-12;
    o.energy_tolerance = 1e-12;
    o.orbital_gradient_tolerance = 1e-11;
    o.max_memory_mb = 1536;
    o.eri_screening_tolerance = 0.;
    let pt = DoubleHybridOptions {
        frozen_core: if frozen {
            FrozenCorePolicy::ChemicalCore
        } else {
            FrozenCorePolicy::AllElectron
        },
        ..Default::default()
    };
    let mut mol = molecule(open, basis, 0, 0.);
    let r = DoubleHybridReference::new_with_aux(&mut mol, method, &o, &pt, open, aux)?;
    let g = r.gradient(&mut mol)?;
    let h = r.hessian(&mut mol)?;
    let measure = |x: usize, t: f64| -> Result<_> {
        let mut m = molecule(open, basis, x, t);
        let (energy, gradient) = if open {
            let e = unrestricted_with_aux(&mut m, method, &o, &pt, aux)?
                .energy
                .total_energy;
            (
                e,
                DoubleHybridReference::new_with_aux(&mut m, method, &o, &pt, true, aux)?
                    .gradient(&mut m)?,
            )
        } else {
            let e = super::restricted_with_aux(&mut m, method, &o, &pt, aux)?
                .energy
                .total_energy;
            (
                e,
                DoubleHybridReference::new_with_aux(&mut m, method, &o, &pt, false, aux)?
                    .gradient(&mut m)?,
            )
        };
        assert!(
            (energy - gradient.energy.total).abs() < 2e-9,
            "{method:?} energy {energy:.12} vs {:.12}",
            gradient.energy.total
        );
        let d = gradient
            .relaxed_density
            .into_iter()
            .reduce(|a, b| a + b)
            .unwrap();
        let mu =
            ab_initio_dipole_moment(&mut m, o.basis_representation, &d, &Array2::zeros(d.dim()))?;
        Ok((energy, gradient.gradient, mu.mu_total))
    };
    let step = 1.5e-4;
    let (mut de, mut dh, mut dm) = (0.0_f64, 0.0_f64, 0.0_f64);
    assert!((h.energy.total - g.energy.total).abs() < 1e-10);
    for &x in rows {
        let (ep, gp, mp) = measure(x, step)?;
        let (em, gm, mm) = measure(x, -step)?;
        de = de.max(((ep - em) / (2. * step) - g.gradient[x / 3][x % 3]).abs());
        for y in 0..9 {
            let fd = (gp[y / 3][y % 3] - gm[y / 3][y % 3]) / (2. * step);
            assert!(fd.is_finite());
            dh = dh.max((fd - h.hessian[[x, y]]).abs());
        }
        for y in 0..3 {
            let fd = (mp[y] - mm[y]) / (2. * step);
            assert!(fd.is_finite());
            dm = dm.max((fd - h.dipole_derivatives[[x, y]]).abs());
        }
    }
    eprintln!("{method:?} open={open} frozen={frozen} {basis} E={:.12} dE={de:.3e} dH={dh:.3e} dmu={dm:.3e} translation={:.3e}",g.energy.total,h.translation_residual);
    assert!(de < 8e-7 && dh < 2e-6 && dm < 3e-6 && h.translation_residual < 2e-8);
    Ok(())
}

/// All nine rows include the moving center of the oxygen grid.
#[test]
fn b2plyp_water() -> Result<()> {
    compare(
        Dh::B2Plyp,
        false,
        true,
        "sto-3g",
        &[0, 1, 2, 3, 4, 5, 6, 7, 8],
    )
}

/// Verify that the range-separated parent is used throughout the
/// restricted and unrestricted ground-state contributions to an energy
/// difference. Each displaced reference independently evaluates PT2.
#[test]
fn omega_ground_surfaces() -> Result<()> {
    compare(Dh::OmegaB2Plyp, false, true, "sto-3g", &[0, 5])?;
    compare(Dh::OmegaB2GpPlyp, true, true, "sto-3g", &[0, 5])
}

/// Independent alpha and beta responses with mixed spin kernels.
#[test]
fn b2plyp_amidogen() -> Result<()> {
    compare(
        Dh::B2Plyp,
        true,
        false,
        "sto-3g",
        &[0, 1, 2, 3, 4, 5, 6, 7, 8],
    )
}

/// Distinct semilocal ingredients, zero and nonzero same-spin weights,
/// named damping recipes and an unrestricted frozen core.
#[test]
fn spin_scaling_and_dispersion() -> Result<()> {
    for (method, open) in [
        (Dh::Mpw2Plyp, false),
        (Dh::Sos1PbeQidh, true),
        (Dh::DsdBlypD3Bj, true),
        (Dh::DsdPbeP86D3Bj, false),
        (Dh::RevDsdPbeP86D4, true),
        (Dh::RevDodPbeP86D4, false),
    ] {
        compare(method, open, true, "sto-3g", &[0, 5])?;
    }
    Ok(())
}

/// Spherical d functions exercise both the grid jets and back-transforms
/// in a polarized basis with a nontrivial virtual response.
#[test]
fn polarized_basis() -> Result<()> {
    compare(Dh::PbeQidh, false, false, "cc-pvdz", &[0, 5])?;
    compare(Dh::B2Plyp, true, true, "cc-pvdz", &[0, 5])
}

/// With two identical spin densities, both the mixed-spin GGA kernel
/// and PT2 spin weights must reduce to the restricted expressions.
/// Reusing the determinant after moving an atom would invalidate the
/// quadrature and the fitted molecular correction at the same time.
#[test]
fn closed_shell_reduction_and_geometry_guard() -> Result<()> {
    let o = scf();
    let pt = DoubleHybridOptions::default();
    let method = Dh::RevDsdPbeP86D4;
    let mut m = molecule(false, "sto-3g", 0, 0.);
    let r = DoubleHybridReference::new(&mut m, method, &o, &pt, false)?;
    let u = DoubleHybridReference::new(&mut m, method, &o, &pt, true)?;
    let rg = r.gradient(&mut m)?;
    let ug = u.gradient(&mut m)?;
    let rh = r.hessian(&mut m)?;
    let uh = u.hessian(&mut m)?;
    assert!((rg.energy.total - ug.energy.total).abs() < 2e-8);
    assert!((rh.energy.opposite_spin - uh.energy.opposite_spin).abs() < 2e-8);
    assert!((rh.energy.same_spin - uh.energy.same_spin).abs() < 2e-8);
    assert!(rg
        .gradient
        .iter()
        .flatten()
        .zip(ug.gradient.iter().flatten())
        .all(|(a, b)| (a - b).abs() < 5e-7));
    assert!((&rh.hessian - &uh.hessian).iter().all(|v| v.abs() < 2e-6));
    assert!((&rh.dipole_derivatives - &uh.dipole_derivatives)
        .iter()
        .all(|v| v.abs() < 3e-6));
    let mut other = molecule(false, "sto-3g", 5, 0.02);
    for reference in [&r, &u] {
        assert!(reference.gradient(&mut other).is_err());
        assert!(reference.hessian(&mut other).is_err());
    }
    Ok(())
}

/// A single electron cannot excite a pair. This case has an empty
/// beta channel and nonzero alpha orbital response. Compare the
/// longitudinal force constant to the energy of the parent determinant.
#[test]
fn one_electron_limit() -> Result<()> {
    let o = scf();
    let pt = DoubleHybridOptions::default();
    let mut m = Molecule::new(
        "2
H2+
H 0 0 0
H 0 0 1.07
",
    )
    .charge(1)
    .multi(2)
    .basis("sto-3g");
    let r = DoubleHybridReference::new(&mut m, Dh::B2Plyp, &o, &pt, true)?;
    let h = r.hessian(&mut m)?;
    assert!(h.energy.opposite_spin.abs() < 1e-14);
    assert!(h.energy.same_spin.abs() < 1e-14);
    assert!(h
        .hessian
        .iter()
        .chain(h.dipole_derivatives.iter())
        .all(|v| v.is_finite()));
    let step = 1e-3;
    let energy = |x: f64| -> Result<f64> {
        let mut d = m.clone();
        d.xyz[1][2] += x;
        d.atom[1].coord[2] += x;
        d.flatten_atom_orbital_info_for_hamiltonian();
        Ok(unrestricted(&mut d, Dh::B2Plyp, &o, &pt)?
            .reference
            .total_energy)
    };
    let fd = (energy(step)? + energy(-step)? - 2. * energy(0.)?) / (step * step);
    assert!(
        (fd - h.hessian[[5, 5]]).abs() < 3e-6,
        "{fd} vs {}",
        h.hessian[[5, 5]]
    );
    Ok(())
}

/// Verify the default correlation fit on the independent alpha/beta
/// orbital response without changing the conventional UKS reference.
#[test]
fn unrestricted_ri_pt2_derivatives() -> Result<()> {
    for method in [Dh::B2Plyp, Dh::OmegaB2GpPlyp] {
        compare_fit(
            method,
            true,
            true,
            "sto-3g",
            &[0, 5],
            false,
            Some("def2-svp-rifit"),
        )?;
    }
    Ok(())
}

/// The optional fitted KS reference and the RI-PT2 fit must also
/// differentiate independently on the S0 surface used in 0-0 gaps.
#[test]
fn rijk_ground_stencils() -> Result<()> {
    for &(method, jk, aux) in &[
        (Dh::B2Plyp, true, None),
        (Dh::B2GpPlyp, true, Some("def2-svp-rifit")),
        (Dh::OmegaB2Plyp, true, Some("def2-svp-rifit")),
        (Dh::OmegaB2GpPlyp, true, None),
        (Dh::B2Plyp, false, Some("def2-svp-rifit")),
    ] {
        compare_fit(method, false, true, "sto-3g", &[0, 5], jk, aux)?;
    }
    Ok(())
}
