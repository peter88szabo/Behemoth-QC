//! End-to-end stationary-derivative checks. Use unprojected Cartesian
//! matrices. A projected spectrum alone can hide a missing overlap term.

use super::*;
use crate::correlation::{
    mp2::{closed_shell_mp2, closed_shell_mp2_gradient, Mp2GradientOptions},
    ump2::unrestricted_mp2,
};
use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, unrestricted_hartree_fock};
use crate::properties::dipolemoment::ab_initio_dipole_moment;

/// Bent, slightly asymmetric water or doublet amidogen, input in Angstrom.
fn molecule(open: bool, basis: &str) -> Molecule {
    let heavy = if open { "N" } else { "O" };
    Molecule::new(&format!(
        "3
bent
{heavy} 0 0 0
H 0.76 -0.05 0.57
H -0.83 0.04 0.60
"
    ))
    .multi(if open { 2 } else { 1 })
    .basis(basis)
}

/// Tight electronic convergence to separate response errors from the
/// truncation error in a central stencil of nuclear displacements.
fn options() -> RhfOptions {
    RhfOptions {
        verbosity: 0,
        energy_tolerance: 1e-12,
        density_tolerance: 1e-10,
        orbital_gradient_tolerance: 1e-11,
        eri_screening_tolerance: 0.,
        max_iterations: 180,
        max_memory_mb: 1024,
        ..RhfOptions::default()
    }
}

/// Validate the new fitted-reference route against differences of
/// independent energy implementations. Distort an asymmetric molecule to
/// require nonzero occupied, virtual and frozen-core relaxation terms.
#[test]
fn fitted_reference_gradients_against_independent_energies() -> Result<()> {
    use crate::correlation::{
        mp2::frozen_core::FrozenCoreSelection,
        ri_mp2::{closed_shell_frozen_core_ri_mp2, RiFrozenCoreSelection},
    };
    use crate::hamiltonian::hartree_fock::conventional_eris_after_rijk;
    let o = RhfOptions {
        two_electron_mode: HartreeFockTwoElectronMode::Rijk(Default::default()),
        basis_representation: RhfBasisRepresentation::Spherical,
        ..options()
    };
    let pt = Mp2Options {
        frozen_occupied_orbitals: 1,
        verbosity: 0,
        ..Default::default()
    };
    let ri = RiMp2Options {
        frozen_core: RiFrozenCoreSelection::Explicit(FrozenCoreSelection::LowestOccupied(1)),
        verbosity: 0,
        ..Default::default()
    };
    let mut m = molecule(false, "cc-pvdz");
    let scf = restricted_hartree_fock(&mut m, &o)?;
    // Both branches must check the caller's total memory limit before
    // building any new Coulomb tensor. No unbounded fallback is allowed.
    for aux in [None, Some(ri.auxiliary_basis.as_str())] {
        let small = Mp2Options {
            max_memory_mb: 1,
            ..pt.clone()
        };
        let err = closed_shell_rijk_mp2_gradient(&mut m, &scf, &o, &small, aux).unwrap_err();
        // With a single worker, the PT2 panels alone may fit. The
        // independent JK fit then rejects the remaining allowance.
        let message = err.to_string();
        assert!(
            message.contains("exceeding the 1 MiB limit")
                || message.contains("insufficient memory for the post-SCF RI-JK reference"),
            "{message}"
        );
    }
    let exact = closed_shell_rijk_mp2_gradient(&mut m, &scf, &o, &pt, None)?;
    let fitted = closed_shell_rijk_mp2_gradient(&mut m, &scf, &o, &pt, Some(&ri.auxiliary_basis))?;
    assert!(exact.z_residual < 1e-8 && fitted.z_residual < 1e-8);
    let energies = |dx: f64| -> Result<[f64; 2]> {
        let mut m = molecule(false, "cc-pvdz");
        m.atom[1].coord[0] += dx;
        m.xyz[1][0] += dx;
        let mut scf = restricted_hartree_fock(&mut m, &o)?;
        let fitted = closed_shell_frozen_core_ri_mp2(&m, &scf, &ri)?
            .mp2
            .total_energy;
        let (tensor, scratch) = conventional_eris_after_rijk(&mut m, &o, scf.overlap.nrows())?;
        scf.packed_ao_electron_repulsion_integrals = Some(tensor);
        let exact = closed_shell_mp2(
            &scf,
            &Mp2Options {
                max_memory_mb: scratch,
                ..pt.clone()
            },
        )?
        .total_energy;
        Ok([exact, fitted])
    };
    let step = 1.5e-4;
    let (e, plus, minus) = (energies(0.)?, energies(step)?, energies(-step)?);
    for (i, g) in [exact, fitted].iter().enumerate() {
        let fd = (plus[i] - minus[i]) / (2. * step);
        eprintln!(
            "RI-JK fit_pt2={} dE={:.3e} dG={:.3e} Z={:.3e}",
            i == 1,
            (g.energy.total - e[i]).abs(),
            (g.gradient[1][0] - fd).abs(),
            g.z_residual
        );
        assert!((g.energy.total - e[i]).abs() < 2e-9);
        assert!((g.gradient[1][0] - fd).abs() < 8e-7);
        for axis in 0..3 {
            assert!(g.gradient.iter().map(|a| a[axis]).sum::<f64>().abs() < 1e-8);
        }
    }
    Ok(())
}

/// Recover all components and the relaxed density from the original
/// dense Lagrangian, including a non-contiguous active subspace. This
/// check covers spin factors, AO permutations and both correlation fits.
#[test]
fn implicit_pair_transform_matches_dense_lagrangian() -> Result<()> {
    let mut m = molecule(false, "6-31g");
    let o = options();
    let scf = restricted_hartree_fock(&mut m, &o)?;
    let mut r = Reference::restricted(&m, &scf, &o)?;
    let e = [scf.orbital_energies.as_slice()];
    for aux in [None, Some("cc-pvdz-rifit".to_owned())] {
        let model = Model {
            xc: None,
            auxiliary: aux,
            os: 0.73,
            ss: 0.21,
            ax: 1.,
            range: None,
            tol: 1e-12,
            memory: 1024,
            frozen: vec![vec![0, 2]],
        };
        // The lifetime of the *borrowed* tensor must add precisely one
        // packed triangle to the derivative workspace irrespective of
        // whether the separate perturbation is itself density fitted.
        let s = spaces(&r, &model, &e)?;
        let budget = MemoryBudget::from_megabytes(1024)?;
        let fit = model
            .auxiliary
            .as_deref()
            .map(|name| RiAuxiliaryBasis::load_correlation(&m, name, o.basis_representation))
            .transpose()?;
        let with = first::storage(&m, &r, &s, &o, budget, fit.as_ref())?;
        let packed = r.packed.take().expect("conventional RHF integral tensor");
        let without = first::storage(&m, &r, &s, &o, budget, fit.as_ref())?;
        r.packed = Some(packed);
        assert_eq!(with - without, packed_eri_bytes(r.nao()).unwrap());
        let (state, ops) = prepare(&mut m, &r, &o, &model, &e, false)?;
        let scratch = ops.kernel.budget.remaining_after(ops.kernel.resident);
        drop(ops);
        let old = gradient::compute(&mut m, &r, &o, &model, &state, scratch)?;
        let new = gradient(&mut m, &r, &o, &model, &e)?;
        assert!((old.energy.total - new.energy.total).abs() < 1e-11);
        for (x, y) in old
            .gradient
            .iter()
            .flatten()
            .zip(new.gradient.iter().flatten())
        {
            assert!((x - y).abs() < 1e-10, "{x} vs {y}");
        }
        for (x, y) in old
            .relaxed_density
            .iter()
            .flatten()
            .zip(new.relaxed_density.iter().flatten())
        {
            assert!((x - y).abs() < 1e-10, "{x} vs {y}");
        }
    }
    Ok(())
}

type Observation = (f64, Vec<[f64; 3]>, [f64; 3]);

/// Form the total dipole independently from the relaxed AO density. The
/// new response code supplies the analytical mixed derivative only.
fn observe(m: &mut Molecule, o: &RhfOptions, g: Pt2Gradient) -> Result<Observation> {
    let d = g
        .relaxed_density
        .iter()
        .fold(Mat::zeros(g.relaxed_density[0].dim()), |a, b| a + b);
    let mu = ab_initio_dipole_moment(m, o.basis_representation, &d, &Mat::zeros(d.dim()))?;
    Ok((g.energy.total, g.gradient, mu.mu_total))
}

/// Compare individual forces against energies, and the full Hessian and
/// dipole Jacobian rows against analytical forces and relaxed dipoles.
fn compare(
    h: &Pt2Hessian,
    g: &Observation,
    rows: &[usize],
    mut value: impl FnMut(usize, f64) -> Result<Observation>,
) -> Result<()> {
    let step = 1.5e-4;
    let (mut de, mut dh, mut dm) = (0.0_f64, 0.0_f64, 0.0_f64);
    assert!((h.energy.total - g.0).abs() < 2e-8);
    for &x in rows {
        let (ep, gp, mp) = value(x, step)?;
        let (em, gm, mm) = value(x, -step)?;
        de = de.max(((ep - em) / (2. * step) - g.1[x / 3][x % 3]).abs());
        for y in 0..h.hessian.ncols() {
            let fd = (gp[y / 3][y % 3] - gm[y / 3][y % 3]) / (2. * step);
            assert!(fd.is_finite());
            dh = dh.max((fd - h.hessian[(x, y)]).abs());
        }
        for y in 0..3 {
            let fd = (mp[y] - mm[y]) / (2. * step);
            assert!(fd.is_finite());
            dm = dm.max((fd - h.dipole_derivatives[(x, y)]).abs());
        }
    }
    eprintln!(
        "E={:.12} max dE={de:.3e} dH={dh:.3e} dmu={dm:.3e} translation={:.3e}",
        g.0, h.translation_residual
    );
    assert!(de < 8e-7 && dh < 2e-6 && dm < 3e-6 && h.translation_residual < 2e-8);
    Ok(())
}

/// Displace the asymmetric doublet in all nine Cartesian directions. Fit
/// both spin Fock matrices, then vary only the treatment of the MP2
/// interaction. This exercises the cross-spin Coulomb response, separate
/// exchange responses and derivatives of two independent fitting metrics.
#[test]
fn uhf_rijk_mp2_and_ri_ump2_cartesian_derivatives() -> Result<()> {
    for evaluate in [conventional_on_reference, fitted_on_reference] {
        let o = RhfOptions {
            two_electron_mode: HartreeFockTwoElectronMode::Rijk(Default::default()),
            basis_representation: RhfBasisRepresentation::Spherical,
            ..options()
        };
        evaluate(true, 1, "6-31g", &[0, 1, 2, 3, 4, 5, 6, 7, 8], o)?;
    }
    Ok(())
}

/// Use the existing independent canonical MP2 gradient and the original
/// energy for all closed-shell displacements. UHF has an independent
/// three-sector energy, checked before each gradient comparison.
fn conventional(
    open: bool,
    frozen: usize,
    basis: &str,
    rep: RhfBasisRepresentation,
    rows: &[usize],
) -> Result<()> {
    let o = RhfOptions {
        basis_representation: rep,
        ..options()
    };
    conventional_on_reference(open, frozen, basis, rows, o)
}

/// Check the same energy, Cartesian and electric derivatives for either HF build.
fn conventional_on_reference(
    open: bool,
    frozen: usize,
    basis: &str,
    rows: &[usize],
    o: RhfOptions,
) -> Result<()> {
    let rep = o.basis_representation;
    let pt = Mp2Options {
        frozen_occupied_orbitals: frozen,
        verbosity: 0,
        ..Mp2Options::default()
    };
    let ut = UmpOptions {
        frozen_alpha_occupied_orbitals: frozen,
        frozen_beta_occupied_orbitals: frozen,
        verbosity: 0,
        ..UmpOptions::default()
    };
    let mut m = molecule(open, basis);
    let h = if open {
        let scf = unrestricted_hartree_fock(&mut m, &o)?;
        unrestricted_mp2_hessian(&mut m, &scf, &o, &ut)?
    } else {
        let scf = restricted_hartree_fock(&mut m, &o)?;
        closed_shell_mp2_hessian(&mut m, &scf, &o, &pt)?
    };
    let measure = |x: usize, d: f64| -> Result<Observation> {
        let mut m = molecule(open, basis);
        m.xyz[x / 3][x % 3] += d;
        m.atom[x / 3].coord[x % 3] += d;
        if open {
            let scf = unrestricted_hartree_fock(&mut m, &o)?;
            let mut eri = m.prepare_hybrid_obara_saika_integrals(0., o.eri_shell_screening);
            let eri = if rep == RhfBasisRepresentation::Spherical {
                eri.build_packed_eri_spherical()
            } else {
                eri.build_packed_eri()
            };
            let energy = unrestricted_mp2(&scf, &eri, &ut)?.total_energy;
            let g = unrestricted_mp2_gradient(&mut m, &scf, &o, &ut)?;
            assert!((g.energy.total - energy).abs() < 2e-10);
            observe(&mut m, &o, g)
        } else {
            let scf = restricted_hartree_fock(&mut m, &o)?;
            let e = closed_shell_mp2(&scf, &pt)?.total_energy;
            let g = closed_shell_mp2_gradient(
                &mut m,
                &scf,
                &pt,
                &Mp2GradientOptions {
                    verbosity: 0,
                    eri_screening_tolerance: 0.,
                    ..Default::default()
                },
            )?;
            let mu = ab_initio_dipole_moment(
                &mut m,
                rep,
                &g.relaxed_density,
                &Mat::zeros(g.relaxed_density.dim()),
            )?;
            Ok((e, g.gradient, mu.mu_total))
        }
    };
    compare(&h, &measure(0, 0.)?, rows, measure)
}

#[test]
fn water_mp2_all_electron() -> Result<()> {
    conventional(
        false,
        0,
        "sto-3g",
        RhfBasisRepresentation::Cartesian,
        &[0, 1, 2, 3, 4, 5, 6, 7, 8],
    )
}
#[test]
fn water_mp2_frozen() -> Result<()> {
    conventional(
        false,
        1,
        "sto-3g",
        RhfBasisRepresentation::Spherical,
        &[0, 1, 2, 3, 4, 5, 6, 7, 8],
    )
}
#[test]
fn amidogen_ump2_all_electron() -> Result<()> {
    conventional(
        true,
        0,
        "sto-3g",
        RhfBasisRepresentation::Cartesian,
        &[0, 1, 2, 3, 4, 5, 6, 7, 8],
    )
}
#[test]
fn amidogen_ump2_frozen() -> Result<()> {
    conventional(
        true,
        1,
        "sto-3g",
        RhfBasisRepresentation::Spherical,
        &[0, 1, 2, 3, 4, 5, 6, 7, 8],
    )
}
#[test]
fn water_mp2_spherical_d_shells() -> Result<()> {
    conventional(
        false,
        1,
        "cc-pvdz",
        RhfBasisRepresentation::Spherical,
        &[0, 5],
    )
}
#[test]
fn amidogen_ump2_spherical_d_shells() -> Result<()> {
    conventional(
        true,
        1,
        "cc-pvdz",
        RhfBasisRepresentation::Spherical,
        &[0, 5],
    )
}

/// Keep the HF and CPHF terms conventional. Compare the Hessian to the
/// pre-existing relaxed RHF fit gradient or, for open shells, compare
/// the gradient to the independent occupied-pair fit energy on each step.
fn fitted(
    open: bool,
    frozen: usize,
    basis: &str,
    rep: RhfBasisRepresentation,
    rows: &[usize],
) -> Result<()> {
    let o = RhfOptions {
        basis_representation: rep,
        ..options()
    };
    fitted_on_reference(open, frozen, basis, rows, o)
}

/// Check the same energy, Cartesian and electric derivatives for either HF build.
fn fitted_on_reference(
    open: bool,
    frozen: usize,
    basis: &str,
    rows: &[usize],
    o: RhfOptions,
) -> Result<()> {
    use crate::correlation::{
        mp2::frozen_core::FrozenCoreSelection,
        ri_mp2::{
            closed_shell_frozen_core_ri_mp2, closed_shell_frozen_core_ri_mp2_gradient,
            unrestricted_ri_mp2, RiFrozenCoreSelection,
        },
    };
    let rep = o.basis_representation;
    let pt = RiMp2Options {
        frozen_core: RiFrozenCoreSelection::Explicit(FrozenCoreSelection::LowestOccupied(frozen)),
        verbosity: 0,
        ..Default::default()
    };
    let ut = UmpOptions {
        frozen_alpha_occupied_orbitals: frozen,
        frozen_beta_occupied_orbitals: frozen,
        verbosity: 0,
        ..Default::default()
    };
    let aux = &pt.auxiliary_basis;
    let mut m = molecule(open, basis);
    let h = if open {
        let scf = unrestricted_hartree_fock(&mut m, &o)?;
        unrestricted_ri_mp2_hessian(&mut m, &scf, &o, &ut, aux)?
    } else {
        let scf = restricted_hartree_fock(&mut m, &o)?;
        closed_shell_frozen_core_ri_mp2_hessian(&mut m, &scf, &o, &pt)?
    };
    let measure = |x: usize, d: f64| -> Result<Observation> {
        let mut m = molecule(open, basis);
        m.xyz[x / 3][x % 3] += d;
        m.atom[x / 3].coord[x % 3] += d;
        if open {
            let scf = unrestricted_hartree_fock(&mut m, &o)?;
            let e = unrestricted_ri_mp2(&m, &scf, &ut, aux)?.ump2;
            let g = unrestricted_ri_mp2_gradient(&mut m, &scf, &o, &ut, aux)?;
            assert!((g.energy.total - e.total_energy).abs() < 2e-10);
            assert!((g.energy.opposite_spin - e.alpha_beta_correlation_energy).abs() < 2e-10);
            assert!(
                (g.energy.same_spin
                    - e.alpha_alpha_correlation_energy
                    - e.beta_beta_correlation_energy)
                    .abs()
                    < 2e-10
            );
            observe(&mut m, &o, g)
        } else {
            let scf = restricted_hartree_fock(&mut m, &o)?;
            let e = closed_shell_frozen_core_ri_mp2(&m, &scf, &pt)?
                .mp2
                .total_energy;
            let g = closed_shell_frozen_core_ri_mp2_gradient(
                &mut m,
                &scf,
                &pt,
                &Mp2GradientOptions {
                    verbosity: 0,
                    eri_screening_tolerance: 0.,
                    ..Default::default()
                },
            )?
            .mp2_gradient;
            let mu = ab_initio_dipole_moment(
                &mut m,
                rep,
                &g.relaxed_density,
                &Mat::zeros(g.relaxed_density.dim()),
            )?;
            Ok((e, g.gradient, mu.mu_total))
        }
    };
    compare(&h, &measure(0, 0.)?, rows, measure)
}

#[test]
fn water_ri_mp2_all_electron() -> Result<()> {
    fitted(
        false,
        0,
        "sto-3g",
        RhfBasisRepresentation::Cartesian,
        &[0, 1, 2, 3, 4, 5, 6, 7, 8],
    )
}
#[test]
fn water_ri_mp2_frozen() -> Result<()> {
    fitted(
        false,
        1,
        "sto-3g",
        RhfBasisRepresentation::Spherical,
        &[0, 1, 2, 3, 4, 5, 6, 7, 8],
    )
}
#[test]
fn amidogen_ri_ump2_all_electron() -> Result<()> {
    fitted(
        true,
        0,
        "sto-3g",
        RhfBasisRepresentation::Cartesian,
        &[0, 1, 2, 3, 4, 5, 6, 7, 8],
    )
}
#[test]
fn amidogen_ri_ump2_frozen() -> Result<()> {
    fitted(
        true,
        1,
        "sto-3g",
        RhfBasisRepresentation::Spherical,
        &[0, 1, 2, 3, 4, 5, 6, 7, 8],
    )
}
#[test]
fn water_ri_mp2_spherical_d_shells() -> Result<()> {
    fitted(
        false,
        1,
        "cc-pvdz",
        RhfBasisRepresentation::Spherical,
        &[0, 5],
    )
}
#[test]
fn amidogen_ri_ump2_spherical_d_shells() -> Result<()> {
    fitted(
        true,
        1,
        "cc-pvdz",
        RhfBasisRepresentation::Spherical,
        &[0, 5],
    )
}

/// In tetrahedral methane the top three occupied orbitals span a
/// degenerate manifold. The Hessian must be finite and well defined if
/// this entire manifold is active. Splitting it at the frozen boundary
/// gives no differentiable orbital selection and must be rejected.
#[test]
fn methane_degenerate_active_subspace() -> Result<()> {
    let methane = || {
        Molecule::new(
            "5
Td
C 0 0 0
H .63 .63 .63
H -.63 -.63 .63
H .63 -.63 -.63
H -.63 .63 -.63
",
        )
        .multi(1)
        .basis("sto-3g")
    };
    let o = options();
    let pt = Mp2Options {
        verbosity: 0,
        frozen_occupied_orbitals: 1,
        ..Default::default()
    };
    let ut = UmpOptions {
        verbosity: 0,
        frozen_alpha_occupied_orbitals: 1,
        frozen_beta_occupied_orbitals: 1,
        ..Default::default()
    };
    let mut m = methane();
    let rhf = restricted_hartree_fock(&mut m, &o)?;
    assert!((rhf.orbital_energies[4] - rhf.orbital_energies[2]).abs() < 1e-9);
    let h = closed_shell_mp2_hessian(&mut m, &rhf, &o, &pt)?;
    let measure = |x: usize, t: f64| -> Result<Observation> {
        let mut m = methane();
        m.xyz[x / 3][x % 3] += t;
        m.atom[x / 3].coord[x % 3] += t;
        let hf = unrestricted_hartree_fock(&mut m, &o)?;
        let g = unrestricted_mp2_gradient(&mut m, &hf, &o, &ut)?;
        observe(&mut m, &o, g)
    };
    compare(&h, &measure(0, 0.)?, &[0, 4], measure)?;
    let split = Mp2Options {
        frozen_occupied_orbitals: 3,
        ..pt
    };
    let err = closed_shell_mp2_hessian(&mut m, &rhf, &o, &split).unwrap_err();
    assert!(err.to_string().contains("frozen and active"), "{err}");
    Ok(())
}

/// For a closed shell, both conventions must yield the same entire
/// nuclear and field response. Check the fit and the exact integrals
/// separately so a fit error cannot be absorbed by spin scaling.
#[test]
fn unrestricted_closed_shell_reduction() -> Result<()> {
    use crate::correlation::ri_mp2::{unrestricted_ri_mp2, RiFrozenCoreSelection};
    let mut m = molecule(false, "sto-3g");
    let o = options();
    let rhf = restricted_hartree_fock(&mut m, &o)?;
    let uhf = unrestricted_hartree_fock(&mut m, &o)?;
    let pt = Mp2Options {
        verbosity: 0,
        frozen_occupied_orbitals: 1,
        ..Default::default()
    };
    let ut = UmpOptions {
        verbosity: 0,
        frozen_alpha_occupied_orbitals: 1,
        frozen_beta_occupied_orbitals: 1,
        ..Default::default()
    };
    let ri = RiMp2Options {
        verbosity: 0,
        frozen_core: RiFrozenCoreSelection::ChemicalCore,
        ..Default::default()
    };
    let aux = &ri.auxiliary_basis;
    for fitted in [false, true] {
        let (r, u) = if fitted {
            (
                closed_shell_frozen_core_ri_mp2_hessian(&mut m, &rhf, &o, &ri)?,
                unrestricted_ri_mp2_hessian(&mut m, &uhf, &o, &ut, aux)?,
            )
        } else {
            (
                closed_shell_mp2_hessian(&mut m, &rhf, &o, &pt)?,
                unrestricted_mp2_hessian(&mut m, &uhf, &o, &ut)?,
            )
        };
        assert!((r.energy.total - u.energy.total).abs() < 2e-9);
        assert!((r.energy.opposite_spin - u.energy.opposite_spin).abs() < 2e-9);
        assert!((r.energy.same_spin - u.energy.same_spin).abs() < 2e-9);
        assert!((&r.hessian - &u.hessian).iter().all(|v| v.abs() < 2e-8));
        assert!((&r.dipole_derivatives - &u.dipole_derivatives)
            .iter()
            .all(|v| v.abs() < 2e-8));
    }
    let low = UmpOptions {
        max_memory_mb: 1,
        ..ut.clone()
    };
    assert!(unrestricted_ri_mp2_hessian(&mut m, &uhf, &o, &low, aux).is_err());
    let bad = UmpOptions {
        frozen_beta_occupied_orbitals: uhf.beta_electrons,
        ..ut.clone()
    };
    assert!(unrestricted_ri_mp2(&m, &uhf, &bad, aux).is_err());
    assert!(unrestricted_mp2_gradient(&mut m, &uhf, &o, &bad).is_err());
    assert!(unrestricted_ri_mp2(&m, &uhf, &ut, "").is_err());
    m.xyz[0][0] += 0.01;
    m.atom[0].coord[0] += 0.01;
    assert!(unrestricted_ri_mp2(&m, &uhf, &ut, aux).is_err());
    assert!(unrestricted_ri_mp2_gradient(&mut m, &uhf, &o, &ut, aux).is_err());
    assert!(closed_shell_mp2_hessian(&mut m, &rhf, &o, &pt).is_err());
    Ok(())
}
