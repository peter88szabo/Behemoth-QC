//! End-to-end electronic response tests. Each comparison uses unprojected
//! Cartesian components, to expose errors hidden by normal-mode projection.
use super::super::{
    restricted_hartree_fock_gradient, restricted_open_shell_hartree_fock_gradient,
    unrestricted_hartree_fock_gradient, RhfEriAlgorithm,
};
use super::*;
use crate::numeric::memory::MemoryBudget;
use crate::properties::dipolemoment::ab_initio_dipole_moment;

const DATA: &str = include_str!("../../../../validation/hf_hessian/hf_reference.json");

/// Avoid point-group zeros in the forces, including off-diagonal entries.
/// Use exactly the stored bohr coordinates, with no length conversion.
fn molecule(method: &str, basis: &str) -> Molecule {
    let (heavy, multi) = if method == "RHF" { ("O", 1) } else { ("N", 2) };
    let mut m = Molecule::new(&format!(
        "3
bent
{heavy} 0 0 0
H 0.76 -0.05 0.57
H -0.83 0.04 0.60
"
    ))
    .multi(multi)
    .basis(basis);
    let data: serde_json::Value = serde_json::from_str(DATA).unwrap();
    let coords: Vec<[f64; 3]> = serde_json::from_value(data["coords"].clone()).unwrap();
    for (a, pos) in coords.into_iter().enumerate() {
        m.xyz[a] = pos;
        m.atom[a].coord = pos;
    }
    m
}

/// Tight SCF convergence makes displaced-gradient checks sensitive to
/// errors in the coupled equations, even for the open-shell determinant.
fn options() -> RhfOptions {
    RhfOptions {
        verbosity: 0,
        energy_tolerance: 1e-12,
        density_tolerance: 1e-10,
        orbital_gradient_tolerance: 1e-11,
        eri_screening_tolerance: 0.,
        max_iterations: 160,
        max_memory_mb: 1024,
        ..RhfOptions::default()
    }
}

/// Compute a full Hessian and compare the MO matrix and AO Fock action
/// before solving. The test vector has components in every rotation class.
fn analytic(method: &str, m: &mut Molecule, o: &RhfOptions) -> Result<HfHessianResult> {
    let compare = |mol: &mut Molecule, r: Reference| -> Result<()> {
        if o.use_integral_direct_fock {
            return Ok(());
        }
        let mut kernel = if let HartreeFockTwoElectronMode::Rijk(ri) = &o.two_electron_mode {
            let budget = MemoryBudget::from_megabytes(o.max_memory_mb)?;
            let opts =
                crate::integrals::hessian::IntegralHessianOptions::new(o.basis_representation, 1.);
            let (_, fit) = rijk::derivatives(
                mol,
                &r,
                &r.weighted_density(),
                opts,
                &ri.auxiliary_basis_name,
                budget.max_bytes(),
            )?;
            operator::Kernel::fitted(&r, fit, 0, budget)?
        } else {
            operator::Kernel::new(
                mol,
                &r,
                o,
                0,
                MemoryBudget::from_megabytes(o.max_memory_mb)?,
            )?
        };
        let a = operator::dense(&r, &kernel)?;
        let trial = ndarray::Array1::from_shape_fn(r.nrot, |k| ((k + 1) as f64).sin());
        let action = operator::action(&r, &mut kernel, trial.as_slice().unwrap())?;
        let err = maxdiff(a.dot(&trial).iter(), action.iter());
        assert!(err < 1e-10, "{method} A*x disagreement {err:e}");
        if r.nao() <= 7 {
            // Simulate an already occupied memory budget. The solution
            // must switch to packed products, and reproduce the known
            // rotation in one column and exactly zero in a second.
            kernel.resident = kernel.budget.max_bytes();
            let mut rhs = Array2::zeros((r.nrot, 2));
            rhs.column_mut(0).assign(&a.dot(&trial));
            let (x, route, residual) = solve::solve(&r, &mut kernel, &rhs)?;
            assert_eq!(
                route,
                if kernel.is_fitted() {
                    CphfSolver::FittedKrylov
                } else {
                    CphfSolver::PackedKrylov
                }
            );
            assert!(residual < 1e-9);
            assert!(maxdiff(x.column(0).iter(), trial.iter()) < 2e-8);
            assert!(x.column(1).iter().all(|&u| u == 0.));
        }
        Ok(())
    };
    match method {
        "RHF" => {
            let r = restricted_hartree_fock(m, o)?;
            compare(m, Reference::restricted(m, &r, o)?)?;
            restricted_hartree_fock_hessian_from_result(m, &r, o)
        }
        "UHF" => {
            let r = unrestricted_hartree_fock(m, o)?;
            let response = Reference::unrestricted(m, &r, o)?;
            compare(m, response)?;
            unrestricted_hartree_fock_hessian_from_result(m, &r, o)
        }
        "ROHF" => {
            let r = restricted_open_shell_hartree_fock(m, o)?;
            let response = Reference::open_shell(m, &r, o)?;
            compare(m, response)?;
            restricted_open_shell_hartree_fock_hessian_from_result(m, &r, o)
        }
        _ => unreachable!(),
    }
}

/// Maximum absolute component error. A NaN or a shape mismatch must fail.
fn maxdiff<'a>(
    a: impl ExactSizeIterator<Item = &'a f64>,
    b: impl ExactSizeIterator<Item = &'a f64>,
) -> f64 {
    assert_eq!(a.len(), b.len());
    a.zip(b)
        .map(|(x, y)| {
            assert!(x.is_finite() && y.is_finite());
            (x - y).abs()
        })
        .fold(0., f64::max)
}

/// Re-solve the SCF for one displaced geometry. No Hessian component or
/// dipole is inferred from the response machinery under test. The
/// third return value is the independently converged energy in hartree.
fn displaced(
    method: &str,
    basis: &str,
    o: &RhfOptions,
    x: usize,
    delta: f64,
) -> Result<(Vec<[f64; 3]>, [f64; 3], f64)> {
    let mut m = molecule(method, basis);
    m.atom[x / 3].coord[x % 3] += delta;
    m.xyz[x / 3][x % 3] += delta;
    let (gradient, density, energy) = match method {
        "RHF" => {
            let g = restricted_hartree_fock_gradient(&mut m, o)?;
            (g.gradient, g.rhf.density, g.rhf.total_energy)
        }
        "UHF" => {
            let g = unrestricted_hartree_fock_gradient(&mut m, o)?;
            (g.gradient, g.uhf.density, g.uhf.total_energy)
        }
        "ROHF" => {
            let g = restricted_open_shell_hartree_fock_gradient(&mut m, o)?;
            (g.gradient, g.rohf.density, g.rohf.total_energy)
        }
        _ => unreachable!(),
    };
    let zero = Array2::zeros(density.dim());
    let mu = ab_initio_dipole_moment(&mut m, o.basis_representation, &density, &zero)?;
    Ok((gradient, mu.mu_total, energy))
}

/// Differentiate all analytical gradient and dipole components and verify
/// that the independent direct Krylov solution has the same curvature.
fn finite_difference(method: &str) -> Result<()> {
    derivatives_on_surface(method, "sto-3g", options())
}

/// Check fitted and bare response against their own independent
/// displaced gradients. A bare direct build only tests the latter.
fn derivatives_on_surface(method: &str, basis: &str, o: RhfOptions) -> Result<()> {
    let h = analytic(method, &mut molecule(method, basis), &o)?;
    assert_eq!(h.solver, CphfSolver::Cholesky);
    assert!(h.translation_residual < 1e-9);
    assert!(h.maximum_residual < 1e-9);
    let mut fd = Array2::zeros(h.hessian.dim());
    let mut dip = Array2::zeros(h.dipole_derivatives.dim());
    // In the default Cartesian fit the auxiliary spectrum retains
    // 131 of 133 modes. Subtracting gradients at h=1e-4 bohr amplifies
    // noise in the weak metric modes. At h=0.008 bohr a five-point
    // formula cancels O(h^2) while *also* resolving the energy curvature.
    // Keep the original three-point test for four-centre references.
    let fitted = matches!(o.two_electron_mode, HartreeFockTwoElectronMode::Rijk(_));
    let stencil: &[(f64, f64)] = if fitted {
        &[(0.008, 4. / 3.), (0.016, -1. / 3.)]
    } else {
        &[(1e-4, 1.)]
    };
    let mut de = 0.0_f64;
    for x in 0..fd.nrows() {
        let mut curvature = 0.;
        for &(step, weight) in stencil {
            let (gp, dp, ep) = displaced(method, basis, &o, x, step)?;
            let (gm, dm, em) = displaced(method, basis, &o, x, -step)?;
            for y in 0..fd.ncols() {
                fd[(x, y)] += weight * (gp[y / 3][y % 3] - gm[y / 3][y % 3]) / (2. * step)
            }
            for y in 0..3 {
                dip[(x, y)] += weight * (dp[y] - dm[y]) / (2. * step)
            }
            curvature += weight * ((ep - h.total_energy) + (em - h.total_energy)) / (step * step);
        }
        de = de.max((curvature - h.hessian[(x, x)]).abs());
    }
    let dh = maxdiff(fd.iter(), h.hessian.iter());
    let dd = maxdiff(dip.iter(), h.dipole_derivatives.iter());
    eprintln!(
        "{method} {basis} FD Hessian {dh:e}, dipole {dd:e}, residual {:e}",
        h.maximum_residual
    );
    assert!(dh < 1e-7 && dd < 1e-7);
    if fitted {
        eprintln!("{method} RI-JK diagonal energy curvature error {de:e}");
        assert!(de < 1e-7);
        return Ok(());
    }
    let direct = RhfOptions {
        use_integral_direct_fock: true,
        rijk_start_for_direct: false,
        eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
        ..o
    };
    let k = analytic(method, &mut molecule(method, basis), &direct)?;
    assert_eq!(k.solver, CphfSolver::DirectKrylov);
    let hk = maxdiff(h.hessian.iter(), k.hessian.iter());
    let dk = maxdiff(h.dipole_derivatives.iter(), k.dipole_derivatives.iter());
    eprintln!("{method} direct vs packed Hessian {hk:e}, dipole {dk:e}");
    assert!(hk < 1e-8 && dk < 1e-8);
    Ok(())
}

#[test]
fn rhf_water_all_displacements() -> Result<()> {
    finite_difference("RHF")
}
#[test]
fn uhf_amidogen_all_displacements() -> Result<()> {
    finite_difference("UHF")
}
#[test]
fn rohf_amidogen_all_displacements() -> Result<()> {
    finite_difference("ROHF")
}

/// Full, unprojected RI-JK test on a non-symmetric water molecule. Check
/// both the AO action and the occupied/virtual panel implementation.
#[test]
fn rijk_rhf_water_all_displacements() -> Result<()> {
    let mut o = options();
    o.two_electron_mode = HartreeFockTwoElectronMode::Rijk(Default::default());
    derivatives_on_surface("RHF", "sto-3g", o)
}

/// Independent fitted gradients for both spin variational spaces.
#[test]
fn rijk_open_shell_all_displacements() -> Result<()> {
    for method in ["UHF", "ROHF"] {
        let mut o = options();
        o.two_electron_mode = HartreeFockTwoElectronMode::Rijk(Default::default());
        derivatives_on_surface(method, "sto-3g", o)?;
    }
    Ok(())
}

/// The corresponding spherical JK fit is full rank. The cc-pVDZ
/// orbital basis also exercises nontrivial d-shell transformations.
#[test]
fn rijk_spherical_cc_pvdz_all_displacements() -> Result<()> {
    for method in ["RHF", "UHF", "ROHF"] {
        let mut o = options();
        o.basis_representation = super::super::RhfBasisRepresentation::Spherical;
        o.two_electron_mode = HartreeFockTwoElectronMode::Rijk(Default::default());
        derivatives_on_surface(method, "cc-pvdz", o)?;
    }
    Ok(())
}

/// PySCF analytical RHF/UHF and centred differences of PySCF ROHF
/// gradients. The independent geometries, convergence settings and
/// conventions are recorded in validation/hf_hessian/pyscf_reference.py.
fn external(method: &str) -> Result<()> {
    let data: serde_json::Value = serde_json::from_str(DATA)?;
    let h = analytic(
        method,
        &mut molecule(method, data["basis"].as_str().unwrap()),
        &RhfOptions {
            // PySCF uses five spherical d functions for this comparison.
            basis_representation: super::super::RhfBasisRepresentation::Spherical,
            ..options()
        },
    )?;
    let reference = &data[method];
    let expected = |name: &str| {
        let rows: Vec<Vec<f64>> = serde_json::from_value(reference[name].clone()).unwrap();
        rows.into_iter().flatten().collect::<Vec<_>>()
    };
    let de = (h.total_energy - reference["energy"].as_f64().unwrap()).abs();
    let dh = maxdiff(h.hessian.iter(), expected("hessian").iter());
    let dd = maxdiff(h.dipole_derivatives.iter(), expected("dipole").iter());
    eprintln!("{method} cc-pVDZ PySCF energy {de:e}, Hessian {dh:e}, dipole {dd:e}, CPHF {:e}, translations {:e}", h.maximum_residual, h.translation_residual);
    assert!(de < 1e-9 && dh < 3e-7 && dd < 5e-7);
    assert!(h.maximum_asymmetry < 1e-9 && h.translation_residual < 1e-9);
    Ok(())
}

#[test]
fn rhf_water_pyscf_cc_pvdz() -> Result<()> {
    external("RHF")
}
#[test]
fn uhf_amidogen_pyscf_cc_pvdz() -> Result<()> {
    external("UHF")
}
#[test]
fn rohf_amidogen_pyscf_cc_pvdz() -> Result<()> {
    external("ROHF")
}

/// Two singly occupied orbitals exercise both closed-open and open-virtual
/// rotations and their mutual coupling. Differentiate the full triplet CH2
/// gradient along an oblique direction in bohr to mix all these blocks.
#[test]
fn triplet_rohf_directional_response() -> Result<()> {
    let m = Molecule::new(
        "3
methylene
C 0 0 0
H 0.96 0.05 0.42
H -1.02 -0.07 0.37
",
    )
    .multi(3)
    .basis("sto-3g");
    let o = options();
    let h = analytic("ROHF", &mut m.clone(), &o)?;
    // Three closed, two open and two virtual orbitals.
    assert_eq!(h.rotations, 3 * 2 + 3 * 2 + 2 * 2);
    let v = ndarray::Array1::from_shape_fn(9, |i| ((i + 1) as f64).sin() / 2.);
    let displacement = |step: f64| -> Result<_> {
        let mut d = m.clone();
        for (k, &t) in v.iter().enumerate() {
            d.atom[k / 3].coord[k % 3] += step * t;
            d.xyz[k / 3][k % 3] += step * t;
        }
        let g = restricted_open_shell_hartree_fock_gradient(&mut d, &o)?.gradient;
        Ok(ndarray::Array1::from_iter(g.into_iter().flatten()))
    };
    let step = 1e-4;
    let fd = (displacement(step)? - displacement(-step)?) / (2. * step);
    let err = maxdiff(fd.iter(), h.hessian.dot(&v).iter());
    eprintln!("CH2 triplet ROHF directional error {err:e}");
    assert!(err < 2e-7);
    Ok(())
}

/// A singular direction is harmless only if all perturbations are
/// orthogonal to it. An indefinite eigenvalue must retain its sign.
#[test]
fn indefinite_and_driven_singular_responses() -> Result<()> {
    let mut m = molecule("RHF", "sto-3g");
    let o = options();
    let hf = restricted_hartree_fock(&mut m, &o)?;
    let r = Reference::restricted(&m, &hf, &o)?;
    let mut a = Array2::eye(r.nrot);
    a[(0, 0)] = -0.5;
    a[(1, 1)] = 0.;
    let mut b = Array2::zeros((r.nrot, 2));
    b[(0, 0)] = 1.;
    b[(2, 1)] = 0.3;
    let (x, method) = solve::factor(&r, &a, &b)?;
    assert_eq!(method, CphfSolver::SymmetricEigen);
    assert!((x[(0, 0)] + 2.).abs() < 1e-12 && x[(1, 1)].abs() < 1e-12);
    assert!(maxdiff(a.dot(&x).iter(), b.iter()) < 1e-12);
    b[(1, 1)] = 0.01;
    assert!(solve::factor(&r, &a, &b).is_err());
    Ok(())
}

/// Translation of a charged system changes its dipole by Q times the
/// displacement. Include an empty beta occupation and a zero-rotation atom.
#[test]
fn empty_sectors_and_charged_origin() -> Result<()> {
    let o = options();
    let mut he = Molecule::new(
        "1
helium
He 0 0 0
",
    )
    .basis("sto-3g");
    let r = restricted_hartree_fock_hessian(&mut he, &o)?;
    assert_eq!(r.rotations, 0);
    assert_eq!(r.solver, CphfSolver::Trivial);
    assert!(r
        .hessian
        .iter()
        .chain(&r.dipole_derivatives)
        .all(|x| x.abs() < 1e-12));
    let m = Molecule::new(
        "2
ion
H 0 0 0
H 0.2 0.1 1.0
",
    )
    .basis("sto-3g")
    .charge(1)
    .multi(2);
    let u = unrestricted_hartree_fock_hessian(&mut m.clone(), &o)?;
    let r = restricted_open_shell_hartree_fock_hessian(&mut m.clone(), &o)?;
    assert!(maxdiff(u.hessian.iter(), r.hessian.iter()) < 1e-9);
    for a in 0..3 {
        for b in 0..3 {
            let q = u.dipole_derivatives[(a, b)] + u.dipole_derivatives[(a + 3, b)];
            assert!((q - if a == b { 1. } else { 0. }).abs() < 1e-9);
        }
    }
    Ok(())
}

/// A packed derivative calculation must not silently change a fitted
/// Hamiltonian or reuse an SCF result after a geometry change.
#[test]
fn incompatible_model_or_reference_returns_error() -> Result<()> {
    let mut m = molecule("RHF", "sto-3g");
    let mut o = options();
    let r = restricted_hartree_fock(&mut m, &o)?;
    m.atom[0].coord[0] += 0.1;
    m.xyz[0][0] += 0.1;
    assert!(restricted_hartree_fock_hessian_from_result(&mut m, &r, &o).is_err());
    o.two_electron_mode = HartreeFockTwoElectronMode::Rijk(Default::default());
    let mut m = molecule("RHF", "sto-3g");
    assert!(restricted_hartree_fock_hessian_from_result(&mut m, &r, &o).is_err());
    Ok(())
}
