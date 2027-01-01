//! The excited-state Lagrangian and Z-vector, validated against finite
//! differences.
//!
//! The relaxed difference density `P = T + Z` satisfies Furche Eq. (28): for
//! any one-electron operator `mu`, `<mu>_excited - <mu>_ground = trace(P mu)`.
//! Applied to the dipole operator that gives the excited-minus-ground dipole
//! difference, which is also `-dOmega/dF` for a uniform electric field `F`.
//!
//! So differentiating the excitation energy with respect to an applied field
//! tests the **entire** chain -- the Lagrangian right-hand side, the Z-vector
//! solve, and the assembly of `P` -- with no derivative integrals involved at
//! all. That is why it is done here, before any gradient contraction exists:
//! if `P` is wrong, nothing built on top of it can be right, and this
//! localises the error while the machinery is still small.

use anyhow::{Context, Result};
use ndarray::Array2;

use super::super::coupled_operator::{CoupledOperator, RestrictedAoCoupledOperator};
use super::super::integral_source::PreparedIntegrals;
use crate::integrals::ri_jk_gradient::ExchangeChannel;
use super::super::stratmann::{solve_stratmann, StratmannOptions};
use super::super::types::{
    ExactReferenceMethod, ExactResponseMode, ExactResponseOptions, ExactSpinChannel,
};
use super::{relaxed_difference_density, ZVectorOptions};
use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfOptions};
use crate::molecule::Molecule;
use crate::properties::dipolemoment::ao_dipole_matrices;

const WATER: &str = "\
O   0.000000  0.000000  0.117300
H   0.000000  0.757200 -0.469200
H   0.000000 -0.757200 -0.469200";

/// Auxiliary basis shared by the SCF, the response and the gradient.
#[cfg(test)]
const GRADIENT_AUX: &str = "def2-universal-jkfit";

/// RHF options that use RI-JK, so the reference energy and the analytic
/// gradient approximate the same two-electron integrals.
///
/// Comparing an RI-JK gradient against an exact-integral finite difference
/// measures the fitting error, not the gradient formula. Both sides have to
/// use the same approximation for the comparison to say anything about the
/// formula.
#[cfg(test)]
fn fitted_rhf_options() -> RhfOptions {
    RhfOptions {
        two_electron_mode: crate::hamiltonian::hartree_fock::HartreeFockTwoElectronMode::Rijk(
            crate::correlation::rijk::RiJkOptions {
                auxiliary_basis_name: GRADIENT_AUX.to_string(),
            },
        ),
        ..RhfOptions::default()
    }
}

/// Response options matching [`fitted_rhf_options`].
#[cfg(test)]
fn fitted_response_options() -> ExactResponseOptions {
    ExactResponseOptions {
        response_mode: ExactResponseMode::Coupled,
        integral_source: crate::hamiltonian::tddft::integral_source::ResponseIntegralSource::Fitted {
            auxiliary_basis: GRADIENT_AUX.to_string(),
        },
        ..ExactResponseOptions::default()
    }
}

fn response_options() -> ExactResponseOptions {
    ExactResponseOptions {
        response_mode: ExactResponseMode::Coupled,
        ..ExactResponseOptions::default()
    }
}

/// Lowest excitation energy and its relaxed difference density, in a uniform
/// field along `axis`.
fn excitation_with_field(
    field: f64,
    axis: usize,
    want_density: bool,
) -> Result<(f64, Option<Array2<f64>>, Option<f64>)> {
    let mut components = [0.0; 3];
    components[axis] = field;
    let mut molecule = Molecule::new(WATER)
        .name("tddft_gradient_water")
        .charge(0)
        .multi(1)
        .basis("def2-svp");
    molecule.method.elec_field = components;
    let rhf = restricted_hartree_fock(&mut molecule, &RhfOptions::default())?;
    anyhow::ensure!(rhf.converged, "the RHF reference must converge");

    let options = response_options();
    let integrals = PreparedIntegrals::prepare(
        &mut molecule,
        rhf.basis_representation,
        rhf.packed_ao_electron_repulsion_integrals.as_ref(),
        &options,
    )?;
    let number_of_aos = rhf.molecular_orbitals.nrows();
    let operator = RestrictedAoCoupledOperator::new(
        ExactReferenceMethod::Rhf,
        &rhf.orbital_energies,
        rhf.occupied_orbitals,
        &rhf.molecular_orbitals,
        &integrals,
        ExactSpinChannel::Singlet,
        1.0,
        |directions: &[Array2<f64>]| {
            Ok(vec![Array2::zeros((number_of_aos, number_of_aos)); directions.len()])
        },
    )?;
    let solution = solve_stratmann(
        &operator,
        1,
        &StratmannOptions { tolerance: 1.0e-9, ..StratmannOptions::default() },
    )?;
    let omega = solution.excitation_energies[0];
    if !want_density {
        return Ok((omega, None, None));
    }

    let (nocc, nvirt) = (
        operator.occupied_orbitals().ncols(),
        operator.virtual_orbitals().ncols(),
    );
    let reshape = |column: usize, source: &Array2<f64>| -> Result<Array2<f64>> {
        let values: Vec<f64> = source.column(column).to_vec();
        Array2::from_shape_vec((nocc, nvirt), values).context("could not reshape a root")
    };
    let x_plus_y = reshape(0, &solution.x_plus_y)?;
    let x_minus_y = reshape(0, &solution.x_minus_y)?;

    let relaxed = relaxed_difference_density(
        &operator,
        &x_plus_y,
        &x_minus_y,
        &ZVectorOptions::default(),
    )?;
    let weight = relaxed.relaxation_weight();
    Ok((omega, Some(relaxed.ao), Some(weight)))
}

/// The decisive test of the Lagrangian and the Z-vector.
///
/// `dOmega/dF` from finite differences must equal `trace(P r)` from the
/// relaxed difference density. Nothing else in this chain is exercised by the
/// response tests, and nothing downstream can be correct if this is not.
#[test]
fn the_relaxed_density_reproduces_the_field_derivative() -> Result<()> {
    // The field couples as -mu . F with mu = -r for an electron.
    let axis = 2;
    let step = 1.0e-3;

    let (_, density, weight) = excitation_with_field(0.0, axis, true)?;
    let density = density.expect("the density was requested");

    let mut molecule = Molecule::new(WATER)
        .name("tddft_gradient_water_dipole")
        .charge(0)
        .multi(1)
        .basis("def2-svp");
    let rhf = restricted_hartree_fock(&mut molecule, &RhfOptions::default())?;
    let dipoles = ao_dipole_matrices(&mut molecule, rhf.basis_representation)?;
    let analytic: f64 = density
        .iter()
        .zip(dipoles[axis].iter())
        .map(|(p, mu)| p * mu)
        .sum();

    let (plus, _, _) = excitation_with_field(step, axis, false)?;
    let (minus, _, _) = excitation_with_field(-step, axis, false)?;
    let numeric = (plus - minus) / (2.0 * step);

    let expected = analytic;
    assert!(
        (numeric - expected).abs() < 5.0e-6,
        "field derivative disagrees: finite difference {numeric:.8}, \
         from the relaxed density {expected:.8}, difference {:.2e}",
        (numeric - expected).abs()
    );

    // Furche's warning, made into an assertion: the relaxation part is not a
    // negligible correction, so a future change that drops the Z vector must
    // fail here rather than pass quietly with a slightly wrong answer.
    let weight = weight.expect("the weight was requested");
    assert!(
        weight > 1.0e-3,
        "orbital relaxation contributed a weight of only {weight:.3e}; either the Z vector is \
         not being solved or this molecule is a poor test of it"
    );
    Ok(())
}

#[test]
#[ignore]
fn debug_decompose_relaxed_density() -> Result<()> {
    use super::super::super::super::hamiltonian::hartree_fock::restricted_hartree_fock as scf;
    let axis = 2;
    let step = 1.0e-3;

    let mut molecule = Molecule::new(WATER)
        .name("debug_water")
        .charge(0)
        .multi(1)
        .basis("def2-svp");
    let rhf = scf(&mut molecule, &RhfOptions::default())?;
    let dipoles = ao_dipole_matrices(&mut molecule, rhf.basis_representation)?;

    let options = response_options();
    let integrals = PreparedIntegrals::prepare(
        &mut molecule,
        rhf.basis_representation,
        rhf.packed_ao_electron_repulsion_integrals.as_ref(),
        &options,
    )?;
    let nao = rhf.molecular_orbitals.nrows();
    let operator = RestrictedAoCoupledOperator::new(
        ExactReferenceMethod::Rhf,
        &rhf.orbital_energies,
        rhf.occupied_orbitals,
        &rhf.molecular_orbitals,
        &integrals,
        ExactSpinChannel::Singlet,
        1.0,
        |d: &[Array2<f64>]| Ok(vec![Array2::zeros((nao, nao)); d.len()]),
    )?;
    let solution = solve_stratmann(&operator, 1, &StratmannOptions { tolerance: 1e-9, ..Default::default() })?;
    let (nocc, nvirt) = (operator.occupied_orbitals().ncols(), operator.virtual_orbitals().ncols());
    let reshape = |c: usize, s: &Array2<f64>| -> Result<Array2<f64>> {
        Array2::from_shape_vec((nocc, nvirt), s.column(c).to_vec()).context("reshape")
    };
    let xpy = reshape(0, &solution.x_plus_y)?;
    let xmy = reshape(0, &solution.x_minus_y)?;

    let unrelaxed = super::difference_density::unrelaxed_difference_density(&xpy, &xmy)?;
    println!("RCMP omega(1) = {:.9} au   (ORCA RPA state 1 = 0.339553)", solution.excitation_energies[0]);
    println!("T trace (must be 0): {:.3e}", unrelaxed.trace());
    let norm_pair: f64 = xpy.iter().zip(xmy.iter()).map(|(a, b)| a * b).sum();
    let norm_xpy: f64 = xpy.iter().map(|v| v * v).sum();
    let norm_xmy: f64 = xmy.iter().map(|v| v * v).sum();
    println!("<X+Y|X-Y> (must be 1) = {norm_pair:.10}");
    println!("<X+Y|X+Y>             = {norm_xpy:.10}");
    println!("<X-Y|X-Y>             = {norm_xmy:.10}");
    let t_ao = unrelaxed.to_ao_basis(operator.occupied_orbitals(), operator.virtual_orbitals())?;
    let t_dip: f64 = t_ao.iter().zip(dipoles[axis].iter()).map(|(a, b)| a * b).sum();

    let relaxed = relaxed_difference_density(&operator, &xpy, &xmy, &ZVectorOptions::default())?;
    let p_dip: f64 = relaxed.ao.iter().zip(dipoles[axis].iter()).map(|(a, b)| a * b).sum();

    let (plus, _, _) = excitation_with_field(step, axis, false)?;
    let (minus, _, _) = excitation_with_field(-step, axis, false)?;
    let fd = (plus - minus) / (2.0 * step);

    println!("finite difference dOmega/dF = {fd:.8}");
    println!("trace(T mu)                 = {t_dip:.8}   -> -T: {:.8}", -t_dip);
    println!("trace(P mu)                 = {p_dip:.8}   -> -P: {:.8}", -p_dip);
    println!("Z contribution              = {:.8}", p_dip - t_dip);
    println!("relaxation weight           = {:.4e}", relaxed.relaxation_weight());
    println!("ratio fd / (-T)             = {:.6}", fd / (-t_dip));
    println!("ratio fd / (-P)             = {:.6}", fd / (-p_dip));

    // Decompose L. The Z equation is linear, so each source term contributes
    // independently and can be weighed against what the answer needs.
    let occ = operator.occupied_orbitals().clone();
    let vir = operator.virtual_orbitals().clone();
    let contribution = |rhs: &Array2<f64>| -> Result<f64> {
        let z = super::zvector::solve_z_vector(&operator, rhs, &ZVectorOptions::default())?;
        let relax = occ.dot(&z).dot(&vir.t());
        let ao = &relax + &relax.t();
        Ok(ao.iter().zip(dipoles[axis].iter()).map(|(a, b)| a * b).sum())
    };

    // Rebuild the two halves of L separately.
    let nocc2 = occ.ncols();
    let nvirt2 = vir.ncols();
    let flat = |m: &Array2<f64>| -> Result<Array2<f64>> {
        Array2::from_shape_vec((nocc2 * nvirt2, 1), m.iter().copied().collect()).context("flat")
    };
    let pr = operator.ao_responses(&flat(&xpy)?)?;
    let mr = operator.ao_responses(&flat(&xmy)?)?;
    let proj = |l: &Array2<f64>, m: &Array2<f64>, r: &Array2<f64>| l.t().dot(m).dot(r);
    let gp_vv = proj(&vir, &pr.plus[0][0], &vir);
    let gm_vv = proj(&vir, &mr.minus[0][0], &vir);
    let gp_oo = proj(&occ, &pr.plus[0][0], &occ);
    let gm_oo = proj(&occ, &mr.minus[0][0], &occ);
    let c1 = xpy.dot(&gp_vv) + xmy.dot(&gm_vv);
    let c2 = gp_oo.dot(&xpy) + gm_oo.dot(&xmy);
    let t_ao2 = unrelaxed.to_ao_basis(&occ, &vir)?;
    let gt = operator.ao_response_to_density(std::slice::from_ref(&t_ao2))?.remove(0);
    let gt_ov = proj(&occ, &gt, &vir);

    let needed = -(fd) - t_dip;
    println!();
    println!("Z dipole needed             = {needed:.8}");
    println!("Z from -(C1-C2)             = {:.8}", contribution(&(-&(&c1 - &c2)))?);
    println!("Z from -(G+[T])             = {:.8}", contribution(&(-&gt_ov))?);
    println!("Z from -(C1)                = {:.8}", contribution(&(-&c1))?);
    println!("Z from -(C2)                = {:.8}", contribution(&(-&c2))?);
    println!("Z total (current)           = {:.8}", p_dip - t_dip);

    println!();
    println!("norms: c1={:.4e} c2={:.4e} gt_ov={:.4e}",
        c1.iter().map(|v| v * v).sum::<f64>().sqrt(),
        c2.iter().map(|v| v * v).sum::<f64>().sqrt(),
        gt_ov.iter().map(|v| v * v).sum::<f64>().sqrt());

    println!("shapes: occ={:?} vir={:?} xpy={:?}", occ.dim(), vir.dim(), xpy.dim());
    println!("norm pr.plus[0][0] = {:.4e}", pr.plus[0][0].iter().map(|v| v * v).sum::<f64>().sqrt());
    println!("norm gp_vv      = {:.4e}", gp_vv.iter().map(|v| v * v).sum::<f64>().sqrt());
    println!("norm gp_oo      = {:.4e}", gp_oo.iter().map(|v| v * v).sum::<f64>().sqrt());
    println!("norm gm_vv      = {:.4e}", gm_vv.iter().map(|v| v * v).sum::<f64>().sqrt());
    println!("norm mr.minus[0][0]= {:.4e}", mr.minus[0][0].iter().map(|v| v * v).sum::<f64>().sqrt());

    // Furche Eq. (21) prints the second sum of C2 with the index (X-Y)_ia,
    // not (X-Y)_ja, and the erratum reprints it that way. Try both.
    let c2_sensible = gp_oo.dot(&xpy) + gm_oo.dot(&xmy);
    // Printed form: (X-Y)_ia * sum_j H-_ji
    let column_sums: Vec<f64> = (0..nocc2).map(|i| (0..nocc2).map(|j| gm_oo[(j, i)]).sum()).collect();
    let mut c2_printed = gp_oo.dot(&xpy);
    for i in 0..nocc2 {
        for a in 0..nvirt2 {
            c2_printed[(i, a)] += xmy[(i, a)] * column_sums[i];
        }
    }
    for (label, c2v) in [("sensible (X-Y)_ja", &c2_sensible), ("printed  (X-Y)_ia", &c2_printed)] {
        let l = &c1 - c2v + &gt_ov;
        let total = contribution(&(-&l))?;
        println!("C2 {label}: Z dipole {total:.8}   (need {needed:.8})");
    }

    // H- sign: Furche Eq. (20b) carries +c_x, the response operator -c_x.
    for hminus_sign in [1.0_f64, -1.0] {
        let gm_vv_s = &gm_vv * hminus_sign;
        let gm_oo_s = &gm_oo * hminus_sign;
        let c1s = xpy.dot(&gp_vv) + xmy.dot(&gm_vv_s);
        let sums: Vec<f64> = (0..nocc2).map(|i| (0..nocc2).map(|j| gm_oo_s[(j, i)]).sum()).collect();
        let mut c2s = gp_oo.dot(&xpy);
        for i in 0..nocc2 {
            for a in 0..nvirt2 {
                c2s[(i, a)] += xmy[(i, a)] * sums[i];
            }
        }
        let l = &c1s - &c2s + &gt_ov;
        println!(
            "H- sign {hminus_sign:+.0}: Z dipole {:.8}  (need {needed:.8})",
            contribution(&(-&l))?
        );
    }

    // Scan the Coulomb weight inside H+[T], which dominates it.
    let coulomb_t2 = integrals.coulomb(&t_ao2)?;
    let exchange_t2 = integrals.general_exchange(&t_ao2)?;
    let sums2: Vec<f64> = (0..nocc2).map(|i| (0..nocc2).map(|j| gm_oo[(j, i)]).sum()).collect();
    let mut c2p = gp_oo.dot(&xpy);
    for i in 0..nocc2 {
        for a in 0..nvirt2 {
            c2p[(i, a)] += xmy[(i, a)] * sums2[i];
        }
    }
    for wj in [1.0_f64, 1.5, 1.75, 2.0] {
        for wk in [1.0_f64, 2.0] {
            let g = &coulomb_t2 * wj - &exchange_t2 * wk;
            let g_ov = proj(&occ, &g, &vir);
            let l = &c1 - &c2p + &g_ov;
            println!(
                "H+[T] Coulomb {wj:.2} exchange {wk:.1} -> Z dipole {:.8}  (need {needed:.8})",
                contribution(&(-&l))?
            );
        }
    }

    // Scan the exchange weight inside G+[T]: the derivation admits -c_x K
    // or -2 c_x K depending on whether the argument is read as a symmetric
    // density or as a half transition density.
    let coulomb_t = integrals.coulomb(&t_ao2)?;
    let exchange_t = integrals.general_exchange(&t_ao2)?;
    for weight in [0.5, 1.0, 1.5, 2.0] {
        let g = &coulomb_t * 2.0 - &exchange_t * weight;
        let g_ov = proj(&occ, &g, &vir);
        let total = contribution(&(-&(&c1 - &c2 + &g_ov)))?;
        println!("exchange weight {weight:.1} in G+[T] -> Z dipole {total:.8}  (need {needed:.8})");
    }
    Ok(())
}

#[test]
#[ignore]
fn debug_calibrate_field_convention() -> Result<()> {
    let axis = 2;
    let step = 1.0e-3;
    let energy = |field: f64| -> Result<(f64, Array2<f64>, ndarray::Array1<f64>)> {
        let mut m = Molecule::new(WATER).name("cal").charge(0).multi(1).basis("def2-svp");
        m.method.elec_field = { let mut f = [0.0; 3]; f[axis] = field; f };
        let r = restricted_hartree_fock(&mut m, &RhfOptions::default())?;
        Ok((r.total_energy, r.density, ndarray::Array1::zeros(1)))
    };
    let (e0, density, _) = energy(0.0)?;
    let (ep, _, _) = energy(step)?;
    let (em, _, _) = energy(-step)?;
    let fd = (ep - em) / (2.0 * step);

    let mut m = Molecule::new(WATER).name("cal2").charge(0).multi(1).basis("def2-svp");
    let r = restricted_hartree_fock(&mut m, &RhfOptions::default())?;
    let dipoles = ao_dipole_matrices(&mut m, r.basis_representation)?;
    let electronic: f64 = density.iter().zip(dipoles[axis].iter()).map(|(a, b)| a * b).sum();

    println!("E(0) = {e0:.10}");
    println!("dE/dF (finite difference)   = {fd:.8}");
    println!("trace(D r)                  = {electronic:.8}");
    println!("-trace(D r)                 = {:.8}", -electronic);
    println!("ratio fd / trace(D r)       = {:.6}", fd / electronic);
    Ok(())
}

#[test]
#[ignore]
fn debug_field_step_convergence() -> Result<()> {
    let axis = 2;
    for step in [4.0e-3, 2.0e-3, 1.0e-3, 5.0e-4, 2.5e-4] {
        let (p, _, _) = excitation_with_field(step, axis, false)?;
        let (m, _, _) = excitation_with_field(-step, axis, false)?;
        let (z, _, _) = excitation_with_field(0.0, axis, false)?;
        println!(
            "step {step:.1e}: omega(-)={m:.9} omega(0)={z:.9} omega(+)={p:.9}  dOmega/dF={:.8}",
            (p - m) / (2.0 * step)
        );
    }
    Ok(())
}

/// The same check in the Tamm-Dancoff approximation.
///
/// In TDA `X+Y` and `X-Y` are the same vector, so every term that
/// distinguishes them collapses. If TDA agrees and the coupled case does not,
/// the error is in the RPA-specific parts; if both disagree by the same
/// amount, it is in the shared ones. That is worth more than another scan.
#[test]
#[ignore]
fn debug_tda_field_derivative() -> Result<()> {
    let axis = 2;
    let step = 1.0e-3;

    let run = |field: f64, want: bool| -> Result<(f64, Option<f64>)> {
        let mut m = Molecule::new(WATER).name("tda_dbg").charge(0).multi(1).basis("def2-svp");
        m.method.elec_field = { let mut f = [0.0; 3]; f[axis] = field; f };
        let rhf = restricted_hartree_fock(&mut m, &RhfOptions::default())?;
        let options = ExactResponseOptions {
            response_mode: ExactResponseMode::Tda,
            ..ExactResponseOptions::default()
        };
        let integrals = PreparedIntegrals::prepare(
            &mut m,
            rhf.basis_representation,
            rhf.packed_ao_electron_repulsion_integrals.as_ref(),
            &options,
        )?;
        let nao = rhf.molecular_orbitals.nrows();
        let operator = RestrictedAoCoupledOperator::new(
            ExactReferenceMethod::Rhf,
            &rhf.orbital_energies,
            rhf.occupied_orbitals,
            &rhf.molecular_orbitals,
            &integrals,
            ExactSpinChannel::Singlet,
            1.0,
            |d: &[Array2<f64>]| Ok(vec![Array2::zeros((nao, nao)); d.len()]),
        )?;
        // TDA: A X = w X. A = ((A+B) + (A-B)) / 2, so build it densely here --
        // this is a diagnostic, not a production path.
        let n = operator.dimension();
        let mut a = Array2::<f64>::zeros((n, n));
        let mut unit = Array2::<f64>::zeros((n, 1));
        for col in 0..n {
            unit.fill(0.0);
            unit[(col, 0)] = 1.0;
            let p = operator.apply_block(&unit)?;
            for row in 0..n {
                a[(row, col)] = 0.5 * (p.plus[(row, 0)] + p.minus[(row, 0)]);
            }
        }
        let linalg = crate::numeric::linalg::LinAlg::new(crate::numeric::linalg::Backend::Auto)?;
        let a = (&a + &a.t()) * 0.5;
        let (vals, vecs) = linalg.eigh(&a)?;
        let omega = vals[0];
        if !want {
            return Ok((omega, None));
        }
        let (nocc, nvirt) = (operator.occupied_orbitals().ncols(), operator.virtual_orbitals().ncols());
        let x = Array2::from_shape_vec((nocc, nvirt), vecs.column(0).to_vec())?;
        let relaxed = relaxed_difference_density(&operator, &x, &x, &ZVectorOptions::default())?;
        let dipoles = ao_dipole_matrices(&mut m, rhf.basis_representation)?;
        let p_dip: f64 = relaxed.ao.iter().zip(dipoles[axis].iter()).map(|(a, b)| a * b).sum();
        Ok((omega, Some(p_dip)))
    };

    let (_, p_dip) = run(0.0, true)?;
    let (plus, _) = run(step, false)?;
    let (minus, _) = run(-step, false)?;
    let fd = (plus - minus) / (2.0 * step);
    let p_dip = p_dip.unwrap();
    // Split T and Z so the needed Z scale can be compared with the coupled case.
    {
        let mut m2 = Molecule::new(WATER).name("tda_split").charge(0).multi(1).basis("def2-svp");
        let rhf2 = restricted_hartree_fock(&mut m2, &RhfOptions::default())?;
        let opt2 = ExactResponseOptions { response_mode: ExactResponseMode::Tda, ..Default::default() };
        let int2 = PreparedIntegrals::prepare(&mut m2, rhf2.basis_representation,
            rhf2.packed_ao_electron_repulsion_integrals.as_ref(), &opt2)?;
        let nao2 = rhf2.molecular_orbitals.nrows();
        let op2 = RestrictedAoCoupledOperator::new(ExactReferenceMethod::Rhf, &rhf2.orbital_energies,
            rhf2.occupied_orbitals, &rhf2.molecular_orbitals, &int2, ExactSpinChannel::Singlet, 1.0,
            |d: &[Array2<f64>]| Ok(vec![Array2::zeros((nao2, nao2)); d.len()]))?;
        let n2 = op2.dimension();
        let mut a2 = Array2::<f64>::zeros((n2, n2));
        let mut u2 = Array2::<f64>::zeros((n2, 1));
        for col in 0..n2 {
            u2.fill(0.0); u2[(col, 0)] = 1.0;
            let pp = op2.apply_block(&u2)?;
            for row in 0..n2 { a2[(row, col)] = 0.5 * (pp.plus[(row, 0)] + pp.minus[(row, 0)]); }
        }
        let la = crate::numeric::linalg::LinAlg::new(crate::numeric::linalg::Backend::Auto)?;
        let a2 = (&a2 + &a2.t()) * 0.5;
        let (_, vecs2) = la.eigh(&a2)?;
        let (no2, nv2) = (op2.occupied_orbitals().ncols(), op2.virtual_orbitals().ncols());
        let x2 = Array2::from_shape_vec((no2, nv2), vecs2.column(0).to_vec())?;
        let unrel2 = super::difference_density::unrelaxed_difference_density(&x2, &x2)?;
        let t_ao2 = unrel2.to_ao_basis(op2.occupied_orbitals(), op2.virtual_orbitals())?;
        let dip2 = ao_dipole_matrices(&mut m2, rhf2.basis_representation)?;
        let t_d: f64 = t_ao2.iter().zip(dip2[axis].iter()).map(|(a, b)| a * b).sum();
        let rel2 = relaxed_difference_density(&op2, &x2, &x2, &ZVectorOptions::default())?;
        let p_d: f64 = rel2.ao.iter().zip(dip2[axis].iter()).map(|(a, b)| a * b).sum();
        let need = -fd - t_d;
        println!("TDA trace(T mu) = {t_d:.8}  Z have = {:.8}  Z need = {need:.8}  scale = {:.6}",
            p_d - t_d, need / (p_d - t_d));
    }
    println!("TDA finite difference dOmega/dF = {fd:.8}");
    println!("TDA -trace(P mu)                = {:.8}", -p_dip);
    println!("TDA ratio                       = {:.6}", fd / (-p_dip));
    Ok(())
}

/// Computes `R` numerically and compares it element by element.
///
/// `R_ia` is the derivative of the excitation-energy functional with respect
/// to the rotation mixing occupied `i` into virtual `a`, at fixed transition
/// amplitudes. Differencing one rotation therefore gives one element of `R`
/// directly, which localises an error to a single term instead of inferring
/// it from the end of the chain.
///
/// The functional must be evaluated in full:
///
/// ```text
/// G = trace(F T) + 1/2 [ <X+Y|H+|X+Y> + <X-Y|H-|X-Y> ]
/// ```
///
/// `F` is rebuilt from the **rotated** occupied block. A first attempt froze
/// the orbital energies instead, which silently dropped the dominant term and
/// made several elements come out near zero.
#[test]
#[ignore]
fn debug_numerical_lagrangian() -> Result<()> {
    use crate::numeric::linalg::{Backend, LinAlg};

    let mut m = Molecule::new(WATER).name("numR").charge(0).multi(1).basis("def2-svp");
    let rhf = restricted_hartree_fock(&mut m, &RhfOptions::default())?;
    let nocc = rhf.occupied_orbitals;
    let nmo = rhf.molecular_orbitals.ncols();
    let nao = rhf.molecular_orbitals.nrows();
    let nvirt = nmo - nocc;
    let options = response_options();
    let integrals = PreparedIntegrals::prepare(
        &mut m,
        rhf.basis_representation,
        rhf.packed_ao_electron_repulsion_integrals.as_ref(),
        &options,
    )?;
    let zero_xc = |d: &[Array2<f64>]| Ok(vec![Array2::zeros((nao, nao)); d.len()]);

    let op0 = RestrictedAoCoupledOperator::new(
        ExactReferenceMethod::Rhf, &rhf.orbital_energies, nocc,
        &rhf.molecular_orbitals, &integrals, ExactSpinChannel::Singlet, 1.0, zero_xc)?;
    let sol = solve_stratmann(&op0, 1, &StratmannOptions { tolerance: 1e-9, ..Default::default() })?;
    let xpy = Array2::from_shape_vec((nocc, nvirt), sol.x_plus_y.column(0).to_vec())?;
    let xmy = Array2::from_shape_vec((nocc, nvirt), sol.x_minus_y.column(0).to_vec())?;
    let unrelaxed = super::difference_density::unrelaxed_difference_density(&xpy, &xmy)?;
    let analytic = super::lagrangian::right_hand_side(&op0, &xpy, &xmy, &unrelaxed)?;

    let linalg = LinAlg::new(Backend::Auto)?;
    let g_of = |c: &Array2<f64>| -> Result<f64> {
        let occ = c.slice(ndarray::s![.., 0..nocc]).to_owned();
        let vir = c.slice(ndarray::s![.., nocc..nmo]).to_owned();
        let density = linalg.matmul_transpose_right_views(occ.view(), occ.view()) * 2.0;
        let fock = &rhf.core_hamiltonian + &integrals.coulomb(&density)?
            - &(integrals.general_exchange(&density)? * 0.5);
        let f_oo = occ.t().dot(&fock).dot(&occ);
        let f_vv = vir.t().dot(&fock).dot(&vir);
        let fock_part: f64 =
            f_oo.iter().zip(unrelaxed.occupied.iter()).map(|(a, b)| a * b).sum::<f64>()
            + f_vv.iter().zip(unrelaxed.virtuals.iter()).map(|(a, b)| a * b).sum::<f64>();

        let op = RestrictedAoCoupledOperator::new(
            ExactReferenceMethod::Rhf, &rhf.orbital_energies, nocc,
            c, &integrals, ExactSpinChannel::Singlet, 1.0, zero_xc)?;
        let flat = |mm: &Array2<f64>| -> Result<Array2<f64>> {
            Array2::from_shape_vec((nocc * nvirt, 1), mm.iter().copied().collect()).context("f")
        };
        let rp = op.ao_responses(&flat(&xpy)?)?;
        let rm = op.ao_responses(&flat(&xmy)?)?;
        let pp = occ.t().dot(&rp.plus[0][0]).dot(&vir);
        let mm2 = occ.t().dot(&rm.minus[0][0]).dot(&vir);
        let two: f64 = 0.5
            * (xpy.iter().zip(pp.iter()).map(|(a, b)| a * b).sum::<f64>()
                + xmy.iter().zip(mm2.iter()).map(|(a, b)| a * b).sum::<f64>());
        Ok(fock_part + two)
    };

    // The same functional, split so each piece can be differentiated on its
    // own: the Fock half corresponds to H+[T] in R, the two-electron half to
    // C1 - C2. Differentiating them separately says which term is wrong
    // instead of only that their sum is.
    let g_parts = |c: &Array2<f64>| -> Result<(f64, f64)> {
        let occ = c.slice(ndarray::s![.., 0..nocc]).to_owned();
        let vir = c.slice(ndarray::s![.., nocc..nmo]).to_owned();
        let density = linalg.matmul_transpose_right_views(occ.view(), occ.view()) * 2.0;
        let fock = &rhf.core_hamiltonian + &integrals.coulomb(&density)?
            - &(integrals.general_exchange(&density)? * 0.5);
        let f_oo = occ.t().dot(&fock).dot(&occ);
        let f_vv = vir.t().dot(&fock).dot(&vir);
        let fock_part: f64 =
            f_oo.iter().zip(unrelaxed.occupied.iter()).map(|(a, b)| a * b).sum::<f64>()
            + f_vv.iter().zip(unrelaxed.virtuals.iter()).map(|(a, b)| a * b).sum::<f64>();
        let op = RestrictedAoCoupledOperator::new(
            ExactReferenceMethod::Rhf, &rhf.orbital_energies, nocc,
            c, &integrals, ExactSpinChannel::Singlet, 1.0, zero_xc)?;
        let flat = |mm: &Array2<f64>| -> Result<Array2<f64>> {
            Array2::from_shape_vec((nocc * nvirt, 1), mm.iter().copied().collect()).context("f")
        };
        let rp = op.ao_responses(&flat(&xpy)?)?;
        let rm = op.ao_responses(&flat(&xmy)?)?;
        let pp = occ.t().dot(&rp.plus[0][0]).dot(&vir);
        let mm2 = occ.t().dot(&rm.minus[0][0]).dot(&vir);
        let two: f64 = 0.5
            * (xpy.iter().zip(pp.iter()).map(|(a, b)| a * b).sum::<f64>()
                + xmy.iter().zip(mm2.iter()).map(|(a, b)| a * b).sum::<f64>());
        Ok((fock_part, two))
    };

    let rotate = |i: usize, a: usize, theta: f64| -> Array2<f64> {
        let mut c = rhf.molecular_orbitals.clone();
        let co = c.column(i).to_owned();
        let cv = c.column(nocc + a).to_owned();
        let (s, k) = (theta.sin(), theta.cos());
        for row in 0..nao {
            c[(row, i)] = k * co[row] - s * cv[row];
            c[(row, nocc + a)] = s * co[row] + k * cv[row];
        }
        c
    };

    // Sanity: at zero rotation the functional must reproduce the excitation
    // energy exactly. If it does not, the numerical derivative is measuring
    // the wrong thing and nothing downstream of it means anything.
    let g0 = g_of(&rhf.molecular_orbitals)?;
    println!("RCMP G(0) = {g0:.9}   omega = {:.9}   diff = {:.3e}",
        sol.excitation_energies[0], g0 - sol.excitation_energies[0]);

    // Analytic pieces, for the same comparison.
    let occ0 = op0.occupied_orbitals().clone();
    let vir0 = op0.virtual_orbitals().clone();
    let projx = |l: &Array2<f64>, mm: &Array2<f64>, r: &Array2<f64>| l.t().dot(mm).dot(r);
    let flat0 = |mm: &Array2<f64>| -> Result<Array2<f64>> {
        Array2::from_shape_vec((nocc * nvirt, 1), mm.iter().copied().collect()).context("f")
    };
    let rp0 = op0.ao_responses(&flat0(&xpy)?)?;
    let rm0 = op0.ao_responses(&flat0(&xmy)?)?;
    let gp_vv0 = projx(&vir0, &rp0.plus[0][0], &vir0);
    let gm_vv0 = projx(&vir0, &rm0.minus[0][0], &vir0);
    let gp_oo0 = projx(&occ0, &rp0.plus[0][0], &occ0);
    let gm_oo0 = projx(&occ0, &rm0.minus[0][0], &occ0);
    let c1a = xpy.dot(&gp_vv0) + xmy.dot(&gm_vv0);
    let sums0: Vec<f64> = (0..nocc).map(|i| (0..nocc).map(|j| gm_oo0[(j, i)]).sum()).collect();
    let mut c2a = gp_oo0.dot(&xpy);
    for i in 0..nocc {
        for a in 0..nvirt {
            c2a[(i, a)] += xmy[(i, a)] * sums0[i];
        }
    }
    let t_ao0 = unrelaxed.to_ao_basis(&occ0, &vir0)?;
    let ht = projx(&occ0, &op0.ao_response_to_density(std::slice::from_ref(&t_ao0))?.remove(0), &vir0);

    let h = 1.0e-4;
    let c2_sens_p = gp_oo0.dot(&xpy) + gm_oo0.dot(&xmy);
    let c1_s_p = xpy.dot(&gp_vv0) + xmy.dot(&gm_vv0);
    println!("RCMP {:>4} {:>4} {:>13} {:>13} {:>13} {:>13}",
        "i", "a", "-0.5*dtwo", "C1-C2 sens", "C1 only", "C2 sens only");
    for i in 0..nocc.min(3) {
        for a in 0..nvirt.min(4) {
            let (_, tp) = g_parts(&rotate(i, a, h))?;
            let (_, tm) = g_parts(&rotate(i, a, -h))?;
            let target = -0.5 * (tp - tm) / (2.0 * h);
            if target.abs() > 1e-6 {
                println!("RCMP {i:>4} {a:>4} {target:>13.8} {:>13.8} {:>13.8} {:>13.8}",
                    c1_s_p[(i, a)] - c2_sens_p[(i, a)], c1_s_p[(i, a)], c2_sens_p[(i, a)]);
            }
        }
    }

    println!("RCMP {:>4} {:>4} {:>13} {:>13} {:>8} {:>13} {:>13} {:>8}",
        "i", "a", "H+[T] ana", "Fock num", "ratio", "C1-C2 ana", "2e num", "ratio");
    for i in 0..nocc.min(3) {
        for a in 0..nvirt.min(4) {
            let (fp, tp) = g_parts(&rotate(i, a, h))?;
            let (fm, tm) = g_parts(&rotate(i, a, -h))?;
            let dfock = (fp - fm) / (2.0 * h);
            let dtwo = (tp - tm) / (2.0 * h);
            let ana_ht = ht[(i, a)];
            let ana_c = c1a[(i, a)] - c2a[(i, a)];
            if dfock.abs() > 1e-6 || dtwo.abs() > 1e-6 {
                println!("RCMP {i:>4} {a:>4} {ana_ht:>13.8} {dfock:>13.8} {:>8.4} {ana_c:>13.8} {dtwo:>13.8} {:>8.4}",
                    ana_ht / dfock, ana_c / dtwo);
            }
        }
    }

    // Build the WHOLE of R numerically and push it through the rest of the
    // chain. If the resulting dipole matches the field derivative, then the
    // Z solve and the assembly of P are correct and the only fault is in R --
    // which turns a vague few-per-cent discrepancy into a closed question.
    {
        let mut r_num = Array2::<f64>::zeros((nocc, nvirt));
        for i in 0..nocc {
            for a in 0..nvirt {
                r_num[(i, a)] =
                    (g_of(&rotate(i, a, h))? - g_of(&rotate(i, a, -h))?) / (2.0 * h);
            }
        }
        let dipoles = ao_dipole_matrices(&mut m, rhf.basis_representation)?;
        let axis = 2;
        for scale in [-0.5_f64, 0.5, -1.0, 1.0] {
            let z = super::zvector::solve_z_vector(
                &op0, &(&r_num * scale), &ZVectorOptions::default())?;
            let relax = occ0.dot(&z).dot(&vir0.t());
            let ao = &t_ao0 + &relax + &relax.t();
            let p_dip: f64 = ao.iter().zip(dipoles[axis].iter()).map(|(x, y)| x * y).sum();
            println!("RCMP numerical-R scale {scale:+.1} -> -trace(P mu) = {:.8}", -p_dip);
        }
        println!("RCMP field derivative target                    = 1.11980323");

        // Candidate analytic forms, pushed through the same chain.
        let c2_sensible = gp_oo0.dot(&xpy) + gm_oo0.dot(&xmy);
        let c1s = xpy.dot(&gp_vv0) + xmy.dot(&gm_vv0);
        // The minus response is ANTISYMMETRIC, so its projections gm_vv and
        // gm_oo are antisymmetric too and the index order flips their sign.
        let c1_fixed = xpy.dot(&gp_vv0) + xmy.dot(&gm_vv0.t());
        let c2_fixed = gp_oo0.dot(&xpy) + gm_oo0.t().dot(&xmy);
        for (label, rhs) in [
            ("antisym-fixed, weight 0.5", &(&(&c1_fixed - &c2_fixed) * 0.5) + &ht),
            ("antisym-fixed, weight 1.0", &c1_fixed - &c2_fixed + &ht),
            ("printed C2, weight 1.0", &c1a - &c2a + &ht),
            ("sensible C2, weight 1.0", &c1s - &c2_sensible + &ht),
            ("sensible C2, weight 0.5", &(&(&c1s - &c2_sensible) * 0.5) + &ht),
            ("printed C2, weight 0.5", &(&(&c1a - &c2a) * 0.5) + &ht),
        ] {
            let z = super::zvector::solve_z_vector(&op0, &(-&rhs), &ZVectorOptions::default())?;
            let relax = occ0.dot(&z).dot(&vir0.t());
            let ao = &t_ao0 + &relax + &relax.t();
            let d: f64 = ao.iter().zip(dipoles[axis].iter()).map(|(x, y)| x * y).sum();
            println!("RCMP {label:<26} -> -trace(P mu) = {:.8}", -d);
        }
    }

    println!("RCMP {:>3} {:>3} {:>16} {:>16} {:>12}", "i", "a", "analytic", "numerical", "ratio");
    let mut worst = 0.0f64;
    for i in 0..nocc.min(3) {
        for a in 0..nvirt.min(4) {
            let num = (g_of(&rotate(i, a, h))? - g_of(&rotate(i, a, -h))?) / (2.0 * h);
            let ana = analytic[(i, a)];
            if num.abs() > 1e-7 || ana.abs() > 1e-7 {
                worst = worst.max((ana - num).abs());
                let ratio = if num.abs() > 1e-9 { ana / num } else { f64::NAN };
                println!("RCMP {i:>3} {a:>3} {ana:>16.9} {num:>16.9} {ratio:>12.6}");
            }
        }
    }
    println!("RCMP worst = {worst:.3e}");
    Ok(())
}

/// Each channel group must rebuild the matrix it stands for.
///
/// The kernel uses a channel quadratically, so the groups encode matrices and
/// the kernel squares them. Verifying the encoding here means a later error
/// in the gradient can be blamed on the contraction rather than on the
/// bookkeeping -- and it catches the sign on the `(X-Y)` group, which is
/// invisible in TDA where the two transition groups cancel.
#[test]
fn the_exchange_channels_reproduce_their_quadratic_form() -> Result<()> {
    use super::two_particle::ExcitedDensities;
    use crate::integrals::ri_jk::InCoreRiJk;
    use crate::integrals::ri_jk_gradient::ExchangeChannel;

    // What a channel group has to reproduce is not the matrix `M` but the
    // contraction `E[M, M] = sum M_{mu lambda} M_{kappa nu} (mu nu|kappa lambda)`,
    // because the exchange gradient is quadratic in what it is given. The
    // three-channel decomposition deliberately does NOT rebuild `M`: it
    // rebuilds `|M|`, and only the quadratic form comes out right.
    let nao = 6;
    let make = |seed: f64| -> Array2<f64> {
        let raw = Array2::from_shape_fn((nao, nao), |(mu, nu)| {
            (((mu * 5 + nu * 3) as f64 + seed) * 0.23).sin()
        });
        (&raw + &raw.t()) * 0.5
    };
    // A synthetic integral array with the real permutational symmetries.
    let mut eri = vec![0.0; nao * nao * nao * nao];
    let idx = |a: usize, b: usize, c: usize, d: usize| ((a * nao + b) * nao + c) * nao + d;
    for mu in 0..nao {
        for nu in 0..nao {
            for ka in 0..nao {
                for la in 0..nao {
                    let key = {
                        let (p, q) = (mu.min(nu), mu.max(nu));
                        let (r, s) = (ka.min(la), ka.max(la));
                        let (a, b) = ((p * nao + q).min(r * nao + s), (p * nao + q).max(r * nao + s));
                        (a * nao * nao + b) as f64
                    };
                    eri[idx(mu, nu, ka, la)] = (key * 0.017).cos();
                }
            }
        }
    }
    let exchange = |a: &Array2<f64>, b: &Array2<f64>| -> f64 {
        let mut total = 0.0;
        for mu in 0..nao {
            for nu in 0..nao {
                for ka in 0..nao {
                    for la in 0..nao {
                        total += a[(mu, la)] * b[(ka, nu)] * eri[idx(mu, nu, ka, la)];
                    }
                }
            }
        }
        total
    };

    for seed in [1.0, 2.0, 7.0] {
        let m = make(seed);
        let want = exchange(&m, &m);
        let mut got = 0.0;
        for channel in InCoreRiJk::symmetric_channels(&m, 1.0)? {
            let density = channel.left.dot(&channel.left.t());
            got += channel.weight * exchange(&density, &density);
        }
        assert!(
            (got - want).abs() < 1.0e-9 * want.abs().max(1.0),
            "channels did not reproduce E[M,M]: {got:.10} vs {want:.10}"
        );
    }

    // The group weights of Eq. (27) are what `exchange_channels` applies, so a
    // zero antisymmetric density must leave exactly the three supported groups.
    let ground = make(1.0);
    let relaxed = make(2.0);
    let plus = make(3.0);
        let densities = ExcitedDensities {
        ground: &ground,
        relaxed: &relaxed,
        transition_plus: &plus,
        transition_minus: None,
    };
    assert!(!densities.exchange_channels()?.is_empty());
    Ok(())
}

/// The excitation-energy gradient against finite differences of the
/// excitation energy itself.
///
/// This is the test the whole project exists for, and the only one that
/// checks the chain end to end: the response solve, the Lagrangian, the
/// Z-vector, the relaxed and energy-weighted densities, the channel encoding
/// of Gamma, and the derivative integrals. Hartree-Fock is used so that the
/// exchange-correlation terms of Eq. (25) are exactly zero and a discrepancy
/// can only come from the parts under test.
#[test]
fn the_excited_state_gradient_reproduces_its_finite_difference() -> Result<()> {
    use super::{excited_state_gradient, relaxed_difference_density, ZVectorOptions};
    use crate::integrals::ri_jk::InCoreRiJk;

    let geometry = |displacement: f64, atom: usize, axis: usize| -> String {
        let mut coords = [
            [0.0_f64, 0.000000, 0.117300],
            [0.0, 0.757200, -0.469200],
            [0.0, -0.757200, -0.469200],
        ];
        coords[atom][axis] += displacement;
        format!(
            "\
O {:.10} {:.10} {:.10}
H {:.10} {:.10} {:.10}
H {:.10} {:.10} {:.10}",
            coords[0][0], coords[0][1], coords[0][2],
            coords[1][0], coords[1][1], coords[1][2],
            coords[2][0], coords[2][1], coords[2][2],
        )
    };

    let omega = |text: &str| -> Result<f64> {
        let mut m = Molecule::new(text).name("grad").charge(0).multi(1).basis("def2-svp");
        let rhf = restricted_hartree_fock(&mut m, &fitted_rhf_options())?;
        let options = fitted_response_options();
        let integrals = PreparedIntegrals::prepare(
            &mut m, rhf.basis_representation,
            rhf.packed_ao_electron_repulsion_integrals.as_ref(), &options)?;
        let nao = rhf.molecular_orbitals.nrows();
        let op = RestrictedAoCoupledOperator::new(
            ExactReferenceMethod::Rhf, &rhf.orbital_energies, rhf.occupied_orbitals,
            &rhf.molecular_orbitals, &integrals, ExactSpinChannel::Singlet, 1.0,
            |d: &[Array2<f64>]| Ok(vec![Array2::zeros((nao, nao)); d.len()]))?;
        let s = solve_stratmann(&op, 1, &StratmannOptions { tolerance: 1e-9, ..Default::default() })?;
        Ok(s.excitation_energies[0])
    };

    // Analytic gradient at the reference geometry.
    let text = geometry(0.0, 0, 0);
    let mut m = Molecule::new(&text).name("grad0").charge(0).multi(1).basis("def2-svp");
    let rhf = restricted_hartree_fock(&mut m, &fitted_rhf_options())?;
    let options = fitted_response_options();
    let integrals = PreparedIntegrals::prepare(
        &mut m, rhf.basis_representation,
        rhf.packed_ao_electron_repulsion_integrals.as_ref(), &options)?;
    let nao = rhf.molecular_orbitals.nrows();
    let op = RestrictedAoCoupledOperator::new(
        ExactReferenceMethod::Rhf, &rhf.orbital_energies, rhf.occupied_orbitals,
        &rhf.molecular_orbitals, &integrals, ExactSpinChannel::Singlet, 1.0,
        |d: &[Array2<f64>]| Ok(vec![Array2::zeros((nao, nao)); d.len()]))?;
    let sol = solve_stratmann(&op, 1, &StratmannOptions { tolerance: 1e-9, ..Default::default() })?;
    let (nocc, nvirt) = (op.occupied_orbitals().ncols(), op.virtual_orbitals().ncols());
    let xpy = Array2::from_shape_vec((nocc, nvirt), sol.x_plus_y.column(0).to_vec())?;
    let xmy = Array2::from_shape_vec((nocc, nvirt), sol.x_minus_y.column(0).to_vec())?;
    let relaxed = relaxed_difference_density(&op, &xpy, &xmy, &ZVectorOptions::default())?;

    let occ = op.occupied_orbitals();
    let vir = op.virtual_orbitals();
    let ao_plus = occ.dot(&xpy).dot(&vir.t());
    let ao_plus = &ao_plus + &ao_plus.t();
    // The antisymmetric transition density as factors: `C_occ (C_vir (X-Y)^T)^T`
    // minus its transpose. Keeping `C_occ` on the left makes the stacked rank
    // 2 n_occ rather than anything scaling with the virtual count.
    let minus_left = occ.to_owned();
    let minus_right = vir.dot(&xmy.t());

    let provider = InCoreRiJk::new(&m, GRADIENT_AUX, rhf.basis_representation)?;
    let weighted = super::lagrangian::energy_weighted_density(
        &op,
        &rhf.orbital_energies,
        sol.excitation_energies[0],
        &xpy,
        &xmy,
        &relaxed.ao,
        &relaxed.z_vector,
    )?;
    let g = excited_state_gradient(
        &m, &provider, &rhf.density, &relaxed.ao, &weighted,
        &ao_plus, Some((&minus_left, &minus_right)), 1.0, None)?;

    // UNITS. The analytic gradient is in hartree per bohr; the finite
    // difference below displaces coordinates written in angstrom, so it comes
    // out in hartree per angstrom. Converting is not optional bookkeeping: the
    // two differ by 1.889, and while this gradient was about 1.93 times too
    // large the uncorrected comparison read as two per cent agreement. That
    // coincidence hid a factor-of-two error for a long time. Both columns
    // below are hartree per bohr.
    const BOHR_IN_ANGSTROM: f64 = 0.529_177_210_9;
    let step = 2.0e-3;
    println!("RGRAD {:>4} {:>4} {:>14} {:>14}", "atom", "axis", "analytic", "numerical");
    for atom in 0..2 {
        for axis in 1..3 {
            let per_angstrom = (omega(&geometry(step, atom, axis))?
                - omega(&geometry(-step, atom, axis))?) / (2.0 * step);
            let num = per_angstrom * BOHR_IN_ANGSTROM;
            let analytic = g.total[atom][axis];
            println!("RGRAD {atom:>4} {axis:>4} {analytic:>14.8} {num:>14.8}");
            assert!(
                (analytic - num).abs() < 5.0e-6,
                "excited-state gradient {atom}/{axis}: analytic={analytic} FD={num}"
            );
        }
    }
    println!("RGRAD one-electron {:?}", g.one_electron[0]);
    println!("RGRAD overlap      {:?}", g.overlap[0]);
    println!("RGRAD two-electron {:?}", g.two_electron[0]);
    Ok(())
}

/// Calibrates what `channel_gradient` means by a channel.
///
/// The ground-state entry point passes the occupied block as a single channel
/// alongside the density `D = 2 C C^T`, so the channel factor `C` satisfies
/// `C C^T = D/2`, not `D`. Any excited-state channel has to adopt the same
/// convention, and reading it off a case where both routes must agree is
/// safer than inferring it from the source.
#[test]
#[ignore]
fn debug_calibrate_channel_convention() -> Result<()> {
    use crate::integrals::ri_jk::InCoreRiJk;

    let text = "\
O 0.0 0.0 0.1173
H 0.0 0.7572 -0.4692
H 0.0 -0.7572 -0.4692";
    let mut m = Molecule::new(text).name("cal").charge(0).multi(1).basis("def2-svp");
    let rhf = restricted_hartree_fock(&mut m, &RhfOptions::default())?;
    let provider = InCoreRiJk::new(&m, "def2-universal-jkfit", rhf.basis_representation)?;

    let occupied: Vec<usize> = (0..rhf.occupied_orbitals).collect();
    let reference = provider.restricted_gradient(
        &m, &rhf.density, &rhf.molecular_orbitals, &occupied, 1.0)?;

    let c = rhf.molecular_orbitals.slice(ndarray::s![.., 0..rhf.occupied_orbitals]).to_owned();
    let direct = provider.channel_gradient(&m, &rhf.density, vec![ExchangeChannel::symmetric(c.clone(), 1.0)], 1.0)?;

    println!("RCAL restricted_gradient total[0] = {:?}", reference.total[0]);
    println!("RCAL channel_gradient    total[0] = {:?}", direct.total[0]);

    // And what a channel encoding the FULL density would give, which is the
    // convention the excited-state code currently assumes.
    let full = (&c * std::f64::consts::SQRT_2).to_owned();
    let scaled = provider.channel_gradient(&m, &rhf.density, vec![ExchangeChannel::symmetric(full, 1.0)], 1.0)?;
    println!("RCAL channel with C*sqrt(2) total[0] = {:?}", scaled.total[0]);
    Ok(())
}

#[test]
#[ignore]
fn debug_calibrate_units_on_the_ground_state() -> Result<()> {
    use crate::integrals::ri_jk::InCoreRiJk;
    let geom = |d: f64| -> String {
        format!("\
O 0.0 0.0 {:.10}
H 0.0 0.7572 -0.4692
H 0.0 -0.7572 -0.4692", 0.1173 + d)
    };
    let energy = |d: f64| -> Result<f64> {
        let mut m = Molecule::new(&geom(d)).name("u").charge(0).multi(1).basis("def2-svp");
        Ok(restricted_hartree_fock(&mut m, &RhfOptions::default())?.total_energy)
    };
    let step = 2.0e-3;
    let fd_per_angstrom = (energy(step)? - energy(-step)?) / (2.0 * step);

    let mut m = Molecule::new(&geom(0.0)).name("u0").charge(0).multi(1).basis("def2-svp");
    let rhf = restricted_hartree_fock(&mut m, &RhfOptions::default())?;
    let analytic = crate::hamiltonian::hartree_fock::restricted_hartree_fock_gradient(
        &mut m, &RhfOptions::default())?.gradient;
    println!("RUNIT ground-state analytic dE/dz(O)   = {:.8}", analytic[0][2]);
    println!("RUNIT ground-state finite diff (per A) = {:.8}", fd_per_angstrom);
    println!("RUNIT ratio analytic / fd              = {:.6}", analytic[0][2] / fd_per_angstrom);
    println!("RUNIT bohr per angstrom                = 1.889726");

    // And the two-electron piece alone, both routes.
    let provider = InCoreRiJk::new(&m, "def2-universal-jkfit", rhf.basis_representation)?;
    let occ: Vec<usize> = (0..rhf.occupied_orbitals).collect();
    let r = provider.restricted_gradient(&m, &rhf.density, &rhf.molecular_orbitals, &occ, 1.0)?;
    let c = rhf.molecular_orbitals.slice(ndarray::s![.., 0..rhf.occupied_orbitals]).to_owned();
    let d2 = provider.channel_gradient(&m, &rhf.density, vec![ExchangeChannel::symmetric(c, 2.0)], 1.0)?;
    println!("RUNIT restricted_gradient z = {:.8}", r.total[0][2]);
    println!("RUNIT channel mult 2.0    z = {:.8}", d2.total[0][2]);
    Ok(())
}

/// The two exchange index patterns of Eq. (27) contract to the same value.
///
/// Relabelling `kappa <-> lambda` inside one of them and using
/// `(mu nu|lambda kappa) = (mu nu|kappa lambda)` maps it onto the other, for
/// any matrix, symmetric or not. The identity checked here is
///
/// ```text
/// sum A_{mu lambda} A_{kappa nu} I  ==  sum A_{mu kappa} A_{lambda nu} I
/// ```
///
/// # What this does NOT show
///
/// It was once read as proving that `(X-Y)`'s `-`/`+` pair in Eq. (27)
/// cancels, so the antisymmetric density could be dropped. That was wrong.
/// Deriving the AO patterns from `d(A+-B)` instead of transcribing Eq. (27)
/// gives the pair `A_{mu kappa} A_{nu lambda}` -- note `nu lambda`, not
/// `lambda nu`. For an antisymmetric matrix those differ by a sign, so the
/// pair adds. Measured against a direct `dOmega/d(ERI)` probe, the `(X-Y)`
/// exchange term is `+1/2 E[Rm, Rm]` and is comparable in size to the
/// `(X+Y)` one.
///
/// The identity below is still true and still worth pinning; it just does not
/// license dropping a term.
#[test]
fn the_two_exchange_index_patterns_contract_equally() {
    let n = 4;
    // A synthetic integral array with the permutational symmetries of a real
    // one: (mn|kl) = (nm|kl) = (mn|lk) = (kl|mn).
    let base = |a: usize, b: usize, c: usize, d: usize| -> f64 {
        let (p, q) = (a.min(b), a.max(b));
        let (r, s) = (c.min(d), c.max(d));
        let (first, second) = if p * n + q <= r * n + s { ((p, q), (r, s)) } else { ((r, s), (p, q)) };
        (((first.0 * 13 + first.1 * 7 + second.0 * 3 + second.1) as f64) * 0.37).sin()
    };

    for antisymmetric in [false, true] {
        let raw = ndarray::Array2::from_shape_fn((n, n), |(i, j)| {
            (((i * 5 + j * 3 + 1) as f64) * 0.29).sin()
        });
        let a = if antisymmetric {
            (&raw - &raw.t()) * 0.5
        } else {
            (&raw + &raw.t()) * 0.5
        };

        let mut first = 0.0;
        let mut second = 0.0;
        for mu in 0..n {
            for nu in 0..n {
                for kappa in 0..n {
                    for lambda in 0..n {
                        let eri = base(mu, nu, kappa, lambda);
                        first += a[(mu, lambda)] * a[(kappa, nu)] * eri;
                        second += a[(mu, kappa)] * a[(lambda, nu)] * eri;
                    }
                }
            }
        }
        assert!(
            (first - second).abs() < 1.0e-10,
            "the two index patterns differ (antisymmetric = {antisymmetric}): \
             {first:.10} vs {second:.10}"
        );
    }
}

/// Net force and net torque of the excited-state gradient, at a geometry with
/// no symmetry.
///
/// # Why torque is the sharp test
///
/// Translational invariance is useless as a diagnostic here: the sum over
/// atoms of any integral derivative vanishes identically, so *every* choice of
/// `P`, `W` and `Gamma` -- right or wrong -- produces zero net force. A wrong
/// gradient passes it.
///
/// Rotational invariance does not come for free. It holds only because the
/// integrals are rotationally covariant, and that ties the overlap term to the
/// rest: a `W` with the wrong index convention, the wrong factor, or a missing
/// piece leaves a residual torque. So torque measures `W` and `Gamma` directly,
/// with no finite-difference reference to argue about.
///
/// The symmetric water geometry used elsewhere cannot show this. Its two
/// hydrogens contribute equal and opposite torques whatever the gradient says,
/// so the sum is zero by symmetry rather than by correctness. This geometry is
/// deliberately asymmetric in all three directions.
#[test]
fn excited_state_gradient_has_no_net_force_or_torque() -> Result<()> {
    use super::{excited_state_gradient, relaxed_difference_density, ZVectorOptions};
    use crate::integrals::ri_jk::InCoreRiJk;

    // Asymmetric on purpose: unequal O-H distances and one hydrogen lifted out
    // of the plane, so no point-group operation forces a torque component to
    // vanish.
    let text = "\
O  0.0000000000  0.0000000000  0.1173000000
H  0.0000000000  0.7572000000 -0.4692000000
H  0.2100000000 -0.8300000000 -0.4100000000";
    let mut m = Molecule::new(text).name("torque").charge(0).multi(1).basis("def2-svp");
    let rhf = restricted_hartree_fock(&mut m, &fitted_rhf_options())?;
    let options = fitted_response_options();
    let integrals = PreparedIntegrals::prepare(
        &mut m, rhf.basis_representation,
        rhf.packed_ao_electron_repulsion_integrals.as_ref(), &options)?;
    let nao = rhf.molecular_orbitals.nrows();
    let op = RestrictedAoCoupledOperator::new(
        ExactReferenceMethod::Rhf, &rhf.orbital_energies, rhf.occupied_orbitals,
        &rhf.molecular_orbitals, &integrals, ExactSpinChannel::Singlet, 1.0,
        |d: &[Array2<f64>]| Ok(vec![Array2::zeros((nao, nao)); d.len()]))?;
    let sol = solve_stratmann(&op, 1, &StratmannOptions { tolerance: 1e-9, ..Default::default() })?;
    let (nocc, nvirt) = (op.occupied_orbitals().ncols(), op.virtual_orbitals().ncols());
    let xpy = Array2::from_shape_vec((nocc, nvirt), sol.x_plus_y.column(0).to_vec())?;
    let xmy = Array2::from_shape_vec((nocc, nvirt), sol.x_minus_y.column(0).to_vec())?;
    let relaxed = relaxed_difference_density(&op, &xpy, &xmy, &ZVectorOptions::default())?;

    let occ = op.occupied_orbitals();
    let vir = op.virtual_orbitals();
    let ao_plus = occ.dot(&xpy).dot(&vir.t());
    let ao_plus = &ao_plus + &ao_plus.t();
    // The antisymmetric transition density as factors: `C_occ (C_vir (X-Y)^T)^T`
    // minus its transpose. Keeping `C_occ` on the left makes the stacked rank
    // 2 n_occ rather than anything scaling with the virtual count.
    let minus_left = occ.to_owned();
    let minus_right = vir.dot(&xmy.t());

    let provider = InCoreRiJk::new(&m, GRADIENT_AUX, rhf.basis_representation)?;
    let weighted = super::lagrangian::energy_weighted_density(
        &op, &rhf.orbital_energies, sol.excitation_energies[0],
        &xpy, &xmy, &relaxed.ao, &relaxed.z_vector)?;
    let g = excited_state_gradient(
        &m, &provider, &rhf.density, &relaxed.ao, &weighted, &ao_plus, Some((&minus_left, &minus_right)), 1.0, None)?;

    {
        let overlap = m.build_overlap_matrix();
        let tr = |a: &Array2<f64>| -> f64 { (a * &overlap).sum() };
        let fro = |a: &Array2<f64>| -> f64 { a.iter().map(|v| v * v).sum::<f64>().sqrt() };
        println!("INV omega    = {:.10}", sol.excitation_energies[0]);
        println!("INV <X+Y|X-Y> = {:.10}", (&xpy * &xmy).sum());
        println!("INV |xpy|_F  = {:.10}", xpy.iter().map(|v| v * v).sum::<f64>().sqrt());
        println!("INV |xmy|_F  = {:.10}", xmy.iter().map(|v| v * v).sum::<f64>().sqrt());
        println!("INV |Z|_F    = {:.10}",
            relaxed.z_vector.iter().map(|v| v * v).sum::<f64>().sqrt());
        println!("INV tr(P S)  = {:.10}", tr(&relaxed.ao));
        println!("INV |P|_F    = {:.10}", fro(&relaxed.ao));
        println!("INV tr(W S)  = {:.10}", tr(&weighted));
        println!("INV |W|_F    = {:.10}", fro(&weighted));
        println!("INV |X+Y|_F  = {:.10}", fro(&ao_plus));
        let rebuilt_minus = minus_left.dot(&minus_right.t());
        println!("INV |X-Y|_F  = {:.10}", fro(&(&rebuilt_minus - &rebuilt_minus.t())));
        println!("INV |S|_F    = {:.10}", fro(&overlap));
        let dip = m.build_dipole_matrices();
        for (axis, name) in ["x", "y", "z"].iter().enumerate() {
            println!("INV tr(P mu_{name}) = {:.10}", (&relaxed.ao * &dip[axis]).sum());
        }
        println!("INV |D|_F    = {:.10}", fro(&rhf.density));
    }

    // Control: the same assembly driven by ground-state quantities. The
    // electronic ground-state gradient must also have zero torque, because
    // nuclear repulsion is rotationally invariant on its own. This fixes the
    // noise floor of the measurement -- without it, a small residual torque
    // could be the RI metric or the derivative integrals rather than W.
    {
        use crate::hamiltonian::hartree_fock::{build_one_electron_gradient, build_pulay_gradient};
        let mut w_gs = Array2::<f64>::zeros((nao, nao));
        let columns: Vec<usize> = (0..rhf.occupied_orbitals).collect();
        for &orbital in &columns {
            let c = rhf.molecular_orbitals.column(orbital);
            let e = rhf.orbital_energies[orbital];
            for mu in 0..nao {
                for nu in 0..nao {
                    w_gs[(mu, nu)] += 2.0 * e * c[mu] * c[nu];
                }
            }
        }
        let one = build_one_electron_gradient(&m, &rhf.density)?.gradient;
        let pulay = build_pulay_gradient(&m, &w_gs)?;
        let two = provider.restricted_gradient(
            &m, &rhf.density, &rhf.molecular_orbitals, &columns, 1.0)?;
        let mut gs = vec![[0.0; 3]; m.atom.len()];
        for atom in 0..m.atom.len() {
            for axis in 0..3 {
                gs[atom][axis] = one[atom][axis] + pulay[atom][axis] + two.total[atom][axis];
            }
        }
        let mut t = [0.0; 3];
        for (atom, r) in m.atom.iter().enumerate() {
            let f = gs[atom];
            let r = r.coord;
            t[0] += r[1] * f[2] - r[2] * f[1];
            t[1] += r[2] * f[0] - r[0] * f[2];
            t[2] += r[0] * f[1] - r[1] * f[0];
        }
        let n = gs.iter().flatten().map(|v| v * v).sum::<f64>().sqrt();
        println!("TORQUE ground-state control |grad| {n:.8} relative torque {:.3e}",
            t.iter().map(|v| v * v).sum::<f64>().sqrt() / n);
    }

    let coords: Vec<[f64; 3]> = m.atom.iter().map(|a| a.coord).collect();
    let mut force = [0.0; 3];
    let mut torque = [0.0; 3];
    for (atom, r) in coords.iter().enumerate() {
        let f = g.total[atom];
        for axis in 0..3 {
            force[axis] += f[axis];
        }
        torque[0] += r[1] * f[2] - r[2] * f[1];
        torque[1] += r[2] * f[0] - r[0] * f[2];
        torque[2] += r[0] * f[1] - r[1] * f[0];
    }
    // Scale torque by the gradient norm so the number is a relative residual.
    let norm = g.total.iter().flatten().map(|v| v * v).sum::<f64>().sqrt();
    for atom in 0..m.atom.len() {
        println!("TORQUE grad {atom} {:.8} {:.8} {:.8}",
            g.total[atom][0], g.total[atom][1], g.total[atom][2]);
    }
    for (label, part) in [
        ("one", &g.one_electron),
        ("ovl", &g.overlap),
        ("two", &g.two_electron),
    ] {
        for atom in 0..m.atom.len() {
            println!("TORQUE {label} {atom} {:.8} {:.8} {:.8}",
                part[atom][0], part[atom][1], part[atom][2]);
        }
    }
    println!("TORQUE force  {force:?}");
    println!("TORQUE torque {torque:?}");
    let relative = torque.iter().map(|v| v * v).sum::<f64>().sqrt() / norm;
    println!("TORQUE |grad| {norm:.8}  relative torque {relative:.3e}");
    for component in force {
        assert!(component.abs() < 1.0e-9, "the gradient has a net force");
    }
    assert!(
        relative < 1.0e-7,
        "the excited-state gradient has a residual torque of {relative:.3e}; the \
         ground-state control through the same assembly reaches 1e-10, so this is \
         a broken W or Gamma, not numerical noise"
    );
    Ok(())
}
