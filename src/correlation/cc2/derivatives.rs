//! Native analytical CC2 and ADC(2) gradients and Hessians on a stationary RHF reference.
//!
//! Ground-state Lagrangian and RI gradients follow C. Hättig, JCP 118,
//! 7751 (2003), DOI 10.1063/1.1564061. For the excited state see A. Köhn
//! and C. Hättig, JCP 119, 5021 (2003), DOI 10.1063/1.1597635.
//! For the stationary second derivative see D. P. Tew, C. Hättig and
//! N. K. Graf, PCCP 21, 14063 (2019), DOI 10.1039/C8CP06952B and its ESI.
//! Here the contractions are differentiated after algebraic elimination
//! of the double amplitudes, including their dependence on the excitation.
//! Section 2.2 and Eq. (20) prescribe the symmetric ADC(2) specialization.
//!
//! Both theories include orbital relaxation, motion of the frozen core
//! and the derivatives of the doubles denominators. Only CC2 needs T1
//! and independent left and right excitation vectors. The RI variant
//! differentiates both the three-centre integrals and the two-centre
//! Coulomb metric. The three extra field columns yield analytical IR
//! derivatives for the *same* stationary surface as the Hessian.
use super::{
    driver::{self, Solution},
    fit::Fitted,
    response::Stationary,
    types::{Cc2Options, Cc2Result, Theory},
};
use crate::correlation::mp2::derivatives::canonical::subspace::{self, Interaction};
use crate::hamiltonian::hartree_fock::{
    hessian::Reference, RhfBasisRepresentation, RhfOptions, RhfResult,
};
use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::molecule::Molecule;
use crate::numeric::memory::{packed_eri_bytes, MemoryBudget};
use anyhow::{ensure, Context, Result};
use ndarray::{s, Array2};

/// Total derivative dE/dR in Eh/bohr, including the RHF contribution.
/// The relaxed density (spin summed, AO order) also gives the permanent
/// dipole of this surface. Both stationarity residuals refer to full
/// equations, including any frozen-core orbital multipliers.
#[derive(Clone, Debug)]
pub struct Cc2Gradient {
    pub energy: Cc2Result,
    pub gradient: Vec<[f64; 3]>,
    pub relaxed_density: Array2<f64>,
    pub z_residual: f64,
    pub adjoint_residual: f64,
}

/// Cartesian total-energy Hessian in Eh/bohr^2 and total dipole
/// derivatives d mu_i / d R_X in atomic units, row order X=(atom,axis).
/// Translation residuals are reported before any vibrational projection.
#[derive(Clone, Debug)]
pub struct Cc2Hessian {
    pub gradient: Cc2Gradient,
    pub hessian: Array2<f64>,
    pub dipole_derivatives: Array2<f64>,
    pub cphf_residual: f64,
    pub tangent_residual: f64,
    pub translation_residual: f64,
    pub maximum_asymmetry: f64,
}

/// Budget the plan and its adjoint, one tangent and reverse product,
/// orbital intermediates and retained active input directions. The HF
/// kernel charges owned integral storage and direct-worker buffers on
/// top of this. Use wide counters before reducing to a platform size.
fn storage(
    mol: &Molecule,
    hf: &Reference,
    o: &RhfOptions,
    sol: &Solution,
    q: usize,
) -> Result<usize> {
    let budget = MemoryBudget::from_megabytes(o.max_memory_mb)?;
    let s = sol.model.space;
    let n = hf.nao() as u128;
    let c = if o.basis_representation == RhfBasisRepresentation::Spherical {
        MolecularSphericalBasis::new(mol).cartesian_count() as u128
    } else {
        n
    };
    let p = c * (c + 1) / 2;
    let m = s.n() as u128;
    let k = s.k as u128;
    let d = q as u128;
    let aux = if let Some(fit) = &sol.fit {
        let hist = if fit.metric.rank() == fit.metric.dimension() {
            2 * d * k * k
        } else {
            2 * d * m * m * k + d * k * k
        };
        hist + (15 * n * n + 10 * p) * k + 16 * k * k
    } else {
        14 * p * p + if q > 0 { 3 * c * c * p } else { 0 }
    };
    let panels = sol.model.plan.elements() as u128;
    let inputs = d * (if sol.fit.is_some() { 2 } else { 1 }) * m * m * k;
    let name = sol.model.theory.name();
    let unknowns = (usize::from(sol.model.cluster.is_some()) * s.m()
        + usize::from(sol.result.state.is_some()) * (s.m() + 1)) as u128;
    let total =
        5 * panels + inputs + aux + 8 * unknowns * unknowns + n * n * (64 + 20 * d) + 8 * d * d;
    let packed = if hf.packed.is_some() {
        packed_eri_bytes(hf.nao()).context("packed integral byte overflow")?
    } else {
        0
    };
    let live = total * 8 + packed as u128 + hf.retained_bytes as u128;
    ensure!(live<budget.max_bytes() as u128,
   "{name} analytical derivative workspace requires approximately {:.1} MiB, exceeding max_memory_mb={}. Reduce the orbital space or use RI-{name}.",live as f64/1048576.,o.max_memory_mb);
    Ok(live as usize)
}

/// Assemble a single state from one energy solve and its adjoint.
/// ADC(2) uses its analytic left vector, while CC2 solves for it.
/// The optional extended curvature is accumulated in the traversal of
/// first-order RHF displacements, with the adjoint held fixed throughout.
fn derivatives(
    mol: &mut Molecule,
    hf: &RhfResult,
    o: &RhfOptions,
    opt: &Cc2Options,
    theory: Theory,
    hessian: bool,
) -> Result<(Cc2Gradient, Array2<f64>, f64, f64)> {
    let name = theory.name();
    ensure!(
        mol.method.elec_field == [0.; 3]
            && mol.method.coulomb_embedding.is_none()
            && mol.method.polarizable_continuum.is_none(),
        "analytical {name} derivatives require a field-free isolated molecule"
    );
    let mut o = o.clone();
    o.max_memory_mb = o.max_memory_mb.min(opt.max_memory_mb);
    let reference = Reference::restricted(mol, hf, &o)?;
    let mut sol = driver::solve(mol, hf, &o, opt, &reference, theory)?;
    let q = if hessian { 3 * mol.atom.len() + 3 } else { 0 };
    let resident = storage(mol, &reference, &o, &sol, q)?;
    let mut stationary = Stationary::new(&mut sol.model, &sol.result, opt, q)?;
    let weights = stationary.weights(&sol.model, sol.fit.is_some());
    let f = opt.frozen_occupied_orbitals;
    let map = driver::pairs(f, reference.nao());
    let mut fit;
    let interaction = if let Some(data) = &sol.fit {
        fit = Fitted::new(
            &reference,
            data,
            &map,
            &weights.left,
            weights.right.as_ref().unwrap(),
            q,
        )?;
        Interaction::Fitted(&mut fit)
    } else {
        Interaction::Conventional(&map, &weights.left)
    };
    let (out, relaxed_density) = subspace::assemble(
        mol,
        &reference,
        &o,
        &hf.orbital_energies,
        f,
        weights.fock,
        interaction,
        resident,
        hessian,
        |df, da, db, h| stationary.direction(&sol.model, df, da, db, h),
    )?;
    ensure!(
        out.gradient
            .iter()
            .flatten()
            .chain(out.matrix.iter())
            .all(|v| v.is_finite()),
        "non-finite analytical {name} derivative"
    );
    let g = Cc2Gradient {
        energy: sol.result,
        gradient: out.gradient,
        relaxed_density,
        z_residual: out.z_residual,
        adjoint_residual: stationary.adjoint_residual,
    };
    Ok((
        g,
        out.matrix,
        out.cphf_residual,
        stationary.tangent_residual,
    ))
}

/// Analytical gradient of the chosen total CC2 energy. No nuclear
/// displacements, trial fields or second-derivative integrals are used.
pub fn closed_shell_cc2_gradient(
    mol: &mut Molecule,
    hf: &RhfResult,
    o: &RhfOptions,
    opt: &Cc2Options,
) -> Result<Cc2Gradient> {
    gradient(mol, hf, o, opt, Theory::Cc2)
}

/// Analytical first derivative with the selected second-order recording.
pub(in crate::correlation) fn gradient(
    mol: &mut Molecule,
    hf: &RhfResult,
    o: &RhfOptions,
    opt: &Cc2Options,
    theory: Theory,
) -> Result<Cc2Gradient> {
    Ok(derivatives(mol, hf, o, opt, theory, false)?.0)
}

/// Analytical Hessian of a ground or isolated excited RHF-CC2 surface.
/// Use the same frozen partition and correlation fit as the energy.
/// A sign reversal on the mixed nuclear/field block gives d(mu)/dR.
pub fn closed_shell_cc2_hessian(
    mol: &mut Molecule,
    hf: &RhfResult,
    o: &RhfOptions,
    opt: &Cc2Options,
) -> Result<Cc2Hessian> {
    hessian(mol, hf, o, opt, Theory::Cc2)
}

/// Assemble the nuclear Hessian and the negative nuclear/field block
/// for the selected recording. Preserve unprojected sum-rule diagnostics.
pub(in crate::correlation) fn hessian(
    mol: &mut Molecule,
    hf: &RhfResult,
    o: &RhfOptions,
    opt: &Cc2Options,
    theory: Theory,
) -> Result<Cc2Hessian> {
    let (gradient, h, cphf_residual, tangent_residual) =
        derivatives(mol, hf, o, opt, theory, true)?;
    let n = 3 * mol.atom.len();
    let maximum_asymmetry = (&h - &h.t()).iter().map(|x| x.abs()).fold(0., f64::max);
    ensure!(
        maximum_asymmetry < 1e-7,
        "inconsistent analytical {} Hessian symmetry ({maximum_asymmetry:.3e})",
        theory.name()
    );
    let h = (&h + &h.t()) * 0.5;
    let hessian = h.slice(s![..n, ..n]).to_owned();
    let dipole_derivatives = -h.slice(s![..n, n..]).to_owned();
    let mut translation_residual = 0.0_f64;
    for row in hessian.rows() {
        for a in 0..3 {
            translation_residual =
                translation_residual.max(row.iter().skip(a).step_by(3).sum::<f64>().abs());
        }
    }
    Ok(Cc2Hessian {
        gradient,
        hessian,
        dipole_derivatives,
        cphf_residual,
        tangent_residual,
        translation_residual,
        maximum_asymmetry,
    })
}
