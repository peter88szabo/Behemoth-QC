//! Analytical EOM-EE-CCSD gradients. The electronic stationary densities
//! are defined in response.rs. The common correlated orbital Lagrangian
//! accounts for RHF, overlap, integral and frozen-core derivatives.
use super::{
    driver,
    equations::Model,
    response::Stationary,
    spin::Space,
    types::{EomOptions, EomResult},
};
use crate::correlation::cc2::fit::Fitted;
use crate::correlation::mp2::derivatives::canonical::subspace::{self, Interaction};
use crate::hamiltonian::hartree_fock::{
    hessian::Reference, RhfBasisRepresentation, RhfOptions, RhfResult,
};
use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::molecule::Molecule;
use crate::numeric::memory::{packed_eri_bytes, MemoryBudget};
use anyhow::{ensure, Context, Result};
use ndarray::Array2;

/// Total derivative dE/dR in Eh/bohr, including the RHF contribution.
/// The relaxed density (spin summed, AO order) also gives the permanent
/// dipole of this surface. Both stationarity residuals refer to full
/// equations, including any frozen-core orbital multipliers.
#[derive(Clone, Debug)]
pub struct EomGradient {
    pub energy: EomResult,
    pub gradient: Vec<[f64; 3]>,
    pub relaxed_density: Array2<f64>,
    pub z_residual: f64,
    pub adjoint_residual: f64,
}

/// Budget the electronic gradient, its adjoint and orbital intermediates.
/// Include any four-centre integrals retained by the RHF reference.
pub(super) fn storage(
    mol: &Molecule,
    hf: &Reference,
    o: &RhfOptions,
    s: Space,
    model: &Model,
) -> Result<usize> {
    let budget = MemoryBudget::from_megabytes(o.max_memory_mb)?;
    let n = hf.nao() as u128;
    let c = if o.basis_representation == RhfBasisRepresentation::Spherical {
        MolecularSphericalBasis::new(mol).cartesian_count() as u128
    } else {
        n
    };
    let total = workspace(s, model, n, c);
    let packed = if hf.packed.is_some() {
        packed_eri_bytes(hf.nao()).context("EOM-CCSD packed integral byte overflow")?
    } else {
        0
    };
    let live = total * 8 + packed as u128 + hf.retained_bytes as u128;
    ensure!(
        live < budget.max_bytes() as u128,
        "EOM-CCSD analytical derivative workspace requires approximately {:.1} MiB, \
         exceeding max_memory_mb={}. Reduce the orbital space.",
        live as f64 / 1048576.,
        o.max_memory_mb
    );
    Ok(live as usize)
}

/// Additional f64 elements for a gradient. n counts orbital functions,
/// c the Cartesian components before any spherical transformation.
pub(super) fn workspace(s: Space, model: &Model, n: u128, c: u128) -> u128 {
    let p = c * (c + 1) / 2;
    let m = (s.o + s.v) as u128;
    let unknowns = s.len().max(
        super::spin::Space {
            spin: super::EomSpin::Singlet,
            ..s
        }
        .len(),
    ) as u128;
    let orbital = if let Some(fit) = model.inputs.fit {
        let k = fit.k as u128;
        (15 * n * n + 10 * p) * k
            + 16 * k * k
            + crate::correlation::cc2::plan::RiLadder::scratch(s.v)
    } else {
        14 * p * p
    };
    let electronic = if let Some(schedule) = &model.schedule {
        schedule.gradient(model, s)
    } else {
        4 * model.elements as u128 + m.pow(4) + 8 * unknowns
    };
    let work = electronic + 90 * unknowns + orbital + 64 * n * n;
    if model.schedule.is_some() {
        super::workspace::with_headroom(work)
    } else {
        work
    }
}

/// Analytical derivative of the selected total energy in Eh/bohr on an
/// isolated closed-shell reference. The relaxed density includes the
/// frozen-core orbital response and supplies the permanent dipole.
pub fn closed_shell_eom_ccsd_gradient(
    mol: &mut Molecule,
    hf: &RhfResult,
    o: &RhfOptions,
    opt: &EomOptions,
) -> Result<EomGradient> {
    ensure!(
        mol.method.elec_field == [0.; 3]
            && mol.method.coulomb_embedding.is_none()
            && mol.method.polarizable_continuum.is_none(),
        "analytical EOM-CCSD derivatives require a field-free isolated molecule"
    );
    ensure!(
        !opt.perturbative_triples || opt.state.is_some(),
        "select a specific excited state for an EOM-CCSD* gradient"
    );
    let mut o = o.clone();
    o.max_memory_mb = o.max_memory_mb.min(opt.max_memory_mb);
    let reference = Reference::restricted(mol, hf, &o)?;
    let mut sol = driver::solve(mol, hf, &o, opt, &reference, true)?;
    let resident = sol.derivative_bytes;
    let stationary = Stationary::new(&mut sol, opt)?;
    let adjoint_residual = stationary.adjoint_residual;
    let (fock, eri, right) = stationary.weights(&mut sol);
    let f = opt.frozen_occupied_orbitals;
    let map = crate::correlation::cc2::driver::pairs(f, reference.nao());
    let mut fitted;
    let interaction = if let Some(data) = &sol.fit {
        // Both primitive adjoints feed the same differentiable metric
        // solve as RI-CC2. This includes orbital motion of the frozen core.
        fitted = Fitted::new(
            &reference,
            data,
            &map,
            &eri,
            right
                .as_ref()
                .context("missing RI-EOM-CCSD metric adjoint")?,
            0,
        )?;
        Interaction::Fitted(&mut fitted)
    } else {
        Interaction::Conventional(&map, &eri)
    };
    let (out, relaxed_density) = subspace::assemble(
        mol,
        &reference,
        &o,
        &hf.orbital_energies,
        f,
        fock,
        interaction,
        resident,
        false,
        |_, _, _, _| unreachable!("gradient assembly has no curvature callback"),
    )?;
    ensure!(
        out.gradient.iter().flatten().all(|v| v.is_finite()),
        "non-finite analytical EOM-CCSD derivative"
    );
    Ok(EomGradient {
        energy: sol.result,
        gradient: out.gradient,
        relaxed_density,
        z_residual: out.z_residual,
        adjoint_residual,
    })
}

/// Cartesian Hessian (Eₕ/bohr²) of the selected total energy from central
/// differences of analytical EOM-CCSD gradients. Use 0.005 bohr to match
/// the default dense input-file calculation. Both conventional and RI
/// correlation use the same gradient and root selection as a single point.
///
/// The input molecule is left unchanged. RHF is solved at each geometry,
/// so no central four-centre tensor needs to stay resident during the 6N
/// displaced jobs. An excited state is first identified at the centre,
/// using the supplied root tracker or a new one if none was provided.
/// A failed SCF, root match or derivative stops the whole calculation.
pub fn closed_shell_eom_ccsd_fd_hessian(
    mol: &Molecule,
    o: &RhfOptions,
    opt: &EomOptions,
    step_bohr: f64,
) -> Result<Array2<f64>> {
    use crate::hamiltonian::tddft::root_following::RootFollowing;
    use crate::normalmode::fd_hessian::numerical_hessian_from_gradients;

    ensure!(
        step_bohr.is_finite() && step_bohr > 0.0,
        "EOM-CCSD Hessian step must be finite and positive"
    );
    ensure!(
        !mol.xyz.is_empty()
            && mol.xyz.len() == mol.atom.len()
            && mol.xyz.iter().flatten().all(|x| x.is_finite()),
        "invalid molecular coordinates for a finite-difference EOM-CCSD Hessian"
    );
    let reference = |m: &mut Molecule| -> Result<RhfResult> {
        let r = m.hartree_fock_closed_shell(o)?;
        ensure!(r.converged, "the EOM-CCSD reference did not converge");
        Ok(r)
    };
    let mut surface = opt.clone();
    if surface.state.is_some() {
        surface
            .root_following
            .get_or_insert_with(RootFollowing::shared);
        let mut center = mol.clone();
        let rhf = reference(&mut center)?;
        super::closed_shell_eom_ccsd(&center, &rhf, o, &surface)?;
    }
    let xyz: Vec<_> = mol.xyz.iter().flatten().copied().collect();
    numerical_hessian_from_gradients(&xyz, step_bohr, u8::from(opt.verbosity > 0), |q| {
        let mut m = mol.clone();
        for ((atom, xyz), v) in m.atom.iter_mut().zip(&mut m.xyz).zip(q.chunks_exact(3)) {
            *xyz = [v[0], v[1], v[2]];
            atom.coord = *xyz;
        }
        let rhf = reference(&mut m)?;
        let g = closed_shell_eom_ccsd_gradient(&mut m, &rhf, o, &surface)?;
        Ok(g.gradient.into_iter().flatten().collect())
    })
}
