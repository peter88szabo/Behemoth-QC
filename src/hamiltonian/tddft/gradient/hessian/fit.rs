//! TDDFT state and reference fitting domains. The signed AO and
//! inverse-metric contractions are shared with post-SCF response.
use super::super::derivative_integrals::Part;
use super::*;
use crate::hamiltonian::hartree_fock::{
    hessian::rijk::{DensityWeight, Domain},
    RhfBasisRepresentation,
};
use crate::integrals::{
    hessian::excited_integrals::{self, StateIntegrals},
    range_separated::CoulombKernel,
    ri_jk::InCoreRiJk,
};

/// Differentiate the same full-range fit as the parent TDDFT solver.
/// The gradient has already been assembled separately on this path.
fn fitted<const S: usize>(
    mol: &Molecule,
    d: [[&Mat; 4]; S],
    part: Part,
    ax: f64,
    ri: &InCoreRiJk,
    available: usize,
) -> Result<StateIntegrals<S>> {
    ri.validate_gradient_metric()?;
    let domain = Domain {
        aux: &ri.auxiliary_basis,
        rows: ri.three_center.pair_matrix(),
        kernel: CoulombKernel::Full,
        metric: &ri.metric,
        mask: ri.pair_mask.as_ref(),
    };
    let nc = 3 * mol.atom.len();
    let mut h = Mat::zeros((nc, nc));
    let first = DensityWeight::new(
        d,
        part != Part::Transition,
        part != Part::Reference,
        ax,
        true,
    )
    .fitted(
        mol,
        domain,
        available,
        &mut vec![[0.; 3]; mol.atom.len()],
        &mut h,
    )?;
    Ok(StateIntegrals { h, first })
}

/// If the fitting domains differ, evaluate D,P and Q,R separately.
/// An exact reference uses the same shell-quartet jet as a fully exact
/// run, with zero transition densities to exclude that part explicitly.
pub(super) fn contract<const S: usize>(
    mol: &Molecule,
    rep: RhfBasisRepresentation,
    op: &Operators<'_>,
    d: [[&Mat; 4]; S],
    kernel: CoulombKernel,
    budget: MemoryBudget,
    resident: usize,
) -> Result<StateIntegrals<S>> {
    let available = budget.remaining_after(resident);
    let PreparedIntegrals::Fitted(ri) = op.eri else {
        return excited_integrals::contract(mol, rep, d, kernel, budget, resident);
    };
    let Some(scf) = op.scf else {
        return fitted(mol, d, Part::Both, op.ax, ri, available);
    };
    let mut reference = match scf {
        PreparedIntegrals::Fitted(provider) => {
            fitted(mol, d, Part::Reference, op.ax, provider, available)?
        }
        PreparedIntegrals::Exact(_) => {
            let zero = Mat::zeros(d[0][0].dim());
            excited_integrals::contract(
                mol,
                rep,
                d.map(|[a, p, _, _]| [a, p, &zero, &zero]),
                kernel,
                budget,
                resident,
            )?
        }
        PreparedIntegrals::Separated { .. } => {
            anyhow::bail!("inconsistent separated exchange and RI response")
        }
    };
    let tr = fitted(mol, d, Part::Transition, op.ax, ri, available)?;
    reference.h += &tr.h;
    for ([_, _, q, r], [_, _, t, u]) in reference.first.iter_mut().zip(tr.first) {
        *q = t;
        *r = u;
    }
    Ok(reference)
}
