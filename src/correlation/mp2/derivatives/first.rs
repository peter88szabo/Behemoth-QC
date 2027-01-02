//! First derivatives of a stationary PT2 energy, including double hybrids.
//!
//! Only the orbital Z vector, the fixed-density derivative and the
//! relaxed one-particle matrices are needed. Neither a history of pair
//! perturbations nor a simultaneous set of products, potentials and
//! product adjoints enters this calculation. See the amplitude functional
//! in amplitudes.rs and the RI metric derivative in fit.rs.

mod panels;
mod transform;

use super::{
    amplitudes::Doubles,
    fit::Fit,
    gradient::{contract_relaxed, Cumulant, RangeGradient},
    orbitals, relaxed_totals, Mat, Model, Pt2Energy, Pt2Gradient, Reference,
    RhfBasisRepresentation, RhfOptions, Spin, Workspace,
};
use crate::hamiltonian::hartree_fock::{
    build_nuclear_repulsion_gradient, conventional_eris_after_rijk, HartreeFockTwoElectronMode,
};
use crate::integrals::{
    molecular_spherical_basis::MolecularSphericalBasis, ri_auxiliary_basis::RiAuxiliaryBasis,
    ri_three_center_gradient::contract_ri_coulomb_derivatives,
};
use crate::molecule::Molecule;
use crate::numeric::memory::{packed_eri_bytes, MemoryBudget};
use anyhow::{ensure, Context, Result};
pub(super) use transform::Transform;

/// Bytes retained in the determinant, SCF grid and relaxed orbital arrays.
/// A borrowed packed tensor belongs here exactly once. An integral tensor
/// built by the response kernel is instead charged by Kernel::new.
fn retained(r: &Reference) -> Result<u128> {
    let n = r.nao() as u128;
    let borrowed = if r.packed.is_some() {
        packed_eri_bytes(r.nao()).context("PT2 integral size overflow")? as u128
    } else {
        0
    };
    Ok(r.retained_bytes as u128 + borrowed + 8 * 48 * r.spins.len() as u128 * n * n)
}

/// Maximum simultaneous first-derivative work in doubles. p counts
/// unordered AO pairs, m active transitions and a auxiliary functions.
/// The exact forward transformation holds one p*m potential. The later
/// reverse transformation holds one p*m density and the unique pair
/// triangle. A newly built bare tensor on RI-JK is dropped after the
/// forward transformation. RI never allocates either four-index AO array.
fn work_size(p: u128, m: u128, a: Option<u128>, spins: &[Spin]) -> u128 {
    if m == 0 {
        return 0;
    }
    match a {
        // The fitted pair Lagrangian streams columns. The eight m*a
        // blocks include the projected rows and both adjoints in the
        // spectral branch. Worker-sized MO traces fit in worker below.
        Some(a) => 4 * p * a + 18 * a * a + 8 * m * a + panels::scratch(spins),
        None => p * m + (p * (p + 1) / 2).max(4 * m * m),
    }
}

/// Check the total memory budget in bytes. Use the actual AO representation
/// for stored matrices and the Cartesian size only for shell work buffers.
/// Independent RI-JK fit factors and CPHF workspace are charged later.
pub(super) fn storage(
    mol: &Molecule,
    r: &Reference,
    spins: &[Spin],
    o: &RhfOptions,
    budget: MemoryBudget,
    aux: Option<&RiAuxiliaryBasis>,
) -> Result<usize> {
    let n = r.nao() as u128;
    let c = if o.basis_representation == RhfBasisRepresentation::Spherical {
        MolecularSphericalBasis::new(mol).cartesian_count() as u128
    } else {
        n
    };
    let p = n * (n + 1) / 2;
    let m = spins.iter().map(Spin::len).sum::<usize>() as u128;
    let a = aux.map(|a| a.number_of_functions() as u128);
    let worker = 16 * rayon::current_num_threads() as u128 * c * c;
    let live = retained(r)? + 8 * (worker + work_size(p, m, a, spins));
    // With conventional JK, the kernel owns any missing bare tensor
    // through the response solve. With fitted JK, it owns no bare tensor.
    let peak = live
        + if r.packed.is_none()
            && a.is_none()
            && m > 0
            && matches!(o.two_electron_mode, HartreeFockTwoElectronMode::Exact)
        {
            packed_eri_bytes(r.nao()).context("PT2 integral size overflow")? as u128
        } else {
            0
        };
    ensure!(
        peak < budget.max_bytes() as u128,
        "PT2 gradient needs at least {:.1} MiB including the reference, exceeding the {} MiB limit",
        peak as f64 / 1048576.,
        budget.max_memory_mb()
    );
    Ok(live as usize)
}

/// The canonical pair block is symmetric analytically. Restore exact
/// symmetry after the two floating-point transforms so that exchanging
/// two AO pairs is a single factor of two in the packed derivative.
fn stationary(
    r: &Reference,
    s: &[Spin],
    model: &Model,
    mut g: Mat,
) -> Result<(Pt2Energy, Vec<Mat>, Mat)> {
    for i in 0..g.nrows() {
        for j in 0..i {
            let v = 0.5 * (g[(i, j)] + g[(j, i)]);
            g[(i, j)] = v;
            g[(j, i)] = v;
        }
    }
    let d = Doubles::new(s, model, &g)?;
    drop(g);
    Ok((Pt2Energy::new(r, &d), d.densities(r, s), d.h))
}

/// Right-hand sides for the orbital solve. Only conventional PT2 must
/// retain the spin-weighted amplitude H for a later ERI gradient pass.
struct Source {
    energy: Pt2Energy,
    density: Vec<Mat>,
    orbital: Vec<Mat>,
    bare: Option<Mat>,
}

/// Derivative of M^t B V^+ B^t M. In the notation of fit.rs, the rows
/// of t are occupied-virtual pairs and z=2 H U. A truncated metric needs
/// the derivative of the retained subspace as well as the inverse.
fn fitted(
    mol: &Molecule,
    r: &Reference,
    s: &[Spin],
    model: &Model,
    x: &Transform,
    aux: RiAuxiliaryBasis,
    gradient: &mut [[f64; 3]],
) -> Result<Source> {
    let mut timer = super::profile::Timings::new();
    let Fit { aux, b, metric } = Fit::new(mol, r, aux)?;
    let t = x
        .forward(metric.dimension(), |q, ij| b[(ij, q)])
        .reversed_axes();
    // The full-rank route needs just one triangular sweep for each of
    // C and U. With a truncated metric use the same eigenspace and the
    // same projected rows for both derivatives of the inverse.
    timer.mark("RI integral setup and forward transform");
    let (os, ss, density, z, bar_v) = if metric.rank() == metric.dimension() {
        let c = metric.whiten_rows_owned(t)?;
        let u = metric.solve_from_whitened_rows(c.clone())?;
        let panels = panels::Panels::new(s, model, &c)?;
        let panels::Moments { os, ss, density, z } = panels.evaluate(&u);
        let bar_v = metric.full_rank_adjoint(&u, &z);
        (os, ss, density, z, bar_v)
    } else {
        let c = metric.whiten_rows(&t)?;
        let panels = panels::Panels::new(s, model, &c)?;
        let mut moments = None;
        let spectral = metric.spatial_inverse_weighted(&t, 0, |v| {
            let panels::Moments { os, ss, density, z } = panels.evaluate(v);
            moments = Some((os, ss, density));
            z
        })?;
        let (os, ss, density) = moments.context("missing PT2 spectral moments")?;
        (
            os,
            ss,
            density,
            spectral.weighted_solution(),
            spectral.adjoint(),
        )
    };
    drop(metric);
    ensure!(
        os.is_finite() && ss.is_finite(),
        "non-finite PT2 response amplitudes"
    );
    let energy = Pt2Energy {
        reference: r.energy,
        opposite_spin: os,
        same_spin: ss,
        total: r.energy + os + ss,
    };
    timer.mark("RI amplitudes, density and metric adjoint");
    let orbital = x.pullback(&b, z.t(), 1.);
    drop(b);
    let bar_b = x.reverse_columns(&z);
    timer.mark("RI orbital and AO pullback");
    let force = contract_ri_coulomb_derivatives(mol, &aux, aux.representation(), &bar_b, &bar_v)?;
    timer.mark("RI explicit integral derivatives");
    for ((dest, three), metric) in gradient
        .iter_mut()
        .flatten()
        .zip(force.three_center.into_iter().flatten())
        .zip(force.metric.into_iter().flatten())
    {
        *dest += three + metric;
    }
    Ok(Source {
        energy,
        density,
        orbital,
        bare: None,
    })
}

/// For exact PT2, keep V=(mu nu|ia) only until the orbital adjoint is
/// formed. In particular do not construct V H or the p*m matrix M. With
/// a fitted SCF rebuild the bare operator once, using the *total* limit.
/// The second result of conventional_eris_after_rijk is the free scratch
/// for energy-only callers, never a new total gradient budget.
fn exact(
    mol: &mut Molecule,
    r: &Reference,
    o: &RhfOptions,
    s: &[Spin],
    model: &Model,
    x: &Transform,
    ops: &orbitals::Response,
) -> Result<Source> {
    let potential = {
        let built;
        let g = if let Some(g) = ops.kernel.packed().or(r.packed) {
            g
        } else {
            ensure!(
                ops.kernel.is_fitted(),
                "conventional PT2 requires bare AO integrals"
            );
            let mut opts = o.clone();
            opts.max_memory_mb = ops.kernel.budget.max_memory_mb();
            built = conventional_eris_after_rijk(mol, &opts, r.nao())?.0;
            &built
        };
        ensure!(
            g.number_of_aos() == r.nao(),
            "conventional PT2 integral dimensions differ"
        );
        x.forward(x.p, |i, j| g.get_pair(i, j))
    };
    let g = x.forward(x.m, |q, ij| potential[(ij, q)]);
    let (energy, density, h) = stationary(r, s, model, g)?;
    let orbital = x.pullback(&potential, h.view(), 2.);
    Ok(Source {
        energy,
        density,
        orbital,
        bare: Some(h),
    })
}

/// Positive nuclear energy gradient in Eh/bohr, including the reference.
/// Free the orbital operator before assembling explicit JK derivatives
/// and release their fit before building the conventional AO cumulant.
pub(super) fn compute(
    mol: &mut Molecule,
    r: &Reference,
    o: &RhfOptions,
    model: &Model,
    work: Workspace,
) -> Result<Pt2Gradient> {
    let Workspace {
        spins,
        aux,
        jk,
        mut ops,
    } = work;
    let budget = ops.kernel.budget;
    let mut timer = super::profile::Timings::new();
    let mut gradient = build_nuclear_repulsion_gradient(mol)?;
    let x = Transform::new(r, &spins);
    let src = if x.m == 0 {
        let zero = vec![Mat::zeros((r.nao(), r.nao())); spins.len()];
        Source {
            energy: Pt2Energy {
                reference: r.energy,
                opposite_spin: 0.,
                same_spin: 0.,
                total: r.energy,
            },
            density: zero.clone(),
            orbital: zero,
            bare: None,
        }
    } else if let Some(aux) = aux {
        fitted(mol, r, &spins, model, &x, aux, &mut gradient)?
    } else {
        exact(mol, r, o, &spins, model, &x, &ops)?
    };
    timer.mark("pair energy and explicit PT2 derivatives");
    let adj = orbitals::relax(r, &spins, &mut ops, &src.orbital, src.density)?;
    drop(ops);
    timer.mark("orbital relaxation");
    let (total, weighted) = relaxed_totals(r, &adj);
    if let Some(xc) = &model.xc {
        xc.explicit(r, &adj.d, &mut gradient, None)?;
    }
    timer.mark("relaxed densities and explicit XC derivatives");
    let fitted_jk = jk.is_some();
    let fixed = usize::try_from(retained(r)?)?;
    if let Some(jk) = jk {
        let retained_h = src.bare.as_ref().map_or(0, |h| 8 * h.len());
        let scratch = budget.remaining_after(fixed + jk.bytes + retained_h);
        jk.gradient(mol, r, &adj.d, scratch, &mut gradient)?;
    }
    timer.mark("reference RI-JK integral derivatives");
    let cumulant = src.bare.map(|h| Cumulant::Packed(x.cumulant(h)));
    let range = model
        .range
        .filter(|_| !fitted_jk)
        .map(|kernel| RangeGradient {
            kernel,
            cumulant: None,
            scratch: budget
                .remaining_after(fixed + cumulant.as_ref().map_or(0, |_| 8 * x.p * (x.p + 1) / 2)),
        });
    let relaxed_density = contract_relaxed(
        mol,
        r,
        o,
        model.ax,
        &total,
        &weighted,
        &adj.d,
        cumulant,
        fitted_jk,
        range,
        &mut gradient,
    )?;
    timer.mark("one-electron and conventional derivatives");
    Ok(Pt2Gradient {
        energy: src.energy,
        gradient,
        relaxed_density,
        z_residual: adj.residual,
    })
}
