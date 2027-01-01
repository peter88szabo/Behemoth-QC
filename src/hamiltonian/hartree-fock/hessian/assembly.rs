//! Assemble the field-free Born–Oppenheimer Hessian from stationary
//! derivatives. Each spin projector P has one electron per orbital. The
//! RHF channel carries a factor w=2 in traces and AO density builds.
//!
//! Holding its occupied span Y fixed gives P = Y(Y^T S Y)^-1 Y^T,
//! P_X = -P S_X P and
//! P_XY = -P S_XY P + P S_X P S_Y P + P S_Y P S_X P.
//! The first term is already included by the integral engine. All other
//! metric terms below follow by differentiating E_X and Tr[F P_X].
//! CPHF then relaxes the span itself, without second-order orbital solves.

use super::{
    ks::XcDerivatives,
    operator::Kernel,
    reference::Reference,
    solve::{maximum, solve},
    HfHessianResult, RhfOptions,
};
use crate::integrals::hessian::{
    position_response, restricted_integral_derivatives, unrestricted_integral_derivatives,
    IntegralHessian, IntegralHessianOptions,
};
use crate::integrals::range_separated::CoulombKernel;
use crate::molecule::Molecule;
use crate::numeric::memory::{packed_eri_bytes, MemoryBudget};
use anyhow::{ensure, Context, Result};
use ndarray::{s, Array2};
use std::time::Instant;

/// Fold the signed one- and two-electron integral derivatives into the
/// explicit partial Fock derivative at fixed AO density, in Eh/bohr.
pub(super) struct Integrals {
    pub(super) explicit: Array2<f64>,
    pub(super) overlap: Vec<Array2<f64>>,
    pub(super) fock: Vec<Vec<Array2<f64>>>,
}

impl Integrals {
    fn new<const S: usize>(x: IntegralHessian<S>) -> Self {
        let explicit = x.explicit_hessian();
        let mut fock = Vec::from(x.two_electron_first);
        for spin in &mut fock {
            for (g, h) in spin.iter_mut().zip(&x.one.core_first) {
                *g += h
            }
        }
        Self {
            explicit,
            overlap: x.one.overlap_first,
            fock,
        }
    }
}

/// Reserve resident arrays during each stage. The derivative engine
/// independently plans its Cartesian transforms and worker buffers. During
/// CPHF the explicit AO planes coexist with MO projections, Krylov vectors
/// and nuclear outputs. The dense response storage is planned separately.
fn plan(r: &Reference, nc: usize, budget: MemoryBudget) -> Result<(usize, usize)> {
    let n = r.nao();
    let packed = if r.packed.is_some() {
        packed_eri_bytes(n).context("packed ERI size overflow")?
    } else {
        0
    };
    let n2 = (n as u128).pow(2);
    let q = nc as u128;
    let spins = r.spins.len() as u128;
    let reference = r.retained_bytes as u128 + packed as u128 + 8 * (6 + 5 * spins) * n2;
    let working = 8
        * ((24 + 6 * rayon::current_num_threads() as u128 + (1 + spins) * q) * n2
            + 12 * q * q
            + (3 * q + 56) * r.nrot as u128
            + 2 * q * r.spins.iter().map(|s| (s.occ as u128).pow(2)).sum::<u128>());
    ensure!(
        reference + working <= budget.max_bytes() as u128,
        "SCF Hessian response arrays need {} bytes, exceeding {} MiB",
        reference + working,
        budget.max_memory_mb()
    );
    let available = budget.remaining_after(reference as usize) / (1024 * 1024);
    // For a one-MiB request the target is indivisible. The explicit
    // integral preflight still checks its own working set.
    Ok((available.max(1), (reference + working) as usize))
}

/// Store only occupied projections of the normalization response.
/// With B_X = (S_X)_oo, D_X = (F_X)_oo and M_X = G[-P S_X P]_oo,
/// the metric contribution is w Tr[B_Y (F_oo B_X - D_X - M_X/2)]
/// plus its X,Y transpose. Symmetry of G under trace ensures the two
/// half terms sum to the single quadratic interaction of the densities.
struct Metric {
    overlap: Array2<f64>,
    partner: Array2<f64>,
}

impl Metric {
    fn new(q: usize, occ: usize) -> Self {
        Self {
            overlap: Array2::zeros((q, occ * occ)),
            partner: Array2::zeros((q, occ * occ)),
        }
    }
}

/// Form each RHS by differentiating the energy gradient with respect to a
/// graph rotation of the occupied columns, Y = C_o + C_v X. At fixed span
/// the negative mixed derivative divided by 2w is
/// S_vo^x F_oo + F_vo S_oo^x - F_vo^x - G(P_metric^x)_vo.
/// The F_vo S_oo term matters for ROHF, whose separate spin Focks need
/// not commute with the corresponding occupied projectors.
fn perturbations(
    r: &Reference,
    ints: &Integrals,
    k: &mut Kernel,
    pos: &[Array2<f64>; 3],
    dip: &mut Array2<f64>,
) -> Result<(Array2<f64>, Array2<f64>, Array2<f64>)> {
    let nc = ints.overlap.len();
    let mut rhs = Array2::zeros((r.nrot, nc));
    let mut metric = Array2::zeros((nc, nc));
    let mut orbital_dipole = Array2::zeros((r.nrot, 3));
    let mut projected = Vec::new();
    let mut parts = Vec::new();
    for spin in &r.spins {
        parts.push(Metric::new(nc, spin.occ));
        let position = pos.each_ref().map(|b| spin.project(&r.l, b));
        for (axis, d) in position.iter().enumerate() {
            for ((a, i), &idx) in spin.map.indexed_iter() {
                orbital_dipole[(idx, axis)] -= 2. * r.weight() * d[(a + spin.occ, i)];
            }
        }
        projected.push(position);
    }
    for (q, sx) in ints.overlap.iter().enumerate() {
        let mut drive = vec![0.; r.nrot];
        let mut overlap = Vec::new();
        let mut p = Vec::new();
        for spin in &r.spins {
            let s = spin.project(&r.l, sx);
            let block = s.slice(s![..spin.occ, ..]);
            p.push(spin.expand_oo(&r.l, block) * (-r.weight()));
            overlap.push(s);
        }
        let g = if p.iter().all(|m| m.iter().all(|&x| x == 0.)) {
            p
        } else {
            k.response(&p)?
        };
        for (channel, spin) in r.spins.iter().enumerate() {
            let o = spin.occ;
            if o == 0 {
                continue;
            }
            let b = overlap[channel].slice(s![..o, ..]);
            let d = spin.project(&r.l, &ints.fock[channel][q]);
            let m = spin.project(&r.l, &g[channel]);
            let fb = r.l.matmul_views(spin.oo(), b);
            let part = &mut parts[channel];
            for ((i, j), &v) in b.indexed_iter() {
                part.overlap[(q, i * o + j)] = v;
                part.partner[(q, i * o + j)] =
                    r.weight() * (fb[(i, j)] - d[(i, j)] - 0.5 * m[(i, j)]);
                for axis in 0..3 {
                    dip[(q, axis)] += r.weight() * v * projected[channel][axis][(i, j)];
                }
            }
            if !spin.map.is_empty() {
                let mut rhs_vo =
                    r.l.matmul_views(overlap[channel].slice(s![o.., ..]), spin.oo());
                rhs_vo += &r.l.matmul_views(spin.vo(), b);
                rhs_vo -= &d.slice(s![o.., ..]);
                rhs_vo -= &m.slice(s![o.., ..]);
                spin.accumulate(rhs_vo.view(), &mut drive);
            }
        }
        for (row, &value) in drive.iter().enumerate() {
            rhs[(row, q)] = value;
        }
    }
    for part in parts {
        if part.overlap.ncols() > 0 {
            let half =
                r.l.matmul_transpose_right_views(part.overlap.view(), part.partner.view());
            metric += &half;
            metric += &half.t();
        }
    }
    Ok((rhs, metric, orbital_dipole))
}

/// Sum over the columns for rigid translations of all atoms, separately
/// for x, y and z. This is a diagnostic, never an acoustic-sum-rule repair.
pub(super) fn translation(h: &Array2<f64>) -> f64 {
    let mut worst = 0f64;
    for row in h.rows() {
        for axis in 0..3 {
            let value = row.iter().skip(axis).step_by(3).sum::<f64>();
            worst = worst.max(value.abs());
        }
    }
    worst
}

/// Run the analytical integral contractions and eliminate the electronic
/// variables. With b = -E_tX/(2w), A = E_tt/(2w), the relaxed contribution
/// is -2w b^T A^-1 b. The same amplitudes give the dipole response, which
/// avoids any additional displaced SCF calculations in frequency analysis.
pub(super) fn compute(
    mol: &mut Molecule,
    r: Reference,
    options: &RhfOptions,
) -> Result<HfHessianResult> {
    compute_model(mol, r, options, CoulombKernel::Full, None)
}

/// Assemble a stationary real HF or KS determinant. The exchange operator
/// is identical in the integral derivatives, metric response and electronic
/// solve. The grid contribution includes its own metric terms, so attach
/// its electronic kernel only after forming the bare J/K perturbations.
pub(crate) fn compute_model(
    mol: &mut Molecule,
    r: Reference,
    options: &RhfOptions,
    exchange: CoulombKernel,
    xc: Option<Box<dyn XcDerivatives>>,
) -> Result<HfHessianResult> {
    let start = Instant::now();
    let nc = 3 * mol.atom.len();
    let budget = MemoryBudget::from_megabytes(options.max_memory_mb)?;
    let (integral_mb, resident) = plan(&r, nc, budget)?;
    let mut opts = IntegralHessianOptions::new(options.basis_representation, 1.);
    opts.exchange = exchange;
    opts.max_memory_mb = integral_mb;
    let w = r.weighted_density();
    let p = r.spins[0].density;
    let mut fit = None;
    let mut ints = if let super::HartreeFockTwoElectronMode::Rijk(ri) = &options.two_electron_mode {
        ensure!(
            r.packed.is_none(),
            "fitted Hessian cannot reuse four-centre SCF integrals"
        );
        let (ints, factors) = super::rijk::derivatives(
            mol,
            &r,
            &w,
            opts,
            &ri.auxiliary_basis_name,
            budget.remaining_after(resident),
        )?;
        fit = Some(factors);
        ints
    } else if r.spins.len() == 1 {
        Integrals::new(restricted_integral_derivatives(mol, p, &w, opts)?)
    } else {
        Integrals::new(unrestricted_integral_derivatives(
            mol,
            [p, r.spins[1].density],
            &w,
            opts,
        )?)
    };
    let integral_seconds = start.elapsed().as_secs_f64();
    let response_start = Instant::now();
    let total = if r.spins.len() == 2 {
        Some(p + r.spins[1].density)
    } else {
        None
    };
    let (position, mut dip) = position_response(
        mol,
        total.as_ref().unwrap_or(p),
        options.basis_representation,
    )?;
    let mut kernel = match fit {
        Some(factors) => Kernel::fitted(&r, factors, resident, budget)?,
        None => Kernel::new(mol, &r, options, resident, budget)?,
    };
    kernel.set_exchange(mol, options.basis_representation, exchange)?;
    let (mut rhs, mut metric_response, orbital_dipole) =
        perturbations(&r, &ints, &mut kernel, &position, &mut dip)?;
    if let Some(grid) = xc {
        let available = budget.remaining_after(kernel.resident);
        let xc = grid.assemble(&r, &ints.overlap, available)?;
        ensure!(
            xc.retained_bytes <= available,
            "XC Hessian response exceeds the memory budget"
        );
        ints.explicit += &xc.explicit;
        metric_response += &xc.metric;
        rhs += &xc.rhs;
        kernel.resident += xc.retained_bytes;
        kernel.xc = Some(xc.orbital);
    }
    let (x, solver, maximum_residual) = solve(&r, &mut kernel, &rhs)?;
    let mut orbital_response = Array2::zeros((nc, nc));
    if r.nrot > 0 {
        orbital_response = r.l.matmul_views(rhs.t(), x.view()) * (-2. * r.weight());
        dip += &r.l.matmul_views(x.t(), orbital_dipole.view());
    }
    let raw = &ints.explicit + &metric_response + &orbital_response;
    let maximum_asymmetry = maximum(&(&raw - &raw.t()));
    ensure!(maximum_asymmetry<=1e-7 && maximum(&dip).is_finite(),
        "inconsistent orbital response: Hessian asymmetry {maximum_asymmetry:.3e} Eh/bohr^2 or invalid dipole derivative");
    let hessian = (&raw + &raw.t()) * 0.5;
    let translation_residual = translation(&hessian);
    Ok(HfHessianResult {
        total_energy: r.energy,
        hessian,
        explicit: ints.explicit,
        metric_response,
        orbital_response,
        dipole_derivatives: dip,
        rotations: r.nrot,
        solver,
        stationarity: r.stationarity,
        maximum_residual,
        maximum_asymmetry,
        translation_residual,
        integral_seconds,
        response_seconds: response_start.elapsed().as_secs_f64(),
        molecular_curvature_applied: false,
    })
}
