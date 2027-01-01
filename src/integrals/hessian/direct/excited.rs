//! Contract the fixed-orbital two-electron part of a restricted or UKS
//! TDA/TDDFT state Hessian in one pass over differentiated shell quartets.
//! With D the spin-summed SCF density, P its relaxed correction, Q the
//! symmetric X+Y density and R the antisymmetric X-Y density, it is
//!
//!   E_JK[D+P] - E_JK[P] + E_JK[Q] - R:K_w(R)/4 .
//!
//! Here K_w(T)_ab = sum_cd (ac|w|bd) T_cd. Both exchange pair indices
//! are oriented alike, so this last sign is the opposite of the sign
//! used with a transposed second density in the analytical TDDFT note.
//! For a unit-occupation spin block the exchange potential is -K,
//! and Q and R already carry 1/sqrt(2). Hartree sees each spin sum.
//! See Furche & Ahlrichs, JCP 117, 7433 (2002), Eq. 27, and section 5
//! of the derivation. All returned derivatives are in the SCF AO basis.

use super::*;
use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
type Mat = Array2<f64>;

/// Explicit nuclear curvature (Eh/bohr²) and AO derivatives (Eh/bohr)
/// of G(D), G(P), G(Q), -K_w(R)/2, respectively. G=J-K_w/2.
pub(crate) struct StateIntegrals<const S: usize = 1> {
    pub h: Mat,
    pub first: [[Vec<Mat>; 4]; S],
}

/// Each unique integral jet is generated once per radial kernel. Only
/// the first three channels admit a Hartree contribution. For a global
/// hybrid all four channels share the same integral block.
fn process<const N: usize, const H: usize, const S: usize>(
    work: &Quartet<'_>,
    engine: &mut CoulombDerivatives<N, H>,
    densities: &[Density<'_, S>; 4],
    out: &mut [Partial<S>; 4],
) {
    let (a, additional) = exchange_plan(densities[0].kernel);
    let mut add = |block: &[Jet<N, H>], hartree: bool, ax: f64| {
        for k in 0..3 {
            work.accumulate(block, &densities[k], hartree, ax, &mut out[k]);
        }
        if ax != 0. {
            work.accumulate_ordered::<true, S, N, H>(block, &densities[3], false, ax, &mut out[3]);
        }
    };
    let shells = work.shells.map(|s| &s.shell);
    add(
        engine.prepared_cartesian(shells, work.products, work.slots, CoulombKernel::Full),
        true,
        a,
    );
    if let Some(kernel) = additional {
        add(
            engine.prepared_cartesian(shells, work.products, work.slots, kernel),
            false,
            1.,
        );
    }
}

/// Evaluate the partial Hessian without storing ERI derivatives beyond a
/// shell quartet. Input densities are real AO matrices in [D,P,Q,R] order.
/// The kernel contains the complete exchange weight, including for a
/// global hybrid. Fold the signed densities to Cartesian order first,
/// preserving the order of the skew pair through both transforms.
pub(crate) fn contract<const S: usize>(
    mol: &Molecule,
    rep: RhfBasisRepresentation,
    densities: [[&Mat; 4]; S],
    kernel: CoulombKernel,
    budget: MemoryBudget,
    resident: usize,
) -> Result<StateIntegrals<S>> {
    kernel.validate()?;
    let basis =
        (rep == RhfBasisRepresentation::Spherical).then(|| MolecularSphericalBasis::new(mol));
    let fold = |a: &Mat| match &basis {
        Some(b) => b.back_transform_density(a),
        None => Ok(a.clone()),
    };
    ensure!(
        S == 1 || S == 2,
        "an excited-state derivative needs one or two spins"
    );
    // T(D+P)-T(P) retains T(D) and its full first variation in P.
    let spin = densities
        .into_iter()
        .map(|[d, p, q, r]| -> Result<_> {
            let p = fold(p)?;
            Ok([fold(d)? + &p, p, fold(q)?, fold(r)?])
        })
        .collect::<Result<Vec<_>>>()?;
    let n = spin[0][0].nrows();
    let totals: [Mat; 4] =
        std::array::from_fn(|j| spin.iter().fold(Mat::zeros((n, n)), |u, x| u + &x[j]));
    let nc = mol.atom.len() * 3;
    let shells = orbital_shells(mol, RhfBasisRepresentation::Cartesian)?;
    ensure!(
        !shells.is_empty() && n == shells.iter().map(|s| n_cart(s.shell.l)).sum::<usize>(),
        "invalid Cartesian AO dimension for excited-state ERI derivatives"
    );
    for s in &shells {
        validate_shell(&s.shell)?;
    }
    let input: [Density<'_, S>; 4] = std::array::from_fn(|j| Density {
        total: &totals[j],
        spin: std::array::from_fn(|i| &spin[i][j]),
        kernel,
    });
    // Count four first-derivative panels for each spin.
    // Count private energy accumulators and the folded/unpacked AO panels
    // including the transient transform before allocating a worker.
    let bytes = 8u128
        * (n as u128 * n as u128 * (6 + S as u128 * (4 + 4 * nc as u128))
            + 6 * (nc as u128).pow(2) * rayon::current_num_threads() as u128);
    let shared = usize::try_from(resident as u128 + bytes)?;
    let tasks = if S == 1 {
        workers::<4>(&shells, n, nc, mol.atom.len().max(2), budget, shared)?
    } else {
        workers::<8>(&shells, n, nc, mol.atom.len().max(2), budget, shared)?
    };
    let (pairs, costs) = prepared_pairs(&shells);
    let mut chunks = contiguous_cost_balanced_ranges(&costs, tasks)
        .into_par_iter()
        .map(|range| {
            let mut out = std::array::from_fn(|_| Partial::<S>::new(n, nc));
            let mut two = MetricHessianEngine::new();
            let mut three = ThreeCenterHessianEngine::new();
            let mut four = EriHessianEngine::new();
            visit_rows(range, &shells, &pairs, |w| match w.owners.len() {
                2 => process(&w, &mut two, &input, &mut out),
                3 => process(&w, &mut three, &input, &mut out),
                4 => process(&w, &mut four, &input, &mut out),
                _ => unreachable!(),
            });
            out
        })
        .collect::<Vec<_>>()
        .into_iter();
    let mut sum = chunks.next().expect("nonempty orbital basis");
    for piece in chunks {
        for (a, b) in sum.iter_mut().zip(piece) {
            a.merge(b);
        }
    }
    let mut h = Mat::zeros((nc, nc));
    let mut first: [[Vec<Mat>; 4]; S] =
        std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()));
    for (i, u) in sum.into_iter().enumerate() {
        let block = u.unpack(n);
        let sign = if i == 1 { -1. } else { 1. };
        h.scaled_add(sign, &block.coulomb);
        h.scaled_add(sign, &block.exchange);
        for (sp, mut matrices) in block.first.into_iter().enumerate() {
            for v in &mut matrices {
                if i == 3 {
                    // unpack() handled the factor 1/2 of independent pair
                    // variables. The opposite triangle must have opposite sign.
                    for a in 0..n {
                        for b in 0..a {
                            v[(b, a)] = -v[(a, b)];
                        }
                    }
                }
                if let Some(b) = &basis {
                    *v = b.transform_operator(v)?;
                }
            }
            first[sp][i] = matrices;
        }
    }
    for [dp, p, _, _] in &mut first {
        for (w, x) in dp.iter_mut().zip(p.iter()) {
            *w -= x;
        }
    }
    Ok(StateIntegrals { h, first })
}
