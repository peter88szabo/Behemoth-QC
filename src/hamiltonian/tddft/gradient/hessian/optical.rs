//! Condon, Herzberg–Teller and Placzek response in the moving RKS basis.
//!
//! The normalized eigenvector derivative is already part of the Cartesian
//! state Hessian (Liu and Liang, JCP 135, 184111, 2011). Keep its sign
//! consistently with the undifferentiated vector. A displaced calculation
//! would otherwise need explicit phase transport, even for a dark state.
//!
//! For the stationary field response see Wigner's 2n+1 rule. Only first
//! derivatives of the occupied subspace enter a static Raman tensor.

use super::{
    frame::{self, Motion},
    *,
};
use crate::{
    hamiltonian::hartree_fock::RhfBasisRepresentation as Basis,
    integrals::range_separated::CoulombKernel,
    properties::optical_response::{OpticalResponse, PositionOperator},
};
use ndarray::Array1;
use std::f64::consts::{FRAC_1_SQRT_2, SQRT_2};

type Tensor = [[f64; 3]; 3];

/// In vacuum mu_k = sqrt(2) r_ia,k (X+Y)_ia. The border uses
/// (X+Y,X-Y)/sqrt(2) for coupled response, and X for TDA. The three
/// field columns in motion belong to the *ground* SCF reference.
/// Restricted static response thus uses A+B even in a TDA Raman job.
/// Return derivatives in Cartesian bohr. No selected-state sum is used.
#[allow(clippy::too_many_arguments)]
pub(super) fn observables<const S: usize>(
    mol: &Molecule,
    rep: Basis,
    r: &Reference,
    scf: &Operators<'_>,
    motion: &[[Motion; S]],
    plus: &Mat,
    tangent: &Mat,
    coupled: bool,
    raman: bool,
    fock: &[Mat],
    kernel: CoulombKernel,
    budget: MemoryBudget,
    resident: usize,
) -> Result<OpticalResponse> {
    let c = r.spins[0].c;
    let o = r.spins[0].occ;
    let n = c.ncols();
    let nc = mol.atom.len() * 3;
    let pairs: Vec<_> = (0..o).flat_map(|i| (o..n).map(move |a| (i, a))).collect();
    let p = Array1::from_iter(plus.iter().copied());
    ensure!(
        motion.len() == nc + 3
            && p.len() == pairs.len()
            && tangent.nrows() > p.len()
            && tangent.ncols() == nc + 3
            && (!raman || fock.len() == nc),
        "inconsistent TDDFT optical response dimensions"
    );
    let (operator, pos) = PositionOperator::new(mol, rep, c, &pairs, &p)?;
    let d = Mat::from_shape_fn((pairs.len(), 3), |(i, j)| SQRT_2 * pos[j][pairs[i]]);
    let mu = p.dot(&d);
    let mut jac = tangent.slice(s![..p.len(), ..nc]).t().dot(&d);
    if coupled {
        jac *= SQRT_2;
    }
    for x in 0..nc {
        let v = operator.direction(x, &motion[x][0].a);
        for j in 0..3 {
            jac[(x, j)] += v[j];
        }
    }
    let field: [Mat; 3] =
        std::array::from_fn(|j| motion[nc + j][0].a.slice(s![o.., ..o]).t().to_owned());
    let mut alpha = [[0.; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            alpha[a][b] = -4.
                * field[b]
                    .iter()
                    .zip(&pairs)
                    .map(|(z, &ia)| z * pos[a][ia])
                    .sum::<f64>();
        }
    }
    symmetric(&mut alpha, "polarizability")?;
    let static_derivatives = raman
        .then(|| {
            placzek(
                mol,
                rep,
                r,
                scf,
                &motion[..nc],
                fock,
                &field,
                &pairs,
                kernel,
                budget,
                resident,
            )
        })
        .transpose()?;
    ensure!(
        jac.iter().chain(&mu).all(|x| x.is_finite()),
        "non-finite TDDFT optical derivative"
    );
    Ok(OpticalResponse {
        transition_dipole: [mu[0], mu[1], mu[2]],
        transition_derivatives: jac,
        static_polarizability: alpha,
        static_derivatives,
    })
}

/// Check reciprocal response before averaging roundoff, in atomic units.
/// A missing XC third derivative or a transposed exchange contribution
/// must not be hidden by silently symmetrizing the final tensor.
fn symmetric(a: &mut Tensor, name: &str) -> Result<()> {
    for i in 0..3 {
        for j in 0..=i {
            let (x, y) = (a[i][j], a[j][i]);
            ensure!(
                x.is_finite() && y.is_finite() && (x - y).abs() < 2e-6 * (1. + x.abs() + y.abs()),
                "non-reciprocal {name} component ({i},{j}) = {x} versus {y}"
            );
            a[i][j] = 0.5 * (x + y);
            a[j][i] = a[i][j];
        }
    }
    Ok(())
}

/// Let M=A+B be the real charge CPKS operator, P_b=-M^-1 r_b.
/// alpha_ab=-4 r_a^T P_b, hence
/// alpha_ab,x=-4 [r_a,x^T P_b + r_b,x^T P_a + P_a^T M_x P_b].
/// Differentiate M on each *fixed* field vector with the stationary
/// Hessian machinery. Only three actions are needed. For spin-summed
/// RKS, the symmetrized transition density Q_b gives
/// M P_b = gap(P_b) + 2 C_o^t K[Q_b] C_v.
/// The XC pass includes moving grid, density and k_xc. The ERI pass
/// uses the SCF fit and range kernel, even if the excitation fit differs.
/// Working arrays for each direction are released before the next one.
#[allow(clippy::too_many_arguments)]
fn placzek<const S: usize>(
    mol: &Molecule,
    rep: Basis,
    r: &Reference,
    scf: &Operators<'_>,
    motion: &[[Motion; S]],
    fock: &[Mat],
    field: &[Mat; 3],
    pairs: &[(usize, usize)],
    kernel: CoulombKernel,
    budget: MemoryBudget,
    resident: usize,
) -> Result<Vec<Tensor>> {
    let (nc, n) = (motion.len(), r.nao());
    let spin = &r.spins[0];
    let (c, o, d) = (spin.c, spin.occ, spin.density);
    let zero = Mat::zeros((n, n));
    let mut result = vec![[[0.; 3]; 3]; nc];
    let changes: Vec<_> = motion.iter().map(|m| [&m[0].changes[0]]).collect();
    for b in 0..3 {
        let pb = &field[b];
        let weights = Array1::from_iter(pb.iter().map(|x| x * FRAC_1_SQRT_2));
        let (position, _) = PositionOperator::new(mol, rep, c, pairs, &weights)?;
        let qmo = frame::transition(pb, 1.);
        let q = frame::ao(c, &qmo);
        let explicit = fit::contract(
            mol,
            rep,
            scf,
            [[d, &zero, &q, &zero]],
            kernel,
            budget,
            resident,
        )?;
        let [[mut f, mut kp, mut t, _]] = explicit.first;
        let mut scratch = Mat::zeros((nc, nc));
        let (_, xc) = scf.grid.state_explicit(
            [[d, d, &q]],
            [&zero],
            &mut scratch,
            [[&mut f, &mut kp, &mut t]],
        )?;
        drop((f, kp));
        let [mixed] = xc.project_changes(&changes, &mut scratch)?;
        let [k] = scf.kernel([&q])?;
        let w = frame::mo(c, &k);
        for (x, row) in motion.iter().enumerate() {
            let u = &row[0].a;
            let dr = position.direction(x, u);
            let dq = frame::change(c, u, &qmo);
            let [kq] = scf.kernel([&dq])?;
            let dw = frame::transport(c, &w, &(&t[x] + &mixed[x] + kq), u);
            let df = &fock[x];
            let mut action = pb.dot(&df.slice(s![o.., o..])) - df.slice(s![..o, ..o]).dot(pb);
            action.scaled_add(2., &dw.slice(s![..o, o..]));
            for a in 0..3 {
                result[x][a][b] -= 4. * (dr[a] + frame::dot(&field[a], &action));
                result[x][b][a] -= 4. * dr[a];
            }
        }
    }
    for t in &mut result {
        symmetric(t, "Raman derivative")?;
    }
    Ok(result)
}
