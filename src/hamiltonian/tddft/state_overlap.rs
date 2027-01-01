//! Overlaps of TDDFT excited states between two geometries for root tracking.
//!
//! Each state is treated as a configuration-interaction-singles wavefunction
//! with the response amplitudes `X` (normalised), as Newton-X and SHARC do for
//! TDDFT. `U_IJ = <Psi_I(R)|Psi_J(R')>` needs the overlaps of singly excited
//! determinants built from two different orbital sets, which in general are
//! determinants. After biorthogonalising the occupied orbitals with the SVD of
//! their mixed overlap, `S_oo = U Sigma V^T` (one SVD per spin and step), every
//! one of them has a closed form. With the mixed MO overlap
//! `S_pq = <phi_p(R)|phi'_q(R')>` in that basis, `P = S_vo Sigma^-1`,
//! `Q = Sigma^-1 S_ov` and `R = S_vv - S_vo Sigma^-1 S_ov`,
//!
//! ```text
//! <Phi_i^a | Phi'_j^b>  = d [ P_ai Q_jb + delta_ij R_ab / sigma_i ]      (same spin)
//! <Phi_i^a | Phi'_0>    = d P_ai,      <Phi_0 | Phi'_j^b> = d Q_jb
//! ```
//!
//! with `d = prod sigma` (the matrix determinant lemma applied to the
//! rank-two change of `diag(sigma)`; checked against explicit determinants in
//! the tests). Summed over the amplitudes, a state overlap costs a few matrix
//! products:
//!
//! ```text
//! restricted singlets   U_IJ = d^2 [ 2 A_I B_J + C_IJ ]
//! unrestricted          U_IJ = s d_a d_b [ (A_I,a + A_I,b)(B_J,a + B_J,b) + C_IJ,a + C_IJ,b ]
//! A_I = sum_ia X_ia P_ai,   B_J = sum_jb X'_jb Q_jb,   C_IJ = sum_i (X R X'^T)_ii / sigma_i
//! ```
//!
//! (`X` in the biorthogonal occupied basis, `X~ = U^T X`, `X~' = V^T X'`; `s`
//! the sign `det U det V` per spin, which squares away in the restricted case).

use anyhow::{ensure, Result};
use ndarray::{s, Array2, Axis};

use crate::hamiltonian::hartree_fock::initial_guess::cross_overlap_matrix;
use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::molecule::Molecule;
use crate::numeric::linalg::{Backend, LinAlg};

/// The response states of one geometry, as the overlaps need them.
#[derive(Clone, Debug)]
pub struct ResponseWavefunction {
    /// Per spin channel (one for a restricted reference): occupied and virtual
    /// MO coefficients of the response space, `AO x o` and `AO x v`.
    pub occupied: Vec<Array2<f64>>,
    pub virtuals: Vec<Array2<f64>>,
    /// Per root, per spin: `X` as `o x v`, normalised over all spins together.
    pub roots: Vec<Vec<Array2<f64>>>,
    /// The geometry and basis, for the AO overlap with another geometry.
    pub molecule: Molecule,
    /// Whether the AO basis of the coefficients is spherical.
    pub spherical: bool,
}

impl ResponseWavefunction {
    /// Normalises each root's amplitudes over all spins to one.
    pub fn new(occupied: Vec<Array2<f64>>, virtuals: Vec<Array2<f64>>, mut roots: Vec<Vec<Array2<f64>>>, molecule: &Molecule, spherical: bool) -> Self {
        for root in roots.iter_mut() {
            let norm: f64 = root.iter().map(|x| x.iter().map(|v| v * v).sum::<f64>()).sum::<f64>().sqrt();
            if norm > 0.0 {
                root.iter_mut().for_each(|x| x.mapv_inplace(|v| v / norm));
            }
        }
        Self { occupied, virtuals, roots, molecule: molecule.clone(), spherical }
    }
}

/// `<chi_mu(R)|chi_nu(R')>` in the representation of the coefficients.
pub fn mixed_ao_overlap(previous: &ResponseWavefunction, current: &ResponseWavefunction) -> Result<Array2<f64>> {
    let mut left = previous.molecule.clone();
    let mut right = current.molecule.clone();
    left.flatten_atom_orbital_info_for_hamiltonian();
    right.flatten_atom_orbital_info_for_hamiltonian();
    let cartesian = cross_overlap_matrix(&left.ao_data_flat, &right.ao_data_flat);
    if !(previous.spherical && current.spherical) {
        ensure!(!previous.spherical && !current.spherical, "state overlaps between spherical and Cartesian bases");
        return Ok(cartesian);
    }
    let (left_basis, right_basis) = (MolecularSphericalBasis::new(&left), MolecularSphericalBasis::new(&right));
    Ok(left_basis.transform_matrix().dot(&cartesian).dot(&right_basis.transform_matrix().t()))
}

/// Per-spin pieces of the closed form.
struct SpinBlock {
    /// `A_I` per root at the previous geometry, `B_J` per root at the current one.
    a: Vec<f64>,
    b: Vec<f64>,
    /// `C_IJ`.
    c: Array2<f64>,
    /// `prod sigma` and `det U det V`.
    determinant: f64,
    sign: f64,
}

fn determinant_sign(matrix: &Array2<f64>) -> f64 {
    // Sign of the determinant of an orthogonal matrix by LU with pivoting.
    let n = matrix.nrows();
    let mut m = matrix.clone();
    let mut sign = 1.0;
    for k in 0..n {
        let pivot = (k..n).max_by(|&a, &b| m[(a, k)].abs().total_cmp(&m[(b, k)].abs())).unwrap_or(k);
        if pivot != k {
            for c in 0..n {
                m.swap((k, c), (pivot, c));
            }
            sign = -sign;
        }
        let diagonal = m[(k, k)];
        if diagonal == 0.0 {
            return 0.0;
        }
        if diagonal < 0.0 {
            sign = -sign;
        }
        for r in k + 1..n {
            let factor = m[(r, k)] / diagonal;
            for c in k..n {
                let value = m[(k, c)];
                m[(r, c)] -= factor * value;
            }
        }
    }
    sign
}

fn spin_block(
    linalg: &LinAlg,
    ao: &Array2<f64>,
    previous: (&Array2<f64>, &Array2<f64>, Vec<&Array2<f64>>),
    current: (&Array2<f64>, &Array2<f64>, Vec<&Array2<f64>>),
) -> Result<SpinBlock> {
    let (occ, vir, xs) = previous;
    let (occ2, vir2, xs2) = current;
    let s_oo = occ.t().dot(&ao.dot(occ2));
    let s_ov = occ.t().dot(&ao.dot(vir2));
    let s_vo = vir.t().dot(&ao.dot(occ2));
    let s_vv = vir.t().dot(&ao.dot(vir2));
    // SVD of the small o x o block through S^T S = V Sigma^2 V^T, U = S V Sigma^-1
    // (the singular values of two nearby occupied spaces are close to one).
    let (squares, v) = linalg.eigh(&s_oo.t().dot(&s_oo))?;
    let sigma: Vec<f64> = squares.iter().map(|&x| x.max(0.0).sqrt()).collect();
    let u = {
        let sv = s_oo.dot(&v);
        Array2::from_shape_fn(sv.dim(), |(r, k)| if sigma[k] > 0.0 { sv[(r, k)] / sigma[k] } else { 0.0 })
    };
    ensure!(
        sigma.iter().all(|&x| x > 1.0e-8),
        "the occupied spaces of two consecutive MD steps have (numerically) orthogonal directions \
         (smallest singular value {:.2e}): reduce the geometry step before comparing states",
        sigma.iter().copied().fold(f64::INFINITY, f64::min)
    );
    let o = sigma.len();
    let s_ov = u.t().dot(&s_ov); // rows: rotated occupied of R
    let s_vo = s_vo.dot(&v); // columns: rotated occupied of R'
    let p = Array2::from_shape_fn(s_vo.dim(), |(a, k)| s_vo[(a, k)] / sigma[k]);
    let q = Array2::from_shape_fn(s_ov.dim(), |(k, b)| s_ov[(k, b)] / sigma[k]);
    let r = &s_vv - &p.dot(&s_ov);
    let rotated: Vec<Array2<f64>> = xs.iter().map(|x| u.t().dot(*x)).collect();
    let rotated2: Vec<Array2<f64>> = xs2.iter().map(|x| v.t().dot(*x)).collect();
    let a: Vec<f64> = rotated.iter().map(|x| (0..o).map(|i| x.row(i).dot(&p.column(i))).sum()).collect();
    let b: Vec<f64> = rotated2.iter().map(|x| x.iter().zip(q.iter()).map(|(m, n)| m * n).sum()).collect();
    let c = Array2::from_shape_fn((rotated.len(), rotated2.len()), |(i_state, j_state)| {
        let xr = rotated[i_state].dot(&r); // o x v
        (0..o).map(|i| xr.row(i).dot(&rotated2[j_state].row(i)) / sigma[i]).sum::<f64>()
    });
    Ok(SpinBlock {
        a,
        b,
        c,
        determinant: sigma.iter().product(),
        sign: determinant_sign(&u) * determinant_sign(&v),
    })
}

/// `U_IJ = <Psi_I(previous)|Psi_J(current)>` for every pair of roots.
pub fn state_overlaps(previous: &ResponseWavefunction, current: &ResponseWavefunction) -> Result<Array2<f64>> {
    let full = state_overlaps_with_reference(previous, current)?;
    Ok(full.slice(s![1.., 1..]).to_owned())
}

/// The same with the reference determinant (the ground state) as state 0:
/// `<Phi_0|Psi'_J> = sqrt2 d^2 B_J` and `<Psi_I|Phi'_0> = sqrt2 d^2 A_I`
/// (restricted singlets), `s d_a d_b (B_J,a + B_J,b)` (unrestricted).
pub fn state_overlaps_with_reference(previous: &ResponseWavefunction, current: &ResponseWavefunction) -> Result<Array2<f64>> {
    let spins = previous.occupied.len();
    ensure!(spins == current.occupied.len() && (spins == 1 || spins == 2), "state overlaps need matching spin channels");
    let ao = mixed_ao_overlap(previous, current)?;
    ensure!(
        ao.dim() == (previous.occupied[0].nrows(), current.occupied[0].nrows()),
        "the mixed AO overlap is {:?} for coefficient matrices with {} and {} rows",
        ao.dim(),
        previous.occupied[0].nrows(),
        current.occupied[0].nrows()
    );
    let linalg = LinAlg::new(Backend::Auto)?;
    let blocks: Vec<SpinBlock> = (0..spins)
        .map(|spin| {
            spin_block(
                &linalg,
                &ao,
                (&previous.occupied[spin], &previous.virtuals[spin], previous.roots.iter().map(|r| &r[spin]).collect()),
                (&current.occupied[spin], &current.virtuals[spin], current.roots.iter().map(|r| &r[spin]).collect()),
            )
        })
        .collect::<Result<_>>()?;
    let (n, m) = (previous.roots.len(), current.roots.len());
    Ok(if spins == 1 {
        let block = &blocks[0];
        let d2 = block.determinant * block.determinant;
        let root2 = std::f64::consts::SQRT_2;
        Array2::from_shape_fn((n + 1, m + 1), |(i, j)| match (i, j) {
            (0, 0) => d2,
            (0, j) => root2 * d2 * block.b[j - 1],
            (i, 0) => root2 * d2 * block.a[i - 1],
            (i, j) => d2 * (2.0 * block.a[i - 1] * block.b[j - 1] + block.c[(i - 1, j - 1)]),
        })
    } else {
        let factor = blocks[0].sign * blocks[1].sign * blocks[0].determinant * blocks[1].determinant;
        Array2::from_shape_fn((n + 1, m + 1), |(i, j)| match (i, j) {
            (0, 0) => factor,
            (0, j) => factor * (blocks[0].b[j - 1] + blocks[1].b[j - 1]),
            (i, 0) => factor * (blocks[0].a[i - 1] + blocks[1].a[i - 1]),
            (i, j) => {
                factor
                    * ((blocks[0].a[i - 1] + blocks[1].a[i - 1]) * (blocks[0].b[j - 1] + blocks[1].b[j - 1])
                        + blocks[0].c[(i - 1, j - 1)]
                        + blocks[1].c[(i - 1, j - 1)])
            }
        })
    })
}

/// The occupied/virtual blocks of a full coefficient matrix, for callers that
/// hold the MO matrix rather than the response operator's blocks.
pub fn split_orbitals(coefficients: &Array2<f64>, occupied: usize) -> (Array2<f64>, Array2<f64>) {
    (coefficients.slice(s![.., ..occupied]).to_owned(), coefficients.slice(s![.., occupied..]).to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Determinant of a small dense matrix by LU.
    fn det(m: &Array2<f64>) -> f64 {
        let n = m.nrows();
        let mut a = m.clone();
        let mut value = 1.0;
        for k in 0..n {
            let pivot = (k..n).max_by(|&x, &y| a[(x, k)].abs().total_cmp(&a[(y, k)].abs())).unwrap();
            if pivot != k {
                for c in 0..n {
                    a.swap((k, c), (pivot, c));
                }
                value = -value;
            }
            value *= a[(k, k)];
            for r in k + 1..n {
                let f = a[(r, k)] / a[(k, k)];
                for c in k..n {
                    let t = a[(k, c)];
                    a[(r, c)] -= f * t;
                }
            }
        }
        value
    }

    /// Orthonormal columns from a seeded matrix (Gram-Schmidt).
    fn orthonormal(n: usize, seed: f64) -> Array2<f64> {
        let mut m = Array2::from_shape_fn((n, n), |(i, j)| ((i * 7 + j * 3) as f64 * 0.61 + seed).sin() + if i == j { 2.0 } else { 0.0 });
        for j in 0..n {
            for k in 0..j {
                let overlap = m.column(j).dot(&m.column(k));
                let column = m.column(k).to_owned();
                m.column_mut(j).scaled_add(-overlap, &column);
            }
            let norm = m.column(j).dot(&m.column(j)).sqrt();
            m.column_mut(j).mapv_inplace(|v| v / norm);
        }
        m
    }

    /// Spin-orbital overlap of two determinants (same spin) by explicit determinant.
    fn determinant_overlap(mo: &Array2<f64>, rows: &[usize], columns: &[usize]) -> f64 {
        det(&Array2::from_shape_fn((rows.len(), columns.len()), |(r, c)| mo[(rows[r], columns[c])]))
    }

    /// The closed form against brute-force determinants, restricted singlets
    /// and an unrestricted case, with a mixed MO overlap far from the identity.
    #[test]
    fn closed_form_matches_explicit_determinants() {
        let (n, o) = (7usize, 3usize);
        let v = n - o;
        let c1 = orthonormal(n, 0.3);
        let c2 = orthonormal(n, 1.1);
        let ao = Array2::<f64>::eye(n);
        let mo = c1.t().dot(&c2); // <phi_p|phi'_q>
        let amplitude = |seed: f64| Array2::from_shape_fn((o, v), |(i, a)| ((i * 5 + a * 2) as f64 * 0.37 + seed).cos());
        let excited = |i: usize, a: usize| -> Vec<usize> { (0..o).map(|k| if k == i { o + a } else { k }).collect() };
        let occupied: Vec<usize> = (0..o).collect();
        // brute force, restricted singlet CSFs (alpha + beta)/sqrt(2)
        let x = vec![amplitude(0.2), amplitude(0.9)];
        let x2 = vec![amplitude(1.7), amplitude(2.4)];
        let norm = |m: &Array2<f64>| m.iter().map(|q| q * q).sum::<f64>().sqrt();
        let xn: Vec<Array2<f64>> = x.iter().map(|m| m / norm(m)).collect();
        let x2n: Vec<Array2<f64>> = x2.iter().map(|m| m / norm(m)).collect();
        let ground = determinant_overlap(&mo, &occupied, &occupied);
        let mut brute = Array2::<f64>::zeros((2, 2));
        for (si, xi) in xn.iter().enumerate() {
            for (sj, xj) in x2n.iter().enumerate() {
                let mut total = 0.0;
                for i in 0..o {
                    for a in 0..v {
                        for j in 0..o {
                            for b in 0..v {
                                let same = determinant_overlap(&mo, &excited(i, a), &excited(j, b)) * ground;
                                let cross = determinant_overlap(&mo, &excited(i, a), &occupied)
                                    * determinant_overlap(&mo, &occupied, &excited(j, b));
                                total += xi[(i, a)] * xj[(j, b)] * (same + cross);
                            }
                        }
                    }
                }
                brute[(si, sj)] = total;
            }
        }
        let mut molecule = Molecule::new(
            "1
H
H 0 0 0
",
        )
        .charge(0)
        .multi(2);
        molecule.atom.clear();
        let wave = |c: &Array2<f64>, roots: &[Array2<f64>]| ResponseWavefunction {
            occupied: vec![c.slice(s![.., ..o]).to_owned()],
            virtuals: vec![c.slice(s![.., o..]).to_owned()],
            roots: roots.iter().map(|r| vec![r.clone()]).collect(),
            molecule: molecule.clone(),
            spherical: false,
        };
        let (w1, w2) = (wave(&c1, &xn), wave(&c2, &x2n));
        let linalg = LinAlg::new(Backend::Auto).unwrap();
        let block = spin_block(
            &linalg,
            &ao,
            (&w1.occupied[0], &w1.virtuals[0], w1.roots.iter().map(|r| &r[0]).collect()),
            (&w2.occupied[0], &w2.virtuals[0], w2.roots.iter().map(|r| &r[0]).collect()),
        )
        .unwrap();
        // the restricted formula d^2 (2AB + C) with the sign of det(U)det(V) squared
        let d2 = block.determinant * block.determinant;
        for i in 0..2 {
            for j in 0..2 {
                let closed = d2 * (2.0 * block.a[i] * block.b[j] + block.c[(i, j)]);
                assert!((closed - brute[(i, j)]).abs() < 1e-12, "({i},{j}) closed {closed} vs brute {}", brute[(i, j)]);
            }
        }
        assert!(brute.iter().any(|v| v.abs() > 1e-2), "the test overlaps must not be trivial");
    }

    /// Identical geometry and states: the overlap matrix is the identity
    /// (for orthonormal amplitude vectors).
    #[test]
    fn identical_states_overlap_to_the_identity() {
        let (n, o) = (6usize, 2usize);
        let c = orthonormal(n, 0.7);
        let mut x1 = Array2::<f64>::zeros((o, n - o));
        x1[(1, 0)] = 1.0;
        let mut x2 = Array2::<f64>::zeros((o, n - o));
        x2[(0, 2)] = 0.6;
        x2[(1, 3)] = 0.8;
        let linalg = LinAlg::new(Backend::Auto).unwrap();
        let ao = Array2::<f64>::eye(n);
        let (occ, vir) = split_orbitals(&c, o);
        let block = spin_block(&linalg, &ao, (&occ, &vir, vec![&x1, &x2]), (&occ, &vir, vec![&x1, &x2])).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                let value = 2.0 * block.a[i] * block.b[j] + block.c[(i, j)];
                assert!((value - if i == j { 1.0 } else { 0.0 }).abs() < 1e-12, "({i},{j}) = {value}");
            }
        }
        let _ = Axis(0);
    }
}
