//! Dense state CPKS and eigenvector response in the particle-hole basis.
//!
//! Use p=X+Y, n=X-Y and the orthogonal variables (p,n)/sqrt(2). The
//! Casida pencil has diagonal blocks A+B,A-B and an off-diagonal unit
//! metric. In TDA there is just one Euclidean block A. The zero mode of
//! M-omega eta is removed by a normalization border, not a level shift.
//! See Furche and Ahlrichs, JCP 117, 7433 (2002), and the accompanying
//! analytical TDDFT Hessian derivation, sections 2 and 3.

mod reduced;

use super::*;
use std::f64::consts::FRAC_1_SQRT_2;

/// Two real symmetric state Hessians in hartree. Pair indices are ia
/// with the virtual index running fastest throughout this module.
pub(super) struct Blocks {
    pub plus: Mat,
    pub minus: Mat,
    pub diagonal: bool,
}

/// Orthogonal spin adaptation on a restricted determinant expressed
/// with two identical MO frames. Use the even sector for CPKS and the
/// odd sector for a longitudinal triplet. A singlet-triplet crossing
/// therefore cannot pollute the excitation-response denominators.
#[derive(Clone, Copy)]
pub(super) enum Sector {
    Full,
    Charge,
    Spin,
}
impl Sector {
    fn sign(self) -> f64 {
        if matches!(self, Self::Spin) {
            -1.
        } else {
            1.
        }
    }
    /// Project the spin rows of each p/n panel, retaining the zero
    /// normalization multiplier row when there is one.
    pub fn project(self, full: Mat, rows: usize) -> Mat {
        if matches!(self, Self::Full) {
            return full;
        }
        let m = rows / 2;
        let panels = full.nrows() / rows;
        let extra = full.nrows() % rows;
        Mat::from_shape_fn((panels * m + extra, full.ncols()), |(i, j)| {
            if i >= panels * m {
                return full[(i + panels * m, j)];
            }
            let k = (i / m) * rows + i % m;
            (full[(k, j)] + self.sign() * full[(k + m, j)]) * FRAC_1_SQRT_2
        })
    }
    /// Inverse isometry within the selected sector for a single
    /// occupied-virtual panel, e.g. the spin-even CPKS solution.
    pub fn expand(self, reduced: Mat) -> Mat {
        if matches!(self, Self::Full) {
            return reduced;
        }
        let m = reduced.nrows();
        Mat::from_shape_fn((2 * m, reduced.ncols()), |(i, j)| {
            reduced[(i % m, j)] * FRAC_1_SQRT_2 * if i < m { 1. } else { self.sign() }
        })
    }
    /// P^t M P for an AO response projected on two spin blocks.
    pub fn matrix(self, a: &Mat) -> Mat {
        let m = a.nrows() / 2;
        Mat::from_shape_fn((m, m), |(i, j)| {
            0.5 * (a[(i, j)] + a[(i + m, j + m)] + self.sign() * (a[(i + m, j)] + a[(i, j + m)]))
        })
    }
}

/// Form the pure or hybrid state blocks without an AO integral pass
/// per trial vector. The XC orbital Hessian includes both spin and
/// transpose factors. Hartree remains full range; for screened exchange
/// ax=1 since the radial weights are already in the exchange tensor.
pub(super) fn blocks(r: &Reference, op: &Operators<'_>, scratch_mb: usize) -> Result<Blocks> {
    let (grid, eri, ax) = (op.grid, op.eri, op.ax);
    let (n, m) = (r.nao(), r.nrot);
    let mut order = Vec::with_capacity(m);
    for a in &r.spins {
        for i in 0..a.occ {
            for b in 0..n - a.occ {
                order.push(a.map[(b, i)]);
            }
        }
    }
    let xc = grid.orbital(r)?;
    let mut plus = Mat::from_shape_fn((m, m), |(u, w)| xc[(order[u], order[w])]);
    drop(xc);
    let mut minus = Mat::zeros((m, m));
    let mut off = 0;
    for a in &r.spins {
        let (o, v) = (a.occ, n - a.occ);
        let len = o * v;
        if len == 0 {
            continue;
        }
        let j = eri.block(a.c, 0..o, o..n, 0..o, o..n, scratch_mb)?;
        for u in 0..len {
            let gap = a.fock[(o + u % v, o + u % v)] - a.fock[(u / v, u / v)];
            plus[(u + off, u + off)] += gap;
            minus[(u + off, u + off)] = gap;
            for w in 0..len {
                plus[(u + off, w + off)] += 2. * r.weight() * j[(u / v, u % v, w / v, w % v)];
            }
        }
        if ax != 0. {
            // Same-spin (ib|ja)_w enters the two blocks with opposite signs.
            let cross = if matches!(eri, PreparedIntegrals::Separated { .. }) {
                drop(j);
                eri.exchange_block(a.c, 0..o, o..n, 0..o, o..n, scratch_mb)?
            } else {
                j
            };
            for u in 0..len {
                for w in 0..len {
                    let b = ax * cross[(u / v, w % v, w / v, u % v)];
                    plus[(off + u, off + w)] -= b;
                    minus[(off + u, off + w)] += b;
                }
            }
            drop(cross);
            let direct = eri.exchange_block(a.c, 0..o, 0..o, o..n, o..n, scratch_mb)?;
            for u in 0..len {
                for w in 0..len {
                    let k = ax * direct[(u / v, w / v, u % v, w % v)];
                    plus[(off + u, off + w)] -= k;
                    minus[(off + u, off + w)] -= k;
                }
            }
        }
        off += len;
    }
    // Mixed-spin Hartree block. Concatenate the coefficient panels
    // without identifying alpha and beta orbitals. Distinct occupied
    // dimensions and empty spin channels are allowed.
    if r.spins.len() == 2 {
        let (a, b) = (&r.spins[0], &r.spins[1]);
        let (va, vb) = (n - a.occ, n - b.occ);
        let ma = a.occ * va;
        if ma > 0 && m > ma {
            let c = ndarray::concatenate![ndarray::Axis(1), a.c.view(), b.c.view()];
            let ab = eri.block(
                &c,
                0..a.occ,
                a.occ..n,
                n..n + b.occ,
                n + b.occ..2 * n,
                scratch_mb,
            )?;
            for u in 0..ma {
                for w in 0..m - ma {
                    let t = 2. * ab[(u / va, u % va, w / vb, w % vb)];
                    plus[(u, ma + w)] += t;
                    plus[(ma + w, u)] += t;
                }
            }
        }
    }
    if let Some(env) = op.solvent {
        // The reaction field is the derivative with respect to the
        // spin-summed density. It acts only in A+B. A unit symmetric
        // transition contributes both ia and ai to the input density.
        let mut j = 0;
        for a in &r.spins {
            for i in 0..a.occ {
                for k in a.occ..n {
                    let d = Mat::from_shape_fn((n, n), |(u, v)| {
                        a.c[(u, i)] * a.c[(v, k)] + a.c[(u, k)] * a.c[(v, i)]
                    });
                    let w = env.field.apply(&d)?;
                    let mut row = 0;
                    for t in &r.spins {
                        let z = super::frame::mo(t.c, &w);
                        for p in 0..t.occ {
                            for q in t.occ..n {
                                plus[(row, j)] += r.weight() * z[(p, q)];
                                row += 1;
                            }
                        }
                    }
                    j += 1;
                }
            }
        }
    }
    Ok(Blocks {
        plus,
        minus,
        diagonal: ax == 0.,
    })
}

/// Maximum absolute element in a finite derivative or residual. Propagate
/// failed numerical values as infinity so a NaN never passes a comparison.
pub(super) fn maximum(a: &Mat) -> f64 {
    a.iter().fold(0.0_f64, |m, x| {
        if x.is_finite() {
            m.max(x.abs())
        } else {
            f64::INFINITY
        }
    })
}

/// Solve a real symmetric indefinite linear system for all nuclear and
/// electric directions at once. A vanishing singular value invalidates
/// the isolated-state derivative. No eigenvalue is dropped or shifted.
/// The relative roundoff floor scales with dimension and spectral norm.
pub(super) fn solve(l: &LinAlg, a: &Mat, b: &Mat, name: &str) -> Result<(Mat, f64)> {
    ensure!(
        a.nrows() == a.ncols()
            && a.nrows() == b.nrows()
            && maximum(&(a - &a.t())) < 1e-9
            && maximum(b).is_finite(),
        "invalid symmetric system for {name}"
    );
    let (w, u) = l
        .eigh_divide_conquer(a)
        .with_context(|| format!("diagonalizing {name}"))?;
    let largest = w.iter().fold(1.0_f64, |m, t| m.max(t.abs()));
    let smallest = w.iter().fold(f64::INFINITY, |m, t| m.min(t.abs()));
    let floor = (128. * f64::EPSILON * a.nrows() as f64 * largest).max(1e-10);
    ensure!(w.iter().all(|v|v.is_finite()) && smallest>floor,
        "singular {name} (minimum absolute eigenvalue {smallest:.3e}). An isolated stationary solution is required");
    let mut rhs = l.matmul_views(u.t(), b.view());
    for (mut row, e) in rhs.rows_mut().into_iter().zip(&w) {
        row /= *e;
    }
    let x = l.matmul(&u, &rhs);
    let residual = maximum(&(l.matmul(a, &x) - b));
    ensure!(
        residual < 1e-8 * (1. + maximum(b)),
        "{name} solution lost accuracy (residual {residual:.3e})"
    );
    Ok((x, residual))
}

/// The orbital gap becomes a matrix in a noncanonical, moving frame.
/// Its action on a fixed ia array is X F_vv - F_oo X.
fn gap(x: &Mat, f: &Mat) -> Mat {
    let o = x.nrows();
    x.dot(&f.slice(s![o.., o..])) - f.slice(s![..o, ..o]).dot(x)
}

/// Build b_x = M_[x] q, transporting the SCF Fock and both transition
/// potentials with the orbital frame. The antisymmetric channel survives
/// TDA even though Y itself is zero there.
pub(super) fn forcing(
    p0: &Mat,
    n0: &Mat,
    coupled: bool,
    f: &Mat,
    t: &Mat,
    u: &Mat,
    scale: f64,
    offset: usize,
    m: usize,
    mut out: ndarray::ArrayViewMut1<'_, f64>,
) {
    let o = p0.nrows();
    let mut p = gap(p0, f);
    let mut n = gap(n0, f);
    p.scaled_add(scale, &t.slice(s![..o, o..]));
    n.scaled_add(scale, &u.slice(s![..o, o..]));
    for (i, (a, b)) in p.iter().zip(n.iter()).enumerate() {
        if coupled {
            out[offset + i] = FRAC_1_SQRT_2 * a;
            out[offset + i + m] = FRAC_1_SQRT_2 * b;
        } else {
            out[offset + i] = 0.5 * (a + b);
        }
    }
}

/// Diagnostics in atomic units. The gradient check here is independent
/// of the Z-vector and hence tests the entire first-order driving term.
pub(super) struct Diagnostics {
    /// Move the solved tangent out at no additional storage cost. Retain
    /// the constraint row last and the normalized sum panel first.
    pub tangent: Mat,
    pub residual: f64,
    pub iterations: usize,
    pub derivative_error: f64,
    pub root_error: f64,
    pub reciprocity_error: f64,
}

/// Change the coupled pencil to (X+Y,X-Y)/sqrt(2) and append the
/// normalization constraint. For TDA only A and the Euclidean metric
/// remain. The extra zero entry in q corresponds to the multiplier.
fn border(blocks: &Blocks, p: &Mat, n: &Mat, omega: f64, coupled: bool) -> (Mat, Mat) {
    let m = p.len();
    let d = if coupled { 2 * m } else { m };
    let mut a = Mat::zeros((d + 1, d + 1));
    let mut q = Mat::zeros((d + 1, 1));
    if coupled {
        a.slice_mut(s![..m, ..m]).assign(&blocks.plus);
        a.slice_mut(s![m..d, m..d]).assign(&blocks.minus);
    } else {
        a.slice_mut(s![..m, ..m])
            .assign(&((&blocks.plus + &blocks.minus) * 0.5));
    }
    for (i, (p, n)) in p.iter().zip(n).enumerate() {
        if coupled {
            a[(i, i + m)] = -omega;
            a[(i + m, i)] = -omega;
            q[(i, 0)] = p * FRAC_1_SQRT_2;
            q[(i + m, 0)] = n * FRAC_1_SQRT_2;
            a[(i, d)] = -q[(i + m, 0)];
            a[(i + m, d)] = -q[(i, 0)];
            a[(d, i + m)] = a[(i + m, d)];
        } else {
            a[(i, i)] -= omega;
            q[(i, 0)] = *p;
            a[(i, d)] = -p;
        }
        a[(d, i)] = a[(i, d)];
    }
    (a, q)
}

/// Solve [ M-omega eta, -eta q; -(eta q)^T, 0 ] for q_x and omega_x.
/// Return the stationary relaxation b_x^T q_y + b_y^T q_x, including
/// field directions. A single block solve handles all perturbations.
/// See also Liu and Liang, JCP 135, 184111 (2011).
pub(super) fn relax(
    r: &Reference,
    op: &Operators<'_>,
    sector: Sector,
    blocks: Option<Blocks>,
    plus: &Mat,
    minus: &Mat,
    omega: f64,
    ref_values: &[f64],
    coupled: bool,
    mut b: Mat,
    h: &mut Mat,
) -> Result<Diagnostics> {
    let d = b.nrows() - 1;
    b *= -1.;
    let l = &r.l;
    let (solution, q, root_error, residual, iterations) = if let Some(blocks) = blocks {
        let (solution, q, root_error, residual) = if let Some(basis) = op.subspace {
            // Complete border for the null space. A single constraint
            // would leave count-1 arbitrary eigenvector rotations.
            let (single, q) = border(&blocks, plus, minus, omega, coupled);
            let u = &basis.u;
            let k = u.ncols();
            let mut a = Mat::zeros((d + k, d + k));
            a.slice_mut(s![..d, ..d])
                .assign(&single.slice(s![..d, ..d]));
            a.slice_mut(s![..d, d..]).assign(&(-u));
            a.slice_mut(s![d.., ..d]).assign(&(-&u.t()));
            let mut rhs = Mat::zeros((d + k, b.ncols()));
            rhs.slice_mut(s![..d, ..]).assign(&b.slice(s![..d, ..]));
            let error = maximum(&l.matmul_views(single.slice(s![..d, ..d]), basis.q.view()));
            let (x, res) = solve(
                l,
                &a,
                &rhs,
                "degenerate excited-state response (check the complete multiplet)",
            )?;
            let mut solution = Mat::zeros(b.dim());
            solution
                .slice_mut(s![..d, ..])
                .assign(&x.slice(s![..d, ..]));
            let weights = l.matmul_views(q.slice(s![..d, ..]).t(), u.view());
            solution
                .slice_mut(s![d.., ..])
                .assign(&l.matmul_views(weights.view(), x.slice(s![d.., ..])));
            (solution, q, error, res)
        } else if coupled {
            let result = reduced::coupled(l, &blocks, plus, minus, omega, &b)?;
            // In molecular regression tests compare *all* amplitude and energy
            // derivatives to the unreduced equations, before any contraction.
            #[cfg(test)]
            {
                let (full, _) = border(&blocks, plus, minus, omega, true);
                let (reference, _) = solve(l, &full, &b, "unreduced state reference")?;
                let delta = maximum(&(&result.0 - &reference));
                eprintln!("state reduced/full tangent error {delta:.4e}");
                assert!(delta < 1e-8 * (1. + maximum(&reference)));
            }
            result
        } else {
            let (a, q) = border(&blocks, plus, minus, omega, false);
            let mut center = l.matmul(&a, &q);
            center[(d, 0)] += 1.;
            let (x, residual) = solve(l, &a, &b, "bordered TDA response (check root degeneracy)")?;
            (x, q, maximum(&center), residual)
        };
        (solution, q, root_error, residual, 0)
    } else {
        matrix_free::excitation(r, op, sector, plus, minus, omega, coupled, &b)?
    };
    ensure!(root_error<2e-7,"state Hessian central eigenpair or normalization is inconsistent (residual {root_error:.3e})");
    let derivative = -l.matmul_views(q.t(), b.view());
    let omega_error = maximum(&(&derivative - &solution.slice(s![d.., ..])));
    ensure!(
        omega_error < 2e-6 * (1. + maximum(&derivative)),
        "state response lost the excitation energy derivative (error {omega_error:.3e})"
    );
    let mut derivative_error = 0.0_f64;
    for (pred, actual) in derivative.iter().zip(ref_values) {
        ensure!(
            pred.is_finite() && actual.is_finite(),
            "non-finite first derivative of the state excitation"
        );
        derivative_error = derivative_error.max((pred - actual).abs());
    }
    ensure!(derivative_error<2e-5,
        "state Hessian orbital response disagrees with the relaxed force or dipole by {derivative_error:.3e} au");
    // The last row of b is zero. Its sign was reversed for the solve.
    let correction = l.matmul_views(b.t(), solution.view());
    // For a symmetric bordered matrix, b_x^T A^{-1} b_y must equal
    // b_y^T A^{-1} b_x independently of the final Hessian symmetrization.
    let reciprocity_error = maximum(&(&correction - &correction.t()));
    ensure!(
        reciprocity_error < 1e-8 * (1. + maximum(&correction)),
        "state response lost reciprocity (error {reciprocity_error:.3e})"
    );
    *h -= &correction;
    *h -= &correction.t();
    Ok(Diagnostics {
        tangent: solution,
        iterations,
        residual,
        derivative_error,
        root_error,
        reciprocity_error,
    })
}

/// Validate the normalization border against a complete signed spectral
/// sum. The two positive eigenvalues are nondegenerate. Their negative
/// partners have a finite contribution even for the chosen first root.
#[test]
fn analytical_singlet_signed_partners() -> Result<()> {
    use crate::numeric::linalg::Backend;
    let l = LinAlg::new(Backend::Auto)?;
    let energies = [0.35, 0.68];
    let u = ndarray::array![[0.8, -0.6], [0.6, 0.8]];
    let scale = [0.84, 1.21];
    let p = Mat::from_shape_fn((2, 2), |(i, j)| u[(i, j)] * scale[j]);
    let n = Mat::from_shape_fn((2, 2), |(i, j)| u[(i, j)] / scale[j]);
    // (A+B)p=Omega n and (A-B)n=Omega p. Every column satisfies p^T n=1.
    let diag = Mat::from_diag(&ndarray::arr1(&energies));
    let blocks = Blocks {
        plus: n.dot(&diag).dot(&n.t()),
        minus: p.dot(&diag).dot(&p.t()),
        diagonal: false,
    };
    let (a, q) = border(
        &blocks,
        &p.slice(s![.., 0..1]).to_owned(),
        &n.slice(s![.., 0..1]).to_owned(),
        energies[0],
        true,
    );
    let b = ndarray::array![
        [0.1, -0.2],
        [0.02, 0.08],
        [0.25, 0.12],
        [-0.18, 0.21],
        [0., 0.]
    ];
    let (answer, _) = solve(&l, &a, &(-&b), "analytical singlet spectral check")?;
    let (reconstructed, _, _, _) = reduced::coupled(
        &l,
        &blocks,
        &p.slice(s![.., 0..1]).to_owned(),
        &n.slice(s![.., 0..1]).to_owned(),
        energies[0],
        &(-&b),
    )?;
    assert!(maximum(&(reconstructed - &answer)) < 1e-12);
    let actual = b.t().dot(&answer);
    let mut sum = Mat::zeros((2, 2));
    let mut positive = sum.clone();
    for i in 0..2 {
        for sign in [1., -1.] {
            if i == 0 && sign > 0. {
                continue;
            }
            let v = Mat::from_shape_fn((4, 1), |(j, _)| {
                FRAC_1_SQRT_2
                    * if j < 2 {
                        p[(j, i)]
                    } else {
                        sign * n[(j - 2, i)]
                    }
            });
            let projection = v.t().dot(&b.slice(s![..4, ..]));
            let weight = sign / (energies[0] - sign * energies[i]);
            sum.scaled_add(weight, &projection.t().dot(&projection));
            if sign > 0. {
                positive.scaled_add(weight, &projection.t().dot(&projection));
            }
        }
    }
    assert!(maximum(&(&answer.slice(s![4.., ..]) - q.t().dot(&b))) < 1e-12);
    assert!(maximum(&(&actual - &positive)) > 1e-3);
    assert!(maximum(&(actual - sum)) < 1e-12);
    Ok(())
}

/// The pure GGA elimination must retain negative partners, reject a second
/// zero mode at a degenerate pole, and never take a root of a negative gap.
#[test]
fn analytical_singlet_diagonal_elimination() -> Result<()> {
    use crate::numeric::linalg::Backend;
    let l = LinAlg::new(Backend::Auto)?;
    let mut blocks = Blocks {
        plus: ndarray::array![[0.8, 0.], [0., 0.9]],
        minus: ndarray::array![[0.2, 0.], [0., 0.4]],
        diagonal: true,
    };
    let p = ndarray::array![[FRAC_1_SQRT_2, 0.]];
    let n = &p * 2.;
    let b = ndarray::array![
        [0.03, 0.01],
        [0.2, -0.5],
        [-0.2, 0.12],
        [0.09, 0.1],
        [0., 0.]
    ];
    let (full, _) = border(&blocks, &p, &n, 0.4, true);
    let (reference, _) = solve(&l, &full, &b, "diagonal reference")?;
    let (x, _, central, res) = reduced::coupled(&l, &blocks, &p, &n, 0.4, &b)?;
    assert!(central < 1e-13 && res < 1e-13 && maximum(&(x - reference)) < 1e-12);
    blocks.plus[(1, 1)] = 0.4;
    let e = reduced::coupled(&l, &blocks, &p, &n, 0.4, &b).unwrap_err();
    assert!(e.to_string().contains("singular"));
    blocks.minus[(1, 1)] = -0.1;
    let e = reduced::coupled(&l, &blocks, &p, &n, 0.4, &b).unwrap_err();
    assert!(e.to_string().contains("gap"));
    Ok(())
}
