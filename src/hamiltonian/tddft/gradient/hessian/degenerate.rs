//! Analytical effective Hamiltonian for an isolated degenerate cluster.
//!
//! In a common real parallel-transport gauge the derivatives are
//! symmetric *matrices* in the cluster. Energy ordering at a crossing is
//! generally not differentiable. Use the complete border Eta Q in the
//! Casida pencil and set Q^T Eta Q_x=0. Only the resolvent outside the
//! cluster is then sampled. Polarization of quadratic forms gives the
//! off-diagonal derivatives with no division by an internal energy gap.
//! The trace divided by the dimension is a smooth scalar observable.

use super::*;

/// Columns of the cluster, with Q^T U=I, U=Eta Q. The input X+Y and
/// X-Y are flattened in the central ia ordering, before any lift of a
/// restricted triplet to the two spin channels. TDA has U=Q=X.
pub(super) struct Basis {
    pub q: Mat,
    pub u: Mat,
}
impl Basis {
    pub fn new<'a>(
        amplitudes: impl Iterator<Item = (&'a [Mat], &'a [Mat])>,
        count: usize,
        coupled: bool,
    ) -> Result<Self> {
        let mut x = Vec::new();
        let mut y = Vec::new();
        for (p, n) in amplitudes {
            x.extend(p.iter().flat_map(|t| t.iter().copied()));
            y.extend(n.iter().flat_map(|t| t.iter().copied()));
        }
        ensure!(
            count > 1 && x.len() == y.len() && !x.is_empty() && x.len() % count == 0,
            "invalid response basis for degenerate manifold"
        );
        let m = x.len() / count;
        let q = if coupled {
            Mat::from_shape_fn((2 * m, count), |(i, j)| {
                let k = j * m + i % m;
                std::f64::consts::FRAC_1_SQRT_2 * if i < m { x[k] } else { y[k] }
            })
        } else {
            Mat::from_shape_fn((m, count), |(i, j)| x[j * m + i])
        };
        let u = Mat::from_shape_fn(q.dim(), |(i, j)| q[((i + m) % q.nrows(), j)]);
        let err = response::maximum(&(q.t().dot(&u) - Mat::eye(count)));
        ensure!(
            err < 2e-7,
            "nonorthogonal Casida subspace, metric error {err:.3e}"
        );
        Ok(Self { q, u })
    }
}

/// One element (i,j) of the real effective Hamiltonian. Diagonal elements
/// include the ground-state contribution. Each off-diagonal is obtained
/// as F[(i+j)/sqrt(2)] - (F[i]+F[j])/2 in the same gauge.
#[derive(Debug, Clone)]
pub struct StateMatrixElement {
    /// Local zero-based indices within the cluster.
    pub pair: [usize; 2],
    /// Cartesian energy derivatives in Eh/bohr, atom then axis.
    pub gradient: Vec<f64>,
    /// Cartesian curvatures in Eh/bohr^2.
    pub hessian: Mat,
    /// Permanent-dipole matrix element in e bohr.
    pub dipole: [f64; 3],
    /// Mixed derivative of the dipole with nuclear coordinates, in e.
    pub dipole_derivatives: Option<Mat>,
}

impl StateMatrixElement {
    /// Form signed sums in a common electronic gauge.
    fn add(&mut self, weight: f64, u: &Self) {
        for (x, y) in self.gradient.iter_mut().zip(&u.gradient) {
            *x += weight * y;
        }
        self.hessian.scaled_add(weight, &u.hessian);
        for (x, y) in self.dipole.iter_mut().zip(u.dipole) {
            *x += weight * y;
        }
        if let (Some(a), Some(b)) = (&mut self.dipole_derivatives, &u.dipole_derivatives) {
            a.scaled_add(weight, b);
        }
    }
}

/// Common energy and derivatives of an isolated block. The independent
/// entries are ordered as the r diagonals then i<j in lexicographic order.
/// A different real orthogonal gauge conjugates every derivative matrix.
#[derive(Debug)]
pub struct DegenerateStateHessian {
    pub first_root: usize,
    pub count: usize,
    /// E0 + omega or G0 + omega in hartree.
    pub energy: f64,
    pub elements: Vec<StateMatrixElement>,
    pub solver: StateHessianSolver,
    /// Worst CPKS, central, amplitude and adjoint errors over the probes.
    pub residuals: [f64; 4],
    pub total_seconds: f64,
}

impl DegenerateStateHessian {
    /// Gauge-invariant derivatives of the mean total energy and mean
    /// permanent dipole. These do not resolve vibronic splittings.
    pub fn centroid(&self) -> StateMatrixElement {
        let mut mean = self.elements[0].clone();
        let k = 1. / self.count as f64;
        mean.add(k - 1., &self.elements[0]);
        for e in &self.elements[1..self.count] {
            mean.add(k, e);
        }
        mean
    }

    /// Analytic branch slopes and curvatures along R+t v. The displacement
    /// is supplied in atom-major Cartesian order. Diagonalize V_i g_i
    /// first and diagonalize v^T H v only inside remaining equal-slope
    /// groups. This operation is invariant under rotation of the basis.
    /// No single 3N x 3N branch Hessian is implied.
    pub fn directional(&self, v: &[f64]) -> Result<Vec<(f64, f64)>> {
        ensure!(
            v.len() == self.elements[0].gradient.len() && v.iter().all(|x| x.is_finite()),
            "invalid displacement direction"
        );
        let mut g = Mat::zeros((self.count, self.count));
        let mut h = Mat::zeros(g.dim());
        let v = ndarray::ArrayView1::from(v);
        for el in &self.elements {
            let [i, j] = el.pair;
            let slope = el.gradient.iter().zip(v).map(|(x, y)| x * y).sum();
            let curv = v.dot(&el.hessian.dot(&v));
            g[(i, j)] = slope;
            g[(j, i)] = slope;
            h[(i, j)] = curv;
            h[(j, i)] = curv;
        }
        let l = LinAlg::new(crate::numeric::linalg::Backend::Auto)?;
        let (slope, c) = l.eigh(&g)?;
        let h = c.t().dot(&h).dot(&c);
        let mut out = vec![];
        let mut start = 0;
        let tol = 1e-8 * v.dot(&v).sqrt();
        while start < self.count {
            let mut end = start + 1;
            while end < self.count && (slope[end] - slope[start]).abs() <= tol {
                end += 1;
            }
            if end == start + 1 {
                // A resolved slope already defines its branch. A singleton
                // ndarray slice can have zero strides on both axes.
                out.push((slope[start], h[(start, start)]));
            } else {
                let (curv, _) = l.eigh(&h.slice(s![start..end, start..end]).to_owned())?;
                out.extend(curv.iter().enumerate().map(|(a, &x)| (slope[start + a], x)));
            }
            start = end;
        }
        Ok(out)
    }
}

/// Compute a complete, contiguous and exactly degenerate block starting at
/// the zero-based root 'first'. Supports real singlet, longitudinal triplet
/// or spin-conserving UKS TDA/TDDFT. A common SCF and eigensolve supply the
/// polarization probes, eliminating phase matching between calculations.
/// No off-geometry evaluations are used. Set solvent only for equilibrium.
pub fn degenerate_excited_state_hessian(
    mol: &mut Molecule,
    scf: &RksOptions,
    opt: &ExactResponseOptions,
    spec: &str,
    first: usize,
    count: usize,
    with_ir: bool,
    solvent: Option<&ContinuumSolvation>,
) -> Result<DegenerateStateHessian> {
    let start = Instant::now();
    ensure!(
        count >= 2 && first.checked_add(count).is_some(),
        "a multiplet requires at least two consecutive roots"
    );
    ensure!(
        opt.root_following.is_none() && mol.method.tddft_guess_history.is_none(),
        "a degenerate Hessian requires an independent reference"
    );
    let (_, mut opt, _) = response_settings(scf, opt)?;
    opt.gradient_response_tolerance = opt.gradient_response_tolerance.min(1e-10);
    opt.zvector_tolerance = opt.zvector_tolerance.min(1e-10);
    let target = Target { first, count };
    let mut elements = Vec::new();
    let mut residuals = [0.0_f64; 4];
    let mut energy = 0.;
    let mut solver = StateHessianSolver::Auto;
    macro_rules! collect {
        ($states:expr) => {{
            for state in $states {
                let g = state.gradient;
                energy = g.ground_state_energy + g.excitation_energy;
                solver = state.solver;
                for (w, x) in residuals.iter_mut().zip([
                    state.cpks_residual,
                    state.root_residual,
                    state.amplitude_residual,
                    state.first_derivative_error,
                ]) {
                    *w = w.max(x);
                }
                let i = elements.len();
                elements.push(StateMatrixElement {
                    pair: [i, i],
                    gradient: g.total.into_iter().flatten().collect(),
                    hessian: state.hessian,
                    dipole: g.dipole.excited_state,
                    dipole_derivatives: state.dipole_derivatives,
                });
            }
        }};
    }
    if opt.spin_channel == ExactSpinChannel::Unrestricted {
        collect!(spin::state_hessian(
            mol, scf, &opt, spec, target, with_ir, solvent
        )?);
    } else {
        collect!(state_hessian(
            mol, scf, &opt, spec, target, with_ir, solvent, None
        )?);
    }
    ensure!(
        elements.len() == count * (count + 1) / 2,
        "incomplete response multiplet"
    );
    let (diag, mixed) = elements.split_at_mut(count);
    let mut off = mixed.iter_mut();
    for i in 0..count {
        for j in i + 1..count {
            let term = off.next().unwrap();
            term.pair = [i, j];
            term.add(-0.5, &diag[i]);
            term.add(-0.5, &diag[j]);
        }
    }
    Ok(DegenerateStateHessian {
        first_root: first,
        count,
        energy,
        elements,
        solver,
        residuals,
        total_seconds: start.elapsed().as_secs_f64(),
    })
}
