//! Project pair and ATM derivatives onto the Cartesian nuclei. The local
//! energy depends on squared separations, coordination numbers (CN), and
//! optionally EEQ charges. The enlarged coordinates (R,CN,q) cost O(N²)
//! storage. Only one global Jacobian contraction is needed after summing
//! all pairs and triples. No 3N by 3N matrix is carried through a triplet.

use super::Jet;
use crate::{
    molecule::Molecule,
    numeric::linalg::{Backend, LinAlg},
};
use anyhow::{ensure, Result};
use ndarray::{s, Array2};

/// Atom-pair geometry in bohr. Internally the radial variable u=R_ij²
/// avoids division by a distance during Cartesian projection.
#[derive(Clone, Copy)]
pub(crate) struct Bond {
    pub i: usize,
    pub j: usize,
    pub delta: [f64; 3],
    pub u: f64,
}

impl Bond {
    pub fn new(mol: &Molecule, i: usize, j: usize) -> Self {
        let delta = std::array::from_fn(|a| mol.atom[i].coord[a] - mol.atom[j].coord[a]);
        let u = delta.iter().map(|x| x * x).sum();
        Self { i, j, delta, u }
    }
    /// Nonzero derivative entries for the squared separation.
    pub fn slopes(self) -> [(usize, f64); 6] {
        std::array::from_fn(|i| {
            if i < 3 {
                (3 * self.i + i, 2. * self.delta[i])
            } else {
                (3 * self.j + i - 3, -2. * self.delta[i - 3])
            }
        })
    }
    /// Add scale times f(u)_XY. Two on-site blocks have plus signs,
    /// two interatomic blocks have minus signs. Include f' u_XY even
    /// if the geometry is not stationary.
    pub fn curvature(self, h: &mut Array2<f64>, scale: f64, f: Jet<1>) {
        for i in 0..3 {
            for j in 0..3 {
                let c = scale
                    * (4. * self.delta[i] * self.delta[j] * f.h[0][0]
                        + if i == j { 2. * f.d[0] } else { 0. });
                h[(3 * self.i + i, 3 * self.i + j)] += c;
                h[(3 * self.j + i, 3 * self.j + j)] += c;
                h[(3 * self.i + i, 3 * self.j + j)] -= c;
                h[(3 * self.j + i, 3 * self.i + j)] -= c;
            }
        }
    }
}

/// One local input to a pair or triplet. CN and q are independent until
/// the final projection. Their first derivatives may span all atoms.
#[derive(Clone, Copy)]
pub(crate) enum Variable {
    Distance(Bond),
    Cn(usize),
    Charge(usize),
}

/// A scalar correction and its first two derivatives. After projection
/// the gradient is in Eh/bohr, the Hessian in Eh/bohr², atom-major.
pub(crate) struct Derivatives {
    pub energy: f64,
    pub gradient: Vec<f64>,
    pub hessian: Array2<f64>,
}

impl Derivatives {
    pub fn zeros(dim: usize) -> Self {
        Self {
            energy: 0.,
            gradient: vec![0.; dim],
            hessian: Array2::zeros((dim, dim)),
        }
    }

    /// Accumulate an independent radial energy and both Cartesian orders.
    pub fn pair(&mut self, b: Bond, f: Jet<1>) {
        self.energy += f.v;
        for (x, u) in b.slopes() {
            self.gradient[x] += f.d[0] * u
        }
        b.curvature(&mut self.hessian, 1., f);
    }

    /// Apply the sparse squared-distance Jacobian and its constant second
    /// derivative. Handles all direct, mixed, and environment terms.
    pub fn add<const N: usize>(&mut self, n: usize, vars: [Variable; N], e: Jet<N>) {
        let mut slopes = [[(0, 0.); 6]; N];
        let mut counts = [1; N];
        self.energy += e.v;
        for (s, var) in vars.into_iter().enumerate() {
            match var {
                Variable::Distance(b) => {
                    slopes[s] = b.slopes();
                    counts[s] = 6;
                    b.curvature(&mut self.hessian, e.d[s], Jet::variable(b.u, 0));
                }
                Variable::Cn(i) => slopes[s][0] = (3 * n + i, 1.),
                Variable::Charge(i) => slopes[s][0] = (4 * n + i, 1.),
            }
        }
        for i in 0..N {
            for &(x, a) in &slopes[i][..counts[i]] {
                self.gradient[x] += e.d[i] * a;
                for j in 0..N {
                    for &(y, b) in &slopes[j][..counts[j]] {
                        self.hessian[(x, y)] += a * e.h[i][j] * b;
                    }
                }
            }
        }
    }

    /// H = J^t H_ext J + sum_s E_s H(s). Each CN increment is the
    /// same at the two sites. For D4, the q block is an implicit function
    /// at fixed total molecular charge. Solve its tangent and adjoint
    /// equations once, independent of the number of dispersion terms.
    pub fn project(
        self,
        mol: &Molecule,
        counts: &[(Bond, Jet<1>)],
        charges: Option<&[f64]>,
    ) -> Result<Self> {
        let n = mol.atom.len();
        let dim = 3 * n;
        let size = self.gradient.len();
        ensure!(
            size == if charges.is_some() { 5 * n } else { 4 * n },
            "invalid dispersion response dimensions"
        );
        let mut jac = Array2::zeros((size, dim));
        jac.slice_mut(s![..dim, ..]).diag_mut().fill(1.);
        let mut h = Array2::zeros((dim, dim));
        for &(b, f) in counts {
            let i = dim + b.i;
            let j = dim + b.j;
            for (x, u) in b.slopes() {
                jac[(i, x)] += f.d[0] * u;
                jac[(j, x)] += f.d[0] * u;
            }
            b.curvature(&mut h, self.gradient[i] + self.gradient[j], f);
        }
        if let Some(q) = charges {
            let dq = crate::properties::eeq_charges::charge_hessian_response(
                mol,
                q,
                &self.gradient[4 * n..],
                &mut h,
            )?;
            jac.slice_mut(s![4 * n.., ..]).assign(&dq);
        }
        let l = LinAlg::new(Backend::Auto)?;
        let gradient = jac
            .columns()
            .into_iter()
            .map(|col| col.iter().zip(&self.gradient).map(|(x, g)| x * g).sum())
            .collect();
        h += &l.matmul_views(jac.t(), l.matmul(&self.hessian, &jac).view());
        Ok(Self {
            energy: self.energy,
            gradient,
            hessian: h,
        })
    }
}
