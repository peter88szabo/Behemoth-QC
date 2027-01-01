//! Spin-adapted real Casida pencil in occupied-major order.
//! Check the metric normalization and residual on the active space.
use super::{Mat, Spin};
use crate::{
    correlation::cc2::equations::pair, hamiltonian::tddft::solve_coupled, numeric::linalg::LinAlg,
};
use anyhow::{ensure, Result};
use ndarray::{s, Array1};

/// The spatial excitation pencil combines occupied and virtual Fock
/// blocks, packed MO pair integrals and the local spin kernel on the grid.
#[derive(Clone, Copy)]
pub(super) struct Space {
    pub o: usize,
    pub v: usize,
    pub spin: Spin,
    pub tda: bool,
    pub exchange: f64,
}

impl Space {
    pub fn len(self) -> usize {
        self.o * self.v
    }

    /// Form the real A and B matrices in Eh. The Hartree term contributes
    /// only to the singlet. Exchange uses two different permutations.
    /// A supplied G_x already includes the exact-exchange coefficients.
    pub fn matrices(self, f: &Mat, g: &Mat, gx: Option<&Mat>, local: Option<&Mat>) -> (Mat, Mat) {
        let (exchange, factor) = gx.map_or((g, self.exchange), |k| (k, 1.));
        let q = self.len();
        let mut a = Mat::zeros((q, q));
        let mut b = Mat::zeros((q, q));
        for u in 0..q {
            let (i, r) = (u / self.v, self.o + u % self.v);
            for t in 0..=u {
                let (j, h) = (t / self.v, self.o + t % self.v);
                let mut field = (1. + self.spin.sign()) * g[(pair(i, r), pair(j, h))];
                if let Some(k) = local {
                    field += k[(u, t)];
                }
                let mut diag = field - factor * exchange[(pair(i, j), pair(r, h))];
                if i == j {
                    diag += f[(r, h)];
                }
                if r == h {
                    diag -= f[(j, i)];
                }
                let cross = field - factor * exchange[(pair(i, h), pair(j, r))];
                a[(u, t)] = diag;
                a[(t, u)] = diag;
                b[(u, t)] = cross;
                b[(t, u)] = cross;
            }
        }
        (a, b)
    }

    /// Reshape the requested spatial amplitude. The de-excitation block
    /// of TDA is exactly zero in all contractions.
    pub fn xy(self, z: &Array1<f64>) -> (Mat, Mat) {
        let block = |i| Mat::from_shape_fn((self.o, self.v), |(u, v)| z[i + u * self.v + v]);
        (
            block(0),
            if self.tda {
                Mat::zeros((self.o, self.v))
            } else {
                block(self.len())
            },
        )
    }

    /// Action of diag(I,-I) or the TDA identity.
    pub fn metric(self, z: &Array1<f64>) -> Array1<f64> {
        let mut u = z.clone();
        if !self.tda {
            u.slice_mut(s![self.len()..]).mapv_inplace(|x| -x);
        }
        u
    }

    /// M_x z including a separate local contribution dK^s (X+Y).
    pub fn action(self, a: &Mat, b: &Mat, z: &Array1<f64>, local: &Mat) -> Array1<f64> {
        let q = self.len();
        let x = z.slice(s![..q]);
        let mut out = a.dot(&x);
        let k = Array1::from_iter(local.iter().copied());
        out += &k;
        if self.tda {
            return out;
        }
        let y = z.slice(s![q..]);
        out += &b.dot(&y);
        let mut u = Array1::zeros(2 * q);
        u.slice_mut(s![..q]).assign(&out);
        u.slice_mut(s![q..]).assign(&(b.dot(&x) + a.dot(&y) + k));
        u
    }
}

/// Dense eigenvectors form a spectral factorization of the normalized
/// state response. The number of printed roots never truncates it.
pub(super) struct Roots {
    pub space: Space,
    pub energies: Vec<f64>,
    pub vectors: Mat,
    a: Mat,
    b: Mat,
    /// Number of excluded configurations per metric branch. In the
    /// full MO representation their amplitudes are identically zero.
    skip: usize,
}
impl Roots {
    /// Solve the uncorrected hybrid problem and recover X-Y from the
    /// second Casida equation. Reject an unstable or singular spectrum.
    pub fn new(l: &LinAlg, space: Space, a: Mat, b: Mat, frozen: usize) -> Result<Self> {
        let q = space.len();
        ensure!(frozen < space.o, "empty TD double-hybrid parent space");
        let skip = frozen * space.v;
        let active = q - skip;
        let aa = a.slice(s![skip.., skip..]).to_owned();
        let bb = b.slice(s![skip.., skip..]).to_owned();
        let (energies, vectors) = if space.tda {
            let (d, modes) = l.eigh_divide_conquer(&aa)?;
            let mut v = Mat::zeros((q, active));
            v.slice_mut(s![skip.., ..]).assign(&modes);
            (d.to_vec(), v)
        } else {
            let (e, p, amb, _) = solve_coupled(l, &aa, &bb, 1e-10, "double-hybrid parent")?;
            ensure!(
                amb.is_some_and(|x| x > 1e-10) && e[0] > 1e-9,
                "double-hybrid parent A-B or frequency is singular"
            );
            let mut n = l.matmul(&(aa + bb), &p);
            for (mut col, &w) in n.columns_mut().into_iter().zip(&e) {
                col /= w;
            }
            let mut v = Mat::zeros((2 * q, active));
            v.slice_mut(s![skip..q, ..]).assign(&((&p + &n) * 0.5));
            v.slice_mut(s![q + skip.., ..]).assign(&((&p - &n) * 0.5));
            (e, v)
        };
        ensure!(
            energies.iter().all(|w| w.is_finite() && *w > 1e-9)
                && vectors.iter().all(|x| x.is_finite()),
            "unstable, unresolved or nonfinite double-hybrid parent"
        );
        Ok(Self {
            space,
            energies,
            vectors,
            a,
            b,
            skip,
        })
    }

    /// Only retained rows are stationarity equations. Coupling to the
    /// omitted rows does not constrain a projected eigenproblem.
    fn error(&self, r: &Array1<f64>) -> f64 {
        r.iter()
            .enumerate()
            .filter(|(i, _)| i % self.space.len() >= self.skip)
            .map(|(_, x)| x.abs())
            .fold(0., f64::max)
    }

    /// Check the full eigenpair before the post-SCF correction.
    pub fn check(&self, i: usize) -> Result<()> {
        let z = self.vectors.column(i).to_owned();
        let n = self.space.metric(&z);
        let error = self.space.action(
            &self.a,
            &self.b,
            &z,
            &Mat::zeros((self.space.o, self.space.v)),
        ) - &n * self.energies[i];
        ensure!(
            (z.dot(&n) - 1.).abs() < 1e-8
                && error.iter().all(|v| v.is_finite())
                && self.error(&error) < 1e-8,
            "TD double-hybrid parent normalization or root residual failed at root {}",
            i + 1
        );
        Ok(())
    }
}
