//! Electric observables shared by the restricted exciton and TDDFT
//! response solvers. Operators use positive position integrals and a
//! continuous real eigenvector gauge. IR instead needs the derivative of
//! the permanent dipole on a single surface.

use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::integrals::hessian::position_response;
use crate::molecule::Molecule;
use anyhow::Result;
use ndarray::{Array1, Array2};
use std::f64::consts::SQRT_2;
type Mat = Array2<f64>;
type Tensor = [[f64; 3]; 3];

/// Spin-allowed S0 -> Sn optical properties at a single molecular geometry.
/// The real amplitudes are in the continuous, symplectically normalized
/// gauge of the isolated state. Units are atomic throughout.
#[derive(Debug)]
pub struct OpticalResponse {
    /// sqrt(2) sum_ia (X+Y)_ia <i|r|a>, in e bohr.
    pub transition_dipole: [f64; 3],
    /// d mu_0n / d R. Rows run over the 3N Cartesian coordinates in bohr.
    pub transition_derivatives: Mat,
    /// Ground-state static electronic polarizability in bohr^3.
    /// The BSE model uses its complete charge block. TDDFT uses the
    /// variational ground-state CPKS response even for a TDA excitation.
    pub static_polarizability: Tensor,
    /// Ground-state d alpha(0) / d R in bohr^2, only for static_raman.
    pub static_derivatives: Option<Vec<Tensor>>,
}

/// Contraction of d(<i|r|a>) at fixed particle-hole weights, split into
/// motion of the AOs and response of the MO coefficients dC=C U.
pub(crate) struct PositionOperator {
    ao: Mat,
    orbital: [Mat; 3],
}

impl PositionOperator {
    /// Embed the weighted transition in the complete MO frame, including
    /// spectator rows in the rotation. position_response differentiates
    /// sum_A Z_A R_A - Tr(P r). Subtracting it from the nuclear term
    /// leaves the positive electronic position derivative only.
    pub(crate) fn new(
        mol: &Molecule,
        rep: RhfBasisRepresentation,
        c: &Mat,
        ph: &[(usize, usize)],
        weights: &Array1<f64>,
    ) -> Result<(Self, [Mat; 3])> {
        let mut t = Mat::zeros((c.ncols(), c.ncols()));
        for (&(i, a), &v) in ph.iter().zip(weights) {
            t[(i, a)] = SQRT_2 * v;
        }
        let (position, mut ao) = position_response(mol, &c.dot(&t).dot(&c.t()), rep)?;
        ao *= -1.;
        for (i, atom) in mol.atom.iter().enumerate() {
            for j in 0..3 {
                ao[(3 * i + j, j)] += atom.effective_nuclear_charge() as f64;
            }
        }
        let pos = position.map(|r| c.t().dot(&r).dot(c));
        // d(U^t r + r U) contracted with one directed excitation.
        let sym = &t + &t.t();
        let orbital = std::array::from_fn(|j| pos[j].dot(&sym));
        Ok((Self { ao, orbital }, pos))
    }

    /// Explicit + rotation term for perturbation x. U includes the
    /// symmetric overlap (Pulay) part as well as the antisymmetric one.
    pub(crate) fn direction(&self, x: usize, u: &Mat) -> [f64; 3] {
        std::array::from_fn(|j| {
            self.ao[(x, j)]
                + self.orbital[j]
                    .iter()
                    .zip(u)
                    .map(|(r, v)| r * v)
                    .sum::<f64>()
        })
    }
}
