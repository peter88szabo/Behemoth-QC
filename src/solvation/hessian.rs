//! Equilibrium C-PCM contribution to a TDDFT state Lagrangian.
//!
//! With V(X) the nuclear plus electronic potential at moving surface
//! sites and S q = -f V, the variational solvent term is V^T q / 2.
//! In the excited-state Lagrangian its density arguments are D, the
//! relaxed difference P, and the normalized symmetric transition Q.
//! By polarization, use three signed energies at D+P (with nuclei),
//! P and Q (without nuclei). This gives D-D/2 + P-D + Q-Q/2 including
//! all nuclear terms, with no quadratic P-P contribution.
//!
//! All potentials, charges and derivatives are in atomic units.
//! Assumes one equilibrium dielectric and a fixed retained surface
//! topology. The optical vertical kernel has a different Lagrangian.

mod surface;

use super::{ContinuumSolvation, ReactionFieldResponse, SolventResponse};
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::integrals::{
    eri_mcmurchie::ContractedGaussian, hessian::OneElectronPair,
    molecular_spherical_basis::MolecularSphericalBasis,
};
use crate::molecule::Molecule;
use anyhow::{ensure, Context, Result};
use ndarray::Array2;

type Mat = Array2<f64>;
type Channels<T> = [T; 3];
const SIGNS: Channels<f64> = [1., -1., 1.];

/// One tensor for the CPKS kernel, the Casida blocks and the explicit
/// nuclear derivatives. Share the converged cavity and its Cholesky solve.
pub(crate) struct Equilibrium<'a> {
    pub(crate) field: ReactionFieldResponse,
    solvent: &'a ContinuumSolvation,
    rep: RhfBasisRepresentation,
}

impl<'a> Equilibrium<'a> {
    /// Estimate extra storage including construction of the solvent tensor,
    /// three Cartesian AO derivative planes and the charge response vectors.
    pub(crate) fn bytes(mol: &Molecule, solvent: &ContinuumSolvation) -> Result<usize> {
        let q = (mol.atom.len() * 3) as u128;
        let n = mol
            .atom
            .iter()
            .flat_map(|a| &a.basis.shells)
            .map(|s| s.lshells.len() as u128)
            .sum::<u128>();
        let m = solvent.cavity().len() as u128;
        (8 * (m * (n * (n + 1) + 2 * m + 6 * q + 20) + (4 * q + 10) * n * n))
            .try_into()
            .context("C-PCM response storage overflow")
    }

    /// Build the same equilibrium density-to-potential map used in the
    /// gradient. A sharp, clipping cavity has no smooth area derivative.
    pub(crate) fn new(
        mol: &mut Molecule,
        rep: RhfBasisRepresentation,
        solvent: &'a ContinuumSolvation,
    ) -> Result<Self> {
        let (eps, scaling) = solvent.dielectric_model();
        ensure!(
            solvent.cavity().switching_width > 0.,
            "analytical C-PCM Hessian requires smooth switching"
        );
        let field = ReactionFieldResponse::new(
            mol,
            solvent.cavity(),
            rep,
            eps,
            scaling,
            SolventResponse::Equilibrium,
        )?;
        Ok(Self {
            field,
            solvent,
            rep,
        })
    }

    /// Add q.V_xy + q.S_xy.q/(2f) + b_x.q_y with
    /// b_x = V_x + S_x.q/f and q_y = -f S^-1 b_y. The primitive
    /// potentials here are differentiated at fixed Cartesian AO
    /// coefficients. Orbital and overlap response enter separately.
    /// The three returned operator jets are F_x(D), K_x(P), K_x(Q).
    pub(crate) fn explicit(
        &self,
        mol: &Molecule,
        densities: [&Mat; 3],
        h: &mut Mat,
    ) -> Result<Channels<Vec<Mat>>> {
        let nc = mol.atom.len() * 3;
        let cavity = self.solvent.cavity();
        let ns = cavity.len();
        let scale = self.solvent.conductor_scale();
        if scale == 0. {
            return Ok(std::array::from_fn(|_| {
                vec![Mat::zeros(densities[0].dim()); nc]
            }));
        }
        let mut v: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for c in 0..3 {
            v[c] = self.field.electronic(densities[c])?;
        }
        let mut b: Channels<Mat> = std::array::from_fn(|_| Mat::zeros((nc, ns)));
        for (i, t) in cavity.tesserae.iter().enumerate() {
            for (a, atom) in mol.atom.iter().enumerate() {
                let d: [f64; 3] = std::array::from_fn(|k| atom.coord[k] - t.position[k]);
                let r = d.iter().map(|x| x * x).sum::<f64>().sqrt();
                ensure!(r > 1e-10, "nucleus on C-PCM tessera");
                let z = f64::from(atom.effective_nuclear_charge());
                v[0][i] += z / r;
                for k in 0..3 {
                    let g = -z * d[k] / r.powi(3);
                    b[0][(3 * a + k, i)] += g;
                    b[0][(3 * t.atom + k, i)] -= g;
                }
            }
        }
        let mut q = v;
        for row in &mut q {
            *row = self.solvent.charges_from_potential(row)?;
        }
        for (i, t) in cavity.tesserae.iter().enumerate() {
            for (a, atom) in mol.atom.iter().enumerate() {
                if a == t.atom {
                    continue;
                }
                let d: [f64; 3] = std::array::from_fn(|k| atom.coord[k] - t.position[k]);
                let r = d.iter().map(|x| x * x).sum::<f64>().sqrt();
                let w = q[0][i] * f64::from(atom.effective_nuclear_charge()) / r.powi(3);
                surface::radial(h, a, t.atom, d.map(|x| x / r), 2. * w, -w);
            }
        }
        surface::contract(mol, cavity, scale, &q, &mut b, h);
        let mut ops = self.electronic(mol, densities, &q, &mut b, h)?;
        for c in 0..3 {
            for y in 0..nc {
                let dq = self
                    .solvent
                    .charges_from_potential(b[c].row(y).as_slice().unwrap())?;
                ops[c][y] += &self.field.operator(&dq)?;
                for x in 0..nc {
                    h[(x, y)] +=
                        SIGNS[c] * b[c].row(x).iter().zip(&dq).map(|(x, y)| x * y).sum::<f64>();
                }
            }
        }
        let [mut f, k, t] = ops;
        for (v, p) in f.iter_mut().zip(&k) {
            *v -= p;
        }
        Ok([f, k, t])
    }

    /// One pass over attraction integrals against *unit* surface
    /// charges. Both basis centers and each site's owner move. Scatter
    /// the contracted Hessian immediately and keep only first-derivative
    /// potentials and AO operators, never an AO x surface x 3N tensor.
    fn electronic(
        &self,
        mol: &Molecule,
        densities: [&Mat; 3],
        q: &Channels<Vec<f64>>,
        b: &mut Channels<Mat>,
        h: &mut Mat,
    ) -> Result<Channels<Vec<Mat>>> {
        let sites = &self.solvent.cavity().tesserae;
        let points: Vec<_> = sites.iter().map(|t| (t.position, 1.)).collect();
        let sph = (self.rep == RhfBasisRepresentation::Spherical)
            .then(|| MolecularSphericalBasis::new(mol));
        let cart = |u: &Mat| match &sph {
            Some(s) => s.fold_density_to_cartesian(u),
            None => Ok(u.clone()),
        };
        let d = [
            cart(densities[0])?,
            cart(densities[1])?,
            cart(densities[2])?,
        ];
        let mut aos = Vec::new();
        for (a, atom) in mol.atom.iter().enumerate() {
            for s in &atom.basis.shells {
                for l in &s.lshells {
                    aos.push((
                        a,
                        ContractedGaussian::new(&atom.coord, l, &s.exponents, &s.coefficients),
                    ));
                }
            }
        }
        let n = aos.len();
        ensure!(
            d.iter().all(|u| u.dim() == (n, n)),
            "C-PCM AO dimension mismatch"
        );
        let mut op: Channels<Vec<Mat>> =
            std::array::from_fn(|_| vec![Mat::zeros((n, n)); h.nrows()]);
        let mut pair = OneElectronPair::default();
        for (mu, &(a, u)) in aos.iter().enumerate() {
            for (nu, &(j, v)) in aos[..=mu].iter().enumerate() {
                pair.evaluate(u, v, &points);
                let weights: Channels<f64> = std::array::from_fn(|c| {
                    if mu == nu {
                        d[c][(mu, nu)]
                    } else {
                        d[c][(mu, nu)] + d[c][(nu, mu)]
                    }
                });
                for (i, term) in pair.v.iter().enumerate() {
                    let owner = sites[i].atom;
                    let w = (0..3).map(|c| SIGNS[c] * weights[c] * q[c][i]).sum::<f64>();
                    term.scatter(&[a, j, owner], w, h);
                    for (p, atom) in [a, j].into_iter().enumerate() {
                        if atom == owner {
                            continue;
                        }
                        for k in 0..3 {
                            let g = term.derivative(p, k);
                            let x = 3 * atom + k;
                            let y = 3 * owner + k;
                            for c in 0..3 {
                                b[c][(x, i)] += g * weights[c];
                                b[c][(y, i)] -= g * weights[c];
                                op[c][x][(mu, nu)] += g * q[c][i];
                                op[c][y][(mu, nu)] -= g * q[c][i];
                            }
                        }
                    }
                }
            }
        }
        for u in op.iter_mut().flatten() {
            for i in 0..n {
                for j in 0..i {
                    u[(j, i)] = u[(i, j)];
                }
            }
            if let Some(s) = &sph {
                *u = s.transform_operator(u)?;
            }
        }
        Ok(op)
    }
}
