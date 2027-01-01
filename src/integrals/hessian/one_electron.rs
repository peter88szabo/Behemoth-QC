//! First and second derivatives of contracted one-electron integrals.
//!
//! The Hermite expansion of each AO product depends on X=A-B. Attraction
//! additionally depends on Y=P-C through the Coulomb auxiliary table. We
//! differentiate the scalar expansion once per primitive pair, then obtain
//! Y derivatives by incrementing Hermite indices. No displaced integrals
//! or inversions of individual Cartesian factors are needed.

use super::centers::{packed, AttractionDerivatives, PairDerivatives};
use crate::integrals::eri_mcmurchie::{primitive_norm, ContractedGaussian};
use crate::integrals::nuclear_attraction_erf_primitive_and_grad::AuxiliaryRTable;
use crate::molecule::Molecule;
use anyhow::{ensure, Result};
use ndarray::Array2;
use std::f64::consts::PI;

/// A single axis coefficient and its first two derivatives with respect to
/// X = A_i - B_i. These are derivatives, so the quadratic product has a 2.
#[derive(Clone, Copy, Default)]
struct Term(f64, f64, f64);

impl Term {
    #[inline]
    fn scale(self, c: f64) -> Self {
        Self(c * self.0, c * self.1, c * self.2)
    }

    #[inline]
    fn add(self, b: Self) -> Self {
        Self(self.0 + b.0, self.1 + b.1, self.2 + b.2)
    }

    #[inline]
    fn mul(self, b: Self) -> Self {
        Self(
            self.0 * b.0,
            self.1 * b.0 + self.0 * b.1,
            self.2 * b.0 + 2.0 * self.1 * b.1 + self.0 * b.2,
        )
    }
}

/// Construct the one-dimensional Hermite expansion E_t(i,j) in place.
/// The factors P-A and P-B are linear in X with slopes -beta/p and
/// alpha/p respectively. The recurrence reads only old terms t-1,t,t+1.
/// Keep E_0(i,j-2) on the way up. Two more ket raises give
/// E_0(i,j+2) = [(P-B)^2+1/(2p)] E_0 + 2(P-B) E_1 + 2 E_2.
/// Return the kinetic combination for this axis without disturbing E_t(i,j).
fn axis_terms(e: &mut Vec<Term>, i: usize, j: usize, x: f64, alpha: f64, beta: f64) -> Term {
    let inv_p = (alpha + beta).recip();
    let mu = alpha * beta * inv_p;
    let k = (-mu * x * x).exp();
    let q = -2.0 * mu * x;
    e.clear();
    e.resize(i + j + 3, Term::default());
    e[0] = Term(k, q * k, (q * q - 2.0 * mu) * k);
    let pb = Term(x, 1.0, 0.0).scale(alpha * inv_p);
    let pa = Term(x, 1.0, 0.0).scale(-beta * inv_p);
    let mut minus = Term::default();
    for degree in 0..i + j {
        if j >= 2 && degree == i + j - 2 {
            minus = e[0];
        }
        let shift = if degree < i { pa } else { pb };
        let mut previous = Term::default();
        for t in 0..=degree + 1 {
            let current = e[t];
            e[t] = previous
                .scale(0.5 * inv_p)
                .add(shift.mul(current))
                .add(e[t + 1].scale((t + 1) as f64));
            previous = current;
        }
    }
    let plus = pb
        .mul(pb)
        .add(Term(0.5 * inv_p, 0., 0.))
        .mul(e[0])
        .add(pb.mul(e[1]).scale(2.0))
        .add(e[2].scale(2.0));
    e.truncate(i + j + 1);
    let j = j as f64;
    let kinetic = e[0]
        .scale(beta * (2.0 * j + 1.0))
        .add(plus.scale(-2.0 * beta * beta))
        .add(minus.scale(-0.5 * j * (j - 1.0)));
    kinetic
}

/// Cartesian product at fixed Hermite indices. Avoid logarithmic derivatives
/// since a vanishing p or d component can have nonzero derivatives.
#[inline]
fn product(t: [Term; 3]) -> PairDerivatives {
    let [x, y, z] = t;
    PairDerivatives {
        value: x.0 * y.0 * z.0,
        gradient: [x.1 * y.0 * z.0, x.0 * y.1 * z.0, x.0 * y.0 * z.1],
        curvature: [
            x.2 * y.0 * z.0,
            x.1 * y.1 * z.0,
            x.0 * y.2 * z.0,
            x.1 * y.0 * z.1,
            x.0 * y.1 * z.1,
            x.0 * y.0 * z.2,
        ],
    }
}

/// One contracted pair, its value, two orders of derivatives and one
/// attraction term per operator centre. Reusing the workspace avoids any
/// per-nucleus allocation in the molecular loop.
#[derive(Default)]
pub(crate) struct OneElectronPair {
    axes: [Vec<Term>; 3],
    aux: AuxiliaryRTable,
    pub(super) s: PairDerivatives,
    pub(super) t: PairDerivatives,
    pub(crate) v: Vec<AttractionDerivatives>,
}

impl OneElectronPair {
    /// Contract normalized Cartesian primitives with the original library
    /// coefficients. The nuclear charge and electronic minus sign are included.
    pub(crate) fn evaluate(
        &mut self,
        a: ContractedGaussian<'_>,
        b: ContractedGaussian<'_>,
        nuclei: &[([f64; 3], f64)],
    ) {
        self.s = PairDerivatives::ZERO;
        self.t = PairDerivatives::ZERO;
        self.v.clear();
        self.v.resize(nuclei.len(), AttractionDerivatives::ZERO);
        for (&alpha, &ca) in a.exponents.iter().zip(a.coefficients) {
            let wa = ca * primitive_norm(alpha, a.angular);
            for (&beta, &cb) in b.exponents.iter().zip(b.coefficients) {
                let w = wa * cb * primitive_norm(beta, b.angular);
                if w == 0.0 {
                    continue;
                }
                let p = alpha + beta;
                let kin: [Term; 3] = std::array::from_fn(|i| {
                    axis_terms(
                        &mut self.axes[i],
                        a.angular[i] as usize,
                        b.angular[i] as usize,
                        a.center[i] - b.center[i],
                        alpha,
                        beta,
                    )
                });
                let base = std::array::from_fn(|i| self.axes[i][0]);
                let scale = w * (PI / p).powf(1.5);
                self.s.axpy(scale, &product(base));
                for i in 0..3 {
                    let mut terms = base;
                    terms[i] = kin[i];
                    self.t.axpy(scale, &product(terms));
                }
                let angular = std::array::from_fn(|i| self.axes[i].len() - 1);
                for (v, &(c, z)) in self.v.iter_mut().zip(nuclei) {
                    if z == 0.0 {
                        continue;
                    }
                    // Form P-C from relative coordinates to avoid losing
                    // digits under a large rigid translation.
                    let pc = std::array::from_fn(|k| {
                        (alpha * (a.center[k] - c[k]) + beta * (b.center[k] - c[k])) / p
                    });
                    self.aux.prepare_hessian(angular, p, pc);
                    attraction_terms(
                        &self.axes,
                        &self.aux,
                        [alpha / p, beta / p],
                        -z * w * 2.0 * PI / p,
                        v,
                    );
                }
            }
        }
    }
}

/// Accumulate one attraction term in hartree and bohr. For the two AO
/// centres the differential operators are +dX+(alpha/p)dY and
/// -dX+(beta/p)dY. Applying them twice requires both ordered mixed terms.
/// A displacement of C follows by translation, even when C coincides with A.
fn attraction_terms(
    axes: &[Vec<Term>; 3],
    r: &AuxiliaryRTable,
    f: [f64; 2],
    weight: f64,
    out: &mut AttractionDerivatives,
) {
    for (x, &ex) in axes[0].iter().enumerate() {
        for (y, &ey) in axes[1].iter().enumerate() {
            for (z, &ez) in axes[2].iter().enumerate() {
                let e = product([ex, ey, ez]);
                let r0 = weight * r.value(x, y, z, 0);
                let r1 = [
                    weight * r.value(x + 1, y, z, 0),
                    weight * r.value(x, y + 1, z, 0),
                    weight * r.value(x, y, z + 1, 0),
                ];
                let r2 = [
                    weight * r.value(x + 2, y, z, 0),
                    weight * r.value(x + 1, y + 1, z, 0),
                    weight * r.value(x, y + 2, z, 0),
                    weight * r.value(x + 1, y, z + 1, 0),
                    weight * r.value(x, y + 1, z + 1, 0),
                    weight * r.value(x, y, z + 2, 0),
                ];
                out.value += e.value * r0;
                for u in 0..6 {
                    let i = u % 3;
                    let sign_u = if u < 3 { 1.0 } else { -1.0 };
                    out.gradient[u] += sign_u * e.gradient[i] * r0 + f[u / 3] * e.value * r1[i];
                    for v in 0..=u {
                        let j = v % 3;
                        let sign_v = if v < 3 { 1.0 } else { -1.0 };
                        let ij = packed(i, j);
                        out.curvature[packed(u, v)] += sign_u * sign_v * e.curvature[ij] * r0
                            + sign_u * f[v / 3] * e.gradient[i] * r1[j]
                            + sign_v * f[u / 3] * e.gradient[j] * r1[i]
                            + f[u / 3] * f[v / 3] * e.value * r2[ij];
                    }
                }
            }
        }
    }
}

/// Overlap and kinetic integrals of normalized Cartesian AOs. S is
/// dimensionless, T is in hartree. The two centres are ordered A,B.
pub fn overlap_kinetic(
    a: ContractedGaussian<'_>,
    b: ContractedGaussian<'_>,
) -> (PairDerivatives, PairDerivatives) {
    let mut pair = OneElectronPair::default();
    pair.evaluate(a, b, &[]);
    (pair.s, pair.t)
}

/// One contribution <A|-Z/|r-C||B> to the core Hamiltonian in hartree.
/// The operator centre C (bohr) is the third centre of the result.
pub fn nuclear_attraction(
    a: ContractedGaussian<'_>,
    b: ContractedGaussian<'_>,
    center: [f64; 3],
    charge: f64,
) -> AttractionDerivatives {
    let mut pair = OneElectronPair::default();
    pair.evaluate(a, b, &[(center, charge)]);
    pair.v[0]
}

/// Return the three Cartesian position operators and the derivative of
/// the total dipole at fixed AO density, shape (3N,3), in atomic units.
/// A separate response contraction supplies -Tr[P^X r]. Using the same
/// Hermite coefficients as S gives <r_k> = P_g,k E_0 + E_1 on axis k,
/// times the two other E_0 factors and the overlap prefactor. At fixed
/// product centre the derivatives on A,B are opposite. Motion of P_g
/// adds alpha/p or beta/p times S for a displacement along k. Thus rigid
/// translation gives exactly one overlap, also for a shared AO owner.
pub(crate) fn position_response(
    mol: &Molecule,
    total: &Array2<f64>,
    representation: crate::hamiltonian::hartree_fock::RhfBasisRepresentation,
) -> Result<([Array2<f64>; 3], Array2<f64>)> {
    position_terms(mol, total, representation, None)
}

/// Individual position integrals differentiated in the moving AO basis.
/// Nuclear charges and the electronic minus sign are added by the caller.
pub(crate) fn position_derivatives(
    mol: &Molecule,
    representation: crate::hamiltonian::hartree_fock::RhfBasisRepresentation,
) -> Result<Vec<[Array2<f64>; 3]>> {
    let (n, cart) = super::molecular::dimensions(mol, representation)?;
    let mut blocks = vec![std::array::from_fn(|_| Array2::zeros((cart, cart))); 3 * mol.atom.len()];
    position_terms(
        mol,
        &Array2::zeros((n, n)),
        representation,
        Some(&mut blocks),
    )?;
    Ok(blocks)
}

/// Shared primitive recurrence for density contractions and AO tangents.
fn position_terms(
    mol: &Molecule,
    total: &Array2<f64>,
    representation: crate::hamiltonian::hartree_fock::RhfBasisRepresentation,
    mut blocks: Option<&mut [[Array2<f64>; 3]]>,
) -> Result<([Array2<f64>; 3], Array2<f64>)> {
    use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
    use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
    let (nao, ncart) = super::molecular::dimensions(mol, representation)?;
    ensure!(
        total.dim() == (nao, nao),
        "dipole derivative density does not match the AO basis"
    );
    let basis = (representation == RhfBasisRepresentation::Spherical)
        .then(|| MolecularSphericalBasis::new(mol));
    let cart = basis
        .as_ref()
        .map(|b| b.back_transform_density(total))
        .transpose()?;
    let density = cart.as_ref().unwrap_or(total);
    let mut jac = Array2::zeros((3 * mol.atom.len(), 3));
    let mut pos: [Array2<f64>; 3] = std::array::from_fn(|_| Array2::zeros((ncart, ncart)));
    let mut ao = Vec::with_capacity(ncart);
    for (i, atom) in mol.atom.iter().enumerate() {
        for k in 0..3 {
            jac[(3 * i + k, k)] = atom.effective_nuclear_charge() as f64;
        }
        for shell in &atom.basis.shells {
            for l in &shell.lshells {
                ao.push((
                    i,
                    ContractedGaussian::new(&atom.coord, l, &shell.exponents, &shell.coefficients),
                ));
            }
        }
    }
    let mut axes: [Vec<Term>; 3] = Default::default();
    for (mu, &(ia, a)) in ao.iter().enumerate() {
        for (nu, &(ib, b)) in ao[..=mu].iter().enumerate() {
            let weight = if mu == nu {
                density[(mu, nu)]
            } else {
                density[(mu, nu)] + density[(nu, mu)]
            };
            for (&alpha, &ca) in a.exponents.iter().zip(a.coefficients) {
                for (&beta, &cb) in b.exponents.iter().zip(b.coefficients) {
                    let p = alpha + beta;
                    let f = ca
                        * cb
                        * primitive_norm(alpha, a.angular)
                        * primitive_norm(beta, b.angular)
                        * (PI / p).powf(1.5);
                    for k in 0..3 {
                        axis_terms(
                            &mut axes[k],
                            a.angular[k] as usize,
                            b.angular[k] as usize,
                            a.center[k] - b.center[k],
                            alpha,
                            beta,
                        );
                    }
                    let base = std::array::from_fn(|k| axes[k][0]);
                    let s = f * product(base).value;
                    let overlap = weight * s;
                    for k in 0..3 {
                        let pg = (alpha * a.center[k] + beta * b.center[k]) / p;
                        let mut v = base;
                        v[k] = base[k]
                            .scale(pg)
                            .add(axes[k].get(1).copied().unwrap_or_default());
                        let term = product(v);
                        pos[k][(mu, nu)] += f * term.value;
                        jac[(3 * ia + k, k)] -= alpha / p * overlap;
                        jac[(3 * ib + k, k)] -= beta / p * overlap;
                        if let Some(dx) = blocks.as_deref_mut() {
                            dx[3 * ia + k][k][(mu, nu)] += alpha / p * s;
                            dx[3 * ib + k][k][(mu, nu)] += beta / p * s;
                            if ia != ib {
                                for d in 0..3 {
                                    dx[3 * ia + d][k][(mu, nu)] += f * term.gradient[d];
                                    dx[3 * ib + d][k][(mu, nu)] -= f * term.gradient[d];
                                }
                            }
                        }
                        if ia != ib {
                            for d in 0..3 {
                                let derivative = f * weight * term.gradient[d];
                                jac[(3 * ia + d, k)] -= derivative;
                                jac[(3 * ib + d, k)] += derivative;
                            }
                        }
                    }
                }
            }
            for m in &mut pos {
                m[(nu, mu)] = m[(mu, nu)];
            }
        }
    }
    if let Some(b) = &basis {
        for m in &mut pos {
            *m = b.transform_operator(m)?;
        }
    }
    if let Some(blocks) = blocks {
        for m in blocks.iter_mut().flatten() {
            for i in 0..ncart {
                for j in 0..i {
                    m[(j, i)] = m[(i, j)];
                }
            }
            if let Some(b) = &basis {
                *m = b.transform_operator(m)?;
            }
        }
    }
    Ok((pos, jac))
}

/// Cartesian Hessian of sum_{A>B} Z_A Z_B/R_AB in hartree/bohr².
/// The effective nuclear charge excludes ECP cores. Ghost centres contribute
/// no electrostatic terms even when placed on another centre.
pub fn nuclear_repulsion(molecule: &Molecule) -> Result<Array2<f64>> {
    let n = 3 * molecule.atom.len();
    let mut result = Array2::zeros((n, n));
    for (i, a) in molecule.atom.iter().enumerate() {
        ensure!(
            a.coord.iter().all(|v| v.is_finite()),
            "non-finite nuclear coordinate"
        );
        for (j, b) in molecule.atom[..i].iter().enumerate() {
            let zz = a.effective_nuclear_charge() as f64 * b.effective_nuclear_charge() as f64;
            if zz == 0.0 {
                continue;
            }
            let d: [f64; 3] = std::array::from_fn(|k| a.coord[k] - b.coord[k]);
            let rr = d.iter().map(|x| x * x).sum::<f64>();
            ensure!(
                rr.is_finite() && rr > f64::EPSILON,
                "undefined nuclear Hessian for atoms {} and {}",
                i + 1,
                j + 1
            );
            let scale = zz / (rr * rr.sqrt());
            let mut pair = PairDerivatives::ZERO;
            for x in 0..3 {
                for y in 0..=x {
                    pair.curvature[packed(x, y)] =
                        scale * (3.0 * d[x] * d[y] / rr - if x == y { 1.0 } else { 0.0 });
                }
            }
            pair.scatter(&[i, j], 1.0, &mut result);
        }
    }
    Ok(result)
}
