//! Fully relaxed first derivatives. See Aikens et al., Theor. Chem. Acc.
//! 110, 233 (2003), doi:10.1007/s00214-003-0453-3. Form the signed
//! separable density and doubles coefficient once. The existing direct
//! ERI gradient engine handles permutation symmetry and AO transforms.

use super::{pairs::pair, Mat, Reference, RhfBasisRepresentation, RhfOptions};
#[cfg(test)]
use super::{Model, Pt2Gradient, State};
#[cfg(test)]
use crate::hamiltonian::hartree_fock::build_nuclear_repulsion_gradient;
use crate::integrals::{
    molecular_spherical_basis::MolecularSphericalBasis,
    one_electron_derivative_contraction::contract_one_electron_derivatives,
};
use crate::molecule::Molecule;
use crate::molecule_integrals::CanonicalEriDerivativeDensity;
use anyhow::{ensure, Result};

/// Extra fixed-omega exchange contraction in the gradient. The optional
/// pair coefficient is the TD exchange adjoint in unique AO pairs.
pub(super) struct RangeGradient {
    pub kernel: super::CoulombKernel,
    pub cumulant: Option<Mat>,
    pub scratch: usize,
}

/// Spin sums for the direct Coulomb term. The range-separated exchange
/// pass has no J contribution, so it needs neither matrix.
struct Direct<'a> {
    total: &'a Mat,
    sum_delta: Mat,
}

/// Density multiplying a symmetry-unique pair-pair derivative. A general
/// dense post-SCF density may be asymmetric. The gradient-only PT2 path
/// sums its two equivalent entries as it builds the lower triangle.
pub(super) enum Cumulant {
    Dense(Mat),
    Packed(Vec<f64>),
}

impl Cumulant {
    /// Factor for the pair exchange (ab|cd)=(cd|ab), counting the diagonal once.
    #[inline]
    fn coefficient(&self, i: usize, j: usize) -> f64 {
        match self {
            Self::Dense(r) => r[(i, j)] + if i == j { 0. } else { r[(j, i)] },
            Self::Packed(r) => r[pair(i, j)],
        }
    }
}

/// D is the correlation correction only. The signed difference
/// E_JK[P+D]-E_JK[D] gives E_JK[P]+D:G[P] for quadratic J and K.
/// The cumulant already includes both within-pair permutations.
struct Density<'a> {
    direct: Option<Direct<'a>>,
    relaxed: &'a [Mat],
    delta: &'a [Mat],
    ax: f64,
    cumulant: Option<Cumulant>,
}

impl CanonicalEriDerivativeDensity for Density<'_> {
    /// Coefficient of one eightfold-unique (ab|cd) derivative. RHF
    /// exchange contracts one spin-summed density with factor one half,
    /// UHF contracts each of its two like-spin densities independently.
    fn canonical_coefficient(&self, a: usize, b: usize, c: usize, d: usize) -> f64 {
        self.canonical_coefficient_with_pair_indices(pair(a, b), pair(c, d), a, b, c, d)
    }

    /// Reuse lower-triangular pair labels from the shell contraction.
    fn canonical_coefficient_with_pair_indices(
        &self,
        i: usize,
        j: usize,
        a: usize,
        b: usize,
        c: usize,
        d: usize,
    ) -> f64 {
        let sym = (if a == b { 0.5 } else { 1. })
            * (if c == d { 0.5 } else { 1. })
            * (if i == j { 0.5 } else { 1. });
        let coulomb = |p: &Mat| p[(a, b)] * p[(c, d)];
        let exchange = |p: &Mat| p[(a, c)] * p[(b, d)] + p[(a, d)] * p[(b, c)];
        let k = if self.ax == 0. {
            0.
        } else {
            self.relaxed
                .iter()
                .zip(self.delta)
                .map(|(p, d)| exchange(p) - exchange(d))
                .sum::<f64>()
        };
        let direct = self
            .direct
            .as_ref()
            .map_or(0., |j| 4. * (coulomb(j.total) - coulomb(&j.sum_delta)));
        let weight = sym * (direct - self.ax * self.relaxed.len() as f64 * k);
        weight + self.cumulant.as_ref().map_or(0., |r| r.coefficient(i, j))
    }
}

/// Assemble dE/dR (Eh/bohr), with the nuclear force sign reversed. The
/// one-electron contraction takes the signed multiplier -W. An external
/// field derivative is available from the same relaxed AO density.
#[cfg(test)]
pub(super) fn compute(
    mol: &mut Molecule,
    r: &Reference,
    o: &RhfOptions,
    model: &Model,
    state: &State,
    scratch: usize,
) -> Result<Pt2Gradient> {
    let cumulant = state
        .panels
        .as_ref()
        .filter(|p| state.fit.is_none() && !p.m.is_empty())
        .map(|p| {
            r.l.matmul_views(r.l.matmul(&p.m, &state.doubles.h).view(), p.m.t())
        });
    let mut gradient = build_nuclear_repulsion_gradient(mol)?;
    if let Some(xc) = &model.xc {
        xc.explicit(r, &state.adj.d, &mut gradient, None)?;
    }
    if let Some(fit) = &state.fit {
        fit.derivatives(mol, r, state, &mut gradient, None)?;
    }
    if let Some(jk) = &state.jk {
        jk.gradient(mol, r, &state.adj.d, scratch, &mut gradient)?;
    }
    let relaxed = contract_relaxed(
        mol,
        r,
        o,
        model.ax,
        &state.total,
        &state.weighted,
        &state.adj.d,
        cumulant.map(Cumulant::Dense),
        state.jk.is_some(),
        model
            .range
            .filter(|_| state.jk.is_none())
            .map(|kernel| RangeGradient {
                kernel,
                cumulant: None,
                scratch,
            }),
        &mut gradient,
    )?;
    Ok(Pt2Gradient {
        energy: state.energy,
        gradient,
        relaxed_density: relaxed,
        z_residual: state.adj.residual,
    })
}

/// Contract the fixed stationary density coefficients of a correlated
/// energy. The AO total and overlap multiplier include the SCF terms.
/// delta is the correlation correction by spin. The unique-pair
/// cumulant and any already accumulated fitted/XC terms are independent.
/// Add Cartesian derivatives in Eh/bohr and return relaxed spin densities.
#[allow(clippy::too_many_arguments)]
pub(super) fn contract_relaxed(
    mol: &mut Molecule,
    r: &Reference,
    o: &RhfOptions,
    ax: f64,
    total: &Mat,
    weighted: &Mat,
    delta: &[Mat],
    cumulant: Option<Cumulant>,
    jk_fitted: bool,
    range: Option<RangeGradient>,
    gradient: &mut [[f64; 3]],
) -> Result<Vec<Mat>> {
    let relaxed: Vec<_> = r
        .spins
        .iter()
        .zip(delta)
        .map(|(s, d)| s.density + d)
        .collect();
    let spherical = o.basis_representation == RhfBasisRepresentation::Spherical;
    let basis = spherical.then(|| MolecularSphericalBasis::new(mol));
    let cart = |m: &Mat| match &basis {
        Some(b) => b.back_transform_density(m),
        None => Ok(m.clone()),
    };
    let one = contract_one_electron_derivatives(mol, &cart(total)?, &(-cart(weighted)?))?;
    let density = Density {
        direct: (!jk_fitted).then(|| Direct {
            total,
            sum_delta: delta.iter().fold(Mat::zeros(total.dim()), |a, b| a + b),
        }),
        relaxed: &relaxed,
        delta,
        ax: if jk_fitted || range.is_some() { 0. } else { ax },
        cumulant,
    };
    // A fitted JK reference plus fitted pair correlation has no
    // four-centre derivative. Conventional doubles still need their
    // independent pair density contracted with *bare* ERI derivatives.
    let mut two = if jk_fitted && density.cumulant.is_none() {
        vec![[0.; 3]; mol.atom.len()]
    } else {
        let mut engine = mol.prepare_hybrid_obara_saika_integrals(0., o.eri_shell_screening);
        if spherical {
            engine.build_direct_two_electron_gradient_spherical_with_density(
                &density,
                mol.atom.len(),
            )?
        } else {
            engine.build_direct_two_electron_gradient_with_density(&density, mol.atom.len())?
        }
    };
    if let Some(range) = range {
        // The second pass is exchange only. The weighted radial kernel
        // carries a_SR and a_LR, so never scale this contraction by ax.
        // The signed combination removes the quadratic D:K[D] term.
        let p = relaxed.iter().map(cart).collect::<Result<Vec<_>>>()?;
        let d = delta.iter().map(cart).collect::<Result<Vec<_>>>()?;
        let cumulant = match (range.cumulant, basis.as_ref()) {
            (Some(h), Some(b)) => {
                Some(crate::integrals::hessian::correlated::cartesian_pair_density(b, &h))
            }
            (h, _) => h,
        };
        let exchange = Density {
            direct: None,
            relaxed: &p,
            delta: &d,
            ax: 1.,
            cumulant: cumulant.map(Cumulant::Dense),
        };
        let k = crate::integrals::range_separated_gradient::weighted(
            mol,
            range.kernel,
            range.scratch,
            |a, b, c, d| exchange.canonical_coefficient(a, b, c, d),
        )?;
        for (t, k) in two.iter_mut().flatten().zip(k.into_iter().flatten()) {
            *t += k;
        }
    }
    for (i, g) in gradient.iter_mut().enumerate() {
        for (k, v) in g.iter_mut().enumerate() {
            *v += one.core_gradient[i][k] + one.overlap_gradient[i][k] + two[i][k];
            ensure!(
                v.is_finite(),
                "non-finite analytical correlated gradient on atom {}",
                i + 1
            );
        }
    }
    Ok(relaxed)
}
