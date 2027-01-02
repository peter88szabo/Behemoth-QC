//! Stationary Coulomb fitting for analytical RI-JK HF and KS Hessians.
//!
//! A is the packed (mu nu|P) tensor, V the Coulomb metric, M its inverse
//! on the retained subspace. Channel projections T = L(A) comprise the
//! total density and the occupied same-spin products at fixed orbitals.
//! Let W contain their signed multiplicities and U = T M. The first
//! derivative of E = Tr(T^t W T M)/2 at full rank is
//! ```text
//! E_X = <W U,T_X> - <U^t W U,V_X>/2.
//! ```
//! After contracting A_XY,V_XY against these two adjoints, only the
//! quadratic form <W R_X, R_Y M>, R_X = T_X - U V_X, remains. The
//! spectral branch differentiates the actual truncated matrix function.
//! All changes of the orbital coefficients, including the AO overlap
//! gauge, belong to the shared variational response solver.

mod blocks;
mod channels;
mod response;
mod rotations;
pub(super) use rotations::RotationFactors;
mod weight;
pub(crate) use weight::{DensityWeight, Domain};

use super::{assembly::Integrals, reference::Reference};
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::integrals::{
    hessian::{
        one_electron_derivatives, IntegralHessianOptions, RiDerivativeEngine, RiHessianEngine,
    },
    range_separated::CoulombKernel,
    range_separated_factors::{exchange_components, ri_integrals},
    ri_auxiliary_basis::RiAuxiliaryBasis,
    ri_jk::REFERENCE_PAIR_CUTOFF,
    ri_metric::CoulombMetricFactor,
    ri_three_center::{
        build_ri_coulomb_integrals_with_pair_mask, build_ri_orbital_pair_mask,
        PackedThreeCenterIntegrals, RiOrbitalPairMask,
    },
};
use crate::molecule::Molecule;
use anyhow::{ensure, Result};
pub(crate) use blocks::Local;
use channels::{Channels, Fock, Projection};
use ndarray::Array2;
pub(crate) use response::Fitted;

/// Canonical lower triangle. pair(n,0) is also the number of unique pairs
/// of n AO indices in the reference RI layout.
#[inline]
fn pair(i: usize, j: usize) -> usize {
    let (a, b) = (i.max(j), i.min(j));
    a * (a + 1) / 2 + b
}

/// Reserve the explicit RI stage in addition to the orbital and nuclear
/// working arrays already reserved by assembly::plan. Derivative tensors
/// are local, while the two occupied-pair panels retain all 3N directions.
/// Counts include the transposes needed by triangular solves and the
/// diagonalization work in a possible rank-truncated metric.
fn preflight(r: &Reference, m: usize, nc: usize, exchange: bool, available: usize) -> Result<()> {
    let n = r.nao() as u128;
    let m = m as u128;
    let nc = nc as u128;
    let nocc = if exchange {
        r.spins.iter().map(|s| s.occ as u128).sum::<u128>()
    } else {
        0
    };
    let channels = if exchange {
        1 + r.spins.iter().map(|s| (s.occ as u128).pow(2)).sum::<u128>()
    } else {
        1
    };
    let bytes = 8
        * (11 * n * (n + 1) / 2 * m
            + 23 * m * m
            + 10 * n * nocc * m
            + (2 * nc + 10) * channels * m
            + 4 * n * m
            + rayon::current_num_threads() as u128 * 1024 * m);
    ensure!(
        bytes <= available as u128,
        "RI-JK Hessian needs about {} MiB in addition to the SCF response arrays, {} MiB available",
        bytes.div_ceil(1024 * 1024),
        available / (1024 * 1024)
    );
    Ok(())
}

/// Add the explicit nuclear curvature and fixed-density Fock derivatives
/// of each RI component. The conventional RI provider uses a fixed AO pair
/// mask. Separated SCF fits use all pairs, including for their full-range J.
pub(super) fn derivatives(
    mol: &mut Molecule,
    r: &Reference,
    w: &Array2<f64>,
    opts: IntegralHessianOptions,
    name: &str,
    available: usize,
) -> Result<(Integrals, Fitted)> {
    let (fraction, screened) = exchange_components(opts.exchange)?;
    let rep = opts.representation;
    let aux = RiAuxiliaryBasis::load_coulomb_exchange(mol, name, rep)?;
    let mut total = r.spins[0].density.clone();
    for spin in &r.spins[1..] {
        total += spin.density
    }
    let one = one_electron_derivatives(mol, &total, w, opts)?;
    let mut ints = Integrals {
        explicit: one.nuclear + one.core + one.overlap,
        overlap: one.overlap_first,
        fock: vec![one.core_first; r.spins.len()],
    };
    let full = Component {
        aux: &aux,
        kernel: CoulombKernel::Full,
        fraction,
        separated: screened.is_some(),
        available,
    };
    let factors = full.hessian(mol, r, &mut ints)?;
    let screened = if let Some((weight, kernel)) = screened {
        let fit = Component {
            fraction: weight,
            kernel,
            available: available.saturating_sub(factors.len() * 8),
            ..full
        };
        Some((weight, fit.hessian(mol, r, &mut ints)?))
    } else {
        None
    };
    Ok((
        ints,
        Fitted {
            factors,
            fraction,
            screened,
        },
    ))
}

/// Fixed-density two-electron gradient of a range-separated fitted
/// determinant, in Eh/bohr on each atom. The full and screened fits
/// have independent moving metrics, just as in the Hessian below.
/// The one-electron, overlap, XC and other terms remain with the KS driver.
pub(crate) fn separated_gradient(
    mol: &mut Molecule,
    r: &Reference,
    rep: RhfBasisRepresentation,
    name: &str,
    exchange: CoulombKernel,
    available: usize,
) -> Result<Vec<[f64; 3]>> {
    let (fraction, screened) = exchange_components(exchange)?;
    let aux = RiAuxiliaryBasis::load_coulomb_exchange(mol, name, rep)?;
    let full = Component {
        aux: &aux,
        kernel: CoulombKernel::Full,
        fraction,
        separated: true,
        available,
    };
    let mut g = vec![[0.; 3]; mol.atom.len()];
    full.gradient(mol, r, &mut g)?;
    if let Some((fraction, kernel)) = screened {
        Component {
            kernel,
            fraction,
            ..full
        }
        .gradient(mol, r, &mut g)?;
    }
    Ok(g)
}

/// One positive radial interaction and its signed exchange fraction.
/// There is a Hartree contribution only for the full interaction.
struct Component<'a> {
    aux: &'a RiAuxiliaryBasis,
    kernel: CoulombKernel,
    fraction: f64,
    separated: bool,
    available: usize,
}

/// Fixed local fitting domain of one radial component. Keep the unwhitened
/// rows for metric derivatives, even though CPKS can use whitened factors.
pub(crate) struct RawFit {
    pub raw: PackedThreeCenterIntegrals,
    pub mask: Option<RiOrbitalPairMask>,
    pub metric: CoulombMetricFactor,
}

impl RawFit {
    /// Reconstruct the SCF domain at the same geometry, including the
    /// fixed Schwarz mask in a global hybrid. Both radial pieces of a
    /// separated hybrid use all pairs and independent positive metrics.
    pub fn build(
        mol: &mut Molecule,
        r: &Reference,
        aux: &RiAuxiliaryBasis,
        kernel: CoulombKernel,
        separated: bool,
        available: usize,
    ) -> Result<Self> {
        let rep = aux.representation();
        let m = aux.number_of_functions();
        let (raw, mask) = if separated {
            (ri_integrals(mol, aux, kernel, available)?, None)
        } else {
            let mask = build_ri_orbital_pair_mask(mol, aux, rep, REFERENCE_PAIR_CUTOFF)?;
            (
                build_ri_coulomb_integrals_with_pair_mask(mol, aux, rep, mask.as_ref())?,
                mask,
            )
        };
        let metric = CoulombMetricFactor::factor(&raw.metric)?;
        metric.validate_derivative_domain()?;
        drop(raw.metric);
        let a = raw.three_center.pair_matrix();
        ensure!(
            a.dim() == (pair(r.nao(), 0), m),
            "RI-JK derivative dimensions differ from SCF"
        );
        Ok(Self {
            raw: raw.three_center,
            mask,
            metric,
        })
    }

    /// Borrow the integral data and the auxiliary basis used to build it.
    pub fn domain<'a>(&'a self, aux: &'a RiAuxiliaryBasis, kernel: CoulombKernel) -> Domain<'a> {
        Domain {
            aux,
            kernel,
            mask: self.mask.as_ref(),
            metric: &self.metric,
            rows: self.raw.pair_matrix(),
        }
    }
}

/// Packed integral rows, their signed adjoints and one metric solve.
/// The projected rows remain available for the Hessian response terms.
struct Projected {
    raw: PackedThreeCenterIntegrals,
    mask: Option<RiOrbitalPairMask>,
    metric: CoulombMetricFactor,
    channels: Channels,
    base: Projection,
}

impl Component<'_> {
    /// Build the same raw integral rows, rank policy and fit as the
    /// electronic energy. A gradient only needs the reference projection.
    fn project(&self, mol: &mut Molecule, r: &Reference, nc: usize) -> Result<Projected> {
        let m = self.aux.number_of_functions();
        preflight(r, m, nc, self.fraction != 0., self.available)?;
        let RawFit { raw, mask, metric } = RawFit::build(
            mol,
            r,
            self.aux,
            self.kernel,
            self.separated,
            self.available,
        )?;
        let a = raw.pair_matrix();
        let channels = Channels::new(r, self.fraction, self.kernel == CoulombKernel::Full);
        let base = channels.project(r, a);
        Ok(Projected {
            raw,
            mask,
            metric,
            channels,
            base,
        })
    }

    /// E_X = (WU):T_X + bar(V):V_X. The two-centre adjoint includes
    /// mixing between retained and discarded directions at reduced rank.
    /// H=0 skips second-order integral lanes and nuclear derivative panels.
    fn gradient(&self, mol: &mut Molecule, r: &Reference, g: &mut [[f64; 3]]) -> Result<()> {
        let Projected {
            metric,
            channels,
            base,
            ..
        } = self.project(mol, r, 0)?;
        let (u, bar_v) = if metric.rank() == metric.dimension() {
            let u = metric.apply_inverse_right(&base.t)?;
            let v = r.l.matmul_views(u.t(), channels.weight(&u).view()) * (-0.5);
            (u, v)
        } else {
            let sp = metric.spatial_inverse(&base.t, &channels.weights, 0)?;
            (sp.solution(), sp.adjoint())
        };
        Local::contract(
            &mut RiDerivativeEngine::<0, 0>::with_kernel(
                mol,
                self.aux,
                self.aux.representation(),
                self.kernel,
            )?,
            r.nao(),
            None,
            &channels.adjoint(r, &u),
            &bar_v,
            g,
            &mut Array2::zeros((0, 0)),
        )?;
        Ok(())
    }

    /// Differentiate the metric solve in every nuclear direction, accumulate
    /// the symmetric energy and first Fock derivatives and retain only the
    /// whitened factors required for subsequent density response.
    fn hessian(
        &self,
        mol: &mut Molecule,
        r: &Reference,
        ints: &mut Integrals,
    ) -> Result<Array2<f64>> {
        let n = r.nao();
        let m = self.aux.number_of_functions();
        let nc = mol.atom.len() * 3;
        let fraction = self.fraction;
        let available = self.available;
        let Projected {
            raw,
            mask,
            metric,
            channels,
            base,
        } = self.project(mol, r, nc)?;
        let a = raw.pair_matrix();
        let h = &mut ints.explicit;
        let (u, bar_v, mut spectral) = if metric.rank() == m {
            let u = metric.apply_inverse_right(&base.t)?;
            let v = r.l.matmul_views(u.t(), channels.weight(&u).view()) * (-0.5);
            (u, v, None)
        } else {
            let extra = 16u128 * nc as u128 * metric.rank() as u128 * (m - metric.rank()) as u128;
            ensure!(
                extra < available as u128,
                "RI-JK projector response exceeds memory budget"
            );
            preflight(r, m, nc, fraction != 0., available - extra as usize)?;
            let sp = metric.spatial_inverse(&base.t, &channels.weights, nc)?;
            (sp.solution(), sp.adjoint(), Some(sp))
        };
        let local = Local::contract(
            &mut RiHessianEngine::with_kernel(
                mol,
                self.aux,
                self.aux.representation(),
                self.kernel,
            )?,
            n,
            mask.as_ref(),
            &channels.adjoint(r, &u),
            &bar_v,
            &mut vec![[0.; 3]; mol.atom.len()],
            h,
        )?;
        drop(bar_v);
        let df = Fock::new(a, &base, fraction, &u, &metric, spectral.as_ref())?;
        let mut left = Array2::zeros((nc, u.nrows() * metric.rank()));
        let mut right = Array2::zeros(left.dim());
        for x in 0..nc {
            let (ax, vx) = local.direction(x);
            let px = channels.project(r, ax.view());
            // Whiten the residual in the actual moving subspace. This
            // avoids large cancelling derivatives of an explicit inverse.
            let motion = spectral
                .as_mut()
                .map(|sp| sp.direction(x, &vx, &px.t))
                .transpose()?;
            let (ux, residual) = if let Some(dm) = &motion {
                dm.response(&px.t)
            } else {
                let rx = &px.t - &r.l.matmul(&u, &vx);
                let white = metric.whiten_rows(&rx)?;
                (
                    metric
                        .solve_from_whitened_rhs(white.t().to_owned())?
                        .t()
                        .to_owned(),
                    white,
                )
            };
            df.add(r, x, &ax, &px, &ux, &vx, motion.as_ref(), &mut ints.fock);
            for ((c, p), &z) in residual.indexed_iter() {
                let col = c * metric.rank() + p;
                left[(x, col)] = channels.weights[c] * z;
                right[(x, col)] = z;
            }
        }
        if let Some(sp) = spectral {
            sp.complete(h)
        }
        let part = r.l.matmul_views(left.view(), right.t());
        h.scaled_add(0.5, &part);
        h.scaled_add(0.5, &part.t());
        drop((left, right, df, local));
        let mut factors = Array2::zeros((a.nrows(), metric.rank()));
        metric.whiten_rows_into(a, factors.view_mut())?;
        Ok(factors)
    }
}
