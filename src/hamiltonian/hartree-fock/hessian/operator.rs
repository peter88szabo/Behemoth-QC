//! Electronic response operator for real RHF, UHF and high-spin ROHF.
//!
//! The direct action and transformed-integral assembly are independent
//! realizations of A+B. With X_ai an orbital rotation, one spin responds as
//! dP = C_v X C_o^T + C_o X^T C_v^T. In the closed-shell representation
//! this density is doubled and G(dP) = J(dP) - K(dP)/2.

use super::super::{
    build_open_shell_focks_with_exact_exchange_fraction, build_packed_eris_for_reference,
    matrices::build_fock_matrix_with_exact_exchange_fraction, RhfBasisRepresentation,
    RhfEriAlgorithm,
};
use super::ks::OrbitalKernel;
use super::reference::Reference;
use super::rijk::{Fitted, RotationFactors};
use super::RhfOptions;
use crate::integrals::{
    ao_to_mo::transform_ao_eri_pairs_with_memory,
    molecular_spherical_basis::MolecularSphericalBasis, range_separated::CoulombKernel,
    range_separated_molecular,
};
use crate::molecule::Molecule;
use crate::molecule_integrals::{PackedAoEri, PreparedMolecularOsIntegrals};
use crate::numeric::memory::{packed_eri_bytes, MemoryBudget};
use anyhow::{ensure, Context, Result};
use ndarray::Array2;

/// Reuse RHF integrals in place. Open-shell SCF releases its integrals,
/// so prepare them once if memory permits. Direct work has no AO tensor.
enum Source<'a> {
    Fitted(Fitted),
    Borrowed(&'a PackedAoEri),
    Owned(PackedAoEri),
    Direct(
        Box<PreparedMolecularOsIntegrals>,
        Option<MolecularSphericalBasis>,
    ),
}

pub(crate) struct Kernel<'a> {
    source: Source<'a>,
    fraction: f64,
    screened: Option<PackedAoEri>,
    pub xc: Option<OrbitalKernel>,
    zero: Array2<f64>,
    pub resident: usize,
    pub budget: MemoryBudget,
}

impl<'a> Kernel<'a> {
    /// Carry the same whitened factors through the metric and orbital
    /// solves. A fitted reference must never rebuild the bare interaction.
    pub fn fitted(
        r: &Reference<'a>,
        fit: Fitted,
        resident: usize,
        budget: MemoryBudget,
    ) -> Result<Self> {
        ensure!(
            fit.bytes() <= budget.remaining_after(resident),
            "RI-JK response exceeds the memory budget"
        );
        Ok(Self {
            resident: resident + fit.bytes(),
            source: Source::Fitted(fit),
            fraction: 1.,
            screened: None,
            xc: None,
            zero: Array2::zeros((r.nao(), r.nao())),
            budget,
        })
    }

    /// Transform the same metric factors into the spin MO representations
    /// for the repeated orbital products of an iterative PT2 solve. Any
    /// unavailable workspace leaves the original AO path intact.
    pub(super) fn projected_pt2(&self, r: &Reference) -> Option<RotationFactors> {
        match &self.source {
            Source::Fitted(fit) if self.screened.is_none() => {
                RotationFactors::new(r, fit, self.budget.remaining_after(self.resident))
            }
            _ => None,
        }
    }

    /// Fitted response can construct the electronic Hessian by MO panels.
    pub fn is_fitted(&self) -> bool {
        matches!(self.source, Source::Fitted(_))
    }

    /// Resident bytes include the reference and the nuclear perturbations.
    /// No incremental or density-dependent truncation is used in direct
    /// response products. A Krylov solver requires one fixed linear map.
    pub fn new(
        mol: &mut Molecule,
        r: &Reference<'a>,
        o: &RhfOptions,
        resident: usize,
        budget: MemoryBudget,
    ) -> Result<Self> {
        let n = r.nao();
        let size = packed_eri_bytes(n).context("orbital response integral byte count overflow")?;
        let mut live = resident;
        let source = if let Some(eri) = r.packed {
            ensure!(
                eri.number_of_aos() == n,
                "orbital response AO integral dimension changed"
            );
            Source::Borrowed(eri)
        } else if !o.use_integral_direct_fock && size <= budget.remaining_after(live) {
            live += size;
            Source::Owned(build_packed_eris_for_reference(mol, o))
        } else {
            let pure = (o.basis_representation == RhfBasisRepresentation::Spherical)
                .then(|| MolecularSphericalBasis::new(mol));
            let engine = if o.eri_algorithm == RhfEriAlgorithm::ObaraSaika {
                mol.prepare_obara_saika_integrals(0., o.eri_shell_screening)
            } else {
                mol.prepare_hybrid_obara_saika_integrals(0., o.eri_shell_screening)
            };
            Source::Direct(Box::new(engine), pure)
        };
        Ok(Self {
            source,
            fraction: 1.,
            screened: None,
            xc: None,
            zero: Array2::zeros((n, n)),
            resident: live,
            budget,
        })
    }

    /// Scale both same-spin exchange contractions for a global hybrid.
    /// A range-dependent interaction instead supplies a second packed
    /// tensor, already weighted. The full interaction still supplies J.
    pub fn set_exchange(
        &mut self,
        mol: &mut Molecule,
        rep: RhfBasisRepresentation,
        exchange: CoulombKernel,
    ) -> Result<()> {
        exchange.validate()?;
        // The fitted explicit derivative stage already retained the
        // weighted components of this very exchange kernel. Building
        // screened four-centre integrals here would count K twice.
        if self.is_fitted() {
            return Ok(());
        }
        if let CoulombKernel::Separated {
            omega,
            short_range,
            long_range,
        } = exchange
        {
            if omega == 0. || short_range == long_range {
                self.fraction = short_range;
            } else {
                let available = self.budget.remaining_after(self.resident);
                let screened = range_separated_molecular::build(
                    mol,
                    rep == RhfBasisRepresentation::Spherical,
                    exchange,
                    available,
                )?;
                self.use_weighted_exchange(screened)?;
            }
        }
        Ok(())
    }

    /// Move the parent TD exchange integrals into the orbital response.
    /// Both short- and long-range coefficients are already inside the ERIs.
    pub(crate) fn use_weighted_exchange(&mut self, screened: PackedAoEri) -> Result<()> {
        let bytes = packed_eri_bytes(self.zero.nrows()).context("exchange ERI size overflow")?;
        ensure!(
            !self.is_fitted()
                && self.screened.is_none()
                && screened.number_of_aos() == self.zero.nrows()
                && bytes <= self.budget.remaining_after(self.resident),
            "invalid separated exchange tensor or insufficient memory for CPKS"
        );
        self.resident += bytes;
        self.screened = Some(screened);
        self.fraction = 0.;
        Ok(())
    }

    /// For an explicit exchange adjoint, reuse the same weighted tensor
    /// that enters the spin-resolved Fock derivative.
    pub(crate) fn weighted_exchange(&self) -> Option<&PackedAoEri> {
        self.screened.as_ref()
    }

    /// The unperturbed ERIs can also supply selected MO blocks.
    pub fn packed(&self) -> Option<&PackedAoEri> {
        match &self.source {
            Source::Borrowed(x) => Some(x),
            Source::Owned(x) => Some(x),
            Source::Direct(..) | Source::Fitted(..) => None,
        }
    }

    /// Apply the linear part of the AO Fock build to arbitrary symmetric
    /// signed density changes. No core term, orbital occupations or SCF
    /// damping enter this operation. Spin channels are alpha, then beta.
    pub fn response(&mut self, p: &[Array2<f64>]) -> Result<Vec<Array2<f64>>> {
        let mut g = self.full_range_response(p)?;
        if let Some(eri) = &self.screened {
            let factor = if p.len() == 1 { -0.5 } else { -1. };
            for (matrix, density) in g.iter_mut().zip(p) {
                matrix.scaled_add(
                    factor,
                    &range_separated_molecular::exchange_matrix(density, eri)?,
                );
            }
        }
        Ok(g)
    }

    /// Full-range J and the constant part of exchange. For a screened
    /// tensor this step forms only J. A direct HF builder can isolate J
    /// by applying the open-shell operator to (P_total, 0) and retaining
    /// the second spin, including for a signed transition density.
    fn full_range_response(&mut self, p: &[Array2<f64>]) -> Result<Vec<Array2<f64>>> {
        if let Source::Fitted(fit) = &self.source {
            return fit.response(p, self.budget.remaining_after(self.resident));
        }
        if let Some(eri) = self.packed() {
            return if p.len() == 1 {
                Ok(vec![build_fock_matrix_with_exact_exchange_fraction(
                    &self.zero,
                    &p[0],
                    eri,
                    self.fraction,
                )?])
            } else {
                let (a, b) = build_open_shell_focks_with_exact_exchange_fraction(
                    &self.zero,
                    &p[0],
                    &p[1],
                    eri,
                    self.fraction,
                )?;
                Ok(vec![a, b])
            };
        }
        let Source::Direct(engine, basis) = &mut self.source else {
            unreachable!()
        };
        let cart = if let Some(b) = basis.as_ref() {
            Some(
                p.iter()
                    .map(|x| b.back_transform_density(x))
                    .collect::<Result<Vec<_>>>()?,
            )
        } else {
            None
        };
        let densities = cart.as_deref().unwrap_or(p);
        let zero = Array2::zeros(densities[0].dim());
        let j = if self.fraction != 1. {
            let total = if densities.len() == 2 {
                &densities[0] + &densities[1]
            } else {
                densities[0].clone()
            };
            Some(
                engine
                    .build_direct_open_shell_focks(&zero, &total, &zero)?
                    .1,
            )
        } else {
            None
        };
        let mut g = if self.fraction == 0. {
            vec![Array2::zeros(zero.dim()); densities.len()]
        } else if densities.len() == 1 {
            vec![engine.build_direct_fock(&zero, &densities[0])?]
        } else {
            let (a, b) =
                engine.build_direct_open_shell_focks(&zero, &densities[0], &densities[1])?;
            vec![a, b]
        };
        if let Some(j) = j {
            for matrix in &mut g {
                *matrix *= self.fraction;
                matrix.scaled_add(1. - self.fraction, &j);
            }
        }
        if let Some(b) = basis.as_ref() {
            g.iter().map(|x| b.transform_operator(x)).collect()
        } else {
            Ok(g)
        }
    }
}

/// For ROHF let columns of Y be C times a unit lower block triangular
/// matrix, in closed/open/virtual order. The alpha occupied subspace in
/// graph coordinates contains X_vc - X_vo X_oc at second order. This
/// couples open–virtual and closed–open rotations through -F_alpha,vc.
/// Omitting this term treats the spin subspaces as independently variable.
/// The beta projector has no such internal occupied rotation.
fn open_couplings(r: &Reference, mut add: impl FnMut(usize, usize, f64)) {
    if !r.common {
        return;
    }
    let alpha = &r.spins[0];
    let beta = &r.spins[1];
    let nc = beta.occ;
    for a in 0..alpha.map.nrows() {
        for o in nc..alpha.occ {
            for c in 0..nc {
                let i = alpha.map[(a, o)];
                let j = beta.map[(o - nc, c)];
                let v = -alpha.fock[(a + alpha.occ, c)];
                add(i, j, v);
                add(j, i, v);
            }
        }
    }
}

/// Apply A to one independent trial vector. The full occupied and virtual
/// Fock blocks replace canonical energy differences, including in ROHF.
pub(super) fn action(r: &Reference, kernel: &mut Kernel, x: &[f64]) -> Result<Vec<f64>> {
    action_with_projection(r, kernel, x, None)
}

/// Use the same one-body, open-shell and exchange-correlation contributions
/// with either fitted product. The final unscaled residual always calls
/// action() with the original AO operator.
pub(super) fn action_with_projection(
    r: &Reference,
    kernel: &mut Kernel,
    x: &[f64],
    projected: Option<&RotationFactors>,
) -> Result<Vec<f64>> {
    let l = &r.l;
    let mut density = Vec::new();
    let mut out = vec![0.; r.nrot];
    for s in &r.spins {
        if s.map.is_empty() {
            density.push(Array2::zeros((r.nao(), r.nao())));
            continue;
        }
        let trial = s.amplitudes(x);
        if projected.is_none() {
            let half = l.matmul_views(s.virtuals(), trial.view());
            let half = l.matmul_transpose_right_views(half.view(), s.occupied());
            density.push((&half + &half.t()) * r.weight());
        }
        let block = l.matmul_views(s.vv(), trial.view()) - l.matmul_views(trial.view(), s.oo());
        s.accumulate(block.view(), &mut out);
    }
    if let Some(fit) = projected {
        fit.add(r, x, &mut out);
    } else {
        let g = kernel.response(&density)?;
        for (s, m) in r.spins.iter().zip(g) {
            if !s.map.is_empty() {
                let right = l.matmul_views(m.view(), s.occupied());
                let v = l.matmul_views(s.virtuals().t(), right.view());
                s.accumulate(v.view(), &mut out);
            }
        }
    }
    open_couplings(r, |i, j, v| out[i] += v * x[j]);
    match &kernel.xc {
        Some(OrbitalKernel::Dense(a)) => {
            for (value, row) in out.iter_mut().zip(a.rows()) {
                *value += row.iter().zip(x).map(|(a, b)| a * b).sum::<f64>();
            }
        }
        Some(OrbitalKernel::Direct(grid)) => grid.apply(r, x, &mut out)?,
        None => {}
    }
    Ok(out)
}

/// Build A in independent rotation coordinates. The direct coupling is
/// 2 w (ia|jb) between all spins, w=2 for RHF and 1 otherwise. Same-spin
/// exchange subtracts (ib|ja) and (ij|ab). The two transformed blocks
/// have disjoint lifetimes. No full MO four-index tensor is needed.
pub(super) fn dense(r: &Reference, kernel: &Kernel) -> Result<Array2<f64>> {
    if let Source::Fitted(fit) = &kernel.source {
        let mut a = Array2::zeros((r.nrot, r.nrot));
        fit.dense(r, &mut a);
        for s in &r.spins {
            for ((v, i), &p) in s.map.indexed_iter() {
                for ((w, j), &q) in s.map.indexed_iter() {
                    if i == j {
                        a[(p, q)] += s.fock[(v + s.occ, w + s.occ)]
                    }
                    if v == w {
                        a[(p, q)] -= s.fock[(i, j)]
                    }
                }
            }
        }
        open_couplings(r, |i, j, v| a[(i, j)] += v);
        if let Some(OrbitalKernel::Dense(extra)) = &kernel.xc {
            a += extra
        }
        return Ok(a);
    }
    let ao = kernel
        .packed()
        .context("dense orbital response requires packed AO integrals")?;
    let n = r.nao();
    let mut a = Array2::zeros((r.nrot, r.nrot));
    let live = kernel.resident + 8 * a.len();
    for (spin, s) in r.spins.iter().enumerate() {
        if s.map.is_empty() {
            continue;
        }
        for (other, t) in r.spins[..=spin].iter().enumerate() {
            if t.map.is_empty() {
                continue;
            }
            let ovov = transform_ao_eri_pairs_with_memory(
                ao,
                (s.c, 0..s.occ, s.occ..n),
                (t.c, 0..t.occ, t.occ..n),
                kernel.budget,
                live,
            )?;
            for ((v, i), &p) in s.map.indexed_iter() {
                for ((w, j), &q) in t.map.indexed_iter() {
                    let direct = 2. * r.weight() * ovov[(i, v, j, w)];
                    if spin == other {
                        a[(p, q)] += direct - kernel.fraction * ovov[(i, w, j, v)];
                    } else {
                        a[(p, q)] += direct;
                        a[(q, p)] += direct;
                    }
                }
            }
        }
        // Full-range (ov|ov) is no longer live. Exchange on a different
        // kernel needs both permutations in its own MO representation.
        if let Some(eri) = &kernel.screened {
            let exchange = transform_ao_eri_pairs_with_memory(
                eri,
                (s.c, 0..s.occ, s.occ..n),
                (s.c, 0..s.occ, s.occ..n),
                kernel.budget,
                live,
            )?;
            for ((v, i), &p) in s.map.indexed_iter() {
                for ((w, j), &q) in s.map.indexed_iter() {
                    a[(p, q)] -= exchange[(i, w, j, v)];
                }
            }
        }
        let weight = if kernel.screened.is_some() {
            1.
        } else {
            kernel.fraction
        };
        let oovv = (weight != 0.)
            .then(|| {
                transform_ao_eri_pairs_with_memory(
                    kernel.screened.as_ref().unwrap_or(ao),
                    (s.c, 0..s.occ, 0..s.occ),
                    (s.c, s.occ..n, s.occ..n),
                    kernel.budget,
                    live,
                )
            })
            .transpose()?;
        for ((v, i), &p) in s.map.indexed_iter() {
            for ((w, j), &q) in s.map.indexed_iter() {
                let mut value = oovv
                    .as_ref()
                    .map_or(0., |block| -weight * block[(i, j, v, w)]);
                if i == j {
                    value += s.fock[(v + s.occ, w + s.occ)]
                }
                if v == w {
                    value -= s.fock[(i, j)]
                }
                a[(p, q)] += value;
            }
        }
    }
    open_couplings(r, |i, j, v| a[(i, j)] += v);
    if let Some(OrbitalKernel::Dense(extra)) = &kernel.xc {
        a += extra;
    }
    Ok(a)
}
