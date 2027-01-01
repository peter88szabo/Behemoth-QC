//! Shell blocks for ordinary electron repulsion and the two Coulomb
//! operators needed in resolution of the identity (RI). All use the
//! same recurrence and ordering as the Cartesian AO energy.

use super::centers::{
    AttractionDerivatives, EriDerivatives, IntegralDerivatives as Jet, PairDerivatives,
};
use super::horizontal::transfer;
use super::vertical::{Affine, Vertical};
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::integrals::cartesian_to_spherical::{
    n_spherical, transform_four_index, FourIndexSphericalScratch,
};
use crate::integrals::eri_mcmurchie::MAX_L;
use crate::integrals::eri_obara_saika::{n_cart, CartTable, OsShell, PreparedOsShellPair};
use crate::integrals::eri_obara_saika_primitive::OsPrimitivePair;
use crate::integrals::range_separated::CoulombKernel;
use crate::integrals::ri_three_center_gradient::constant_shell;
use anyhow::{ensure, Result};

/// Four-centre Coulomb integrals (AB|CD), including range-separated exchange.
pub type EriHessianEngine = CoulombDerivatives<9, 45>;
/// Three-centre Coulomb integrals (AB|P) before multiplication by the RI metric.
pub type ThreeCenterHessianEngine = CoulombDerivatives<6, 21>;
/// Auxiliary Coulomb metric (P|Q), with one independent displacement.
pub type MetricHessianEngine = CoulombDerivatives<3, 6>;

/// Scratch for one block. The returned slice is valid until the next call.
/// Construct once per worker. No molecular four-index storage is retained.
#[derive(Default)]
pub struct CoulombDerivatives<const N: usize, const H: usize> {
    table: Option<CartTable>,
    vertical: Vertical<N, H>,
    bra: Vec<Jet<N, H>>,
    cartesian: Vec<Jet<N, H>>,
    transform: FourIndexSphericalScratch<Jet<N, H>>,
    pure: Vec<Jet<N, H>>,
}

/// Physical shells contain positive exponents. The zero-exponent s partner
/// in an RI block is internal and must not be normalized as an orbital.
pub(super) fn validate_shell(s: &OsShell) -> Result<()> {
    ensure!(
        s.l <= MAX_L && s.scale.len() == n_cart(s.l),
        "invalid Coulomb Hessian shell l={} with {} components",
        s.l,
        s.scale.len()
    );
    ensure!(
        !s.expos.is_empty()
            && s.expos.len() == s.coefs.len()
            && s.expos.iter().all(|&x| x.is_finite() && x > 0.),
        "Coulomb Hessian requires positive finite exponents and matching contractions"
    );
    ensure!(
        s.cent
            .iter()
            .chain(&s.scale)
            .chain(&s.coefs)
            .all(|x| x.is_finite()),
        "non-finite basis data in Coulomb Hessian"
    );
    Ok(())
}

impl<const N: usize, const H: usize> CoulombDerivatives<N, H> {
    /// Create an empty, reusable workspace. Allocation follows the largest
    /// angular momenta actually encountered on this worker.
    pub fn new() -> Self {
        Self::default()
    }

    /// Evaluate one ordered Cartesian quartet with prepared radial pairs.
    /// slots assign each of A,B,C,D to a displacement, not necessarily
    /// different. Assigning a common atom before recurrence reduces both
    /// operation count and storage (10, 28, or 55 scalars per integral).
    pub(super) fn prepared_cartesian(
        &mut self,
        shells: [&OsShell; 4],
        pairs: [&[OsPrimitivePair]; 2],
        slots: [usize; 4],
        kernel: CoulombKernel,
    ) -> &[Jet<N, H>] {
        let [a, b, c, d] = shells;
        let [ia, ib, ic, id] = slots;
        debug_assert!(slots.iter().all(|&k| k <= N / 3));
        let angular = [a.l + b.l, c.l + d.l];
        let l = angular[0].max(angular[1]);
        if self.table.as_ref().map_or(true, |t| t.lmax < l) {
            self.table = Some(CartTable::new(l));
        }
        let table = self.table.as_ref().unwrap();
        let ab = Affine::difference(a, b, ia, ib);
        let cd = Affine::difference(c, d, ic, id);
        let ac = Affine::difference(a, c, ia, ic);
        let plane = self
            .vertical
            .contract(table, angular, pairs, [ab, cd, ac], kernel);
        transfer::<true, N, H>(table, [a, b], ab, plane, &mut self.bra);
        transfer::<false, N, H>(table, [c, d], cd, &self.bra, &mut self.cartesian);
        &self.cartesian
    }

    /// The geometry-independent pure-shell transform commutes with every
    /// derivative. Dummy s factors are identity rows of dimension one.
    fn block(
        &mut self,
        shells: [&OsShell; 4],
        slots: [usize; 4],
        rep: RhfBasisRepresentation,
        kernel: CoulombKernel,
    ) -> &[Jet<N, H>] {
        let [a, b, c, d] = shells;
        let bra = PreparedOsShellPair::from_shells(a, b);
        let ket = PreparedOsShellPair::from_shells(c, d);
        self.prepared_cartesian(
            shells,
            [&bra.primitive_pairs, &ket.primitive_pairs],
            slots,
            kernel,
        );
        self.finish(shells.map(|s| s.l), rep)
    }

    /// Apply the optional real-harmonic transform to a completed
    /// Cartesian block from either a prepared or a standalone call.
    pub(super) fn finish(&mut self, l: [usize; 4], rep: RhfBasisRepresentation) -> &[Jet<N, H>] {
        if matches!(rep, RhfBasisRepresentation::Cartesian) || l.iter().all(|&x| x < 2) {
            return &self.cartesian;
        }
        self.pure
            .resize(l.map(n_spherical).iter().product(), Jet::ZERO);
        transform_four_index(l, &self.cartesian, &mut self.transform, &mut self.pure);
        &self.pure
    }
}

impl EriHessianEngine {
    /// Full 1/r12 block, flattened in (a,b,c,d) order with d contiguous.
    /// Shells multiply normalized primitives as in the OS energy routines.
    /// Each role has independent derivatives, even at coincident positions.
    pub fn shell_block(
        &mut self,
        shells: [&OsShell; 4],
        rep: RhfBasisRepresentation,
    ) -> Result<&[EriDerivatives]> {
        self.shell_block_with_kernel(shells, rep, CoulombKernel::Full)
    }

    /// Screened or bare Coulomb block in atomic units. The short- and
    /// long-range weights and omega in bohr^-1 are fixed under displacement.
    pub fn shell_block_with_kernel(
        &mut self,
        shells: [&OsShell; 4],
        rep: RhfBasisRepresentation,
        kernel: CoulombKernel,
    ) -> Result<&[EriDerivatives]> {
        for s in shells {
            validate_shell(s)?;
        }
        kernel.validate()?;
        Ok(self.block(shells, [0, 1, 2, 3], rep, kernel))
    }
}

impl ThreeCenterHessianEngine {
    /// Raw (AB|P) in a,b,P order with P contiguous. A constant fourth
    /// factor follows P. Its exponent is zero, so it has no derivatives.
    /// This does not differentiate the inverse or square root of the metric.
    pub fn shell_block(
        &mut self,
        shells: [&OsShell; 3],
        rep: RhfBasisRepresentation,
    ) -> Result<&[AttractionDerivatives]> {
        for s in shells {
            validate_shell(s)?;
        }
        let [a, b, p] = shells;
        let one = constant_shell(p.cent);
        Ok(self.block([a, b, p, &one], [0, 1, 2, 2], rep, CoulombKernel::Full))
    }
}

impl MetricHessianEngine {
    /// Bare two-centre metric in P,Q order with Q contiguous. The two
    /// constants carry neither angular momentum nor primitive normalization.
    pub fn shell_block(
        &mut self,
        shells: [&OsShell; 2],
        rep: RhfBasisRepresentation,
    ) -> Result<&[PairDerivatives]> {
        for s in shells {
            validate_shell(s)?;
        }
        let [p, q] = shells;
        let left = constant_shell(p.cent);
        let right = constant_shell(q.cent);
        Ok(self.block(
            [p, &left, q, &right],
            [0, 0, 1, 1],
            rep,
            CoulombKernel::Full,
        ))
    }
}
