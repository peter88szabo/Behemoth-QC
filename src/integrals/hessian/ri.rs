//! Stream raw three-centre integrals and the two-centre Coulomb metric
//! with the same AO offsets and fitting functions as the RI energy.
//!
//! The derivatives of a fit involve the metric solve as well as derivatives
//! of the two operators. This layer supplies the raw operators and supports
//! contraction with fixed weights. In particular a Hessian of a fitted
//! energy must also differentiate its coefficients.

use super::coulomb::{validate_shell, CoulombDerivatives};
use super::molecular::dimensions;
use super::IntegralDerivatives;
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::integrals::eri_obara_saika::{OsShell, PreparedOsShellPair};
use crate::integrals::eri_obara_saika_primitive::OsPrimitivePair;
use crate::integrals::range_separated::CoulombKernel;
use crate::integrals::ri_auxiliary_basis::{AuxiliaryShell, RiAuxiliaryBasis};
use crate::integrals::ri_three_center_gradient::{
    constant_shell, orbital_shells, shell_count, OrbitalShell,
};
use crate::molecule::Molecule;
use anyhow::{ensure, Result};
use ndarray::Array2;

/// Metadata and derivatives for one ordered shell tuple. The final function
/// index is contiguous. Positions on the orbital and auxiliary axes use
/// their own zero-based global offsets. Distinct axes may share an atom.
pub struct RiDerivativeBlock<'a, const K: usize, const N: usize, const H: usize> {
    pub atoms: [usize; K],
    pub first_function: [usize; K],
    pub dimensions: [usize; K],
    pub values: &'a [IntegralDerivatives<N, H>],
}

impl<const K: usize, const N: usize, const H: usize> RiDerivativeBlock<'_, K, N, H> {
    /// Contract this block at constant weights. The caller supplies any
    /// symmetry factors, with one weight per value in block order. Add the
    /// nuclear gradient (atom,axis) and Hessian (3*atom+axis) to the supplied
    /// arrays and return the weighted integral. Derivative units are per
    /// bohr and per bohr squared, respectively.
    pub fn contract_into(
        &self,
        weights: &[f64],
        gradient: &mut [[f64; 3]],
        hessian: &mut Array2<f64>,
    ) -> Result<f64> {
        ensure!(
            K == N / 3 + 1 && weights.len() == self.values.len(),
            "RI derivative weight or centre count mismatch"
        );
        let nc = 3 * gradient.len();
        ensure!(
            (H == 0 || hessian.dim() == (nc, nc)) && self.atoms.iter().all(|&a| a < gradient.len()),
            "invalid RI derivative nuclear dimensions"
        );
        let mut sum = IntegralDerivatives::default();
        for (&w, x) in weights.iter().zip(self.values) {
            sum.axpy(w, x);
        }
        let last = self.atoms[K - 1];
        for i in 0..N {
            let a = self.atoms[i / 3];
            if a != last {
                gradient[a][i % 3] += sum.gradient[i];
                gradient[last][i % 3] -= sum.gradient[i];
            }
        }
        if H != 0 {
            sum.scatter(&self.atoms, 1., hessian);
        }
        Ok(sum.value)
    }
}

/// A fitting function is multiplied by one, represented by an unnormalized
/// s factor with zero exponent. Prepare this radial pair once per shell.
struct PreparedAuxiliary<'a> {
    basis: &'a AuxiliaryShell,
    constant: OsShell,
    products: Vec<OsPrimitivePair>,
}

/// Three independent relative coordinates for V, six for A. Each has
/// a packed symmetric curvature when computing second derivatives.
pub type RiHessianEngine<'a> = RiDerivativeEngine<'a, 6, 21>;

/// Molecular RI derivative engine for the current geometry. Keep one
/// engine per worker and loop over P inside each orbital pair AB. The
/// most recent AB radial contraction is cached across P. Auxiliary data
/// are borrowed from the matching RI basis and are immutable.
pub struct RiDerivativeEngine<'a, const HV: usize, const HA: usize> {
    rep: RhfBasisRepresentation,
    kernel: CoulombKernel,
    orbitals: Vec<OrbitalShell>,
    auxiliary: Vec<PreparedAuxiliary<'a>>,
    pair: Option<([usize; 2], Vec<OsPrimitivePair>)>,
    metric: CoulombDerivatives<3, HV>,
    three: CoulombDerivatives<6, HA>,
}

impl<'a, const HV: usize, const HA: usize> RiDerivativeEngine<'a, HV, HA> {
    /// Use the same representation on both orbital and fitting functions.
    /// Rebuild the auxiliary basis after nuclear motion. A centre mismatch
    /// would attach a derivative evaluated at one geometry to another.
    pub fn new(
        molecule: &Molecule,
        auxiliary: &'a RiAuxiliaryBasis,
        rep: RhfBasisRepresentation,
    ) -> Result<Self> {
        Self::with_kernel(molecule, auxiliary, rep, CoulombKernel::Full)
    }

    /// Differentiate both the orbital products and the fitting metric
    /// using the same interaction. Its range (bohr⁻¹) and dimensionless
    /// SR/LR weights are fixed under a nuclear displacement. The SCF
    /// separately fits positive radial components, with any signed
    /// exchange mixing applied only to the fitted energies and Focks.
    pub fn with_kernel(
        molecule: &Molecule,
        auxiliary: &'a RiAuxiliaryBasis,
        rep: RhfBasisRepresentation,
        kernel: CoulombKernel,
    ) -> Result<Self> {
        kernel.validate()?;
        ensure!(
            matches!((HV, HA), (6, 21) | (0, 0)),
            "invalid RI derivative order"
        );
        ensure!(
            rep == auxiliary.representation(),
            "RI derivative orbital and fitting representations differ"
        );
        ensure!(
            !auxiliary.shells().is_empty(),
            "empty RI derivative fitting basis"
        );
        dimensions(molecule, rep)?;
        let orbitals = orbital_shells(molecule, rep)?;
        for x in &orbitals {
            validate_shell(&x.shell)?;
        }
        let mut prepared = Vec::with_capacity(auxiliary.shells().len());
        for basis in auxiliary.shells() {
            validate_shell(&basis.shell)?;
            ensure!(
                molecule.atom.get(basis.atom_index).map(|a| a.coord) == Some(basis.shell.cent),
                "RI derivative fitting basis does not match molecular geometry at atom {}",
                basis.atom_index + 1
            );
            let constant = constant_shell(basis.shell.cent);
            let products =
                PreparedOsShellPair::from_shells(&basis.shell, &constant).primitive_pairs;
            prepared.push(PreparedAuxiliary {
                basis,
                constant,
                products,
            });
        }
        Ok(Self {
            rep,
            kernel,
            orbitals,
            auxiliary: prepared,
            pair: None,
            metric: CoulombDerivatives::new(),
            three: CoulombDerivatives::new(),
        })
    }

    /// Number of orbital shells in molecular input order.
    pub fn orbital_shell_count(&self) -> usize {
        self.orbitals.len()
    }

    /// Number of auxiliary shells in the RI energy ordering.
    pub fn auxiliary_shell_count(&self) -> usize {
        self.auxiliary.len()
    }

    /// Raw (P|Q) derivatives in ordered auxiliary function pairs.
    /// No assumptions about triangular traversal or metric rank are made.
    pub fn metric_block(&mut self, p: usize, q: usize) -> Result<RiDerivativeBlock<'_, 2, 3, HV>> {
        ensure!(
            p < self.auxiliary.len() && q < self.auxiliary.len(),
            "invalid RI metric shell"
        );
        let (p, q) = (&self.auxiliary[p], &self.auxiliary[q]);
        let shells = [&p.basis.shell, &p.constant, &q.basis.shell, &q.constant];
        self.metric.prepared_cartesian(
            shells,
            [&p.products, &q.products],
            [0, 0, 1, 1],
            self.kernel,
        );
        let values = self.metric.finish(shells.map(|s| s.l), self.rep);
        Ok(RiDerivativeBlock {
            atoms: [p.basis.atom_index, q.basis.atom_index],
            first_function: [p.basis.first_function, q.basis.first_function],
            dimensions: [p, q].map(|s| shell_count(s.basis.shell.l, self.rep)),
            values,
        })
    }

    /// Raw (AB|P) derivatives. The fitting centre is role 2. A,B are
    /// orbital shells, P an auxiliary shell. Passing A=B retains the
    /// complete square block, including its off-diagonal entries.
    pub fn three_center_block(
        &mut self,
        a: usize,
        b: usize,
        p: usize,
    ) -> Result<RiDerivativeBlock<'_, 3, 6, HA>> {
        ensure!(
            a < self.orbitals.len() && b < self.orbitals.len() && p < self.auxiliary.len(),
            "invalid RI three-centre shell"
        );
        let indices = [a, b];
        let (a, b, p) = (&self.orbitals[a], &self.orbitals[b], &self.auxiliary[p]);
        if self.pair.as_ref().map(|x| x.0) != Some(indices) {
            self.pair = Some((
                indices,
                PreparedOsShellPair::from_shells(&a.shell, &b.shell).primitive_pairs,
            ));
        }
        let shells = [&a.shell, &b.shell, &p.basis.shell, &p.constant];
        let ab = &self.pair.as_ref().unwrap().1;
        self.three
            .prepared_cartesian(shells, [ab, &p.products], [0, 1, 2, 2], self.kernel);
        let values = self.three.finish(shells.map(|s| s.l), self.rep);
        Ok(RiDerivativeBlock {
            atoms: [a.atom_index, b.atom_index, p.basis.atom_index],
            first_function: [a.first_function, b.first_function, p.basis.first_function],
            dimensions: [a.shell.l, b.shell.l, p.basis.shell.l].map(|l| shell_count(l, self.rep)),
            values,
        })
    }
}
