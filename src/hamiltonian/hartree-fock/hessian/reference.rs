//! Real, variational HF reference data in occupied and virtual blocks.
//! These checks precede any fourth-order integral work. In particular a
//! UHF/ROHF result does not retain AO ERIs or a Gaussian geometry identity.

use super::super::{scf::uhf::open_shell_occupations, RhfBasisRepresentation};
use super::{HartreeFockTwoElectronMode, RhfOptions, RhfResult, RohfResult, UhfResult};
use crate::integrals::{
    molecular_spherical_basis::MolecularSphericalBasis, ri_jk::GaussianBasisIdentity,
};
use crate::molecule::Molecule;
use crate::molecule_integrals::PackedAoEri;
use crate::numeric::linalg::{Backend, LinAlg};
use anyhow::{ensure, Result};
use ndarray::{s, Array2, ArrayView2};

/// One spatial-orbital set. An RHF channel carries weight two. A map entry
/// identifies a nonredundant rotation by its virtual and occupied indices.
/// ROHF spin channels share the indices of all closed–virtual rotations.
pub(crate) struct Space<'a> {
    pub c: &'a Array2<f64>,
    pub occ: usize,
    pub fock: Array2<f64>,
    pub map: Array2<usize>,
    pub density: &'a Array2<f64>,
}

impl Space<'_> {
    pub fn occupied(&self) -> ArrayView2<'_, f64> {
        self.c.slice(s![.., ..self.occ])
    }
    pub fn virtuals(&self) -> ArrayView2<'_, f64> {
        self.c.slice(s![.., self.occ..])
    }
    pub fn oo(&self) -> ArrayView2<'_, f64> {
        self.fock.slice(s![..self.occ, ..self.occ])
    }
    pub fn vo(&self) -> ArrayView2<'_, f64> {
        self.fock.slice(s![self.occ.., ..self.occ])
    }
    pub fn vv(&self) -> ArrayView2<'_, f64> {
        self.fock.slice(s![self.occ.., self.occ..])
    }

    /// C_occ B C_occ^T for an occupied-space operator B.
    pub fn expand_oo(&self, l: &LinAlg, b: ArrayView2<'_, f64>) -> Array2<f64> {
        if self.occ == 0 {
            return Array2::zeros((self.c.nrows(), self.c.nrows()));
        }
        let left = l.matmul_views(self.occupied(), b);
        l.matmul_transpose_right_views(left.view(), self.occupied())
    }

    /// Transform only columns with an occupied ket. Retain all bra rows
    /// so both the metric correction and CPHF right hand side reuse them.
    pub fn project(&self, l: &LinAlg, b: &Array2<f64>) -> Array2<f64> {
        if self.occ == 0 {
            return Array2::zeros((self.c.ncols(), 0));
        }
        let right = l.matmul_views(b.view(), self.occupied());
        l.matmul_views(self.c.t(), right.view())
    }

    /// Map an independent rotation vector to this spin's occupied–virtual block.
    pub fn amplitudes(&self, x: &[f64]) -> Array2<f64> {
        self.map.mapv(|k| x[k])
    }

    /// Project a block back to the independent variables, summing common
    /// orbital gradients for high-spin ROHF.
    pub fn accumulate(&self, block: ArrayView2<'_, f64>, out: &mut [f64]) {
        debug_assert_eq!(block.dim(), self.map.dim());
        for (index, &k) in self.map.indexed_iter() {
            out[k] += block[index];
        }
    }
}

/// Each spin density is in the reference AO representation. The sole RHF
/// density includes both spins, matching the restricted integral interface.
pub(crate) struct Reference<'a> {
    pub spins: Vec<Space<'a>>,
    pub common: bool,
    pub nrot: usize,
    pub packed: Option<&'a PackedAoEri>,
    pub energy: f64,
    pub stationarity: f64,
    pub retained_bytes: usize,
    pub l: LinAlg,
}

/// Stationary AO matrices for one independent HF or KS spin space.
pub(crate) struct Orbitals<'a> {
    pub c: &'a Array2<f64>,
    pub f: &'a Array2<f64>,
    pub p: &'a Array2<f64>,
    pub occ: usize,
}

/// A fit is part of the Hamiltonian. Check the actual reference recipe
/// before borrowing its orbitals for any derivative.
fn same_repulsion(
    saved: &HartreeFockTwoElectronMode,
    requested: &HartreeFockTwoElectronMode,
) -> bool {
    use HartreeFockTwoElectronMode::{Exact, Rijk};
    match (saved, requested) {
        (Exact, Exact) => true,
        (Rijk(a), Rijk(b)) => a.auxiliary_basis_name == b.auxiliary_basis_name,
        _ => false,
    }
}

/// Compare operator or density matrices without relying on AO counts alone.
fn close(a: &Array2<f64>, b: &Array2<f64>, tol: f64) -> bool {
    a.dim() == b.dim()
        && a.indexed_iter()
            .all(|(ij, &x)| (x - b[ij]).abs() <= tol * (1. + x.abs()))
}

/// The open-shell result lacks the identity snapshot retained by RHF.
/// Compare live overlap and core operators to prevent using old orbitals
/// on a displaced geometry, wrong external field or changed ECP.
pub(crate) fn check_open_geometry(
    mol: &mut Molecule,
    rep: RhfBasisRepresentation,
    overlap: &Array2<f64>,
    core: &Array2<f64>,
) -> Result<()> {
    mol.flatten_atom_orbital_info_for_hamiltonian();
    let mut s = mol.build_overlap_matrix();
    let mut h = mol.build_kinetic_matrix() + mol.build_nuclear_attraction_matrix();
    if rep == RhfBasisRepresentation::Spherical {
        let basis = MolecularSphericalBasis::new(mol);
        s = basis.transform_operator(&s)?;
        h = basis.transform_operator(&h)?;
    }
    ensure!(
        close(&s, overlap, 1e-11) && close(&h, core, 1e-11),
        "open-shell HF reference geometry or one-electron Hamiltonian has changed"
    );
    Ok(())
}

impl<'a> Reference<'a> {
    /// Validate occupations, AO metric and determinant before constructing
    /// the rotation map. Use the actual physical MO Fock matrices throughout
    /// so that a unitary change of gauge within a subspace is harmless.
    pub(crate) fn build(
        mol: &Molecule,
        overlap: &Array2<f64>,
        channels: &[Orbitals<'a>],
        common: bool,
        energy: f64,
    ) -> Result<Self> {
        let n = overlap.nrows();
        ensure!(
            n > 0 && overlap.ncols() == n && energy.is_finite(),
            "invalid determinant reference dimensions or energy"
        );
        let (na, nb) = open_shell_occupations(mol.electron_count()?, mol.multi)?;
        ensure!(
            na > 0 && channels[0].occ == na && channels.last().unwrap().occ == nb,
            "orbital occupations disagree with the molecular charge or multiplicity"
        );
        let l = LinAlg::new(Backend::Auto)?;
        let mut spins: Vec<Space> = Vec::new();
        let mut nrot = 0;
        let weight = if channels.len() == 1 { 2. } else { 1. };
        for (spin, &Orbitals { c, f, p, occ }) in channels.iter().enumerate() {
            ensure!(
                occ <= n && c.dim() == (n, n) && f.dim() == (n, n) && p.dim() == (n, n),
                "analytical Hessian requires complete square MO spaces and matching AO matrices"
            );
            let gram = l.matmul_views(c.t(), l.matmul(overlap, c).view());
            ensure!(
                close(&gram, &Array2::eye(n), 1e-7),
                "reference orbitals are not orthonormal in the AO metric"
            );
            let fock = l.matmul_views(c.t(), l.matmul(f, c).view());
            ensure!(
                fock.iter().all(|v| v.is_finite()),
                "non-finite stationary orbital matrix"
            );
            let map = Array2::from_shape_fn((n - occ, occ), |(a, i)| {
                if common && spin == 1 && a + occ >= na {
                    spins[0].map[(a + occ - na, i)]
                } else {
                    let k = nrot;
                    nrot += 1;
                    k
                }
            });
            let space = Space {
                c,
                occ,
                fock,
                map,
                density: p,
            };
            let projector = space.expand_oo(&l, Array2::eye(occ).view());
            ensure!(
                close(p, &(projector * weight), 2e-7),
                "reference density differs from the occupied projector"
            );
            spins.push(space);
        }
        let mut gradient = vec![0.; nrot];
        for s in &spins {
            s.accumulate(s.vo(), &mut gradient);
        }
        let stationarity = gradient.into_iter().map(f64::abs).fold(0., f64::max);
        // The usual SCF target gives much smaller residuals. Reject a
        // loose/nonstationary reference before dropping second-order MOs.
        ensure!(stationarity<1e-5, "stationarity residual {stationarity:.3e} Eh is too large for orbital response, tighten SCF convergence");
        Ok(Self {
            spins,
            common,
            nrot,
            energy,
            stationarity,
            packed: None,
            retained_bytes: 0,
            l,
        })
    }

    pub fn restricted(mol: &Molecule, r: &'a RhfResult, o: &RhfOptions) -> Result<Self> {
        ensure!(
            r.converged
                && r.embedding.is_none()
                && r.basis_representation == o.basis_representation
                && same_repulsion(&r.two_electron_mode, &o.two_electron_mode)
                && r.reference_identity
                    == GaussianBasisIdentity::for_scf(mol, o.basis_representation),
            "RHF Hessian requires a converged, matching reference at this geometry"
        );
        let mut data = Self::build(
            mol,
            &r.overlap,
            &[Orbitals {
                c: &r.molecular_orbitals,
                f: &r.fock,
                p: &r.density,
                occ: r.occupied_orbitals,
            }],
            false,
            r.total_energy,
        )?;
        data.packed = r.packed_ao_electron_repulsion_integrals.as_ref();
        data.retained_bytes = r.ao_electron_repulsion_integrals.len() * 8;
        Ok(data)
    }

    pub fn unrestricted(mol: &mut Molecule, r: &'a UhfResult, o: &RhfOptions) -> Result<Self> {
        ensure!(
            r.converged
                && r.embedding.is_none()
                && r.basis_representation == o.basis_representation
                && same_repulsion(&r.two_electron_mode, &o.two_electron_mode),
            "UHF Hessian requires a converged, matching reference"
        );
        check_open_geometry(mol, o.basis_representation, &r.overlap, &r.core_hamiltonian)?;
        Self::build(
            mol,
            &r.overlap,
            &[
                Orbitals {
                    c: &r.alpha_molecular_orbitals,
                    f: &r.alpha_fock,
                    p: &r.alpha_density,
                    occ: r.alpha_electrons,
                },
                Orbitals {
                    c: &r.beta_molecular_orbitals,
                    f: &r.beta_fock,
                    p: &r.beta_density,
                    occ: r.beta_electrons,
                },
            ],
            false,
            r.total_energy,
        )
    }

    pub fn open_shell(mol: &mut Molecule, r: &'a RohfResult, o: &RhfOptions) -> Result<Self> {
        ensure!(
            r.converged
                && r.embedding.is_none()
                && r.basis_representation == o.basis_representation
                && same_repulsion(&r.two_electron_mode, &o.two_electron_mode)
                && r.closed_orbitals == r.beta_electrons
                && r.closed_orbitals + r.open_orbitals == r.alpha_electrons,
            "ROHF Hessian requires a converged, matching high-spin reference"
        );
        check_open_geometry(mol, o.basis_representation, &r.overlap, &r.core_hamiltonian)?;
        Self::build(
            mol,
            &r.overlap,
            &[
                Orbitals {
                    c: &r.molecular_orbitals,
                    f: &r.alpha_fock,
                    p: &r.alpha_density,
                    occ: r.alpha_electrons,
                },
                Orbitals {
                    c: &r.molecular_orbitals,
                    f: &r.beta_fock,
                    p: &r.beta_density,
                    occ: r.beta_electrons,
                },
            ],
            true,
            r.total_energy,
        )
    }

    /// Multiplicity of the spatial density channel in the spin trace.
    pub fn weight(&self) -> f64 {
        if self.spins.len() == 1 {
            2.
        } else {
            1.
        }
    }
    pub fn nao(&self) -> usize {
        self.spins[0].c.nrows()
    }

    /// At a stationary point W = sum_s P_s F_s P_s in one-spin projectors.
    /// In ROHF this uses the full alpha occupied block, including its
    /// closed–open entries, and the beta closed block.
    pub fn weighted_density(&self) -> Array2<f64> {
        let mut w = Array2::zeros((self.nao(), self.nao()));
        for s in &self.spins {
            w.scaled_add(self.weight(), &s.expand_oo(&self.l, s.oo()));
        }
        w
    }
}
