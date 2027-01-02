//! Nuclear derivatives of global and fixed-range GGA double hybrids.
//!
//! The reference minimizes the hybrid energy, not the total energy.
//! See F. Neese et al., J. Chem. Phys. 126, 124115 (2007),
//! doi:10.1063/1.2712433. The stationary doubles and occupied-space
//! adjoints are shared with MP2. Scale the amplitude functional by the
//! published OS and SS coefficients, replace HF response by CPKS and
//! differentiate the additional term E_xc(P) + V_xc(P):D on the SCF
//! quadrature. This also covers zero same-spin coefficients. No singles
//! correction, refitted mixing parameter or finite difference is used.

use super::{driver, functional::Semilocal, DoubleHybridMethod, DoubleHybridOptions};
use crate::correlation::{
    dft::{
        hessian::{Pt2Grid, WeightedGga},
        RksOptions, RksResult, UksResult,
    },
    mp2::{
        derivatives::{self, Model},
        Pt2Gradient, Pt2Hessian,
    },
};
use crate::dispersion::{
    evaluate_molecular_corrections, MolecularCorrectionOptions, MolecularCorrectionResult,
};
use crate::hamiltonian::hartree_fock::{hessian::Reference, RhfOptions};
use crate::molecule::Molecule;
use anyhow::{ensure, Result};

/// The stationary, unrelaxed Kohn-Sham reference, retained for orbital
/// output. Use the relaxed density in Pt2Gradient for a field derivative.
pub enum DoubleHybridScf {
    Restricted(RksResult),
    Unrestricted(UksResult),
}

/// Separate the reference from the post-SCF correction. Keeping the
/// settings private ties core, exchange, grid and dispersion to the same
/// surface when a result is used for several observables.
pub struct DoubleHybridReference {
    method: DoubleHybridMethod,
    scf: DoubleHybridScf,
    settings: RksOptions,
    pt: DoubleHybridOptions,
    auxiliary: Option<String>,
    corrections: MolecularCorrectionOptions,
}

/// Borrowed orbital data and owned response workspace for one evaluation.
struct Plan<'a> {
    reference: Reference<'a>,
    options: RhfOptions,
    model: Model,
    energies: Vec<&'a [f64]>,
    geometry: MolecularCorrectionResult,
}

impl DoubleHybridMethod {
    /// Weighted GGA components of the *variational reference* only.
    pub(super) fn gga_derivatives(self, hessian: bool) -> Result<WeightedGga> {
        WeightedGga::from_components(
            Semilocal::new(self)?.components(),
            (1. - self.exact_exchange(), self.semilocal_correlation()),
            hessian,
        )
    }

    /// Check only a known missing LibXC capability for the automatic
    /// frequency route. A failed SCF or response solve must remain an error.
    pub fn supports_analytical_hessian(self) -> Result<bool> {
        Ok(self.gga_derivatives(false)?.has_third())
    }
}

impl DoubleHybridReference {
    /// Converge just one canonical determinant with the normal SCF options.
    /// Geometry-only terms are kept separate for one eventual addition.
    pub fn new(
        mol: &mut Molecule,
        method: DoubleHybridMethod,
        scf: &RksOptions,
        pt: &DoubleHybridOptions,
        unrestricted: bool,
    ) -> Result<Self> {
        Self::new_with_aux(mol, method, scf, pt, unrestricted, Some("auto"))
    }

    /// Retain the same optional correlation fit in energy and derivatives.
    /// This choice and the RI-JK reference basis are independent.
    pub fn new_with_aux(
        mol: &mut Molecule,
        method: DoubleHybridMethod,
        scf: &RksOptions,
        pt: &DoubleHybridOptions,
        unrestricted: bool,
        auxiliary: Option<&str>,
    ) -> Result<Self> {
        let auxiliary = super::fitting::for_molecule(mol, auxiliary)?;
        let (settings, corrections) = driver::settings(method, scf, pt)?;
        let scf = if unrestricted {
            DoubleHybridScf::Unrestricted(driver::uks(mol, method, &settings)?)
        } else {
            DoubleHybridScf::Restricted(driver::rks(mol, method, &settings)?)
        };
        Ok(Self {
            auxiliary,
            method,
            scf,
            settings,
            pt: pt.clone(),
            corrections,
        })
    }

    /// The reference carries the ordinary hybrid orbitals and occupied
    /// subspaces. No relaxed density is written back into this determinant.
    pub fn scf(&self) -> &DoubleHybridScf {
        &self.scf
    }

    /// Match the chosen Hamiltonian and density-grid topology and build
    /// the independent noncanonical amplitude spaces. A paired frozen
    /// orbital remains in the occupied response of its parent spin.
    fn prepare<'a>(
        &'a self,
        mol: &Molecule,
        hessian: bool,
        pairs: Option<&'a crate::molecule_integrals::PackedAoEri>,
    ) -> Result<Plan<'a>> {
        let method = self.method;
        let o = &self.settings;
        let ax = method.exact_exchange();
        let semilocal = Semilocal::new(method)?;
        let gga = method.gga_derivatives(hessian)?;
        let ((mut reference, grid), count, energies) = match self.scf() {
            DoubleHybridScf::Restricted(s) => {
                let frozen = self
                    .pt
                    .frozen_core
                    .frozen_occupied(mol, s.occupied_orbitals)?;
                (
                    Pt2Grid::restricted_for_pt2(
                        mol,
                        o,
                        s,
                        &semilocal,
                        ax,
                        method.range_separation(),
                        gga,
                        hessian,
                        true,
                        pairs,
                    )?,
                    frozen,
                    vec![s.orbital_energies.as_slice()],
                )
            }
            DoubleHybridScf::Unrestricted(s) => {
                let frozen = driver::open_core(mol, s, &self.pt)?;
                (
                    Pt2Grid::unrestricted(
                        mol,
                        o,
                        s,
                        &semilocal,
                        ax,
                        method.range_separation(),
                        gga,
                        hessian,
                    )?,
                    frozen,
                    vec![
                        s.alpha_orbital_energies.as_slice(),
                        s.beta_orbital_energies.as_slice(),
                    ],
                )
            }
        };
        let geometry = evaluate_molecular_corrections(mol, &self.corrections)?;
        // The determinant printed by the SCF driver excludes both PT2
        // and the geometry terms. Report the latter before adding them
        // so a derivative run records its full energy convention.
        if o.verbosity > 0 {
            let (os, ss) = method.pt2_coefficients();
            println!("  {} frozen occupied / spin      {count}", method.name());
            println!("  PT2 coefficients              OS {os:.8}  SS {ss:.8}");
            if let Some(recipe) = method.dispersion_description() {
                println!("  Dispersion recipe             {recipe}");
            }
            for (enabled, label, energy) in [
                (geometry.d3_enabled, "D3 dispersion", geometry.d3_energy),
                (geometry.d4_enabled, "D4 dispersion", geometry.d4_energy),
                (geometry.chg_enabled, "CHG dispersion", geometry.chg_energy),
                (
                    geometry.gcp_enabled,
                    "gCP/SRB correction",
                    geometry.gcp_energy,
                ),
            ] {
                if enabled {
                    println!("  {label}: {energy:>20.12} Hartree");
                }
            }
        }
        reference.energy += geometry.energy;
        use crate::correlation::dft::DftTwoElectronMode;
        use crate::hamiltonian::hartree_fock::HartreeFockTwoElectronMode;
        let options = RhfOptions {
            two_electron_mode: match &o.two_electron_mode {
                DftTwoElectronMode::Exact => HartreeFockTwoElectronMode::Exact,
                DftTwoElectronMode::Rijk(fit) => HartreeFockTwoElectronMode::Rijk(fit.clone()),
            },
            basis_representation: o.basis_representation,
            eri_algorithm: o.eri_algorithm,
            eri_screening_tolerance: o.eri_screening_tolerance,
            eri_shell_screening: o.eri_shell_screening,
            use_integral_direct_fock: false,
            max_memory_mb: o.max_memory_mb,
            verbosity: 0,
            ..RhfOptions::default()
        };
        let (os, ss) = method.pt2_coefficients();
        let model = Model {
            os,
            ss,
            ax,
            range: method.range_separation(),
            tol: self.pt.denominator_tolerance,
            memory: o.max_memory_mb,
            frozen: vec![(0..count).collect(); energies.len()],
            auxiliary: self.auxiliary.clone(),
            xc: Some(std::rc::Rc::new(grid)),
        };
        Ok(Plan {
            reference,
            options,
            model,
            energies,
            geometry,
        })
    }

    /// Total energy (hartree), positive energy derivative (Eh/bohr) and
    /// relaxed AO density. The geometry term has no electronic response.
    pub fn gradient(&self, mol: &mut Molecule) -> Result<Pt2Gradient> {
        // An exact PT2 correction on RI-JK needs bare integrals only
        // during the forward transformation. The first-derivative driver
        // releases them before constructing the packed ERI adjoint.
        let mut timer = derivatives::profile::Timings::new();
        let p = self.prepare(mol, false, None)?;
        timer.mark("double-hybrid reference and XC preparation");
        let mut g = derivatives::gradient(mol, &p.reference, &p.options, &p.model, &p.energies)?;
        ensure!(
            g.gradient.len() == p.geometry.gradient.len(),
            "invalid geometry correction gradient"
        );
        for (x, y) in g
            .gradient
            .iter_mut()
            .flatten()
            .zip(p.geometry.gradient.iter().flatten())
        {
            *x += y;
        }
        Ok(g)
    }

    /// Total Cartesian Hessian (Eh/bohr²) and mixed field response at fixed
    /// nuclear positions, orbital occupations and quadrature topology.
    /// An independent comparison with the correction energy and gradient
    /// precedes the addition of any D3, D4, CHG or gCP force constants.
    pub fn hessian(&self, mol: &mut Molecule) -> Result<Pt2Hessian> {
        // A Hessian, in contrast, reuses the same potential for every
        // displacement. Keep its independent bare operator through the
        // last response, and account for it before preparing the XC grid.
        let pairs = match &self.scf {
            DoubleHybridScf::Restricted(s) => {
                driver::pair_tensor(mol, s, &self.settings, self.auxiliary.as_deref())?
            }
            DoubleHybridScf::Unrestricted(_) => None,
        };
        let p = self.prepare(mol, true, pairs.as_ref())?;
        let mut h = derivatives::hessian(mol, &p.reference, &p.options, &p.model, &p.energies)?;
        if let Some(extra) =
            crate::dispersion::hessian::checked(mol, &self.corrections, &p.geometry)?
        {
            ensure!(
                extra.dim() == h.hessian.dim(),
                "invalid geometry correction Hessian"
            );
            h.hessian += &extra;
            h.translation_residual = 0.;
            for row in h.hessian.rows() {
                for axis in 0..3 {
                    h.translation_residual = h
                        .translation_residual
                        .max(row.iter().skip(axis).step_by(3).sum::<f64>().abs());
                }
            }
        }
        Ok(h)
    }
}

/// Check the matrix-free action used on large molecules against the
/// full orbital Hessian on the same quadrature. Use a nonsymmetric
/// rotation vector to exercise both spin blocks and their cross terms.
#[cfg(all(test, feature = "libxc"))]
#[test]
fn direct_xc_action_matches_dense_orbital_kernel() -> Result<()> {
    use crate::hamiltonian::hartree_fock::hessian::ks::OrbitalAction;
    for open in [false, true] {
        let mut mol = super::derivative_tests::molecule(open, "6-31g", 0, 0.);
        let reference = DoubleHybridReference::new_with_aux(
            &mut mol,
            DoubleHybridMethod::B2Plyp,
            &super::tests::scf(),
            &DoubleHybridOptions::default(),
            open,
            None,
        )?;
        let plan = reference.prepare(&mol, false, None)?;
        let r = &plan.reference;
        let xc = plan.model.xc.unwrap();
        let dense = xc.orbital(r)?;
        let x = ndarray::Array1::from_shape_fn(r.nrot, |i| ((i + 1) as f64).sin());
        let expected = dense.dot(&x);
        let mut out = vec![0.25; r.nrot];
        derivatives::DirectXc(xc).apply(r, x.as_slice().unwrap(), &mut out)?;
        for (i, (&a, &b)) in expected.iter().zip(&out).enumerate() {
            assert!(
                (a + 0.25 - b).abs() < 2e-11,
                "spin={open}, rotation={i}, {a} vs {}",
                b - 0.25
            );
        }
    }
    Ok(())
}

/// Converge a restricted weighted hybrid and return the complete
/// double-hybrid gradient in Eh/bohr.
pub fn restricted_gradient(
    mol: &mut Molecule,
    method: DoubleHybridMethod,
    o: &RksOptions,
    pt: &DoubleHybridOptions,
) -> Result<Pt2Gradient> {
    DoubleHybridReference::new(mol, method, o, pt, false)?.gradient(mol)
}

/// Unrestricted analytical double-hybrid gradient including the two
/// occupied-virtual response spaces and spin-scaled PT2.
pub fn unrestricted_gradient(
    mol: &mut Molecule,
    method: DoubleHybridMethod,
    o: &RksOptions,
    pt: &DoubleHybridOptions,
) -> Result<Pt2Gradient> {
    DoubleHybridReference::new(mol, method, o, pt, true)?.gradient(mol)
}

/// Restricted Cartesian force constants and relaxed dipole derivatives.
pub fn restricted_hessian(
    mol: &mut Molecule,
    method: DoubleHybridMethod,
    o: &RksOptions,
    pt: &DoubleHybridOptions,
) -> Result<Pt2Hessian> {
    DoubleHybridReference::new(mol, method, o, pt, false)?.hessian(mol)
}

/// Unrestricted Cartesian force constants and relaxed dipole derivatives.
pub fn unrestricted_hessian(
    mol: &mut Molecule,
    method: DoubleHybridMethod,
    o: &RksOptions,
    pt: &DoubleHybridOptions,
) -> Result<Pt2Hessian> {
    DoubleHybridReference::new(mol, method, o, pt, true)?.hessian(mol)
}
