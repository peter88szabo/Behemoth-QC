//! Scientific invariants of an orbital view. A population calculation needs
//! a consistent density. A canonical export additionally needs eigenpairs
//! when the underlying one-electron operator was retained.

use anyhow::{bail, ensure, Context, Result};
use ndarray::Array2;

use super::orbital_reference::density_electron_count;
use super::{OrbitalReference, ReferenceMethod, SpinOrbitalBlock, SpinTreatment};

impl OrbitalReference<'_> {
    /// Validate the state used for properties. `electron_tolerance` is the
    /// absolute tolerance on Tr(P S) in electrons per spin. Metric and
    /// occupation tests use the same numerical tolerance capped at 1e-5,
    /// so a loosened electron-count test cannot disable orbital checks.
    ///
    /// Rectangular C is allowed when linear dependencies removed AO modes.
    /// No assumption is made about eigenvalue ordering or an Aufbau state.
    /// Use `validate_canonical` if a diagonal Fock representation is needed.
    pub fn validate(&self, electron_tolerance: f64) -> Result<()> {
        ensure!(self.converged, "orbital reference did not converge");
        ensure!(
            electron_tolerance.is_finite() && electron_tolerance > 0.0,
            "orbital-reference electron tolerance must be finite and positive"
        );
        ensure!(
            self.total_energy.is_finite()
                && self
                    .electronic_energy
                    .iter()
                    .chain(self.nuclear_repulsion_energy.iter())
                    .all(|e| e.is_finite()),
            "orbital-reference energy is non-finite"
        );
        let number_of_aos = self.overlap.nrows();
        ensure!(
            number_of_aos > 0,
            "orbital-reference overlap matrix must be non-empty"
        );
        validate_matrix("overlap", self.overlap, number_of_aos)?;
        ensure!(
            self.overlap.diag().iter().all(|v| *v > 0.0),
            "orbital-reference overlap has non-positive AO norms"
        );
        if let Some(core) = self.core_hamiltonian {
            validate_matrix("core Hamiltonian", core, number_of_aos)?;
        }
        if self.metadata.ao_to_atom.len() != number_of_aos {
            bail!(
                "orbital-reference AO mapping has length {}, expected {number_of_aos}",
                self.metadata.ao_to_atom.len()
            );
        }
        let number_of_atoms = self.metadata.atom_labels.len();
        if number_of_atoms == 0
            || self.metadata.atom_z.len() != number_of_atoms
            || self.metadata.atom_coords_bohr.len() != number_of_atoms
        {
            bail!("orbital-reference atom metadata has inconsistent lengths");
        }
        if self
            .metadata
            .atom_core_z
            .as_ref()
            .is_some_and(|charges| charges.len() != number_of_atoms)
        {
            bail!("orbital-reference core-charge metadata has inconsistent length");
        }
        if self
            .metadata
            .ao_to_atom
            .iter()
            .any(|&atom_index| atom_index >= number_of_atoms)
        {
            bail!("orbital-reference AO mapping contains an invalid atom index");
        }
        ensure!(
            self.metadata
                .atom_z
                .iter()
                .chain(self.metadata.atom_core_z.iter().flatten())
                .chain(self.metadata.atom_coords_bohr.iter().flatten())
                .all(|v| v.is_finite()),
            "non-finite atomic charge or coordinate in orbital reference"
        );
        if self.spin_treatment != SpinTreatment::Unrestricted {
            ensure!(
                self.alpha.coefficients == self.beta.coefficients,
                "restricted references require common alpha and beta orbitals"
            );
        }
        let closed = self.spin_treatment == SpinTreatment::RestrictedClosedShell;
        if closed {
            ensure!(
                self.alpha.occupations == self.beta.occupations
                    && self.alpha.density == self.beta.density,
                "restricted closed-shell reference has different spin densities or occupations"
            );
        }
        for (label, block) in [("alpha", &self.alpha), ("beta", &self.beta)] {
            validate_spin_block(label, block, self.overlap, electron_tolerance)?;
        }
        // The two restricted closed-shell blocks were compared above.
        let tolerance = electron_tolerance.min(1.0e-5);
        let correlated = self.method == ReferenceMethod::Casscf;
        validate_orbitals("alpha", &self.alpha, self.overlap, tolerance, correlated)?;
        if !closed {
            validate_orbitals("beta", &self.beta, self.overlap, tolerance, correlated)?;
        }
        Ok(())
    }

    /// Check Cᵀ F C = diag(epsilon) on the retained orbital subspace.
    /// `energy_tolerance` bounds each residual in Hartree. The projected
    /// equation is appropriate even if nearly dependent modes were removed.
    /// ROHF spin Focks and general CASSCF active blocks need not individually
    /// have these eigenpairs. They use the general density contract instead.
    pub fn validate_canonical(&self, electron_tolerance: f64, energy_tolerance: f64) -> Result<()> {
        self.validate(electron_tolerance)?;
        ensure!(
            energy_tolerance.is_finite() && energy_tolerance > 0.0,
            "canonical energy tolerance must be finite and positive"
        );
        ensure!(
            matches!(
                self.method,
                ReferenceMethod::Rhf
                    | ReferenceMethod::Uhf
                    | ReferenceMethod::Rks
                    | ReferenceMethod::Uks
            ),
            "this reference has no ordinary canonical spin Fock contract"
        );
        for (label, block) in [("alpha", &self.alpha), ("beta", &self.beta)] {
            let energies = block
                .orbital_energies
                .context("canonical validation requires orbital energies")?;
            let fock = block
                .fock
                .context("canonical validation requires a Fock or Kohn-Sham matrix")?;
            let c = block.coefficients;
            let f_mo = c.t().dot(&fock.dot(c));
            for ((p, q), &value) in f_mo.indexed_iter() {
                let residual = value - if p == q { energies[p] } else { 0.0 };
                ensure!(residual.abs() <= energy_tolerance,
                    "{label} canonical Fock residual ({p},{q}) = {residual:.3e} Eh exceeds {energy_tolerance:.3e} Eh");
            }
        }
        Ok(())
    }
}

/// Check real symmetric AO operators and densities before contraction.
/// The relative allowance accommodates accumulation order for large core
/// entries while also bounding the absolute error around zero.
fn validate_matrix(label: &str, matrix: &Array2<f64>, n: usize) -> Result<()> {
    ensure!(
        matrix.dim() == (n, n),
        "{label} has inconsistent dimensions"
    );
    for ((i, j), &v) in matrix.indexed_iter() {
        ensure!(v.is_finite(), "{label} contains a non-finite value");
        if j < i {
            let w = matrix[(j, i)];
            ensure!(
                (v - w).abs() <= 1e-8 * (1.0 + v.abs().max(w.abs())),
                "{label} is not symmetric at ({i},{j})"
            );
        }
    }
    Ok(())
}

/// Check one-spin array extents, finite data, and electron conservation in
/// the AO metric. The trace alone cannot detect an occupied/virtual swap.
fn validate_spin_block(
    label: &str,
    block: &SpinOrbitalBlock<'_>,
    overlap: &Array2<f64>,
    electron_tolerance: f64,
) -> Result<()> {
    let number_of_aos = overlap.nrows();
    if block.coefficients.nrows() != number_of_aos {
        bail!("{label} orbital coefficients have an inconsistent AO dimension");
    }
    let number_of_orbitals = block.coefficients.ncols();
    ensure!(
        (1..=number_of_aos).contains(&number_of_orbitals),
        "{label} has an invalid number of orbitals"
    );
    if block.occupations.len() != number_of_orbitals {
        bail!("{label} occupation count does not match the orbital count");
    }
    if block
        .orbital_energies
        .is_some_and(|energies| energies.len() != number_of_orbitals)
    {
        bail!("{label} orbital-energy count does not match the orbital count");
    }
    if let Some(energies) = block.orbital_energies {
        ensure!(
            energies.iter().all(|x| x.is_finite()),
            "{label} orbital energies contain a non-finite value"
        );
    }
    validate_matrix(&format!("{label} density"), &block.density, number_of_aos)?;
    if let Some(fock) = block.fock {
        validate_matrix(&format!("{label} Fock matrix"), fock, number_of_aos)?;
    }
    if block.occupations.iter().any(|occupation| {
        !occupation.is_finite() || *occupation < -1.0e-10 || *occupation > 1.0 + 1.0e-10
    }) {
        bail!("{label} spin occupations must be finite and between zero and one");
    }
    ensure!(
        block.coefficients.iter().all(|v| v.is_finite()),
        "{label} orbital coefficients contain a non-finite value"
    );
    let density_electrons = density_electron_count(&block.density, overlap);
    let occupation_electrons = block.electron_count_from_occupations();
    ensure!((density_electrons - occupation_electrons).abs() <= electron_tolerance,
        "{label} density electron count {density_electrons:.10} differs from occupations {occupation_electrons:.10}");
    Ok(())
}

/// In nonorthogonal AOs, gamma = (S C)ᵀ P (S C). For independent particles
/// this equals diag(f), even for fractional f. CASSCF supplies only the
/// diagonal of its one-body RDM as occupations, so coherences are allowed.
/// Reconstruction also detects density outside a reduced orbital space.
fn validate_orbitals(
    label: &str,
    block: &SpinOrbitalBlock<'_>,
    s: &Array2<f64>,
    tol: f64,
    correlated: bool,
) -> Result<()> {
    let c = block.coefficients;
    let sc = s.dot(c);
    for ((p, q), &v) in c.t().dot(&sc).indexed_iter() {
        let residual = v - if p == q { 1.0 } else { 0.0 };
        ensure!(
            residual.abs() <= tol,
            "{label} orbitals are not S-orthonormal at ({p},{q}), residual {residual:.3e}"
        );
    }
    let gamma = sc.t().dot(&block.density.dot(&sc));
    for ((p, q), &v) in gamma.indexed_iter() {
        let expected = if p == q { block.occupations[p] } else { 0.0 };
        ensure!(v.is_finite() && ((correlated && p != q) || (v - expected).abs() <= tol),
            "{label} density disagrees with orbitals and occupations at ({p},{q}), found {v:.6e}, expected {expected:.6e}");
    }
    if correlated {
        // In a general CASSCF orbital basis the diagonal alone cannot
        // detect an impossible coherence. A one-spin density operator
        // and its hole operator I − γ must both be positive semidefinite.
        // Skip the eigensolve when every Gershgorin interval already
        // lies within the physical range [0, 1] to the supplied tolerance.
        let certified = gamma.rows().into_iter().enumerate().all(|(p, row)| {
            let radius: f64 = row
                .iter()
                .enumerate()
                .filter(|(q, _)| p != *q)
                .map(|(_, v)| v.abs())
                .sum();
            row[p] - radius >= -tol && row[p] + radius <= 1.0 + tol
        });
        if !certified {
            use crate::numeric::linalg::{Backend, LinAlg};
            let symmetric = 0.5 * (&gamma + &gamma.t());
            let occupations = LinAlg::new(Backend::Auto)?.symmetric_eigenvalues(&symmetric)?;
            ensure!(
                occupations
                    .iter()
                    .all(|&f| f.is_finite() && f >= -tol && f <= 1.0 + tol),
                "{label} correlated density has natural spin occupations outside [0,1]"
            );
        }
    }
    if c.ncols() < c.nrows() {
        let represented = c.dot(&gamma).dot(&c.t());
        for ((mu, nu), &v) in represented.indexed_iter() {
            let norm = s[(mu, mu)].sqrt() * s[(nu, nu)].sqrt();
            let residual = (block.density[(mu, nu)] - v) * norm;
            ensure!(
                residual.abs() <= tol,
                "{label} density lies outside the retained orbital space at ({mu},{nu})"
            );
        }
    }
    Ok(())
}
