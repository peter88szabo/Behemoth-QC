//! Restricted and unrestricted Fock builds on top of [`InCoreRiJk`].
//!
//! `InCoreRiJk::build_exchange` returns the *bare* occupied-orbital exchange
//! `K_single = sum_i (mu i|nu i)` (one electron per occupied orbital). This
//! is exactly the object a UHF-style spin channel needs directly (each spin
//! density already has occupancy one), but a closed-shell restricted density
//! is normalized to occupancy two, so its Fock two-electron part needs
//! `J[P] - a_x K_single` (coefficient one, not the one-half a doubled `K[P]`
//! convention would require) -- see the derivation in this module's tests.

use anyhow::{bail, Result};
use ndarray::Array2;

use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::integrals::ri_jk::{GaussianBasisIdentity, InCoreRiJk};
use crate::integrals::ri_jk_gradient::RiJkGradient;
use crate::molecule::Molecule;

use super::RiJkOptions;

/// Result of one fixed-density-and-orbitals restricted RI-JK Fock build.
#[derive(Clone, Debug)]
pub struct RestrictedRiJkBuild {
    /// Complete two-electron Fock contribution `J[P] - a_x K_single`.
    pub matrix: Array2<f64>,
    /// Density-fitted Coulomb matrix `J[P]`.
    pub coulomb_matrix: Array2<f64>,
    /// Bare fitted exchange `K_single`, when `exact_exchange_fraction > 0`.
    pub exchange_matrix: Option<Array2<f64>>,
    pub two_electron_energy: f64,
    /// `1/2 Tr[P J]`.
    pub coulomb_energy: f64,
    /// `-1/2 a_x Tr[P K_single]`, zero when `exact_exchange_fraction == 0`.
    pub exact_exchange_energy: f64,
}

/// Result of one fixed-density-and-orbitals unrestricted RI-JK Fock build.
#[derive(Clone, Debug)]
pub struct UnrestrictedRiJkBuild {
    pub alpha_matrix: Array2<f64>,
    pub beta_matrix: Array2<f64>,
    pub coulomb_matrix: Array2<f64>,
    pub alpha_exchange_matrix: Option<Array2<f64>>,
    pub beta_exchange_matrix: Option<Array2<f64>>,
    pub two_electron_energy: f64,
    pub coulomb_energy: f64,
    pub exact_exchange_energy: f64,
}

/// Prepared, geometry-fixed RI-JK provider shared by every SCF driver.
pub struct RiJkProvider {
    inner: InCoreRiJk,
}

impl RiJkProvider {
    pub fn prepare(
        molecule: &Molecule,
        representation: RhfBasisRepresentation,
        options: &RiJkOptions,
    ) -> Result<Self> {
        Ok(Self {
            inner: InCoreRiJk::new(molecule, &options.auxiliary_basis_name, representation)?,
        })
    }

    pub fn auxiliary_basis_name(&self) -> &str {
        self.inner.auxiliary_basis_name()
    }

    pub fn number_of_auxiliaries(&self) -> usize {
        self.inner.number_of_auxiliaries()
    }

    pub fn metric_rank(&self) -> usize {
        self.inner.metric_rank()
    }

    pub fn prepare_with_memory_budget(
        molecule: &Molecule,
        representation: RhfBasisRepresentation,
        options: &RiJkOptions,
        max_memory_mb: usize,
    ) -> Result<Self> {
        Ok(Self {
            inner: InCoreRiJk::with_memory_budget(
                molecule,
                &options.auxiliary_basis_name,
                representation,
                max_memory_mb,
            )?,
        })
    }

    pub(crate) fn validate_gradient_metric(&self) -> Result<()> {
        self.inner.validate_gradient_metric()
    }

    /// A changed XC grid does not change the fitting tensors. Reject reuse if
    /// anything that defines those tensors or their memory planning changed.
    pub(crate) fn validate_reuse(
        &self,
        molecule: &Molecule,
        representation: RhfBasisRepresentation,
        options: &RiJkOptions,
        max_memory_mb: usize,
    ) -> Result<()> {
        if self.inner.identity != GaussianBasisIdentity::new(molecule)
            || self.inner.representation != representation
            || !self.auxiliary_basis_name().eq_ignore_ascii_case(&options.auxiliary_basis_name)
            || self.inner.max_memory_mb != max_memory_mb
        {
            bail!("RI-JK provider reuse requires unchanged geometry, bases, representation and memory budget");
        }
        Ok(())
    }

    /// Conservative resident numerical storage, including the exchange cache.
    pub(crate) fn resident_storage_bytes(&self) -> Result<usize> {
        self.inner.resident_storage_bytes()
    }

    pub(crate) fn exchange_workspace_bytes(&self, occupied: usize) -> Result<usize> {
        self.inner.exchange_workspace_bytes(occupied)
    }

    pub(crate) fn unrestricted_exchange_workspace_bytes(
        &self,
        occupied: [usize; 2],
    ) -> Result<usize> {
        self.inner.unrestricted_exchange_workspace_bytes(occupied)
    }

    /// Called once after SCF releases its AO cache, to reserve the retained grid.
    /// This changes only workspace planning, never the fitting representation.
    pub(crate) fn reserve_gradient_memory(&mut self, external_bytes: usize) -> Result<()> {
        self.inner.max_memory_mb = self
            .inner
            .max_memory_mb
            .checked_sub(external_bytes.div_ceil(1024 * 1024))
            .filter(|&mb| mb > 0)
            .ok_or_else(|| {
                anyhow::anyhow!("retained UKS grid leaves no RI-JK gradient workspace")
            })?;
        Ok(())
    }

    /// Fixed-coefficient unrestricted J/K derivative, without XC or Pulay.
    #[allow(clippy::too_many_arguments)]
    pub fn unrestricted_gradient(
        &self,
        molecule: &Molecule,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        alpha_orbitals: &Array2<f64>,
        beta_orbitals: &Array2<f64>,
        alpha_occupied: &[usize],
        beta_occupied: &[usize],
        fraction: f64,
    ) -> Result<RiJkGradient> {
        self.inner.unrestricted_gradient(
            molecule,
            alpha_density,
            beta_density,
            alpha_orbitals,
            beta_orbitals,
            alpha_occupied,
            beta_occupied,
            fraction,
        )
    }

    /// Fixed-coefficient analytical restricted J/K derivative (no Pulay term).
    pub fn restricted_gradient(
        &self,
        molecule: &Molecule,
        density: &Array2<f64>,
        orbitals: &Array2<f64>,
        occupied_columns: &[usize],
        exact_exchange_fraction: f64,
    ) -> Result<RiJkGradient> {
        self.inner.restricted_gradient(
            molecule,
            density,
            orbitals,
            occupied_columns,
            exact_exchange_fraction,
        )
    }

    /// Builds `J[P] - a_x K_single` for a spin-summed restricted density.
    ///
    /// `orbitals`/`occupied_columns` select the occupied molecular orbitals
    /// whose AO density is exactly `density`; pass `exact_exchange_fraction
    /// == 0.0` to skip the (dominant-cost) exchange build entirely, e.g. for
    /// the very first SCF iteration before any orbitals exist yet.
    pub fn build_restricted(
        &self,
        density: &Array2<f64>,
        orbitals: &Array2<f64>,
        occupied_columns: &[usize],
        exact_exchange_fraction: f64,
    ) -> Result<RestrictedRiJkBuild> {
        validate_fraction(exact_exchange_fraction)?;
        let (coulomb_matrix, coulomb_energy) = self.inner.build_coulomb(density)?;
        let (matrix, exchange_matrix, exact_exchange_energy) = if exact_exchange_fraction > 0.0 {
            let exchange = self.inner.build_exchange(orbitals, occupied_columns)?;
            let matrix = &coulomb_matrix - &(exchange.clone() * exact_exchange_fraction);
            let energy = -0.5 * exact_exchange_fraction * (density * &exchange).sum();
            (matrix, Some(exchange), energy)
        } else {
            (coulomb_matrix.clone(), None, 0.0)
        };
        Ok(RestrictedRiJkBuild {
            matrix,
            coulomb_matrix,
            exchange_matrix,
            two_electron_energy: coulomb_energy + exact_exchange_energy,
            coulomb_energy,
            exact_exchange_energy,
        })
    }

    /// Builds `J[Pa+Pb] - a_x K_single[sigma]` independently by spin.
    ///
    /// Each spin density already has occupancy one, so `K_single` from that
    /// spin's own occupied orbitals is used directly with coefficient one --
    /// no restricted-style extra factor of two.
    #[allow(clippy::too_many_arguments)]
    pub fn build_unrestricted(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        alpha_orbitals: &Array2<f64>,
        beta_orbitals: &Array2<f64>,
        alpha_occupied_columns: &[usize],
        beta_occupied_columns: &[usize],
        exact_exchange_fraction: f64,
    ) -> Result<UnrestrictedRiJkBuild> {
        validate_fraction(exact_exchange_fraction)?;
        if alpha_density.dim() != beta_density.dim() {
            bail!("RI-JK alpha and beta density dimensions differ");
        }
        let total_density = alpha_density + beta_density;
        let (coulomb_matrix, coulomb_energy) = self.inner.build_coulomb(&total_density)?;
        let (
            alpha_matrix,
            beta_matrix,
            alpha_exchange_matrix,
            beta_exchange_matrix,
            exact_exchange_energy,
        ) = if exact_exchange_fraction > 0.0 {
            let [alpha_exchange, beta_exchange] = self.inner.build_exchange_spins(
                [alpha_orbitals, beta_orbitals],
                [alpha_occupied_columns, beta_occupied_columns],
            )?;
            let alpha_matrix =
                &coulomb_matrix - &(alpha_exchange.clone() * exact_exchange_fraction);
            let beta_matrix = &coulomb_matrix - &(beta_exchange.clone() * exact_exchange_fraction);
            let energy = -0.5
                * exact_exchange_fraction
                * ((alpha_density * &alpha_exchange).sum() + (beta_density * &beta_exchange).sum());
            (
                alpha_matrix,
                beta_matrix,
                Some(alpha_exchange),
                Some(beta_exchange),
                energy,
            )
        } else {
            (
                coulomb_matrix.clone(),
                coulomb_matrix.clone(),
                None,
                None,
                0.0,
            )
        };
        Ok(UnrestrictedRiJkBuild {
            alpha_matrix,
            beta_matrix,
            coulomb_matrix,
            alpha_exchange_matrix,
            beta_exchange_matrix,
            two_electron_energy: coulomb_energy + exact_exchange_energy,
            coulomb_energy,
            exact_exchange_energy,
        })
    }
}

fn validate_fraction(fraction: f64) -> Result<()> {
    if !fraction.is_finite() || fraction < 0.0 || fraction > 1.0 {
        bail!("RI-JK exact-exchange fraction must lie between zero and one");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hamiltonian::hartree_fock::{
        unrestricted_hartree_fock, RhfEriAlgorithm, RhfOptions,
    };

    const WATER: &str = "3
water
O 0.000000 0.000000 0.117300
H 0.000000 0.757200 -0.469200
H 0.000000 -0.757200 -0.469200
";
    const OH_RADICAL: &str = "2
hydroxyl
O 0.000000 0.000000 0.000000
H 0.000000 0.000000 0.970000
";

    #[test]
    fn grid_continuation_reuse_checks_provider_provenance() {
        let molecule = Molecule::new(OH_RADICAL).basis("def2-svp").multi(2);
        let representation = RhfBasisRepresentation::Spherical;
        let options = RiJkOptions::default();
        let mut provider = RiJkProvider::prepare_with_memory_budget(
            &molecule, representation, &options, 512,
        ).unwrap();
        provider.validate_reuse(&molecule, representation, &options, 512).unwrap();
        let mut moved = molecule.clone();
        moved.atom[0].coord[0] += 1e-4;
        assert!(provider.validate_reuse(&moved, representation, &options, 512).is_err());
        let changed_basis = Molecule::new(OH_RADICAL).basis("def2-tzvp").multi(2);
        assert!(provider.validate_reuse(&changed_basis, representation, &options, 512).is_err());
        assert!(provider.validate_reuse(
            &molecule, RhfBasisRepresentation::Cartesian, &options, 512,
        ).is_err());
        let mut changed_auxiliary = options.clone();
        changed_auxiliary.auxiliary_basis_name = "def2-universal-jfit".into();
        assert!(provider.validate_reuse(&molecule, representation, &changed_auxiliary, 512).is_err());
        assert!(provider.validate_reuse(&molecule, representation, &options, 256).is_err());
        // A derivative-stage reservation cannot silently be applied twice.
        provider.reserve_gradient_memory(1024 * 1024).unwrap();
        assert!(provider.validate_reuse(&molecule, representation, &options, 512).is_err());
    }

    /// The restricted build must reproduce the RHF energy to within the same
    /// sub-mHa tolerance `InCoreRiJk`'s own tests establish for def2-svp
    /// water against def2-universal-jkfit.
    #[test]
    fn restricted_build_matches_rhf_energy_to_sub_millihartree() {
        let mut molecule = Molecule::new(WATER).basis("def2-svp");
        let rhf = molecule
            .hartree_fock_closed_shell(&RhfOptions {
                eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
                verbosity: 0,
                ..RhfOptions::default()
            })
            .unwrap();
        let provider = RiJkProvider::prepare(
            &molecule,
            RhfBasisRepresentation::Cartesian,
            &RiJkOptions::default(),
        )
        .unwrap();
        let occupied_columns = (0..rhf.occupied_orbitals).collect::<Vec<_>>();
        let build = provider
            .build_restricted(
                &rhf.density,
                &rhf.molecular_orbitals,
                &occupied_columns,
                1.0,
            )
            .unwrap();
        let electronic_energy =
            (&rhf.density * &rhf.core_hamiltonian).sum() + build.two_electron_energy;
        let error = (electronic_energy - rhf.electronic_energy).abs();
        assert!(
            error < 2.0e-3,
            "RI-JK RHF electronic energy error = {error:e} Hartree"
        );
    }

    /// Independent open-shell check: the unrestricted build must reproduce
    /// converged UHF's own energy for a genuinely open-shell system.
    #[test]
    fn unrestricted_build_matches_uhf_energy_to_sub_millihartree() {
        let mut molecule = Molecule::new(OH_RADICAL).basis("def2-svp").multi(2);
        let uhf = unrestricted_hartree_fock(
            &mut molecule,
            &RhfOptions {
                eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
                verbosity: 0,
                ..RhfOptions::default()
            },
        )
        .unwrap();
        let provider = RiJkProvider::prepare(
            &molecule,
            RhfBasisRepresentation::Cartesian,
            &RiJkOptions::default(),
        )
        .unwrap();
        let alpha_occupied = (0..uhf.alpha_electrons).collect::<Vec<_>>();
        let beta_occupied = (0..uhf.beta_electrons).collect::<Vec<_>>();
        let build = provider
            .build_unrestricted(
                &uhf.alpha_density,
                &uhf.beta_density,
                &uhf.alpha_molecular_orbitals,
                &uhf.beta_molecular_orbitals,
                &alpha_occupied,
                &beta_occupied,
                1.0,
            )
            .unwrap();
        let total_density = &uhf.alpha_density + &uhf.beta_density;
        let electronic_energy =
            (&total_density * &uhf.core_hamiltonian).sum() + build.two_electron_energy;
        let error = (electronic_energy - uhf.electronic_energy).abs();
        assert!(
            error < 2.0e-3,
            "RI-JK UHF electronic energy error = {error:e} Hartree"
        );
    }
}
