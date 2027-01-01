//! Memory-aware AO electron-repulsion storage for ROHF and UHF.
//!
//! Small calculations retain the symmetry-packed AO integrals because repeated
//! Fock contractions are inexpensive. When that representation exceeds the
//! configured memory budget, the same drivers retain only a prepared integral
//! engine and rebuild screened shell quartets during each Fock construction.
//! Spherical calculations keep their wavefunction in the pure basis while the
//! established Cartesian recurrence remains the direct integral kernel.

use anyhow::{bail, Context, Result};
use ndarray::Array2;

use crate::correlation::rijk::RiJkProvider;
use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::molecule::Molecule;
use crate::molecule_integrals::{PackedAoEri, PreparedMolecularOsIntegrals};
use crate::numeric::memory::{packed_eri_bytes, MemoryBudget};

use super::super::options::{HartreeFockTwoElectronMode, RhfEriAlgorithm, RhfOptions};
use super::incremental_fock::IncrementalFock;
use super::open_shell_fock::build_open_shell_focks;

/// AO integral representation retained by an open-shell SCF calculation.
pub(super) enum OpenShellEriStorage {
    /// Symmetry-packed integrals in the selected wavefunction AO basis.
    Packed(PackedAoEri),
    /// Prepared Cartesian shell data used for direct Fock construction, with
    /// the incremental-build state (see `incremental_fock`).
    Direct(PreparedMolecularOsIntegrals, IncrementalFock),
    /// RI-JK: density-fitted Coulomb and same-spin exchange from one shared
    /// auxiliary basis.
    Rijk(RiJkProvider),
}

/// Occupied orbitals for one spin whose Roothaan density exactly equals the
/// density passed to [`OpenShellEriStorage::build_focks`], required by the
/// RI-JK exchange build. `None` on the very first UHF Fock build, before any
/// orbitals exist yet -- see that method's documentation.
pub(super) struct UhfOrbitalsForExchange<'a> {
    pub alpha: &'a Array2<f64>,
    pub beta: &'a Array2<f64>,
    pub alpha_electrons: usize,
    pub beta_electrons: usize,
}

impl OpenShellEriStorage {
    /// Selects packed or direct storage from the requested memory budget.
    pub(super) fn prepare(
        molecule: &mut Molecule,
        options: &RhfOptions,
        spherical_basis: Option<&MolecularSphericalBasis>,
        number_of_wavefunction_aos: usize,
    ) -> Result<Self> {
        if let HartreeFockTwoElectronMode::Rijk(provider_options) = &options.two_electron_mode {
            return Ok(Self::Rijk(RiJkProvider::prepare(
                molecule,
                options.basis_representation,
                provider_options,
            )?));
        }
        let packed_bytes = packed_eri_bytes(number_of_wavefunction_aos)
            .ok_or_else(|| anyhow::anyhow!("open-shell packed ERI storage size overflow"))?;
        let memory = MemoryBudget::from_megabytes(options.max_memory_mb)?;
        let direct_supported = matches!(
            options.eri_algorithm,
            RhfEriAlgorithm::ObaraSaika | RhfEriAlgorithm::HybridObaraSaika
        ) && !options.retain_ao_eri_tensor;
        let use_direct = options.use_integral_direct_fock
            || (packed_bytes > memory.max_bytes() && direct_supported);

        if use_direct && !direct_supported {
            bail!(
                "open-shell integral-direct Fock requires Obara-Saika or hybrid Obara-Saika ERIs without a retained AO tensor"
            );
        }
        if packed_bytes > memory.max_bytes() && !use_direct {
            bail!(
                "open-shell packed ERIs require {} MiB but max_memory_mb is {}; select Obara-Saika direct Fock or increase the memory budget",
                packed_bytes.div_ceil(1024 * 1024),
                options.max_memory_mb
            );
        }

        if use_direct {
            let prepared = match options.eri_algorithm {
                RhfEriAlgorithm::ObaraSaika => molecule.prepare_obara_saika_integrals(
                    options.eri_screening_tolerance,
                    options.eri_shell_screening,
                ),
                RhfEriAlgorithm::HybridObaraSaika => molecule.prepare_hybrid_obara_saika_integrals(
                    options.eri_screening_tolerance,
                    options.eri_shell_screening,
                ),
                RhfEriAlgorithm::McMurchieDavidson => unreachable!("direct support was checked"),
            };
            return Ok(Self::Direct(prepared, IncrementalFock::new()));
        }

        let packed = match options.eri_algorithm {
            RhfEriAlgorithm::McMurchieDavidson if spherical_basis.is_some() => molecule
                .prepare_hybrid_obara_saika_integrals(
                    options.eri_screening_tolerance,
                    options.eri_shell_screening,
                )
                .build_packed_eri_spherical(),
            RhfEriAlgorithm::McMurchieDavidson => molecule.build_packed_eri(),
            RhfEriAlgorithm::ObaraSaika => {
                let mut engine = molecule.prepare_obara_saika_integrals(
                    options.eri_screening_tolerance,
                    options.eri_shell_screening,
                );
                if spherical_basis.is_some() {
                    engine.build_packed_eri_spherical()
                } else {
                    engine.build_packed_eri()
                }
            }
            RhfEriAlgorithm::HybridObaraSaika => {
                let mut engine = molecule.prepare_hybrid_obara_saika_integrals(
                    options.eri_screening_tolerance,
                    options.eri_shell_screening,
                );
                if spherical_basis.is_some() {
                    engine.build_packed_eri_spherical()
                } else {
                    engine.build_packed_eri()
                }
            }
        };
        Ok(Self::Packed(packed))
    }

    /// Builds both spin Focks in the selected wavefunction AO representation.
    ///
    /// `orbitals` is required by the RI-JK exchange build and must be `None`
    /// unless its Roothaan density exactly equals `alpha_density`/
    /// `beta_density` (see [`UhfOrbitalsForExchange`]); every storage mode
    /// besides `Rijk` ignores it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn build_focks(
        &mut self,
        _molecule: &Molecule,
        core_hamiltonian: &Array2<f64>,
        _cartesian_core_hamiltonian: &Array2<f64>,
        spherical_basis: Option<&MolecularSphericalBasis>,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        orbitals: Option<UhfOrbitalsForExchange<'_>>,
    ) -> Result<(Array2<f64>, Array2<f64>)> {
        match self {
            Self::Packed(eris) => {
                build_open_shell_focks(core_hamiltonian, alpha_density, beta_density, eris)
            }
            Self::Direct(engine, incremental) => {
                // Only the two-electron parts are built on the Cartesian
                // shells, from the (difference) densities; the core
                // Hamiltonian, which carries any field or embedding term, is
                // added afterwards.
                let g = incremental.build(&[alpha_density, beta_density], |densities| {
                    let (alpha, beta) = match spherical_basis {
                        Some(basis) => (
                            basis.back_transform_density(&densities[0])?,
                            basis.back_transform_density(&densities[1])?,
                        ),
                        None => (densities[0].clone(), densities[1].clone()),
                    };
                    let zero = Array2::<f64>::zeros(alpha.dim());
                    let (alpha_g, beta_g) = engine
                        .build_direct_open_shell_focks(&zero, &alpha, &beta)
                        .context("failed to build direct open-shell two-electron matrices")?;
                    Ok(match spherical_basis {
                        Some(basis) => vec![
                            basis.transform_operator(&alpha_g)?,
                            basis.transform_operator(&beta_g)?,
                        ],
                        None => vec![alpha_g, beta_g],
                    })
                })?;
                Ok((core_hamiltonian + &g[0], core_hamiltonian + &g[1]))
            }
            Self::Rijk(provider) => {
                let build = match orbitals {
                    Some(orbitals) => {
                        let alpha_columns = (0..orbitals.alpha_electrons).collect::<Vec<_>>();
                        let beta_columns = (0..orbitals.beta_electrons).collect::<Vec<_>>();
                        provider.build_unrestricted(
                            alpha_density,
                            beta_density,
                            orbitals.alpha,
                            orbitals.beta,
                            &alpha_columns,
                            &beta_columns,
                            1.0,
                        )?
                    }
                    None => provider.build_unrestricted(
                        alpha_density,
                        beta_density,
                        alpha_density,
                        beta_density,
                        &[],
                        &[],
                        0.0,
                    )?,
                };
                Ok((
                    core_hamiltonian + &build.alpha_matrix,
                    core_hamiltonian + &build.beta_matrix,
                ))
            }
        }
    }

    /// True when screened shell quartets are rebuilt for each Fock matrix.
    pub(super) const fn is_direct(&self) -> bool {
        matches!(self, Self::Direct(..))
    }

    /// True when the last direct Focks came from a density difference.
    pub(super) const fn last_build_was_incremental(&self) -> bool {
        match self {
            Self::Direct(_, incremental) => incremental.last_was_incremental(),
            Self::Packed(_) | Self::Rijk(_) => false,
        }
    }

    /// Makes the next direct build a complete one.
    pub(super) fn force_full_rebuild(&mut self) {
        if let Self::Direct(_, incremental) = self {
            incremental.force_full_rebuild();
        }
    }

    /// Complete and incremental direct build counts, when direct.
    pub(super) fn direct_build_counts(&self) -> Option<&IncrementalFock> {
        match self {
            Self::Direct(_, incremental) => Some(incremental),
            Self::Packed(_) | Self::Rijk(_) => None,
        }
    }

    /// Returns retained packed integrals when that storage mode is active.
    pub(super) fn packed(&self) -> Option<&PackedAoEri> {
        match self {
            Self::Packed(eris) => Some(eris),
            Self::Direct(..) | Self::Rijk(_) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_memory_budget_selects_direct_open_shell_storage() {
        let mut molecule = Molecule::new(
            "2
OH doublet
O 0.0 0.0 0.0
H 0.0 0.0 0.9697
",
        )
        .charge(0)
        .multi(2)
        .basis("sto-3g");
        let options = RhfOptions {
            max_memory_mb: 1,
            eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
            ..RhfOptions::default()
        };
        let storage = OpenShellEriStorage::prepare(&mut molecule, &options, None, 100).unwrap();
        assert!(storage.is_direct());
    }
}
