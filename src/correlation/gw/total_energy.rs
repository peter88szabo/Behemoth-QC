//! The exchange-only reference energy that a correlation energy is added to.
//!
//! An RPA correlation energy is defined relative to an **exchange-only**
//! reference. Adding it to anything else double-counts or omits exchange, and
//! the resulting total energy is wrong by hundreds of millihartree while
//! looking entirely reasonable.
//!
//! ```text
//! E_EXX = sum_i <i|h|i> + E_J[rho] + E_x^exact + E_nn
//! ```
//!
//! # The Kohn-Sham case is the one that matters
//!
//! For a Hartree-Fock reference `E_EXX` is just `E_HF`, and this module is a
//! formality -- which is exactly why it is worth having, because the
//! restricted Hartree-Fock path then reproduces the SCF's own total energy and
//! that is a complete test of the assembly.
//!
//! For a Kohn-Sham reference `E_EXX` is **not** the Kohn-Sham total energy.
//! `E_xc^DFA` has to come out and exact exchange evaluated on the Kohn-Sham
//! orbitals has to go in. The difference is of order
//! `E_xc^DFA - E_x^exact`, which for water/cc-pVDZ at PBE is several hundred
//! millihartree. Writing `E_KS + Ec^RPA` instead is the single most likely way
//! to get an RPA total energy badly and quietly wrong.
//!
//! # How the exchange operator is obtained
//!
//! By difference, from the same Fock builders the SCF uses: a build with unit
//! exact-exchange fraction minus a build with none leaves the exchange
//! operator alone. That is the same trick
//! [`super::vxc_correction`] uses for `Sig_x - v_xc`, and it is the reason no
//! new integral code is needed here.

use anyhow::{ensure, Result};
use ndarray::Array2;

use crate::correlation::dft::{RksResult, UksResult};
use crate::hamiltonian::hartree_fock::{
    build_fock_matrix_with_exact_exchange_fraction,
    build_open_shell_focks_with_exact_exchange_fraction, RhfResult, UhfResult,
};
use crate::molecule_integrals::PackedAoEri;

/// The pieces of an exchange-only reference energy.
///
/// Kept separate rather than summed on construction because the breakdown is
/// what makes a wrong total diagnosable: an `E_x` of the wrong sign or a
/// missing factor of two is obvious in the components and invisible in the sum.
#[derive(Clone, Copy, Debug)]
pub struct ExchangeOnlyReferenceEnergy {
    pub one_electron: f64,
    pub coulomb: f64,
    pub exchange: f64,
    pub nuclear_repulsion: f64,
}

impl ExchangeOnlyReferenceEnergy {
    pub fn total(&self) -> f64 {
        self.one_electron + self.coulomb + self.exchange + self.nuclear_repulsion
    }

    /// The electronic part alone.
    pub fn electronic(&self) -> f64 {
        self.one_electron + self.coulomb + self.exchange
    }
}

fn trace_product(left: &Array2<f64>, right: &Array2<f64>) -> f64 {
    left.iter().zip(right.iter()).map(|(a, b)| a * b).sum()
}

/// `E_EXX` for a closed shell, from a spin-summed density.
///
/// `density` has occupancy two per occupied orbital, so
/// `E_J = (1/2) tr[P J]` and `E_x = (1/2) tr[P (-K/2)] = -(1/4) tr[P K]`.
fn restricted_reference_energy(
    core_hamiltonian: &Array2<f64>,
    density: &Array2<f64>,
    ao_eris: &PackedAoEri,
    nuclear_repulsion: f64,
) -> Result<ExchangeOnlyReferenceEnergy> {
    let aos = density.nrows();
    let zero = Array2::<f64>::zeros((aos, aos));
    // `h + J - a K/2` with no core and a = 1, then again with a = 0.
    let coulomb_and_exchange =
        build_fock_matrix_with_exact_exchange_fraction(&zero, density, ao_eris, 1.0)?;
    let coulomb_only =
        build_fock_matrix_with_exact_exchange_fraction(&zero, density, ao_eris, 0.0)?;
    let exchange_operator = &coulomb_and_exchange - &coulomb_only;

    Ok(ExchangeOnlyReferenceEnergy {
        one_electron: trace_product(density, core_hamiltonian),
        coulomb: 0.5 * trace_product(density, &coulomb_only),
        exchange: 0.5 * trace_product(density, &exchange_operator),
        nuclear_repulsion,
    })
}

/// `E_EXX` for an open shell, from the two spin densities.
///
/// The exchange operator of spin `s` is `-K[P_s]`, built from that spin's
/// density alone and at full strength -- not `-K[P]/2` with the spin-summed
/// density. The two agree for a closed shell, where `P = 2 P_s`, and writing
/// the restricted expression here with a spin density would be wrong by a
/// factor of two.
fn unrestricted_reference_energy(
    core_hamiltonian: &Array2<f64>,
    alpha_density: &Array2<f64>,
    beta_density: &Array2<f64>,
    ao_eris: &PackedAoEri,
    nuclear_repulsion: f64,
) -> Result<ExchangeOnlyReferenceEnergy> {
    let aos = alpha_density.nrows();
    let zero = Array2::<f64>::zeros((aos, aos));
    let (with_exchange_alpha, with_exchange_beta) =
        build_open_shell_focks_with_exact_exchange_fraction(
            &zero,
            alpha_density,
            beta_density,
            ao_eris,
            1.0,
        )?;
    let (coulomb_only, _) = build_open_shell_focks_with_exact_exchange_fraction(
        &zero,
        alpha_density,
        beta_density,
        ao_eris,
        0.0,
    )?;
    let total_density = alpha_density + beta_density;

    let exchange = 0.5
        * (trace_product(alpha_density, &(&with_exchange_alpha - &coulomb_only))
            + trace_product(beta_density, &(&with_exchange_beta - &coulomb_only)));

    Ok(ExchangeOnlyReferenceEnergy {
        one_electron: trace_product(&total_density, core_hamiltonian),
        coulomb: 0.5 * trace_product(&total_density, &coulomb_only),
        exchange,
        nuclear_repulsion,
    })
}

/// `E_EXX` of a restricted Hartree-Fock reference.
///
/// Equal to the SCF's own total energy, which the tests check: it is the
/// cleanest available validation of every factor in this module.
pub fn restricted_hartree_fock_reference_energy(
    result: &RhfResult,
) -> Result<ExchangeOnlyReferenceEnergy> {
    let ao_eris = result
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .ok_or_else(|| {
            anyhow::anyhow!(
                "the exchange-only reference energy needs the packed AO integrals the \
                 conventional SCF retains"
            )
        })?;
    restricted_reference_energy(
        &result.core_hamiltonian,
        &result.density,
        ao_eris,
        result.nuclear_repulsion_energy,
    )
}

/// `E_EXX` of a restricted Kohn-Sham reference.
///
/// **Not** the Kohn-Sham total energy: the semilocal exchange-correlation
/// energy is absent and exact exchange on the Kohn-Sham orbitals is present.
pub fn restricted_kohn_sham_reference_energy(
    result: &RksResult,
) -> Result<ExchangeOnlyReferenceEnergy> {
    let ao_eris = result
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .ok_or_else(|| {
            anyhow::anyhow!(
                "the exchange-only reference energy needs the packed AO integrals the \
                 conventional SCF retains"
            )
        })?;
    restricted_reference_energy(
        &result.core_hamiltonian,
        &result.density,
        ao_eris,
        result.nuclear_repulsion_energy,
    )
}

/// `E_EXX` of an unrestricted Hartree-Fock reference.
pub fn unrestricted_hartree_fock_reference_energy(
    result: &UhfResult,
    ao_eris: &PackedAoEri,
) -> Result<ExchangeOnlyReferenceEnergy> {
    unrestricted_reference_energy(
        &result.core_hamiltonian,
        &result.alpha_density,
        &result.beta_density,
        ao_eris,
        result.nuclear_repulsion_energy,
    )
}

/// `E_EXX` of an unrestricted Kohn-Sham reference.
pub fn unrestricted_kohn_sham_reference_energy(
    result: &UksResult,
) -> Result<ExchangeOnlyReferenceEnergy> {
    let ao_eris = result
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .ok_or_else(|| {
            anyhow::anyhow!(
                "the exchange-only reference energy needs the packed AO integrals the \
                 conventional SCF retains"
            )
        })?;
    unrestricted_reference_energy(
        &result.core_hamiltonian,
        &result.alpha_density,
        &result.beta_density,
        ao_eris,
        result.nuclear_repulsion_energy,
    )
}

/// Which expression produced the correlation energy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirectRpaRoute {
    /// `(sum Om - tr A) / 2` over the explicitly diagonalised spectrum.
    Plasmon,
    /// Direct RPA uses the imaginary-axis trace logarithm. phRPAx uses
    /// explicit integration over the coupling strength at fixed orbital gaps.
    AdiabaticConnection,
}

impl DirectRpaRoute {
    pub fn name(&self) -> &'static str {
        match self {
            DirectRpaRoute::Plasmon => "plasmon formula",
            DirectRpaRoute::AdiabaticConnection => "adiabatic connection (ACFD)",
        }
    }
}

/// A direct RPA or particle-hole RPAx energy and its component terms.
#[derive(Clone, Debug)]
pub struct DirectRpaTotalEnergy {
    pub reference: ExchangeOnlyReferenceEnergy,
    pub correlation: f64,
    pub route: DirectRpaRoute,
    /// The SCF's own total energy, carried for reporting.
    ///
    /// For a Hartree-Fock reference it equals `reference.total()`; for a
    /// Kohn-Sham one it does not, and printing both is the clearest way to
    /// show that the substitution of exact exchange actually happened.
    pub self_consistent_field: f64,
    /// Where the time went, reported by default.
    pub timings: super::drpa::DirectRpaTimings,
    /// The spin-adapted manifolds RPAx summed, empty for direct RPA.
    ///
    /// Carried so the report can show which half of an RPAx energy came from
    /// a stable manifold; see [`super::drpa::RpaxChannel`].
    pub channels: Vec<super::drpa::RpaxChannel>,
}

impl DirectRpaTotalEnergy {
    /// Raw reference plus trace in Eh. This retains backward compatibility
    /// for diagnostic comparisons. Use `Self::checked_total` for chemistry.
    pub fn total(&self) -> f64 {
        self.reference.total() + self.correlation
    }

    /// Physical total in Eh, or a failure before any downstream consumer
    /// can use a diagnostic continuation. A restricted triplet multiplied
    /// by an identically zero Coulomb contraction is reported separately.
    pub fn checked_total(&self) -> Result<f64> {
        for channel in &self.channels {
            ensure!(
                channel.is_stable() || (!channel.contributes && channel.correlation == 0.0),
                "phRPAx {} response is unstable or singular. No physical total energy is available.",
                channel.name
            );
        }
        let energy = self.total();
        ensure!(energy.is_finite(), "non-finite RPA total energy");
        Ok(energy)
    }

    /// Every manifold with a nonpositive curvature, squared frequency
    /// or TDA energy. This includes the zero-weight triplet in Coulomb ACFD.
    pub fn unstable_channels(&self) -> Vec<&super::drpa::RpaxChannel> {
        self.channels
            .iter()
            .filter(|channel| !channel.is_stable())
            .collect()
    }

    /// How far the exchange-only reference sits from the SCF energy.
    ///
    /// Zero for Hartree-Fock. For Kohn-Sham it is
    /// `E_x^exact - E_xc^DFA`, and it is the quantity a reader should check is
    /// not being ignored.
    pub fn exchange_substitution(&self) -> f64 {
        self.reference.total() - self.self_consistent_field
    }
}

/// Validates that a reference energy is self-consistent with its SCF.
///
/// Only meaningful for Hartree-Fock, where the two must agree.
pub fn check_hartree_fock_consistency(
    reference: &ExchangeOnlyReferenceEnergy,
    scf_total_energy: f64,
    tolerance: f64,
) -> Result<()> {
    ensure!(
        (reference.total() - scf_total_energy).abs() < tolerance,
        "the exchange-only reference energy is {:.12} Eh but the Hartree-Fock SCF reports \
         {scf_total_energy:.12} Eh; for a Hartree-Fock reference these are the same quantity, \
         so the assembly is wrong",
        reference.total()
    );
    Ok(())
}
