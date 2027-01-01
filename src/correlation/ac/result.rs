//! The record of a multireference AC calculation, with per-stage timings.

use std::collections::BTreeMap;

use super::acn::AcnResult;

/// Wall-clock seconds per stage (printed by default).
#[derive(Clone, Copy, Debug, Default)]
pub struct AcTimings {
    /// Reading the CASSCF record, `F^I`/`F^A`, the cumulant.
    pub reference: f64,
    /// AO -> natural-orbital three-index factors.
    pub factor_transform: f64,
    /// The block-diagonal alpha = 0 problem.
    pub zero_coupling: f64,
    /// `K_+-[H]` from the factors, and `K^(1) = K - K^(0)`.
    pub kernels: f64,
    /// Analytic AC0.
    pub ac0: f64,
    /// The ACn frequency recursion.
    pub acn: f64,
    /// ffAC0: the pp class-IIIa replacement.
    pub ffac0: f64,
    pub total: f64,
}

impl AcTimings {
    fn percentage(&self, value: f64) -> f64 {
        if self.total > 0.0 {
            100.0 * value / self.total
        } else {
            0.0
        }
    }

    pub fn report(&self) {
        println!();
        println!("  Adiabatic-connection timing breakdown");
        for (label, value) in [
            ("Reference (RDMs, Fock pieces)", self.reference),
            ("Three-index factor transform", self.factor_transform),
            ("Zero-coupling (alpha = 0) blocks", self.zero_coupling),
            ("ERPA kernels K(1)", self.kernels),
            ("AC0", self.ac0),
            ("ACn frequency recursion", self.acn),
            ("ffAC0 pp class-IIIa replacement", self.ffac0),
        ] {
            if value > 0.0 {
                println!(
                    "    {label:<34} {value:>9.3} s  ({:>5.1}%)",
                    self.percentage(value)
                );
            }
        }
        println!("    {:<34} {:>9.3} s", "Total", self.total);
    }
}

/// Truncation diagnostic for one series. Increments and remainders are
/// in Hartree. The ACn and AC1n variants have distinct order weights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AcnStatus {
    /// Fewer than four orders cannot compare two pairs of coefficients.
    Insufficient { order: usize, last_increment: f64 },
    /// The two latest increments and decay estimate meet the tolerance.
    Converged { order: usize, last_increment: f64 },
    /// A finite partial sum without sufficient decay. None indicates that
    /// the geometric remainder cannot be estimated from the available terms.
    Unconverged {
        order: usize,
        last_increment: f64,
        tail_estimate: Option<f64>,
    },
    /// Growth or persistently large terms. This is a finite-order warning,
    /// not a mathematical statement about the radius of convergence.
    Diverging { order: usize, growth: f64 },
}

impl AcnStatus {
    /// Only a converged series can contribute a total or an excitation.
    pub fn usable(&self) -> bool {
        matches!(self, Self::Converged { order, last_increment } if *order >= 4 && last_increment.is_finite())
    }
}

/// ffAC0 = phAC0 - E_ph(IIIa) + E_pp(IIIa) (correlation energies).
#[derive(Debug, Clone, Copy)]
pub struct FfAc0Energies {
    pub correlation: f64,
    /// The (vo)(aa) phAC0 term that is removed.
    pub ph_iiia: f64,
    /// Its particle-particle dual that replaces it.
    pub pp_iiia: f64,
    /// Smallest pp denominator `|omega_- - omega_+|` of the replacement (Eh).
    pub smallest_denominator: f64,
}

/// A finished AC calculation.
#[derive(Debug, Clone)]
pub struct AcResult {
    /// CASSCF/CASCI energy of the reference state (with nuclei).
    pub reference_energy: f64,
    /// `E_AC0` (correlation only), if computed.
    pub ac0: Option<f64>,
    /// `E_AC0` split by (sector, sector), labels as in [`super::pair_space::Sector::label`].
    pub ac0_sectors: BTreeMap<(String, String), f64>,
    /// ACn / AC1n per order, if computed.
    pub acn: Option<AcnResult>,
    /// Status for the coupling-integrated sum, weights 1/(k+1).
    pub acn_status: Option<AcnStatus>,
    /// Status for the half-weight sum, weights 1/2.
    pub ac1n_status: Option<AcnStatus>,
    /// ffAC0, if requested.
    pub ffac0: Option<FfAc0Energies>,
    /// Active-active α = 0 modes excluded by the spectrum and norm checks.
    /// Small positive frequencies can occur for any reference state.
    pub discarded_active_modes: super::active_response::DiscardedModes,
    /// Retained and dropped response pairs.
    pub pairs: usize,
    pub dropped_pairs: usize,
    /// Number of three-index factors.
    pub factor_rank: usize,
    pub timings: AcTimings,
}

impl AcResult {
    /// `E_CASSCF + E_AC0`.
    pub fn total_ac0(&self) -> Option<f64> {
        self.ac0.map(|e| self.reference_energy + e)
    }
    /// `E_CASSCF + E_ffAC0`.
    pub fn total_ffac0(&self) -> Option<f64> {
        self.ffac0.map(|e| self.reference_energy + e.correlation)
    }
    /// Return the total only when the status covers exactly the computed
    /// order and adding the reference energy gives a finite value.
    fn checked_total(&self, status: Option<AcnStatus>, sums: &[f64]) -> Option<f64> {
        match status? {
            s @ AcnStatus::Converged { order, .. } if s.usable() && order == sums.len() => {
                let total = self.reference_energy + sums.last()?;
                total.is_finite().then_some(total)
            }
            _ => None,
        }
    }

    /// `E_CASSCF + E_ACn` for a converged ACn series only.
    pub fn total_acn(&self) -> Option<f64> {
        self.checked_total(self.acn_status, &self.acn.as_ref()?.acn)
    }

    /// `E_CASSCF + E_AC1n` for a converged AC1n series only.
    pub fn total_ac1n(&self) -> Option<f64> {
        self.checked_total(self.ac1n_status, &self.acn.as_ref()?.ac1n)
    }
}
