use ndarray::Array2;

use super::pccd_timings::PccdTimings;

/// A converged Stage 1 pCCD calculation on frozen reference orbitals.
///
/// # Size consistency depends on [`Self::orbital_optimised`]
///
/// The exponential pair ansatz is size *extensive*, but pCCD is size
/// *consistent* only once the orbitals are optimised for it (Boguslawski
/// 2014a/2014b; PyBEST `doc/user_pccd.rst`). On frozen Hartree-Fock orbitals
/// the energy below is a well-defined, reproducible correlation energy for
/// those orbitals -- the quantity QuAcK's `pCCD.f90` reports before its
/// orbital-optimisation loop -- but it is not the pCCD model energy.
///
/// [`Self::orbital_optimised`] records which of the two this is, and the
/// printed summary states it, because a converged-looking correlation energy
/// that silently is not the method is exactly the failure mode worth refusing
/// to produce quietly.
#[derive(Clone, Debug)]
pub struct PccdResult {
    /// Nuclear repulsion plus the closed-shell determinant energy **of the
    /// orbitals the amplitudes sit on**, in Hartree.
    ///
    /// `reference_energy + correlation_energy == total_energy` always. For a
    /// run without orbital optimisation these orbitals are the SCF ones and
    /// this equals [`Self::scf_energy`]; once they are rotated the two differ,
    /// and it is this one that the correlation energy is defined relative to.
    pub reference_energy: f64,

    /// Total energy of the SCF reference the calculation started from, in
    /// Hartree. Unchanged by orbital optimisation, so
    /// `total_energy - scf_energy` is the whole improvement over the reference.
    pub scf_energy: f64,
    /// pCCD correlation energy `sum_ia (ii|aa) t(i,a)`, in Hartree.
    pub correlation_energy: f64,
    /// Reference plus correlation energy, in Hartree.
    pub total_energy: f64,

    /// Converged pair amplitudes, `(active_occupied, active_virtual)`.
    pub amplitudes: Array2<f64>,

    /// Lambda multipliers `lambda(i,a)` at the final orbitals, same shape as
    /// the amplitudes; with them the response occupations are
    /// `n_i = 2(1 - sum_a lambda(i,a) t(i,a))` and `n_a = 2 sum_i lambda(i,a) t(i,a)`.
    pub multipliers: Array2<f64>,

    /// The orbitals the amplitudes sit on. Identical to the reference orbitals
    /// unless [`Self::orbital_optimised`] is true.
    pub orbitals: Array2<f64>,

    /// True when the amplitude residual met the requested threshold.
    pub converged: bool,
    /// Amplitude iterations actually performed.
    pub iterations: usize,
    /// Largest absolute residual at exit, in Hartree.
    pub residual_norm: f64,

    /// True when the orbitals were optimised for pCCD, which is what makes
    /// the energy size consistent.
    pub orbital_optimised: bool,

    /// Orbital-optimisation macro-iterations performed; zero when the orbitals
    /// were not optimised.
    pub orbital_iterations: usize,

    /// Largest orbital-gradient element at exit; `NaN` when not optimised.
    pub orbital_gradient_norm: f64,

    /// Auxiliary basis the integrals were fitted in, or `None` for exact
    /// four-centre integrals. A fitted correlation energy is not
    /// interpretable without it, so it travels with the number.
    pub auxiliary_basis: Option<String>,

    /// Active occupied and virtual orbital counts used.
    pub active_occupied: usize,
    pub active_virtual: usize,
    /// Orbitals excluded from the correlation treatment.
    pub frozen_occupied: usize,
    pub frozen_virtual: usize,

    pub timings: PccdTimings,
}
