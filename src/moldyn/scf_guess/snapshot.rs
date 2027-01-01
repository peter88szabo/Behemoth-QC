//! What one converged step contributes to the history.

use ndarray::Array2;

/// Which matrix the history extrapolates.
///
/// See the module documentation for why the choice is not merely a matter of
/// taste: `P` and `F` are gauge-free and may be combined directly, occupied
/// orbitals are not.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GuessTarget {
    /// The AO density matrix, as FHI-aims extrapolates it.
    ///
    /// The cheapest option, the one needing nothing from the SCF beyond what
    /// it already reports, and the default: it gave the best measured energy
    /// conservation of the three, and unlike the others it keeps improving as
    /// the window grows. The prediction is not idempotent; the first SCF
    /// iteration repairs that.
    #[default]
    Density,
    /// The Fock matrix, as Pulay and Fogarasi recommend.
    ///
    /// Diagonalised in the current basis to give the starting density, which
    /// is therefore idempotent and has exactly the right electron count --
    /// neither of which a directly extrapolated density can promise.
    Fock,
    /// Occupied molecular orbitals, projected and re-orthonormalised as CP2K
    /// does.
    ///
    /// The only target that accounts for the basis moving with the atoms.
    /// That advantage did not show up in measurement, though, and this target
    /// gets *worse* with a longer window where the density target keeps
    /// improving: +2.5, +21.5, +27.0 nHa/step at 4, 6 and 8 steps. Each
    /// stored set is projected onto the newest one, and the further back a
    /// set is the less of it survives that projection, so distant history
    /// contributes noise rather than signal. Prefer it when the basis moves
    /// enough to matter -- heavy atoms, large timesteps -- and keep the
    /// window short when you do.
    Orbitals,
    /// Occupied molecular orbitals, gauge-fixed by an orthogonal **rotation**
    /// rather than a projection.
    ///
    /// Identical to [`Self::Orbitals`] except in how historical sets are put
    /// into a common gauge: this solves the orthogonal Procrustes problem for
    /// the rotation best matching each stored set to the newest, where
    /// [`Self::Orbitals`] projects onto the newest occupied space. A rotation
    /// preserves the span and the norm; a projection attenuates whatever lies
    /// outside, and attenuates it more the further back the step. The
    /// alignment is the one Steneteg *et al.* use for wavefunction XL-BOMD;
    /// see [`crate::moldyn::scf_guess`] and the `aligned` module for why it
    /// might matter.
    AlignedOrbitals,
}

impl GuessTarget {
    /// A noun phrase naming what this target stores, for messages.
    pub fn name(self) -> &'static str {
        match self {
            Self::Density => "density matrix",
            Self::Fock => "Fock matrix",
            Self::Orbitals => "occupied orbitals",
            Self::AlignedOrbitals => "occupied orbitals (rotation-aligned)",
        }
    }

    /// The canonical spelling accepted in input.
    pub fn keyword(self) -> &'static str {
        match self {
            Self::Density => "density",
            Self::Fock => "fock",
            Self::Orbitals => "orbitals",
            Self::AlignedOrbitals => "aligned",
        }
    }

    /// Parses the target half of a `target:scheme` specification.
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "density" | "p" => Some(Self::Density),
            "fock" | "f" => Some(Self::Fock),
            "orbitals" | "mo" | "mos" | "wf" => Some(Self::Orbitals),
            "aligned" | "aligned-orbitals" | "orbitals-aligned" | "procrustes" => {
                Some(Self::AlignedOrbitals)
            }
            _ => None,
        }
    }
}

/// One spin channel's matrices from a converged step.
///
/// A restricted calculation has one channel carrying the total density; an
/// unrestricted one has two, alpha then beta, each carrying that spin's own
/// matrices. The channels are extrapolated independently, with the *same*
/// coefficients: those depend on time and geometry, which both spins share,
/// never on spin.
#[derive(Clone, Debug, Default)]
pub struct ChannelMatrices {
    pub density: Option<Array2<f64>>,
    pub fock: Option<Array2<f64>>,
    /// Occupied molecular orbitals, `n_basis` by this channel's occupied count.
    pub occupied_orbitals: Option<Array2<f64>>,
}

impl ChannelMatrices {
    pub(super) fn matrix(&self, target: GuessTarget) -> Option<&Array2<f64>> {
        match target {
            GuessTarget::Density => self.density.as_ref(),
            GuessTarget::Fock => self.fock.as_ref(),
            GuessTarget::Orbitals | GuessTarget::AlignedOrbitals => {
                self.occupied_orbitals.as_ref()
            }
        }
    }

    fn retain_for(&mut self, target: GuessTarget) {
        if target != GuessTarget::Density {
            self.density = None;
        }
        if target != GuessTarget::Fock {
            self.fock = None;
        }
        if !matches!(target, GuessTarget::Orbitals | GuessTarget::AlignedOrbitals) {
            self.occupied_orbitals = None;
        }
    }

    fn dimension(&self) -> Option<usize> {
        self.density
            .as_ref()
            .or(self.fock.as_ref())
            .or(self.occupied_orbitals.as_ref())
            .map(|matrix| matrix.nrows())
    }
}

/// One converged step's contribution to the history.
///
/// Built by the caller from whatever its SCF reported; the history keeps only
/// the pieces its target and scheme actually need, so a trajectory does not
/// carry three matrices per channel when it uses one.
#[derive(Clone, Debug, Default)]
pub struct Snapshot {
    /// One entry for a restricted calculation, two (alpha, beta) for an
    /// unrestricted one.
    pub channels: Vec<ChannelMatrices>,
    /// The AO overlap at this geometry, shared by both spins.
    ///
    /// Needed to project orbitals onto a later step, and by
    /// [`super::Scheme::Geometric`], which reads the geometry out of it.
    pub overlap: Option<Array2<f64>>,
}

impl Snapshot {
    /// A closed-shell step: one channel holding the total density.
    pub fn restricted(channel: ChannelMatrices, overlap: Option<Array2<f64>>) -> Self {
        Self { channels: vec![channel], overlap }
    }

    /// An open-shell step: alpha and beta channels, extrapolated separately.
    pub fn unrestricted(
        alpha: ChannelMatrices,
        beta: ChannelMatrices,
        overlap: Option<Array2<f64>>,
    ) -> Self {
        Self { channels: vec![alpha, beta], overlap }
    }

    pub(super) fn channel(&self, index: usize) -> Option<&ChannelMatrices> {
        self.channels.get(index)
    }

    /// Drops everything the given target and scheme will never read, so a
    /// long trajectory does not hold matrices nothing consumes.
    pub(super) fn retain_for(&mut self, target: GuessTarget, needs_overlap: bool) {
        for channel in &mut self.channels {
            channel.retain_for(target);
        }
        // Orbitals need their own overlap to be projected onto a later step,
        // whatever the scheme.
        if !needs_overlap && !matches!(target, GuessTarget::Orbitals | GuessTarget::AlignedOrbitals)
        {
            self.overlap = None;
        }
    }

    /// The shape that identifies the calculation, for detecting a change of
    /// basis or of spin treatment. Either invalidates the whole history.
    pub(super) fn shape(&self) -> Option<(usize, usize)> {
        let dimension = self
            .channels
            .first()
            .and_then(ChannelMatrices::dimension)
            .or_else(|| self.overlap.as_ref().map(|s| s.nrows()))?;
        Some((self.channels.len(), dimension))
    }
}
