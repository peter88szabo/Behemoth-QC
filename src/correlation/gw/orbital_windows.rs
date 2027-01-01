//! The two orbital windows a GW calculation truncates independently.
//!
//! # Why two and not one
//!
//! A single window, which is what QuAcK uses and what Behemoth used until
//! now, forces one decision to serve two unrelated purposes:
//!
//! | space | what it sizes | cost of truncating it |
//! |---|---|---|
//! | `G` | the `q` sum in `Sig_c`, and which orbitals receive a quasiparticle energy | direct: a truncated orbital simply has no `e_QP` |
//! | `W` | the particle-hole space `nS` that builds `chi_0`, `A`, `B` and the BSE kernel | small: `W` is a smooth integrated quantity that high virtuals barely screen |
//!
//! Sharing them means that shrinking the screening -- the cheap, nearly free
//! approximation -- also throws away quasiparticle energies nobody wanted to
//! lose. MolGW separates them (`ncoreg`/`nvirtualg` against
//! `ncorew`/`nvirtualw`, the latter also governing TD-DFT and BSE), and this
//! type is that separation.
//!
//! # What each one costs in memory
//!
//! With `n_G` active orbitals in `G` and `nS_W` particle-hole pairs in `W`:
//!
//! ```text
//! rho(p,q,m)      n_G^2 * nS_W        quadratic in G, linear in W
//! A, B, X+Y       nS_W^2              quadratic in W, independent of G
//! ```
//!
//! So truncating `W` is the lever with the better ratio of saving to error,
//! which is exactly why it deserves its own knob.
//!
//! # The present behaviour is still the default
//!
//! [`GwOrbitalWindows::shared`] gives both spaces the same window, which is
//! what every existing caller gets and what every validated number in the
//! test suite was produced with. The split is opt-in.

use anyhow::{ensure, Result};

use super::orbital_window::OrbitalWindow;

/// The `G` and `W` windows of one spin channel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GwOrbitalWindows {
    green: OrbitalWindow,
    screening: OrbitalWindow,
}

impl GwOrbitalWindows {
    /// One window for both spaces: the behaviour before the split existed.
    pub fn shared(window: OrbitalWindow) -> Self {
        Self {
            green: window.clone(),
            screening: window,
        }
    }

    /// Independent windows for the Green's function and the screening.
    ///
    /// The two must describe the *same* reference -- same total orbital
    /// count, same occupied count -- because they are two truncations of one
    /// set of orbitals, not two different calculations. Only what each keeps
    /// may differ.
    pub fn new(green: OrbitalWindow, screening: OrbitalWindow) -> Result<Self> {
        ensure!(
            green.total_orbitals() == screening.total_orbitals(),
            "the G window spans {} orbitals and the W window {}; both truncate the same \
             reference and must agree on its size",
            green.total_orbitals(),
            screening.total_orbitals()
        );
        ensure!(
            green.occupied_orbitals() == screening.occupied_orbitals(),
            "the G window has {} occupied orbitals and the W window {}; both truncate the \
             same reference and must agree on its electron count",
            green.occupied_orbitals(),
            screening.occupied_orbitals()
        );
        Ok(Self { green, screening })
    }

    /// The window sizing `Sig_c` and the quasiparticle energies.
    pub fn green(&self) -> &OrbitalWindow {
        &self.green
    }

    /// The window sizing `chi_0`, `W`, and a later BSE kernel.
    pub fn screening(&self) -> &OrbitalWindow {
        &self.screening
    }

    /// True when neither space is truncated relative to the other.
    ///
    /// Drivers report the split only when there is one, so that an ordinary
    /// calculation's output is unchanged.
    pub fn is_shared(&self) -> bool {
        self.green == self.screening
    }
}

impl From<OrbitalWindow> for GwOrbitalWindows {
    fn from(window: OrbitalWindow) -> Self {
        Self::shared(window)
    }
}
