//! Ground-state electronic dipole response of a molecule at fixed nuclei.
//!
//! Use the *reducible* charge response at physical coupling. The dielectric
//! used to construct W is a different object. For real BSE eigenvectors in
//! the length gauge, the two frequency signs of each pole give (atomic units)
//!
//! ~~~text
//! alpha_ab(iu) = sum_s 2 Om_s mu_sa mu_sb / (Om_s^2 + u^2).
//! ~~~
//!
//! The driver has already contracted d with X+Y (X in TDA), including the
//! restricted singlet sqrt(2), or both explicit spin blocks in UHF/UKS.
//! Adding another spin factor here would multiply C6 by four. In a spatial
//! orbital basis the same tensor is 4 d^T [A+B + u^2 (A-B)^-1]^-1 d.
//! Only the static electron-hole *kernel* is assumed. The molecular
//! polarizability retains its frequency dependence. See Bruneval et al.,
//! Comput. Phys. Commun. 208, 149 (2016), doi:10.1016/j.cpc.2016.06.019,
//! and the Casimir-Polder formula in Hermann, DiStasio and Tkatchenko,
//! Chem. Rev. 117, 4714 (2017), doi:10.1021/acs.chemrev.6b00446, Eq. (60).

use super::{BseResult, BseSpin, UnrestrictedBseResult};
use anyhow::{ensure, Context, Result};

/// One positive pole in hartree and its real transition dipole in e a0.
#[derive(Clone, Debug)]
struct Pole {
    omega: f64,
    mu: [f64; 3],
    strength: f64,
}

/// Complete charge spectrum in the chosen BSE orbital window. Storing only
/// the O(N) poles allows a pair coefficient to outlive both O(N²) eigensystems.
/// No fit, high-frequency tail model or oscillator-strength renormalisation.
#[derive(Clone, Debug)]
pub struct BseDipoleResponse {
    poles: Vec<Pole>,
}

impl BseResult {
    /// Extract the ground-state charge response of ordinary static BSE.
    /// For TDA set BseOptions.roots = 0 to force the complete solve. Frozen
    /// orbitals still delimit the physical model. A failed triplet solve
    /// cannot remove electric oscillator strength from the singlet response.
    pub fn dipole_response(&self) -> Result<BseDipoleResponse> {
        ensure!(
            !self.cbse
                && self.dynamical.iter().all(Option::is_none),
            "dipole response requires ordinary static BSE or BSE-TDA"
        );
        ensure!(
            self.self_consistency
                .as_ref()
                .is_none_or(|s| s.converged && !s.frozen_screening),
            "BSE dipole response requires converged evGW, qsGW or one-shot G0W0"
        );
        let states = self
            .singlet
            .as_ref()
            .context("BSE dipole response requires a stable singlet spectrum")?;
        ensure!(
            states.spin == BseSpin::Singlet,
            "expected BSE singlet amplitudes"
        );
        let transitions = self
            .singlet_transitions
            .as_ref()
            .context("missing BSE singlet dipoles")?;
        BseDipoleResponse::from_poles(
            self.gw.screening_window.particle_hole_dimension(),
            &states.excitations,
            &transitions.dipoles,
        )
    }
}

impl UnrestrictedBseResult {
    /// Extract the spin-conserving charge response. Each alpha or beta
    /// particle-hole pair contributes once. Electric fields do not flip spin.
    pub fn dipole_response(&self) -> Result<BseDipoleResponse> {
        ensure!(
            self.dynamical.is_none(),
            "dipole response requires static BSE or BSE-TDA"
        );
        ensure!(
            self.self_consistency
                .as_ref()
                .is_none_or(|s| s.converged && !s.frozen_screening),
            "BSE dipole response requires converged evGW, qsGW or one-shot G0W0"
        );
        let transitions = self
            .transitions
            .as_ref()
            .context("missing spin-conserving BSE dipoles")?;
        BseDipoleResponse::from_poles(
            self.gw
                .screening_windows
                .iter()
                .map(|w| w.particle_hole_dimension())
                .sum(),
            &self.spin_conserved.excitations,
            &transitions.dipoles,
        )
    }
}

impl BseDipoleResponse {
    /// Check completeness against the actual particle-hole space, including
    /// dark modes. Truncating to printed roots can give smooth but spuriously
    /// small polarizabilities. Unstable or singular modes cannot be continued
    /// to u = 0 by taking absolute values or applying a fitted energy floor.
    pub(super) fn from_poles(pairs: usize, energies: &[f64], dipoles: &[[f64; 3]]) -> Result<Self> {
        ensure!(
            pairs > 0 && energies.len() == pairs && dipoles.len() == pairs,
            "BSE dipole response needs all {pairs} active charge poles, got {} energies and {} dipoles. Set BseOptions.roots = 0 for a complete TDA solve",
            energies.len(), dipoles.len()
        );
        let mut poles = Vec::with_capacity(pairs);
        for (i, (&omega, &mu)) in energies.iter().zip(dipoles).enumerate() {
            ensure!(
                omega.is_finite() && omega > 0.0,
                "invalid BSE response pole {} at {omega} Eh",
                i + 1
            );
            let strength = mu.iter().map(|x| x * x).sum::<f64>();
            ensure!(
                strength.is_finite(),
                "nonfinite BSE transition dipole for pole {}",
                i + 1
            );
            poles.push(Pole {
                omega,
                mu,
                strength,
            });
        }
        Ok(Self { poles })
    }

    /// Number of poles including dark states, prior to any printing limit.
    pub fn pole_count(&self) -> usize {
        self.poles.len()
    }

    /// Dimensionless sum over length-gauge oscillator strengths. This is
    /// lim_(u->infinity) u² Tr[alpha(iu)]/3. Basis, frozen windows and
    /// approximate kernels can all affect it. No TRK constraint is imposed.
    pub fn oscillator_strength_sum(&self) -> f64 {
        self.poles
            .iter()
            .map(|p| (2.0 / 3.0) * p.omega * p.strength)
            .sum()
    }

    /// Cartesian clamped-nuclei dipole tensor in a0³ on the imaginary axis.
    /// u is a real nonnegative angular frequency in atomic units (hbar u in
    /// hartree). Use u = 0 for the static tensor. Off-diagonal terms retain
    /// their signs. The six independent entries cost O(N) per frequency.
    pub fn polarizability(&self, u: f64) -> Result<[[f64; 3]; 3]> {
        ensure!(
            u.is_finite() && u >= 0.0,
            "BSE imaginary frequency must be finite and nonnegative in hartree"
        );
        let mut alpha = [[0.0; 3]; 3];
        for p in &self.poles {
            // Form the Lorentzian without squaring a potentially huge u.
            let (large, small) = (p.omega.max(u), p.omega.min(u));
            let ratio = small / large;
            let factor = (2.0 * (p.omega / large) / (1.0 + ratio * ratio)) / large;
            for (i, row) in alpha.iter_mut().enumerate() {
                for (j, value) in row.iter_mut().enumerate().take(i + 1) {
                    *value += factor * p.mu[i] * p.mu[j];
                }
            }
        }
        for i in 0..3 {
            for j in 0..i {
                alpha[j][i] = alpha[i][j];
            }
        }
        ensure!(
            alpha.iter().flatten().all(|v| v.is_finite()),
            "nonfinite BSE dipole polarizability"
        );
        Ok(alpha)
    }

    /// Isotropic molecular C6(A,B) in Eh a0^6 for independent freely
    /// oriented monomers. The nonretarded dipole contribution is -C6/R^6.
    /// For a homopair use response.c6_with(&response). With a = Tr(alpha)/3,
    /// integrate (3/pi) int_0^infty a_A(iu) a_B(iu) du analytically using
    /// int du / [(u²+x²)(u²+y²)] = pi/[2xy(x+y)]. This remains regular for
    /// x=y. O(N_A N_B) time, constant extra memory, no frequency grid error.
    pub fn c6_with(&self, other: &Self) -> Result<f64> {
        let mut sum = 0.0;
        for a in &self.poles {
            let row: f64 = other
                .poles
                .iter()
                .map(|b| b.strength / (a.omega + b.omega))
                .sum();
            sum += a.strength * row;
        }
        let c6 = (2.0 / 3.0) * sum;
        ensure!(c6.is_finite(), "nonfinite BSE dipole C6 coefficient");
        Ok(c6)
    }
}
