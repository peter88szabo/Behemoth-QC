//! Unpolarized correlation ingredients for the higher derivatives.
//!
//! n is the total density in bohr^-3. All energies in this module are
//! per electron in hartree. Use the same modified PW92 coefficients,
//! PBE beta and spin-endpoint conventions as the bundled LibXC.

use super::taylor::Jet;
use std::f64::consts::{LN_2, PI};

pub(super) const GAMMA: f64 = (1. - LN_2) / (PI * PI);
pub(super) const BETA: f64 = 0.06672455060314922;

/// Wigner--Seitz radius r_s=(3/(4 pi n))^(1/3), in bohr.
pub(super) fn radius(n: Jet) -> Jet {
    (3. / (4. * PI) / n).pow(1. / 3.)
}

/// Squared PBE reduced gradient t² for the spin factor phi. Use sigma
/// directly, avoiding a singular derivative of |grad n| at the origin.
pub(super) fn reduced(n: Jet, sigma: Jet, phi: f64) -> Jet {
    (PI / (16. * phi * phi)) * sigma / (n * n * (3. * PI * PI * n).pow(1. / 3.))
}

/// Hu--Langreth density-dependent gradient coefficient in revTPSS and SCAN.
pub(super) fn beta(rs: Jet) -> Jet {
    BETA * (1. + 0.1 * rs) / (1. + 0.1778 * rs)
}

/// PW92 correlation at zeta=0 or |zeta|=1 and its radial derivative.
/// Both are needed for the r²SCAN gradient expansion. The small logarithm
/// at large r_s must retain the leading term. See Perdew and Wang,
/// Phys. Rev. B 45, 13244 (1992) and LibXC lda_c_pw (modified).
pub(super) fn pw(rs: Jet, polarized: bool) -> (Jet, Jet) {
    let (a, b, c, d, e, l) = if polarized {
        (0.01554535, 14.1189, 6.1977, 3.3662, 0.62517, 0.20548)
    } else {
        (0.0310907, 7.5957, 3.5876, 1.6382, 0.49294, 0.21370)
    };
    let root = rs.pow(0.5);
    let u = 2. * a * (b * root + c * rs + d * rs * root + e * rs * rs);
    let up = 2. * a * (0.5 * b / root + c + 1.5 * d * root + 2. * e * rs);
    let log = (1. / u).ln_1p();
    let value = (-2. * a) * (1. + l * rs) * log;
    let dr = (-2. * a) * (l * log - (1. + l * rs) * up / (u * (u + 1.)));
    (value, dr)
}
