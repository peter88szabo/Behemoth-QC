//! Conventions frozen before any numerical atom-centered orbital code runs.
//!
//! Most silent NAO defects are convention mismatches rather than hard physics,
//! so every choice that two independent modules must agree on lives here and is
//! covered by a test. Nothing in this file may be changed without regenerating
//! the basis manifests that record it.
//!
//! # Units
//!
//! Atomic units throughout: `e = hbar = m_e = 4 pi eps0 = 1`. Radii are bohr,
//! energies are Hartree.
//!
//! # Orbital definition
//!
//! An NAO is stored as the reduced radial function `u`, never as `R`:
//!
//! ```text
//! phi(r) = R(r_A) * Y_lm(r_A_hat) = u(r_A) / r_A * Y_lm(r_A_hat)
//! ```
//!
//! with orthonormal real spherical harmonics and `integral |u|^2 dr = 1` for a
//! normalized one-center orbital. Regularity at the origin requires
//! `u(r) = O(r^(l+1))`.
//!
//! # Angular ordering
//!
//! The ordering deliberately reproduces Behemoth's existing Gaussian spherical
//! ordering rather than the `m = 0, +1, -1, ...` sequence used by some NAO
//! codes. The Gaussian backend is the primary numerical oracle for this engine,
//! and an oracle is only usable if both sides index the same function with the
//! same column. See [`spherical_component_m`].

/// Largest angular momentum the first NAO engine supports.
///
/// This matches the Gaussian backend's spherical reader so the oracle covers
/// every shell the NAO path can represent.
pub const MAX_ANGULAR_MOMENTUM: usize = 6;

/// Largest angular momentum reachable by a product of two orbital harmonics.
///
/// An on-site product of two AOs expands onto channels up to
/// `l_1 + l_2`, so auxiliary functions and the Gaunt table need harmonics
/// beyond [`MAX_ANGULAR_MOMENTUM`].
pub const MAX_PRODUCT_ANGULAR_MOMENTUM: usize = 2 * MAX_ANGULAR_MOMENTUM;

/// Two-centre auxiliary metrics couple two product harmonics, not two AOs.
/// Keep this internal translation ceiling separate from the orbital/basis limit.
pub const MAX_COUPLING_ANGULAR_MOMENTUM: usize = 2 * MAX_PRODUCT_ANGULAR_MOMENTUM;

/// Number of real spherical components in a shell.
#[inline]
pub const fn spherical_component_count(angular_momentum: usize) -> usize {
    2 * angular_momentum + 1
}

/// Magnetic quantum number of one component, in Behemoth's shell order.
///
/// For `l >= 2` the order is `m = -l ..= +l`. The `p` shell is the historical
/// special case `px, py, pz`, which in real-harmonic terms is `m = +1, -1, 0`.
/// Both statements are taken from Behemoth's Cartesian-to-spherical transform,
/// which defines the Gaussian backend's column order.
#[inline]
pub fn spherical_component_m(angular_momentum: usize, component: usize) -> isize {
    debug_assert!(component < spherical_component_count(angular_momentum));
    if angular_momentum == 1 {
        // px, py, pz
        return match component {
            0 => 1,
            1 => -1,
            _ => 0,
        };
    }
    component as isize - angular_momentum as isize
}

/// Index of a magnetic quantum number inside its shell, inverse of
/// [`spherical_component_m`].
#[inline]
pub fn spherical_component_index(angular_momentum: usize, m: isize) -> usize {
    debug_assert!(m.unsigned_abs() <= angular_momentum);
    if angular_momentum == 1 {
        return match m {
            1 => 0,
            -1 => 1,
            _ => 2,
        };
    }
    (m + angular_momentum as isize) as usize
}

/// Packed index of a symmetric AO pair with the global `mu >= nu` convention.
#[inline]
pub const fn symmetric_pair_index(mu: usize, nu: usize) -> usize {
    if mu >= nu {
        mu * (mu + 1) / 2 + nu
    } else {
        nu * (nu + 1) / 2 + mu
    }
}

/// Number of packed symmetric pairs for `n` atomic orbitals.
#[inline]
pub const fn symmetric_pair_count(number_of_aos: usize) -> usize {
    number_of_aos * (number_of_aos + 1) / 2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shell_sizes_follow_two_l_plus_one() {
        for angular_momentum in 0..=MAX_ANGULAR_MOMENTUM {
            assert_eq!(
                spherical_component_count(angular_momentum),
                2 * angular_momentum + 1
            );
        }
    }

    #[test]
    fn component_order_round_trips_for_every_supported_shell() {
        for angular_momentum in 0..=MAX_ANGULAR_MOMENTUM {
            for component in 0..spherical_component_count(angular_momentum) {
                let m = spherical_component_m(angular_momentum, component);
                assert!(m.unsigned_abs() <= angular_momentum);
                assert_eq!(
                    spherical_component_index(angular_momentum, m),
                    component,
                    "l={angular_momentum} component={component}"
                );
            }
        }
    }

    #[test]
    fn p_shell_reproduces_the_gaussian_backend_cartesian_order() {
        // Behemoth's p shell is px, py, pz, which is m = +1, -1, 0.
        assert_eq!(spherical_component_m(1, 0), 1);
        assert_eq!(spherical_component_m(1, 1), -1);
        assert_eq!(spherical_component_m(1, 2), 0);
    }

    #[test]
    fn shells_from_d_upward_run_minus_l_to_plus_l() {
        for angular_momentum in 2..=MAX_ANGULAR_MOMENTUM {
            for component in 0..spherical_component_count(angular_momentum) {
                assert_eq!(
                    spherical_component_m(angular_momentum, component),
                    component as isize - angular_momentum as isize
                );
            }
        }
    }

    #[test]
    fn packed_pair_indices_are_symmetric_and_dense() {
        let number_of_aos = 7;
        let mut seen = vec![false; symmetric_pair_count(number_of_aos)];
        for mu in 0..number_of_aos {
            for nu in 0..=mu {
                let index = symmetric_pair_index(mu, nu);
                assert_eq!(index, symmetric_pair_index(nu, mu));
                assert!(!seen[index], "duplicate packed index {index}");
                seen[index] = true;
            }
        }
        assert!(seen.into_iter().all(|hit| hit));
    }
}
