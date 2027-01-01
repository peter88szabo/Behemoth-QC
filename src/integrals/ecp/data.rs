//! Scalar semilocal Gaussian ECP parameters, independent of the FFI backend.

/// A Gaussian term c r^(n-2) exp(-alpha r²), in atomic units.
///
/// The largest angular channel is the local short-range potential. Lower
/// channels store U_l-U_local, not the full U_l. The long-range -Z_eff/r
/// attraction is evaluated by Behemoth's ordinary nuclear integral engine.
/// `repr(C)` matches the native bridge exactly; radial powers are not shifted
/// here: each engine applies n -> n-2 exactly once (or cancels -2 against
/// the radial volume Jacobian before integration).
#[repr(C)]
#[derive(Clone, Debug)]
pub struct EcpTerm {
    pub power: i32,
    pub angular: i32,
    pub exponent: f64,
    pub coefficient: f64,
}

/// Scalar (spin-averaged) ECP attached to a real atom, never to a ghost centre.
///
/// Core electrons are removed from explicit occupations; the atom's chemical
/// atomic number remains unchanged.
#[derive(Clone, Debug)]
pub struct Ecp {
    pub name: String,
    pub core_electrons: u8,
    pub local_angular: u8,
    pub terms: Vec<EcpTerm>,
}
