//! Low-level bindings to Behemoth's exception-safe C bridge for libecpint.
//! Coordinates use bohr. The bridge computes the scalar ECP correction and
//! excludes the effective nuclear charge's long-range Coulomb attraction.
#![no_std]

use core::ffi::c_char;

/// One contracted Cartesian Gaussian shell. The bridge takes the supplied
/// coefficients literally. For normalized basis functions, include each
/// primitive's `x^L` normalization in its coefficient, then rescale the
/// returned components for the desired Cartesian normalization and order.
#[repr(C)]
pub struct Shell {
    pub center: [f64; 3],
    pub angular: i32,
    pub atom: usize,
    pub count: usize,
    pub exponents: *const f64,
    pub coefficients: *const f64,
}

/// Gaussian ECP term with radial factor `coefficient * r^(power-2) * exp(-exponent*r²)`.
#[repr(C)]
pub struct Term {
    pub power: i32,
    pub angular: i32,
    pub exponent: f64,
    pub coefficient: f64,
}

/// Scalar ECP centre, including the local (highest angular momentum) channel.
#[repr(C)]
pub struct Center {
    pub center: [f64; 3],
    pub atom: usize,
    pub count: usize,
    pub terms: *const Term,
}

unsafe extern "C" {
    /// Write Cartesian matrices in row-major order. Returns zero on success,
    /// or a nonzero status on failure. For nonzero `capacity`, a failure
    /// writes a bounded, null-terminated error message. With `d = 3*natom`,
    /// derivative order one gives `[d, nao, nao]` and order two gives
    /// `[d, d, nao, nao]`. The index for an axis is `3*atom + axis`.
    ///
    /// # Safety
    ///
    /// The shell and centre pointers must reference `nshell` and `necp` initialized
    /// entries. Each nested array must be readable for its entry's `count`.
    /// Provide valid Gaussian shells and ECP channels, zero-based atom indices
    /// below `natom`, and the sum of the Cartesian shell sizes as `nao`.
    /// The derivative order must be 0, 1 or 2. The output must hold
    /// `nao * nao * (3 * natom)^derivative` doubles, with atom-major xyz planes.
    /// All size calculations must fit in `usize`. Both output and error
    /// (of length `capacity` bytes) must be writable and disjoint from all
    /// other buffers for the call. No pointers are retained.
    pub fn behemoth_ecp_compute(
        nshell: usize,
        shells: *const Shell,
        necp: usize,
        centers: *const Center,
        natom: usize,
        nao: usize,
        derivative: i32,
        output: *mut f64,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
}
