//! Positive-definite Hermitian Toeplitz solves, feature `hermitian-toeplitz`.
//!
//! The first **row** `t` defines `T[i,j] = t[j-i]` for `j >= i`, with the
//! conjugate below the diagonal. For each column `b`, solve `T x = b` by
//! the FFT generalized Schur algorithm (Ammar and Gragg, SIAM J. Matrix
//! Anal. Appl. 9, 1988, doi:10.1137/0609005). No dense T is constructed.
//! Inputs are unit-agnostic. The solution has units of RHS / matrix.
//!
//! Call only when the operator is known to have this structure. A first
//! row alone cannot establish that an arbitrary operator is Toeplitz.
//! No padding, rank truncation, diagonal shift or implicit approximation
//! is applied. As for other direct solves, check residuals for ill-conditioned
//! problems. Independent calls have private workspaces.

use super::complex_linalg::Complex;
use anyhow::{bail, ensure, Result};
use std::ffi::{c_char, CStr};

unsafe extern "C" {
    fn behemoth_toeplitz_real(row: *const f64, n: u32, rhs: *mut f64, count: u32) -> *const c_char;
    fn behemoth_toeplitz_complex(
        row: *const Complex,
        n: u32,
        rhs: *mut Complex,
        count: u32,
    ) -> *const c_char;
}

/// Check shape and integer widths before the native library does any
/// allocation. MultiArena uses u32 even for the product of its 30 arena
/// sizes, each 2*(n-1) complex doubles. Its RHS offset is also u32.
fn dimensions(n: usize, count: usize) -> Result<(u32, u32)> {
    const ARENA_FACTOR: usize = 30 * 2 * size_of::<Complex>();
    ensure!(
        n >= 3 && (n - 1).is_power_of_two(),
        "Toeplitz order {n} must be 2^p + 1 for p >= 1"
    );
    ensure!(
        n - 1 <= u32::MAX as usize / ARENA_FACTOR,
        "Toeplitz order {n} exceeds the C++ workspace limit"
    );
    ensure!(
        count > 0 && count % n == 0 && count <= u32::MAX as usize,
        "expected whole, nonempty columns of {n} entries within the C++ index limit, got {count}"
    );
    Ok((n as u32, count as u32))
}

/// Convert the bridge's null success marker or process-lifetime C string.
/// The bridge never returns a pointer into an exception or a local buffer.
unsafe fn check_status(error: *const c_char) -> Result<()> {
    if !error.is_null() {
        // SAFETY: the C++ bridge returns only NUL-terminated static literals.
        let message = unsafe { CStr::from_ptr(error) }.to_string_lossy();
        bail!("HermitianToeplitz: {message}");
    }
    Ok(())
}

/// Solve real symmetric positive-definite systems in place. The order is
/// `first_row.len() = 2^p + 1` for p >= 1. Pack RHS columns consecutively
/// (column j begins at j*n). Multiple columns share one factorization.
/// On error the entire RHS is unchanged.
pub fn solve_real_in_place(first_row: &[f64], rhs: &mut [f64]) -> Result<()> {
    let (n, count) = dimensions(first_row.len(), rhs.len())?;
    // SAFETY: the borrowed slices are disjoint, contiguous, and valid for
    // exactly the supplied lengths. The bridge retains neither pointer.
    unsafe {
        check_status(behemoth_toeplitz_real(
            first_row.as_ptr(),
            n,
            rhs.as_mut_ptr(),
            count,
        ))
    }
}

/// Solve complex Hermitian positive-definite systems in place with the same
/// column packing and order restrictions as [`solve_real_in_place`]. The
/// first element must be real and positive. The lower triangle is conjugated
/// automatically. On error the entire RHS is unchanged.
pub fn solve_complex_in_place(first_row: &[Complex], rhs: &mut [Complex]) -> Result<()> {
    let (n, count) = dimensions(first_row.len(), rhs.len())?;
    // SAFETY: Complex is repr(C) with two f64 fields (re, im), as in C64.
    // The bridge copies these values into native complex objects. The
    // disjoint slices remain valid and no pointer escapes the call.
    unsafe {
        check_status(behemoth_toeplitz_complex(
            first_row.as_ptr(),
            n,
            rhs.as_mut_ptr(),
            count,
        ))
    }
}

#[cfg(test)]
#[path = "toeplitz_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "toeplitz_integral_tests.rs"]
mod integral_tests;
