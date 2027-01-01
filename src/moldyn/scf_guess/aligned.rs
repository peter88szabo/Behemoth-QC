//! Gauge-fixing occupied orbitals by an orthogonal rotation.
//!
//! Occupied orbitals are defined only up to a unitary rotation among
//! themselves, so two converged steps can describe identical physics with
//! completely different coefficient matrices. Any scheme that combines
//! orbitals from several steps must first put them in a common gauge. There
//! are two ways to do it, and they are not equivalent.
//!
//! # Projection, and why it decays
//!
//! [`super::GuessTarget::Orbitals`] uses CP2K's projection,
//! `C_i (C_i^T S_i C_ref)`: the reference orbitals expressed inside step
//! `i`'s occupied space. It is simple and it works, but it is a **projection**
//! -- it discards whatever part of `C_ref` lies outside `span(C_i)`, so the
//! result is shorter than `C_i` and shrinks further the more the two spaces
//! have drifted apart.
//!
//! That is a plausible reading of a failure measured in this module: the
//! orbital target gets *worse* with a longer window, +2.5, +21.5, +27.0
//! nHa/step at 4, 6 and 8 steps, where the density target improves
//! monotonically. Distant steps are exactly the ones whose occupied space has
//! rotated furthest, so they are damped hardest, and the extrapolation
//! coefficients -- which assume every sample is equally informative -- then
//! amplify samples that have been silently attenuated.
//!
//! # Rotation, and why it might not
//!
//! [`super::GuessTarget::AlignedOrbitals`] instead finds the **orthogonal
//! rotation** that best matches step `i` to the reference,
//!
//! ```text
//! U = arg min || C_i U' - C_ref ||_F      over orthogonal U'
//! ```
//!
//! and uses `C_i U`. Because `U` is orthogonal this changes only the gauge:
//! the span is untouched and nothing is attenuated, however far apart the two
//! steps are.
//!
//! This is the alignment Steneteg *et al.* use for wavefunction XL-BOMD
//! (*Phys. Rev. B* **82**, 075110 (2010)), where they note that aligning
//! *backward* in time -- which is what a projection onto the newest set does
//! -- "is not possible, since it would break the time-reversal symmetry".
//! Whether that argument also explains the decay measured here is a
//! hypothesis; this target exists so it can be tested rather than asserted.
//!
//! # Solving it
//!
//! This is the orthogonal Procrustes problem. With `C_i` orthonormal in the
//! metric `S`, minimising the distance is equivalent to maximising
//! `trace(U^T M)` for `M = C_i^T S C_ref`, whose solution is the orthogonal
//! polar factor of `M`:
//!
//! ```text
//! U = M (M^T M)^{-1/2}
//! ```
//!
//! computed from the singular value decomposition `M = W Sigma V^T`, whence
//! `U = W V^T` -- the closest orthogonal matrix to `M`.
//!
//! The SVD is taken directly, through LAPACK's `dgesvd`, rather than by the
//! shortcut of eigendecomposing `M^T M`. Both give the same answer in exact
//! arithmetic, but forming `M^T M` squares the condition number and so throws
//! away half the available digits. That is precisely the wrong trade here:
//! the alignment matters most when two occupied spaces have drifted far
//! apart, which is exactly when `M` is closest to singular.

use anyhow::{anyhow, Result};
use ndarray::Array2;
use std::os::raw::{c_char, c_int};

/// The orthogonal rotation best aligning `orbitals` onto `reference`.
///
/// Both are `n_basis x n_occupied` and orthonormal in the metric `overlap`.
/// Returns the `n_occupied x n_occupied` rotation `U`.
pub(super) fn rotation(
    orbitals: &Array2<f64>,
    overlap: &Array2<f64>,
    reference: &Array2<f64>,
) -> Result<Array2<f64>> {
    // M = C_i^T S C_ref, the overlap between the two occupied sets.
    let m = orbitals.t().dot(&overlap.dot(reference));
    let (left, right) = singular_vectors(&m)?;
    // U = W V^T, the orthogonal polar factor of M.
    Ok(left.dot(&right))
}

/// `C_i` re-expressed in the reference's gauge.
pub(super) fn align(
    orbitals: &Array2<f64>,
    overlap: &Array2<f64>,
    reference: &Array2<f64>,
) -> Result<Array2<f64>> {
    Ok(orbitals.dot(&rotation(orbitals, overlap, reference)?))
}

/// `W` and `V^T` of the SVD `M = W Sigma V^T`, for a square `M`.
///
/// Only the singular *vectors* are wanted -- the values are discarded, since
/// the polar factor does not use them.
fn singular_vectors(m: &Array2<f64>) -> Result<(Array2<f64>, Array2<f64>)> {
    let n = m.nrows();
    if n == 0 || m.ncols() != n {
        return Err(anyhow!("Procrustes alignment needs a square overlap, got {:?}", m.dim()));
    }
    if n > c_int::MAX as usize {
        return Err(anyhow!("orbital count exceeds LAPACK integer range"));
    }

    extern "C" {
        fn dgesvd_(
            jobu: *const c_char,
            jobvt: *const c_char,
            m: *const c_int,
            n: *const c_int,
            a: *mut f64,
            lda: *const c_int,
            s: *mut f64,
            u: *mut f64,
            ldu: *const c_int,
            vt: *mut f64,
            ldvt: *const c_int,
            work: *mut f64,
            lwork: *const c_int,
            info: *mut c_int,
        );
    }

    // LAPACK is column-major; ndarray hands us row-major. Passing the
    // row-major buffer makes LAPACK see M^T, so it returns the roles swapped:
    // its "U" is our V and its "V^T" is our W^T. Naming the outputs after
    // what LAPACK computes, and untangling once at the end, keeps that
    // straight.
    let mut matrix: Vec<f64> = m.iter().copied().collect();
    let mut singular_values = vec![0.0; n];
    let mut lapack_u = vec![0.0; n * n];
    let mut lapack_vt = vec![0.0; n * n];
    let order = n as c_int;
    let job = b'A' as c_char;
    let mut info = 0;
    let mut work_query = [0.0];
    let query: c_int = -1;

    unsafe {
        dgesvd_(
            &job,
            &job,
            &order,
            &order,
            matrix.as_mut_ptr(),
            &order,
            singular_values.as_mut_ptr(),
            lapack_u.as_mut_ptr(),
            &order,
            lapack_vt.as_mut_ptr(),
            &order,
            work_query.as_mut_ptr(),
            &query,
            &mut info,
        );
    }
    if info != 0 || !work_query[0].is_finite() || work_query[0] < 1.0 {
        return Err(anyhow!("invalid DGESVD workspace query (info={info})"));
    }
    let lwork = work_query[0].ceil() as c_int;
    let mut work = vec![0.0; lwork as usize];

    unsafe {
        dgesvd_(
            &job,
            &job,
            &order,
            &order,
            matrix.as_mut_ptr(),
            &order,
            singular_values.as_mut_ptr(),
            lapack_u.as_mut_ptr(),
            &order,
            lapack_vt.as_mut_ptr(),
            &order,
            work.as_mut_ptr(),
            &lwork,
            &mut info,
        );
    }
    if info != 0 {
        return Err(anyhow!("DGESVD failed to converge (info={info})"));
    }

    // Reading a column-major buffer as row-major transposes it. LAPACK
    // decomposed M^T = U_l S V_l^T, so M = V_l S U_l^T, giving W = V_l and
    // V^T = U_l^T.
    let column_major = |buffer: Vec<f64>| -> Array2<f64> {
        Array2::from_shape_vec((n, n), buffer).expect("n by n buffer").reversed_axes()
    };
    let u_lapack = column_major(lapack_u);
    let vt_lapack = column_major(lapack_vt);
    Ok((vt_lapack.reversed_axes().to_owned(), u_lapack.reversed_axes().to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// Aligning a set to itself must give the identity: no gauge change is
    /// needed, and anything else would corrupt converged orbitals.
    #[test]
    fn aligning_a_set_to_itself_gives_the_identity() {
        let overlap = Array2::<f64>::eye(3);
        let orbitals = array![[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]];
        let rotation = rotation(&orbitals, &overlap, &orbitals).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (rotation[(i, j)] - expected).abs() < 1e-10,
                    "expected the identity, got {rotation:?}"
                );
            }
        }
    }

    /// The whole point: a set that differs from the reference only by a
    /// rotation within the occupied space must be recovered **exactly**. A
    /// projection cannot promise this once the spaces differ; a rotation can,
    /// and that is the difference being tested.
    #[test]
    fn a_rotated_set_is_recovered_exactly() {
        let overlap = Array2::<f64>::eye(3);
        let reference = array![[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]];
        // Mix the two occupied orbitals by 30 degrees: same physics, and a
        // completely different coefficient matrix.
        let (c, s) = (0.8660254037844387, 0.5);
        let rotated = array![[c, -s], [s, c], [0.0, 0.0]];
        let aligned = align(&rotated, &overlap, &reference).unwrap();
        for (got, expected) in aligned.iter().zip(reference.iter()) {
            assert!(
                (got - expected).abs() < 1e-10,
                "the rotation was not undone: {aligned:?} vs {reference:?}"
            );
        }
    }

    /// The rotation must actually be orthogonal, which is what guarantees the
    /// span and the norm survive -- the property a projection lacks.
    #[test]
    fn the_rotation_is_orthogonal_and_preserves_the_norm() {
        let overlap = array![[1.0, 0.2, 0.0], [0.2, 1.0, 0.1], [0.0, 0.1, 1.0]];
        let reference = array![[1.0, 0.1], [0.0, 1.0], [0.2, 0.0]];
        let other = array![[0.4, 0.9], [0.8, -0.2], [0.1, 0.3]];
        let rotation = rotation(&other, &overlap, &reference).unwrap();

        let product = rotation.t().dot(&rotation);
        for i in 0..2 {
            for j in 0..2 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (product[(i, j)] - expected).abs() < 1e-8,
                    "U^T U is not the identity: {product:?}"
                );
            }
        }

        // An orthogonal rotation leaves the metric of the set untouched,
        // whereas a projection would shrink it.
        let before = other.t().dot(&overlap.dot(&other));
        let aligned = other.dot(&rotation);
        let after = aligned.t().dot(&overlap.dot(&aligned));
        assert!(
            (before.iter().map(|v| v * v).sum::<f64>()
                - after.iter().map(|v| v * v).sum::<f64>())
            .abs()
                < 1e-8,
            "the rotation changed the metric of the set"
        );
    }

    /// Two occupied spaces with a singular overlap must not blow up: the
    /// null directions are left unrotated rather than divided by a
    /// vanishing singular value.
    #[test]
    fn a_singular_overlap_stays_finite() {
        let overlap = Array2::<f64>::eye(3);
        let reference = array![[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]];
        // Second orbital is orthogonal to everything in the reference.
        let other = array![[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]];
        let rotation = rotation(&other, &overlap, &reference).unwrap();
        assert!(
            rotation.iter().all(|value| value.is_finite()),
            "a singular alignment produced {rotation:?}"
        );
    }
}
