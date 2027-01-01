use anyhow::{anyhow, Result};
#[cfg(any(feature = "openblas", feature = "intel-mkl"))]
use ndarray::ShapeBuilder;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayViewMut2, Axis};
#[cfg(any(feature = "openblas", feature = "intel-mkl"))]
use std::os::raw::{c_char, c_int};

#[cfg(any(feature = "openblas", feature = "intel-mkl"))]
use ndarray_linalg::{Cholesky, Diag, Eigh, Inverse, SolveTriangular, UPLO};

// external Jacobi (provided in jacobi_diag_improved.rs)
use crate::numeric::jacobi_diag::jacobi;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    Auto,
    Blas,
    Pure,
}

enum Selected {
    Blas,
    Pure,
}

pub struct LinAlg {
    selected: Selected,
}

/// Reusable LAPACK workspace for `A C = B C diag(e)` with a fixed SPD metric.
///
/// The overlap is Cholesky-factorized once. Each solve then follows the same
/// factorized path used by upstream xTB: DSYGST, DSYEVD, and DTRSM. Keeping the
/// large DSYEVD work arrays here also avoids reallocating them in every SCF
/// cycle.
#[cfg(any(feature = "openblas", feature = "intel-mkl"))]
pub struct FactorizedGeneralizedEigh {
    n: usize,
    overlap_cholesky: Vec<f64>,
    matrix: Vec<f64>,
    eigenvalues: Vec<f64>,
    work: Vec<f64>,
    integer_work: Vec<c_int>,
}

#[cfg(any(feature = "openblas", feature = "intel-mkl"))]
impl FactorizedGeneralizedEigh {
    pub fn new(overlap: &Array2<f64>) -> Result<Self> {
        let (rows, columns) = overlap.dim();
        if rows != columns || rows == 0 {
            return Err(anyhow!(
                "factorized generalized eigensolver requires a nonempty square overlap"
            ));
        }
        if rows > c_int::MAX as usize {
            return Err(anyhow!(
                "generalized eigensolver dimension exceeds LAPACK integer range"
            ));
        }

        extern "C" {
            fn dpotrf_(
                uplo: *const c_char,
                n: *const c_int,
                a: *mut f64,
                lda: *const c_int,
                info: *mut c_int,
            );
        }

        // A symmetric row-major matrix has the same flat representation as
        // its column-major transpose, which is identical.
        let mut overlap_cholesky = overlap.iter().copied().collect::<Vec<_>>();
        let n = rows as c_int;
        let uplo = b'U' as c_char;
        let mut info = 0;
        unsafe {
            dpotrf_(&uplo, &n, overlap_cholesky.as_mut_ptr(), &n, &mut info);
        }
        if info < 0 {
            return Err(anyhow!("DPOTRF rejected argument {}", info.unsigned_abs()));
        }
        if info > 0 {
            return Err(anyhow!(
                "overlap matrix is not positive definite at leading minor {}",
                info
            ));
        }

        Ok(Self {
            n: rows,
            overlap_cholesky,
            matrix: vec![0.0; rows * rows],
            eigenvalues: vec![0.0; rows],
            work: vec![0.0; 1 + 6 * rows + 2 * rows * rows],
            integer_work: vec![0; 3 + 5 * rows],
        })
    }

    pub fn solve(&mut self, hamiltonian: &Array2<f64>) -> Result<(Array1<f64>, Array2<f64>)> {
        if hamiltonian.dim() != (self.n, self.n) {
            return Err(anyhow!(
                "generalized eigensolver Hamiltonian dimension mismatch"
            ));
        }

        extern "C" {
            fn dsygst_(
                itype: *const c_int,
                uplo: *const c_char,
                n: *const c_int,
                a: *mut f64,
                lda: *const c_int,
                b: *const f64,
                ldb: *const c_int,
                info: *mut c_int,
            );
            fn dsyevd_(
                jobz: *const c_char,
                uplo: *const c_char,
                n: *const c_int,
                a: *mut f64,
                lda: *const c_int,
                w: *mut f64,
                work: *mut f64,
                lwork: *const c_int,
                iwork: *mut c_int,
                liwork: *const c_int,
                info: *mut c_int,
            );
            fn dtrsm_(
                side: *const c_char,
                uplo: *const c_char,
                transa: *const c_char,
                diag: *const c_char,
                m: *const c_int,
                n: *const c_int,
                alpha: *const f64,
                a: *const f64,
                lda: *const c_int,
                b: *mut f64,
                ldb: *const c_int,
            );
        }

        for (target, &value) in self.matrix.iter_mut().zip(hamiltonian.iter()) {
            *target = value;
        }

        let n = self.n as c_int;
        let itype = 1 as c_int;
        let uplo = b'U' as c_char;
        let mut info = 0;
        unsafe {
            dsygst_(
                &itype,
                &uplo,
                &n,
                self.matrix.as_mut_ptr(),
                &n,
                self.overlap_cholesky.as_ptr(),
                &n,
                &mut info,
            );
        }
        if info != 0 {
            return Err(anyhow!("DSYGST failed with INFO={info}"));
        }

        let jobz = b'V' as c_char;
        let lwork = self.work.len() as c_int;
        let liwork = self.integer_work.len() as c_int;
        unsafe {
            dsyevd_(
                &jobz,
                &uplo,
                &n,
                self.matrix.as_mut_ptr(),
                &n,
                self.eigenvalues.as_mut_ptr(),
                self.work.as_mut_ptr(),
                &lwork,
                self.integer_work.as_mut_ptr(),
                &liwork,
                &mut info,
            );
        }
        if info != 0 {
            return Err(anyhow!("DSYEVD failed with INFO={info}"));
        }

        let side = b'L' as c_char;
        let transa = b'N' as c_char;
        let diag = b'N' as c_char;
        let alpha = 1.0;
        unsafe {
            dtrsm_(
                &side,
                &uplo,
                &transa,
                &diag,
                &n,
                &n,
                &alpha,
                self.overlap_cholesky.as_ptr(),
                &n,
                self.matrix.as_mut_ptr(),
                &n,
            );
        }

        let eigenvectors = Array2::from_shape_vec((self.n, self.n).f(), self.matrix.clone())
            .map_err(|error| anyhow!("generalized eigenvector layout failure: {error}"))?;
        Ok((Array1::from_vec(self.eigenvalues.clone()), eigenvectors))
    }
}

//if the blas/lapack/intel_mkl is not avaible then it
//falls back to the pure Rust implementations below
//of course they are not optimal, but they work

impl LinAlg {
    pub fn new(choice: Backend) -> Result<Self> {
        let has_blas = cfg!(any(feature = "openblas", feature = "intel-mkl"));
        Ok(Self {
            selected: match choice {
                Backend::Auto => {
                    if has_blas {
                        Selected::Blas
                    } else {
                        Selected::Pure
                    }
                }
                Backend::Blas => {
                    if has_blas {
                        Selected::Blas
                    } else {
                        return Err(anyhow!("BLAS/MKL requested but not compiled"));
                    }
                }
                Backend::Pure => Selected::Pure,
            },
        })
    }

    // ---------- Pure (cheap) implementations you can call directly ----------
    pub fn transpose_pure(&self, a: &Array2<f64>) -> Array2<f64> {
        let (m, n) = a.dim();
        let mut out = Array2::<f64>::zeros((n, m));
        for i in 0..m {
            for j in 0..n {
                unsafe {
                    *out.uget_mut([j, i]) = *a.uget([i, j]);
                }
            }
        }
        out
    }

    pub fn cdot_pure(&self, x: ArrayView1<f64>, y: ArrayView1<f64>) -> f64 {
        assert_eq!(x.len(), y.len());
        let mut s = 0.0;
        for i in 0..x.len() {
            unsafe {
                s += *x.uget(i) * *y.uget(i);
            }
        }
        s
    }

    pub fn matmul_pure(&self, a: &Array2<f64>, b: &Array2<f64>) -> Array2<f64> {
        let (m, k1) = a.dim();
        let (k2, n) = b.dim();
        assert_eq!(k1, k2);

        // Pre-transpose B using the existing transpose_pure() to improve cache locality.
        // bt has shape (n, k)
        let bt = self.transpose_pure(b);

        let mut c = Array2::<f64>::zeros((m, n));
        // For each (i,j), accumulate dot of A[i, :] and Bt[j, :]
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f64;
                for p in 0..k1 {
                    unsafe {
                        sum += *a.uget([i, p]) * *bt.uget([j, p]);
                    }
                }
                unsafe {
                    *c.uget_mut([i, j]) = sum;
                }
            }
        }
        c
    }

    /// Tensor/diadic/outer product
    /// c must be preallocated as n×n, with n = a.len() = b.len().
    pub fn diad_pure(&self, a: &[f64], b: &[f64], c: &mut Vec<Vec<f64>>) {
        let alen = a.len();
        let blen = b.len();
        if alen != blen {
            panic!("Two vectors in diad() function must have the same size");
        }
        for i in 0..alen {
            for j in 0..alen {
                c[i][j] = a[i] * b[j];
            }
        }
    }

    // ---------- Dispatchers (BLAS/MKL arm gated like in `eigh`) ----------
    pub fn matmul(&self, a: &Array2<f64>, b: &Array2<f64>) -> Array2<f64> {
        match self.selected {
            #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
            Selected::Blas => a.dot(b),
            _ => self.matmul_pure(a, b),
        }
    }

    /// Matrix multiplication through the configured BLAS or pure-Rust backend.
    ///
    /// Borrowed views allow integral kernels to expose reusable flat scratch
    /// buffers as matrices without copying them first.
    pub fn matmul_views(&self, a: ArrayView2<'_, f64>, b: ArrayView2<'_, f64>) -> Array2<f64> {
        match self.selected {
            #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
            Selected::Blas => threaded_product(a, b),
            _ => {
                let (m, k1) = a.dim();
                let (k2, n) = b.dim();
                assert_eq!(k1, k2);
                let right_transposed = b.t().to_owned();
                let mut result = Array2::<f64>::zeros((m, n));
                for row in 0..m {
                    for column in 0..n {
                        let mut value = 0.0;
                        for inner in 0..k1 {
                            unsafe {
                                value +=
                                    *a.uget([row, inner]) * *right_transposed.uget([column, inner]);
                            }
                        }
                        unsafe {
                            *result.uget_mut([row, column]) = value;
                        }
                    }
                }
                result
            }
        }
    }

    /// Computes A times the transpose of B through the selected backend.
    pub fn matmul_transpose_right_views(
        &self,
        a: ArrayView2<'_, f64>,
        b: ArrayView2<'_, f64>,
    ) -> Array2<f64> {
        let (m, k1) = a.dim();
        let (n, k2) = b.dim();
        assert_eq!(k1, k2);

        match self.selected {
            #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
            Selected::Blas => {
                if let (Some(left), Some(right)) = (a.as_slice(), b.as_slice()) {
                    let mut result = Array2::<f64>::zeros((m, n));
                    let output = result
                        .as_slice_mut()
                        .expect("a newly allocated matrix is contiguous");
                    crate::numeric::tensor_contractions::row_major_matrix_product_right_transposed(
                        m, k1, n, left, right, output,
                    );
                    result
                } else {
                    a.dot(&b.t())
                }
            }
            _ => {
                let mut result = Array2::<f64>::zeros((m, n));
                for row in 0..m {
                    for column in 0..n {
                        let mut value = 0.0;
                        for inner in 0..k1 {
                            unsafe {
                                value += *a.uget([row, inner]) * *b.uget([column, inner]);
                            }
                        }
                        unsafe {
                            *result.uget_mut([row, column]) = value;
                        }
                    }
                }
                result
            }
        }
    }
    // transpose: no BLAS/LAPACK routine exists; always pure
    #[inline]
    pub fn transpose(&self, a: &Array2<f64>) -> Array2<f64> {
        self.transpose_pure(a)
    }

    pub fn cdot(&self, x: ArrayView1<f64>, y: ArrayView1<f64>) -> f64 {
        match self.selected {
            #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
            Selected::Blas => x.dot(&y),
            _ => self.cdot_pure(x, y),
        }
    }

    pub fn diad(&self, a: &[f64], b: &[f64], c: &mut Vec<Vec<f64>>) {
        match self.selected {
            #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
            Selected::Blas => {
                let n = a.len();
                assert_eq!(n, b.len());
                // Use GEMM via ndarray views: (n×1) · (1×n) -> (n×n)
                let va = ndarray::ArrayView1::from(a).insert_axis(Axis(1)); // n x 1
                let vb = ndarray::ArrayView1::from(b).insert_axis(Axis(0)); // 1 x n
                let prod: Array2<f64> = va.dot(&vb); // BLAS-backed when enabled
                for i in 0..n {
                    for j in 0..n {
                        c[i][j] = prod[(i, j)];
                    }
                }
            }
            _ => self.diad_pure(a, b, c),
        }
    }

    /// Computes the lower-triangular Cholesky factor A = L L transpose.
    ///
    /// Metric whitening in fitted-integral methods uses this interface so all
    /// LAPACK selection remains inside the numerical module.
    pub fn cholesky_lower(&self, a: &Array2<f64>) -> Result<Array2<f64>> {
        match self.selected {
            #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
            Selected::Blas => Ok(a.cholesky(UPLO::Lower)?),
            _ => cholesky_lower_pure(a),
        }
    }

    /// Overwrites the lower triangle of `a` with its Cholesky factor. The part
    /// above the diagonal is neither read nor changed.
    pub(crate) fn cholesky_lower_in_place(&self, mut a: ArrayViewMut2<'_, f64>) -> Result<()> {
        let n = a.nrows();
        if a.ncols() != n {
            return Err(anyhow!("Cholesky factorization needs a square matrix"));
        }
        #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
        if matches!(self.selected, Selected::Blas) && a.is_standard_layout() && n > 0 {
            extern "C" {
                fn dpotrf_(uplo: *const c_char, n: *const c_int, a: *mut f64, lda: *const c_int, info: *mut c_int);
            }
            let order = c_int::try_from(n).map_err(|_| anyhow!("Cholesky factorization exceeds LAPACK integer range"))?;
            let mut info = 0;
            // SAFETY: contiguous n*n storage, exclusively borrowed. Its
            // row-major lower triangle is the column-major upper one, where
            // DPOTRF leaves U = L^T.
            unsafe { dpotrf_(&(b'U' as c_char), &order, a.as_mut_ptr(), &order, &mut info) };
            return if info == 0 { Ok(()) } else { Err(anyhow!("matrix is not positive definite (DPOTRF info={info})")) };
        }
        let factor = cholesky_lower_pure(&a.to_owned())?;
        for i in 0..n {
            for j in 0..=i {
                a[(i, j)] = factor[(i, j)];
            }
        }
        Ok(())
    }

    /// Solves L X = B for a lower-triangular non-unit matrix L.
    pub fn solve_lower_matrix(
        &self,
        lower: &Array2<f64>,
        right_hand_sides: &Array2<f64>,
    ) -> Result<Array2<f64>> {
        match self.selected {
            #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
            Selected::Blas => {
                Ok(lower.solve_triangular(UPLO::Lower, Diag::NonUnit, right_hand_sides)?)
            }
            _ => solve_lower_matrix_pure(lower, right_hand_sides),
        }
    }

    /// Overwrites rows B with X satisfying X L^T = B. Row-major callers
    /// use right-side TRSM directly, without transposing L or the RHS.
    /// Other layouts and pure-Rust builds use indexed forward substitution.
    pub(crate) fn solve_lower_right_transpose_in_place(
        &self,
        lower: ArrayView2<'_, f64>,
        rows: ArrayViewMut2<'_, f64>,
    ) -> Result<()> {
        self.triangular_right(lower, rows, true)
    }

    /// Overwrite B by X in X L = B. This is the second half of a right
    /// solve with the Coulomb metric V = L L^T after whitening the rows.
    pub(crate) fn solve_lower_right_in_place(
        &self,
        lower: ArrayView2<'_, f64>,
        rows: ArrayViewMut2<'_, f64>,
    ) -> Result<()> {
        self.triangular_right(lower, rows, false)
    }

    /// Solve X op(L) = B, reading only the stored lower triangle. A
    /// column-major L is a row-major upper triangle with transposed op.
    fn triangular_right(
        &self,
        lower: ArrayView2<'_, f64>,
        mut rows: ArrayViewMut2<'_, f64>,
        transpose: bool,
    ) -> Result<()> {
        let n = lower.nrows();
        if lower.ncols() != n || rows.ncols() != n {
            return Err(anyhow!("right triangular solve dimension mismatch"));
        }
        if (0..n).any(|i| !lower[(i, i)].is_finite() || lower[(i, i)] == 0.0) {
            return Err(anyhow!("right triangular solve has an invalid diagonal"));
        }
        if n == 0 || rows.nrows() == 0 {
            return Ok(());
        }
        #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
        if matches!(self.selected, Selected::Blas)
            && (lower.is_standard_layout() || lower.t().is_standard_layout())
            && rows.is_standard_layout()
        {
            let m = c_int::try_from(rows.nrows())
                .map_err(|_| anyhow!("right triangular solve exceeds BLAS integer range"))?;
            let n = c_int::try_from(n)
                .map_err(|_| anyhow!("right triangular solve exceeds BLAS integer range"))?;
            let column_major = !lower.is_standard_layout();
            let triangle = if column_major {
                cblas_sys::CblasUpper
            } else {
                cblas_sys::CblasLower
            };
            let op = if transpose ^ column_major {
                cblas_sys::CblasTrans
            } else {
                cblas_sys::CblasNoTrans
            };
            // SAFETY: L is a contiguous n*n matrix in the layout above,
            // B is contiguous row-major m*n. Both strides are n, dimensions
            // fit the BLAS ABI and the mutable view cannot alias L.
            unsafe {
                cblas_sys::cblas_dtrsm(
                    cblas_sys::CblasRowMajor,
                    cblas_sys::CblasRight,
                    triangle,
                    op,
                    cblas_sys::CblasNonUnit,
                    m,
                    n,
                    1.0,
                    lower.as_ptr(),
                    n,
                    rows.as_mut_ptr(),
                    n,
                );
            }
            return Ok(());
        }
        for row in 0..rows.nrows() {
            if transpose {
                for j in 0..n {
                    let mut value = rows[(row, j)];
                    for k in 0..j {
                        value -= lower[(j, k)] * rows[(row, k)];
                    }
                    rows[(row, j)] = value / lower[(j, j)];
                }
            } else {
                for j in (0..n).rev() {
                    let mut value = rows[(row, j)];
                    for k in j + 1..n {
                        value -= lower[(k, j)] * rows[(row, k)];
                    }
                    rows[(row, j)] = value / lower[(j, j)];
                }
            }
        }
        Ok(())
    }

    /// Overwrites B with X satisfying L^T X = B, without copying the factor
    /// or transposing the RHS. Contiguous factors may have either layout.
    pub(crate) fn solve_lower_transpose_left_in_place(
        &self,
        lower: ArrayView2<'_, f64>,
        mut rhs: ArrayViewMut2<'_, f64>,
    ) -> Result<()> {
        let n = lower.nrows();
        if lower.ncols() != n || rhs.nrows() != n {
            return Err(anyhow!("left transpose triangular solve dimension mismatch"));
        }
        if (0..n).any(|i| !lower[(i, i)].is_finite() || lower[(i, i)] == 0.0) {
            return Err(anyhow!("left transpose triangular solve has an invalid diagonal"));
        }
        if n == 0 || rhs.ncols() == 0 { return Ok(()); }
        #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
        if matches!(self.selected, Selected::Blas) && rhs.is_standard_layout()
            && (lower.is_standard_layout() || lower.t().is_standard_layout())
        {
            let m = c_int::try_from(n)
                .map_err(|_| anyhow!("left transpose triangular solve exceeds BLAS integer range"))?;
            let columns = c_int::try_from(rhs.ncols())
                .map_err(|_| anyhow!("left transpose triangular solve exceeds BLAS integer range"))?;
            // A column-major L is row-major L^T in memory: use its upper
            // triangle without another transpose. All dimensions/layouts are
            // checked; safe views guarantee that the mutable RHS cannot alias L.
            let (triangle, transpose) = if lower.is_standard_layout() {
                (cblas_sys::CblasLower, cblas_sys::CblasTrans)
            } else { (cblas_sys::CblasUpper, cblas_sys::CblasNoTrans) };
            unsafe {
                cblas_sys::cblas_dtrsm(
                    cblas_sys::CblasRowMajor, cblas_sys::CblasLeft,
                    triangle, transpose, cblas_sys::CblasNonUnit,
                    m, columns, 1.0, lower.as_ptr(), m, rhs.as_mut_ptr(), columns,
                );
            }
            return Ok(());
        }
        for i in (0..n).rev() {
            for column in 0..rhs.ncols() {
                let mut value = rhs[(i, column)];
                for k in i + 1..n { value -= lower[(k, i)] * rhs[(k, column)]; }
                rhs[(i, column)] = value / lower[(i, i)];
            }
        }
        Ok(())
    }

    /// Solves U X = B for an upper-triangular non-unit matrix U.
    pub fn solve_upper_matrix(
        &self,
        upper: &Array2<f64>,
        right_hand_sides: &Array2<f64>,
    ) -> Result<Array2<f64>> {
        match self.selected {
            #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
            Selected::Blas => {
                Ok(upper.solve_triangular(UPLO::Upper, Diag::NonUnit, right_hand_sides)?)
            }
            _ => solve_upper_matrix_pure(upper, right_hand_sides),
        }
    }

    /// Solves `(L L^T) x = b` using a previously computed lower Cholesky factor.
    ///
    /// Only the vector is copied. Contiguous row- and column-major factors
    /// are passed directly to BLAS; noncontiguous factors and pure-Rust
    /// builds use indexed forward/back substitution without factor copies.
    pub fn solve_cholesky_vector(
        &self,
        lower: &Array2<f64>,
        right: &Array1<f64>,
    ) -> Result<Array1<f64>> {
        let n = lower.nrows();
        if lower.ncols() != n || right.len() != n {
            return Err(anyhow!("Cholesky vector solve dimension mismatch"));
        }
        if n > i32::MAX as usize {
            return Err(anyhow!("Cholesky vector solve exceeds BLAS integer range"));
        }
        if right.iter().any(|value| !value.is_finite()) {
            return Err(anyhow!("Cholesky vector right-hand side must be finite"));
        }
        if (0..n).any(|i| !lower[(i, i)].is_finite() || lower[(i, i)] == 0.0) {
            return Err(anyhow!("Cholesky vector factor needs finite nonzero diagonal"));
        }
        let mut solution = right.to_vec();
        if n == 0 {
            return Ok(Array1::from_vec(solution));
        }

        #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
        if matches!(self.selected, Selected::Blas) {
            use cblas_sys::{
                cblas_dtrsv, CblasColMajor, CblasLower, CblasNoTrans, CblasNonUnit,
                CblasRowMajor, CblasTrans,
            };
            let order = if lower.is_standard_layout() {
                Some(CblasRowMajor)
            } else if lower.t().is_standard_layout() {
                Some(CblasColMajor)
            } else {
                None
            };
            if let (Some(order), Some(factor)) = (order, lower.as_slice_memory_order()) {
                // The checked dimensions and layouts guarantee a square n*n
                // factor, a contiguous n-element vector and valid BLAS strides.
                // DTRSV reads the factor and updates only the owned vector.
                unsafe {
                    cblas_dtrsv(
                        order, CblasLower, CblasNoTrans, CblasNonUnit,
                        n as i32, factor.as_ptr(), n as i32,
                        solution.as_mut_ptr(), 1,
                    );
                    cblas_dtrsv(
                        order, CblasLower, CblasTrans, CblasNonUnit,
                        n as i32, factor.as_ptr(), n as i32,
                        solution.as_mut_ptr(), 1,
                    );
                }
                return Ok(Array1::from_vec(solution));
            }
        }

        for row in 0..n {
            let mut value = solution[row];
            for column in 0..row {
                value -= lower[(row, column)] * solution[column];
            }
            solution[row] = value / lower[(row, row)];
        }
        for row in (0..n).rev() {
            let mut value = solution[row];
            for column in row + 1..n {
                value -= lower[(column, row)] * solution[column];
            }
            solution[row] = value / lower[(row, row)];
        }
        Ok(Array1::from_vec(solution))
    }

    pub fn inv(&self, a: &Array2<f64>) -> Result<Array2<f64>> {
        match self.selected {
            #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
            Selected::Blas => Ok(a.inv()?),
            _ => invert_array_pure(a),
        }
    }

    // ---------- Symmetric eigendecomposition ----------
    pub fn eigh(&self, a: &Array2<f64>) -> Result<(Array1<f64>, Array2<f64>)> {
        match self.selected {
            #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
            Selected::Blas => {
                let (w, v) = a.eigh(UPLO::Upper)?; // LAPACK
                Ok((w, v))
            }
            _ => self.jacobi_eigh(a),
        }
    }

    /// Symmetric eigendecomposition using LAPACK's divide-and-conquer driver.
    ///
    /// Full-eigenvector xTB diagonalizations are large enough for DSYEVD to
    /// outperform the DSYEV routine used by ndarray-linalg. Other methods keep
    /// the existing `eigh` behavior unless they explicitly opt into this path.
    pub fn eigh_divide_conquer(&self, a: &Array2<f64>) -> Result<(Array1<f64>, Array2<f64>)> {
        match self.selected {
            #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
            Selected::Blas => {
                let (values, vectors) = symmetric_eigen_blas(a, true)?;
                Ok((values, vectors.expect("eigenvectors were requested")))
            }
            _ => self.jacobi_eigh(a),
        }
    }

    /// Symmetric eigenvalues without constructing eigenvectors on BLAS builds.
    /// The pure-Rust fallback keeps the existing Jacobi solver.
    pub(crate) fn symmetric_eigenvalues(&self, a: &Array2<f64>) -> Result<Array1<f64>> {
        match self.selected {
            #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
            Selected::Blas => symmetric_eigen_blas(a, false).map(|(values, _)| values),
            _ => self.jacobi_eigh(a).map(|(values, _)| values),
        }
    }

    /// Eigenpairs with eigenvalues above `lower`, ascending.
    pub(crate) fn eigh_above(&self, a: &Array2<f64>, lower: f64) -> Result<(Array1<f64>, Array2<f64>)> {
        match self.selected {
            #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
            Selected::Blas => symmetric_eigen_above_blas(a, lower),
            _ => {
                let (values, vectors) = self.jacobi_eigh(a)?;
                let kept: Vec<usize> = (0..values.len()).filter(|&k| values[k] > lower).collect();
                Ok((values.select(ndarray::Axis(0), &kept), vectors.select(ndarray::Axis(1), &kept)))
            }
        }
    }

    /// Inverse of a lower triangle in place. The part above the diagonal is
    /// neither read nor changed.
    pub(crate) fn invert_lower_in_place(&self, mut lower: ArrayViewMut2<'_, f64>) -> Result<()> {
        let n = lower.nrows();
        if lower.ncols() != n || (0..n).any(|i| !lower[(i, i)].is_finite() || lower[(i, i)] == 0.0) {
            return Err(anyhow!("triangular inverse needs a square matrix with a finite nonzero diagonal"));
        }
        #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
        if matches!(self.selected, Selected::Blas) && lower.is_standard_layout() {
            c_int::try_from(n).map_err(|_| anyhow!("triangular inverse exceeds BLAS integer range"))?;
            // SAFETY: contiguous row-major n*n storage, exclusively borrowed.
            unsafe { invert_lower_blas(lower.as_mut_ptr(), n, n) };
            return Ok(());
        }
        invert_lower_plain(&mut lower);
        Ok(())
    }

    fn jacobi_eigh(&self, a: &Array2<f64>) -> Result<(Array1<f64>, Array2<f64>)> {
        let (nrows, ncols) = a.dim();
        if nrows != ncols {
            return Err(anyhow!("eigh: matrix must be square"));
        }
        let n = nrows;

        // ndarray -> Vec<Vec<f64>>
        let mut mat: Vec<Vec<f64>> = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                mat[i][j] = a[(i, j)];
            }
        }

        // defaults (adjust upstream if needed)
        let itmax = usize::max(100, 10 * n);
        let tol = 1e-10;
        let iord = 1; // +1 ascending, -1 descending

        // external call
        let (v_mat, w_vec) = jacobi(&mat, itmax, tol, iord);

        // Vec -> ndarray
        let w = Array1::from_vec(w_vec);
        let mut v = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            for j in 0..n {
                v[(i, j)] = v_mat[i][j];
            }
        }
        Ok((w, v))
    }
}

fn invert_lower_plain(lower: &mut ArrayViewMut2<'_, f64>) {
    // Row i of the inverse from the finished rows above it.
    let n = lower.nrows();
    let mut row = vec![0.0; n];
    for i in 0..n {
        row[..i].fill(0.0);
        for k in 0..i {
            let factor = lower[(i, k)];
            for j in 0..=k {
                row[j] += factor * lower[(k, j)];
            }
        }
        let inverse = 1.0 / lower[(i, i)];
        for j in 0..i {
            lower[(i, j)] = -inverse * row[j];
        }
        lower[(i, i)] = inverse;
    }
}

/// `[L11 0; L21 L22]^-1 = [L11^-1 0; -L22^-1 L21 L11^-1  L22^-1]`, recursively.
///
/// # Safety
/// `l` must point to an `n * n` lower triangle in row-major storage of row
/// length `ld >= n`, not aliased, with `ld` in the BLAS integer range.
#[cfg(any(feature = "openblas", feature = "intel-mkl"))]
unsafe fn invert_lower_blas(l: *mut f64, n: usize, ld: usize) {
    if n <= 32 {
        invert_lower_plain(&mut ArrayViewMut2::from_shape_ptr((n, n).strides((ld, 1)), l));
        return;
    }
    let first = n / 2;
    let second = n - first;
    let (l21, l22) = (l.add(first * ld), l.add(first * ld + first));
    let mut solve = |side, order: usize, triangle: *mut f64, scale| {
        cblas_sys::cblas_dtrsm(
            cblas_sys::CblasRowMajor, side, cblas_sys::CblasLower, cblas_sys::CblasNoTrans, cblas_sys::CblasNonUnit,
            second as c_int, first as c_int, scale, triangle, ld as c_int, l21, ld as c_int,
        );
        invert_lower_blas(triangle, order, ld);
    };
    solve(cblas_sys::CblasRight, first, l, -1.0);
    solve(cblas_sys::CblasLeft, second, l22, 1.0);
}

#[cfg(any(feature = "openblas", feature = "intel-mkl"))]
fn symmetric_eigen_above_blas(a: &Array2<f64>, lower: f64) -> Result<(Array1<f64>, Array2<f64>)> {
    let rows = a.nrows();
    if a.ncols() != rows {
        return Err(anyhow!("eigh_above: matrix must be square"));
    }
    if rows == 0 {
        return Ok((Array1::zeros(0), Array2::zeros((0, 0))));
    }
    let n = c_int::try_from(rows).map_err(|_| anyhow!("eigh_above: matrix dimension exceeds LAPACK integer range"))?;
    // Gershgorin bound of the spectrum.
    let upper = a.rows().into_iter().map(|row| row.iter().map(|x| x.abs()).sum::<f64>()).fold(0.0, f64::max);
    if !upper.is_finite() {
        return Err(anyhow!("eigh_above: non-finite matrix"));
    }
    if upper <= lower {
        return Ok((Array1::zeros(0), Array2::zeros((rows, 0))));
    }
    extern "C" {
        fn dsyevr_(
            jobz: *const c_char, range: *const c_char, uplo: *const c_char, n: *const c_int, a: *mut f64, lda: *const c_int,
            vl: *const f64, vu: *const f64, il: *const c_int, iu: *const c_int, abstol: *const f64, m: *mut c_int, w: *mut f64,
            z: *mut f64, ldz: *const c_int, isuppz: *mut c_int, work: *mut f64, lwork: *const c_int, iwork: *mut c_int,
            liwork: *const c_int, info: *mut c_int,
        );
    }
    let upper = upper * (1.0 + 1.0e-12) + 1.0e-12;
    let mut matrix = a.iter().copied().collect::<Vec<_>>();
    let mut values = vec![0.0; rows];
    let mut vectors = vec![0.0; rows * rows];
    let mut support = vec![0 as c_int; 2 * rows];
    let (mut found, mut info) = (0, 0);
    let (mut work, mut integer_work) = (vec![0.0], vec![0 as c_int]);
    // The first call is the workspace query.
    for query in [true, false] {
        let (lwork, liwork) = if query { (-1, -1) } else { (work.len() as c_int, integer_work.len() as c_int) };
        // SAFETY: all buffers have the sizes DSYEVR documents for RANGE = V.
        unsafe {
            dsyevr_(
                &(b'V' as c_char), &(b'V' as c_char), &(b'U' as c_char), &n, matrix.as_mut_ptr(), &n, &lower, &upper, &0, &0,
                &0.0, &mut found, values.as_mut_ptr(), vectors.as_mut_ptr(), &n, support.as_mut_ptr(), work.as_mut_ptr(),
                &lwork, integer_work.as_mut_ptr(), &liwork, &mut info,
            );
        }
        if info != 0 {
            return Err(anyhow!("DSYEVR failed (info={info})"));
        }
        if query {
            work = vec![0.0; (work[0] as usize).max(26 * rows)];
            integer_work = vec![0; (integer_work[0] as usize).max(10 * rows)];
        }
    }
    let count = found as usize;
    values.truncate(count);
    vectors.truncate(count * rows);
    let vectors = Array2::from_shape_vec((rows, count).f(), vectors).map_err(|error| anyhow!("DSYEVR eigenvector layout failure: {error}"))?;
    Ok((Array1::from_vec(values), vectors))
}

#[cfg(any(feature = "openblas", feature = "intel-mkl"))]
fn symmetric_eigen_blas(
    a: &Array2<f64>,
    with_vectors: bool,
) -> Result<(Array1<f64>, Option<Array2<f64>>)> {
    let (rows, columns) = a.dim();
    if rows != columns {
        return Err(anyhow!("eigh_divide_conquer: matrix must be square"));
    }
    if rows == 0 {
        return Ok((
            Array1::zeros(0),
            with_vectors.then(|| Array2::zeros((0, 0))),
        ));
    }
    if rows > c_int::MAX as usize {
        return Err(anyhow!(
            "eigh_divide_conquer: matrix dimension exceeds LAPACK integer range"
        ));
    }

    extern "C" {
        fn dsyevd_(
            jobz: *const c_char,
            uplo: *const c_char,
            n: *const c_int,
            a: *mut f64,
            lda: *const c_int,
            w: *mut f64,
            work: *mut f64,
            lwork: *const c_int,
            iwork: *mut c_int,
            liwork: *const c_int,
            info: *mut c_int,
        );
    }

    // A symmetric row-major matrix has the same flat representation as its
    // column-major transpose, which is identical. LAPACK overwrites this copy
    // with column-major eigenvectors.
    let mut matrix = a.iter().copied().collect::<Vec<_>>();
    let mut eigenvalues = vec![0.0; rows];
    let n = rows as c_int;
    let jobz = if with_vectors { b'V' } else { b'N' } as c_char;
    let uplo = b'U' as c_char;
    let mut info = 0;
    let mut work_query = [0.0];
    let mut integer_query = [0];
    let query: c_int = -1;

    // Query the optimal workspace: JOBZ=N needs only linear storage, but
    // supplying the bare minimum can disable blocked tridiagonalization.
    // LAPACK does not access the matrices or change them during this query.
    unsafe {
        dsyevd_(
            &jobz,
            &uplo,
            &n,
            matrix.as_mut_ptr(),
            &n,
            eigenvalues.as_mut_ptr(),
            work_query.as_mut_ptr(),
            &query,
            integer_query.as_mut_ptr(),
            &query,
            &mut info,
        );
    }
    if info != 0
        || !work_query[0].is_finite()
        || work_query[0] < 1.0
        || work_query[0] > c_int::MAX as f64
        || integer_query[0] < 1
    {
        return Err(anyhow!("invalid DSYEVD workspace query (info={info})"));
    }
    let lwork = work_query[0].ceil() as c_int;
    let liwork = integer_query[0];
    let mut work = vec![0.0; lwork as usize];
    let mut integer_work = vec![0; liwork as usize];

    unsafe {
        dsyevd_(
            &jobz,
            &uplo,
            &n,
            matrix.as_mut_ptr(),
            &n,
            eigenvalues.as_mut_ptr(),
            work.as_mut_ptr(),
            &lwork,
            integer_work.as_mut_ptr(),
            &liwork,
            &mut info,
        );
    }
    if info < 0 {
        return Err(anyhow!("DSYEVD rejected argument {}", info.unsigned_abs()));
    }
    if info > 0 {
        return Err(anyhow!(
            "DSYEVD failed to converge; {} off-diagonal elements did not converge",
            info
        ));
    }

    let eigenvectors = if with_vectors {
        Some(
            Array2::from_shape_vec((rows, rows).f(), matrix)
                .map_err(|error| anyhow!("DSYEVD eigenvector layout failure: {error}"))?,
        )
    } else {
        None
    };
    Ok((Array1::from_vec(eigenvalues), eigenvectors))
}

pub fn invert_matrix(a: &mut [Vec<f64>]) -> Result<()> {
    let n = a.len();
    if n == 0 {
        return Err(anyhow!("empty matrix inversion"));
    }
    if a.iter().any(|row| row.len() != n) {
        return Err(anyhow!("matrix inversion requires a square matrix"));
    }
    let mut aug = vec![vec![0.0f64; 2 * n]; n];
    for i in 0..n {
        for j in 0..n {
            aug[i][j] = a[i][j];
        }
        aug[i][n + i] = 1.0;
    }
    for i in 0..n {
        let mut pivot = i;
        let mut max_val = aug[i][i].abs();
        for r in (i + 1)..n {
            let v = aug[r][i].abs();
            if v > max_val {
                max_val = v;
                pivot = r;
            }
        }
        if max_val < 1e-14 {
            return Err(anyhow!("matrix inversion failed (singular)"));
        }
        if pivot != i {
            aug.swap(i, pivot);
        }
        let diag = aug[i][i];
        for j in 0..2 * n {
            aug[i][j] /= diag;
        }
        for r in 0..n {
            if r == i {
                continue;
            }
            let factor = aug[r][i];
            if factor != 0.0 {
                for j in 0..2 * n {
                    aug[r][j] -= factor * aug[i][j];
                }
            }
        }
    }
    for i in 0..n {
        for j in 0..n {
            a[i][j] = aug[i][j + n];
        }
    }
    Ok(())
}

fn cholesky_lower_pure(matrix: &Array2<f64>) -> Result<Array2<f64>> {
    let (rows, columns) = matrix.dim();
    if rows != columns {
        return Err(anyhow!("Cholesky factorization requires a square matrix"));
    }
    let mut lower = Array2::<f64>::zeros((rows, rows));
    for row in 0..rows {
        for column in 0..=row {
            let mut value = matrix[(row, column)];
            for inner in 0..column {
                value -= lower[(row, inner)] * lower[(column, inner)];
            }
            if row == column {
                if !value.is_finite() || value <= 0.0 {
                    return Err(anyhow!(
                        "Cholesky factorization failed at diagonal {} with value {:.6e}",
                        row,
                        value
                    ));
                }
                lower[(row, column)] = value.sqrt();
            } else {
                lower[(row, column)] = value / lower[(column, column)];
            }
        }
    }
    Ok(lower)
}

fn solve_lower_matrix_pure(
    lower: &Array2<f64>,
    right_hand_sides: &Array2<f64>,
) -> Result<Array2<f64>> {
    let (rows, columns) = lower.dim();
    if rows != columns || right_hand_sides.nrows() != rows {
        return Err(anyhow!(
            "lower-triangular solve has inconsistent dimensions"
        ));
    }
    let mut solution = Array2::<f64>::zeros(right_hand_sides.dim());
    for column in 0..right_hand_sides.ncols() {
        for row in 0..rows {
            let mut value = right_hand_sides[(row, column)];
            for inner in 0..row {
                value -= lower[(row, inner)] * solution[(inner, column)];
            }
            let diagonal = lower[(row, row)];
            if !diagonal.is_finite() || diagonal.abs() <= f64::MIN_POSITIVE {
                return Err(anyhow!(
                    "singular lower-triangular matrix at diagonal {row}"
                ));
            }
            solution[(row, column)] = value / diagonal;
        }
    }
    Ok(solution)
}

fn solve_upper_matrix_pure(
    upper: &Array2<f64>,
    right_hand_sides: &Array2<f64>,
) -> Result<Array2<f64>> {
    let (rows, columns) = upper.dim();
    if rows != columns || right_hand_sides.nrows() != rows {
        return Err(anyhow!(
            "upper-triangular solve has inconsistent dimensions"
        ));
    }
    let mut solution = Array2::<f64>::zeros(right_hand_sides.dim());
    for column in 0..right_hand_sides.ncols() {
        for row in (0..rows).rev() {
            let mut value = right_hand_sides[(row, column)];
            for inner in row + 1..rows {
                value -= upper[(row, inner)] * solution[(inner, column)];
            }
            let diagonal = upper[(row, row)];
            if !diagonal.is_finite() || diagonal.abs() <= f64::MIN_POSITIVE {
                return Err(anyhow!(
                    "singular upper-triangular matrix at diagonal {row}"
                ));
            }
            solution[(row, column)] = value / diagonal;
        }
    }
    Ok(solution)
}

fn invert_array_pure(a: &Array2<f64>) -> Result<Array2<f64>> {
    let (nrows, ncols) = a.dim();
    if nrows != ncols {
        return Err(anyhow!("matrix inversion requires a square matrix"));
    }
    let n = nrows;
    let mut mat = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        for j in 0..n {
            mat[i][j] = a[(i, j)];
        }
    }
    invert_matrix(&mut mat)?;
    let mut out = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..n {
            out[(i, j)] = mat[i][j];
        }
    }
    Ok(out)
}

// ---- Small Vec/Vec<Vec> helpers -------------------------------------------------
// Why do these exist when we also use `ndarray::Array2` + `LinAlg`?
//
// - Parts of the codebase (older solvers, some SCF plumbing) represent matrices as
//   `Vec<Vec<f64>>` for simplicity and incremental development.
// - `ndarray::Array2` is the preferred representation for "real" linear algebra
//   (contiguous memory + optional BLAS/MKL acceleration via `LinAlg`), but converting
//   every call site is a bigger refactor.
// - These helpers centralize the small, commonly reimplemented kernels (matmul,
//   flatten/unflatten, symmetrize, small linear solves, vector ops) so we avoid
//   copy/paste linalg across modules and can audit/fix behavior in one place.
//
// If/when the remaining Vec<Vec> call sites are migrated to `Array2`, we can delete
// most of these helpers and route everything through `LinAlg`.

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

pub fn vec_norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

pub fn vec_add(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b.iter()).map(|(x, y)| x + y).collect()
}

pub fn vec_sub(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b.iter()).map(|(x, y)| x - y).collect()
}

pub fn scale_vec(a: &[f64], s: f64) -> Vec<f64> {
    a.iter().map(|v| v * s).collect()
}

pub fn transpose_vec2(a: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    let n = a.len();
    let m = a.first().map(|r| r.len()).unwrap_or(0);
    if a.iter().any(|r| r.len() != m) {
        return Err(anyhow!("transpose: ragged matrices not supported"));
    }
    let mut t = vec![vec![0.0; n]; m];
    for i in 0..n {
        for j in 0..m {
            t[j][i] = a[i][j];
        }
    }
    Ok(t)
}

pub fn matmul_vec2(a: &[Vec<f64>], b: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    let n = a.len();
    if n == 0 {
        return Ok(vec![]);
    }
    let k = a[0].len();
    if a.iter().any(|r| r.len() != k) {
        return Err(anyhow!("matmul: ragged matrices not supported"));
    }
    if b.len() != k {
        return Err(anyhow!(
            "matmul: dimension mismatch (a is {}x{}, b is {}x?)",
            n,
            k,
            b.len()
        ));
    }
    let m = b.first().map(|r| r.len()).unwrap_or(0);
    if b.iter().any(|r| r.len() != m) {
        return Err(anyhow!("matmul: ragged matrices not supported"));
    }

    let mut c = vec![vec![0.0; m]; n];
    for i in 0..n {
        for kk in 0..k {
            let aik = a[i][kk];
            for j in 0..m {
                c[i][j] += aik * b[kk][j];
            }
        }
    }
    Ok(c)
}

pub fn mat_vec(m: &[Vec<f64>], v: &[f64]) -> Result<Vec<f64>> {
    let n = m.len();
    if n == 0 {
        return Ok(vec![]);
    }
    if m.iter().any(|r| r.len() != n) {
        return Err(anyhow!("mat_vec: matrix must be square"));
    }
    if v.len() != n {
        return Err(anyhow!(
            "mat_vec: dimension mismatch (n={}, v={})",
            n,
            v.len()
        ));
    }
    let mut out = vec![0.0f64; n];
    for i in 0..n {
        out[i] = dot(&m[i], v);
    }
    Ok(out)
}

pub fn flatten_square(a: &[Vec<f64>]) -> Vec<f64> {
    let n = a.len();
    let mut out = Vec::with_capacity(n * n);
    for i in 0..n {
        for j in 0..n {
            out.push(a[i][j]);
        }
    }
    out
}

pub fn unflatten_square(a: &[f64], n: usize) -> Vec<Vec<f64>> {
    let mut out = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        for j in 0..n {
            out[i][j] = a[i * n + j];
        }
    }
    out
}

pub fn symmetrize_in_place_vec2(a: &mut [Vec<f64>]) -> Result<()> {
    let n = a.len();
    if n == 0 {
        return Ok(());
    }
    if a.iter().any(|r| r.len() != n) {
        return Err(anyhow!("symmetrize: matrix must be square"));
    }
    for i in 0..n {
        for j in 0..i {
            let v = 0.5 * (a[i][j] + a[j][i]);
            a[i][j] = v;
            a[j][i] = v;
        }
    }
    Ok(())
}

pub fn symmetrize_in_place_array2(a: &mut Array2<f64>) {
    let (n, m) = a.dim();
    if n == 0 || m == 0 {
        return;
    }
    for i in 0..n {
        for j in 0..i {
            let v = 0.5 * (a[(i, j)] + a[(j, i)]);
            a[(i, j)] = v;
            a[(j, i)] = v;
        }
    }
}

pub fn flatten_array2_row_major(a: &Array2<f64>) -> Vec<f64> {
    let (n, m) = a.dim();
    let mut out = Vec::with_capacity(n * m);
    for i in 0..n {
        for j in 0..m {
            out.push(a[(i, j)]);
        }
    }
    out
}

pub fn unflatten_square_array2(a: &[f64], n: usize) -> Result<Array2<f64>> {
    if a.len() != n * n {
        return Err(anyhow!(
            "unflatten_square_array2: expected len {}, got {}",
            n * n,
            a.len()
        ));
    }
    let mut out = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..n {
            out[(i, j)] = a[i * n + j];
        }
    }
    Ok(out)
}

pub fn trace_array2(a: &Array2<f64>) -> Result<f64> {
    let (n, m) = a.dim();
    if n != m {
        return Err(anyhow!("trace_array2: expected square matrix, got {n}x{m}"));
    }
    let mut acc = 0.0;
    for i in 0..n {
        acc += a[(i, i)];
    }
    Ok(acc)
}

/// Compute `trace(A*B)` without forming the matrix product:
/// `trace(A*B) = sum_{ij} A_ij * B_ji`.
pub fn trace_matmul_array2(a: &Array2<f64>, b: &Array2<f64>) -> Result<f64> {
    let (n, m) = a.dim();
    if n != m {
        return Err(anyhow!(
            "trace_matmul_array2: A must be square, got {n}x{m}"
        ));
    }
    if b.dim() != (n, n) {
        return Err(anyhow!(
            "trace_matmul_array2: dimension mismatch: A is {n}x{n}, B is {:?}",
            b.dim()
        ));
    }
    let mut acc = 0.0;
    for i in 0..n {
        for j in 0..n {
            acc += a[(i, j)] * b[(j, i)];
        }
    }
    Ok(acc)
}

pub fn solve_linear_system_array2(a: &Array2<f64>, b: &Array1<f64>) -> Result<Array1<f64>> {
    let (n, m) = a.dim();
    if n != m {
        return Err(anyhow!(
            "solve_linear_system_array2: A must be square, got {n}x{m}"
        ));
    }
    if b.len() != n {
        return Err(anyhow!(
            "solve_linear_system_array2: dimension mismatch: A is {n}x{n}, b has len {}",
            b.len()
        ));
    }
    // Reuse the existing robust Gauss-Jordan implementation.
    let mut a_vec = array2_to_vec2(a);
    let mut b_vec = b.to_vec();
    let x = gauss_jordan_solve(&mut a_vec, &mut b_vec)?;
    Ok(Array1::from(x))
}

/// Solve A x = b using Gauss-Jordan elimination with partial pivoting.
/// Mutates `a` and `b` and returns `x` on success.
pub fn gauss_jordan_solve(a: &mut [Vec<f64>], b: &mut [f64]) -> Result<Vec<f64>> {
    let n = b.len();
    if n == 0 {
        return Ok(vec![]);
    }
    if a.len() != n || a.iter().any(|r| r.len() != n) {
        return Err(anyhow!("gauss_jordan_solve: A must be nxn and match b"));
    }

    for i in 0..n {
        let mut pivot = i;
        let mut max = a[i][i].abs();
        for r in (i + 1)..n {
            let v = a[r][i].abs();
            if v > max {
                max = v;
                pivot = r;
            }
        }
        if max < 1e-14 {
            return Err(anyhow!("gauss_jordan_solve: linear system is singular"));
        }
        if pivot != i {
            a.swap(i, pivot);
            b.swap(i, pivot);
        }

        let diag = a[i][i];
        for j in i..n {
            a[i][j] /= diag;
        }
        b[i] /= diag;

        for r in 0..n {
            if r == i {
                continue;
            }
            let factor = a[r][i];
            for c in i..n {
                a[r][c] -= factor * a[i][c];
            }
            b[r] -= factor * b[i];
        }
    }
    Ok(b.to_vec())
}

pub fn vec2_to_array2(a: &[Vec<f64>]) -> Result<Array2<f64>> {
    let n = a.len();
    if n == 0 {
        return Ok(Array2::<f64>::zeros((0, 0)));
    }
    let m = a[0].len();
    if a.iter().any(|r| r.len() != m) {
        return Err(anyhow!("vec2_to_array2: ragged matrices not supported"));
    }
    let mut out = Array2::<f64>::zeros((n, m));
    for i in 0..n {
        for j in 0..m {
            out[(i, j)] = a[i][j];
        }
    }
    Ok(out)
}

pub fn array2_to_vec2(a: &Array2<f64>) -> Vec<Vec<f64>> {
    let (n, m) = a.dim();
    let mut out = vec![vec![0.0f64; m]; n];
    for i in 0..n {
        for j in 0..m {
            out[i][j] = a[(i, j)];
        }
    }
    out
}

/// Compute the commutator residual used in "Fock commutator" DIIS:
///   R = F P S - S P F
/// returned as a flattened vector (row-major).
///
/// This uses `ndarray::Array2` + `LinAlg::matmul` so it benefits from BLAS/MKL
/// when enabled, and remains correct for larger AO bases where the O(n^3) cost
/// dominates (conversion cost is O(n^2)).
pub fn commutator_error_vec2(f: &[Vec<f64>], p: &[Vec<f64>], s: &[Vec<f64>]) -> Result<Vec<f64>> {
    let linalg = LinAlg::new(Backend::Auto)?;
    let f_a = vec2_to_array2(f)?;
    let p_a = vec2_to_array2(p)?;
    let s_a = vec2_to_array2(s)?;

    let fp = linalg.matmul(&f_a, &p_a);
    let fps = linalg.matmul(&fp, &s_a);
    let sp = linalg.matmul(&s_a, &p_a);
    let spf = linalg.matmul(&sp, &f_a);

    let (n, m) = fps.dim();
    if spf.dim() != (n, m) {
        return Err(anyhow!("commutator_error_vec2: dimension mismatch"));
    }
    let mut out = Vec::with_capacity(n * m);
    for i in 0..n {
        for j in 0..m {
            out.push(fps[(i, j)] - spf[(i, j)]);
        }
    }
    Ok(out)
}

/// Array2 version of the "Fock commutator" DIIS residual:
///   R = F P S - S P F
/// returned as a flattened vector (row-major).
pub fn commutator_error_array2(
    linalg: &LinAlg,
    f: &Array2<f64>,
    p: &Array2<f64>,
    s: &Array2<f64>,
) -> Result<Vec<f64>> {
    let fp = linalg.matmul(f, p);
    let fps = linalg.matmul(&fp, s);
    let sp = linalg.matmul(s, p);
    let spf = linalg.matmul(&sp, f);
    Ok(flatten_array2_row_major(&(fps - spf)))
}

/// Pulay commutator residual transformed into the orthonormal AO basis.
///
/// The raw AO residual `F P S - S P F` carries the overlap metric, so a DIIS
/// least-squares problem built from it is solved in a distorted space. The
/// orthogonalizer `x` satisfies `x^T S x = I`, and `x^T (F P S - S P F) x` is
/// the orbital gradient itself. This is the residual other programs
/// extrapolate on and the one whose norm is a basis-independent convergence
/// measure.
pub fn orthonormal_commutator_error_array2(
    linalg: &LinAlg,
    f: &Array2<f64>,
    p: &Array2<f64>,
    s: &Array2<f64>,
    x: &Array2<f64>,
) -> Result<Vec<f64>> {
    let fp = linalg.matmul(f, p);
    let fps = linalg.matmul(&fp, s);
    let sp = linalg.matmul(s, p);
    let spf = linalg.matmul(&sp, f);
    let commutator = fps - spf;
    let left = linalg.matmul(&x.t().to_owned(), &commutator);
    Ok(flatten_array2_row_major(&linalg.matmul(&left, x)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, ShapeBuilder};

    #[test]
    fn rijk_cholesky_vector_matches_two_triangular_solves_in_both_layouts() {
        for n in [1, 3, 17, 68] {
            let entry = |(row, column): (usize, usize)| {
                if row == column {
                    1.5 + row as f64 * 0.013
                } else if row > column {
                    ((row * 17 + column * 7 + 1) as f64 * 0.19).sin() * 0.03
                } else {
                    // The unused triangle must not enter either solve.
                    100.0 + column as f64
                }
            };
            let row_major = Array2::from_shape_fn((n, n), entry);
            let column_major = Array2::from_shape_fn((n, n).f(), entry);
            assert!(row_major.is_standard_layout());
            assert!(column_major.t().is_standard_layout());
            let right = Array1::from_shape_fn(n, |i| (i as f64 * 0.37 + 0.1).cos());
            for backend in [Backend::Pure, Backend::Auto] {
                let algebra = LinAlg::new(backend).unwrap();
                // Reference deliberately retains the original two matrix solves.
                let right_matrix = right.clone().insert_axis(Axis(1));
                let first = algebra.solve_lower_matrix(&row_major, &right_matrix).unwrap();
                let reference = algebra
                    .solve_upper_matrix(&row_major.t().to_owned(), &first)
                    .unwrap();
                for lower in [&row_major, &column_major] {
                    let saved_factor = lower.to_owned();
                    let saved_right = right.clone();
                    let actual = algebra.solve_cholesky_vector(lower, &right).unwrap();
                    assert_eq!(lower, &saved_factor);
                    assert_eq!(right, saved_right);
                    for i in 0..n {
                        assert!(
                            (actual[i] - reference[(i, 0)]).abs() < 2e-12,
                            "n={n}, backend={backend:?}, component={i}"
                        );
                    }
                    // Independent residual using only the lower triangle.
                    let y = Array1::from_shape_fn(n, |i| {
                        (i..n).map(|j| lower[(j, i)] * actual[j]).sum::<f64>()
                    });
                    for i in 0..n {
                        let residual = (0..=i)
                            .map(|j| lower[(i, j)] * y[j])
                            .sum::<f64>() - right[i];
                        assert!(residual.abs() < 2e-12, "residual={residual:e}");
                    }
                }
            }
        }
    }

    #[test]
    fn rijk_cholesky_vector_handles_strided_storage_without_factor_copy() {
        let lower = Array2::from_shape_fn((8, 8), |(i, j)| {
            if i == j { 2.0 + i as f64 * 0.1 } else { (i + j) as f64 * 0.01 }
        }).slice_move(ndarray::s![..;2, ..;2]);
        let right = Array1::from_shape_fn(8, |i| 1.0 + i as f64 * 0.2)
            .slice_move(ndarray::s![..;2]);
        assert!(lower.as_slice_memory_order().is_none());
        assert!(right.as_slice().is_none());
        let reference_lower = lower.as_standard_layout().into_owned();
        let reference_right = Array2::from_shape_vec((4, 1), right.to_vec()).unwrap();
        let pure = LinAlg::new(Backend::Pure).unwrap();
        let first = pure.solve_lower_matrix(&reference_lower, &reference_right).unwrap();
        let reference = pure
            .solve_upper_matrix(&reference_lower.t().to_owned(), &first)
            .unwrap();
        for backend in [Backend::Pure, Backend::Auto] {
            let actual = LinAlg::new(backend).unwrap()
                .solve_cholesky_vector(&lower, &right).unwrap();
            for i in 0..4 {
                assert!((actual[i] - reference[(i, 0)]).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn rijk_cholesky_vector_validates_dimensions_and_diagonal() {
        for backend in [Backend::Pure, Backend::Auto] {
            let algebra = LinAlg::new(backend).unwrap();
            assert!(algebra.solve_cholesky_vector(
                &Array2::zeros((0, 0)), &Array1::zeros(0)
            ).unwrap().is_empty());
            assert!(algebra.solve_cholesky_vector(
                &Array2::zeros((2, 3)), &Array1::zeros(2)
            ).is_err());
            assert!(algebra.solve_cholesky_vector(
                &Array2::eye(2), &Array1::zeros(3)
            ).is_err());
            assert!(algebra.solve_cholesky_vector(
                &Array2::zeros((0, 0)), &array![1.0]
            ).is_err());
            for bad_diagonal in [0.0, -0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut lower = Array2::eye(2);
                lower[(1, 1)] = bad_diagonal;
                assert!(algebra.solve_cholesky_vector(&lower, &array![1.0, 2.0]).is_err());
            }
            for bad_rhs in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                assert!(algebra.solve_cholesky_vector(
                    &Array2::eye(2), &array![bad_rhs, 2.0]
                ).is_err());
            }
        }
    }

    #[test]
    fn rijk_right_triangular_solve_matches_known_solution_and_strided_fallback() {
        let mut lower = Array2::from_shape_fn((5, 5), |(i, j)| {
            if i == j {
                1.3 + i as f64
            } else if i > j {
                0.07 * (i + j + 1) as f64
            } else {
                0.0
            }
        });
        let expected = Array2::from_shape_fn((3, 5), |(i, j)| ((i * 5 + j) as f64 * 0.31).sin());
        let rhs = expected.dot(&lower.t());
        let backward_rhs = expected.dot(&lower);
        // Only the lower triangle belongs to the solve.
        for i in 0..5 {
            for j in i + 1..5 {
                lower[(i, j)] = f64::NAN;
            }
        }
        for backend in [Backend::Pure, Backend::Auto] {
            let algebra = LinAlg::new(backend).unwrap();
            let column_major = lower.t().as_standard_layout().into_owned().reversed_axes();
            for l in [lower.view(), column_major.view()] {
                for stride in [1, 2] {
                    let mut storage = Array2::zeros((3, 5 * stride));
                    let mut rows = storage.slice_mut(ndarray::s![.., ..;stride]);
                    rows.assign(&rhs);
                    algebra
                        .solve_lower_right_transpose_in_place(l, rows.view_mut())
                        .unwrap();
                    assert!((&rows - &expected).iter().all(|x| x.abs() < 2e-14));
                    rows.assign(&backward_rhs);
                    algebra
                        .solve_lower_right_in_place(l, rows.view_mut())
                        .unwrap();
                    assert!((&rows - &expected).iter().all(|x| x.abs() < 2e-14));
                }
            }
            let mut bad = lower.clone();
            bad[(0, 0)] = 0.0;
            assert!(algebra
                .solve_lower_right_transpose_in_place(bad.view(), rhs.clone().view_mut())
                .is_err());
            assert!(algebra
                .solve_lower_right_transpose_in_place(
                    lower.view(),
                    Array2::zeros((3, 4)).view_mut()
                )
                .is_err());
            assert!(algebra
                .solve_lower_right_transpose_in_place(
                    lower.view(),
                    Array2::zeros((0, 5)).view_mut()
                )
                .is_ok());
        }
    }

    #[test]
    fn rijk_left_transpose_solve_matches_known_solution_across_layouts() {
        let n = 9;
        let columns = 5;
        let lower = Array2::from_shape_fn((n, n), |(i, j)| {
            if i == j { 1.5 + i as f64 * 0.07 }
            else if i > j { ((i * 7 + j * 3 + 1) as f64).sin() * 0.03 }
            else { f64::NAN } // The unused upper triangle must not be read.
        });
        let column_major = lower.t().as_standard_layout().into_owned().reversed_axes();
        let strided = Array2::from_shape_fn((2 * n, 2 * n), |(i, j)| lower[(i / 2, j / 2)])
            .slice_move(ndarray::s![..;2, ..;2]);
        assert!(strided.as_slice_memory_order().is_none());
        let expected = Array2::from_shape_fn((n, columns), |(i, j)| ((i * 3 + j + 2) as f64).cos());
        let rhs = Array2::from_shape_fn((n, columns), |(i, j)| {
            (i..n).map(|k| lower[(k, i)] * expected[(k, j)]).sum::<f64>()
        });
        for backend in [Backend::Pure, Backend::Auto] {
            let algebra = LinAlg::new(backend).unwrap();
            for factor in [&lower, &column_major, &strided] {
                for layout in 0..3 {
                    let mut actual = match layout {
                        0 => rhs.clone(),
                        1 => rhs.t().as_standard_layout().into_owned().reversed_axes(),
                        _ => Array2::from_shape_fn((2 * n, 2 * columns), |(i, j)| rhs[(i / 2, j / 2)])
                            .slice_move(ndarray::s![..;2, ..;2]),
                    };
                    algebra.solve_lower_transpose_left_in_place(factor.view(), actual.view_mut()).unwrap();
                    assert!(actual.iter().zip(&expected).all(|(a, b)| (a - b).abs() < 1e-12),
                        "{backend:?}, RHS layout {layout}");
                }
            }
            algebra.solve_lower_transpose_left_in_place(
                Array2::zeros((0, 0)).view(), Array2::zeros((0, 3)).view_mut()).unwrap();
            assert!(algebra.solve_lower_transpose_left_in_place(
                lower.view(), Array2::zeros((n - 1, columns)).view_mut()).is_err());
            assert!(algebra.solve_lower_transpose_left_in_place(
                Array2::zeros((n, n + 1)).view(), rhs.clone().view_mut()).is_err());
            for bad in [0.0, f64::NAN, f64::INFINITY] {
                let mut invalid = lower.clone();
                invalid[(2, 2)] = bad;
                assert!(algebra.solve_lower_transpose_left_in_place(
                    invalid.view(), rhs.clone().view_mut()).is_err());
            }
        }
    }

    #[test]
    fn rijk_symmetric_eigenvalues_match_full_solver() {
        for backend in [Backend::Pure, Backend::Auto] {
            let linalg = LinAlg::new(backend).unwrap();
            for n in [1, 5, 17] {
                let matrix = Array2::from_shape_fn((n, n), |(i, j)| {
                    if i == j {
                        1.0 + i as f64 * 0.11
                    } else {
                        ((i + j + 1) as f64 * 0.37).sin() * 0.03
                    }
                });
                let (expected, _) = linalg.eigh_divide_conquer(&matrix).unwrap();
                let actual = linalg.symmetric_eigenvalues(&matrix).unwrap();
                assert!((&actual - &expected).iter().all(|x| x.abs() < 1e-11));
            }
            assert!(linalg
                .symmetric_eigenvalues(&Array2::zeros((2, 3)))
                .is_err());
        }
        #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
        {
            let linalg = LinAlg::new(Backend::Blas).unwrap();
            assert!(linalg
                .symmetric_eigenvalues(&Array2::zeros((0, 0)))
                .unwrap()
                .is_empty());
        }
    }

    #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
    #[test]
    fn divide_conquer_eigh_matches_existing_lapack_driver() {
        let matrix = Array2::from_shape_fn((12, 12), |(row, column)| {
            let (lower, upper) = if row >= column {
                (row, column)
            } else {
                (column, row)
            };
            if lower == upper {
                2.0 + lower as f64 * 0.13
            } else {
                ((lower * 17 + upper * 11 + 1) as f64 * 0.19).sin() * 0.1
            }
        });
        let linalg = LinAlg::new(Backend::Blas).unwrap();
        let (reference_values, _) = linalg.eigh(&matrix).unwrap();
        let (values, vectors) = linalg.eigh_divide_conquer(&matrix).unwrap();

        for (reference, actual) in reference_values.iter().zip(values.iter()) {
            assert!((reference - actual).abs() < 1.0e-12);
        }
        let product = matrix.dot(&vectors);
        for column in 0..values.len() {
            for row in 0..values.len() {
                let residual = product[(row, column)] - vectors[(row, column)] * values[column];
                assert!(residual.abs() < 1.0e-12);
            }
        }
    }

    #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
    #[test]
    fn factorized_generalized_eigh_satisfies_metric_problem() {
        let n = 12;
        let overlap = Array2::from_shape_fn((n, n), |(row, column)| {
            let (lower, upper) = if row >= column {
                (row, column)
            } else {
                (column, row)
            };
            if lower == upper {
                1.5 + lower as f64 * 0.03
            } else {
                ((lower * 13 + upper * 7 + 1) as f64 * 0.11).cos() * 0.015
            }
        });
        let hamiltonian = Array2::from_shape_fn((n, n), |(row, column)| {
            let (lower, upper) = if row >= column {
                (row, column)
            } else {
                (column, row)
            };
            if lower == upper {
                -1.2 + lower as f64 * 0.17
            } else {
                ((lower * 19 + upper * 5 + 3) as f64 * 0.07).sin() * 0.08
            }
        });

        let mut solver = FactorizedGeneralizedEigh::new(&overlap).unwrap();
        let (values, vectors) = solver.solve(&hamiltonian).unwrap();

        let hc = hamiltonian.dot(&vectors);
        let sc = overlap.dot(&vectors);
        for column in 0..n {
            for row in 0..n {
                let residual = hc[(row, column)] - sc[(row, column)] * values[column];
                assert!(residual.abs() < 2.0e-12, "residual={residual}");
            }
        }
        let metric_orthogonality = vectors.t().dot(&sc);
        for row in 0..n {
            for column in 0..n {
                let expected = usize::from(row == column) as f64;
                assert!((metric_orthogonality[(row, column)] - expected).abs() < 2.0e-12);
            }
        }

        // The factorization and LAPACK workspaces are reusable across SCF cycles.
        let (values_again, _) = solver.solve(&hamiltonian).unwrap();
        for (first, second) in values.iter().zip(values_again.iter()) {
            assert!((first - second).abs() < 1.0e-14);
        }
    }

    #[test]
    fn borrowed_view_matrix_products_match_for_blas_and_pure_backends() {
        let left = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        let right = array![[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]];
        let transposed_right = array![[1.0, 0.0, 1.0], [2.0, 1.0, 0.0]];
        let expected_product = array![[58.0, 64.0], [139.0, 154.0]];
        let expected_transposed_product = array![[4.0, 4.0], [10.0, 13.0]];

        for backend in [Backend::Pure, Backend::Auto] {
            let linear_algebra = LinAlg::new(backend).unwrap();
            let product = linear_algebra.matmul_views(left.view(), right.view());
            let transposed_product =
                linear_algebra.matmul_transpose_right_views(left.view(), transposed_right.view());
            assert_eq!(product, expected_product);
            assert_eq!(transposed_product, expected_transposed_product);
        }
    }
    #[test]
    fn large_nonsquare_transpose_right_product_matches_pure_backend() {
        let left = Array2::from_shape_fn((65, 96), |(row, column)| {
            ((row * 7 + column * 3) % 29) as f64 / 31.0
        });
        let right = Array2::from_shape_fn((47, 96), |(row, column)| {
            ((row * 5 + column * 11) % 37) as f64 / 41.0
        });

        let pure = LinAlg::new(Backend::Pure)
            .unwrap()
            .matmul_transpose_right_views(left.view(), right.view());
        let accelerated = LinAlg::new(Backend::Auto)
            .unwrap()
            .matmul_transpose_right_views(left.view(), right.view());

        for (reference, actual) in pure.iter().zip(accelerated.iter()) {
            let scale = reference.abs().max(1.0);
            assert!((reference - actual).abs() <= 1.0e-12 * scale);
        }
    }
}

/// `A B` through BLAS for either memory order of each factor.
///
/// `ndarray` hands a transposed factor to BLAS only when it is square and
/// otherwise uses its own single-threaded kernel, which makes `A^T B` of two
/// tall matrices run on one core. Inside a rayon worker the `ndarray` product
/// is kept, so that parallel callers do not start BLAS threads of their own.
pub(crate) fn threaded_product(a: ArrayView2<'_, f64>, b: ArrayView2<'_, f64>) -> Array2<f64> {
    #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
    {
        // Transposition flag and leading dimension of a contiguous-row or
        // contiguous-column matrix.
        let layout = |view: &ArrayView2<'_, f64>| {
            let (rows, columns) = view.dim();
            let (row, column) = (view.strides()[0], view.strides()[1]);
            if rows < 2 || columns < 2 {
                None
            } else if column == 1 && row >= columns as isize {
                Some((cblas_sys::CblasNoTrans, c_int::try_from(row).ok()?))
            } else if row == 1 && column >= rows as isize {
                Some((cblas_sys::CblasTrans, c_int::try_from(column).ok()?))
            } else {
                None
            }
        };
        let (m, k) = a.dim();
        let n = b.ncols();
        assert_eq!(k, b.nrows(), "matrix product dimensions do not match");
        let sizes = (c_int::try_from(m), c_int::try_from(n), c_int::try_from(k));
        if let (Some((trans_a, lda)), Some((trans_b, ldb)), (Ok(rows), Ok(columns), Ok(inner)), None) =
            (layout(&a), layout(&b), sizes, rayon::current_thread_index())
        {
            let mut result = Array2::<f64>::zeros((m, n));
            // SAFETY: `layout` checked the strides against the dimensions, all
            // sizes fit the BLAS integer, and `result` is a fresh row-major
            // `m x n` matrix that aliases neither factor.
            unsafe {
                cblas_sys::cblas_dgemm(
                    cblas_sys::CblasRowMajor,
                    trans_a,
                    trans_b,
                    rows,
                    columns,
                    inner,
                    1.0,
                    a.as_ptr(),
                    lda,
                    b.as_ptr(),
                    ldb,
                    0.0,
                    result.as_mut_ptr(),
                    columns,
                );
            }
            return result;
        }
    }
    a.dot(&b)
}

#[cfg(test)]
mod threaded_product_tests {
    use super::*;

    #[test]
    fn every_memory_order_gives_the_ndarray_product() {
        let matrix = |rows: usize, columns: usize, seed: f64| {
            Array2::from_shape_fn((rows, columns), |(i, j)| (seed + 3.1 * i as f64 + 1.7 * j as f64).sin())
        };
        let (a, b) = (matrix(23, 17, 0.3), matrix(17, 31, 0.9));
        let expected = a.dot(&b);
        let (at, bt) = (a.t().to_owned().as_standard_layout().into_owned(), b.t().to_owned().as_standard_layout().into_owned());
        for left in [a.view(), at.t()] {
            for right in [b.view(), bt.t()] {
                let found = threaded_product(left, right);
                assert!(found.iter().zip(&expected).all(|(x, y)| (x - y).abs() < 1e-12));
            }
        }
        let part = threaded_product(at.slice(ndarray::s![2..9, 1..20]).t(), at.slice(ndarray::s![2..9, ..]));
        let reference = at.slice(ndarray::s![2..9, 1..20]).t().dot(&at.slice(ndarray::s![2..9, ..]));
        assert!(part.iter().zip(&reference).all(|(x, y)| (x - y).abs() < 1e-12));
    }
}
