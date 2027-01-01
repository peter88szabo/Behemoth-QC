//! Isolated, spherical-cutoff FFT Poisson kernel (energy experiments).
//!
//! Input is charge per mesh node, not density. The Fourier kernel is
//! 4*pi*(1-cos(k*R))/k^2, with the finite limit 2*pi*R^2 at k=0.
//! Use R=L/2 and keep sources AND targets within a sphere of radius <L/4:
//! all physical separations see 1/r and periodic images lie beyond the cutoff.
//! This is the isolated-kernel strategy also exposed by OpenMX's Poisson
//! routine, implemented independently through FFTW's public API.
use anyhow::{ensure, Context, Result};
use rayon::prelude::*;
use std::{
    ffi::{c_int, c_uint, c_void},
    ptr::NonNull,
    sync::{Mutex, OnceLock},
};

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Complex {
    re: f64,
    im: f64,
}

/// FFTW guru dimensions use element strides (complex elements for Complex).
#[repr(C)]
struct FftDimension {
    n: c_int,
    input_stride: c_int,
    output_stride: c_int,
}

// Versioned runtime linkage keeps this opt-in experiment usable without a
// development symlink. No new dependency is imposed on normal builds.
#[link(name = "libfftw3.so.3", kind = "dylib", modifiers = "+verbatim")]
extern "C" {
    fn fftw_plan_dft_r2c_3d(
        n0: c_int,
        n1: c_int,
        n2: c_int,
        input: *mut f64,
        output: *mut Complex,
        flags: c_uint,
    ) -> *mut c_void;
    fn fftw_plan_dft_c2r_3d(
        n0: c_int,
        n1: c_int,
        n2: c_int,
        input: *mut Complex,
        output: *mut f64,
        flags: c_uint,
    ) -> *mut c_void;
    fn fftw_plan_r2r_3d(
        n0: c_int,
        n1: c_int,
        n2: c_int,
        input: *mut f64,
        output: *mut f64,
        kind0: c_int,
        kind1: c_int,
        kind2: c_int,
        flags: c_uint,
    ) -> *mut c_void;
    #[cfg(test)]
    fn fftw_plan_dft_3d(
        n0: c_int,
        n1: c_int,
        n2: c_int,
        input: *mut Complex,
        output: *mut Complex,
        sign: c_int,
        flags: c_uint,
    ) -> *mut c_void;
    fn fftw_execute(plan: *const c_void);
    fn fftw_destroy_plan(plan: *mut c_void);
    fn fftw_plan_guru_dft_r2c(
        rank: c_int,
        dims: *const FftDimension,
        howmany_rank: c_int,
        howmany: *const FftDimension,
        input: *mut f64,
        output: *mut Complex,
        flags: c_uint,
    ) -> *mut c_void;
    fn fftw_plan_guru_dft_c2r(
        rank: c_int,
        dims: *const FftDimension,
        howmany_rank: c_int,
        howmany: *const FftDimension,
        input: *mut Complex,
        output: *mut f64,
        flags: c_uint,
    ) -> *mut c_void;
    fn fftw_plan_guru_dft(
        rank: c_int,
        dims: *const FftDimension,
        howmany_rank: c_int,
        howmany: *const FftDimension,
        input: *mut Complex,
        output: *mut Complex,
        sign: c_int,
        flags: c_uint,
    ) -> *mut c_void;
}
static PLANNER: Mutex<()> = Mutex::new(());

#[link(
    name = "libfftw3_threads.so.3",
    kind = "dylib",
    modifiers = "+verbatim"
)]
extern "C" {
    fn fftw_init_threads() -> c_int;
    fn fftw_plan_with_nthreads(nthreads: c_int);
    fn fftw_threads_set_callback(
        callback: extern "C" fn(
            unsafe extern "C" fn(*mut c_void) -> *mut c_void,
            *mut c_void,
            usize,
            c_int,
            *mut c_void,
        ),
        data: *mut c_void,
    );
}

// FFTW's documented callback dispatches its independent jobs through the
// existing Rayon pool, without a second pthread/OpenMP worker pool. FFTW owns
// the job records until this synchronous callback returns. A Rust panic at
// this extern-C boundary aborts rather than unwinding into FFTW.
extern "C" fn rayon_fft_jobs(
    work: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
    jobdata: *mut c_void,
    element_size: usize,
    jobs: c_int,
    _data: *mut c_void,
) {
    let address = jobdata as usize;
    (0..jobs as usize).into_par_iter().for_each(|i| unsafe {
        // SAFETY: FFTW guarantees one disjoint job record per index and that
        // its work function may execute these records concurrently.
        work((address as *mut u8).add(element_size * i).cast());
    });
}

/// Called only under PLANNER; initialization/callback configuration happens
/// once and is never changed while other plans may be executing.
fn configure_threads(threads: usize) -> Result<()> {
    static INITIALIZED: OnceLock<bool> = OnceLock::new();
    let initialized = *INITIALIZED.get_or_init(|| unsafe {
        if fftw_init_threads() == 0 {
            return false;
        }
        fftw_threads_set_callback(rayon_fft_jobs, std::ptr::null_mut());
        true
    });
    ensure!(initialized, "FFTW thread initialization failed");
    unsafe { fftw_plan_with_nthreads(threads.min(c_int::MAX as usize) as c_int) };
    Ok(())
}

/// Rayon-backed real-data FFTW plans retain two fixed buffer allocations.
/// Only the nonredundant half spectrum is stored. Out-of-place transforms keep
/// real-space indexing unchanged (no row padding in charge deposit/gather).
/// Moving the Rust object does not move either allocation; plans die first.
pub struct IsolatedFftPoisson {
    shape: [usize; 3],
    spacing: f64,
    buffer: Vec<f64>,
    spectrum: Vec<Complex>,
    kernel: FourierKernel,
    forward: NonNull<c_void>,
    backward: NonNull<c_void>,
    pruned: Option<SupportPrunedPlans>,
}

/// z/y/x forward, followed by x/y/z inverse. Buffers stay owned by the solver.
struct SupportPrunedPlans {
    plans: [NonNull<c_void>; 6],
    width: [usize; 3],
}

impl Drop for SupportPrunedPlans {
    fn drop(&mut self) {
        let _lock = PLANNER.lock().unwrap_or_else(|e| e.into_inner());
        for plan in &self.plans {
            unsafe { fftw_destroy_plan(plan.as_ptr()) };
        }
    }
}

enum FourierKernel {
    Real(Vec<f64>),
    Complex(Vec<Complex>),
}

impl IsolatedFftPoisson {
    pub fn new(n: usize, spacing: f64, max_bytes: usize) -> Result<Self> {
        let mut solver = Self::allocate([n; 3], spacing, max_bytes, false)?;
        let kernel_start = std::time::Instant::now();
        let half = n / 2 + 1;
        let mut kernel = vec![0.0; solver.spectrum.len()];
        fill_analytic_kernel(&mut kernel, [n, n, half], n, spacing);
        solver.kernel = FourierKernel::Real(kernel);
        if std::env::var_os("BEHEMOTH_NAO_PROFILE").is_some() {
            eprintln!(
                "NAO FFT setup kernel: {n}^3 analytic {:.6}s",
                kernel_start.elapsed().as_secs_f64()
            );
        }
        Ok(solver)
    }

    fn storage_bytes(shape: [usize; 3], complex_kernel: bool) -> Result<usize> {
        let count = shape
            .iter()
            .try_fold(1usize, |n, &m| n.checked_mul(m))
            .context("FFT grid size overflow")?;
        let spectral_count = shape[0]
            .checked_mul(shape[1])
            .and_then(|s| s.checked_mul(shape[2] / 2 + 1))
            .context("FFT spectrum size overflow")?;
        count
            .checked_mul(8)
            .and_then(|real| {
                spectral_count
                    .checked_mul(if complex_kernel { 32 } else { 24 })
                    .and_then(|spec| real.checked_add(spec))
            })
            .context("FFT storage overflow")
    }

    fn allocate(
        shape: [usize; 3],
        spacing: f64,
        max_bytes: usize,
        complex_kernel: bool,
    ) -> Result<Self> {
        ensure!(
            shape.iter().all(|&n| n >= 4 && n <= c_int::MAX as usize)
                && spacing.is_finite()
                && spacing > 0.0,
            "invalid FFT dimension or spacing"
        );
        let bytes = Self::storage_bytes(shape, complex_kernel)?;
        ensure!(
            bytes <= max_bytes,
            "FFT kernel needs {bytes} bytes, budget is {max_bytes}"
        );
        let allocation_start = std::time::Instant::now();
        let mut buffer = vec![0.0; shape.iter().product()];
        let mut spectrum = vec![Complex::default(); shape[0] * shape[1] * (shape[2] / 2 + 1)];
        let allocation_seconds = allocation_start.elapsed().as_secs_f64();
        let planning_start = std::time::Instant::now();
        let _lock = PLANNER.lock().unwrap_or_else(|e| e.into_inner());
        configure_threads(rayon::current_num_threads())?;
        // SAFETY: Nx*Ny*Nz real and Nx*Ny*(Nz/2+1) repr(C) complex values,
        // matching FFTW's out-of-place 3-D real-data layout. ESTIMATE (64)
        // preserves initial data. Both allocations remain fixed for plan life.
        let forward = NonNull::new(unsafe {
            fftw_plan_dft_r2c_3d(
                shape[0] as c_int,
                shape[1] as c_int,
                shape[2] as c_int,
                buffer.as_mut_ptr(),
                spectrum.as_mut_ptr(),
                64,
            )
        })
        .context("FFTW forward planning failed")?;
        let backward = match NonNull::new(unsafe {
            fftw_plan_dft_c2r_3d(
                shape[0] as c_int,
                shape[1] as c_int,
                shape[2] as c_int,
                spectrum.as_mut_ptr(),
                buffer.as_mut_ptr(),
                64,
            )
        }) {
            Some(p) => p,
            None => {
                unsafe {
                    fftw_destroy_plan(forward.as_ptr());
                }
                anyhow::bail!("FFTW backward planning failed");
            }
        };
        if std::env::var_os("BEHEMOTH_NAO_PROFILE").is_some() {
            eprintln!(
                "NAO FFT setup buffers: {shape:?} allocation {allocation_seconds:.6}s plans {:.6}s",
                planning_start.elapsed().as_secs_f64()
            );
        }
        Ok(Self {
            shape,
            spacing,
            buffer,
            spectrum,
            kernel: FourierKernel::Real(Vec::new()),
            forward,
            backward,
            pruned: None,
        })
    }

    /// Private support contract: charge and all queried targets lie within
    /// [0,width) after Hartree stencil relocation. Ordinary public/cropped
    /// constructors keep full transforms unless this is explicitly enabled.
    pub(super) fn enable_support_pruning(&mut self, width: [usize; 3]) -> Result<bool> {
        ensure!(
            width.iter().zip(self.shape).all(|(&w, n)| w > 0 && w <= n),
            "invalid pruned FFT support"
        );
        if let Some(plans) = &self.pruned {
            ensure!(plans.width == width, "pruned FFT support cannot change");
            return Ok(true);
        }
        let [nx, ny, nz] = self.shape;
        let half = nz / 2 + 1;
        let real_plane = ny * nz;
        let complex_plane = ny * half;
        if [real_plane, complex_plane]
            .iter()
            .any(|&s| s > c_int::MAX as usize)
        {
            return Ok(false);
        }
        let dim = |n: usize, input_stride: usize, output_stride: usize| FftDimension {
            n: n as c_int,
            input_stride: input_stride as c_int,
            output_stride: output_stride as c_int,
        };
        let z = [dim(nz, 1, 1)];
        let z_forward_lines = [
            dim(width[0], real_plane, complex_plane),
            dim(width[1], nz, half),
        ];
        let z_backward_lines = [
            dim(width[0], complex_plane, real_plane),
            dim(width[1], half, nz),
        ];
        let y = [dim(ny, half, half)];
        let y_lines = [dim(width[0], complex_plane, complex_plane), dim(half, 1, 1)];
        let x = [dim(nx, complex_plane, complex_plane)];
        let x_lines = [dim(ny, half, half), dim(half, 1, 1)];
        let real = self.buffer.as_mut_ptr();
        let complex = self.spectrum.as_mut_ptr();
        let _lock = PLANNER.lock().unwrap_or_else(|e| e.into_inner());
        configure_threads(rayon::current_num_threads())?;
        // SAFETY: z uses separate real and half-complex buffers, with their
        // respective row/plane strides. x/y are in-place complex transforms
        // of disjoint lines. Every addressed element is within the fixed
        // allocations. ESTIMATE leaves their contents intact during planning.
        let raw = unsafe {
            [
                fftw_plan_guru_dft_r2c(
                    1,
                    z.as_ptr(),
                    2,
                    z_forward_lines.as_ptr(),
                    real,
                    complex,
                    64,
                ),
                fftw_plan_guru_dft(1, y.as_ptr(), 2, y_lines.as_ptr(), complex, complex, -1, 64),
                fftw_plan_guru_dft(1, x.as_ptr(), 2, x_lines.as_ptr(), complex, complex, -1, 64),
                fftw_plan_guru_dft(1, x.as_ptr(), 2, x_lines.as_ptr(), complex, complex, 1, 64),
                fftw_plan_guru_dft(1, y.as_ptr(), 2, y_lines.as_ptr(), complex, complex, 1, 64),
                fftw_plan_guru_dft_c2r(
                    1,
                    z.as_ptr(),
                    2,
                    z_backward_lines.as_ptr(),
                    complex,
                    real,
                    64,
                ),
            ]
        };
        if raw.iter().any(|p| p.is_null()) {
            // Clean partial creation under the already-held planner lock;
            // the ordinary plans remain available and buffers are unchanged.
            for ptr in raw.into_iter().filter(|p| !p.is_null()) {
                unsafe { fftw_destroy_plan(ptr) };
            }
            return Ok(false);
        }
        self.pruned = Some(SupportPrunedPlans {
            plans: raw.map(|p| NonNull::new(p).expect("validated FFTW plan")),
            width,
        });
        Ok(true)
    }

    /// Construct an even-grid cropped kernel directly from its independent
    /// spectral octant. Avoid allocating/planning the unused full-grid solver.
    /// None requests the ordinary full-grid/cropping fallback.
    pub(super) fn cropped_even(
        n: usize,
        spacing: f64,
        width: [usize; 3],
        max_bytes: usize,
    ) -> Result<Option<Self>> {
        ensure!(n >= 4 && n <= c_int::MAX as usize, "invalid FFT dimension");
        ensure!(spacing.is_finite() && spacing > 0.0, "invalid FFT spacing");
        ensure!(
            width.iter().all(|&w| w > 0 && w <= n),
            "invalid FFT support width"
        );
        if n % 2 != 0 {
            return Ok(None);
        }
        let shape = width.map(|w| next_fast_size(2 * w - 1));
        let full_count = n.checked_pow(3).context("FFT grid size overflow")?;
        let cropped_count = shape
            .iter()
            .try_fold(1usize, |a, &b| a.checked_mul(b))
            .context("FFT crop size overflow")?;
        if cropped_count >= full_count {
            return Ok(None);
        }
        let half = n / 2 + 1;
        let count = half.checked_pow(3).context("FFT cosine size overflow")?;
        let octant_bytes = count
            .checked_mul(8)
            .context("FFT cosine storage overflow")?;
        let bytes = Self::storage_bytes(shape, true)?
            .checked_add(octant_bytes)
            .context("FFT peak storage overflow")?;
        if bytes > max_bytes {
            return Ok(None);
        }
        let mut cropped = Self::allocate(shape, spacing, max_bytes - octant_bytes, true)?;
        let start = std::time::Instant::now();
        let mut octant = vec![0.0; count];
        fill_analytic_kernel(&mut octant, [half; 3], n, spacing);
        let analytic_seconds = start.elapsed().as_secs_f64();
        let start = std::time::Instant::now();
        if !inverse_cosine_3d(&mut octant, half)? {
            return Ok(None);
        }
        let inverse_seconds = start.elapsed().as_secs_f64();
        let start = std::time::Instant::now();
        cropped.embed_discrete_kernel(n, width, |x, y, z| {
            octant[(x.min(n - x) * half + y.min(n - y)) * half + z.min(n - z)]
        });
        let embedding_seconds = start.elapsed().as_secs_f64();
        let start = std::time::Instant::now();
        cropped.finish_cropped_kernel();
        if std::env::var_os("BEHEMOTH_NAO_PROFILE").is_some() {
            eprintln!("NAO FFT setup direct cosine: {half}^3 scratch {octant_bytes} bytes analytic {analytic_seconds:.6}s inverse {inverse_seconds:.6}s embedding {embedding_seconds:.6}s finalize {:.6}s",
                start.elapsed().as_secs_f64());
        }
        Ok(Some(cropped))
    }

    /// Embed the CURRENT discrete Green function into a smaller rectangular
    /// linear convolution. This does not evaluate a different analytic kernel.
    /// Only offsets needed between source/target nodes in `width` are retained.
    /// None means the original solver is preferable or the peak budget is tight.
    /// The original solver remains usable after this setup operation.
    pub fn cropped(&mut self, width: [usize; 3], max_bytes: usize) -> Result<Option<Self>> {
        let n = self.shape[0];
        ensure!(
            self.shape == [n; 3] && matches!(self.kernel, FourierKernel::Real(_)),
            "cropping requires the original cubic analytic kernel"
        );
        ensure!(
            width.iter().all(|&w| w > 0 && w <= n),
            "invalid FFT support width"
        );
        let shape = width.map(|w| next_fast_size(2 * w - 1));
        let original_bytes = Self::storage_bytes(self.shape, false)?;
        let cropped_bytes = Self::storage_bytes(shape, true)?;
        if shape.iter().product::<usize>() >= self.buffer.len()
            || original_bytes
                .checked_add(cropped_bytes)
                .context("FFT peak storage overflow")?
                > max_bytes
        {
            return Ok(None);
        }
        let mut cropped = Self::allocate(shape, self.spacing, max_bytes - original_bytes, true)?;
        // Inverse(K_N) is the original node-to-node kernel, including its
        // original volume normalization. No additional 1/N factor here.
        let FourierKernel::Real(kernel) = &self.kernel else {
            unreachable!()
        };
        let mut mark = std::time::Instant::now();
        let mut tick = || {
            let seconds = mark.elapsed().as_secs_f64();
            mark = std::time::Instant::now();
            seconds
        };
        self.spectrum
            .par_iter_mut()
            .zip(kernel)
            .for_each(|(value, &k)| {
                *value = Complex { re: k, im: 0.0 };
            });
        let spectrum_seconds = tick();
        let spare_bytes = max_bytes - original_bytes - cropped_bytes;
        if !self.inverse_even_kernel_for_setup(spare_bytes)? {
            self.inverse_kernel_for_setup()?;
        }
        let full_inverse_seconds = tick();
        let source = &self.buffer;
        cropped.embed_discrete_kernel(n, width, |x, y, z| source[(x * n + y) * n + z]);
        let embedding_seconds = tick();
        cropped.finish_cropped_kernel();
        let finalize_seconds = tick();
        if std::env::var_os("BEHEMOTH_NAO_PROFILE").is_some() {
            eprintln!("NAO FFT setup crop: spectrum {spectrum_seconds:.6}s full_inverse {full_inverse_seconds:.6}s embedding {embedding_seconds:.6}s finalize {finalize_seconds:.6}s (includes compact forward)");
        }
        Ok(Some(cropped))
    }

    fn embed_discrete_kernel<F>(&mut self, n: usize, width: [usize; 3], value: F)
    where
        F: Fn(usize, usize, usize) -> f64 + Sync,
    {
        let shape = self.shape;
        let reach = width.map(|w| w as isize - 1);
        self.buffer
            .par_chunks_mut(shape[1] * shape[2])
            .enumerate()
            .for_each(|(ix, slab)| {
                let x = if ix <= reach[0] as usize {
                    ix as isize
                } else {
                    ix as isize - shape[0] as isize
                };
                if x.abs() > reach[0] {
                    return;
                }
                let sx = x.rem_euclid(n as isize) as usize;
                for y in -reach[1]..=reach[1] {
                    let sy = y.rem_euclid(n as isize) as usize;
                    let dy = y.rem_euclid(shape[1] as isize) as usize;
                    for z in -reach[2]..=reach[2] {
                        let sz = z.rem_euclid(n as isize) as usize;
                        let dz = z.rem_euclid(shape[2] as isize) as usize;
                        slab[dy * shape[2] + dz] = value(sx, sy, sz);
                    }
                }
            });
    }

    fn finish_cropped_kernel(&mut self) {
        unsafe {
            fftw_execute(self.forward.as_ptr());
        }
        let normalization = 1.0 / self.buffer.len() as f64;
        self.kernel = FourierKernel::Complex(
            self.spectrum
                .par_iter()
                .map(|z| Complex {
                    re: z.re * normalization,
                    im: z.im * normalization,
                })
                .collect(),
        );
        self.clear();
    }

    /// The analytic spectrum is independently even in all three axes. For
    /// even N, its inverse DFT is exactly a DCT-I of the (N/2+1)^3 octant,
    /// reflected into the other octants. FFTW REDFT00 is unnormalized, with
    /// logical length 2*(m-1)=N: no new scale factor or continuum approximation.
    /// Keep the ordinary inverse for odd grids or a tight peak memory budget.
    fn inverse_even_kernel_for_setup(&mut self, max_scratch_bytes: usize) -> Result<bool> {
        let n = self.shape[0];
        if self.shape != [n; 3] || n % 2 != 0 {
            return Ok(false);
        }
        let FourierKernel::Real(kernel) = &self.kernel else {
            return Ok(false);
        };
        let half = n / 2 + 1;
        let count = half.checked_pow(3).context("FFT cosine size overflow")?;
        let bytes = count
            .checked_mul(8)
            .context("FFT cosine storage overflow")?;
        if bytes > max_scratch_bytes {
            return Ok(false);
        }
        let start = std::time::Instant::now();
        let mut octant = vec![0.0; count];
        octant
            .par_chunks_mut(half * half)
            .enumerate()
            .for_each(|(x, slab)| {
                for y in 0..half {
                    let source = (x * n + y) * half;
                    slab[y * half..(y + 1) * half].copy_from_slice(&kernel[source..source + half]);
                }
            });
        let preparation_seconds = start.elapsed().as_secs_f64();
        let start = std::time::Instant::now();
        if !inverse_cosine_3d(&mut octant, half)? {
            return Ok(false);
        }
        let transform_seconds = start.elapsed().as_secs_f64();
        let start = std::time::Instant::now();
        self.buffer
            .par_chunks_mut(n * n)
            .enumerate()
            .for_each(|(x, slab)| {
                let sx = x.min(n - x);
                for y in 0..n {
                    let sy = y.min(n - y);
                    let source = &octant[(sx * half + sy) * half..];
                    for z in 0..n {
                        slab[y * n + z] = source[z.min(n - z)];
                    }
                }
            });
        if std::env::var_os("BEHEMOTH_NAO_PROFILE").is_some() {
            eprintln!(
                "NAO FFT setup cosine: {half}^3 scratch {bytes} bytes preparation {preparation_seconds:.6}s transform {transform_seconds:.6}s mirror {:.6}s",
                start.elapsed().as_secs_f64()
            );
        }
        Ok(true)
    }

    /// The original large odd-sized mesh is transformed only once to obtain
    /// its discrete kernel. FFTW's estimated threaded plan can be much slower
    /// here (375^3: 4.03 s on eight threads vs 0.94 s on one). Use a temporary
    /// serial inverse for this setup operation ONLY. Both retained SCF plans
    /// remain threaded, including the full-mesh fallback when cropping is not
    /// possible. No additional real/spectral arrays are allocated.
    fn inverse_kernel_for_setup(&mut self) -> Result<()> {
        if rayon::current_num_threads() == 1 {
            unsafe { fftw_execute(self.backward.as_ptr()) };
            return Ok(());
        }
        let plan = {
            let _lock = PLANNER.lock().unwrap_or_else(|e| e.into_inner());
            // Thread support was initialized when these buffers were created.
            unsafe { fftw_plan_with_nthreads(1) };
            let plan = NonNull::new(unsafe {
                fftw_plan_dft_c2r_3d(
                    self.shape[0] as c_int,
                    self.shape[1] as c_int,
                    self.shape[2] as c_int,
                    self.spectrum.as_mut_ptr(),
                    self.buffer.as_mut_ptr(),
                    64,
                )
            });
            unsafe {
                fftw_plan_with_nthreads(
                    rayon::current_num_threads().min(c_int::MAX as usize) as c_int
                )
            };
            plan.context("FFTW setup-only inverse planning failed")?
        };
        // SAFETY: same fixed, correctly sized buffers as the retained inverse;
        // ESTIMATE planning preserves their data and &mut self excludes races.
        unsafe { fftw_execute(plan.as_ptr()) };
        let _lock = PLANNER.lock().unwrap_or_else(|e| e.into_inner());
        unsafe { fftw_destroy_plan(plan.as_ptr()) };
        Ok(())
    }

    pub fn dimensions(&self) -> [usize; 3] {
        self.shape
    }
    pub fn spacing(&self) -> f64 {
        self.spacing
    }
    pub fn clear(&mut self) {
        self.buffer
            .par_chunks_mut(32768)
            .for_each(|chunk| chunk.fill(0.0));
    }
    pub(super) fn nodes_mut(&mut self) -> &mut [f64] {
        &mut self.buffer
    }
    pub(super) fn nodes(&self) -> &[f64] {
        &self.buffer
    }
    pub fn add_charge(&mut self, index: usize, charge: f64) {
        self.buffer[index] += charge;
    }
    pub fn potential(&self, index: usize) -> f64 {
        self.buffer[index]
    }
    pub fn solve(&mut self) {
        let profile = std::env::var_os("BEHEMOTH_NAO_PROFILE").is_some();
        let start = profile.then(std::time::Instant::now);
        // SAFETY: plans retain pointers into both fixed allocations; &mut
        // excludes concurrency. The inverse may destroy the half spectrum:
        // the following forward transform overwrites it entirely.
        if let Some(pruned) = &self.pruned {
            // Uncomputed zero lines must not retain a previous solve's data.
            self.spectrum
                .par_iter_mut()
                .for_each(|z| *z = Complex::default());
            for plan in &pruned.plans[..3] {
                unsafe { fftw_execute(plan.as_ptr()) };
            }
        } else {
            unsafe { fftw_execute(self.forward.as_ptr()) };
        }
        let forward_seconds = start.map_or(0.0, |s| s.elapsed().as_secs_f64());
        let start = profile.then(std::time::Instant::now);
        match &self.kernel {
            FourierKernel::Real(kernel) => {
                self.spectrum
                    .par_iter_mut()
                    .zip(kernel)
                    .for_each(|(value, &k)| {
                        value.re *= k;
                        value.im *= k;
                    });
            }
            FourierKernel::Complex(kernel) => {
                self.spectrum
                    .par_iter_mut()
                    .zip(kernel)
                    .for_each(|(value, &k)| {
                        let re = value.re * k.re - value.im * k.im;
                        value.im = value.re * k.im + value.im * k.re;
                        value.re = re;
                    });
            }
        }
        let kernel_seconds = start.map_or(0.0, |s| s.elapsed().as_secs_f64());
        let start = profile.then(std::time::Instant::now);
        if let Some(pruned) = &self.pruned {
            // After x inverse only width.x positions are needed; after y
            // inverse only width.y positions. No Fourier modes are truncated.
            for plan in &pruned.plans[3..] {
                unsafe { fftw_execute(plan.as_ptr()) };
            }
        } else {
            unsafe { fftw_execute(self.backward.as_ptr()) };
        }
        if let Some(start) = start {
            let inverse_seconds = start.elapsed().as_secs_f64();
            eprintln!("NAO FFT solve stages: forward {forward_seconds:.6}s kernel {kernel_seconds:.6}s inverse {inverse_seconds:.6}s");
        }
    }
}

fn fill_analytic_kernel(kernel: &mut [f64], shape: [usize; 3], n: usize, spacing: f64) {
    let length = n as f64 * spacing;
    let radius = 0.5 * length;
    let kstep = 2.0 * std::f64::consts::PI / length;
    // Charge deposition already contributes dx^3. The unnormalized inverse
    // therefore needs division by the original volume, not by the crop volume.
    let factor = 4.0 * std::f64::consts::PI / length.powi(3);
    let frequency = |i: usize| {
        if i <= n / 2 {
            i as f64
        } else {
            i as f64 - n as f64
        }
    };
    kernel
        .par_chunks_mut(shape[1] * shape[2])
        .enumerate()
        .for_each(|(x, slab)| {
            for y in 0..shape[1] {
                for z in 0..shape[2] {
                    let k2 = kstep
                        * kstep
                        * (frequency(x).powi(2) + frequency(y).powi(2) + frequency(z).powi(2));
                    slab[y * shape[2] + z] = if k2 == 0.0 {
                        0.5 * factor * radius * radius
                    } else {
                        factor * (1.0 - (k2.sqrt() * radius).cos()) / k2
                    };
                }
            }
        });
}

fn inverse_cosine_3d(octant: &mut [f64], half: usize) -> Result<bool> {
    debug_assert_eq!(octant.len(), half.pow(3));
    let plan = {
        let _lock = PLANNER.lock().unwrap_or_else(|e| e.into_inner());
        // The estimated threaded DCT-I plan was slower on the 181^3 octant.
        // Only this one-off transform is serial; all retained SCF plans keep
        // their original Rayon worker count.
        configure_threads(1)?;
        // SAFETY: fixed half^3 allocation, in-place FFTW REDFT00 (3), ESTIMATE
        // (64) preserves input. The allocation outlives execution/destruction.
        let plan = NonNull::new(unsafe {
            fftw_plan_r2r_3d(
                half as c_int,
                half as c_int,
                half as c_int,
                octant.as_mut_ptr(),
                octant.as_mut_ptr(),
                3,
                3,
                3,
                64,
            )
        });
        unsafe {
            fftw_plan_with_nthreads(rayon::current_num_threads().min(c_int::MAX as usize) as c_int)
        };
        plan
    };
    let Some(plan) = plan else { return Ok(false) };
    unsafe { fftw_execute(plan.as_ptr()) };
    let _lock = PLANNER.lock().unwrap_or_else(|e| e.into_inner());
    unsafe { fftw_destroy_plan(plan.as_ptr()) };
    Ok(true)
}

fn next_fast_size(mut n: usize) -> usize {
    n = n.max(4);
    loop {
        let mut rest = n;
        for factor in [2, 3, 5] {
            while rest % factor == 0 {
                rest /= factor;
            }
        }
        if rest == 1 {
            return n;
        }
        n += 1;
    }
}

impl Drop for IsolatedFftPoisson {
    fn drop(&mut self) {
        // Destroy support plans before their buffers, outside the full-plan
        // lock because SupportPrunedPlans owns its own planner-lock scope.
        drop(self.pruned.take());
        let _lock = PLANNER.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            fftw_destroy_plan(self.forward.as_ptr());
            fftw_destroy_plan(self.backward.as_ptr());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn support_pruned_transforms_match_full_on_reused_rectangular_grids() {
        for threads in [1, 8] {
            rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                for (n, width, cropped) in [
                    (9, [1, 1, 1], false),
                    (15, [5, 4, 6], true),
                    (16, [6, 5, 4], true),
                    (20, [8, 4, 7], true),
                ] {
                    let make = || {
                        let mut full = IsolatedFftPoisson::new(n, 0.3, 4 * 1024 * 1024).unwrap();
                        if cropped {
                            full.cropped(width, 4 * 1024 * 1024).unwrap().unwrap()
                        } else { full }
                    };
                    let mut full = make();
                    let mut pruned = make();
                    assert!(pruned.enable_support_pruning(width).unwrap());
                    assert!(pruned.enable_support_pruning(width).unwrap());
                    assert!(pruned.enable_support_pruning([0, 1, 1]).is_err());
                    let shape = full.dimensions();
                    for pass in 0..3 {
                        full.clear();
                        pruned.clear();
                        pruned.spectrum.fill(Complex { re: 321.0, im: -45.0 });
                        for x in 0..width[0] {
                            for y in 0..width[1] {
                                for z in 0..width[2] {
                                    let index = (x * shape[1] + y) * shape[2] + z;
                                    let q = (0.173 * (index + pass + 1) as f64).sin()
                                        - 0.13 * (0.37 * index as f64).cos();
                                    full.add_charge(index, q);
                                    pruned.add_charge(index, q);
                                }
                            }
                        }
                        full.solve();
                        pruned.solve();
                        for x in 0..width[0] {
                            for y in 0..width[1] {
                                for z in 0..width[2] {
                                    let index = (x * shape[1] + y) * shape[2] + z;
                                    let expected = full.potential(index);
                                    let actual = pruned.potential(index);
                                    assert!(actual.is_finite());
                                    assert!((actual - expected).abs() < 3e-11 * expected.abs().max(1.0),
                                        "threads={threads}, n={n}, width={width:?}, pass={pass}, index={index}: {actual} vs {expected}");
                                }
                            }
                        }
                    }
                }
            });
        }
    }

    #[test]
    fn cosine_setup_matches_full_inverse_on_even_meshes() {
        for threads in [1, 8] {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    for n in [8, 16, 20, 64] {
                        let mut solver = IsolatedFftPoisson::new(n, 0.3, 32 * 1024 * 1024).unwrap();
                        let FourierKernel::Real(kernel) = &solver.kernel else {
                            unreachable!()
                        };
                        for (z, &k) in solver.spectrum.iter_mut().zip(kernel) {
                            *z = Complex { re: k, im: 0.0 };
                        }
                        solver.inverse_kernel_for_setup().unwrap();
                        let expected = solver.buffer.clone();
                        assert!(solver
                            .inverse_even_kernel_for_setup(32 * 1024 * 1024)
                            .unwrap());
                        for (&actual, &reference) in solver.buffer.iter().zip(&expected) {
                            assert!(actual.is_finite());
                            assert!(
                                (actual - reference).abs() < 2e-12 * reference.abs().max(1.0),
                                "threads={threads}, n={n}: {actual} vs {reference}"
                            );
                        }
                    }
                });
        }
    }

    #[test]
    fn cosine_setup_preserves_buffer_on_odd_or_memory_fallback() {
        for n in [15, 16] {
            let mut solver = IsolatedFftPoisson::new(n, 0.3, 4 * 1024 * 1024).unwrap();
            solver.buffer.fill(1.25);
            let budget = if n % 2 == 0 { 0 } else { 4 * 1024 * 1024 };
            assert!(!solver.inverse_even_kernel_for_setup(budget).unwrap());
            assert!(solver.buffer.iter().all(|&value| value == 1.25));
        }
        // Cropping still works with precisely enough memory for its two
        // retained solvers, even though the cosine scratch does not fit.
        let n = 16;
        let width = [4, 5, 6];
        let shape = width.map(|w| next_fast_size(2 * w - 1));
        let budget = IsolatedFftPoisson::storage_bytes([n; 3], false).unwrap()
            + IsolatedFftPoisson::storage_bytes(shape, true).unwrap();
        let mut original = IsolatedFftPoisson::new(n, 0.3, budget).unwrap();
        let mut fallback = original.cropped(width, budget).unwrap().unwrap();
        let mut cosine = original
            .cropped(width, budget + 1024 * 1024)
            .unwrap()
            .unwrap();
        fallback.clear();
        cosine.clear();
        for (i, (a, b)) in fallback
            .buffer
            .iter_mut()
            .zip(&mut cosine.buffer)
            .enumerate()
        {
            *a = (i as f64 * 0.17).sin();
            *b = *a;
        }
        fallback.solve();
        cosine.solve();
        for (&a, &b) in fallback.buffer.iter().zip(&cosine.buffer) {
            assert!(a.is_finite() && b.is_finite());
            assert!((a - b).abs() < 2e-11 * b.abs().max(1.0));
        }
    }

    #[test]
    fn fft_rayon_transforms_match_serial_on_reused_grids() {
        let mut reference: Option<Vec<f64>> = None;
        for threads in [1, 4, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let actual = pool.install(|| {
                let mut values = Vec::new();
                for n in [63, 64] {
                    let mut solver = IsolatedFftPoisson::new(n, 0.3, 32 * 1024 * 1024).unwrap();
                    for pass in 0..2 {
                        solver.clear();
                        for (i, v) in solver.nodes_mut().iter_mut().enumerate() {
                            *v = ((i + 71 * pass) as f64 * 0.019).sin();
                        }
                        solver.solve();
                        values.extend(solver.nodes().iter().step_by(97).copied());
                    }
                }
                values
            });
            if let Some(expected) = &reference {
                for (&a, &b) in actual.iter().zip(expected) {
                    assert!((a - b).abs() < 2e-11 * b.abs().max(1.0));
                }
            } else {
                reference = Some(actual);
            }
        }
    }

    #[test]
    fn cropped_fft_matches_original_at_all_support_targets() {
        for (n, width) in [(15, [5, 4, 6]), (16, [6, 5, 4]), (20, [8, 4, 7])] {
            let mut original = IsolatedFftPoisson::new(n, 0.3, 4 * 1024 * 1024).unwrap();
            let mut compact = original.cropped(width, 4 * 1024 * 1024).unwrap().unwrap();
            let mut direct =
                IsolatedFftPoisson::cropped_even(n, 0.3, width, 4 * 1024 * 1024).unwrap();
            assert_eq!(direct.is_some(), n % 2 == 0);
            let shape = compact.dimensions();
            let origin = [2, 3, 4];
            for pass in 0..2 {
                let mut charges = vec![0.0; n * n * n];
                compact.clear();
                if let Some(direct) = &mut direct {
                    direct.clear();
                }
                for x in 0..width[0] {
                    for y in 0..width[1] {
                        for z in 0..width[2] {
                            let i = (x * width[1] + y) * width[2] + z;
                            let q =
                                (0.173 * (i + pass) as f64).sin() + 0.13 * (0.37 * i as f64).cos();
                            charges[((x + origin[0]) * n + y + origin[1]) * n + z + origin[2]] = q;
                            compact.add_charge((x * shape[1] + y) * shape[2] + z, q);
                            if let Some(direct) = &mut direct {
                                direct.add_charge((x * shape[1] + y) * shape[2] + z, q);
                            }
                        }
                    }
                }
                // Full complex oracle uses an independently formed analytic
                // kernel, not the cropped or original half-spectrum arrays.
                let expected = complex_reference(n, 0.3, &charges);
                compact.solve();
                if let Some(direct) = &mut direct {
                    direct.solve();
                }
                original.clear();
                for (i, &q) in charges.iter().enumerate() {
                    original.add_charge(i, q);
                }
                original.solve();
                for x in 0..width[0] {
                    for y in 0..width[1] {
                        for z in 0..width[2] {
                            let i = ((x + origin[0]) * n + y + origin[1]) * n + z + origin[2];
                            let actual = compact.potential((x * shape[1] + y) * shape[2] + z);
                            if let Some(direct) = &direct {
                                let v = direct.potential((x * shape[1] + y) * shape[2] + z);
                                assert!(v.is_finite());
                                assert!(
                                    (v - expected[i]).abs() < 3e-11 * expected[i].abs().max(1.0)
                                );
                            }
                            assert!(
                                (actual - expected[i]).abs() < 3e-11 * expected[i].abs().max(1.0),
                                "n={n}, width={width:?}, target={x},{y},{z}: {actual} vs {}",
                                expected[i]
                            );
                            assert!(
                                (original.potential(i) - expected[i]).abs()
                                    < 3e-11 * expected[i].abs().max(1.0)
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn direct_cosine_crop_respects_its_smaller_peak_budget() {
        let n = 16;
        let width = [4, 5, 6];
        let shape = width.map(|w| next_fast_size(2 * w - 1));
        let bytes =
            IsolatedFftPoisson::storage_bytes(shape, true).unwrap() + (n / 2 + 1usize).pow(3) * 8;
        assert!(bytes < IsolatedFftPoisson::storage_bytes([n; 3], false).unwrap());
        assert!(IsolatedFftPoisson::cropped_even(n, 0.3, width, bytes - 1)
            .unwrap()
            .is_none());
        assert!(IsolatedFftPoisson::cropped_even(n, 0.3, width, bytes)
            .unwrap()
            .is_some());
        assert!(IsolatedFftPoisson::cropped_even(n, 0.3, [0, 5, 6], bytes).is_err());
        assert!(
            IsolatedFftPoisson::cropped_even(n, 0.3, [n; 3], 4 * 1024 * 1024)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn cropped_fft_respects_peak_budget_and_keeps_full_fallback() {
        let bytes = IsolatedFftPoisson::storage_bytes([16; 3], false).unwrap();
        let mut original = IsolatedFftPoisson::new(16, 0.3, bytes).unwrap();
        assert!(original.cropped([4, 5, 6], bytes).unwrap().is_none());
        assert!(original
            .cropped([16; 3], 4 * 1024 * 1024)
            .unwrap()
            .is_none());
        assert!(original.cropped([0, 4, 5], 4 * 1024 * 1024).is_err());
        assert!(original.cropped([17, 4, 5], 4 * 1024 * 1024).is_err());
        assert!(original
            .cropped([4, 5, 6], 4 * 1024 * 1024)
            .unwrap()
            .is_some());
    }

    // Independent full-complex implementation retained only as a numerical
    // oracle. In particular, do not derive its full kernel from the half array.
    fn complex_reference(n: usize, spacing: f64, charges: &[f64]) -> Vec<f64> {
        let mut data: Vec<_> = charges.iter().map(|&re| Complex { re, im: 0.0 }).collect();
        let _lock = PLANNER.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: fixed repr(C) N^3 buffer; plans are destroyed before data.
        let forward = unsafe {
            fftw_plan_dft_3d(
                n as c_int,
                n as c_int,
                n as c_int,
                data.as_mut_ptr(),
                data.as_mut_ptr(),
                -1,
                64,
            )
        };
        assert!(!forward.is_null());
        let backward = unsafe {
            fftw_plan_dft_3d(
                n as c_int,
                n as c_int,
                n as c_int,
                data.as_mut_ptr(),
                data.as_mut_ptr(),
                1,
                64,
            )
        };
        if backward.is_null() {
            unsafe {
                fftw_destroy_plan(forward);
            }
            panic!("complex reference inverse planning failed");
        }
        unsafe {
            fftw_execute(forward);
        }
        let length = n as f64 * spacing;
        let radius = length / 2.0;
        let factor = 4.0 * std::f64::consts::PI / length.powi(3);
        let step = 2.0 * std::f64::consts::PI / length;
        let frequency = |i: usize| {
            if i <= n / 2 {
                i as f64
            } else {
                i as f64 - n as f64
            }
        };
        for x in 0..n {
            for y in 0..n {
                for z in 0..n {
                    let k2 = step
                        * step
                        * (frequency(x).powi(2) + frequency(y).powi(2) + frequency(z).powi(2));
                    let kernel = if k2 == 0.0 {
                        0.5 * factor * radius * radius
                    } else {
                        factor * (1.0 - (k2.sqrt() * radius).cos()) / k2
                    };
                    let value = &mut data[(x * n + y) * n + z];
                    value.re *= kernel;
                    value.im *= kernel;
                }
            }
        }
        unsafe {
            fftw_execute(backward);
            fftw_destroy_plan(forward);
            fftw_destroy_plan(backward);
        }
        data.into_iter().map(|z| z.re).collect()
    }

    #[test]
    fn real_fft_matches_complex_for_odd_even_and_reused_grids() {
        for n in [9, 10, 15, 16] {
            let mut fft = IsolatedFftPoisson::new(n, 0.3, 1024 * 1024).unwrap();
            for pass in 0..2 {
                let charges: Vec<f64> = (0..n * n * n)
                    .map(|i| (0.173 * (i + pass) as f64).sin() + 0.1 * (0.237 * i as f64).cos())
                    .collect();
                let expected = complex_reference(n, 0.3, &charges);
                fft.clear();
                for (i, &q) in charges.iter().enumerate() {
                    fft.add_charge(i, q);
                }
                fft.solve();
                for (i, &reference) in expected.iter().enumerate() {
                    assert!(
                        (fft.potential(i) - reference).abs() < 2e-11 * reference.abs().max(1.0),
                        "n={n}, pass={pass}, i={i}: {} vs {reference}",
                        fft.potential(i)
                    );
                }
            }
        }
    }

    #[test]
    fn isolated_fft_gaussian_charge_has_correct_potential_and_self_energy() {
        let n = 64;
        let h: f64 = 0.4;
        let alpha: f64 = 0.7;
        let mut fft = IsolatedFftPoisson::new(n, h, 64 * 1024 * 1024).unwrap();
        let mut charges = vec![0.0; n * n * n];
        for x in 0..n {
            for y in 0..n {
                for z in 0..n {
                    let r2 = [x, y, z]
                        .iter()
                        .map(|&i| ((i as f64 - n as f64 / 2.0) * h).powi(2))
                        .sum::<f64>();
                    let q =
                        h.powi(3) * (alpha / std::f64::consts::PI).powf(1.5) * (-alpha * r2).exp();
                    let index = (x * n + y) * n + z;
                    fft.add_charge(index, q);
                    charges[index] = q;
                }
            }
        }
        fft.solve();
        let v0 = fft.potential(((n / 2) * n + n / 2) * n + n / 2);
        let energy: f64 = charges
            .iter()
            .enumerate()
            .map(|(i, &q)| 0.5 * q * fft.potential(i))
            .sum();
        let exact_v = 2.0 * (alpha / std::f64::consts::PI).sqrt();
        let exact_e = (alpha / (2.0 * std::f64::consts::PI)).sqrt();
        assert!((v0 - exact_v).abs() < 1e-8, "potential {v0} != {exact_v}");
        assert!(
            (energy - exact_e).abs() < 1e-8,
            "energy {energy} != {exact_e}"
        );
    }
    #[test]
    fn fft_rejects_storage_over_budget() {
        assert!(IsolatedFftPoisson::new(256, 0.2, 1024).is_err());
    }
}
