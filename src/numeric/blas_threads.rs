//! Nested-BLAS-thread control for kernels that are already Rayon-parallel.
//!
//! A kernel that distributes work across Rayon workers and then calls a
//! threaded BLAS inside each worker asks for `rayon_workers * blas_threads`
//! operating-system threads on a machine that has far fewer cores. The
//! resulting oversubscription does not merely fail to help; it actively
//! slows the calculation down, because every BLAS call pays synchronization
//! and scheduling costs for helper threads that then contend with the other
//! Rayon workers for the same cores.
//!
//! The remedy is to pin BLAS to a single thread for the duration of such a
//! region, leaving all parallelism to Rayon, which is the layer that already
//! bounds concurrency against the memory budget and merges partials
//! deterministically.

/// Restores the previous BLAS thread count when it goes out of scope.
///
/// Acquire this on the calling thread *before* entering a Rayon region, not
/// inside each worker: the underlying BLAS setting is process-global rather
/// than thread-local, so setting it once around the whole region is both
/// correct and cheaper than setting it per worker.
///
/// When Rayon itself is running with a single worker there is no nesting to
/// avoid, so the guard deliberately does nothing and leaves whatever BLAS
/// thread count the caller configured in place.
#[derive(Debug)]
pub struct SingleThreadedBlas {
    previous_thread_count: Option<i32>,
}

impl SingleThreadedBlas {
    /// Pins BLAS to one thread when more than one Rayon worker is active.
    pub fn acquire() -> Self {
        if rayon::current_num_threads() <= 1 {
            return Self {
                previous_thread_count: None,
            };
        }
        Self {
            previous_thread_count: set_blas_thread_count(1),
        }
    }
}

impl Drop for SingleThreadedBlas {
    fn drop(&mut self) {
        if let Some(previous) = self.previous_thread_count {
            set_blas_thread_count(previous);
        }
    }
}

/// Temporarily limits BLAS to at most a chosen number of threads.
///
/// Unlike `SingleThreadedBlas`, this guard is intended for dense operations
/// that still benefit from a small BLAS team but regress when the process-wide
/// team becomes too large for the matrix. If the current setting is already
/// at or below the cap, acquiring the guard is a no-op.
#[derive(Debug)]
pub struct CappedBlasThreads {
    previous_thread_count: Option<i32>,
}

impl CappedBlasThreads {
    pub fn acquire(max_threads: i32) -> Self {
        let previous_thread_count = if max_threads < 1 {
            None
        } else {
            current_blas_thread_count()
                .filter(|&current| current > max_threads)
                .map(|current| {
                    set_blas_thread_count(max_threads);
                    current
                })
        };
        Self {
            previous_thread_count,
        }
    }
}

impl Drop for CappedBlasThreads {
    fn drop(&mut self) {
        if let Some(previous) = self.previous_thread_count {
            set_blas_thread_count(previous);
        }
    }
}

/// Sets the process-global BLAS thread count for the rest of the process.
///
/// This exists because the usual environment-variable route is unreliable
/// once the process is running: OpenBLAS reads `OPENBLAS_NUM_THREADS` when
/// its shared library is loaded, which happens before `main` starts, so a
/// program that sets that variable on itself at startup silently has no
/// effect and keeps whatever thread count it inherited. Benchmark harnesses
/// and drivers that must genuinely honor a requested core count should call
/// this instead of, or in addition to, setting the variable.
///
/// Returns the previous count when the backend exposes one. Has no effect on
/// backends that do not expose a thread-count setter.
pub fn set_process_blas_threads(threads: i32) -> Option<i32> {
    if threads < 1 {
        return None;
    }
    set_blas_thread_count(threads)
}

#[cfg(feature = "openblas")]
fn current_blas_thread_count() -> Option<i32> {
    extern "C" {
        fn openblas_get_num_threads() -> i32;
    }
    let current = unsafe { openblas_get_num_threads() };
    (current > 0).then_some(current)
}

#[cfg(not(feature = "openblas"))]
fn current_blas_thread_count() -> Option<i32> {
    None
}

/// Sets the process-global BLAS thread count, returning the previous value
/// when the backend exposes one.
#[cfg(feature = "openblas")]
fn set_blas_thread_count(threads: i32) -> Option<i32> {
    // OpenBLAS exposes both halves of this interface, so the previous value
    // can be read back and restored rather than guessed.
    extern "C" {
        fn openblas_get_num_threads() -> i32;
        fn openblas_set_num_threads(threads: i32);
    }
    // Safety: both symbols are plain integer accessors exported by the
    // OpenBLAS shared library this build links against, and neither takes a
    // pointer or retains state across the call.
    unsafe {
        let previous = openblas_get_num_threads();
        openblas_set_num_threads(threads);
        if previous > 0 {
            Some(previous)
        } else {
            None
        }
    }
}

/// Backends other than OpenBLAS are left untouched: without a matching
/// get/set pair there is no way to restore the caller's configuration
/// afterward, and silently clamping a setting that cannot be put back would
/// be worse than leaving the caller's own environment in charge.
#[cfg(not(feature = "openblas"))]
fn set_blas_thread_count(_threads: i32) -> Option<i32> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_restores_the_previous_thread_count() {
        // Whatever the ambient configuration is, acquiring and dropping the
        // guard must leave it exactly as it was found. This is checked
        // through the same accessor the guard itself uses, so it holds for
        // whichever backend the crate was built against.
        let before = current_thread_count_for_test();
        {
            let _guard = SingleThreadedBlas::acquire();
        }
        let after = current_thread_count_for_test();
        assert_eq!(before, after);
    }

    #[test]
    fn capped_guard_restores_the_previous_thread_count() {
        let before = current_thread_count_for_test();
        {
            let _guard = CappedBlasThreads::acquire(4);
        }
        let after = current_thread_count_for_test();
        assert_eq!(before, after);
    }

    #[cfg(feature = "openblas")]
    fn current_thread_count_for_test() -> Option<i32> {
        extern "C" {
            fn openblas_get_num_threads() -> i32;
        }
        unsafe { Some(openblas_get_num_threads()) }
    }

    #[cfg(not(feature = "openblas"))]
    fn current_thread_count_for_test() -> Option<i32> {
        None
    }
}
