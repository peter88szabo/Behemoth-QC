//! Shared memory-budget calculations for numerical kernels.
//!
//! The budget is a planning target supplied by the caller. It is not a global
//! allocator and it never changes numerical thresholds. Kernels use it to
//! decide whether an intermediate is retained in core, how large a tile may
//! be, and how many independent worker scratch areas can be active at once.

use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{anyhow, bail, Result};

/// Default memory target used by method option structures.
///
/// This is an ordinary user-overridable default, not a hidden per-kernel cap.
/// It is the fallback value returned by `default_max_memory_mb` when
/// `BEHEMOTH_MAX_MEMORY_MB` is not set; test code that must stay independent
/// of the environment uses this constant directly instead.
pub const DEFAULT_MAX_MEMORY_MB: usize = 1024;

/// Returns the memory target every method's `Default` implementation uses,
/// so one environment variable controls RHF, MP2, RI-MP2, and DFT calculations
/// alike without editing each method's options struct individually.
///
/// `BEHEMOTH_MAX_MEMORY_MB` is read once per process and cached, exactly like
/// the existing `BEHEMOTH_RAYON_TASKS_PER_THREAD` and
/// `BEHEMOTH_BENCHMARK_THREADS` environment overrides used elsewhere in this
/// crate. An unset or unparsable value falls back to `DEFAULT_MAX_MEMORY_MB`.
/// Any option struct's field can still be set explicitly afterward to
/// override this shared default for one particular calculation.
pub fn default_max_memory_mb() -> usize {
    let cached = MAX_MEMORY_MB.load(Ordering::Relaxed);
    if cached != UNRESOLVED {
        return cached;
    }
    let resolved = std::env::var("BEHEMOTH_MAX_MEMORY_MB")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&value| value > 0)
        .unwrap_or(DEFAULT_MAX_MEMORY_MB);
    MAX_MEMORY_MB.store(resolved, Ordering::Relaxed);
    resolved
}

/// Sets the process-wide memory target, overriding both the environment and
/// [`DEFAULT_MAX_MEMORY_MB`].
///
/// This is what the `max_memory` input keyword and the `--max-memory` flag
/// call, so one setting covers SCF and post-SCF memory estimates.
///
/// # Call it before the calculation starts
///
/// The budget is read when a kernel decides whether an intermediate fits in
/// core. Setting it afterwards changes nothing that has already been planned,
/// which is why the command line applies it before the molecule is built.
pub fn set_max_memory_mb(megabytes: usize) -> Result<()> {
    if megabytes == 0 {
        bail!(
            "the memory budget must be at least 1 MB; a zero budget leaves every kernel with \
             no room for even one tile"
        );
    }
    MAX_MEMORY_MB.store(megabytes, Ordering::Relaxed);
    Ok(())
}

/// Sentinel for "the environment has not been consulted yet".
///
/// Zero is safe as the sentinel precisely because [`set_max_memory_mb`]
/// rejects it, so a resolved budget can never collide with it.
const UNRESOLVED: usize = 0;

/// The resolved budget, cached so the environment is parsed once.
///
/// An [`OnceLock`] would express the caching more directly but cannot be
/// re-set, and the command line has to be able to override a value the
/// environment already supplied.
static MAX_MEMORY_MB: AtomicUsize = AtomicUsize::new(UNRESOLVED);

/// Binary megabytes are used because array storage is counted in bytes.
const BYTES_PER_MEBIBYTE: usize = 1024 * 1024;

/// Validated memory target shared by integral and correlation kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryBudget {
    max_memory_mb: usize,
    max_bytes: usize,
}

impl MemoryBudget {
    /// Converts a method input in MiB into checked byte counts.
    pub fn from_megabytes(max_memory_mb: usize) -> Result<Self> {
        if max_memory_mb == 0 {
            bail!("max_memory_mb must be greater than zero");
        }
        let max_bytes = max_memory_mb
            .checked_mul(BYTES_PER_MEBIBYTE)
            .ok_or_else(|| anyhow!("max_memory_mb is too large for this platform"))?;
        Ok(Self {
            max_memory_mb,
            max_bytes,
        })
    }

    /// Returns the original method input.
    pub const fn max_memory_mb(self) -> usize {
        self.max_memory_mb
    }

    /// Returns the complete planning target in bytes.
    pub const fn max_bytes(self) -> usize {
        self.max_bytes
    }

    /// Returns bytes left after mandatory shared allocations.
    pub const fn remaining_after(self, shared_bytes: usize) -> usize {
        self.max_bytes.saturating_sub(shared_bytes)
    }

    /// Limits worker-private buffers without changing the requested Rayon pool.
    ///
    /// At least one worker is returned so a low-memory calculation can fall
    /// back to a serial blocked path. Callers must separately verify that one
    /// scratch area actually fits when that is required for correctness.
    pub fn affordable_workers(
        self,
        requested_workers: usize,
        shared_bytes: usize,
        scratch_bytes_per_worker: usize,
    ) -> usize {
        let requested_workers = requested_workers.max(1);
        if scratch_bytes_per_worker == 0 {
            return requested_workers;
        }
        let available = self.remaining_after(shared_bytes);
        (available / scratch_bytes_per_worker)
            .max(1)
            .min(requested_workers)
    }

    /// Chooses a positive tile length from the bytes available per worker.
    pub fn tile_length(
        self,
        total_items: usize,
        bytes_per_item: usize,
        workers: usize,
        shared_bytes: usize,
        fixed_scratch_bytes_per_worker: usize,
        preferred_items: usize,
    ) -> usize {
        if total_items == 0 {
            return 0;
        }
        if bytes_per_item == 0 {
            return total_items.min(preferred_items.max(1));
        }
        let per_worker = self.remaining_after(shared_bytes) / workers.max(1);
        let variable_bytes = per_worker.saturating_sub(fixed_scratch_bytes_per_worker);
        (variable_bytes / bytes_per_item)
            .max(1)
            .min(total_items)
            .min(preferred_items.max(1))
    }
}

/// Checked byte count for a dense array of elements.
pub fn array_bytes<T>(elements: usize) -> Option<usize> {
    elements.checked_mul(std::mem::size_of::<T>())
}

/// Checked packed eightfold ERI storage for a given AO dimension.
pub fn packed_eri_bytes(number_of_aos: usize) -> Option<usize> {
    let pairs = number_of_aos
        .checked_mul(number_of_aos.checked_add(1)?)?
        .checked_div(2)?;
    let values = pairs.checked_mul(pairs.checked_add(1)?)?.checked_div(2)?;
    array_bytes::<f64>(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_limits_workers_and_tiles() {
        let budget = MemoryBudget::from_megabytes(1).unwrap();
        assert_eq!(budget.affordable_workers(8, 0, 256 * 1024), 4);
        assert_eq!(budget.tile_length(1000, 1024, 4, 0, 128 * 1024, 512), 128);
    }

    #[test]
    fn packed_eri_size_matches_small_space() {
        assert_eq!(packed_eri_bytes(2), Some(6 * 8));
    }

    /// The budget is process-wide, so a test that moves it must not run
    /// beside another that reads it.
    static BUDGET_GUARD: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn a_zero_memory_budget_is_rejected() {
        let _guard = BUDGET_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let before = default_max_memory_mb();
        assert!(
            set_max_memory_mb(0).is_err(),
            "a zero budget would make every kernel's tile arithmetic divide by zero"
        );
        assert_eq!(
            default_max_memory_mb(),
            before,
            "a rejected budget must leave the previous one in place"
        );
    }

    #[test]
    fn setting_the_budget_changes_what_kernels_plan_against() {
        let _guard = BUDGET_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let before = default_max_memory_mb();

        set_max_memory_mb(7).unwrap();
        assert_eq!(default_max_memory_mb(), 7);
        // The value must survive a second read: the resolution is cached, and
        // a careless implementation re-reads the environment and loses it.
        assert_eq!(default_max_memory_mb(), 7);

        set_max_memory_mb(before).unwrap();
        assert_eq!(default_max_memory_mb(), before);
    }
}
