//! Where the time goes in a classical force evaluation.
//!
//! Switched on by `BEHEMOTH_PROFILE_MM=1` in the environment and otherwise a
//! single relaxed atomic load per kernel call. The counters are process-wide
//! atomics rather than fields on the system, because the interesting question
//! -- what fraction of a *step* is the force, and what fraction of the force
//! is each term -- spans the MD engine and the provider, which do not share a
//! struct. The report is printed by the dynamics driver when a run ends.
//!
//! This exists because `perf` is not available on every machine this runs
//! on, and guessing at the serial floor of a parallel code is how effort gets
//! spent in the wrong place.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

#[derive(Clone, Copy)]
pub enum Kernel {
    Qm = 0,
    Solvent = 1,
    CrossLj = 2,
    Ewald = 3,
    EwaldReal = 4,
    EwaldReciprocal = 5,
    DispersionTail = 6,
    Wall = 7,
    Evaluate = 8,
    Dynamics = 9,
    PmeSpread = 10,
    PmeFft = 11,
    PmeInterpolate = 12,
    PmeMeshSetup = 13,
    PmeInfluence = 14,
}

const COUNT: usize = 15;
const NAMES: [&str; COUNT] = [
    "QM region", "solvent force field", "solute-solvent LJ", "Ewald (total)", "  Ewald real space",
    "  Ewald reciprocal", "LJ tail", "wall", "whole evaluate()", "whole dynamics",
    "    PME spread", "    PME FFT (x2)", "    PME interpolate", "    PME mesh alloc+copy", "    PME influence apply",
];
static NANOS: [AtomicU64; COUNT] = [const { AtomicU64::new(0) }; COUNT];
static CALLS: [AtomicU64; COUNT] = [const { AtomicU64::new(0) }; COUNT];
static ENABLED: OnceLock<bool> = OnceLock::new();

pub fn enabled() -> bool {
    *ENABLED.get_or_init(|| std::env::var_os("BEHEMOTH_PROFILE_MM").is_some())
}

/// Runs `f`, charging its wall time to `kernel` when profiling is on.
#[inline]
pub fn timed<T>(kernel: Kernel, f: impl FnOnce() -> T) -> T {
    if !enabled() {
        return f();
    }
    let start = Instant::now();
    let out = f();
    NANOS[kernel as usize].fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
    CALLS[kernel as usize].fetch_add(1, Ordering::Relaxed);
    out
}

/// Charges an already-measured duration to `kernel` without counting a call.
pub fn charge(kernel: Kernel, elapsed: std::time::Duration) {
    NANOS[kernel as usize].fetch_add(elapsed.as_nanos() as u64, Ordering::Relaxed);
}

/// Prints the breakdown accumulated so far and resets it.
pub fn report() {
    if !enabled() {
        return;
    }
    let dynamics = NANOS[Kernel::Dynamics as usize].load(Ordering::Relaxed) as f64 * 1e-6;
    let evaluate = NANOS[Kernel::Evaluate as usize].load(Ordering::Relaxed) as f64 * 1e-6;
    println!("MM profile (BEHEMOTH_PROFILE_MM)");
    println!("  {:<22} {:>10} {:>12} {:>9}", "kernel", "calls", "total ms", "ms/call");
    for k in 0..COUNT {
        let calls = CALLS[k].load(Ordering::Relaxed);
        if calls == 0 {
            continue;
        }
        let ms = NANOS[k].load(Ordering::Relaxed) as f64 * 1e-6;
        println!("  {:<22} {:>10} {:>12.1} {:>9.3}", NAMES[k], calls, ms, ms / calls as f64);
    }
    if dynamics > 0.0 {
        println!(
            "  outside evaluate()      {:>10} {:>12.1}   (integrator, thermostat, constraints, trajectory I/O)",
            "", dynamics - evaluate
        );
    }
    for k in 0..COUNT {
        NANOS[k].store(0, Ordering::Relaxed);
        CALLS[k].store(0, Ordering::Relaxed);
    }
}
