//! Wall time spent in GW during one run of the program.
//!
//! Every GW driver holds a [`GwClock`] while it works. Drivers call each other,
//! so only the outermost guard adds its time.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

static DEPTH: AtomicUsize = AtomicUsize::new(0);
static NANOSECONDS: AtomicU64 = AtomicU64::new(0);

#[must_use = "the clock runs until the guard is dropped"]
pub(crate) struct GwClock {
    start: Option<Instant>,
}

impl GwClock {
    pub(crate) fn start() -> Self {
        let outermost = DEPTH.fetch_add(1, Ordering::SeqCst) == 0;
        Self { start: outermost.then(Instant::now) }
    }
}

impl Drop for GwClock {
    fn drop(&mut self) {
        if let Some(start) = self.start {
            NANOSECONDS.fetch_add(start.elapsed().as_nanos() as u64, Ordering::SeqCst);
        }
        DEPTH.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Seconds spent in GW so far, `None` if no GW calculation has run.
pub fn total_gw_seconds() -> Option<f64> {
    let nanoseconds = NANOSECONDS.load(Ordering::SeqCst);
    (nanoseconds > 0).then_some(nanoseconds as f64 * 1e-9)
}
