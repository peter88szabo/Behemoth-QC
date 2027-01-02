//! Optional stage timings for the PT2 nuclear derivative. Use
//! BEHEMOTH_PROFILE_PT2=1 to write diagnostic wall seconds to stderr.
//! Timers are local to the calling thread. Subtimings (individual XC
//! applications) are included in their enclosing solve.

use std::{sync::OnceLock, time::Instant};

/// An inactive timer does not read the wall clock or emit any output.
pub(crate) struct Timings(Option<Instant>);

impl Timings {
    /// Read the process opt-in once, before the first derivative.
    pub(crate) fn new() -> Self {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        let enabled = *ENABLED.get_or_init(|| {
            matches!(
                std::env::var("BEHEMOTH_PROFILE_PT2").as_deref(),
                Ok("1" | "true")
            )
        });
        Self(enabled.then(Instant::now))
    }

    /// Print seconds since the last mark. Leave all numerical operations,
    /// solver tolerances and the usual calculation output unchanged.
    pub(crate) fn mark(&mut self, phase: &'static str) {
        if let Some(start) = self.0.as_mut() {
            let end = Instant::now();
            eprintln!(
                "PT2 timing | {phase} | {:.7} s",
                end.duration_since(*start).as_secs_f64()
            );
            *start = end;
        }
    }
}
