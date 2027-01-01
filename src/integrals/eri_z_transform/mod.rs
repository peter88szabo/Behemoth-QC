//! Experimental, energy-only analytical inverses of transformed ERI recurrences.
//!
//! The first family implements the factorial-scaled OS generating function. This is finite real coefficient extraction, not
//! numerical contour integration and not a renamed integrated OS recurrence.
//! The production hybrid engine remains separate and unchanged.

pub mod obara_saika;
mod contraction;
mod moment_recurrence;
mod polynomial;

pub use obara_saika::OsZEngine;

mod variant;
pub use variant::OsZVariant;
