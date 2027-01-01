//! Build and link the bundled Libxc C library with derivatives through order four.
//!
//! Import this crate for its link side effect with `extern crate behemoth_libxc_src as _;`.
//! Consumers provide their own bindings. The headers are installed under
//! `DEP_XC_ROOT/include` for direct dependants with a Cargo build script.
#![no_std]
