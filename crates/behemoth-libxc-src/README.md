# behemoth-libxc-src

Unofficial Cargo build of [Libxc](https://libxc.gitlab.io/) for Behemoth-QC.
The Libxc authors develop the library. Behemoth-QC maintains the Cargo build.

The bundled source is a subset of the [upstream development revision
352984844be6](https://gitlab.com/libxc/libxc/-/commit/352984844be6c98d578dcbbef3c73e75080c1690)
from 14 August 2026. Its reported library version is 7.1.2. The files under
`upstream/` are unchanged. The Cargo package version tracks this integration.

A C compiler, CMake and a native build tool are required. The build downloads
no sources. It links a position-independent static library, with Fortran,
Python and upstream tests disabled. `MAXORDER=4` enables derivatives through
fourth order where implemented. Check the capability flags of each functional.

Rust consumers supply their own C declarations and retain the native link with

```rust
extern crate behemoth_libxc_src as _;
```

Direct dependants can use `DEP_XC_ROOT` in their build script to locate the
installation prefix and its `include/` directory. Only one crate supplying the
native `xc` link should occur in a dependency graph.

The Cargo integration is under the [GPL-3.0-only](LICENSE). Libxc remains
under [MPL-2.0](upstream/COPYING). Credit the [Libxc authors](upstream/AUTHORS)
and cite the [library and functional references](upstream/CITATION.cff).
