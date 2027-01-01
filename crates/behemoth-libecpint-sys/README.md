# behemoth-libecpint-sys

Unofficial low-level Rust bindings for the Behemoth-QC scalar ECP bridge to
[libecpint](https://github.com/robashaw/libecpint). The upstream library
is by Robert A. Shaw and contributors. Behemoth-QC maintains the Rust
declarations, the C++ bridge and the Cargo build.

The bundled library is [v1.1.0, commit d7966f196a52](https://github.com/robashaw/libecpint/commit/d7966f196a5276ac0203c8ff0cca547d840ef51d).
The original archive has SHA-256
`34691bc88f94ad912bd3c5bc533c6e231e4cee7138e3dfe48686a3076f05cfcf`.
The Cargo package contains an unmodified subset of that archive. Its
version tracks the Behemoth-QC integration. The upstream README also refers
to the [architecture](https://github.com/robashaw/libecpint/blob/d7966f196a5276ac0203c8ff0cca547d840ef51d/ARCHITECTURE.md),
[tests](https://github.com/robashaw/libecpint/blob/d7966f196a5276ac0203c8ff0cca547d840ef51d/tests/README.md)
and [benchmarks](https://github.com/robashaw/libecpint/blob/d7966f196a5276ac0203c8ff0cca547d840ef51d/benchmarks/README.md)
in the complete source tree.

A C++17 compiler, CMake and Python 3's standard library build the static
library and bridge from the bundled sources. Upstream tests and documentation
are disabled to avoid downloads. No installation of Psi4 or libecpint is
required. Cargo keeps the generated headers and archives in the build tree.

The unsafe `behemoth_ecp_compute` entry point accepts Cartesian shells and
scalar ECP centres in bohr. It returns operator matrices or their first or
second nuclear derivatives. C++ exceptions become bounded error messages.
The calling code owns the buffers, primitive normalization and Cartesian
component order. The higher-level Behemoth-QC package handles these details
and provides a separate native Rust engine.

The integration is under the [GPL-3.0-only](LICENSE). The upstream sources
retain their [MIT licence](upstream/LICENSE). Please cite the
[libecpint publications](upstream/CITATION).
