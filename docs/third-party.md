# Numerical dependencies and data

The code uses the following components. Keep their attribution and license files with redistributed copies.

| Component | Purpose | Files and attribution |
|---|---|---|
| LibXC | Semilocal exchange and correlation, hybrid metadata and density derivatives | [Authors](../crates/behemoth-libxc-src/upstream/AUTHORS), [citation](../crates/behemoth-libxc-src/upstream/CITATION.cff), [MPL 2.0](../crates/behemoth-libxc-src/upstream/COPYING) |
| libecpint | Scalar effective core potential integrals | [Citations](../crates/behemoth-libecpint-sys/upstream/CITATION), [license](../crates/behemoth-libecpint-sys/upstream/LICENSE) |
| Basis Set Exchange | Orbital, auxiliary and effective core potential data | [Distribution notice](../LICENSES/BASIS-SET-EXCHANGE.txt). The embedded basis records identify their source where available. |
| GFN1-xTB | Parameters for the semiempirical Hamiltonian | [Parameter notice](../LICENSES/XTB-UPSTREAM-NOTICE.txt) and [LGPL text](../LICENSES/LGPL-3.0.txt) |
| HermitianToeplitz | Optional C++ numerical solver | [Upstream and header provenance](../third_party/HermitianToeplitz/README.behemoth.md), [Unlicense](../third_party/HermitianToeplitz/LICENSE) |
| OpenBLAS | Dense linear algebra in the default build | The default Rust build uses the host library. A Linux wheel can bundle OpenBLAS and the Fortran runtime. |
| Rust crates and native build dependencies | Array operations, parallelism, optimization, parsing and output | Resolved versions are recorded in the source package's Cargo.lock. |

The default build statically links the bundled LibXC and libecpint and uses a system BLAS. The two native Cargo packages carry the respective sources and build scripts. The Python source distribution includes both packages. The LibXC build requests derivatives through fourth order, with actual availability determined by each functional's implementation.

The [Libxc package](../crates/behemoth-libxc-src/README.md) uses the upstream
[14 August 2026 development snapshot](https://gitlab.com/libxc/libxc/-/commit/352984844be6c98d578dcbbef3c73e75080c1690).
It reports 7.1.2 and contains later upstream changes. The
[libecpint package](../crates/behemoth-libecpint-sys/README.md) uses
[release 1.1.0](https://github.com/robashaw/libecpint/tree/v1.1.0).
Behemoth-QC maintains the build integration and ECP bridge. The upstream
authors retain their respective copyrights. The version of each Cargo
package identifies the integration release.

Please cite the software and the primary publications for each model, functional, orbital and auxiliary basis set, ECP and dispersion correction used in a calculation. Record the input, coordinates, version, fitted or conventional integral treatment, frozen orbitals, grid and convergence settings. Holding these choices fixed is especially important when comparing narrow energy differences.
