# Third-party software, data and citations

Please cite [Behemoth-QC](../CITATION.cff) and the original work behind each method, functional, basis, fitting set, effective core potential (ECP) and parameter set you use. A [BibTeX entry](../CITATION.bib) is available. Record the version or Git revision, input, coordinates, frozen orbitals, integral treatment, grid and convergence criteria.

Behemoth-QC distributes its own code under [GPL-3.0-only](../LICENSE). The authors of incorporated software and data retain their rights. Keep the corresponding notices, licenses and source references with redistributed copies.

## Native libraries

The default build links Libxc and libecpint statically and uses the host's OpenBLAS. The versions of the two native Cargo packages track the Behemoth-QC integration. Each package includes its own upstream sources, license and citation information.

| Component | Contribution | Attribution and terms |
|---|---|---|
| Libxc | Density functionals and derivatives through fourth order where implemented. The [14 August 2026 snapshot](https://gitlab.com/libxc/libxc/-/commit/352984844be6c98d578dcbbef3c73e75080c1690) reports 7.1.2 and includes later changes. | [Authors](../LICENSES/LIBXC-AUTHORS.txt), [Libxc paper](https://doi.org/10.1016/j.softx.2017.11.002), [MPL 2.0](../LICENSES/MPL-2.0.txt). The bundled `cmake/JoinPaths.cmake` carries Jan Tojnar's 2020 notice and MIT or CC0-1.0 terms. |
| libecpint | Scalar ECP integrals and derivatives. Behemoth-QC supplies the C++ bridge, raw Rust interface and Cargo build for [1.1.0](https://github.com/robashaw/libecpint/commit/d7966f196a5276ac0203c8ff0cca547d840ef51d). | Robert A. Shaw and contributors. [Integral algorithm](https://doi.org/10.1063/1.4986887), [software paper](https://doi.org/10.21105/joss.03039), [MIT license](../LICENSES/LIBECPINT-MIT.txt). |
| HermitianToeplitz | Optional C++ solver. The [header inventory](../third_party/HermitianToeplitz/README.behemoth.md) records the source revision, original file identifiers and local changes. | [Unlicense](../third_party/HermitianToeplitz/LICENSE). |

## Adapted implementations

| Source | Use in Behemoth-QC |
|---|---|
| [PySCF](https://github.com/pyscf/pyscf/tree/v2.12.1/pyscf/cc) | The CCSD intermediates follow the restricted CCSD implementation. The test reference routines in `src/correlation/ccsd/reference_residual.rs` and `reference_triples.rs` translate the residual and perturbative triples routines into Rust. Credit to the PySCF Developers, including Qiming Sun and Timothy C. Berkelbach. [Apache 2.0](../LICENSES/Apache-2.0.txt). |
| [QuAcK](https://github.com/pfloos/QuAcK) | Pierre-François Loos and collaborators. The original HF-based GW implementation was ported with permission. The [GW](methods/gw.md) and [pCCD](methods/pccd.md) guides give the scientific references. QuAcK distributes its code under the GNU GPL. |
| [PyBEST](https://doi.org/10.1016/j.cpc.2021.107933) | The diagonal pCCD orbital Hessian in `src/correlation/pccd/orbital_hessian_diagonal.rs` adapts `OOGeminals.compute_orbital_hessian` by Katharina Boguslawski and the PyBEST Development Team. Upstream GPL-3.0-or-later. |
| [libMBD](https://github.com/libmbd/libmbd/tree/77d7ab424d21f43dea9f57734b355ce4ea4d1a42/src) | The Rust port in `src/dispersion/ts_pair/periodic_ts.rs` covers the real-space TS pair sum, combination rule and Fermi damping. This file carries the [MPL 2.0](../LICENSES/MPL-2.0.txt) notice. |
| [Smite](https://github.com/peter88szabo/Smite) | Peter Szabo's geometry optimization, reaction path, constraint and thermostat routines. Smite ships the [GNU GPL v3](../LICENSE). The generalized Langevin thermostat also follows Ceriotti, Bussi and Parrinello's `md-gle.f90` implementation, cited in `src/moldyn/gle.rs`. |

Links to PySCF and libMBD identify versions used to check the source. The original port revisions were not recorded. Method validation against another program can also use a different release.

## Parameters and reference data

| Data | Source and changes |
|---|---|
| Orbital and auxiliary bases and ECPs | The [Basis Set Exchange](https://doi.org/10.1021/acs.jcim.9b00725) supplied 128 basis files and 68 ECP records. See the [MolSSI notice](../LICENSES/BASIS-SET-EXCHANGE.txt), file headers and ECP manifest. Cite the original basis and fitting sets as well. |
| Modified composite bases and MINIX | `def2-msvp-pbeh3c`, `def2-mtzvp-b973c`, `def2-mtzvpp-r2scan3c` and `minix` were taken from [Psi4 1.11](https://github.com/psi4/psi4/tree/v1.11/psi4/share/psi4/basis). The two modified triple-zeta files record an earlier ORCA export converted with the MolSSI BSE tool. The headers describe the modifications and original references. |
| Dispersion and geometrical counterpoise | The D3 and gCP tables use [s-dftd3 1.6.0](https://github.com/dftd3/simple-dftd3/tree/v1.6.0) and the D3 tables also use [mctc-lib 0.5.2](https://github.com/grimme-lab/mctc-lib/tree/v0.5.2) under [Apache 2.0](../LICENSES/Apache-2.0.txt). D4 parameters and verbatim reference data credit [dftd4](https://github.com/dftd4/dftd4) under LGPL-3.0-or-later. The D4 JSON records identify source files without specifying a commit. Chai–Head-Gordon damping uses D2 constants from [Psi4 libdisp](https://github.com/psi4/psi4/blob/v1.11/psi4/src/psi4/libdisp/dispersion_defines.h) in atomic units. See the [LGPL v3](../LICENSES/LGPL-3.0.txt). |
| GFN1-xTB, EEQ and xTB4sTDA | The [parameter notice](../LICENSES/XTB-UPSTREAM-NOTICE.txt) lists the bundled data, generator, original authors and transformations. |
| OPLS-AA solvents | [OPLSAA-DB](https://github.com/leelasd/OPLSAA-DB) supplied connectivity and reference geometries under [Apache 2.0](../LICENSES/Apache-2.0.txt). Behemoth-QC converted these to Rust records and checked parameters against the 1996 paper. For four sulfur compounds the paper's charges replace the database values. See `src/forcefield/opls/library.rs`. |
| Validation geometries | The [EOM-CCSD validation notes](../validation/response/eom_ccsd/README.md) identify four structures from [QUESTDB](https://doi.org/10.5281/zenodo.15671384) under [CC BY-SA 4.0](../validation/response/eom_ccsd/geometries/QUESTDB-LICENSE.txt) and the separate source of benzaldehyde. |

## Cargo dependencies and binary distributions

The [Cargo notices](../LICENSES/CARGO-THIRD-PARTY.txt) cover the default Linux x86-64 engine build with the repository lockfile. They include build dependencies and the native components of NLopt and lapack-sys. The NLopt distribution includes routines under [LGPL v2.1](../LICENSES/LGPL-2.1.txt) or later. A different target, feature set or resolved dependency tree can require other notices.

For binary distribution also check the actual linked libraries, compiler runtime and standard library. In particular a redistributable build can bundle OpenBLAS and the Fortran runtime. Supply their applicable notices and the matching sources and build instructions for the components that require them.
