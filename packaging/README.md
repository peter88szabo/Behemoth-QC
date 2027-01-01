# Local installation and release builds

The Cargo executable is `behemoth`. The Linux packages install the separate name `behemoth-qc` so an existing `behemoth` command can stay on the same machine.

Run a [JSON transport model](../docs/tools.md#two-terminal-electronic-transport) with `behemoth model.json` after a Cargo installation or `behemoth-qc model.json` from either Linux package. The optional fitting tools have separate data requirements and are built explicitly from source.

The Linux packages include the [external QM/MM driver](../src/embedding/wrappers/README.md) under `share/behemoth-qc/src/embedding/wrappers/`. It needs Python 3.9 or newer. The TASI parameter files are under `share/behemoth-qc/parameters/`. See the [basis guide](../docs/basis.md) for the fitting sets that use local data.

## Rust library and executable

Build from the workspace root with the [native dependencies](../README.md#build-on-linux) installed. Only the engine is selected by default.

```sh
cargo build --release --locked
cargo install --locked --path . --root "$HOME/.local/behemoth-qc"
"$HOME/.local/behemoth-qc/bin/behemoth" --help
```

## Cargo release rehearsal

| Member | Role | Intended registry |
|---|---|---|
| `behemoth-libxc-src` | Pinned Libxc source and fourth-order build | crates.io |
| `behemoth-libecpint-sys` | libecpint, C++ bridge and raw Rust declarations | crates.io |
| `behemoth-qc` | Molecular engine, embedded data and CLI | crates.io |
| `behemoth-python` | PyO3 extension for the `behemoth-qc` distribution | PyPI only |

All four Cargo manifests set `publish = false`. These commands build and
verify local artifacts without uploading them. The Python package also
carries the private PyPI classifier.

```sh
cargo test --release --locked -p behemoth-libxc-src -p behemoth-libecpint-sys
./packaging/build-cargo.sh
```

The script leaves three versioned archives in Cargo's `target/package/`
directory, or `$CARGO_TARGET_DIR/package/` when set. It checks each size,
tests both native packages and installs `behemoth-qc` by name into a
temporary directory. It checks a molecular input and runs a matrix model
with the installed executable. Use `--allow-dirty` for local work or
`--archives-only` to skip compilation and installation.

The engine depends on exact versions of the two native packages. Cargo
removes the workspace paths from the packaged manifest. To test those
versions before publication, the script builds a temporary directory
source with `cargo vendor --locked` and adds the unpacked archives with
their SHA-256 checksums. The packaged engine lockfile must resolve with
`cargo metadata --frozen`, even with `--archives-only`. Installation uses
only this temporary source. The script leaves the user's Cargo configuration
unchanged and deletes the temporary source after verification.

For a fully offline run, cache the complete workspace lockfile first with
`cargo fetch --locked`, then run `./packaging/build-cargo.sh --offline`.
Allow about 0.5 GiB of temporary space for the source directory in addition
to build space. The native packages must be available to anyone installing
the engine separately.

For a future release, review the three source lists, native licence notices,
upstream revisions and compressed sizes before enabling publication. Release
the two native packages first and wait for them to be available. Verify the
engine again against the registry with no overrides before releasing it.
When updating a native package, update its exact version in the root manifest
and refresh the shared lockfile. Engine-only changes do not require new native
releases. The Python member should stay unpublished on Cargo.

## Python wheels

The root `pyproject.toml` points maturin to `bindings/python/Cargo.toml`.
The Python wheel version comes from that member. Keep it aligned with the
engine release. The compiled extension is `behemoth._native`. The top-level
`behemoth` package preserves the [five public calls](../bindings/python/README.md).
The stable CPython ABI targets regular CPython 3.9 and newer on each supported
platform. Each OS and CPU architecture needs a matching wheel.

For a local Linux packaging check, use a build virtual environment at the
workspace root. Build from the source archive in a temporary directory.
Maturin can record local path dependencies in its CycloneDX inventory.
The archive build keeps the checkout path out of that inventory. Map the
compiler paths separately and keep the build directory outside the home
directory.

```sh
python -m pip install 'maturin[patchelf]>=1.9.4,<2'
export TMPDIR=/tmp
export RUSTFLAGS="${RUSTFLAGS:-} --remap-path-prefix=$HOME=/user --remap-path-prefix=$TMPDIR=/build"
export CFLAGS="${CFLAGS:-} -ffile-prefix-map=$HOME=/user -ffile-prefix-map=$TMPDIR=/build"
export CXXFLAGS="${CXXFLAGS:-} -ffile-prefix-map=$HOME=/user -ffile-prefix-map=$TMPDIR=/build"
maturin build --sdist --release --locked --out dist/python
```

For a source install run `python -m pip install .`. Both source builds need the
native prerequisites. A standalone Linux wheel can bundle shared libraries,
including OpenBLAS and the Fortran runtime. Check the actual platform tag,
linked libraries, source paths and notices on each build host. Include
applicable runtime notices in `LICENSES/*.txt` on the build copy before
distributing a wheel. Test from outside the checkout in a fresh environment.

```sh
root=$PWD
venv=$(mktemp -d)
python -m venv "$venv"
"$venv/bin/python" -m pip install --no-index --find-links "$root/dist/python" --only-binary=:all: behemoth-qc
(cd "$venv" && bin/python -I -m unittest discover -s "$root/bindings/python/tests")
```

Retain the source archive alongside any distributed binaries. Review the
bundled runtime licences and remove the private classifier only when the
Python release is authorized. The optional CLI installer below is separate
from the Python module.

## Linux binaries

From the repository root, run

```sh
./packaging/build-linux.sh --tar
./packaging/build-linux.sh --deb
```

Use `--both` for both formats in one pass. The Debian option requires `dpkg-dev` and the development package for the system OpenBLAS. The script uses `dpkg-shlibdeps` to determine runtime dependencies. The archive uses the same libraries as the build host. It is not a statically linked executable.

The script writes files to `dist/` by default. To choose another directory set `BEHEMOTH_DIST_DIR`. Set `CARGO_TARGET_DIR` to reuse a separate release build cache. `--no-build` is for an already checked release binary in that target directory. The script refuses executables containing the build user's home path.

For development snapshots the Debian package has an explicitly non-deliverable maintainer address. Set `BEHEMOTH_MAINTAINER` to the approved name and contact address for a release build. Run the package build from a clean source revision.

Both Linux formats install the Behemoth-QC app icon in the hicolor theme
under `share/icons/`. AppStream identifies `behemoth-qc` as a console
application and uses the `behemoth-qc` icon. The portable layout keeps
these files inside its own directory. The packaged README includes the
light and dark versions of the logo.

### Extract without installing

```sh
mkdir -p preview
dpkg-deb -x dist/behemoth-qc_0.1.0_amd64.deb preview
preview/usr/bin/behemoth-qc --check preview/usr/share/behemoth-qc/examples/hf/water_energy.inp
```

Adjust the filename for the version and machine architecture. The installed binary uses `/usr/bin/behemoth-qc`. The sample inputs and data live under `/usr/share/behemoth-qc/examples`. Work in a writable directory when producing results.

### Native application

The [library guide](../docs/library.md) shows how a Rust client can construct and run a job without an external process. The library and CLI are compiled from the same package.
