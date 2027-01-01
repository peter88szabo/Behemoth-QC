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

| Workspace member | Role | Where Cargo can publish |
|---|---|---|
| `behemoth-libxc-src` | Libxc sources and build with fourth derivatives enabled | crates.io only |
| `behemoth-libecpint-sys` | libecpint, C++ bridge and Rust declarations | crates.io only |
| `behemoth-qc` | Engine, embedded data, Rust library and CLI | crates.io only |
| `behemoth-python` | PyO3 extension | Disabled |

Run the following local check from a clean Git checkout with the [Linux build dependencies](../README.md#build-on-linux). A Conda linker can be incompatible with the system compiler and C library. If that happens, use a fresh terminal outside Conda with the system C and C++ toolchain.

```sh
git status --short
./packaging/build-cargo.sh
```

This command makes **no uploads**. It checks the publication policy, compressed sizes and notices. It tests both packaged native libraries, installs the engine by name into a temporary directory, checks a molecular input and runs a matrix transport example. It leaves three source archives in `target/package/` or `$CARGO_TARGET_DIR/package/`. Use `--archives-only` for a packaging check without compilation, or `--allow-dirty` during development.

The engine pins the exact versions of both native crates. Cargo replaces workspace paths with registry dependencies in the packaged manifest. For the rehearsal, the script builds a temporary directory source with `cargo vendor --locked` and adds the extracted archives with their SHA-256 checksums. Even in archives-only mode the packaged lockfile must resolve with `cargo metadata --frozen`. The directory source is removed after verification. The user's Cargo configuration stays unchanged.

For an offline check, cache the workspace lockfile dependencies with `cargo fetch --locked` beforehand, then run `./packaging/build-cargo.sh --offline`. Allow about 0.5 GiB of temporary space for the source directory in addition to build space.

## Manual release on crates.io

**Only the maintainer runs these steps.** The upload commands below create public versions that cannot be overwritten. Review the [Cargo publishing guide](https://doc.rust-lang.org/cargo/reference/publishing.html), [token permissions](https://blog.rust-lang.org/2023/06/23/improved-api-tokens-for-crates-io.html), [source notices](../docs/third-party.md) and the three package file lists first. Keep the release commit checked out for the whole sequence. The Python member has `publish = false` and its PyPI upload guard remains in place.

### 1. Check the names and authenticate

Verify your email in [account settings](https://crates.io/settings/profile). Create a short-lived [API token](https://crates.io/settings/tokens) with permission to publish new crates. Restrict its scope to the three names above where possible. Enter the token at Cargo's prompt, keeping it out of shell history, source files and logs.

```sh
cargo login --registry crates-io
```

### 2. Publish the native dependencies first

These packages are independent. Check each dry run before issuing the corresponding upload command. Skip any version that is already available under your ownership.

```sh
cargo publish --locked --registry crates-io -p behemoth-libxc-src --dry-run
cargo publish --locked --registry crates-io -p behemoth-libxc-src
```

```sh
cargo publish --locked --registry crates-io -p behemoth-libecpint-sys --dry-run
cargo publish --locked --registry crates-io -p behemoth-libecpint-sys
```

Check the published versions from outside the workspace. For version 0.1.0, both lookups must succeed before the engine dry run. If a publish times out, check the registry before retrying.

```sh
(cd /tmp && cargo info --registry crates-io behemoth-libxc-src@0.1.0)
(cd /tmp && cargo info --registry crates-io behemoth-libecpint-sys@0.1.0)
```

### 3. Publish and install the engine

Use the real crates.io index without local dependency overrides. Review the [dry run](https://doc.rust-lang.org/cargo/commands/cargo-publish.html) before sending the engine.

```sh
cargo publish --locked --registry crates-io -p behemoth-qc --dry-run
cargo publish --locked --registry crates-io -p behemoth-qc
```

Test the public install in a fresh directory, preserving any existing installation.

```sh
prefix=$(mktemp -d)
cargo install --registry crates-io --locked --version '=0.1.0' --root "$prefix" behemoth-qc
"$prefix/bin/behemoth" --version
"$prefix/bin/behemoth" --check examples/hf/water_energy.inp
```

Revoke a one-use token after the release. For later versions, use permission to publish updates. Only republish a native crate when its contents change. In that case increment its version, update the exact dependency in the engine, refresh the shared lockfile and repeat the checks. Keep the software citations in step with the engine version.

## Python wheels

The root `pyproject.toml` points maturin to `bindings/python/Cargo.toml`.
The Python wheel version comes from that member. Keep it aligned with the
engine release. The compiled extension is `behemoth._native`. The [Python package](../docs/python.md) includes the same native job dispatcher as the executable and the five GFN1-xTB functions.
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
artifacts="$PWD/dist/python"
stage=$(mktemp -d)
maturin sdist --out "$artifacts"
tar -xzf "$artifacts/behemoth_qc-0.1.0.tar.gz" -C "$stage"
(cd "$stage/behemoth_qc-0.1.0" && maturin build --release --locked --auditwheel repair --out "$artifacts")
```

For a source install run `python -m pip install .`. Both source builds need the
native prerequisites. A standalone Linux wheel can bundle shared libraries,
including OpenBLAS and the Fortran runtime. Check the actual platform tag,
linked libraries, source paths and notices on each build host. Include
applicable runtime notices in `LICENSES/*.txt` on the build copy before
creating the source archive. The additional PyO3 dependency notices are in
`bindings/python/THIRD_PARTY.txt`. Verify that the wheel contains the notices for the exact shared libraries it bundles. Test from outside the checkout in a fresh environment.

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
