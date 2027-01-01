#!/usr/bin/env bash
# Assemble three local Cargo packages before their first registry release.
# Do the verification against the extracted packages in a fresh directory.
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
cd "$root"
verify=1
options=(--locked --no-verify)
for arg in "$@"; do
    case "$arg" in
        --allow-dirty) options+=("$arg") ;;
        --offline) export CARGO_NET_OFFLINE=true ;;
        --archives-only) verify=0 ;;
        *) echo "Usage: $0 [--offline] [--allow-dirty] [--archives-only]" >&2; exit 2 ;;
    esac
done

# Package the native sources first. Cargo rewrites their paths in the engine
# manifest to registry versions. Resolving those versions via path patches
# would leave both registry checksums out of the engine's bundled Cargo.lock.
metadata=$(cargo metadata --no-deps --format-version 1 --locked)
# Cargo reports an empty list for publish = false and null for unrestricted
# publication. Fail the rehearsal if any member loses its intended restriction.
python3 -c '
import json, sys
expected = {
    "behemoth-libxc-src": ["crates-io"],
    "behemoth-libecpint-sys": ["crates-io"],
    "behemoth-qc": ["crates-io"],
    "behemoth-python": [],
}
policy = {p["name"]: p["publish"] for p in json.load(sys.stdin)["packages"]}
if policy != expected:
    sys.exit(f"Review workspace publication settings before packaging: {policy}")
' <<<"$metadata"
cargo package "${options[@]}" -p behemoth-libxc-src -p behemoth-libecpint-sys
target=$(python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])' <<<"$metadata")
stage=$(mktemp -d "${TMPDIR:-/tmp}/behemoth-crates.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
stage=$(cd "$stage" && pwd -P)

# Use Cargo's directory source for the locked dependencies plus our local
# archives. Only this rehearsal sees the source replacement. Nothing is
# written to the user's Cargo configuration or to a remote registry.
config="$stage/source.toml"
cargo vendor --locked --versioned-dirs "$stage/vendor" >"$config" 2>"$stage/vendor.log" || {
    cat "$stage/vendor.log" >&2
    exit 1
}
export CARGO_NET_OFFLINE=true
native=()
for name in behemoth-libxc-src behemoth-libecpint-sys behemoth-qc; do
    version=$(python3 -c 'import json,sys; print(next(p["version"] for p in json.load(sys.stdin)["packages"] if p["name"]==sys.argv[1]))' "$name" <<<"$metadata")
    file="$target/package/$name-$version.crate"
    source_dir="$stage/vendor/$name-$version"
    if [[ $name == behemoth-qc ]]; then
        engine_version=$version
        engine=$source_dir
        cargo package "${options[@]}" --config "$config" -p "$name"
    else
        native+=("$source_dir")
    fi
    bytes=$(wc -c < "$file")
    printf '%s (%d bytes)\n' "$file" "$bytes"
    (( bytes <= 10 * 1024 * 1024 )) || { echo "Package exceeds 10 MiB" >&2; exit 1; }
    mkdir "$source_dir"
    tar -xzf "$file" -C "$source_dir" --strip-components=1
    # Check what an independent consumer receives, including upstream notices.
    case "$name" in
        behemoth-libxc-src)
            package_root="crates/$name"
            notices=(LICENSE upstream/{AUTHORS,CITATION.cff,COPYING}) ;;
        behemoth-libecpint-sys)
            package_root="crates/$name"
            notices=(LICENSE upstream/{CITATION,LICENSE}) ;;
        behemoth-qc)
            package_root=.
            notices=(LICENSE CITATION.cff CITATION.bib docs/third-party.md
                     LICENSES/*.txt third_party/HermitianToeplitz/LICENSE
                     validation/response/eom_ccsd/geometries/QUESTDB-LICENSE.txt) ;;
    esac
    for entry in "${notices[@]}"; do
        cmp "$package_root/$entry" "$source_dir/$entry"
    done
    # Match the checksum format Cargo uses for a vendored registry package.
    python3 - "$file" "$source_dir" <<'VENDOR_DIGEST'
import hashlib
import json
from pathlib import Path
import sys

archive, root = map(Path, sys.argv[1:])
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

files = {p.relative_to(root).as_posix(): digest(p) for p in root.rglob("*") if p.is_file()}
(root / ".cargo-checksum.json").write_text(json.dumps({"files": files, "package": digest(archive)}))
VENDOR_DIGEST
done

# Reject a stale or incomplete packaged lockfile even in archives-only mode.
cd "$stage"
export CARGO_TARGET_DIR="$stage/target"
cargo metadata --frozen --config "$config" --format-version 1 --manifest-path "$engine/Cargo.toml" >/dev/null
if (( !verify )); then exit 0; fi

export CARGO_PROFILE_DEV_DEBUG=0
export CARGO_INCREMENTAL=0
for package in "${native[@]}"; do
    cargo test --frozen --config "$config" --manifest-path "$package/Cargo.toml"
done
cargo install --frozen --config "$config" --debug --root "$stage/prefix" --version "=$engine_version" behemoth-qc
"$stage/prefix/bin/behemoth" --version
"$stage/prefix/bin/behemoth" --check "$engine/examples/ecp/auh_pbe.inp"
"$stage/prefix/bin/behemoth" "$engine/examples/transport/resonant_level.json" >/dev/null
