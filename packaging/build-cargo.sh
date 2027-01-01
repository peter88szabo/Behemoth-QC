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

# Cargo resolves the normalized engine manifest through the registry even
# when its two native dependencies are still unpublished. These overrides
# apply to the packaging command only. The archives contain versioned deps.
cargo package "${options[@]}" -p behemoth-libxc-src -p behemoth-libecpint-sys
cargo package "${options[@]}" -p behemoth-qc \
    --config 'patch.crates-io.behemoth-libxc-src.path="crates/behemoth-libxc-src"' \
    --config 'patch.crates-io.behemoth-libecpint-sys.path="crates/behemoth-libecpint-sys"'

metadata=$(cargo metadata --no-deps --format-version 1 --locked)
target=$(python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])' <<<"$metadata")
stage=$(mktemp -d "${TMPDIR:-/tmp}/behemoth-crates.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
for name in behemoth-libxc-src behemoth-libecpint-sys behemoth-qc; do
    version=$(python3 -c 'import json,sys; print(next(p["version"] for p in json.load(sys.stdin)["packages"] if p["name"]==sys.argv[1]))' "$name" <<<"$metadata")
    file="$target/package/$name-$version.crate"
    bytes=$(wc -c < "$file")
    printf '%s (%d bytes)\n' "$file" "$bytes"
    (( bytes <= 10 * 1024 * 1024 )) || { echo "Package exceeds 10 MiB" >&2; exit 1; }
    if (( verify )); then
        mkdir "$stage/$name"
        tar -xzf "$file" -C "$stage/$name" --strip-components=1
    fi
done
if (( !verify )); then exit 0; fi

# Compile from the unpacked archives with no path back to the checkout.
# Test the two native interfaces independently, then install into a scratch prefix.
cd "$stage"
export CARGO_TARGET_DIR="$stage/target"
export CARGO_PROFILE_DEV_DEBUG=0
export CARGO_INCREMENTAL=0
for name in behemoth-libxc-src behemoth-libecpint-sys; do
    cargo test --locked --manifest-path "$name/Cargo.toml"
done
cargo install --locked --debug --path behemoth-qc --root "$stage/prefix" \
    --config 'patch.crates-io.behemoth-libxc-src.path="behemoth-libxc-src"' \
    --config 'patch.crates-io.behemoth-libecpint-sys.path="behemoth-libecpint-sys"'
"$stage/prefix/bin/behemoth" --version
"$stage/prefix/bin/behemoth" --check behemoth-qc/examples/ecp/auh_pbe.inp
"$stage/prefix/bin/behemoth-negf" behemoth-qc/examples/transport/resonant_level.json >/dev/null
