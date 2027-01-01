#!/usr/bin/env bash
# Build the installed CLI from this checkout. Only explicitly named files
# enter the binary distribution. No Git metadata or build directory is copied.
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
cd "$root"
format=tar
build=1
for option in "$@"; do
    case "$option" in
        --deb) format=deb ;;
        --both) format=both ;;
        --tar) format=tar ;;
        --no-build) build=0 ;;
        *) printf 'Usage: %s [--tar|--deb|--both] [--no-build]\n' "$0" >&2; exit 2 ;;
    esac
done

[[ $(uname -s) == Linux ]] || { echo "This script packages Linux binaries" >&2; exit 1; }
version=$(sed -n 's/^version *= *"\([^"]*\)"$/\1/p' Cargo.toml | head -1)
[[ -n "$version" ]]
arch=$(uname -m)
output=${BEHEMOTH_DIST_DIR:-"$root/dist"}
mkdir -p "$output"
output=$(cd -- "$output" && pwd -P)
target=${CARGO_TARGET_DIR:-"$root/target/distribution"}
mkdir -p "$target"
export CARGO_TARGET_DIR
CARGO_TARGET_DIR=$(cd -- "$target" && pwd -P)
executable="$CARGO_TARGET_DIR/release/behemoth"
transport="$CARGO_TARGET_DIR/release/behemoth-negf"
if [[ $build == 1 ]]; then
    # Keep compiler source paths out of shipped diagnostics. An isolated
    # Cargo target avoids disturbing a developer's usual build cache.
    export RUSTFLAGS="${RUSTFLAGS:-} --remap-path-prefix=$HOME=/user --remap-path-prefix=$CARGO_TARGET_DIR=/build --remap-path-prefix=$root=/src"
    export CFLAGS="${CFLAGS:-} -ffile-prefix-map=$HOME=/user -ffile-prefix-map=$CARGO_TARGET_DIR=/build -ffile-prefix-map=$root=/src"
    export CXXFLAGS="${CXXFLAGS:-} -ffile-prefix-map=$HOME=/user -ffile-prefix-map=$CARGO_TARGET_DIR=/build -ffile-prefix-map=$root=/src"
    cargo build --release --locked --bin behemoth --bin behemoth-negf
fi
[[ -x "$transport" ]] || { echo "Missing release executable at $transport" >&2; exit 1; }
[[ -x "$executable" ]] || { echo "Missing release executable at $executable" >&2; exit 1; }
[[ $("$executable" --version) == "behemoth $version" ]] ||
    { echo "Executable version differs from Cargo.toml" >&2; exit 1; }
if LC_ALL=C grep -aFq -- "$HOME/" "$executable" "$transport"; then
    echo "The binary contains a build account path. Rebuild with prefix remapping." >&2
    exit 1
fi

stage=$(mktemp -d "$output/.staging-XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
base="behemoth-qc-$version-linux-$arch"
prefix="$stage/$base"
share="$prefix/share/behemoth-qc"
install -Dm755 "$executable" "$prefix/bin/behemoth-qc"
install -Dm755 "$transport" "$prefix/bin/behemoth-negf"
install -Dm644 examples/transport/resonant_level.json "$share/examples/transport/resonant_level.json"
install -Dm644 README.md "$share/README.md"
for logo in behemoth-logo.svg behemoth-logo-dark.svg; do
    install -Dm644 "docs/images/$logo" "$share/docs/images/$logo"
done

# One stock icon for both the Debian and portable layouts. The 1024 px
# source is the double-density version of the 512 px hicolor size.
icons="$prefix/share/icons/hicolor"
install -Dm644 packaging/icons/behemoth-qc.svg "$icons/scalable/apps/behemoth-qc.svg"
for size in 16 24 32 48 64 128 256 512; do
    install -Dm644 "packaging/icons/behemoth-qc-$size.png" \
        "$icons/${size}x${size}/apps/behemoth-qc.png"
done
install -Dm644 packaging/icons/behemoth-qc-1024.png "$icons/512x512@2/apps/behemoth-qc.png"
metainfo=io.github.peter88szabo.behemothqc.metainfo.xml
install -Dm644 "packaging/$metainfo" "$prefix/share/metainfo/$metainfo"

install -Dm644 packaging/README.md "$share/packaging/README.md"
install -Dm644 LICENSE "$share/LICENSE"
for entry in LICENSES/*.txt docs/*.md docs/methods/*.md \
             crates/behemoth-libecpint-sys/upstream/{LICENSE,CITATION} \
             bindings/python/README.md crates/{behemoth-libecpint-sys,behemoth-libxc-src}/{README.md,LICENSE} \
             third_party/HermitianToeplitz/{LICENSE,README.behemoth.md} \
             crates/behemoth-libxc-src/upstream/{COPYING,AUTHORS,CITATION.cff}; do
    install -Dm644 "$entry" "$share/$entry"
done
# Keep the optional Python driver next to its protocol guide. The main
# executable and the built-in point-charge model work without Python.
driver=src/embedding/wrappers
install -Dm755 "$driver/behemoth_qmmm.py" "$share/$driver/behemoth_qmmm.py"
for entry in "$driver"/{README.md,test_protocol.py} \
             validation/molecular/functional_energies.csv \
             validation/response/eom_ccsd/{README.md,benchmark.py,independent.py,reference.json,timings.csv} \
             validation/response/eom_ccsd/geometries/{QUESTDB-LICENSE.txt,formaldehyde.xyz,acetone.xyz,acrolein.xyz,benzaldehyde.xyz,naphthalene.xyz} \
             validation/response/triplet_surfaces/{hno,formaldehyde}_{s0,t1}.xyz \
             parameters/tasi_chonclsf_parameters.json; do
    install -Dm644 "$entry" "$share/$entry"
done
for snapshot in eval311_best noatom_bh_re_force_eval500_best \
                pre_force_priority_best_objective stage2_fixed_basis_start \
                stage4_geometry_eval3000_best stage4_low_atom_force_eval2093_best \
                stage5_force_priority_best_objective_eval1000 zeta_basis_eval325_best; do
    entry="parameters/tasi_chonclsf_parameters_$snapshot.json"
    install -Dm644 "$entry" "$share/$entry"
done
while IFS= read -r -d '' entry; do
    install -Dm644 "$entry" "$share/$entry"
done < <(find examples -type f \( -name '*.inp' -o -name '*.xyz' \) -print0)
"$prefix/bin/behemoth-negf" "$share/examples/transport/resonant_level.json" >/dev/null
for sample in hf/water_energy multireference/water_sa_casscf gw/water_evgw_bse \
              gw/water_drpa_ring_series spectroscopy/{hno_triplet_tda,formaldehyde_triplet} \
              excited_states/water_cc2_freq excited_states/water_ri_eom_ccsd_gradient \
              excited_states/lih_ri_eom_ccsd_opt_freq dynamics/water_hf_nve transport/h2_frozen_transport; do
    "$prefix/bin/behemoth-qc" --check "$share/examples/$sample.inp" >/dev/null
done

# Build the archive in the staging directory and publish it locally only
# after the smoke check. Installation is always a separate user action.
if [[ $format == tar || $format == both ]]; then
    archive="$base.tar.gz"
    tar -C "$stage" --sort=name --owner=0 --group=0 --numeric-owner \
        -czf "$stage/$archive" "$base"
    mv -- "$stage/$archive" "$output/$archive"
    printf '%s\n' "$output/$archive"
fi

if [[ $format == deb || $format == both ]]; then
    debarch=$(dpkg --print-architecture)
    # Development builds have no public support address. Maintainers may
    # supply a release identity through the environment.
    maintainer=${BEHEMOTH_MAINTAINER:-"Behemoth-QC contributors <noreply@example.invalid>"}
    [[ "$maintainer" != *$'\n'* && "$maintainer" != *$'\r'* ]] || exit 1
    pkg="$stage/deb"
    mkdir -p "$pkg/DEBIAN" "$pkg/usr/share/doc/behemoth-qc" "$stage/debian"
    cp -a "$prefix/." "$pkg/usr/"
    install -m644 LICENSE "$pkg/usr/share/doc/behemoth-qc/copyright"
    # Determine runtime package versions from the actual executable.
    cat > "$stage/debian/control" <<CONTROL
Source: behemoth-qc
Section: science
Priority: optional
Maintainer: $maintainer

Package: behemoth-qc
Architecture: any
Description: Molecular electronic structure and vibrational analysis
CONTROL
    deps=$(cd "$stage" && dpkg-shlibdeps -O -e"$pkg/usr/bin/behemoth-qc" -e"$pkg/usr/bin/behemoth-negf" | sed -n 's/^shlibs:Depends=//p')
    [[ -n "$deps" ]] || { echo "Unable to resolve shared library dependencies" >&2; exit 1; }
    cat > "$pkg/DEBIAN/control" <<CONTROL
Package: behemoth-qc
Version: $version
Section: science
Priority: optional
Architecture: $debarch
Maintainer: $maintainer
Depends: $deps
Description: Molecular electronic structure and vibrational analysis
 Behemoth-QC evaluates molecular energies, gradients, force constants and
 selected excitation spectra. Includes basis data and example inputs.
CONTROL
    chmod 0755 "$pkg" "$pkg/DEBIAN"
    file="behemoth-qc_${version}_${debarch}.deb"
    dpkg-deb --root-owner-group -Zxz -z6 --build "$pkg" "$stage/$file" >/dev/null
    mv -- "$stage/$file" "$output/$file"
    printf '%s\n' "$output/$file"
fi
