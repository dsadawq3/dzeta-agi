#!/usr/bin/env bash
# Build the C++ reference dumper for the DZETA parity harness.
#
# Writes dump.exe next to this script. Never touches the C++ tree or the Rust
# sources: it only reads headers from DZETA_CPP_ROOT.
#
#   ./build.sh
#   DZETA_CPP_ROOT=/path/to/dzeta-agi ./build.sh
#
# -static is deliberate: Git for Windows ships its own
# /mingw64/bin/libgcc_s_seh-1.dll and libwinpthread-1.dll, and on a default
# PATH they shadow C:\tools\mingw64\bin. A dynamically linked dump.exe then
# aborts with STATUS_ENTRYPOINT_NOT_FOUND (0xC0000139, bash reports 127) before
# main() runs. Static linking leaves only KERNEL32 + UCRT imports.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cpp_root="${DZETA_CPP_ROOT:-C:/Users/PC MOD/Desktop/dzeta_work/dzeta-agi}"
src_dir="${cpp_root%/}/src"

if [[ ! -f "$src_dir/token_field.h" ]]; then
    echo "error: token_field.h not found under $src_dir" >&2
    echo "hint: set DZETA_CPP_ROOT to the dzeta-agi checkout" >&2
    exit 1
fi

cxx="${CXX:-g++}"
out="$script_dir/dump.exe"

# No -DDZETA_REAL override: the header's default dz_real==double is the parity
# baseline against the port's f64. Do not add -ffast-math: it would let the
# compiler reassociate the accumulators and change the reference numbers.
set -x
"$cxx" -std=c++20 -O2 -pthread -static \
    -I"$src_dir" -I"$src_dir/dzeta" \
    "$script_dir/dump.cpp" \
    -o "$out"
set +x

echo "built: $out"
