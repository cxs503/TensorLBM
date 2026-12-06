#!/usr/bin/env bash
# Build the palabos-based reference tool for XVAL-LBM-TAYLORGREEN.
#
# Reuse libpalabos.a in $PLB_BUILD or build it from $PLB_ROOT. For the pinned
# upstream checkout and a native reference run, see docs/XVAL_TAYLORGREEN.md.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLB_ROOT="${PLB_ROOT:-/tmp/palabos}"
PLB_BUILD="${PLB_BUILD:-/tmp/plbbuild}"
OUT="${1:-$HERE/bin}"
mkdir -p "$OUT"

if [[ ! -f "$PLB_BUILD/libpalabos.a" ]]; then
    cmake -S "$HERE" -B "$PLB_BUILD" -DPLB_ROOT="$(realpath "$PLB_ROOT")" -DCMAKE_BUILD_TYPE=Release
    cmake --build "$PLB_BUILD" --parallel "${PLB_JOBS:-2}"
fi

g++ -O3 -DNDEBUG -std=c++20 -DPLB_USE_POSIX \
    -I"$PLB_ROOT/src" -I"$PLB_ROOT/externalLibraries" -I"$PLB_ROOT/externalLibraries/Eigen3" \
    "$HERE/tg2d_palabos.cpp" "$PLB_BUILD/libpalabos.a" -o "$OUT/tg2d_palabos"
echo "built $OUT/tg2d_palabos"
