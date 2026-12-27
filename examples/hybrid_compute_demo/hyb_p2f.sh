#!/usr/bin/env bash
# P2 full-scale run: the largest preset (every group has work for the whole window).
# Same driver as the other scales.
# Site-agnostic: PY (interpreter) and optionally W / ALLOC / ROUNDS / OUT come from the caller.
HERE=$(cd "$(dirname "$0")" && pwd)
export SCALE=${SCALE:-full} OUT=${OUT:-p2_full}
exec bash "$HERE/hyb_p2.sh"
