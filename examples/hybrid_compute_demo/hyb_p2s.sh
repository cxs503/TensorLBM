#!/usr/bin/env bash
# P2 smoke run: the smallest plan that exercises every item type and every gate.
# Same driver as the measured runs, with the smoke preset.
# Site-agnostic: PY (interpreter) and optionally W / ALLOC / OUT come from the caller.
HERE=$(cd "$(dirname "$0")" && pwd)
export SCALE=${SCALE:-smoke} OUT=${OUT:-p2_smoke}
exec bash "$HERE/hyb_p2.sh"
