#!/usr/bin/env bash
# One-click solver route for the SUBOFF Fr=0.2 resistance case (W1P-AG-11).
#
# Runs the in-repo fast CPU SUBOFF entry point (tensorlbm.suboff_fast_cpu) at
# Fr=0.2 (Re = 5.025e6 for the model-scale hull) on two equivalent-resolution
# grid tiers (L=60 and L=80, both 6L x 2.1L x 2.1L), records Ct, the mesh
# refinement trend and the per-run wall clock, and writes result JSONs.
#
# The route is laminar BGK (the fast CPU path carries no turbulence closure);
# the error attribution against the turbulent experimental reference is the
# scientific output, not a defect to hide.
#
# Usage:
#   bash run.sh                 # two-tier mesh-trend route (L=60 + L=80)
#   bash run.sh --L 60          # single tier
#
# Environment:
#   THREADS   torch threads per tier (default 16)
#   STEPS_L60 steps for the L=60 tier (default 4000)
#   STEPS_L80 steps for the L=80 tier (default 7000)
set -euo pipefail
cd "$(dirname "$0")/../../.."

THREADS="${THREADS:-16}"
STEPS_L60="${STEPS_L60:-4000}"
STEPS_L80="${STEPS_L80:-7000}"
OUT_DIR="${OUT_DIR:-$(pwd)/runs/w1p11}"
mkdir -p "$OUT_DIR"

if [[ "${1:-}" == "--L" ]]; then
    L="$2"
    python3 examples/suboff_fr02_solver_route/run.py \
        --L "$L" --threads "$THREADS" --steps "${STEPS_L60}" \
        --fx-dir "$OUT_DIR" --out "$OUT_DIR/result_L${L}.json"
else
    python3 examples/suboff_fr02_solver_route/run.py \
        --L 60 --threads "$THREADS" --steps "$STEPS_L60" \
        --fx-dir "$OUT_DIR" --out "$OUT_DIR/result_L60.json"
    python3 examples/suboff_fr02_solver_route/run.py \
        --L 80 --threads "$THREADS" --steps "$STEPS_L80" \
        --fx-dir "$OUT_DIR" --out "$OUT_DIR/result_L80.json"
    # Assemble the two-tier trend.
    python3 - "$OUT_DIR" <<'PY'
import json, sys, os
out = sys.argv[1]
tiers = []
for L in (60, 80):
    p = os.path.join(out, "result_L%d.json" % L)
    if os.path.exists(p):
        d = json.load(open(p))
        tiers.append(d["tiers"][0] if "tiers" in d else d)
trend = {
    "case": "SUBOFF bare hull, Fr=0.2 (model scale)",
    "closure": "laminar BGK (fast CPU path, no turbulence model)",
    "Ct_ref": 0.00315,
    "tolerance_pct": 15.0,
    "tiers": tiers,
}
with open(os.path.join(out, "trend.json"), "w") as fh:
    json.dump(trend, fh, indent=1)
print("wrote", os.path.join(out, "trend.json"))
PY
fi
