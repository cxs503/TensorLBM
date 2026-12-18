#!/usr/bin/env bash
# One-command reproduction of anchor XVAL-LBM-FORCE-CORRECTED-NEBB-BODY-FORCE-DRIVER-S.
#
#   bash benchmarks/cross_validation/nebb_steady_followup_rounds/xval_history/XVAL-LBM-FORCE-CORRECTED-NEBB-BODY-FORCE-DRIVER-S/repro_all.sh
#
# Regenerates every committed run artifact of the anchor, then rebuilds the
# machine-checkable evidence bundle (evidence.json) in --strict mode, which
# re-derives every ref/got row from the stored raw profiles and exits non-zero
# if any declared impl file / entry / artifact / caller is missing or any
# primary benchmark row misses its pre-declared tolerance.
#
# Stages (all CPU, float64, no network):
#   1. XVAL harness          OSS-transcribed arm A vs in-repo arm B (D2Q9) + sensitivity/grid
#   2. package CLI           python -m tensorlbm.nebb_bodyforce (entry, writes cli_guo_ny10.json)
#   3. L3 core path          GPUCorePathSolver(D3Q19) with wall_bc='nebb' vs analytic
#   4. invariants            mass conservation / arm-to-arm / grid convergence / EDM-vs-Guo
#   5. startup transient     impulsive-start series solution check (transient, not just steady)
#   6. evidence --strict     rebuild evidence.json and fail loudly on any gap
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"

# m29164: a failing *check* must not abort the reproduction half-way -- otherwise the
# later artifacts (start-up campaign, evidence bundle, round-7 A/B) are never produced
# and the one-command repro cannot be audited at all.  Every stage is therefore run
# to completion, its exit status is recorded, and the script exits non-zero at the
# END if any stage failed.  A failed check stays a failed check: its verdict lives in
# the stage artifact (e.g. r4_invariants.json -> grid_convergence_pass=false) and is
# quoted as-is in the report; nothing is turned into a pass by this change.
FAILED_STAGES=()
stage() {
  local name="$1"; shift
  echo "== ${name} =="
  if "$@"; then
    echo "== ${name}: ok =="
  else
    local rc=$?
    echo "== ${name}: FAILED (rc=${rc}) -- recorded, reproduction continues =="
    FAILED_STAGES+=("${name}")
  fi
}

NODE=XVAL-LBM-FORCE-CORRECTED-NEBB-BODY-FORCE-DRIVER-S
ART="benchmarks/cross_validation/nebb_steady_followup_rounds/xval_history/${NODE}/artifacts"
STARTUP_ART="benchmarks/cross_validation/nebb_steady_followup_rounds/xval_history/${NODE}/artifacts/startup"
mkdir -p "$ART"

stage "1/9 XVAL harness (arm A vs arm B, D2Q9)" \
  python3 benchmarks/xval/xval_vivsim_nebb_bodyforce.py --out "$ART"

stage "2/9 package CLI entry" \
  python3 -m tensorlbm.nebb_bodyforce --ny 10 --scheme guo --out "$ART/cli_guo_ny10.json"

stage "3/9 L3: main core-path solver, wall_bc=nebb" \
  python3 "benchmarks/cross_validation/nebb_steady_followup_rounds/xval_history/${NODE}/run_corepath_l3.py" --ny 18 --out "$ART/corepath"

stage "4/9 invariants" \
  python3 "benchmarks/cross_validation/nebb_steady_followup_rounds/xval_history/${NODE}/run_xval_r4_invariants.py"

stage "5/9 startup-transient series-solution check" \
  python3 benchmarks/xval/xval_nebb_startup_transient.py --out "$STARTUP_ART"

stage "6/9 evidence bundle (--strict)" \
  python3 benchmarks/xval/nebb_bodyforce_evidence.py --strict

stage "7/9 Round 7: single-tree A/B of the drive normalisation" \
  python3 "benchmarks/cross_validation/nebb_steady_followup_rounds/xval_history/${NODE}/run_xval_r7_drive_width_ab.py" --out "$ART/r7"

stage "8/9 Round 7b: order of the residual error after the fix" \
  python3 "benchmarks/cross_validation/nebb_steady_followup_rounds/xval_history/${NODE}/run_xval_r7b_order_refine.py" --out "$ART/r7"

stage "9/9 Round 7 evidence bundle (--strict, recomputes ref from closed form)" \
  python3 benchmarks/xval/nebb_bodyforce_evidence_r7.py --strict
stage "9b/9 Round 7 report" \
  python3 "benchmarks/cross_validation/nebb_steady_followup_rounds/xval_history/${NODE}/make_report_r7.py"

if [ ${#FAILED_STAGES[@]} -gt 0 ]; then
  echo "FAILED stages (recorded, not hidden): ${FAILED_STAGES[*]}"
  echo "artifacts under $ART and $STARTUP_ART (partially regenerated)"
  exit 1
fi
echo "OK: artifacts under $ART and $STARTUP_ART"