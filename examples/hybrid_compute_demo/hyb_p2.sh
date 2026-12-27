#!/usr/bin/env bash
# P2 orchestrated measurement for one load scale.
#
# Runs the same work plan twice:
#   solo        the four engine groups one after another (baseline: the other
#               domains idle -> the wasted-compute baseline)
#   conc_rN     all groups at once, work-conserving queue (N rounds)
# then the solo-vs-concurrent correctness gates and the analysis (utilisation,
# effective efficiency, interference matrix, waste ledger).
#
# Site-agnostic: the caller injects everything that is site specific.
#   PY      python interpreter with the project importable   (required)
#   W       threads per NUMA domain                          (default 37)
#   ALLOC   fwd,ad,nn,eval domain counts                     (default 8,4,2,2)
#   SCALE   plan preset: smoke|small|medium|full             (default small)
#   ROUNDS  concurrent rounds                                (default 1)
#   OUT     output directory                                 (default p2_<SCALE>)
#   SERIAL_BUDGET / CONC_BUDGET  wall budgets in seconds     (default 0 = none)
#   DOMAINS comma separated NUMA domain ids the allocation is laid out on
#   P1B     optional directory with solo engine calibration logs (hyb_p1b.sh)
#
# Every artifact is written under $OUT; nothing outside $OUT is touched.

export LC_ALL=C
set -o pipefail

PY=${PY:?PY (python interpreter) not set}
W=${W:-37}
ALLOC=${ALLOC:-8,4,2,2}
SCALE=${SCALE:-small}
ROUNDS=${ROUNDS:-1}
OUT=${OUT:-p2_$SCALE}
SERIAL_BUDGET=${SERIAL_BUDGET:-0}
CONC_BUDGET=${CONC_BUDGET:-0}
DOMAINS=${DOMAINS:-}

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
mkdir -p "$OUT"

echo "=== P0 node health $(date -u +%H:%M:%S) scale=$SCALE alloc=$ALLOC W=$W rounds=$ROUNDS ==="
AFF=$($PY -c 'import os;print(len(os.sched_getaffinity(0)))')
echo "affinity=$AFF load=$(cut -d' ' -f1-3 /proc/loadavg)"
numactl -H > "$OUT/p0_numactl.txt" 2>&1 || true
grep -E "MemAvailable|MemTotal" /proc/meminfo
$PY - "$OUT/p0_health.json" <<'PYEOF'
import json, os, sys
json.dump({"affinity": len(os.sched_getaffinity(0)),
           "loadavg": open("/proc/loadavg").read().split()[:3],
           "meminfo": {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")
                       if l.startswith(("MemAvailable", "MemTotal"))}},
          open(sys.argv[1], "w"))
PYEOF
if [ "$AFF" -lt 64 ]; then
  echo "SKIP_LOW_AFFINITY (job confined to $AFF cores; measurements would be invalid)"
  echo "END rc=0"
  exit 0
fi

export PYTHONPATH=$REPO/src:$REPO PYTHONDONTWRITEBYTECODE=1 PYB=$PY
cd "$REPO"

echo "=== [0/4] plan $(date -u +%H:%M:%S) ==="
PLAN_ARGS=(--kind "$SCALE" --threads "$W" --alloc "$ALLOC" --out "$OUT/plan.json")
[ -n "$DOMAINS" ] && PLAN_ARGS+=(--domains "$DOMAINS")
$PY -u "$HERE/make_plan.py" "${PLAN_ARGS[@]}" > "$OUT/plan.log" 2>&1
rc=$?
cat "$OUT/plan.log"
[ $rc -eq 0 ] || { echo "STEP_FAILED plan rc=$rc"; echo "END rc=1"; exit 1; }

echo "=== [1/4] solo baseline (groups one after another) $(date -u +%H:%M:%S) ==="
$PY -u "$HERE/orchestrator.py" --plan "$OUT/plan.json" --mode serial \
    --out-dir "$OUT/solo" --data-dir "$OUT/nn_data" \
    --wall-budget "$SERIAL_BUDGET" > "$OUT/solo.log" 2>&1
rc=$?
echo "solo rc=$rc"
tail -n 6 "$OUT/solo.log"

for r in $(seq 1 "$ROUNDS"); do
  echo "=== [2/4] concurrent round $r $(date -u +%H:%M:%S) load=$(cut -d' ' -f1-3 /proc/loadavg) ==="
  $PY -u "$HERE/orchestrator.py" --plan "$OUT/plan.json" --mode concurrent \
      --out-dir "$OUT/conc_r$r" --data-dir "$OUT/nn_data" \
      --wall-budget "$CONC_BUDGET" > "$OUT/conc_r$r.log" 2>&1
  rc=$?
  echo "conc_r$r rc=$rc"
  tail -n 6 "$OUT/conc_r$r.log"
  echo "=== [3/4] correctness gates round $r ==="
  $PY -u "$HERE/eval_check.py" verify --solo "$OUT/solo" --conc "$OUT/conc_r$r" \
      --out "$OUT/verify_r$r.json" --plan "$OUT/plan.json" > "$OUT/verify_r$r.log" 2>&1
  echo "verify_r$r rc=$?"
  cat "$OUT/verify_r$r.log"
done
cp -f "$OUT/verify_r1.json" "$OUT/verify.json" 2>/dev/null || true

echo "=== [4/4] analysis $(date -u +%H:%M:%S) ==="
if [ -n "${P1B:-}" ] && [ -d "$P1B" ]; then
  $PY -u "$HERE/analyze_p2.py" --base "$OUT" --p1b "$P1B" --out "$OUT/p2_metrics.json" > "$OUT/analyze.log" 2>&1
else
  $PY -u "$HERE/analyze_p2.py" --base "$OUT" --out "$OUT/p2_metrics.json" > "$OUT/analyze.log" 2>&1
fi
echo "analyze rc=$?"
tail -n 20 "$OUT/analyze.log"
ls -la "$OUT" | head -30
echo "END rc=0"
