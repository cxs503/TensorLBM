#!/usr/bin/env bash
# Node-filling run for one load scale (HYB-SCALE1).
#
#   1. node health (affinity, load, per-domain free memory)
#   2. slot probe on one domain: K in {1,2,3} concurrent forward items at floor(cores/K)
#      threads -> domain busy fraction and useful throughput; the slot count is picked from
#      this measurement (smallest busy fraction target 0.80, then highest useful throughput);
#      the same items are then run on all domains at once (node-wide reference for the
#      memory-bandwidth attribution, not part of the ledger)
#   3. single-domain baseline (the same scheduler restricted to one domain, K items per
#      class): the denominator of the effective efficiency
#   4. REPEATS orchestrated rounds on all usable domains (work-conserving global queue)
#   5. analysis -> $OUT/scale_metrics.json
#
# Site-agnostic: the caller injects everything that is site specific.
#   PY       python interpreter with the project importable        (required)
#   SCALE    small | medium | full | over                          (default full)
#   REPEATS  orchestrated rounds                                   (default 3)
#   OUT      output directory                                      (default hyb_scale_$SCALE)
#   SLOTS    concurrent items per domain, or auto                  (default auto)
#   CORES    cores per domain the items may use (0 = detect)       (default 0)
#   BUDGET   wall budget per orchestrated round in seconds         (default 1500)
#   DOMAINS  comma separated NUMA domain ids (default: all usable)
#
# Every artifact is written under $OUT; nothing outside $OUT is touched.

export LC_ALL=C
set -o pipefail

PY=${PY:?PY (python interpreter) not set}
SCALE=${SCALE:-full}
REPEATS=${REPEATS:-3}
OUT=${OUT:-hyb_scale_$SCALE}
SLOTS=${SLOTS:-auto}
CORES=${CORES:-0}
BUDGET=${BUDGET:-1500}
DOMAINS=${DOMAINS:-}

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
mkdir -p "$OUT"
export PYTHONPATH=$REPO/src:$REPO PYTHONDONTWRITEBYTECODE=1 PYB=$PY
cd "$REPO"

AFF=$($PY -c 'import os;print(len(os.sched_getaffinity(0)))')
echo "=== node health $(date -u +%H:%M:%S) scale=$SCALE repeats=$REPEATS slots=$SLOTS ==="
echo "affinity=$AFF load=$(cut -d' ' -f1-3 /proc/loadavg)"
numactl -H > "$OUT/numactl.txt" 2>&1 || true
grep -E "MemAvailable|MemTotal" /proc/meminfo
if [ "$AFF" -lt 64 ]; then
  echo "SKIP_LOW_AFFINITY (job confined to $AFF cores; measurements would be invalid)"
  echo "END rc=0"
  exit 0
fi

# ---- domains and cores per domain (from the job affinity) -------------------------
eval $($PY - "$DOMAINS" "$CORES" "$OUT" <<'PYEOF'
import json, sys
sys.path.insert(0, "examples/hybrid_compute_demo")
import hyb_scale_orch as o
dom, cores = o.usable_domains()
want = [int(x) for x in sys.argv[1].split(",") if x != ""]
if want:
    dom = [d for d in dom if d in want]
c = int(sys.argv[2]) or min(cores[d] for d in dom)
json.dump({"domains": dom, "cores": cores, "node": o.node_info()},
          open("%s/health.json" % sys.argv[3], "w"))
print("DOMAINS=%s" % ",".join(str(d) for d in dom))
print("CORES=%d" % c)
PYEOF
)
if [ -z "${DOMAINS:-}" ] || [ "$DOMAINS" = "0" ]; then echo "SKIP_NO_DOMAIN"; echo "END rc=0"; exit 0; fi
echo "domains=$DOMAINS cores_per_domain=$CORES"

# ---- 2. slot probe ----------------------------------------------------------------
echo "=== slot probe $(date -u +%H:%M:%S) ==="
$PY -u "$HERE/hyb_scale_orch.py" --mode probe --out-dir "$OUT/probe" --probe-ks 1,2,3 \
    --with-node-wide --domains "$DOMAINS" > "$OUT/probe.log" 2>&1
echo "probe rc=$?"
grep "^PROBE" "$OUT/probe.log" | cut -c1-260
eval $($PY - "$OUT/probe/probe.json" "$SLOTS" "$CORES" <<'PYEOF'
import json, sys
res = json.load(open(sys.argv[1]))["results"]
ok = [r for r in res if r.get("n_ok") == r["K"] and r.get("busy_fraction") is not None]
cores = int(sys.argv[3])
if sys.argv[2] != "auto":
    K = int(sys.argv[2])
else:
    cand = [r for r in ok if r["busy_fraction"] >= 0.80]
    if cand:
        K = max(cand, key=lambda r: r.get("mlups_domain") or 0.0)["K"]
    elif ok:
        K = max(ok, key=lambda r: r["busy_fraction"])["K"]
    else:
        K = 1
print("K=%d" % K)
print("T=%d" % max(1, cores // K))
PYEOF
)
echo "selected slots_per_domain=$K threads_per_item=$T"

# ---- plan for the selected slot configuration --------------------------------------
$PY -u "$HERE/hyb_scale_plan.py" --scale "$SCALE" --threads "$T" --slots "$K" \
    --out "$OUT/plan_scale_$SCALE.json" > "$OUT/plan.log" 2>&1
rc=$?
cat "$OUT/plan.log"
[ $rc -eq 0 ] || { echo "STEP_FAILED plan rc=$rc"; echo "END rc=1"; exit 1; }

# ---- 3. single-domain baseline -----------------------------------------------------
echo "=== single-domain baseline $(date -u +%H:%M:%S) ==="
$PY -u "$HERE/hyb_scale_orch.py" --mode solo --plan "$OUT/plan_scale_$SCALE.json" \
    --out-dir "$OUT/solo" --slots "$K" --threads "$T" --domains "$DOMAINS" \
    --solo-per-class "$K" > "$OUT/solo.log" 2>&1
rc=$?
echo "solo rc=$rc"
tail -n 12 "$OUT/solo.log"

# ---- 4. orchestrated rounds --------------------------------------------------------
fail=0
for r in $(seq 1 "$REPEATS"); do
  echo "=== orchestrated round $r $(date -u +%H:%M:%S) load=$(cut -d' ' -f1-3 /proc/loadavg) ==="
  numactl -H 2>/dev/null | grep -E "^node [0-9]+ free" | tr '\n' ';' | cut -c1-400
  echo
  $PY -u "$HERE/hyb_scale_orch.py" --mode orch --plan "$OUT/plan_scale_$SCALE.json" \
      --out-dir "$OUT/orch_r$r" --slots "$K" --threads "$T" --domains "$DOMAINS" \
      --wall-budget "$BUDGET" > "$OUT/orch_r$r.log" 2>&1
  rc=$?
  echo "orch_r$r rc=$rc"
  tail -n 4 "$OUT/orch_r$r.log"
  [ $rc -eq 0 ] || fail=1
done

# ---- 5. analysis -------------------------------------------------------------------
echo "=== analysis $(date -u +%H:%M:%S) ==="
$PY -u "$HERE/analyze_scale.py" --base "$OUT" --out "$OUT/scale_metrics.json" \
    > "$OUT/analyze.log" 2>&1
echo "analyze rc=$?"
tail -n 40 "$OUT/analyze.log"
ls -la "$OUT" | head -30
echo "END rc=$fail"
