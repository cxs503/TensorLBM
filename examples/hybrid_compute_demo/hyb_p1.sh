#!/usr/bin/env bash
# P1 engine calibration: dense square GEMM in three precisions, one process per
# NUMA domain.  These numbers are denominators / context only -- they are not
# demo results.
#
# Phase "solo": one precision at a time on all listed domains.
# Phase "sim" : the three precisions at once on disjoint domain subsets
#               (the interference probe for the GEMM engines).
#
# Site-agnostic: the caller injects
#   PY       python interpreter with the project importable   (required)
#   W        threads per NUMA domain                          (default 37)
#   DOMAINS  comma separated NUMA domain ids                  (default 0,1,2,3)
#   SIZES    matrix edges                                     (default "2048 4096")
#   DURATION steady-state seconds per measurement             (default 12)
#   OUT      output directory                                 (default p1)

export LC_ALL=C
set -o pipefail

PY=${PY:?PY (python interpreter) not set}
W=${W:-37}
DOMAINS=${DOMAINS:-0,1,2,3}
SIZES=${SIZES:-2048 4096}
DURATION=${DURATION:-12}
OUT=${OUT:-p1}

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
mkdir -p "$OUT"
export PYTHONPATH=$REPO/src:$REPO PYTHONDONTWRITEBYTECODE=1

echo "=== P0 node health $(date -u +%H:%M:%S) domains=$DOMAINS W=$W ==="
AFF=$($PY -c 'import os;print(len(os.sched_getaffinity(0)))')
echo "affinity=$AFF load=$(cut -d' ' -f1-3 /proc/loadavg)"
numactl -H > "$OUT/p0_numactl.txt" 2>&1 || true
if [ "$AFF" -lt 64 ]; then
  echo "SKIP_LOW_AFFINITY (job confined to $AFF cores)"
  echo "END rc=0"
  exit 0
fi
$PY -c 'import torch,os;print("torch",torch.__version__,"affinity",len(os.sched_getaffinity(0)))'

run_one() {  # dtype n domain label
  local dt=$1 n=$2 d=$3 label=$4
  numactl --cpunodebind="$d" --membind="$d" env OMP_NUM_THREADS="$W" \
    "$PY" -u "$HERE/gemm_bench.py" --dtype "$dt" --n "$n" --duration "$DURATION" \
    --out "$OUT/gemm_${label}.json" --label "$label" > "$OUT/gemm_${label}.log" 2>&1
}

echo "=== [1/2] solo phases $(date -u +%H:%M:%S) ==="
for dt in float64 float32 bfloat16; do
  for n in $SIZES; do
    for d in ${DOMAINS//,/ }; do
      run_one "$dt" "$n" "$d" "solo_${dt}_N${n}_d${d}" &
    done
    wait
    echo "  done $dt N=$n $(date -u +%H:%M:%S)"
  done
done

echo "=== [2/2] sim phase (three precisions at once) $(date -u +%H:%M:%S) ==="
IFS=',' read -r -a DOM_ARR <<< "$DOMAINS"
ndom=${#DOM_ARR[@]}
third=$(( (ndom + 2) / 3 ))
if [ "$third" -lt 2 ]; then
  echo "SKIP_SIM_PHASE: $ndom domains cannot host three precisions at once (need >= 6)"
  $PY -u "$HERE/analyze_p1.py" --dir "$OUT" --out "$OUT/p1_analysis.json" > "$OUT/p1_analysis.log" 2>&1
  cat "$OUT/p1_analysis.log"
  echo "END rc=0"
  exit 0
fi
[ "$third" -lt 2 ] && echo "note: only $(( third * 3 )) of $ndom domains are used by the sim phase"
for n in $SIZES; do
  i=0
  for dt in float64 float32 bfloat16; do
    for ((k=0; k<third; k++)); do
      idx=$(( i * third + k ))
      [ $idx -lt $ndom ] || continue
      d=${DOM_ARR[$idx]}
      run_one "$dt" "$n" "$d" "sim_${dt}_N${n}_d${d}" &
    done
    i=$(( i + 1 ))
  done
  wait
  echo "  done sim N=$n $(date -u +%H:%M:%S)"
done

$PY -u "$HERE/analyze_p1.py" --dir "$OUT" --out "$OUT/p1_analysis.json" > "$OUT/p1_analysis.log" 2>&1
echo "analyze rc=$?"
cat "$OUT/p1_analysis.log"
echo "END rc=0"
