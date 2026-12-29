#!/usr/bin/env bash
# Site-neutral reproduction driver for the SUBOFF L=120 optimisation evidence.
# Select PHASE=time|audit|loop|eval.  Evaluation also takes L, CASE and REPEAT.
set -uo pipefail
export LC_ALL=C

REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}
PYTHON=${PYTHON:-python3}
PHASE=${PHASE:-time}
THREADS=${THREADS:-16}
P=${P:-16}
STEPS=${STEPS:-4000}
W=${W:-20}
ITERS=${ITERS:-8}
BACKTRACKS=${BACKTRACKS:-1}
L=${L:-120}
CASE=${CASE:-baseline}
REPEAT=${REPEAT:-1}
OUT=${OUT:-$REPO/docs/evidence/ad_opt120}
WORK=${WORK:-$REPO/.opt120_work_${PHASE}_$$}

mkdir -p "$OUT" "$WORK"
cd "$REPO"
export PYTHONPATH="$REPO/src:$REPO"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"

"$PYTHON" tools/opt120_collect.py batch --out "$WORK/batch.json" || exit 1

run_geometry () {
  "$PYTHON" -u -m tensorlbm.suboff_shape_opt \
    --role geometry --L "$L" --windows "$L" --threads "$THREADS" \
    --out "$WORK/geometry.json" > "$WORK/geometry.txt" 2>&1
}

run_fast () {
  local steps=$1
  local dump=${2:-}
  local mults=${3:-}
  local -a args=(
    -u examples/suboff_shape_opt.py fast
    --L "$L" --P "$P" --threads "$THREADS" --steps "$steps"
    --init rest --pin numa --log-every 20
    --fx-file "$WORK/fx.txt" --tag "opt120_${PHASE}_${CASE}_r${REPEAT}"
  )
  if [ -n "$dump" ]; then
    args+=(--dump-final "$dump")
  fi
  if [ -n "$mults" ]; then
    args+=(--mults "$mults")
  fi
  "$PYTHON" "${args[@]}" > "$WORK/fast.txt" 2>&1
}

case "$PHASE" in
  time)
    "$PYTHON" -u -m tensorlbm.suboff_shape_opt \
      --role audit --L 120 --world-size "$P" --bind numa --threads "$THREADS" \
      --windows "$W" --no-geom-grad --fd-params "" --fd-steps "" \
      --out-dir "$WORK/ad" --out "$WORK/ad.json" > "$WORK/ad.txt" 2>&1 || exit 1
    run_fast 200 || exit 1
    "$PYTHON" tools/opt120_collect.py package-time \
      --batch "$WORK/batch.json" --ad-raw "$WORK/ad.json" \
      --fast-log "$WORK/fast.txt" --fx "$WORK/fx.txt" --out "$OUT/timing.json" || exit 1
    ;;
  audit)
    run_geometry || exit 1
    run_fast "$STEPS" "$WORK/f0.npy" || exit 1
    "$PYTHON" -u -m tensorlbm.suboff_shape_opt \
      --role audit --L 120 --world-size "$P" --bind numa --threads "$THREADS" \
      --f0 "$WORK/f0.npy" --windows "$W" --no-geom-grad \
      --fd-params r_over_l,sail_scale,fin_scale,l_over_d_mult,nose_len_mult,stern_len_mult,sail_x_mult \
      --fd-steps 1e-3 --fd-extra r_over_l,l_over_d_mult:1e-2 \
      --out-dir "$WORK/audit" --out "$WORK/audit.json" > "$WORK/audit.txt" 2>&1 || exit 1
    "$PYTHON" tools/opt120_collect.py package-audit \
      --batch "$WORK/batch.json" --fast-log "$WORK/fast.txt" --fx "$WORK/fx.txt" \
      --geometry "$WORK/geometry.json" --audit-raw "$WORK/audit.json" --out "$OUT/audit.json" || exit 1
    ;;
  loop)
    run_geometry || exit 1
    run_fast "$STEPS" "$WORK/f0.npy" || exit 1
    "$PYTHON" -u -m tensorlbm.suboff_shape_opt \
      --role loop --L 120 --world-size "$P" --bind numa --threads "$THREADS" \
      --f0 "$WORK/f0.npy" --windows "$W" --iters "$ITERS" --backtracks "$BACKTRACKS" \
      --no-geom-grad --out-dir "$WORK/loop" --out "$WORK/loop.json" > "$WORK/loop.txt" 2>&1 || exit 1
    "$PYTHON" tools/opt120_collect.py package-loop \
      --batch "$WORK/batch.json" --fast-log "$WORK/fast.txt" --fx "$WORK/fx.txt" \
      --geometry "$WORK/geometry.json" --loop-raw "$WORK/loop.json" --out "$OUT/loop.json" || exit 1
    ;;
  eval)
    mults=""
    if [ "$CASE" = optimized ]; then
      mults=$("$PYTHON" -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))["loop"]["theta_final"]))' "$OUT/loop.json") || exit 1
    fi
    if [ "$L" = 240 ]; then
      ref_args=(--L "$L" --scale-from "$OUT/eval_part_L120_baseline_r1.json")
      if [ "$CASE" = optimized ]; then
        ref_args+=(--theta0 "$mults")
      fi
      "$PYTHON" tools/opt120_collect.py reference-geometry "${ref_args[@]}" \
        --out "$WORK/geometry.json" > "$WORK/geometry.txt" 2>&1 || exit 1
    else
      run_geometry || exit 1
    fi
    opt_geometry=()
    if [ "$CASE" = optimized ]; then
      "$PYTHON" tools/opt120_collect.py reference-geometry --L "$L" --theta0 "$mults" \
        --scale-from "$OUT/eval_part_L120_baseline_r1.json" --loop "$OUT/loop.json" --out "$WORK/geometry_opt.json" \
        > "$WORK/geometry_opt.txt" 2>&1 || exit 1
      opt_geometry=(--opt-geometry "$WORK/geometry_opt.json")
    fi
    run_fast "$STEPS" "" "$mults" || exit 1
    "$PYTHON" tools/opt120_collect.py package-eval \
      --batch "$WORK/batch.json" --fast-log "$WORK/fast.txt" --fx "$WORK/fx.txt" \
      --geometry "$WORK/geometry.json" --loop "$OUT/loop.json" --L "$L" \
      --case "$CASE" --repeat "$REPEAT" "${opt_geometry[@]}" \
      --out "$OUT/eval_part_L${L}_${CASE}_r${REPEAT}.json" || exit 1
    ;;
  *)
    echo "unknown PHASE=$PHASE" >&2
    exit 2
    ;;
esac

echo "PHASE_DONE $PHASE"
