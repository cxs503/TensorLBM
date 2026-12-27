#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "usage: $0 R9|R12|R15 PHYSICAL_GPU [RESULT_DIR] [WAIT_FOR_PID]" >&2
  exit 2
}

[[ $# -ge 2 && $# -le 4 ]] || usage
radius=${1#R}
gpu=$2
result_dir=${3:-results/sphere_grid_convergence}
wait_for_pid=${4:-}

case "$radius" in
  9)
    nx=216; cross=144; steps=7200; warmup=4800; ramp=720
    sponge=18; cv=6; report=360; checkpoint_interval=720; statistics=2400
    ;;
  12)
    nx=288; cross=192; steps=9600; warmup=6400; ramp=960
    sponge=24; cv=8; report=480; checkpoint_interval=960; statistics=3200
    ;;
  15)
    nx=360; cross=240; steps=12000; warmup=8000; ramp=1200
    sponge=30; cv=10; report=600; checkpoint_interval=1200; statistics=4000
    ;;
  *) usage ;;
esac
nx=${TENSORLBM_SPHERE_NX:-$nx}
cross=${TENSORLBM_SPHERE_CROSS:-$cross}
if [[ ! $nx =~ ^[1-9][0-9]*$ || ! $cross =~ ^[1-9][0-9]*$ ]]; then
  echo "TENSORLBM_SPHERE_NX and TENSORLBM_SPHERE_CROSS must be positive integers" >&2
  exit 2
fi

if [[ -n "$wait_for_pid" ]]; then
  [[ "$wait_for_pid" =~ ^[0-9]+$ ]] || usage
  while kill -0 "$wait_for_pid" 2>/dev/null; do
    sleep 20
  done
fi

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$root"
mkdir -p "$result_dir"
if [[ -n ${TENSORLBM_PYTHON:-} ]]; then
  python=$TENSORLBM_PYTHON
elif [[ -x $root/.venv/bin/python ]]; then
  python=$root/.venv/bin/python
elif [[ -x /srv/tensor/operator-a/anaconda3/envs/ftw-env/bin/python ]]; then
  python=/srv/tensor/operator-a/anaconda3/envs/ftw-env/bin/python
elif command -v python3 >/dev/null 2>&1; then
  python=$(command -v python3)
else
  echo "no Python interpreter found; set TENSORLBM_PYTHON" >&2
  exit 127
fi
if [[ ! -x $python ]]; then
  echo "TensorLBM Python is not executable: $python" >&2
  exit 126
fi
collision_model=${TENSORLBM_COLLISION_MODEL:-cumulant_d3q19_cs0}
collision_chunk_cells=${TENSORLBM_COLLISION_CHUNK_CELLS:-0}
[[ $collision_chunk_cells =~ ^[0-9]+$ ]] || {
  echo "TENSORLBM_COLLISION_CHUNK_CELLS must be non-negative" >&2
  exit 2
}
compile_natural_kbc=()
if [[ ${TENSORLBM_COMPILE_NATURAL_KBC:-0} == 1 ]]; then
  [[ $collision_model == natural_kbc_d3q19 ]] || {
    echo "TENSORLBM_COMPILE_NATURAL_KBC requires natural_kbc_d3q19" >&2
    exit 2
  }
  compile_natural_kbc=(--compile-natural-kbc)
elif [[ ${TENSORLBM_COMPILE_NATURAL_KBC:-0} != 0 ]]; then
  echo "TENSORLBM_COMPILE_NATURAL_KBC must be 0 or 1" >&2
  exit 2
fi
case "$collision_model" in
  cumulant_d3q19_cs0) variant= ;;
  natural_kbc_d3q19) variant=-natural-kbc ;;
  *) echo "unsupported TENSORLBM_COLLISION_MODEL: $collision_model" >&2; exit 2 ;;
esac
sponge_inlet=()
if [[ ${TENSORLBM_SPONGE_INLET:-0} == 1 ]]; then
  sponge_inlet=(--sponge-inlet)
elif [[ ${TENSORLBM_SPONGE_INLET:-0} != 0 ]]; then
  echo "TENSORLBM_SPONGE_INLET must be 0 or 1" >&2
  exit 2
fi
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ ${TENSORLBM_PREFLIGHT_ONLY:-0} == 1 ]]; then
  exec "$python" -c 'import tensorlbm; print(tensorlbm.__file__)'
fi
generation=${TENSORLBM_SPHERE_GENERATION:-v3}
[[ $generation =~ ^v[0-9]+$ ]] || {
  echo "TENSORLBM_SPHERE_GENERATION must match vN" >&2
  exit 2
}
campaign_label=${TENSORLBM_SPHERE_CAMPAIGN_LABEL:-equivalent}
[[ $campaign_label =~ ^[a-z0-9][a-z0-9-]*$ ]] || {
  echo "TENSORLBM_SPHERE_CAMPAIGN_LABEL must be a lowercase slug" >&2
  exit 2
}
stem="$result_dir/sphere-${generation}${variant}-${campaign_label}-r${radius}-${steps}"
resume=()
if [[ -f "$stem.ckpt" ]]; then
  resume=(--resume)
fi

export CUDA_VISIBLE_DEVICES=$gpu
exec "$python" examples/sphere_bfl_cv_validate.py \
  --device cuda:0 --nx "$nx" --ny "$cross" --nz "$cross" \
  --radius "$radius" --reynolds 100 --lattice-speed 0.06 \
  --collision-model "$collision_model" \
  --collision-chunk-cells "$collision_chunk_cells" \
  "${compile_natural_kbc[@]}" \
  --steps "$steps" --warmup-steps "$warmup" --ramp-steps "$ramp" \
  --sponge-width "$sponge" --sponge-strength 0.2 --cv-margin "$cv" \
  "${sponge_inlet[@]}" \
  --report-interval "$report" --checkpoint-interval "$checkpoint_interval" \
  --checkpoint "$stem.ckpt" --statistics-window-steps "$statistics" \
  --minimum-statistics-convective-times 5 \
  --far-field-mode non_equilibrium_extrapolation \
  --output "$stem.json" "${resume[@]}"
