#!/usr/bin/env bash
# P1 completion: solo throughput of the two production engines that the GEMM probe
# does not cover (FP32 forward path and the FP64 AD gradient check).  Denominators only.
# Site-agnostic: PY (interpreter), W (threads per domain), ALLOC (fwd,ad domains),
# OUT (output dir), DOMAINS (comma separated domain ids) and optionally FWD_L / AD_L
# come from the caller.
export LC_ALL=C
set -o pipefail
PY=${PY:?PY (python interpreter) not set}
W=${W:-37}
ALLOC=${ALLOC:-8,4}
OUT=${OUT:-p1b}
FWD_L=${FWD_L:-"40 60"}
AD_L=${AD_L:-"40 60"}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
mkdir -p "$OUT"
export PYTHONPATH=$REPO/src:$REPO PYTHONDONTWRITEBYTECODE=1
IFS=',' read -r A_FWD A_AD <<< "$ALLOC"
echo "=== P1b solo engine calibration $(date -u +%H:%M:%S) fwd_domains=$A_FWD ad_domains=$A_AD W=$W ==="
AFF=$($PY -c 'import os;print(len(os.sched_getaffinity(0)))')
echo "affinity=$AFF load=$(cut -d' ' -f1-3 /proc/loadavg)"
if [ "$AFF" -lt 64 ]; then
  echo "SKIP_LOW_AFFINITY (job confined to $AFF cores)"; echo "END rc=0"; exit 0
fi
DOMAINS=${DOMAINS:-}
if [ -n "$DOMAINS" ]; then
  fwd_bind=$(echo "$DOMAINS" | cut -d, -f1-"$A_FWD")
  ad_bind=$(echo "$DOMAINS" | cut -d, -f$((A_FWD + 1))-"$((A_FWD + A_AD))")
else
  fwd_bind=$(seq -s, 0 $((A_FWD - 1)))
  ad_bind=$(seq -s, "$A_FWD" $((A_FWD + A_AD - 1)))
fi
echo "fwd_bind=$fwd_bind ad_bind=$ad_bind"
for L in $FWD_L; do
  echo "--- forward L=$L P=$A_FWD $(date -u +%H:%M:%S)"
  numactl --cpunodebind="$fwd_bind" --membind="$fwd_bind" env OMP_NUM_THREADS="$W" \
    "$PY" -u -m tensorlbm.suboff_fast_cpu --L "$L" --P "$A_FWD" --pin numa --init rest \
    --steps 300 --warm 20 --log-every 50 --threads "$W" \
    --fx-file "$OUT/fx_fwd_L$L.txt" --tag "p1b_L$L" > "$OUT/fwd_L$L.log" 2>&1
  echo "rc=$?"; grep -h "^SRES" "$OUT/fwd_L$L.log" | cut -c1-300
done
for L in $AD_L; do
  echo "--- adcheck L=$L threads=$((W * A_AD)) $(date -u +%H:%M:%S)"
  numactl --cpunodebind="$ad_bind" --membind="$ad_bind" env OMP_NUM_THREADS="$((W * A_AD))" \
    "$PY" -u "$REPO/examples/suboff_ad_big.py" adcheck --device cpu --dtype float64 \
    --solver gemm --form packed --threads "$((W * A_AD))" --L "$L" --ad-window 4 \
    --params l_over_d_mult --fd-h 1e-3 > "$OUT/ad_L$L.txt" 2>&1
  echo "rc=$?"; tail -n 3 "$OUT/ad_L$L.txt"
done
echo "END rc=0"
