#!/bin/bash
# Post-G2 GPU step: optional FP32 preflight and the NL=200 fail-closed guard records.
# Launched under withgpu.sh only after G2_DONE is in the G2 log (the lock is free then).
set -u
R=/data/adnum_cuda/repos/TensorLBM
W=/data/adnum_cuda/work/rti3d
V=/data/adnum_cuda/venv/bin/python
B=benchmarks/pending/rti3d_yin2026
L=/data/adnum_cuda/logs
cd $R
export PYTHONPATH=src
TIMEFORMAT='bash_time_s=%R'
echo "=== g0-fp32 preflight start $(date -u +%FT%TZ)"
timeout 1500 $V $B/gpu_preflight.py --device cuda:0 --dtype fp32 --out $W/g0-fp32 > $L/rti_g0_fp32.log 2>&1
echo "=== g0-fp32 preflight rc=$? end $(date -u +%FT%TZ)"
tail -3 $L/rti_g0_fp32.log | cut -c1-200
TMO=900
LADDER="--atwood .5 --re 5000 --case linear --collision trt --dsm --tile-z 8 --volume-stride 2"
for spec in "g2-nl200-fp32 fp32 200" "g2-nl200-fp64 fp64 200"; do
  set -- $spec
  name=$1 dtype=$2 nl=$3
  echo "=== $name start $(date -u +%FT%TZ)"
  { time timeout $TMO $V $B/run_cac.py --device cuda:0 --dtype $dtype --nl $nl $LADDER --steps $((75*nl)) --every $nl --field-every $((15*nl)) --checkpoint-every $((25*nl)) --out $W/$name > $W/$name.log 2>&1; } 2> $W/$name.time
  rc=$?
  echo "=== $name rc=$rc end $(date -u +%FT%TZ) $(tail -1 $W/$name.time)"
  grep -v "UserWarning\|_raw_device_count_nvml" $W/$name.log | tail -2 | cut -c1-240
done | tee -a $L/rti_g2.log
echo POST_GPU_DONE
