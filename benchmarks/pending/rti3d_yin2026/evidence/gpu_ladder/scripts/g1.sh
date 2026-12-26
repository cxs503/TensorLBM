#!/bin/bash
set -u
R=/data/adnum_cuda/repos/TensorLBM; W=/data/adnum_cuda/work/rti3d; V=/data/adnum_cuda/venv/bin/python
cd $R; export PYTHONPATH=src; B=benchmarks/pending/rti3d_yin2026
TIMEFORMAT='bash_time_s=%R'
for NL in 16 25 50; do
  echo "=== G1 NL=$NL fp64 start $(date -u +%FT%TZ) free=$(nvidia_free 2>/dev/null)"
  { time timeout 7000 $V $B/run_cac.py --device cuda:0 --dtype fp64 --nl $NL --atwood .5 --re 5000 --case linear --collision trt --dsm --tile-z 8 --steps $((75*NL)) --every $NL --field-every $((15*NL)) --volume-stride 2 --checkpoint-every $((25*NL)) --out $W/g1-nl$NL > $W/g1-nl$NL.log 2>&1; } 2> $W/g1-nl$NL.time
  echo "=== G1 NL=$NL fp64 rc=$? end $(date -u +%FT%TZ) $(cat $W/g1-nl$NL.time | tail -1)"
  grep -v "UserWarning\|_raw_device_count_nvml" $W/g1-nl$NL.log | tail -3 | cut -c1-220
done
echo "=== G1 NL=50 fp32 comparison start $(date -u +%FT%TZ)"
{ time timeout 7000 $V $B/run_cac.py --device cuda:0 --dtype fp32 --nl 50 --atwood .5 --re 5000 --case linear --collision trt --dsm --tile-z 8 --steps $((75*50)) --every 50 --field-every $((15*50)) --volume-stride 2 --checkpoint-every $((25*50)) --out $W/g1-nl50-fp32 > $W/g1-nl50-fp32.log 2>&1; } 2> $W/g1-nl50-fp32.time
echo "=== G1 NL=50 fp32 rc=$? end $(date -u +%FT%TZ) $(tail -1 $W/g1-nl50-fp32.time)"
echo G1_DONE
