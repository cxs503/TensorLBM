#!/bin/bash
# G2 of the RTI3D GPU mission: fail-closed guard records, NL=100 ladder stage, NL=50 variants.
# Launched only after the G1 FP32-vs-FP64 gate has been checked and passed.
set -u
R=/data/adnum_cuda/repos/TensorLBM; W=/data/adnum_cuda/work/rti3d; V=/data/adnum_cuda/venv/bin/python
B=benchmarks/pending/rti3d_yin2026
cd $R; export PYTHONPATH=src
TIMEFORMAT='bash_time_s=%R'
TMO=600
run() {
  local name=$1 dtype=$2 nl=$3; shift 3
  echo "=== $name start $(date -u +%FT%TZ)"
  { time timeout $TMO $V $B/run_cac.py --device cuda:0 --dtype $dtype --nl $nl "$@" --out $W/$name > $W/$name.log 2>&1; } 2> $W/$name.time
  local rc=$?
  echo "=== $name rc=$rc end $(date -u +%FT%TZ) $(tail -1 $W/$name.time)"
  grep -v "UserWarning\|_raw_device_count_nvml" $W/$name.log | tail -2 | cut -c1-240
}
LADDER="--atwood .5 --re 5000 --case linear --collision trt --dsm --tile-z 8 --volume-stride 2"
TMO=900
for spec in "g2-nl100-fp64 fp64 100" "g2-nl150-fp32 fp32 150" "g2-nl150-fp64 fp64 150"; do
  set -- $spec
  run "$1" $2 $3 $LADDER --steps $((75*$3)) --every $3 --field-every $((15*$3)) --checkpoint-every $((25*$3))
done
TMO=28800
run g2-nl100-fp32 fp32 100 $LADDER --steps 7500 --every 100 --field-every 1500 --checkpoint-every 2500
TMO=7000
COMMON="--collision trt --tile-z 8 --steps 3750 --every 50 --field-every 750 --volume-stride 2 --checkpoint-every 1250"
run g2-nl50-random-at01-re1000-dsm fp64 50 --case random --atwood .1 --re 1000 --seed 20261220 --dsm $COMMON
run g2-nl50-random-at01-re1000-nodsm fp64 50 --case random --atwood .1 --re 1000 --seed 20261220 $COMMON
for re in 100 500 1000; do
  run g2-nl50-at05-re$re fp64 50 --case linear --atwood .5 --re $re --dsm $COMMON
done
for pair in "01 .1" "03 .3" "07 .7"; do
  set -- $pair
  run g2-nl50-at$1-re1000 fp64 50 --case linear --atwood $2 --re 1000 --dsm $COMMON
done
echo G2_DONE
