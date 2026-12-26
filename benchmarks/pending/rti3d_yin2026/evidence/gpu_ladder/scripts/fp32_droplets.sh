#!/bin/bash
# Supplementary FP32 receipts for the droplet preflight cases (see fp32_droplets.py).
W=/data/adnum_cuda/work/rti3d
L=/data/adnum_cuda/logs
R=/data/adnum_cuda/repos/TensorLBM
export PYTHONPATH=$R/src
cd $W || exit 1
echo "=== fp32 droplet receipts start $(date -u +%FT%TZ) PYTHONPATH=$PYTHONPATH" > $L/rti_g0_fp32_droplets.log
/data/adnum_cuda/venv/bin/python $W/fp32_droplets.py $R $W/g0-fp32-droplets >> $L/rti_g0_fp32_droplets.log 2>&1
echo "=== rc=$? end $(date -u +%FT%TZ)" >> $L/rti_g0_fp32_droplets.log
echo DROP_DONE >> $L/rti_g0_fp32_droplets.log
