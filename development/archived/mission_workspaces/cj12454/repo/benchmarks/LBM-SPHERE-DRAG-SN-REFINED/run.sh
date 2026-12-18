#!/usr/bin/env bash
# LBM-SPHERE-DRAG-SN-REFINED — one-click reproduce (all three Re arms).
#
# Runs the full Schiller-Naumann drag ladder (Re=10/50/100) on the TensorLBM
# library entrances (BFL smooth wall + MRT + lab-frame force ledger) and writes
# the per-arm + aggregated results to runs/.  Each arm is ~1-2 h CPU at 3.1M
# cells; submit the three arms as separate cluster jobs when under a time cap.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=./src
python3 benchmarks/LBM-SPHERE-DRAG-SN-REFINED/run.py --Re 10,50,100 \
    --out runs/sphere_drag_sn_refined.json
echo "aggregated -> runs/sphere_drag_sn_refined.json"
