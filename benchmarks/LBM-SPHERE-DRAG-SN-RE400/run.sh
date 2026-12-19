#!/usr/bin/env bash
# LBM-SPHERE-DRAG-SN-RE400 — one-click reproduce (both arms, D=16 & D=20, Re=400).
# Heavy compute: submit to cluster_queue (do NOT pin a node).  See case.json.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=src
python3 benchmarks/LBM-SPHERE-DRAG-SN-RE400/run.py \
    --D 16,20 --Re 400 --u-in 0.05 --steps 6000,8000 --threads 128 \
    --out runs/lbm_sphere_drag_sn_re400
