#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONPATH="${PWD}/src${PYTHONPATH:+:${PYTHONPATH}}"
THREADS="${THREADS:-8}"

python3 benchmarks/LBM-2D-CYL-RE20/run.py \
  --D 40 --steps 15000 --boundary bb --threads "${THREADS}" \
  --out runs/cyl_re20_D40
python3 benchmarks/LBM-2D-CYL-RE20/run.py \
  --D 60 --steps 30000 --boundary bb --threads "${THREADS}" \
  --out runs/cyl_re20_D60
python3 benchmarks/LBM-2D-CYL-RE20/postprocess.py \
  --d40 runs/cyl_re20_D40/results.json \
  --d60 runs/cyl_re20_D60/results.json \
  --mission-id 33391 --report-json /tmp/report.json
