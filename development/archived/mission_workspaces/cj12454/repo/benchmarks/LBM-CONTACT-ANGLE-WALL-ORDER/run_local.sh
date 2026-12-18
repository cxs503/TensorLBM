#!/bin/bash
# Local (single workstation) reproduction of LBM-CONTACT-ANGLE-WALL-ORDER.
# Heavy runs go through the compute gate instead (cluster_queue); this wrapper is
# for a quick smoke test only (2 arms, reduced iterations).
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHONPATH=src python3 benchmarks/LBM-CONTACT-ANGLE-WALL-ORDER/run.py \
  --psi_w -0.5,0.0 --xi 3 --box 56x80 --steps 30000
