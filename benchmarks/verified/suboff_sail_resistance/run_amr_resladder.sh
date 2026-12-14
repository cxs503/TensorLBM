#!/usr/bin/env bash
# Orchestrate the m32085 AMR-chain negative-drag resolution ladder.
#
#   ./run_amr_resladder.sh            # run all rungs sequentially, then assemble
#   ./run_amr_resladder.sh L96        # run one rung
#
# Heavy rungs belong on the cluster (run_compute submit with stage_dir); this
# script is the local/short-test entry point.  Exit code 0 means "the artifact
# was written", NOT that the physics passed — pass/fail lives inside the JSON.
set -uo pipefail
cd "$(dirname "$0")"
REPO="$(cd ../../.. && pwd)"
export PYTHONPATH="$REPO/src:${PYTHONPATH:-}"
PY="${PYTHON:-python3}"
THREADS="${THREADS:-16}"

if [ "$#" -ge 1 ] && [ "$1" != "--assemble" ]; then
  exec "$PY" -u run_amr_resladder.py --rung "$1" --threads "$THREADS"
fi

for rung in L48 L64 L96 L128 L160; do
  "$PY" -u run_amr_resladder.py --rung "$rung" --threads "$THREADS" || echo "[runner] rung $rung failed (see amr_resladder_arms/$rung)"
done

"$PY" -u run_amr_resladder.py --assemble --git-commit "$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "[runner] artifact: benchmarks/verified/suboff_sail_resistance/amr_resladder.json"
