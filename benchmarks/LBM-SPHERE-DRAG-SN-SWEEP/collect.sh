#!/usr/bin/env bash
# Collect cluster results for LBM-SPHERE-DRAG-SN-SWEEP, build verdict + figures.
# Usage: bash benchmarks/LBM-SPHERE-DRAG-SN-SWEEP/collect.sh
set -u
cd "$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
DEST=/tmp/m35084_results
mkdir -p "$DEST"

declare -A JOBS=( [10]=cj15425 [50]=cj15426 [100]=cj15427 [200]=cj15431 [400]=cj15432 )
for re in 10 50 100 200 400; do
  jid=${JOBS[$re]}
  f="$DEST/sn_sweep_re${re}.json"
  if [ ! -s "$f" ]; then
    python3 /root/tp-agent/cluster/cluster_exec.py fetch --job-id "$jid" \
      --extract "runs/sn_sweep_re${re}.json" --dest "$DEST" >/dev/null 2>&1
    # extract keeps the repo-relative path; flatten it
    for cand in "$DEST"/cj*/repo/runs/sn_sweep_re${re}.json "$DEST"/runs/sn_sweep_re${re}.json; do
      [ -s "$cand" ] && cp "$cand" "$f" && break
    done
  fi
  if [ -s "$f" ]; then echo "OK   Re=$re ($jid) -> $f"; else echo "MISS Re=$re ($jid)"; fi
done

RUNS=""
for re in 10 50 100 200 400; do
  [ -s "$DEST/sn_sweep_re${re}.json" ] && RUNS="$RUNS $DEST/sn_sweep_re${re}.json"
done
echo "runs:$RUNS"
python3 benchmarks/LBM-SPHERE-DRAG-SN-SWEEP/make_verdict.py \
  --runs $RUNS --out benchmarks/LBM-SPHERE-DRAG-SN-SWEEP/verdict.json
python3 benchmarks/LBM-SPHERE-DRAG-SN-SWEEP/make_figures.py \
  --runs $RUNS --outdir benchmarks/LBM-SPHERE-DRAG-SN-SWEEP/figures
