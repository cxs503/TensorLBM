#!/bin/bash
# Generic multi-node strong-scaling ladder rung launcher for the SUBOFF fast path.
#
# One call per job (top level).  It:
#   1. self-detects the memory batch of the node it runs on (MemTotal) and records it;
#   2. probes every node's MemTotal through the launcher (one process per node);
#   3. launches the rung (one process per NUMA domain) through ``launch_fullnode.sh --inner``,
#      capturing the solver stdout through a read-only per-line timestamp filter (one
#      epoch-seconds prefix per line, so the per-step wall of the timed loop can be recovered
#      without touching the physics);
#   4. stamps the batch fields into the SRES JSON written by rank 0.
#
# The site-specific launcher (the scheduler command that starts the processes) is supplied with
# --launcher as the bare command (the node/process counts are appended here), so this file stays
# free of site names.  After `--` the caller passes only the interpreter and the module, e.g.
# ``<python> -u -m tensorlbm.suboff_fast_dist``; this script appends the full-node solver
# arguments itself.
#
#   suboff_multinode_ladder.sh --nodes N --p-local P [--threads T] [--L 240] [--steps S] \
#       [--warm W] [--tag TAG] [--init rest] [--overlap] [--no-probe] [--launcher "<cmd>"] \
#       -- <python> -u -m tensorlbm.suboff_fast_dist
#
# Without --launcher the rung is started locally (one process per NUMA domain on this node),
# which is the container smoke path.
#
# Batch rule (recorded, never used to re-pin a node): MemTotal >= 560 GB -> "slow", else "fast".
set -o pipefail
export LC_ALL=C

# ---- batch self-detection (top of the job script) ----
MEMTOTAL_KB=$(awk '/^MemTotal:/{print $2}' /proc/meminfo)
MEMTOTAL_GB=$(( MEMTOTAL_KB / 1048576 ))
if [ "$MEMTOTAL_GB" -ge 560 ]; then BATCH=slow; else BATCH=fast; fi
echo "ladder: host=$(hostname 2>/dev/null) memtotal_gb=$MEMTOTAL_GB batch=$BATCH"

NODES=1; PPN=1; THREADS=0; L=240; STEPS=2000; WARM=20; TAG=""; INIT=rest
OVERLAP=""; PROBE=1; LAUNCHER=""; OUTDIR="."
while [ $# -gt 0 ]; do
  case "$1" in
    --nodes) NODES="$2"; shift 2 ;;
    --p-local) PPN="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --L) L="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --warm) WARM="$2"; shift 2 ;;
    --tag) TAG="$2"; shift 2 ;;
    --init) INIT="$2"; shift 2 ;;
    --overlap) OVERLAP=1; shift ;;
    --no-probe) PROBE=0; shift ;;
    --launcher) LAUNCHER="$2"; shift 2 ;;
    --out-dir) OUTDIR="$2"; shift 2 ;;
    --) shift; break ;;
    *) echo "ladder: unknown argument $1" >&2; exit 2 ;;
  esac
done
[ $# -ge 1 ] || { echo "ladder: no interpreter/module after --" >&2; exit 2; }
[ -n "$TAG" ] || { echo "ladder: --tag is required" >&2; exit 2; }
SELF_DIR=$(cd "$(dirname "$0")" && pwd)
FULLNODE=$SELF_DIR/suboff_multinode_fast/launch_fullnode.sh
[ -f "$FULLNODE" ] || { echo "ladder: missing $FULLNODE" >&2; exit 2; }
mkdir -p "$OUTDIR" || exit 2
# The checkout is shared by all ranks. Allocate fresh markers in its ignored output tree.
REG_ROOT=$PWD/outputs/suboff-multinode-registry
mkdir -p "$REG_ROOT" || exit 2
REG=$(mktemp -d "$REG_ROOT/rung.XXXXXXXX") || exit 2

# the interpreter is the first token after `--` (used by the read-only timestamp filter)
PYBIN=$1
shift

# threads per process: default = cores per NUMA domain minus one (one core for the comm thread)
if [ "$THREADS" -le 0 ]; then
  NCPU=$(nproc 2>/dev/null || echo 1)
  THREADS=$(( NCPU / PPN - 1 ))
  [ "$THREADS" -lt 1 ] && THREADS=1
fi

# ---- per-node MemTotal probe (one process per node, through the launcher) ----
PROBE_OUT=$OUTDIR/probe_mem_${TAG}.txt
if [ "$PROBE" = "1" ] && [ -n "$LAUNCHER" ]; then
  PROBE_SCRIPT=$REG/probe.sh
  cat > "$PROBE_SCRIPT" <<'PROBE'
#!/bin/bash
export LC_ALL=C
MEMTOTAL_KB=$(awk '/^MemTotal:/{print $2}' /proc/meminfo)
MEMTOTAL_GB=$(( MEMTOTAL_KB / 1048576 ))
if [ "$MEMTOTAL_GB" -ge 560 ]; then BATCH=slow; else BATCH=fast; fi
echo "PROBE host=$(hostname 2>/dev/null | md5sum | cut -c1-8) memtotal_gb=$MEMTOTAL_GB batch=$BATCH"
PROBE
  echo "ladder: probing node memory (one process per node)"
  eval "$LAUNCHER -N $NODES -nn $NODES -rpn 1 bash $(printf '%q' "$PROBE_SCRIPT")" > "$PROBE_OUT" 2>&1
  grep -a '^PROBE ' "$PROBE_OUT" | sort | head -n 32
fi

# ---- launch the rung (one process per NUMA domain), stdout through a timestamp filter ----
SOLVER_ARGS=$(printf '%q' "$PYBIN")
for a in "$@"; do SOLVER_ARGS="$SOLVER_ARGS $(printf '%q' "$a")"; done
[ -n "$OVERLAP" ] && SOLVER_ARGS="$SOLVER_ARGS --overlap"
REG_ARG=$(printf '%q' "$REG")
INNER="bash $FULLNODE --inner --nodes $NODES --procs-per-node $PPN --threads $THREADS --registry $REG_ARG -- $SOLVER_ARGS --mode fullnode --L $L --n-nodes $NODES --p-local $PPN --steps $STEPS --warm $WARM --log-every 1 --init $INIT --pin numa --threads $THREADS --tag $TAG --fx-file $OUTDIR/fx_${TAG}.txt --out-dir $OUTDIR"
echo "ladder: nodes=$NODES p_local=$PPN threads=$THREADS L=$L steps=$STEPS warm=$WARM tag=$TAG overlap=${OVERLAP:-0} launcher=${LAUNCHER:-local}"
TIMED_LOG=$OUTDIR/timed_${TAG}.log
touch "$REG/rung-start" || exit 2
# read-only timestamp filter: prefix each stdout line with epoch seconds (no physics change)
TS_FILTER="$PYBIN -u -c 'import sys,time
for _l in sys.stdin:
    sys.stdout.write(\"%.6f %s\" % (time.time(), _l)); sys.stdout.flush()'"
if [ -n "$LAUNCHER" ]; then
  # one process per node through the launcher; the outer part of launch_fullnode.sh spawns
  # the p_local NUMA-domain processes on each node (the scheduler sees one rank per node)
  OUTER="bash $FULLNODE --nodes $NODES --procs-per-node $PPN --threads $THREADS --registry $REG_ARG -- $SOLVER_ARGS --mode fullnode --L $L --n-nodes $NODES --p-local $PPN --steps $STEPS --warm $WARM --log-every 1 --init $INIT --pin numa --threads $THREADS --tag $TAG --fx-file $OUTDIR/fx_${TAG}.txt --out-dir $OUTDIR"
  eval "$LAUNCHER -N $NODES -nn $NODES -rpn 1 $OUTER" 2>&1 | eval "$TS_FILTER" > "$TIMED_LOG"
else
  bash "$FULLNODE" --nodes "$NODES" --procs-per-node "$PPN" --threads "$THREADS" --registry "$REG" -- \
    $SOLVER_ARGS --mode fullnode --L "$L" --n-nodes "$NODES" --p-local "$PPN" \
    --steps "$STEPS" --warm "$WARM" --log-every 1 --init "$INIT" \
    --pin numa --threads "$THREADS" --tag "$TAG" \
    --fx-file "$OUTDIR/fx_${TAG}.txt" --out-dir "$OUTDIR" 2>&1 | eval "$TS_FILTER" > "$TIMED_LOG"
fi
RC=${PIPESTATUS[0]}
echo "ladder: rung rc=$RC"

# ---- stamp the batch fields into the SRES JSON written by rank 0 ----
SRES=$OUTDIR/sres_${TAG}.json
if [ "$RC" -eq 0 ] && [ -s "$SRES" ] && [ "$SRES" -nt "$REG/rung-start" ]; then
  python3 - "$SRES" "$BATCH" "$MEMTOTAL_GB" "$PROBE_OUT" <<'STAMP' || RC=$?
import json, sys
path, batch, memtotal_gb, probe = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
with open(path) as fh:
    d = json.load(fh)
d["batch"] = batch
d["memtotal_gb"] = memtotal_gb
nodes = {}
try:
    with open(probe) as fh:
        for line in fh:
            if not line.startswith("PROBE "):
                continue
            kv = dict(p.split("=", 1) for p in line.strip().split()[1:])
            nodes[kv.get("host", "?")] = {
                "memtotal_gb": int(kv.get("memtotal_gb", 0)),
                "batch": kv.get("batch", "?"),
            }
except OSError:
    pass
d["probe_nodes"] = nodes
with open(path, "w") as fh:
    json.dump(d, fh, indent=1)
print("STAMPED batch=%s memtotal_gb=%d probe_nodes=%d" % (batch, memtotal_gb, len(nodes)))
STAMP
else
  echo "ladder: no successful fresh SRES at $SRES (rung rc=$RC)" >&2
  [ "$RC" -ne 0 ] || RC=1
fi
exit $RC
