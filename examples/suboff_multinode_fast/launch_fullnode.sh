#!/bin/bash
# Generic full-node launcher for the SUBOFF multi-node fast path (one process per NUMA domain).
#
#   launch_fullnode.sh --nodes N --procs-per-node P [--threads T] [--registry DIR] \
#                      [--launcher "<cmd>"] -- <solver command and arguments>
#
# The outer call starts N*P copies of this script (``--inner``) through the launcher command given
# with ``--launcher``; the launcher is supplied by the caller, so this file stays free of
# site-specific names.  Every inner process binds itself to one NUMA domain (cpu + memory) and
# exports the generic rank variables the solver reads:
#
#   RANK (global), LOCAL_RANK (0..P-1), NODE_RANK (0..N-1), NNODES (N), WORLD_SIZE (N*P)
#
# Ranks are taken from the launcher when it exports a consistent ``RANK`` / ``LOCAL_RANK`` pair.
# Otherwise they are derived without any launcher support: every process registers its host in the
# shared registry directory, the node index is the position of the host in the sorted registry,
# and the local rank is a locked per-host counter.  The registry must live on a file system shared
# by all nodes of the job and must be unique per run (the outer call appends its pid).
#
# ``--threads`` sets OMP/OPENBLAS threads per process (default: cores per domain minus one,
# which leaves one core for the communication thread of the process).
set -o pipefail
export LC_ALL=C

INNER=0
NODES=1
PPN=1
THREADS=0
LAUNCHER=""
REG=""
if [ "$1" = "--inner" ]; then
  INNER=1
  shift
fi

while [ $# -gt 0 ]; do
  case "$1" in
    --nodes) NODES="$2"; shift 2 ;;
    --procs-per-node) PPN="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --launcher) LAUNCHER="$2"; shift 2 ;;
    --registry) REG="$2"; shift 2 ;;
    --) shift; break ;;
    *) echo "launch_fullnode: unknown argument $1" >&2; exit 2 ;;
  esac
done

if [ "$INNER" = "1" ]; then
  # ---- per-process part: derive the ranks, bind one NUMA domain, exec the solver
  [ -n "$REG" ] || REG=$PWD/.mnrank
  mkdir -p "$REG" 2>/dev/null
  HOSTH=$(hostname | md5sum | cut -c1-12)
  use_counter=0
  if [ -n "${NODE_RANK:-}" ] && [ "${NODE_RANK}" -eq "${NODE_RANK}" ] 2>/dev/null; then
    # the launcher (or the job script) knows the node index: only the local rank is left
    NODE=$NODE_RANK
    use_counter=1
  elif [ -n "${LOCAL_RANK:-}" ] && [ -n "${RANK:-}" ] && [ -n "${WORLD_SIZE:-}" ] \
       && [ "$WORLD_SIZE" = "$(( NODES * PPN ))" ] \
       && [ "$(( RANK % PPN ))" = "$LOCAL_RANK" ]; then
    # launcher with a global rank over all processes
    LR=$LOCAL_RANK
    NODE=$(( RANK / PPN ))
  elif [ -n "${RANK:-}" ] && [ "$RANK" -lt "$NODES" ] && [ "$PPN" -gt 1 ]; then
    # launcher that starts one process per node: its rank is the node index
    NODE=$RANK
    use_counter=1
  else
    # registry: node index = position of this host in the sorted set of registered hosts
    : > "$REG/node_$HOSTH"
    n=0
    while [ $n -lt 240 ]; do
      cnt=$(ls "$REG" 2>/dev/null | grep -c '^node_')
      [ "$cnt" -ge "$NODES" ] && break
      sleep 0.5
      n=$(( n + 1 ))
    done
    if [ "$cnt" -ge "$NODES" ]; then
      NODE=$(ls "$REG" | grep '^node_' | sort | grep -n "^node_$HOSTH\$" | cut -d: -f1)
      NODE=$(( NODE - 1 ))
    elif [ "$NODES" = "2" ] && [ -n "${MASTER_ADDR:-}" ]; then
      MYIP=$(ip route get "$MASTER_ADDR" 2>/dev/null | head -1 \
             | awk '{for (i = 1; i <= NF; i++) if ($i == "src") print $(i + 1)}')
      if [ -n "$MYIP" ] && [ "$MYIP" = "$MASTER_ADDR" ]; then NODE=0; else NODE=1; fi
      echo "launch_fullnode(inner): registry not shared, node index from the rendezvous address" >&2
    else
      echo "launch_fullnode(inner): cannot determine the node index (registry $REG)" >&2
      exit 4
    fi
    use_counter=1
  fi
  if [ "$use_counter" = "1" ]; then
    exec 9>>"$REG/lr_$HOSTH"
    if command -v flock >/dev/null 2>&1; then flock 9; fi
    LR=$(cat "$REG/lr_$HOSTH" 2>/dev/null)
    case "$LR" in (''|*[!0-9]*) LR=0 ;; esac
    echo $(( LR + 1 )) > "$REG/lr_$HOSTH"
    if command -v flock >/dev/null 2>&1; then flock -u 9; fi
    exec 9>&-
  fi
  if [ "$LR" -ge "$PPN" ] || [ "$NODE" -lt 0 ] || [ "$NODE" -ge "$NODES" ]; then
    echo "launch_fullnode(inner): bad rank local=$LR node=$NODE (ppn=$PPN nodes=$NODES)" >&2
    exit 3
  fi
  export LOCAL_RANK=$LR NODE_RANK=$NODE NNODES=$NODES WORLD_SIZE=$(( NODES * PPN ))
  export RANK=$(( NODE * PPN + LR ))
  if [ "$THREADS" -le 0 ]; then
    NCPU=$(nproc 2>/dev/null || echo 1)
    THREADS=$(( NCPU / PPN - 1 ))
    [ "$THREADS" -lt 1 ] && THREADS=1
  fi
  export OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS
  export OMP_PROC_BIND=false
  echo "launch_fullnode(inner): rank=$RANK local=$LR node=$NODE threads=$THREADS" >&2
  if command -v numactl >/dev/null 2>&1 && [ -d "/sys/devices/system/node/node$LR" ]; then
    exec numactl --cpunodebind="$LR" --membind="$LR" "$@"
  fi
  exec "$@"
fi

# ---- outer part: one call per job
if [ $# -eq 0 ]; then
  echo "launch_fullnode: no solver command after --" >&2
  exit 2
fi
[ -n "$REG" ] || REG=$PWD/.mnrank_$$
SELF=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
INNER_CMD="bash $SELF --inner --nodes $NODES --procs-per-node $PPN --threads $THREADS --registry $(printf '%q' "$REG") --"
for a in "$@"; do
  INNER_CMD="$INNER_CMD $(printf '%q' "$a")"
done
echo "launch_fullnode: nodes=$NODES procs_per_node=$PPN threads=$THREADS total=$(( NODES * PPN )) registry=$REG"
echo "launch_fullnode: load=$(cut -d' ' -f1-3 /proc/loadavg 2>/dev/null) nproc=$(nproc 2>/dev/null)"
if [ -n "$LAUNCHER" ]; then
  echo "launch_fullnode: launcher=$LAUNCHER"
  eval "$LAUNCHER $INNER_CMD"
  rc=$?
else
  echo "launch_fullnode: no --launcher given; starting $PPN local processes"
  pids=()
  for i in $(seq 0 $(( PPN - 1 ))); do
    bash -c "$INNER_CMD" &
    pids+=("$!")
  done
  rc=0
  for pid in "${pids[@]}"; do
    wait "$pid" || rc=$?
  done
fi
echo "launch_fullnode: rc=$rc"
exit $rc
