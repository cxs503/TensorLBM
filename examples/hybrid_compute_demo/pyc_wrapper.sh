#!/usr/bin/env bash
# Run a python script with the interpreter injected by the caller.
# Usage: OMP_NUM_THREADS=37 bash pyc_wrapper.sh <python args...>
# (kept for the domain-bound invocation style: numactl ... bash pyc_wrapper.sh script.py ...)
PY=${PY:?PY (python interpreter) not set}
exec "$PY" -u "$@"
